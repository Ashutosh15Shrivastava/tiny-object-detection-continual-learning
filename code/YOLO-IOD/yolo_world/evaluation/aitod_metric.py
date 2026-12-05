# Added for the AI-TOD project (BTPNEWYOLOTEST).
"""COCO-style evaluation with the AI-TOD protocol.

Same matching / accumulation as pycocotools (and as the official
cocoapi-aitod), with the AI-TOD parameters:
  * maxDets = [1, 100, 1500]   (AP is reported at 1500 detections per image)
  * area ranges: all, very tiny (<8 px), tiny (8-16 px), small (16-32 px),
    medium (>32 px)  (sizes are sqrt(area))
Reported keys (bbox_ prefix kept so logs look like the original repo):
  bbox_mAP (AP@[.5:.95]), bbox_mAP_50, bbox_mAP_75, bbox_mAP_vt, bbox_mAP_t,
  bbox_mAP_s, bbox_mAP_m, bbox_AR_1, bbox_AR_100, bbox_AR_1500,
  and per class: <name>_precision (AP), <name>_AP50.

BTPYOLOAITOD: size_protocol='coco' gives the standard COCO protocol with the
same code (maxDets from the config, normally (1, 10, 100); area ranges all /
small < 32^2 / medium 32^2-96^2 / large > 96^2 px^2; keys bbox_mAP_s,
bbox_mAP_m, bbox_mAP_l). These are the numbers pycocotools' summarize()
prints. Default 'aitod' = unchanged.
"""
import copy
import math
import multiprocessing
import os
import os.path as osp
import tempfile
import time
from collections import OrderedDict
from typing import Dict, Sequence

import numpy as np
from mmdet.datasets.api_wrappers import COCOeval
from mmdet.evaluation.metrics import CocoMetric
from mmdet.registry import METRICS
from mmengine.fileio import load
from mmengine.logging import MMLogger
from terminaltables import AsciiTable

AITOD_AREA_RNG = [[0 ** 2, 1e5 ** 2], [0 ** 2, 8 ** 2], [8 ** 2, 16 ** 2],
                  [16 ** 2, 32 ** 2], [32 ** 2, 1e5 ** 2]]
AITOD_AREA_LBL = ['all', 'verytiny', 'tiny', 'small', 'medium']
COCO_AREA_RNG = [[0 ** 2, 1e5 ** 2], [0 ** 2, 32 ** 2], [32 ** 2, 96 ** 2],
                 [96 ** 2, 1e5 ** 2]]
COCO_AREA_LBL = ['all', 'small', 'medium', 'large']
SIZE_KEY = {'verytiny': 'vt', 'tiny': 't', 'small': 's', 'medium': 'm',
            'large': 'l'}
PROTOCOLS = {'aitod': (AITOD_AREA_RNG, AITOD_AREA_LBL),
             'coco': (COCO_AREA_RNG, COCO_AREA_LBL)}

# --------------------------------------------------------------------------
# Speed change of 1 Dec 2026 (results identical, checked bit for bit by
# aitod/check_speedups.py):
#   * the detections go to loadRes() as an in-memory list built exactly like
#     CocoMetric.results2json() (no JSON file written and read back);
#   * COCOeval.evaluate() runs its per-(image, class) work in forked worker
#     processes, one task per (class, chunk of images), and the results are
#     put back in pycocotools' own order (class, area range, image), which
#     is what accumulate() indexes. accumulate() itself is unchanged.
# AITOD_EVAL_PROCS=1 runs the original single-process evaluate().
# --------------------------------------------------------------------------
_PAR = {'ev': None}


def _eval_procs() -> int:
    env = os.environ.get('AITOD_EVAL_PROCS')
    if env:
        return max(1, int(env))
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(16, n))


def _eval_task(task):
    """Worker: computeIoU + evaluateImg for one class and a chunk of
    images (the COCOeval object is inherited through fork)."""
    ev = _PAR['ev']
    cat_id, img_ids = task
    p = ev.params
    max_det = p.maxDets[-1]
    ev.ious = {(img_id, cat_id): ev.computeIoU(img_id, cat_id)
               for img_id in img_ids}
    return [[ev.evaluateImg(img_id, cat_id, area_rng, max_det)
             for img_id in img_ids] for area_rng in p.areaRng]


def evaluate_parallel(ev, nproc: int) -> None:
    """Same result as ev.evaluate() (pycocotools 2.0.7, bbox)."""
    tic = time.time()
    print('Running per image evaluation...')
    p = ev.params
    if p.useSegm is not None:
        p.iouType = 'segm' if p.useSegm == 1 else 'bbox'
        print('useSegm (deprecated) is not None. Running {} evaluation'
              .format(p.iouType))
    print('Evaluate annotation type *{}*'.format(p.iouType))
    assert p.iouType == 'bbox', p.iouType
    p.imgIds = list(np.unique(p.imgIds))
    if p.useCats:
        p.catIds = list(np.unique(p.catIds))
    p.maxDets = sorted(p.maxDets)
    ev.params = p
    ev._prepare()
    cat_ids = p.catIds if p.useCats else [-1]
    n_img = len(p.imgIds)
    n_chunks = max(1, min(n_img, math.ceil(4 * nproc / len(cat_ids))))
    size = max(1, math.ceil(n_img / n_chunks))
    starts = list(range(0, n_img, size))
    tasks = [(c, p.imgIds[s:s + size]) for c in cat_ids for s in starts]
    _PAR['ev'] = ev
    try:
        with multiprocessing.get_context('fork').Pool(
                min(nproc, len(tasks))) as pool:
            res = pool.map(_eval_task, tasks, chunksize=1)
    finally:
        _PAR['ev'] = None
    eval_imgs = []
    n_s = len(starts)
    for ci in range(len(cat_ids)):
        for ai in range(len(p.areaRng)):
            for k in range(n_s):
                eval_imgs.extend(res[ci * n_s + k][ai])
    ev.evalImgs = eval_imgs
    ev.ious = {}   # (not needed by accumulate(); kept in the workers)
    ev._paramsEval = copy.deepcopy(ev.params)
    print('DONE (t={:0.2f}s, {} processes).'.format(time.time() - tic,
                                                   min(nproc, len(tasks))))


@METRICS.register_module()
class AITODCocoMetric(CocoMetric):

    def __init__(self, *args, max_dets: Sequence[int] = (1, 100, 1500),
                 size_protocol: str = 'aitod', **kwargs) -> None:
        kwargs.setdefault('metric', 'bbox')
        super().__init__(*args, **kwargs)
        assert self.metrics == ['bbox'], 'AITODCocoMetric supports bbox only'
        self.max_dets = sorted(int(m) for m in max_dets)
        assert size_protocol in PROTOCOLS, size_protocol
        self.size_protocol = size_protocol
        self.area_rng, self.area_lbl = PROTOCOLS[size_protocol]

    def _size_keys(self):
        return [f'mAP_{SIZE_KEY[lbl]}' for lbl in self.area_lbl[1:]]

    # ------------------------------------------------------------------
    @staticmethod
    def _mean(s):
        s = s[s > -1]
        return float(np.mean(s)) if s.size else -1.0

    def _summarize(self, coco_eval):
        p = coco_eval.params
        prec = coco_eval.eval['precision']   # [T, R, K, A, M]
        rec = coco_eval.eval['recall']       # [T, K, A, M]
        m_last = len(p.maxDets) - 1
        a = {lbl: i for i, lbl in enumerate(p.areaRngLbl)}
        t50 = int(np.where(np.isclose(p.iouThrs, 0.5))[0][0])
        t75 = int(np.where(np.isclose(p.iouThrs, 0.75))[0][0])
        stats = OrderedDict()
        stats['mAP'] = self._mean(prec[:, :, :, a['all'], m_last])
        stats['mAP_50'] = self._mean(prec[t50, :, :, a['all'], m_last])
        stats['mAP_75'] = self._mean(prec[t75, :, :, a['all'], m_last])
        for lbl in p.areaRngLbl[1:]:
            stats[f'mAP_{SIZE_KEY[lbl]}'] = self._mean(
                prec[:, :, :, a[lbl], m_last])
        for mi, md in enumerate(p.maxDets):
            stats[f'AR_{md}'] = self._mean(rec[:, :, a['all'], mi])
        return stats

    # ------------------------------------------------------------------
    def bbox_json_results(self, preds) -> list:
        """The list CocoMetric.results2json() writes to <prefix>.bbox.json
        (same keys, same Python values; JSON keeps floats exactly), built
        in memory."""
        out = []
        for idx, result in enumerate(preds):
            image_id = result.get('img_id', idx)
            labels = result['labels']
            bboxes = result['bboxes']
            scores = result['scores']
            for i, label in enumerate(labels):
                data = dict()
                data['image_id'] = image_id
                data['bbox'] = self.xyxy2xywh(bboxes[i])
                data['score'] = float(scores[i])
                data['category_id'] = self.cat_ids[label]
                out.append(data)
        return out

    @staticmethod
    def run_evaluate(coco_eval) -> None:
        nproc = _eval_procs()
        if nproc <= 1:
            coco_eval.evaluate()
            return
        try:
            evaluate_parallel(coco_eval, nproc)
        except Exception as e:     # never lose an evaluation to this
            MMLogger.get_current_instance().warning(
                f'parallel evaluation failed ({type(e).__name__}: {e}); '
                'running the standard single-process evaluate()')
            coco_eval.evaluate()

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()
        gts, preds = zip(*results)
        tmp_dir = None
        in_memory = self.outfile_prefix is None and \
            os.environ.get('AITOD_EVAL_JSON_FILE', '0') != '1'
        if self.outfile_prefix is None and not in_memory:
            tmp_dir = tempfile.TemporaryDirectory()
            outfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            outfile_prefix = self.outfile_prefix
        assert self._coco_api is not None, 'ann_file is required'
        if getattr(self, 'cat_ids', None) is None:
            self.cat_ids = self._coco_api.get_cat_ids(
                cat_names=self.dataset_meta['classes'])
        if getattr(self, 'img_ids', None) is None:
            self.img_ids = self._coco_api.get_img_ids()

        if in_memory:
            predictions = self.bbox_json_results(preds)
        else:
            result_files = self.results2json(preds, outfile_prefix)
            predictions = None
        eval_results = OrderedDict()
        names = [self._coco_api.loadCats(c)[0]['name'] for c in self.cat_ids]
        try:
            if predictions is None:
                predictions = load(result_files['bbox'])
            if len(predictions) == 0:
                raise IndexError
            coco_dt = self._coco_api.loadRes(predictions)
        except IndexError:
            logger.error('No detections at all -> every AP is 0.')
            for k in ['mAP', 'mAP_50', 'mAP_75'] + self._size_keys() + \
                    [f'AR_{m}' for m in self.max_dets]:
                eval_results[f'bbox_{k}'] = 0.0
            for n in names:
                eval_results[f'{n}_precision'] = 0.0
                eval_results[f'{n}_AP50'] = 0.0
            if tmp_dir is not None:
                tmp_dir.cleanup()
            return eval_results

        coco_eval = COCOeval(self._coco_api, coco_dt, 'bbox')
        coco_eval.params.catIds = self.cat_ids
        coco_eval.params.imgIds = self.img_ids
        coco_eval.params.maxDets = list(self.max_dets)
        coco_eval.params.iouThrs = self.iou_thrs
        coco_eval.params.areaRng = [list(r) for r in self.area_rng]
        coco_eval.params.areaRngLbl = list(self.area_lbl)
        self.run_evaluate(coco_eval)
        coco_eval.accumulate()
        stats = self._summarize(coco_eval)

        lines = [f'{self.size_protocol.upper()} evaluation '
                 f'(maxDets={self.max_dets[-1]}):']
        for k, v in stats.items():
            lines.append(f'  {k:8s} = {v:.4f}')
        logger.info('\n'.join(lines))

        if self.classwise:
            prec = coco_eval.eval['precision']
            t50 = int(np.where(np.isclose(coco_eval.params.iouThrs, 0.5))[0][0])
            rows = [['category', 'AP', 'AP50'] +
                    [k.replace('mAP', 'AP') for k in self._size_keys()] +
                    ['#GT']]
            for k, (cid, n) in enumerate(zip(self.cat_ids, names)):
                ap = self._mean(prec[:, :, k, 0, -1])
                ap50 = self._mean(prec[t50, :, k, 0, -1])
                sizes = [self._mean(prec[:, :, k, ai, -1])
                         for ai in range(1, len(self.area_lbl))]
                n_gt = len(self._coco_api.getAnnIds(catIds=[cid]))
                eval_results[f'{n}_precision'] = round(ap, 4)
                eval_results[f'{n}_AP50'] = round(ap50, 4)
                rows.append([n] + [f'{v:.3f}' for v in [ap, ap50] + sizes]
                            + [str(n_gt)])
            logger.info('\n' + AsciiTable(rows).table)

        for k, v in stats.items():
            eval_results[f'bbox_{k}'] = round(v, 4)
        logger.info('bbox_mAP_copypaste: ' + ' '.join(
            f'{stats[k]:.3f}' for k in ['mAP', 'mAP_50', 'mAP_75'] +
            self._size_keys()))
        if tmp_dir is not None:
            tmp_dir.cleanup()
        return eval_results
