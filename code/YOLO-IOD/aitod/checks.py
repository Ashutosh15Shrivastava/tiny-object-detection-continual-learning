"""Readiness checks.

  python -m aitod.checks --env-only   # after creating the environment
  python -m aitod.checks --light      # env, files, data only (fast)
  python -m aitod.checks              # everything (run/check_ready.sh):
                                      # also the model dry runs with all
                                      # switches OFF and ON

The full check builds every kind of model used by the pipeline on the CPU,
pushes a few real AI-TOD images through the real training pipelines and
computes the training losses once. It catches the errors that made the
earlier attempts fail (wrong library versions, broken data pipeline, missing
files) before anything is put in the queue.
"""
import argparse
import glob
import os
import re
import os.path as osp
import random
import shutil
import sys
import tempfile
import time
import traceback

from aitod.common import (CLIP_DIR, DATASET_ROOT, OUTPUTS_DIR, PROJECT_ROOT,
                          REPO_DIR, YOLOW_CKPT, atomic_write_json,
                          is_valid_torch_file, load_json)

EXPECTED = {
    'torch': '2.0.1', 'torchvision': '0.15.2', 'mmcv': '2.0.0',
    'mmdet': '3.0.0', 'mmengine': '0.10.3', 'transformers': '4.36.2',
    'albumentations': '1.3.1', 'numpy': '1.26', 'timm': '0.6.13',
}
RESULTS = []


def check(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            print(f'\n--- CHECK: {name}', flush=True)
            try:
                msg = fn(*a, **k)
                RESULTS.append((name, True, msg or ''))
                print(f'    PASS ({time.time() - t0:.0f}s) {msg or ""}',
                      flush=True)
                return True
            except Exception as e:
                traceback.print_exc()
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                print(f'    FAIL: {type(e).__name__}: {e}', flush=True)
                return False
        return run
    return deco


# ==========================================================================
@check('python version is 3.10')
def c_python():
    v = sys.version_info
    assert (v.major, v.minor) == (3, 10), f'python {sys.version}'
    return sys.executable


@check('library versions match the pinned set')
def c_versions():
    import importlib
    bad, got = [], {}
    for mod, want in EXPECTED.items():
        m = importlib.import_module(mod)
        got[mod] = m.__version__
        if not m.__version__.startswith(want):
            bad.append(f'{mod} {m.__version__} (want {want})')
    assert not bad, '; '.join(bad)
    return ', '.join(f'{k}={v}' for k, v in got.items())


@check('PyTorch is the CUDA 11.8 build; mmcv compiled ops load')
def c_torch_cuda():
    import torch
    assert torch.version.cuda and torch.version.cuda.startswith('11.8'), \
        f'torch built for CUDA {torch.version.cuda}'
    from mmcv.ops import batched_nms  # noqa: F401  (needs mmcv._ext)
    import mmcv
    assert hasattr(mmcv, '__version__')
    return f'torch CUDA build {torch.version.cuda}; cuda available here: ' \
           f'{torch.cuda.is_available()} (False is normal on login node)'


@check('yolo_world, vendored mmyolo and aitod import')
def c_imports():
    import mmyolo
    import yolo_world  # noqa: F401
    from mmengine.registry import init_default_scope
    init_default_scope('mmyolo')
    p = osp.realpath(mmyolo.__file__)
    assert osp.realpath(REPO_DIR) in p, \
        f'mmyolo is imported from {p}, expected the copy in YOLO-IOD/' \
        'third_party/mmyolo (install it with pip -e)'
    from mmyolo.registry import TRANSFORMS
    import mmdet.registry as mr
    assert mr.METRICS.get('AITODCocoMetric') is not None
    assert TRANSFORMS.get('RandomLoadTextUnknown') is not None
    import aitod.cpr_unknown, aitod.pseudo_label, aitod.train  # noqa
    import aitod.evaluate, aitod.summarize, aitod.pipeline  # noqa
    import sklearn, pycocotools, cv2  # noqa: F401
    return f'mmyolo from {osp.dirname(p)}'


@check('albumentations works with the mmdet Albu transform')
def c_albu():
    import numpy as np
    from mmengine.registry import init_default_scope
    from mmyolo.registry import TRANSFORMS
    init_default_scope('mmyolo')
    t = TRANSFORMS.build(dict(
        type='mmdet.Albu', transforms=[dict(type='Blur', p=1.0)],
        bbox_params=dict(type='BboxParams', format='pascal_voc',
                         label_fields=['gt_bboxes_labels',
                                       'gt_ignore_flags']),
        keymap={'img': 'image', 'gt_bboxes': 'bboxes'}))
    from mmdet.structures.bbox import HorizontalBoxes
    res = t({'img': np.zeros((64, 64, 3), np.uint8),
             'gt_bboxes': HorizontalBoxes(np.array([[1, 1, 20, 20]],
                                                   np.float32)),
             'gt_bboxes_labels': np.array([0]),
             'gt_ignore_flags': np.array([False]),
             'img_path': 'x.png', 'img_shape': (64, 64)})
    assert res is not None
    return 'ok (this is the step that broke the earlier attempt)'


# ==========================================================================
@check('pre-trained weights present and complete')
def c_weights():
    assert is_valid_torch_file(YOLOW_CKPT), \
        f'{YOLOW_CKPT} missing or incomplete -> run setup/03_download_weights.sh'
    need = ['config.json', 'tokenizer_config.json', 'vocab.json',
            'merges.txt']
    miss = [f for f in need if not osp.isfile(osp.join(CLIP_DIR, f))]
    has_w = any(osp.isfile(osp.join(CLIP_DIR, f)) for f in
                ['pytorch_model.bin', 'model.safetensors'])
    assert not miss and has_w, f'CLIP folder {CLIP_DIR} incomplete: {miss}'
    return f'{osp.basename(YOLOW_CKPT)} ' \
           f'{osp.getsize(YOLOW_CKPT) / 1e9:.2f} GB, CLIP ok'


@check('CLIP text model loads offline')
def c_clip():
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    tok = AutoTokenizer.from_pretrained(CLIP_DIR)
    m = CLIPTextModelWithProjection.from_pretrained(CLIP_DIR)
    out = m(**tok(text=['vehicle', 'storage tank'], return_tensors='pt',
                  padding=True)).text_embeds
    assert tuple(out.shape) == (2, 512), out.shape
    return 'text embedding shape (2, 512)'


# ==========================================================================
@check('AI-TOD dataset: annotations + every image present, sample decodes')
def c_dataset(n_decode=200):
    import cv2
    from aitod.prepare_data import find_annotation, index_images
    idx = index_images(DATASET_ROOT)
    msgs = []
    for split in ['train', 'val']:
        ann = load_json(find_annotation(DATASET_ROOT,
                                        f'aitod_{split}_v2.json'))
        names = [im['file_name'] for im in ann['images']]
        miss = [n for n in names if n not in idx]
        assert not miss, f'{len(miss)} {split} images missing, e.g. {miss[:3]}'
        rnd = random.Random(0)
        for im in rnd.sample(ann['images'], min(n_decode, len(names))):
            p = osp.join(idx[im['file_name']][0], im['file_name'])
            img = cv2.imread(p)
            assert img is not None, f'cannot decode {p}'
            assert img.shape[:2] == (im['height'], im['width']), \
                f'{p}: size {img.shape[:2]} != annotation'
        msgs.append(f'{split}: {len(names)} images')
    for f in ['aitod_test_v1.json', 'aitod_train_v1.json']:
        find_annotation(DATASET_ROOT, f)
    return ', '.join(msgs) + f' (decoded {n_decode} per split)'


@check('project files: Linux line endings, folders, config.env')
def c_files():
    bad = []
    pats = ['*.sh', '*.sbatch', '*.env', 'run/*', 'setup/*',
            'YOLO-IOD/aitod/*.py']
    for pat in pats:
        for f in glob.glob(osp.join(PROJECT_ROOT, pat)):
            if osp.isfile(f) and b'\r\n' in open(f, 'rb').read():
                bad.append(osp.relpath(f, PROJECT_ROOT))
    assert not bad, 'Windows line endings (CRLF) in: ' + ', '.join(
        sorted(set(bad))) + ' -> run: sed -i "s/\\r$//" <file>'
    assert osp.isdir(osp.join(PROJECT_ROOT, 'logs')), 'logs/ folder missing'
    for sbf in ('run_all.sbatch',):
        sb = open(osp.join(PROJECT_ROOT, 'run', sbf)).read()
        chd = re.findall(r'^#SBATCH --chdir=(\S+)', sb, re.M)
        assert not chd or chd[0] == PROJECT_ROOT, \
            f'{sbf} --chdir does not match PROJECT_ROOT in config.env'
    st = os.statvfs(PROJECT_ROOT)
    free = st.f_bavail * st.f_frsize / 1e9
    assert free > 300, f'only {free:.0f} GB free (need ~300 GB)'
    return f'{free:.0f} GB free'


# ==========================================================================
@check('memory-safe assigner gives identical results to the original')
def c_assigner():
    import torch
    import torch.nn.functional as F
    import yolo_world  # noqa: F401
    from mmyolo.models.task_modules.assigners import utils as mu
    from mmyolo.registry import TASK_UTILS
    import yolo_world.models.assigner.utils as yu

    def ref_mask(topk_idxs, num_priors):     # original implementation
        return F.one_hot(topk_idxs, num_priors).sum(axis=-2)

    torch.manual_seed(0)
    B, G, P, C = 3, 9, 300, 5
    priors = torch.rand(P, 4) * 200
    priors[:, 2:] = 8
    pb = torch.rand(B, P, 4) * 150
    pb[..., 2:] = pb[..., :2] + 5 + torch.rand(B, P, 2) * 40
    ps = torch.rand(B, P, C)
    gb = torch.rand(B, G, 4) * 150
    gb[..., 2:] = gb[..., :2] + 5 + torch.rand(B, G, 2) * 40
    gl = torch.randint(0, C, (B, G, 1)).float()
    pad = torch.ones(B, G, 1)
    pad[0, -3:] = 0
    gs = torch.rand(B, G, 1)
    checked = []
    for typ, extra in [('BatchTaskAlignedAssigner', []),
                       ('BatchTaskAlignedScoreAssigner', [gs]),
                       ('BatchTaskAlignedScoreV2Assigner', [gs])]:
        a = TASK_UTILS.build(dict(type=typ, num_classes=C, use_ciou=True,
                                  topk=10, alpha=0.5, beta=6.0, eps=1e-9))
        mod = sys.modules[type(a).__module__]
        saved = mod.topk_candidates_mask
        mod.topk_candidates_mask = ref_mask
        ref = a._forward_impl(pb, ps, priors, gl, gb, *extra, pad)
        mod.topk_candidates_mask = saved
        old = (mu._ASSIGN_MAX_ELEMENTS, yu._ASSIGN_MAX_ELEMENTS)
        mu._ASSIGN_MAX_ELEMENTS = yu._ASSIGN_MAX_ELEMENTS = 0  # force chunks
        new = a(pb, ps, priors, gl, gb, *extra, pad)
        mu._ASSIGN_MAX_ELEMENTS, yu._ASSIGN_MAX_ELEMENTS = old
        for k in ref:
            assert torch.allclose(ref[k].float(), new[k].float(),
                                  atol=1e-6), f'{typ}: {k} differs'
        checked.append(typ)
    return 'identical for ' + ', '.join(checked)


@check('AI-TOD metric gives AP=1 for perfect and AP=0 for wrong boxes')
def c_metric(tmp):
    import numpy as np
    import yolo_world  # noqa: F401
    from mmdet.registry import METRICS
    gt = {'images': [{'id': i, 'file_name': f'{i}.png', 'width': 800,
                      'height': 800} for i in (1, 2)],
          'categories': [{'id': 1, 'name': 'vehicle'},
                         {'id': 2, 'name': 'ship'}],
          'annotations': []}
    aid = 0
    for img in (1, 2):
        for k in range(40):
            aid += 1
            x, y = 15 * k + 3, 100 * img
            w, h = (6, 6) if k % 2 else (12, 10)
            gt['annotations'].append(
                {'id': aid, 'image_id': img, 'category_id': 1 + k % 2,
                 'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0})
    path = osp.join(tmp, 'metric_gt.json')
    atomic_write_json(gt, path)
    m = METRICS.build(dict(type='mmdet.AITODCocoMetric', ann_file=path,
                           classwise=True))
    m.dataset_meta = {'classes': ('vehicle', 'ship')}

    def preds(shift):
        res = []
        for img in (1, 2):
            anns = [a for a in gt['annotations'] if a['image_id'] == img]
            # shift DOWN (off the row of objects) so no box can land on
            # another ground-truth box
            b = np.array([[a['bbox'][0], a['bbox'][1] + shift,
                           a['bbox'][0] + a['bbox'][2],
                           a['bbox'][1] + a['bbox'][3] + shift] for a in anns],
                         np.float32)
            res.append(({'img_id': img, 'width': 800, 'height': 800},
                        {'img_id': img, 'bboxes': b,
                         'scores': np.linspace(0.9, 0.5, len(anns)),
                         'labels': np.array([a['category_id'] - 1
                                             for a in anns])}))
        return res
    good = m.compute_metrics(preds(0))
    m.cat_ids = None
    m.img_ids = None
    bad = m.compute_metrics(preds(50))
    assert abs(good['bbox_mAP'] - 1.0) < 1e-6, good
    assert bad['bbox_mAP'] < 1e-6, bad
    assert good['bbox_mAP_vt'] > 0.99 and good['bbox_mAP_t'] > 0.99, good
    return f'perfect={good["bbox_mAP"]}, wrong={bad["bbox_mAP"]}'


# ==========================================================================
def _build_ds(cfg_ds):
    from mmengine.registry import init_default_scope
    from mmyolo.registry import DATASETS
    init_default_scope('mmyolo')
    return DATASETS.build(cfg_ds)


def _loss(model, samples, collate):
    from mmengine.dataset import COLLATE_FUNCTIONS
    import torch
    batch = COLLATE_FUNCTIONS.get(collate)(samples)
    model.train()
    data = model.data_preprocessor(batch, True)
    losses = model._run_forward(data, mode='loss')
    total = 0.0
    for k, v in losses.items():
        val = sum(x.sum() for x in v) if isinstance(v, list) else v.sum()
        assert torch.isfinite(val).all(), f'loss {k} is {val}'
        total += float(val)
    return total, sorted(losses.keys())


@check('full CPU dry run: data prep, configs, datasets, all model kinds, '
       'losses, merge, prediction')
def c_dry_run(tmp):
    return _dry_run(tmp, improve=None)


def _dry_run(tmp, improve=None):
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner.checkpoint import load_checkpoint
    from mmyolo.registry import MODELS
    import yolo_world  # noqa: F401
    from aitod.gen_configs import config_values_for, write_config
    from aitod.merge_weights import merge
    from aitod.prepare_data import prepare
    init_default_scope('mmyolo')
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    data_dir = osp.join(tmp, 'data')
    prepare(data_dir, smoke=True, settings=['joint', 'c4_4', 'c2_2_2_2',
                                            'loco4_4'])
    man = load_json(osp.join(data_dir, 'c4_4', 'manifest.json'))
    jman = load_json(osp.join(data_dir, 'joint', 'manifest.json'))
    st0 = man['stages'][0]
    # ---- fake CPR output (real format) ----
    d0 = load_json(st0['train_json'])
    max_cat = max(c['id'] for c in d0['categories'])
    d0['categories'] += [{'id': max_cat + 1, 'name': 'unknown_0'},
                         {'id': max_cat + 2, 'name': 'unknown_1'}]
    extra = []
    for i, a in enumerate(d0['annotations'][:6]):
        b = dict(a)
        b['id'] = 10 ** 7 + i
        b['category_id'] = max_cat + 1 + i % 2
        b['bbox'] = [a['bbox'][0] + 30, a['bbox'][1] + 30] + a['bbox'][2:]
        extra.append(b)
    d0['annotations'] += extra
    cpr = osp.join(tmp, 'cpr')
    os.makedirs(cpr, exist_ok=True)
    atomic_write_json(d0, osp.join(cpr, 'cls_out.json'))
    cls = [c['name'] for c in d0['categories']]
    atomic_write_json([[c] for c in cls], osp.join(cpr, 'cls_txt.json'))
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    tok = AutoTokenizer.from_pretrained(CLIP_DIR)
    tm = CLIPTextModelWithProjection.from_pretrained(CLIP_DIR)
    with torch.no_grad():
        e = tm(**tok(text=['tree', 'building'], return_tensors='pt',
                     padding=True)).text_embeds
    e = e / e.norm(dim=-1, keepdim=True)
    torch.save({'unknown_0': e[0].float(), 'unknown_1': e[1].float()},
               osp.join(cpr, 'centers.pt'))
    # ---- configs ----
    cdir = osp.join(tmp, 'configs')
    small = dict(per_gpu=2, accum=1,
                 hp_override=dict(max_epochs=2, close_mosaic_epochs=1,
                                  val_interval=1))
    if improve:
        small.update(improve=improve, iks_target=0.5)
    base_p = config_values_for('base', man, 0, dict(
        classes=cls, train_ann=osp.join(cpr, 'cls_out.json'),
        train_texts=osp.join(cpr, 'cls_txt.json'),
        centers=osp.join(cpr, 'centers.pt'), num_known=len(st0['classes']),
        load_from=YOLOW_CKPT, importance=None, **small))
    base_cfg = write_config(osp.join(cdir, 'base.py'), 'base', 'c4_4', 0,
                            base_p)
    teach_cfg = write_config(osp.join(cdir, 'teacher.py'), 'teacher', 'c4_4',
                             1, config_values_for('teacher', man, 1, dict(
                                 load_from=YOLOW_CKPT, **small)))
    joint_cfg = write_config(osp.join(cdir, 'joint.py'), 'joint', 'joint',
                             0, config_values_for('joint', jman, 0, dict(
                                 load_from=YOLOW_CKPT, **small)))
    # pseudo-labelled file (real format: GT score 1.0 + one pseudo box)
    d1 = load_json(man['stages'][1]['train_json'])
    for a in d1['annotations']:
        a['score'] = 1.0
    if d1['annotations']:
        b = dict(d1['annotations'][0])
        b.update(id=10 ** 7, category_id=1, score=0.3,
                 bbox=[b['bbox'][0] + 20, b['bbox'][1] + 20] + b['bbox'][2:])
        d1['annotations'].append(b)
    ps = osp.join(tmp, 'train_part1_ps.json')
    atomic_write_json(d1, ps)
    msgs = []
    # ---- base model ----
    cfg = Config.fromfile(base_cfg)
    ds = _build_ds(cfg.train_dataloader.dataset)
    samples = [ds[i] for i in range(2)]
    model = MODELS.build(cfg.model)
    load_checkpoint(model, YOLOW_CKPT, map_location='cpu', strict=False,
                    logger='silent')
    tot, keys = _loss(model, samples, 'yolow_collate')
    msgs.append(f'base loss {tot:.2f}')
    assert any('unknown' in k for k in keys), keys
    base_ck = osp.join(tmp, 'base.pth')
    torch.save({'state_dict': model.state_dict(), 'meta': {}}, base_ck)
    vds = _build_ds(cfg.val_dataloader.dataset)
    _ = vds[0]
    del model
    # ---- current-stage teacher ----
    cfg = Config.fromfile(teach_cfg)
    ds = _build_ds(cfg.train_dataloader.dataset)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, YOLOW_CKPT, map_location='cpu', strict=False,
                    logger='silent')
    tot, _k = _loss(model, [ds[i] for i in range(2)], 'yolow_collate')
    msgs.append(f'teacher loss {tot:.2f}')
    teach_ck = osp.join(tmp, 'teacher.pth')
    torch.save({'state_dict': model.state_dict(), 'meta': {}}, teach_ck)
    del model
    # ---- joint ----
    cfg = Config.fromfile(joint_cfg)
    ds = _build_ds(cfg.train_dataloader.dataset)
    _ = [ds[i] for i in range(2)]
    msgs.append('joint pipeline ok')
    # ---- merge + incremental (YOLOIODDetector, CAKD) ----
    merged = osp.join(tmp, 'task_init.pth')
    merge(base_ck, teach_ck, merged)
    task_p = config_values_for('task', man, 1, dict(
        load_from=merged, train_ann=ps, ori_cfg=base_cfg, ori_ckpt=base_ck,
        cur_cfg=teach_cfg, cur_ckpt=teach_ck, importance=None, **small))
    task_cfg = write_config(osp.join(cdir, 'task.py'), 'task', 'c4_4', 1,
                            task_p)
    cfg = Config.fromfile(task_cfg)
    ds = _build_ds(cfg.train_dataloader.dataset)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, merged, map_location='cpu', strict=False,
                    logger='silent')
    tot, keys = _loss(model, [ds[i] for i in range(2)],
                      'yolow_collate_score')
    assert any('distill' in k for k in keys), keys
    msgs.append(f'incremental (CAKD) loss {tot:.2f}')
    # ---- prediction path used by evaluation / pseudo labels ----
    sys.path.insert(0, osp.join(REPO_DIR, 'script'))
    from inference import inference_detector
    model.cfg = cfg
    model.eval()
    vman = man['stages'][1]
    img0 = load_json(vman['val_json'])['images'][0]['file_name']
    res = inference_detector(model, osp.join(man['val_img_dir'], img0),
                             load_json(vman['texts_stage']))
    msgs.append(f'prediction ok ({len(res.pred_instances)} boxes)')
    return '; '.join(msgs)




# ==========================================================================
# BTPYOLOAITOD: checks of the improvement code
# ==========================================================================
@check('improvement code: assigner options, NWD, tiny boxes, warm-up, RFS, '
       'B1/B2/B3 helpers')
def c_improvement_units():
    import types
    import numpy as np
    import torch
    import yolo_world  # noqa: F401
    from mmyolo.registry import TASK_UTILS
    import yolo_world.models.assigner.utils as yu
    from yolo_world.datasets.rfs_dataset import (repeat_factors,
                                                 repeated_indices)
    from yolo_world.engine.hooks.stage_warmup_hook import \
        StageWarmupParamSchedulerHook
    from yolo_world.engine.runner import iks_adaptive
    from yolo_world.models.detectors.yolo_iod import YOLOIODDetector
    from aitod.pseudo_label import adaptive_thresholds
    msgs = []
    torch.manual_seed(0)
    B, G, P, C = 2, 7, 400, 4
    xs = torch.arange(20).float() * 8 + 4
    grid = torch.stack(torch.meshgrid(xs, xs, indexing='xy'), -1).reshape(
        -1, 2)
    priors = torch.cat([grid, torch.full((P, 2), 8.0)], 1)
    pb = torch.rand(B, P, 4) * 120
    pb[..., 2:] = pb[..., :2] + 3 + torch.rand(B, P, 2) * 30
    ps = torch.rand(B, P, C)
    gb = torch.rand(B, G, 4) * 120
    gb[..., 2:] = gb[..., :2] + 10 + torch.rand(B, G, 2) * 30
    # one very tiny box (2 x 2 px) between grid points -> no candidate
    gb[0, 0] = torch.tensor([9.0, 9.0, 11.0, 11.0])
    gl = torch.randint(0, C, (B, G, 1)).float()
    pad = torch.ones(B, G, 1)
    gs = torch.rand(B, G, 1)
    for typ, extra in [('BatchTaskAlignedAssigner', []),
                       ('BatchTaskAlignedScoreV2Assigner', [gs])]:
        kw = dict(type=typ, num_classes=C, use_ciou=True, topk=10,
                  alpha=0.5, beta=6.0, eps=1e-9)
        ref = TASK_UTILS.build(kw)(pb, ps, priors, gl, gb, *extra, pad)
        same = TASK_UTILS.build(dict(kw, nwd_cfg=dict(weight=0.0,
                                                      constant=12.8)))(
            pb, ps, priors, gl, gb, *extra, pad)
        for k in ref:
            assert torch.equal(ref[k], same[k]), f'{typ} nwd w=0: {k}'
        tiny = TASK_UTILS.build(dict(kw, tiny_cfg=dict(k=4)))(
            pb, ps, priors, gl, gb, *extra, pad)
        a = TASK_UTILS.build(kw)
        a._priors_full = priors
        isin = yu.select_candidates_in_gts(priors[:, :2], gb)
        assert isin[0, 0].sum() == 0, 'test box should have no candidate'
        added = yu.add_tiny_candidates(isin, priors, gb, pad, 4)
        assert added[0, 0].sum() == 4 and torch.equal(added[:, 1:],
                                                      isin[:, 1:])
        nwd = TASK_UTILS.build(dict(kw, nwd_cfg=dict(weight=0.5,
                                                     constant=12.8)))(
            pb, ps, priors, gl, gb, *extra, pad)
        assert all(torch.isfinite(v.float()).all() for v in nwd.values())
        _ = tiny
    # NWD against a direct formula
    p = torch.tensor([[[10., 10., 16., 16.], [11., 11., 17., 17.]]])
    g = torch.tensor([[[10., 10., 16., 16.]]])
    n = yu.nwd_overlaps(p, g, 12.8)
    want = np.exp(-np.sqrt(2.0) / 12.8)
    assert abs(float(n[0, 0, 0]) - 1.0) < 1e-6 and \
        abs(float(n[0, 0, 1]) - want) < 1e-6, n
    msgs.append('assigners: options OFF/w=0 identical, NWD exact, tiny box '
                'gets 4 candidates')
    # A1 warm-up hook
    h = StageWarmupParamSchedulerHook(warmup_ratio=0.15,
                                      warmup_mim_iter=2000, max_epochs=20)
    grp = [{'lr': 1e-3} for _ in range(3)]
    runner = types.SimpleNamespace(
        train_dataloader=list(range(11)),
        train_loop=types.SimpleNamespace(max_epochs=20),
        optim_wrapper=types.SimpleNamespace(
            optimizer=types.SimpleNamespace(param_groups=grp)))
    h.before_train(runner)
    assert h.warmup_mim_iter == 33 and h.warmup_epochs == 0, \
        (h.warmup_mim_iter, h.warmup_epochs)
    runner.train_dataloader = list(range(5000))
    h.before_train(runner)
    assert h.warmup_mim_iter == 15000, h.warmup_mim_iter   # v1 value kept
    msgs.append('A1: 220-iteration stage -> 33, long stage unchanged')
    # A2
    f, cls = repeat_factors([{'a'}, {'a'}, {'a'}, {'a', 'b'}], 0.5, 4.0)
    assert abs(cls['b'][1] - np.sqrt(2.0)) < 1e-9 and f[3] == cls['b'][1]
    idx = repeated_indices(f, 0)
    assert idx == repeated_indices(f, 0) and idx.count(3) in (1, 2)
    msgs.append('A2 factors ok')
    # B1
    thr = adaptive_thresholds({'x': 40.0, 'y': 3.0}, {'x': 100, 'y': 30},
                              0.1, 0.05, 0.5)
    assert abs(thr['x'] - 0.16) < 1e-9 and abs(thr['y'] - 0.05) < 1e-9
    # B2
    rng = np.random.default_rng(0)
    imp = {f'l{i}': rng.gamma(0.5 + i, 1.0, (32, 16)) for i in range(4)}
    w = iks_adaptive.layer_weights(imp)
    cur = iks_adaptive.coverage_curves(imp)
    t = iks_adaptive.coverage(cur, w, 0.2, 0.8)
    K = iks_adaptive.solve_ratio(cur, w, t, 0.2, 0.5, 2.0, 0.8)
    assert abs(iks_adaptive.coverage(cur, w, K, 0.8) - t) < 1e-9
    # B3: total distillation weight unchanged, None = original
    preds = torch.randn(2, 50, 3)
    emb, emb_old = torch.randn(2, 50, 8), torch.randn(2, 50, 8)
    l0 = YOLOIODDetector.calc_cls_distill_loss(preds, emb, emb_old)
    l1 = YOLOIODDetector.calc_cls_distill_loss(preds, emb, emb_old,
                                               size_weight=None)
    assert torch.equal(l0, l1)
    boxes = torch.rand(2, 50, 4)
    boxes[..., 2:] = boxes[..., :2] + 0.2 + torch.rand(2, 50, 2)
    sw = YOLOIODDetector.size_weight(boxes, torch.full((50, 1), 8.0),
                                     dict(s_ref=32.0, gamma=1.0, w_max=4.0))
    assert float(sw.min()) >= 1.0 and float(sw.max()) <= 4.0
    r0 = YOLOIODDetector.loss_bbox_iou_kd(boxes, boxes + 0.05, preds[..., 0])
    r1 = YOLOIODDetector.loss_bbox_iou_kd(boxes, boxes + 0.05, preds[..., 0],
                                          size_weight=None)
    assert torch.equal(torch.as_tensor(r0), torch.as_tensor(r1))
    msgs.append('B1/B2/B3 helpers ok')
    return '; '.join(msgs)


@check('COCO protocol of the metric gives AP=1 for perfect boxes')
def c_metric_coco(tmp):
    import numpy as np
    import yolo_world  # noqa: F401
    from mmdet.registry import METRICS
    gt = {'images': [{'id': 1, 'file_name': '1.jpg', 'width': 640,
                      'height': 480}],
          'categories': [{'id': 1, 'name': 'person'},
                         {'id': 2, 'name': 'car'}],
          'annotations': [{'id': k + 1, 'image_id': 1,
                           'category_id': 1 + k % 2,
                           'bbox': [60 * k + 5, 50, 20 + 15 * k,
                                    20 + 10 * k],
                           'area': (20 + 15 * k) * (20 + 10 * k),
                           'iscrowd': 0} for k in range(8)]}
    path = osp.join(tmp, 'metric_coco_gt.json')
    atomic_write_json(gt, path)
    m = METRICS.build(dict(type='mmdet.AITODCocoMetric', ann_file=path,
                           classwise=True, max_dets=(1, 10, 100),
                           size_protocol='coco'))
    m.dataset_meta = {'classes': ('person', 'car')}
    b = np.array([[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2],
                   a['bbox'][1] + a['bbox'][3]] for a in gt['annotations']],
                 np.float32)
    res = m.compute_metrics([({'img_id': 1, 'width': 640, 'height': 480},
                              {'img_id': 1, 'bboxes': b,
                               'scores': np.linspace(0.9, 0.5, 8),
                               'labels': np.array([k % 2 for k in
                                                   range(8)])})])
    assert abs(res['bbox_mAP'] - 1.0) < 1e-6, res
    assert 'bbox_mAP_l' in res and 'bbox_mAP_vt' not in res, sorted(res)
    return f'mAP={res["bbox_mAP"]}, keys s/m/l present'


@check('V2 improvement code: C2 thresholds + cross-class NMS, C1 memory, '
       'C3 soft targets, C4 blending, DIOR names')
def c_v2_units():
    import torch
    from aitod.dior import text_name
    from aitod.interpolate_weights import blend
    from aitod.pseudo_label import kmeans_threshold
    from aitod.replay import build_memory, combine
    msgs = []
    # C2: noise cluster removed, never looser than the floor (v1 0.1)
    noise = [0.05 + 0.07 * (i % 10) / 10 for i in range(500)]
    good = [0.3 + 0.4 * (i % 10) / 10 for i in range(60)]
    t = kmeans_threshold(noise + good, 0.1, 0.5, 10)
    assert 0.15 < t < 0.35, t
    assert kmeans_threshold(noise, 0.1, 0.5, 10) == 0.1
    assert kmeans_threshold([0.4] * 3, 0.1, 0.5, 10) == 0.1
    from aitod.pseudo_label import agnostic_nms
    kept = agnostic_nms([(1, [0, 0, 10, 10], 'ship', 0.4),
                         (1, [1, 0, 11, 10], 'airplane', 0.3),
                         (1, [50, 50, 60, 60], 'ship', 0.2)], 0.65)
    assert [k[2] for k in kept] == ['ship', 'ship'], kept
    msgs.append(f'C2 thr {t:.3f}, cross-class NMS ok')
    # C1: 2 stages, memory only from images not in the current stage,
    # minimum per class, deterministic
    cats = [{'id': i, 'name': f'c{i}'} for i in (1, 2, 3)]
    im = lambda i: {'id': i, 'file_name': f'{i}.png', 'width': 8,   # noqa
                    'height': 8}
    s0 = {'images': [im(i) for i in range(1, 101)], 'categories': cats[:2],
          'annotations': [{'id': i, 'image_id': i, 'category_id':
                           1 if i <= 95 else 2, 'bbox': [0, 0, 2, 2]}
                          for i in range(1, 101)]}
    s1 = {'images': [im(i) for i in range(90, 151)], 'categories': cats,
          'annotations': [{'id': i, 'image_id': i, 'category_id': 3,
                           'bbox': [0, 0, 2, 2]} for i in range(90, 151)]}
    mem, st = build_memory([s0, s1], 1, 0.05, 3, 0)
    ids = {x['id'] for x in mem['images']}
    assert not ids & set(range(90, 151)), 'memory overlaps the stage'
    assert st['images_per_old_class']['c1'] >= 3 and \
        st['memory_images'] == 5, st
    assert (mem, st) == build_memory([s0, s1], 1, 0.05, 3, 0)
    c = combine(s1, mem)
    assert [a['id'] for a in c['annotations']] == list(
        range(1, len(c['annotations']) + 1))
    msgs.append(f"C1 memory {st['memory_images']} of pool "
                f"{st['pool_images']}")
    # C3: channels follow each image's text list
    from yolo_world.models.detectors.yolo_iod import YOLOIODDetector
    fake = type('F', (), {})()
    fake.class_names = ('a', 'b', 'x', 'y')
    fake.ori_num_classes = 2
    logits = torch.tensor([[[0.0, 2.0]], [[-2.0, 0.0]]])   # B=2, N=1
    soft, is_old = YOLOIODDetector.c3_soft_targets(
        fake, logits, {'texts': [['x', 'b', 'a', 'y'], ['a', 'y', 'b', 'x']]},
        4)
    sig = logits.sigmoid()
    assert torch.allclose(soft[0, 0, 1], sig[0, 0, 1]) and \
        torch.allclose(soft[0, 0, 2], sig[0, 0, 0])
    assert is_old[0, 0].tolist() == [False, True, True, False]
    assert is_old[1, 0].tolist() == [True, False, True, False]
    msgs.append('C3 channel mapping ok')
    # C4: blended where names/shapes match, teachers and ints untouched
    new = {'w': torch.ones(2), 'n': torch.tensor(3),
           'ori_model.w': torch.ones(2), 'only_new': torch.ones(1)}
    old = {'w': torch.zeros(2), 'n': torch.tensor(1),
           'ori_model.w': torch.zeros(2)}
    out, n, kept = blend(new, old, 0.25)
    assert n == 1 and torch.allclose(out['w'], torch.full((2,), 0.75))
    assert int(out['n']) == 3 and torch.equal(out['ori_model.w'],
                                               torch.ones(2))
    msgs.append('C4 blend ok')
    assert text_name('Expressway-toll-station') == 'expressway toll station'
    assert text_name('Golffield') == 'golf course'
    # 26 Nov: D2 (base on the standard loop), E0 (block only off 2 GPUs),
    # E1 (task flag), A6 (flip block) in the generated configs
    from aitod.gen_configs import write_config
    from aitod.common import IMPROVE as _IMP
    d = tempfile.mkdtemp()
    imp = dict(_IMP)
    imp.update(full_base=True, kd_gpu_norm=True, teacher_bn_eval=True,
               aerial_flip=True)
    base_p = dict(classes=['a', 'b', 'c'], classes_val=['a', 'b'],
                  num_known=2, centers='c.npy', ori_num=2, ori_cfg='o.py',
                  ori_ckpt='o.pth', cur_cfg='c.py', cur_ckpt='c.pth',
                  train_ann='t.json', train_img='i/', train_texts='x.json',
                  val_ann='v.json', val_img='i/', val_texts='x.json',
                  per_gpu=2, accum=1, load_from='w.pth', importance='i.pt',
                  improve=imp)
    txt = {}
    for kind, ng in (('base', 2), ('task', 2), ('task', 1)):
        f = write_config(osp.join(d, f'{kind}{ng}.py'), kind, 's', 1,
                         dict(base_p, num_gpus=ng))
        txt[(kind, ng)] = open(f).read()
    assert 'EpochBasedTrainGPSLoop' not in txt[('base', 2)], 'D2'
    assert 'A6 aerial_flip' in txt[('base', 2)], 'A6'
    assert "'teacher_bn_eval'] = True" in txt[('task', 2)], 'E1'
    assert 'gpu_norm' not in txt[('task', 2)], 'E0 must be absent on 2 GPUs'
    assert 'gpu_norm' in txt[('task', 1)], 'E0 must be present on 1 GPU'
    shutil.rmtree(d, ignore_errors=True)
    msgs.append('D2/E0/E1/A6 config blocks ok')
    return '; '.join(msgs)


@check('speed changes of 1 Dec 2026 give identical results '
       '(aitod/check_speedups.py)')
def c_speedups(tmp):
    from aitod import check_speedups as cs
    d = osp.join(tmp, 'speedups')
    os.makedirs(d, exist_ok=True)
    cs.RESULTS.clear()
    cs.run_all(d)
    bad = [f'{n}: {m}' for n, ok, m in cs.RESULTS if not ok]
    assert not bad, '; '.join(bad)
    return f'{len(cs.RESULTS)} groups identical'


@check('full CPU dry run with ALL improvement switches ON '
       '(A1 A2 A3 A3b A5 A6 B2 B3 C3 D1 D2 E0 E1 configs, all model kinds, '
       'losses)')
def c_dry_run_on(tmp):
    from aitod.common import IMPROVE
    imp = {k: True for k in IMPROVE}
    return _dry_run(osp.join(tmp, 'all_on'), improve=imp)


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env-only', action='store_true')
    ap.add_argument('--light', action='store_true',
                    help='no model dry runs (for the login node)')
    a = ap.parse_args()
    t0 = time.time()
    tmp = osp.join(OUTPUTS_DIR, '_readiness_check')
    if osp.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp, exist_ok=True)
    c_python()
    c_versions()
    c_torch_cuda()
    c_imports()
    c_albu()
    if not a.env_only:
        c_weights()
        c_clip()
        c_dataset()
        c_files()
        if not a.light:
            c_assigner()
            c_metric(tmp)
            c_improvement_units()
            c_v2_units()
            c_metric_coco(tmp)
            c_speedups(tmp)
            c_dry_run(tmp)
            c_dry_run_on(tmp)
    print('\n' + '=' * 70)
    for name, ok, msg in RESULTS:
        print(f'[{"PASS" if ok else "FAIL"}] {name}' +
              ('' if ok else f'\n        -> {msg}'))
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print('=' * 70)
    print(f'({time.time() - t0:.0f} s)')
    if n_fail == 0:
        print('RESULT: ALL CHECKS PASSED' + (
            ' (environment only)' if a.env_only else
            ' (light)' if a.light else
            ' -> next step: the GPU smoke test (run/smoke_test.sh)'))
        return 0
    print(f'RESULT: {n_fail} CHECK(S) FAILED -> NOT READY. Do not submit. '
          'Send the output above (or the log file) for fixing.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
