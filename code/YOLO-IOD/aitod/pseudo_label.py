"""CPR pseudo labels for an incremental stage (port of script/pseudo_label_sc.py).

The previous-stage model detects the OLD classes on the current stage's
training images. Detections with score > score_thr that do not overlap a
ground-truth box (IoU < iou_thr) are added as pseudo labels that keep their
confidence as 'score' (used by the Enhanced Pseudo-label Loss); ground-truth
boxes get score 1.0. Same rules and defaults as the original script; only the
paths are arguments.

BTPYOLOAITOD, improvement B1 (--adaptive): one threshold PER OLD CLASS
instead of the global --score-thr. The old model's detections of class c
(score >= min_thr) on the new stage's images give m_c, their mean score:
    tau_c = clip(base_thr * m_c / mean_k(m_k), min_thr, max_thr)
A class the old model is confident about gets a stricter threshold (fewer
noisy labels), a class it is unsure about a looser one (more of its objects
kept). On average the threshold stays at base_thr (= v1's 0.1). The kept
labels still carry their score, which the Enhanced Pseudo-label Loss uses as
weight. Thresholds and counts are written to <out>_stats.json.

BTPYOLOAITODV2, improvement C2 (--kmeans collect,floor,ceil,min_cand):
precision-first thresholds. Per old class c, the candidate scores
(>= collect, not overlapping ground truth) are split into two clusters
with 1-D k-means (k = 2, centres started at the lowest and highest score);
    tau_c = clip((centre_low + centre_high) / 2, floor, ceil)
With floor = v1's 0.1, C2 never keeps more boxes than v1 (it removes the
low-score cluster, which on AI-TOD is mostly false positives). Fewer than
min_cand candidates -> tau_c = floor. Existing annotations of the input
keep their 'score' if they have one (replay, C1: memory images already
carry the old model's pseudo-labels); ground truth without a score gets
1.0 as in v1.
"""
import math
import argparse
import os.path as osp
import sys
import warnings

from pycocotools.coco import COCO

from aitod.common import (REPO_DIR, apply_gpu_mem_cap, atomic_write_json,
                          load_json, log)

sys.path.insert(0, osp.join(REPO_DIR, 'script'))
warnings.filterwarnings('ignore')


def iou_xyxy(b1, b2):
    xl, yt = max(b1[0], b2[0]), max(b1[1], b2[1])
    xr, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    if xr < xl or yb < yt:
        return 0.0
    inter = (xr - xl) * (yb - yt)
    union = (b1[2] - b1[0]) * (b1[3] - b1[1]) + \
        (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / union if union > 0 else 0.0


def max_iou(box, gts_xywh):
    best = 0
    for x, y, w, h in gts_xywh:
        best = max(best, iou_xyxy(box, [x, y, x + w, y + h]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='previous-stage config')
    ap.add_argument('--ckpt', required=True, help='previous-stage checkpoint')
    ap.add_argument('--class-json', required=True,
                    help='texts of the old classes (texts_stage{t-1}.json)')
    ap.add_argument('--ann-file', required=True, help='train_part{t}.json')
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True, help='train_part{t}_ps.json')
    ap.add_argument('--score-thr', type=float, default=0.1)
    ap.add_argument('--iou-thr', type=float, default=0.5)
    ap.add_argument('--adaptive', default='',
                    help='B1: "base_thr,min_thr,max_thr" for class-adaptive '
                         'thresholds (empty = v1 global --score-thr)')
    ap.add_argument('--kmeans', default='',
                    help='C2: "collect,floor,ceil,min_cand" for precision-'
                         'first k-means thresholds (empty = off)')
    ap.add_argument('--agnostic-nms', type=float, default=0.0,
                    help='C2: class-agnostic NMS IoU over the kept old-class '
                         'pseudo-labels of an image (0 = off, v1)')
    a = ap.parse_args()
    if a.adaptive and a.kmeans:
        raise SystemExit('--adaptive (B1) and --kmeans (C2) exclude each '
                         'other')
    apply_gpu_mem_cap()

    from inference import inference_detector
    from mmdet.apis import init_detector

    class_texts = load_json(a.class_json)
    class_names = [c[0] for c in class_texts]
    model = init_detector(a.config, a.ckpt, device='cuda:0')
    coco = COCO(a.ann_file)
    cats = coco.loadCats(coco.getCatIds())
    name_to_cid = {c['name']: c['id'] for c in cats}
    out = load_json(a.ann_file)
    for ann in out['annotations']:
        # v1: every input box is ground truth -> 1.0. V2 (C1): boxes that
        # already have a score (old pseudo-labels on memory images) keep it
        ann['score'] = ann.get('score', 1.0)
    max_id = max((ann['id'] for ann in out['annotations']), default=0)
    img_ids = coco.getImgIds()
    n_ps = 0
    adaptive = None
    if a.adaptive:
        base_thr, min_thr, max_thr = [float(x) for x in a.adaptive.split(',')]
        adaptive = (base_thr, min_thr, max_thr)
    kmeans = None
    if a.kmeans:
        k_collect, k_floor, k_ceil, k_min = a.kmeans.split(',')
        kmeans = (float(k_collect), float(k_floor), float(k_ceil),
                  int(float(k_min)))
    collect_thr = adaptive[1] if adaptive else (
        kmeans[0] if kmeans else a.score_thr)
    log(f'pseudo labels: {len(img_ids)} images, old classes {class_names}'
        + (f'; class-adaptive thresholds (B1) base={adaptive[0]} '
           f'min={adaptive[1]} max={adaptive[2]}' if adaptive else
           f'; global threshold {a.score_thr}'))
    # candidates: (image_id, box, class name, score) that pass the
    # collection threshold; with the global threshold they are final
    candidates = []
    score_sum = {c: 0.0 for c in class_names}
    score_cnt = {c: 0 for c in class_names}
    for n, img_id in enumerate(img_ids):
        info = coco.loadImgs([img_id])[0]
        gts = [g['bbox'] for g in coco.loadAnns(coco.getAnnIds(
            imgIds=[img_id]))]
        res = inference_detector(model, osp.join(a.img_dir,
                                                 info['file_name']),
                                 class_texts)
        p = res.pred_instances
        if adaptive or kmeans:
            keep = p.scores >= collect_thr
        else:
            keep = p.scores > a.score_thr
        for box, lab, sc in zip(p.bboxes[keep].tolist(),
                                p.labels[keep].tolist(),
                                p.scores[keep].tolist()):
            name = class_names[lab]
            if name not in name_to_cid:
                continue
            score_sum[name] += sc
            score_cnt[name] += 1
            if max_iou(box, gts) < a.iou_thr:
                candidates.append((img_id, box, name, sc))
        if (n + 1) % 500 == 0:
            log(f'pseudo labels: {n + 1}/{len(img_ids)} images, '
                f'{len(candidates)} candidates')
    if adaptive:
        thr = adaptive_thresholds(score_sum, score_cnt, *adaptive)
    elif kmeans:
        by_cls = {c: [] for c in class_names}
        for _, _, name, sc in candidates:
            by_cls[name].append(sc)
        thr = {c: kmeans_threshold(by_cls[c], *kmeans[1:])
               for c in class_names}
    else:
        thr = {c: a.score_thr for c in class_names}
    kept = {c: 0 for c in class_names}
    if adaptive or kmeans:
        candidates = [x for x in candidates if x[3] > thr[x[2]]]
    n_before_nms = len(candidates)
    if a.agnostic_nms > 0:
        candidates = agnostic_nms(candidates, a.agnostic_nms)
    removed_nms = n_before_nms - len(candidates)
    for img_id, box, name, sc in candidates:
        max_id += 1
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        out['annotations'].append({
            'image_id': img_id, 'bbox': [x1, y1, w, h],
            'category_id': name_to_cid[name], 'id': max_id,
            'iscrowd': 0, 'area': w * h,
            'segmentation': [[x1, y1, x2, y1, x2, y2, x1, y2]],
            'score': sc})
        kept[name] += 1
        n_ps += 1
    atomic_write_json(out, a.out)
    atomic_write_json({'adaptive': bool(adaptive),
                       'kmeans': bool(kmeans),
                       'params': list(adaptive) if adaptive else (
                           list(kmeans) if kmeans else [a.score_thr]),
                       'agnostic_nms_iou': a.agnostic_nms,
                       'removed_by_agnostic_nms': removed_nms,
                       'candidates_counted': {
                           c: sum(1 for x in candidates if x[2] == c)
                           for c in class_names},
                       'thresholds': thr, 'kept_pseudo_boxes': kept,
                       'mean_score': {c: (score_sum[c] / score_cnt[c]
                                          if score_cnt[c] else None)
                                      for c in class_names},
                       'detections_counted': score_cnt},
                      a.out.replace('.json', '_stats.json'), indent=1)
    log(f'pseudo labels finished: {n_ps} pseudo boxes added -> {a.out}; '
        'per class: ' + ', '.join(f'{c}: thr {thr[c]:.3f}, {kept[c]} boxes'
                                  for c in class_names))


def agnostic_nms(cands, iou_thr):
    """C2: per image, keep the highest-scoring box among kept pseudo-labels
    that overlap with IoU > iou_thr, whatever their class (the detector's
    multi_label output can give one object several old classes).
    cands: list of (image_id, xyxy box, class name, score)."""
    by_img = {}
    for c in cands:
        by_img.setdefault(c[0], []).append(c)
    out = []
    for img_id in sorted(by_img, key=str):
        keep = []
        for c in sorted(by_img[img_id], key=lambda x: -x[3]):
            if all(iou_xyxy(c[1], k[1]) <= iou_thr for k in keep):
                keep.append(c)
        out += keep
    return out


def kmeans_threshold(scores, floor, ceil, min_cand, iters=100):
    """C2: midpoint of the two 1-D k-means centres, clipped to [floor, ceil].
    Deterministic (centres start at min and max)."""
    if len(scores) < max(2, int(min_cand)):
        return floor
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return min(ceil, max(floor, lo))
    c0, c1 = lo, hi
    for _ in range(iters):
        mid = (c0 + c1) / 2
        g0 = [x for x in scores if x <= mid]
        g1 = [x for x in scores if x > mid]
        n0 = sum(g0) / len(g0) if g0 else c0
        n1 = sum(g1) / len(g1) if g1 else c1
        if abs(n0 - c0) < 1e-9 and abs(n1 - c1) < 1e-9:
            break
        c0, c1 = n0, n1
    return min(ceil, max(floor, (c0 + c1) / 2))


def adaptive_thresholds(score_sum, score_cnt, base_thr, min_thr, max_thr):
    """B1: tau_c = clip(base_thr * m_c / mean_k m_k, min_thr, max_thr);
    a class without detections gets min_thr (nothing to keep anyway)."""
    means = {c: score_sum[c] / score_cnt[c] for c in score_sum
             if score_cnt[c] > 0}
    avg = sum(means.values()) / len(means) if means else 0.0
    thr = {}
    for c in score_sum:
        if c not in means or avg <= 0 or not math.isfinite(means[c]):
            thr[c] = min_thr
        else:
            thr[c] = min(max_thr, max(min_thr, base_thr * means[c] / avg))
    return thr


if __name__ == '__main__':
    main()
