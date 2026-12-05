"""CPR - Clustered Unknown Pseudo Labeling for the base stage.

Port of script/cpr_unknown_pseudo_label.py (same three steps, same rules):
  1. pre-trained YOLO-World (x_stage1) + the repo's general vocabulary
     (data/texts/coco_class_unknown.json, 270 names) detects objects in every
     base-stage training image (score > skip_scores)
  2. merge with ground truth: drop detections whose name equals a known
     class name, whose score < score_threshold, or that overlap a GT box
     with IoU >= iou_threshold; the rest become "unknown" boxes
  3. frequency-weighted K-Means (weights log(1+count)) on the CLIP text
     features of the detected names -> K unknown super-categories
     unknown_0..K-1; boxes are relabelled to their cluster and the cluster
     centres are saved (used as text features of the unknown classes)
Only changes for AI-TOD: paths are arguments, CLIP is loaded from the local
folder (no internet on compute nodes needed), inference at 800 px with up to
1500 boxes per image, and K = min(num_clusters, number of distinct detected
names) because K-Means cannot make more clusters than there are names
(if YOLO-World finds no unknown objects at all, one placeholder cluster
"unknown_0" built from the word "object" is used and no box gets it).

BTPYOLOAITOD, improvement A4 (switch aerial_vocab; arguments only, the
default call is the v1 call): --vocab can point to the aerial vocabulary
(data/texts/aerial_class_unknown.json), --exclude-names gives extra names
that count as KNOWN in step 2 (the synonyms of the current stage's classes,
e.g. "car" while "vehicle" is a current class), and the two score
thresholds are arguments as before. The cached detections file name
includes the vocabulary and threshold when they differ from v1.
"""
import argparse
import os
import os.path as osp
import sys
import warnings
from collections import Counter, defaultdict

import numpy as np
import torch
from pycocotools.coco import COCO

from aitod.common import (CLIP_DIR, REPO_DIR, VOCAB_JSON, apply_gpu_mem_cap,
                          atomic_write_json, load_json, log)

sys.path.insert(0, osp.join(REPO_DIR, 'script'))
warnings.filterwarnings('ignore')


def compute_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0


def detect_unknown(cfg_path, ckpt, ann_file, img_dir, skip_scores, vocab):
    from inference import inference_detector
    from mmdet.apis import init_detector
    model = init_detector(cfg_path, ckpt, device='cuda:0')
    class_texts = [[n] for n in vocab]
    coco = COCO(ann_file)
    out = load_json(ann_file)
    categories = [{'id': i, 'name': n} for i, n in enumerate(vocab, start=1)]
    name_to_id = {c['name']: c['id'] for c in categories}
    out['categories'] = categories
    out['annotations'] = []
    max_id = 0
    img_ids = coco.getImgIds()
    log(f'CPR: running YOLO-World on {len(img_ids)} images')
    for n, img_id in enumerate(img_ids):
        info = coco.loadImgs([img_id])[0]
        res = inference_detector(model, osp.join(img_dir, info['file_name']),
                                 class_texts)
        p = res.pred_instances
        keep = p.scores > skip_scores
        for box, lab, sc in zip(p.bboxes[keep].tolist(),
                                p.labels[keep].tolist(),
                                p.scores[keep].tolist()):
            max_id += 1
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            out['annotations'].append({
                'image_id': img_id, 'bbox': [x1, y1, w, h],
                'category_id': name_to_id[vocab[lab]], 'id': max_id,
                'iscrowd': 0, 'score': sc, 'segmentation': [],
                'area': w * h})
        if (n + 1) % 500 == 0:
            log(f'CPR: {n + 1}/{len(img_ids)} images, '
                f'{len(out["annotations"])} detections')
    del model
    torch.cuda.empty_cache()
    return out


def merge_with_gt(original, pseudo, iou_threshold, score_threshold,
                  exclude_names=()):
    """Same rules as merge_coco_annotations() in the original script.
    exclude_names (A4): further names treated like known class names."""
    cat_name_set = [c['name'] for c in original['categories']] + \
        list(exclude_names)
    pseudo_id_to_name = {c['id']: c['name'] for c in pseudo['categories']}
    max_cat = max([c['id'] for c in original['categories']], default=0)
    unknown_cat_id = max_cat + 1
    original['categories'].append({'id': unknown_cat_id, 'name': 'unknown'})
    gt_map = defaultdict(list)
    for a in original['annotations']:
        gt_map[a['image_id']].append(a['bbox'])
    img_ids = set(im['id'] for im in original['images'])
    max_ann = max((a['id'] for a in original['annotations']), default=0)
    n_unknown = 0
    for pa in pseudo['annotations']:
        if pa['image_id'] not in img_ids:
            continue
        name = pseudo_id_to_name.get(pa['category_id'], 'unknown')
        if name in cat_name_set:
            continue
        if pa['score'] < score_threshold:
            continue
        max_iou = max((compute_iou(pa['bbox'], g)
                       for g in gt_map.get(pa['image_id'], [])), default=0)
        if max_iou < iou_threshold:
            max_ann += 1
            na = dict(pa)
            na['id'] = max_ann
            na['category_id'] = unknown_cat_id
            x, y, w, h = na['bbox']
            na['segmentation'] = [[x, y, x + w, y, x + w, y + h, x, y + h]]
            na['iscrowd'] = 0
            na['ori_id'] = pa['id']
            na['ori_cat_name'] = name
            original['annotations'].append(na)
            n_unknown += 1
    log(f'CPR: {n_unknown} unknown boxes kept after merging with GT')
    return original, n_unknown


def text_embedding(texts, clip_dir):
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    tok = AutoTokenizer.from_pretrained(clip_dir)
    model = CLIPTextModelWithProjection.from_pretrained(clip_dir).to('cuda:0')
    with torch.no_grad():
        t = tok(text=texts, return_tensors='pt', padding=True).to('cuda:0')
        feats = model(**t).text_embeds
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats.reshape(-1, feats.shape[-1]).float().cpu()


def cluster_names(annotations, num_clusters, clip_dir):
    from sklearn.cluster import KMeans
    counter = Counter(a['ori_cat_name'] for a in annotations
                      if 'ori_cat_name' in a)
    names = list(counter.keys())
    log(f'CPR: detected unknown names: {dict(counter)}')
    if not names:
        center = text_embedding(['object'], clip_dir).numpy()
        return {}, center, {0: []}, 0
    k = min(num_clusters, len(names))
    weights = np.array([np.log1p(counter[n]) for n in names])
    feats = text_embedding(names, clip_dir).numpy()
    km = KMeans(n_clusters=k, random_state=42, n_init='auto')
    km.fit(feats, sample_weight=weights)
    name_to_cluster = {n: int(c) for n, c in zip(names, km.labels_)}
    groups = defaultdict(list)
    for n, c in name_to_cluster.items():
        groups[c].append(n)
    return name_to_cluster, km.cluster_centers_, dict(groups), len(names)


def rewrite_with_clusters(coco, name_to_cluster, centers, out_json):
    max_cat = max([c['id'] for c in coco['categories']], default=0)
    cid_of = {}
    new_cats = []
    for i in range(len(centers)):
        cid_of[i] = max_cat + 1 + i
        new_cats.append({'id': max_cat + 1 + i, 'name': f'unknown_{i}'})
    for a in coco['annotations']:
        if 'ori_cat_name' in a:
            a['category_id'] = cid_of[name_to_cluster[a['ori_cat_name']]]
    coco['categories'].extend(new_cats)
    coco['categories'] = [c for c in coco['categories']
                          if c['name'] != 'unknown']
    atomic_write_json(coco, out_json)
    centers_t = {f'unknown_{i}': torch.tensor(c, dtype=torch.float32)
                 for i, c in enumerate(centers)}
    pt = out_json.replace('.json', '_cluster_centers.pt')
    torch.save(centers_t, pt + '.tmp')
    os.replace(pt + '.tmp', pt)
    cls = [c['name'] for c in coco['categories']]
    atomic_write_json([[c] for c in cls],
                      out_json.replace('.json', '_cls_txt.json'))
    atomic_write_json(cls, out_json.replace('.json', '_cls.json'))
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True,
                    help='YOLO-World inference config (generated)')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--ann-file', required=True, help='train_part0.json')
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--vocab', default=VOCAB_JSON)
    ap.add_argument('--clip-dir', default=CLIP_DIR)
    ap.add_argument('--skip-scores', type=float, default=0.5)
    ap.add_argument('--score-threshold', type=float, default=0.5)
    ap.add_argument('--iou-threshold', type=float, default=0.5)
    ap.add_argument('--num-clusters', type=int, default=30)
    ap.add_argument('--exclude-names', default='',
                    help='A4: json file with names that count as known '
                         '(synonyms of the current classes)')
    a = ap.parse_args()
    apply_gpu_mem_cap()
    os.makedirs(a.out_dir, exist_ok=True)
    stem = osp.join(a.out_dir, osp.basename(a.ann_file).replace('.json', ''))
    vocab = [v[0] for v in load_json(a.vocab)]

    exclude = load_json(a.exclude_names) if a.exclude_names else []
    if osp.abspath(a.vocab) == osp.abspath(VOCAB_JSON) and \
            a.skip_scores == 0.5:
        pseudo_path = stem + '_unknown_pseudo.json'      # v1 name
    else:
        vname = osp.splitext(osp.basename(a.vocab))[0]
        pseudo_path = stem + f'_unknown_pseudo_{vname}_s{a.skip_scores}.json'
    log(f'CPR: vocabulary {a.vocab} ({len(vocab)} names), skip_scores '
        f'{a.skip_scores}, score_threshold {a.score_threshold}, '
        f'{len(exclude)} extra known names')
    if osp.isfile(pseudo_path):
        log(f'CPR: reusing detections {pseudo_path}')
        pseudo = load_json(pseudo_path)
    else:
        pseudo = detect_unknown(a.config, a.ckpt, a.ann_file, a.img_dir,
                                a.skip_scores, vocab)
        atomic_write_json(pseudo, pseudo_path)

    merged, n_unknown = merge_with_gt(load_json(a.ann_file), pseudo,
                                      a.iou_threshold, a.score_threshold,
                                      exclude)
    atomic_write_json(merged, stem + '_merged_pseudo.json')
    name_to_cluster, centers, groups, n_names = cluster_names(
        merged['annotations'], a.num_clusters, a.clip_dir)
    classes = rewrite_with_clusters(merged, name_to_cluster, centers,
                                    stem + '_cls_out.json')
    info = {'num_clusters_used': int(len(centers)),
            'num_clusters_requested': a.num_clusters,
            'distinct_unknown_names': n_names,
            'unknown_boxes': n_unknown,
            'placeholder_cluster': n_names == 0,
            'cluster_groups': {f'unknown_{k}': v for k, v in groups.items()},
            'classes': classes,
            'skip_scores': a.skip_scores,
            'score_threshold': a.score_threshold,
            'iou_threshold': a.iou_threshold,
            'vocab': a.vocab, 'exclude_names': exclude}
    atomic_write_json(info, stem + '_cpr_info.json', indent=1)
    log(f'CPR finished: K={len(centers)} clusters, {n_unknown} unknown boxes')


if __name__ == '__main__':
    main()
