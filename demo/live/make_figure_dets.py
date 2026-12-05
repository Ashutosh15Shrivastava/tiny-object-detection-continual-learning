"""BTP report/deck figures: run YOLO-IOD and FULL on a few evaluation images
and save their detections (+ the ground truth) for the box figures.

Run in WSL (Ubuntu), from anywhere:
    ~/btp_live/venv/bin/python demo/live/make_figure_dets.py   (from the repository root)
Writes demo/figures/dets.json. Images are read from $BTP_DATA (default
demo/live/data: AITOD/val.zip and DIOR/JPEGImages, as for the demo server). Loads one model at a time
(CPU is fine, about 5 minutes in total). Nothing else is changed.
"""
import json
import os
import os.path as osp
import sys
import time
import zipfile

HERE = osp.dirname(osp.abspath(__file__))
L = os.environ.get('BTP_LIVE_DIR', osp.expanduser('~/btp_live'))
PACK = osp.join(L, 'live_pack')
sys.path.insert(0, osp.join(L, 'YOLO-IOD'))
sys.path.insert(0, osp.join(L, 'YOLO-IOD', 'script'))
D = os.environ.get('BTP_DATA', osp.join(HERE, 'data'))
OUT = osp.join(HERE, '..', 'figures', 'dets.json')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmdet.apis import init_detector  # noqa: E402
from inference import inference_detector  # noqa: E402

JOBS = {
    'aitod': {'models': ['aitod44_yoloiod_s1', 'aitod44_full_s1'],
              'images': ['P2249__1.0__1200___4200.png', '17336.png', '16442.png', '02029.png'],
              'ann': osp.join(HERE, 'gt', 'aitod_val.json')},
    'dior': {'models': ['dior5x4_yoloiod_s3', 'dior5x4_full_s3'],
             'images': ['11976.jpg', '22217.jpg', '17323.jpg', '20279.jpg'],
             'ann': osp.join(HERE, 'gt', 'dior_test.json')},
}


def read_img(ds, f):
    if ds == 'aitod':
        b = zipfile.ZipFile(osp.join(D, 'AITOD', 'val.zip')).read('val/images/' + f)
    else:
        b = open(osp.join(D, 'DIOR', 'JPEGImages', f), 'rb').read()
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def load(name):
    meta = json.load(open(osp.join(PACK, name + '.json')))
    cfg = Config.fromfile(osp.join(PACK, name + '.py'))
    tm = cfg.model['backbone']['text_model']
    tm['model_name'] = osp.join(PACK, 'clip-vit-base-patch32')
    if meta.get('unknown_file'):
        tm['cls_unknown_weight_path'] = osp.join(PACK, meta['unknown_file'])
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return init_detector(cfg, osp.join(PACK, name + '.pth'), device=dev, palette='random'), meta


out = json.load(open(OUT)) if osp.exists(OUT) else {}
for ds, job in JOBS.items():
    d = json.load(open(job['ann']))
    cats = {c['id']: c['name'] for c in d['categories']}
    ids = {im['file_name']: im['id'] for im in d['images']}
    gt = {f: [] for f in job['images']}
    for a in d['annotations']:
        for f in job['images']:
            if a['image_id'] == ids[f]:
                gt[f].append([round(v, 1) for v in a['bbox']] + [cats[a['category_id']]])
    out.setdefault(ds, {})['gt'] = gt
    imgs = {f: read_img(ds, f) for f in job['images']}
    for name in job['models']:
        if name in out[ds] and all(f in out[ds][name] for f in job['images']):
            print('skip', name); continue
        t0 = time.time()
        model, meta = load(name)
        print(f'loaded {name} ({time.time() - t0:.0f}s)', flush=True)
        res = {}
        for f, img in imgs.items():
            with torch.no_grad():
                r = inference_detector(model, img, [[c] for c in meta['classes']]).pred_instances
            k = r.scores >= 0.05
            res[f] = [[round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1), meta['classes'][l], round(s, 3)]
                      for (x1, y1, x2, y2), l, s in zip(r.bboxes[k].tolist(), r.labels[k].tolist(), r.scores[k].tolist())
                      if l < len(meta['classes'])]
            print(f'   {f}: {len(res[f])} boxes', flush=True)
        out[ds][name] = res
        os.makedirs(osp.dirname(OUT), exist_ok=True)
        json.dump(out, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
        del model
print('DONE ->', OUT)
