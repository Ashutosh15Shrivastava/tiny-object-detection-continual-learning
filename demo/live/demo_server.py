"""BTP live demo server (runs in WSL / Linux; see demo/README.md).

  python demo_server.py [--port 8765] [--cpu]

Serves live.html and runs the trained detectors in live_pack/ on any image
(sample or uploaded) when the page asks. Standard library + the pinned
YOLO-IOD stack only; no extra packages.
"""
import argparse
import base64
import collections
import glob
import json
import os
import os.path as osp
import sys
import threading
import time
import random
import traceback
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

HERE = osp.dirname(osp.abspath(__file__))
PACK = osp.join(HERE, 'live_pack')
REPO = osp.join(HERE, 'YOLO-IOD')
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, 'script'))

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=8765)
ap.add_argument('--cpu', action='store_true', help='run on the CPU (slow, ~5-20 s per image)')
ap.add_argument('--keep', type=int, default=0, help='models kept loaded at once (default: 3 on GPU, 2 on CPU)')
# Data for the /gt page (optional). Defaults: <this folder>/data/..., or set BTP_DATA.
D = os.environ.get('BTP_DATA', osp.join(HERE, 'data'))
ap.add_argument('--aitod-ann', default=osp.join(HERE, 'gt', 'aitod_val.json'), help='AI-TOD-v2 val labels (the evaluation set)')
ap.add_argument('--aitod-zip', default=osp.join(D, 'AITOD', 'val.zip'), help='AI-TOD val images (val.zip from Hugging Face, read in place)')
ap.add_argument('--dior-ann', default=osp.join(HERE, 'gt', 'dior_test.json'), help='DIOR-IOD test labels (STAR-IOD protocol)')
ap.add_argument('--dior-dir', default=osp.join(D, 'DIOR', 'JPEGImages'), help='folder with all DIOR .jpg images')
ARGS = ap.parse_args()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmdet.apis import init_detector  # noqa: E402
from inference import inference_detector  # noqa: E402

DEVICE = 'cuda:0' if (torch.cuda.is_available() and not ARGS.cpu) else 'cpu'
if not ARGS.keep:
    ARGS.keep = 3 if DEVICE != 'cpu' else 2
MODELS = collections.OrderedDict()
for f in sorted(glob.glob(osp.join(PACK, '*.json'))):
    m = json.load(open(f))
    if osp.exists(osp.join(PACK, m['name'] + '.pth')):
        MODELS[m['name']] = m
LOADED = collections.OrderedDict()
GPU_LOCK = threading.Lock()
STATUS = {'device': DEVICE, 'loading': None, 'ready': [], 'error': None}


def log(*a):
    print('[demo]', *a, flush=True)


def get_model(name):
    if name in LOADED:
        LOADED.move_to_end(name)
        return LOADED[name]
    meta = MODELS[name]
    STATUS['loading'] = name
    t0 = time.time()
    cfg = Config.fromfile(osp.join(PACK, name + '.py'))
    tm = cfg.model['backbone']['text_model']
    tm['model_name'] = osp.join(PACK, 'clip-vit-base-patch32')
    if meta.get('unknown_file'):
        tm['cls_unknown_weight_path'] = osp.join(PACK, meta['unknown_file'])
    # palette != 'none': otherwise mmdet's init_detector builds the TEST DATASET
    # (reads the DGX annotation file) only to look up a colour palette
    model = init_detector(cfg, osp.join(PACK, name + '.pth'), device=DEVICE, palette='random')
    model.eval()
    while len(LOADED) >= ARGS.keep:
        old, _ = LOADED.popitem(last=False)
        log('unloaded', old)
        if DEVICE.startswith('cuda'):
            torch.cuda.empty_cache()
    LOADED[name] = model
    STATUS['loading'] = None
    STATUS['ready'] = list(LOADED)
    log(f'loaded {name} in {time.time() - t0:.1f}s on {DEVICE}')
    return model


def detect(name, img):
    meta = MODELS[name]
    classes = meta['classes']
    with GPU_LOCK:
        model = get_model(name)
        t0 = time.time()
        with torch.no_grad():
            r = inference_detector(model, img, [[c] for c in classes]).pred_instances
        if DEVICE.startswith('cuda'):
            torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000
    keep = r.scores >= 0.05
    dets = []
    for (x1, y1, x2, y2), lab, sc in zip(r.bboxes[keep].tolist(), r.labels[keep].tolist(), r.scores[keep].tolist()):
        if lab >= len(classes):          # base-stage "unknown" prototypes: not a class
            continue
        dets.append([round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1), classes[lab], round(sc, 3)])
    dets.sort(key=lambda d: -d[5])
    return dets[:1500], ms


GT = {}
GT_LOCK = threading.Lock()
ZIP = {'f': None, 'lock': threading.Lock()}


def gt(ds):
    """Index of one evaluation set: file -> size, boxes [x, y, w, h, class], counts."""
    with GT_LOCK:
        if ds not in GT:
            t0 = time.time()
            d = json.load(open(ARGS.aitod_ann if ds == 'aitod' else ARGS.dior_ann))
            cats = {c['id']: c['name'] for c in d['categories']}
            idx = {im['id']: {'f': im['file_name'], 'w': im['width'], 'h': im['height'], 'boxes': [],
                              'counts': collections.Counter()} for im in d['images']}
            for a in d['annotations']:
                e = idx[a['image_id']]
                e['boxes'].append([round(v, 1) for v in a['bbox']] + [cats[a['category_id']]])
                e['counts'][cats[a['category_id']]] += 1
            GT[ds] = {'classes': [cats[k] for k in sorted(cats)],
                      'by_file': {e['f']: e for e in idx.values()}}
            log(f'ground truth {ds}: {len(idx)} images, {len(d["annotations"])} boxes ({time.time() - t0:.1f}s)')
        return GT[ds]


def gt_image_bytes(ds, f):
    f = osp.basename(f)
    if ds == 'aitod':
        with ZIP['lock']:
            if ZIP['f'] is None:
                ZIP['f'] = zipfile.ZipFile(ARGS.aitod_zip)
            return ZIP['f'].read('val/images/' + f)
    return open(osp.join(ARGS.dior_dir, f), 'rb').read()


def gt_list(q):
    ds = q.get('ds', 'aitod')
    g = gt(ds)
    cls = q.get('cls', '')
    items = [e for e in g['by_file'].values() if not cls or e['counts'].get(cls)]
    s = q.get('sort', 'most')
    if s == 'random':
        random.Random(int(q.get('seed', 0))).shuffle(items)
    elif s == 'name':
        items.sort(key=lambda e: e['f'])
    else:  # most objects of the chosen class (or in total), small images first on ties
        items.sort(key=lambda e: (-(e['counts'].get(cls, 0) if cls else len(e['boxes'])), e['f']))
    off, lim = int(q.get('offset', 0)), int(q.get('limit', 24))
    return {'total': len(items), 'classes': g['classes'],
            'items': [{'f': e['f'], 'n': len(e['boxes']), 'counts': dict(e['counts'])} for e in items[off:off + lim]]}


def preload():
    for n in ('aitod44_yoloiod_s1', 'aitod44_full_s1'):
        if n in MODELS:
            try:
                m = get_model(n)
                with GPU_LOCK, torch.no_grad():   # warm-up run
                    inference_detector(m, np.zeros((800, 800, 3), np.uint8), [['airplane']])
            except Exception as e:
                STATUS['error'] = f'{n}: {e}'
                traceback.print_exc()
    STATUS['loading'] = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = unquote(self.path.split('?')[0])
        if p in ('/', '/index.html'):
            return self.send(200, open(osp.join(HERE, 'live.html'), 'rb').read(), 'text/html; charset=utf-8')
        if p == '/api/models':
            return self.send(200, [{k: m[k] for k in ('name', 'label', 'dataset', 'classes')} for m in MODELS.values()])
        if p == '/api/status':
            return self.send(200, STATUS)
        if p == '/api/samples':
            return self.send(200, sorted(os.listdir(osp.join(PACK, 'samples'))))
        if p == '/gt':
            return self.send(200, open(osp.join(HERE, 'gt.html'), 'rb').read(), 'text/html; charset=utf-8')
        if p.startswith('/api/gt/'):
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            try:
                if p == '/api/gt/list':
                    return self.send(200, gt_list(q))
                if p == '/api/gt/ann':
                    e = gt(q['ds'])['by_file'][q['f']]
                    return self.send(200, {'w': e['w'], 'h': e['h'], 'boxes': e['boxes']})
                if p == '/api/gt/img':
                    b = gt_image_bytes(q['ds'], q['f'])
                    return self.send(200, b, 'image/png' if q['f'].endswith('.png') else 'image/jpeg')
            except Exception as e:
                traceback.print_exc()
                return self.send(500, {'error': str(e)})
        if p.startswith('/samples/'):
            f = osp.join(PACK, 'samples', osp.basename(p))
            if osp.isfile(f):
                ct = 'image/png' if f.endswith('.png') else 'image/jpeg'
                return self.send(200, open(f, 'rb').read(), ct)
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        if self.path != '/api/detect':
            return self.send(404, {'error': 'not found'})
        try:
            q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            name = q['model']
            if name not in MODELS:
                return self.send(400, {'error': f'unknown model {name}'})
            if q.get('ds') and q.get('file'):
                img = cv2.imdecode(np.frombuffer(gt_image_bytes(q['ds'], q['file']), np.uint8), cv2.IMREAD_COLOR)
            elif q.get('sample'):
                img = cv2.imread(osp.join(PACK, 'samples', osp.basename(q['sample'])))
            else:
                raw = base64.b64decode(q['image'].split(',', 1)[-1])
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return self.send(400, {'error': 'could not read the image'})
            dets, ms = detect(name, img)
            self.send(200, {'dets': dets, 'ms': round(ms), 'w': img.shape[1], 'h': img.shape[0], 'device': DEVICE})
        except Exception as e:
            traceback.print_exc()
            self.send(500, {'error': str(e)})


if __name__ == '__main__':
    if not MODELS:
        sys.exit(f'No models found in {PACK}. Run demo/live/setup_demo.sh first (it downloads the models).')
    log(f'{len(MODELS)} models, device {DEVICE}' + (f' ({torch.cuda.get_device_name(0)})' if DEVICE != 'cpu' else ''))
    threading.Thread(target=preload, daemon=True).start()
    srv = ThreadingHTTPServer(('0.0.0.0', ARGS.port), H)
    log(f'open  http://localhost:{ARGS.port}  in the browser (Ctrl+C here to stop)')
    srv.serve_forever()
