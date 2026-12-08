"""Draws the box figures for the deck and report from demo/figures/dets.json
(images from $BTP_DATA, default demo/live/data, as for the demo server).
Panels per image: ground truth (class colours) | YOLO-IOD | FULL
(green = correct, IoU >= 0.5 and same class; red = wrong; dashed amber = missed),
score >= THR. Also prints per-panel counts used in the captions.
usage: python3 render_box_figures.py [--stats] [ds file crop_x crop_y crop_size] ...
"""
import io, json, os, sys, zipfile
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
DATA = os.environ.get('BTP_DATA', os.path.join(HERE, '..', 'live', 'data'))
D = json.load(open(os.path.join(OUT, 'dets.json')))
THR = 0.3
MODELS = {'aitod': ('aitod44_yoloiod_s1', 'aitod44_full_s1'), 'dior': ('dior5x4_yoloiod_s3', 'dior5x4_full_s3')}
PAL = ['#ff5c6c', '#ffb020', '#ffe45c', '#3ddcff', '#4f8bff', '#c38bff', '#ff7ad9', '#ffffff', '#2fd39a', '#ff8c42',
       '#9be15d', '#5ee7df', '#f78fb3', '#a0a8ff', '#e1c16e', '#7de2fc', '#ff6b6b', '#b8f2e6', '#ffd6a5', '#cdb4db']
GTPAL = ['#3ddcff', '#c38bff', '#ffffff', '#4f8bff', '#ff7ad9', '#a0a8ff']  # never green/red/amber
GOOD, BAD, MISS = '#3fe08f', '#ff3b3b', '#ffc233'


def img(ds, f):
    if ds == 'aitod':
        b = zipfile.ZipFile(os.path.join(DATA, 'AITOD', 'val.zip')).read('val/images/' + f)
    else:
        b = open(os.path.join(DATA, 'DIOR', 'JPEGImages', f), 'rb').read()
    return Image.open(io.BytesIO(b)).convert('RGB')


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u > 0 else 0


def match(dets, gts):
    dets = [d for d in dets if d[5] >= THR]
    used = [False] * len(gts); ok = [False] * len(dets)
    for i in sorted(range(len(dets)), key=lambda i: -dets[i][5]):
        best, bj = 0, -1
        for j, g in enumerate(gts):
            if not used[j] and g[4] == dets[i][4]:
                v = iou(dets[i], g)
                if v > best: best, bj = v, j
        if best >= 0.5: used[bj] = ok[i] = True
    return dets, ok, [g for j, g in enumerate(gts) if not used[j]]


def dashed(dr, box, color, w, dash=6):
    x, y, bw, bh = box
    pts = [((x, y), (x + bw, y)), ((x + bw, y), (x + bw, y + bh)), ((x + bw, y + bh), (x, y + bh)), ((x, y + bh), (x, y))]
    for (a, b) in pts:
        L = max(abs(b[0] - a[0]), abs(b[1] - a[1])); n = max(1, int(L // dash))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1, (k + 1) / n)
            dr.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0), (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=color, width=w)


def panel(ds, f, kind, scale, crop=None):
    im = img(ds, f)
    gts = D[ds]['gt'][f]
    classes = sorted({g[4] for g in gts})
    if crop:
        cx, cy, cs = crop
        im = im.crop((cx, cy, cx + cs, cy + cs))
    W = im.width * scale
    im = im.resize((W, im.height * scale), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    ox, oy = (crop[0], crop[1]) if crop else (0, 0)
    tr = lambda b: [(b[0] - ox) * scale, (b[1] - oy) * scale, b[2] * scale, b[3] * scale]
    lw = max(2, scale + 1)
    stats = None
    if kind == 'gt':
        for g in gts:
            x, y, w, h = tr(g); dr.rectangle([x, y, x + w, y + h], outline=GTPAL[sorted({q[4] for q in gts}).index(g[4]) % len(GTPAL)], width=lw)
    else:
        dets, ok, missed = match(D[ds][kind][f], gts)
        for g in missed:
            dashed(dr, tr(g), MISS, lw)
        for d, k in zip(dets, ok):
            x, y, w, h = tr(d); dr.rectangle([x, y, x + w, y + h], outline=GOOD if k else BAD, width=lw)
        stats = (len(dets), sum(ok), len(dets) - sum(ok), len(missed), len(gts))
    return im, stats


def stats_all():
    for ds in D:
        for f in D[ds]['gt']:
            gts = D[ds]['gt'][f]
            line = f'{ds} {f}: {len(gts)} GT ' + str(dict(sorted({c: sum(1 for g in gts if g[4] == c) for c in {g[4] for g in gts}}.items())))
            for m in MODELS[ds]:
                if m in D[ds] and f in D[ds][m]:
                    dets, ok, missed = match(D[ds][m][f], gts)
                    line += f' | {m}: det {len(dets)} ok {sum(ok)} wrong {len(dets) - sum(ok)} missed {len(missed)}'
                    by = {}
                    for g in missed: by[g[4]] = by.get(g[4], 0) + 1
                    line += f' missed_by_class {by}'
            print(line)


ALLC = {'aitod': ['airplane', 'bridge', 'storage tank', 'ship', 'swimming pool', 'vehicle', 'person', 'windmill'],
        'dior': ['airplane', 'airport', 'bridge', 'expressway service area', 'expressway toll station', 'baseball field',
                 'basketball court', 'golf course', 'chimney', 'dam', 'ground track field', 'stadium', 'storage tank',
                 'tennis court', 'windmill', 'harbor', 'overpass', 'ship', 'train station', 'vehicle']}

if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] == '--stats':
        stats_all(); sys.exit()
    res = {}
    while a:
        ds, f, crop = a[0], a[1], a[2]
        a = a[3:]
        crop = None if crop == '-' else tuple(int(v) for v in crop.split(','))
        scale = 2 if crop is None else max(2, 800 // crop[2])
        for kind in ['gt'] + list(MODELS[ds]):
            im, st = panel(ds, f, kind, scale, crop)
            tag = 'gt' if kind == 'gt' else ('yoloiod' if 'yoloiod' in kind else 'full')
            name = f"{ds}_{os.path.splitext(f)[0]}_{tag}{'_crop' if crop else ''}.png"
            im.save(os.path.join(OUT, name), optimize=True)
            res[name] = st
            print(name, im.size, st)
    json.dump(res, open(os.path.join(OUT, 'stats_last.json'), 'w'))
