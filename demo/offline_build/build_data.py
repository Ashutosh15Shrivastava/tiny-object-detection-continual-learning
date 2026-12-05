"""Collects real data for the BTP demo page (run from anywhere; paths relative to the BTP folder).
Inputs: AI-TOD v2 annotations + images, the V2 DGX eval/pseudo-label outputs, v1 baseline eval.
Output: DEMO/build/demo_data.json and DEMO/build/img/*.jpg"""
import json, os, glob, collections, math, io, sys, zipfile
import numpy as np
from PIL import Image
BTP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WORK = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__file__)
OUT = os.path.dirname(os.path.abspath(__file__))
V2 = BTP + '/BTPYOLOAITODV2/logs'
AZ = BTP + '/datasets/DGX/AITOD'
CL = ['airplane', 'bridge', 'storage tank', 'ship', 'swimming pool', 'vehicle', 'person', 'windmill']
norm = lambda s: s.replace('-', ' ').replace('wind mill', 'windmill')
ann = zipfile.ZipFile(AZ + '/annotations_v2.zip')
gval = json.load(ann.open('annotations/aitod_val_v2.json'))
gtr = json.load(ann.open('annotations/aitod_train_v2.json'))

def index(g):
    cats = {c['id']: CL.index(norm(c['name'])) for c in g['categories']}
    fn = {im['file_name']: im['id'] for im in g['images']}
    by = collections.defaultdict(list)
    for a in g['annotations']:
        x, y, w, h = a['bbox']; by[a['image_id']].append([round(x, 1), round(y, 1), round(w, 1), round(h, 1), cats[a['category_id']]])
    return fn, by
vfn, vby = index(gval); tfn, tby = index(gtr)

os.makedirs(OUT + '/img', exist_ok=True)
def save_img(zipname, inner, name):
    p = OUT + '/img/' + name + '.jpg'
    if not os.path.exists(p):
        with zipfile.ZipFile(zipname) as z:
            Image.open(io.BytesIO(z.read(inner))).convert('RGB').save(p, quality=84)
    return name + '.jpg'

D = {'classes': CL}
# 1. gallery of val images (ground truth)
G = [('17336', 'Airport apron'), ('P2249__1.0__1200___4200', 'Harbour and airport'), ('15146', 'Oil depot (storage tanks)'),
     ('02029', 'Marina (ships)'), ('16442', 'River crossing (bridges)'), ('21320', 'Suburb (swimming pools)'),
     ('P2680__1.0__600___600', 'Parking lot (vehicles)'), ('9999945_00000_d_0000119__600_0', 'Street (people, vehicles)'), ('07418', 'Wind farm')]
D['gallery'] = [{'img': save_img(AZ + '/val.zip', 'val/images/%s.png' % f, 'val_' + f), 'title': t, 'boxes': vby[vfn[f + '.png']]} for f, t in G]
# size statistics over the whole val set
s = np.array([math.sqrt(a['bbox'][2] * a['bbox'][3]) for a in gval['annotations']])
h, e = np.histogram(np.clip(s, 0, 63.9), bins=32, range=(0, 64))
D['sizes'] = {'n': int(len(s)), 'mean': float(s.mean()), 'median': float(np.median(s)), 'hist': h.tolist(), 'edges': e.tolist(),
              'buckets': [float((s < 8).mean()), float(((s >= 8) & (s < 16)).mean()), float(((s >= 16) & (s < 32)).mean()), float((s >= 32).mean())],
              'images': len(gval['images'])}
# 2. per-stage, per-class AP
def ev(root, setting):
    out = []
    for f in sorted(glob.glob('%s/eval/%s/stage*.json' % (root, setting))):
        m = json.load(open(f))['metrics']
        pc = {k[5:-10]: round(v * 100, 1) for k, v in m.items() if k.endswith('_precision') and 'unknown' not in k}
        out.append({'AP': round(m['coco/bbox_mAP'] * 100, 1), 'pc': pc})
    return out
def find(name):
    r = glob.glob(V2 + '/dgx_job[AC]*/outputs/' + name) + glob.glob(V2 + '/dgx_jobB_5480_final/outputs/' + name)
    return r[0]
V1 = BTP + '/BTPDGXV1RESULTS/outputs/main'
jo = ev(BTP + '/BTPYOLOAITODRESULTS/outputs/aitod_baseline', 'joint')[0]
dj = ev(find('dior_joint'), 'dior_joint')[0]
B = {}
B['aitod44'] = {'name': 'AI-TOD 4+4', 'joint': jo, 'methods': [
    ['YOLO-IOD (as released, our run)', ev(V1, 'c4_4')], ['A1A2 (reference)', ev(find('aitod2_A1A2'), 'c4_4')],
    ['FULL (ours, exemplar-free)', ev(find('aitod2_FULL'), 'c4_4')], ['FULL + C1 (5 % replay)', ev(find('aitod2_FULL_C1'), 'c4_4')]]}
B['aitod2222'] = {'name': 'AI-TOD 2+2+2+2', 'joint': jo, 'methods': [
    ['YOLO-IOD (as released, our run)', ev(V1, 'c2_2_2_2')], ['A1A2 (reference)', ev(find('aitod2_A1A2'), 'c2_2_2_2')],
    ['FULL (ours, exemplar-free)', ev(find('aitod2_FULL'), 'c2_2_2_2')], ['FULL + C1 (5 % replay)', ev(find('aitod2_FULL_C1'), 'c2_2_2_2')]]}
B['dior1010'] = {'name': 'DIOR-IOD 10+10', 'joint': dj, 'star': 48.6, 'methods': [
    ['YOLO-IOD (as released, our run)', ev(find('dior_10_10_baseline'), 'dior_10_10')], ['A1A2 (reference)', ev(find('dior_10_10_A1A2'), 'dior_10_10')],
    ['A1A2 + C2 C3', ev(find('dior_10_10_A1A2_C2C3'), 'dior_10_10')], ['FULL (ours, exemplar-free)', ev(find('dior_10_10_FULL'), 'dior_10_10')]]}
B['dior5x4'] = {'name': 'DIOR-IOD 5+5+5+5', 'joint': dj, 'star': 36.9, 'methods': [
    ['YOLO-IOD (as released, our run)', ev(find('dior_5x4_baseline'), 'dior_5x4')], ['A1A2 (reference)', ev(find('dior_5x4_A1A2'), 'dior_5x4')],
    ['A1A2 + C2 C3', ev(find('dior_5x4_A1A2_C2C3'), 'dior_5x4')], ['FULL (ours, exemplar-free)', ev(find('dior_5x4_FULL'), 'dior_5x4')]]}
for b in B.values():  # class groups per stage, in learning order
    st = b['methods'][-1][1]; seen = []; groups = []
    for x in st:
        g = [c for c in x['pc'] if c not in seen]; groups.append(g); seen += g
    b['groups'] = groups
D['bench'] = B
# 3. pseudo-labels of the old model, matched against the real (hidden) labels
def iou(b, M):
    x1 = np.maximum(b[0], M[:, 0]); y1 = np.maximum(b[1], M[:, 1]); x2 = np.minimum(b[0] + b[2], M[:, 0] + M[:, 2]); y2 = np.minimum(b[1] + b[3], M[:, 1] + M[:, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); return i / (b[2] * b[3] + M[:, 2] * M[:, 3] - i)
RUNS = [('aitod2_A1A2', 'YOLO-IOD rule (fixed τ = 0.1)'), ('aitod2_A1A2_C2C3', '+ C2 (per-class τ from k-means)'), ('aitod2_FULL', 'FULL (C2 + stronger teacher)')]
def ps_load(run, part):
    root = find(run) + '/data/c2_2_2_2/'
    d = json.load(open(root + 'train_part%d_ps.json' % part)); st = json.load(open(root + 'train_part%d_ps_stats.json' % part))
    cmap = {c['id']: CL.index(c['name']) for c in d['categories']}
    by = collections.defaultdict(list)
    for a in d['annotations']: by[a['image_id']].append(a)
    return d, cmap, by, st
def match(gt, ps, old):
    """greedy, per class, highest score first, IoU >= 0.5"""
    res = []
    for c in old:
        gb = np.array([g[:4] for g in gt if g[4] == c]).reshape(-1, 4); used = np.zeros(len(gb), bool)
        for a in sorted([p for p in ps if p[4] == c], key=lambda p: -p[5]):
            ok = 0
            if len(gb):
                io = iou(a, gb); io[used] = 0; j = int(io.argmax())
                if io[j] >= 0.5: used[j] = True; ok = 1
            res.append(a + [ok])
    return res
SC = [(1, '12809', 'Harbour (stage 1: old = airplane, bridge)'), (1, '2142__1800_600', 'Parking lot (stage 1)'), (1, '14077', 'Airport (stage 1)'),
      (3, '9999994_00000_d_0000100__0_0', 'Street (stage 3: old = 6 classes)'), (3, '0000126_00054_d_0000124__600_0', 'Square (stage 3)')]
OLD = {1: [0, 1], 3: [0, 1, 2, 3, 4, 5]}
NEW = {1: [2, 3], 3: [6, 7]}
cache = {}
scenes = []
for part, f, title in SC:
    sc = {'img': save_img(AZ + '/train.zip', 'train/images/%s.png' % f, 'train_' + f), 'title': title, 'stage': part, 'old': OLD[part], 'new': NEW[part],
          'gt': tby[tfn[f + '.png']], 'runs': [], 'tau': []}
    for run, label in RUNS:
        if (run, part) not in cache: cache[(run, part)] = ps_load(run, part)
        d, cmap, by, st = cache[(run, part)]
        iid = [im['id'] for im in d['images'] if im['file_name'] == f + '.png'][0]
        ps = [[round(a['bbox'][0], 1), round(a['bbox'][1], 1), round(a['bbox'][2], 1), round(a['bbox'][3], 1), cmap[a['category_id']], round(a['score'], 3)]
              for a in by[iid] if a['score'] < 1]
        sc['runs'].append({'label': label, 'ps': match(sc['gt'], ps, OLD[part])})
        sc['tau'].append({CL.index(k): round(v, 3) for k, v in st.get('thresholds', {}).items()} if st.get('kmeans') else {c: 0.1 for c in OLD[part]})
    scenes.append(sc)
D['scenes'] = scenes
# set-wide pseudo-label quality + score histogram (stage 1, airplane; same stage-0 teacher in A1A2 and A1A2+C2C3)
stats = []
for part, cls in [(1, 0), (3, 5)]:
    row = {'stage': part, 'cls': cls, 'runs': []}
    for run, label in RUNS:
        d, cmap, by, st = cache.get((run, part)) or ps_load(run, part); cache[(run, part)] = (d, cmap, by, st)
        kept = tp = real = 0; scores = []
        for im in d['images']:
            gt = tby[tfn[im['file_name']]]
            ps = [[*a['bbox'], cmap[a['category_id']], a['score']] for a in by[im['id']] if a['score'] < 1 and cmap[a['category_id']] == cls]
            m = match(gt, ps, [cls]); kept += len(m); tp += sum(x[6] for x in m); real += sum(1 for g in gt if g[4] == cls)
            scores += [(x[5], x[6]) for x in m]
        row['runs'].append({'label': label, 'kept': kept, 'tp': tp, 'real': real})
        if run == 'aitod2_A1A2': row['scores'] = scores
        if run == 'aitod2_A1A2_C2C3': row['tau'] = st['thresholds'][CL[cls]]
    sc = np.array(row.pop('scores'))
    bins = np.linspace(0.1, 1.0, 37)
    row['hist'] = {'edges': bins.tolist(), 'tp': np.histogram(sc[sc[:, 1] == 1, 0], bins)[0].tolist(), 'fp': np.histogram(sc[sc[:, 1] == 0, 0], bins)[0].tolist()}
    stats.append(row)
D['psStats'] = stats
json.dump(D, open(OUT + '/demo_data.json', 'w'), separators=(',', ':'))
print('ok', os.path.getsize(OUT + '/demo_data.json'))
for r in stats: print(r['stage'], CL[r['cls']], r.get('tau'), r['runs'])
