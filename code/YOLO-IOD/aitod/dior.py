"""V2: DIOR-IOD for the incremental pipeline (STAR-IOD protocol).

Two copies of the data can be used (config.env DIOR_SOURCE):
  stariod  : the DIOR-IOD annotation jsons released by STAR-IOD (Baidu
             Netdisk; github.com/zyt95579/STAR-IOD), found under
             DIOR_IOD_ROOT. The release (26 Nov) has annotation/{train.json,
             test_task_12.json, train_task_*.json, ...} (10+10) and
             4task/... (5+5+5+5); we read train.json (all 20 classes) and
             test_task_12.json (all 20 classes, = 4task/test_task_1234.json)
             and build the stages ourselves (prepare_data.py reproduces
             every per-task file of the release exactly). Images are looked
             up under DIOR_IMAGE_ROOT (config.env; default DIOR_IOD_ROOT):
             the image files are the official DIOR images (same names).
             Test labels are kept exactly as released, including 3
             zero-area boxes (evaluation identical to STAR-IOD); in the
             training labels zero-area boxes are dropped (3 boxes).
  official : the official DIOR release (e.g. Zenodo record 11213149,
             DIOR-VOC.zip): VOC xml per image + ImageSets train/val/test
             lists. Training set = DIOR_OFFICIAL_TRAIN ('trainval' by
             default, as DIOR papers do), evaluation set = test.
Either way the per-class instance counts must equal STAR-IOD Table 1
(aitod/check_dior_split.py); only then are the splits the same.

Cleaning (same rules as AI-TOD, prepare_data.clean_split): raw class names
-> the text names of common.DIOR_NAMES; image / annotation / category ids
renumbered from 1 (pycocotools treats annotation id 0 as unmatched); boxes
with width or height < 1 px, or outside the image, dropped; area = w*h,
segmentation = box polygon. Category ids follow common.DIOR_NAMES.
"""
import collections
import json
import os
import os.path as osp
import random
import re
import xml.etree.ElementTree as ET

DIOR_IMAGE_ROOT = os.environ.get('DIOR_IMAGE_ROOT', '') or None
_CONFIG_ENV = osp.join(osp.dirname(osp.abspath(__file__)), '..', '..',
                       'config.env')


def _config_env():
    """DIOR_* values from the project's config.env, read when the data are
    prepared. A job sources config.env only once at its start, so a job
    that was already running when the DIOR settings changed (26 Nov: Job A,
    item dior_10_10_baseline) would otherwise prepare DIOR with outdated
    settings. config.env is the authority; the environment is the fallback
    (e.g. the PC, where config.env holds the DGX paths, is checked with
    explicit environment variables and DIOR_ENV_FROM_CONFIG=0)."""
    if os.environ.get('DIOR_ENV_FROM_CONFIG', '1') == '0' or \
            not osp.isfile(_CONFIG_ENV):
        return {}
    out = {}
    with open(_CONFIG_ENV) as f:
        for ln in f:
            m = re.match(r'\s*export\s+(DIOR_[A-Z_]+)=([^\s#]*)', ln)
            if m:
                out[m.group(1)] = m.group(2).strip('"\'')
    return out

from aitod.common import (DIOR_IOD_ROOT, DIOR_NAMES, DIOR_OFFICIAL_TRAIN,
                          DIOR_ROOT, DIOR_SOURCE, load_json, log)

# normalised raw name (lower case, letters/digits only) -> text name
_ALIASES = {
    'airplane': 'airplane', 'aeroplane': 'airplane', 'plane': 'airplane',
    'airport': 'airport',
    'baseballfield': 'baseball field', 'basketballcourt': 'basketball court',
    'bridge': 'bridge', 'chimney': 'chimney', 'dam': 'dam',
    'expresswayservicearea': 'expressway service area',
    'servicearea': 'expressway service area', 'esa': 'expressway service area',
    'expresswaytollstation': 'expressway toll station',
    'tollstation': 'expressway toll station',
    'ets': 'expressway toll station',
    'golffield': 'golf course', 'golfcourse': 'golf course',
    'groundtrackfield': 'ground track field',
    'harbor': 'harbor', 'harbour': 'harbor', 'overpass': 'overpass',
    'ship': 'ship', 'stadium': 'stadium', 'storagetank': 'storage tank',
    'tenniscourt': 'tennis court', 'trainstation': 'train station',
    'vehicle': 'vehicle', 'windmill': 'windmill',
}
assert sorted(set(_ALIASES.values())) == sorted(DIOR_NAMES)


def text_name(raw):
    key = re.sub(r'[^a-z0-9]', '', str(raw).lower())
    if key not in _ALIASES:
        raise KeyError(f'unknown DIOR class name {raw!r}')
    return _ALIASES[key]


def _clean(images, anns_raw, keep_degenerate=False, stats=None):
    """images: list of dict(key, file_name, width, height) (key = any id);
    anns_raw: list of (image key, raw class name, x, y, w, h).
    keep_degenerate: keep boxes with width or height < 1 px whose corner
    lies inside the image (STAR-IOD test labels: kept for an identical
    evaluation). stats (dict, optional) gets 'dropped_by_class' and
    'kept_degenerate'.
    Returns (coco dict with categories = DIOR_NAMES, dropped boxes)."""
    cats = [{'id': i + 1, 'name': n, 'supercategory': 'object'}
            for i, n in enumerate(DIOR_NAMES)]
    cid = {n: i + 1 for i, n in enumerate(DIOR_NAMES)}
    out_imgs, imap = [], {}
    for new_id, im in enumerate(sorted(images, key=lambda x: str(x['key'])),
                                start=1):
        imap[im['key']] = new_id
        out_imgs.append({'id': new_id, 'file_name': im['file_name'],
                         'width': int(im['width']),
                         'height': int(im['height'])})
    wh = {i['id']: (i['width'], i['height']) for i in out_imgs}
    anns, dropped = [], 0
    by_cls, kept_deg = collections.Counter(), 0
    for key, raw, x, y, w, h in anns_raw:
        iid = imap[key]
        W, H = wh[iid]
        iw = max(0.0, min(x + w, W) - max(x, 0.0))
        ih = max(0.0, min(y + h, H) - max(y, 0.0))
        if w < 1 or h < 1 or iw * ih <= 0:
            inside = 0 <= x <= W and 0 <= y <= H and w >= 0 and h >= 0
            if not (keep_degenerate and inside):
                dropped += 1
                by_cls[text_name(raw)] += 1
                continue
            kept_deg += 1
        anns.append({'id': len(anns) + 1, 'image_id': iid,
                     'category_id': cid[text_name(raw)],
                     'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0,
                     'segmentation': [[x, y, x + w, y, x + w, y + h,
                                       x, y + h]]})
    if stats is not None:
        stats['dropped_by_class'] = dict(by_cls)
        stats['kept_degenerate'] = kept_deg
    return {'images': out_imgs, 'annotations': anns,
            'categories': cats}, dropped


# ------------------------------------------------------------- STAR-IOD
def _jsons(root):
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith('.json'):
                out.append(osp.join(dp, f))
    return sorted(out)


def _coco_full(path):
    """True if the json is a COCO detection file with all 20 DIOR classes."""
    try:
        with open(path) as f:
            d = json.load(f)
        names = {text_name(c['name']) for c in d.get('categories', [])}
        return 'images' in d and 'annotations' in d and \
            names == set(DIOR_NAMES)
    except Exception:
        return False


def find_stariod_jsons(root=DIOR_IOD_ROOT):
    """(train json, test json) of the STAR-IOD release. Stops with the list
    of json files found when it cannot decide (then the loader is adapted
    to the release's real layout before any run)."""
    cands = [p for p in _jsons(root) if _coco_full(p)]
    low = lambda p: osp.basename(p).lower()     # noqa: E731
    # release of 26 Nov: annotation/train.json + annotation/test_task_12.json
    # (4task/test_task_1234.json is the same test set): take that pair
    exact_tr = [p for p in cands if low(p) == 'train.json']
    if len(exact_tr) == 1:
        same = [p for p in cands if low(p) == 'test_task_12.json' and
                osp.dirname(p) == osp.dirname(exact_tr[0])]
        if len(same) == 1:
            return exact_tr[0], same[0]
    tr = [p for p in cands if 'train' in low(p)]
    te = [p for p in cands if ('val' in low(p) or 'test' in low(p))
          and 'train' not in low(p)]
    if len(tr) != 1 or len(te) != 1:
        raise SystemExit(
            'DIOR-IOD (STAR-IOD release): could not identify exactly one '
            f'training and one evaluation json with all 20 classes under '
            f'{root}.\n  all json files: {_jsons(root)}\n  with all 20 '
            f'classes: {cands}\nSend this message: the loader is adapted to '
            'the files of the release (aitod/dior.py).')
    return tr[0], te[0]


def load_stariod_split(path, keep_degenerate=False, stats=None):
    raw = load_json(path)
    names = {c['id']: c['name'] for c in raw['categories']}
    imgs = [{'key': im['id'], 'file_name': osp.basename(im['file_name']),
             'width': im['width'], 'height': im['height']}
            for im in raw['images']]
    anns = [(a['image_id'], names[a['category_id']],
             *[float(v) for v in a['bbox']])
            for a in sorted(raw['annotations'], key=lambda a: a['id'])
            if not a.get('iscrowd', 0)]
    return _clean(imgs, anns, keep_degenerate=keep_degenerate, stats=stats)


# ------------------------------------------------------------- official
def _find_dir_with(root, ext, prefer=()):
    counts = collections.Counter()
    for dp, _, fs in os.walk(root):
        n = sum(1 for f in fs if f.lower().endswith(ext))
        if n:
            counts[dp] = n
    if not counts:
        return None
    pref = [d for d in counts if any(p in d.lower() for p in prefer)]
    pool = pref or list(counts)
    return max(pool, key=lambda d: counts[d])


def official_split_ids(root=DIOR_ROOT):
    """{'train': [...], 'val': [...], 'test': [...]} image ids (file stems)
    from the ImageSets lists of the official release."""
    found = {}
    for dp, _, fs in os.walk(root):
        for name in ('train', 'val', 'test'):
            if f'{name}.txt' in fs and name not in found:
                with open(osp.join(dp, f'{name}.txt')) as f:
                    found[name] = [ln.strip() for ln in f if ln.strip()]
    missing = [n for n in ('train', 'val', 'test') if n not in found]
    if missing:
        raise SystemExit(f'official DIOR: split list(s) {missing} '
                         f'(<name>.txt) not found under {root}')
    return found


def parse_voc(xml_path):
    r = ET.parse(xml_path).getroot()
    size = r.find('size')
    W, H = int(float(size.find('width').text)), \
        int(float(size.find('height').text))
    objs = []
    for o in r.findall('object'):
        bb = o.find('bndbox')
        if bb is None:
            bb = o.find('robndbox')
        x1, y1, x2, y2 = [float(bb.find(k).text)
                          for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        # VOC: 1-based inclusive pixel coordinates -> 0-based x, y, w, h
        objs.append((o.find('name').text.strip(), x1 - 1, y1 - 1,
                     x2 - x1 + 1, y2 - y1 + 1))
    return W, H, objs


def load_official_split(ids, root=DIOR_ROOT):
    xml_dir = _find_dir_with(root, '.xml', prefer=('horizontal',))
    if xml_dir is None:
        raise SystemExit(f'official DIOR: no xml annotations under {root}')
    imgs, anns = [], []
    for stem in ids:
        W, H, objs = parse_voc(osp.join(xml_dir, stem + '.xml'))
        imgs.append({'key': stem, 'file_name': stem + '.jpg', 'width': W,
                     'height': H})
        anns += [(stem, n, x, y, w, h) for n, x, y, w, h in objs]
    return _clean(imgs, anns)


def official_train_ids(split_ids, which=DIOR_OFFICIAL_TRAIN):
    if which == 'trainval':
        return split_ids['train'] + split_ids['val']
    return split_ids[which]


# ------------------------------------------------------------- public
def monitor_subset(test, n, seed):
    """Fixed seeded subset of the test images (all their boxes): used ONLY
    for the monitoring validations inside the trainings."""
    ids = sorted(im['id'] for im in test['images'])
    keep = set(random.Random(seed).sample(ids, min(n, len(ids))))
    return {'images': [im for im in test['images'] if im['id'] in keep],
            'annotations': [a for a in test['annotations']
                            if a['image_id'] in keep],
            'categories': test['categories']}


def load(source=None):
    """Returns dict(train, test, image_root, dropped, source, files).
    source None = DIOR_SOURCE of config.env (read now), else of the
    environment."""
    cfg = _config_env()
    if source is None:
        source = cfg.get('DIOR_SOURCE', DIOR_SOURCE)
    iod_root = cfg.get('DIOR_IOD_ROOT', DIOR_IOD_ROOT)
    img_root = cfg.get('DIOR_IMAGE_ROOT', DIOR_IMAGE_ROOT or '') or None
    if source == 'stariod':
        tr_p, te_p = find_stariod_jsons(iod_root)
        log(f'DIOR-IOD (STAR-IOD release): train {tr_p}, test {te_p}')
        st_tr, st_te = {}, {}
        train, d_tr = load_stariod_split(tr_p, stats=st_tr)
        test, d_te = load_stariod_split(te_p, keep_degenerate=True,
                                        stats=st_te)
        root, files = img_root or iod_root, [tr_p, te_p]
        log(f'DIOR-IOD: images from {root}; train: dropped zero-area boxes '
            f'{st_tr["dropped_by_class"]}; test: kept zero-area boxes '
            f'{st_te["kept_degenerate"]} (as released)')
        return dict(train=train, test=test, image_root=root,
                    dropped={'train': d_tr, 'test': d_te}, source=source,
                    files=files,
                    dropped_by_class={'train': st_tr['dropped_by_class'],
                                      'test': st_te['dropped_by_class']})
    elif source == 'official':
        ids = official_split_ids()
        log(f'official DIOR from {DIOR_ROOT}: train = {DIOR_OFFICIAL_TRAIN}'
            f' ({len(official_train_ids(ids))} images), test '
            f'{len(ids["test"])} images')
        train, d_tr = load_official_split(official_train_ids(ids))
        test, d_te = load_official_split(ids['test'])
        root, files = DIOR_ROOT, [f'ImageSets {DIOR_OFFICIAL_TRAIN} / test']
    else:
        raise SystemExit(f'DIOR_SOURCE must be stariod or official, not '
                         f'{source!r} (config.env)')
    return dict(train=train, test=test, image_root=root,
                dropped={'train': d_tr, 'test': d_te}, source=source,
                files=files)
