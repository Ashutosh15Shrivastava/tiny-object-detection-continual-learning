"""Prepare AI-TOD (v2 annotations) for the YOLO-IOD incremental pipeline.

What this does (mirrors script/coco2017_split.py and script/loco_coco_split.py
of the original repo, adapted to AI-TOD):
  1. Load aitod_train_v2.json / aitod_val_v2.json from the dataset folder.
  2. Clean them:
       * category names -> natural words given to YOLO-World
         (storage-tank -> "storage tank", swimming-pool -> "swimming pool",
          wind-mill -> "windmill")
       * image / annotation / category ids re-numbered from 1
         (pycocotools treats annotation id 0 as "unmatched", which silently
          breaks evaluation; AI-TOD v2 starts its ids at 0)
       * boxes with width or height < 1 px are dropped (cannot be learned or
         matched; mmdet drops them in training anyway)
       * area = w*h and segmentation = box polygon (AI-TOD has box polygons)
  3. For every incremental setting write per-stage train / val json files and
     the class-text files exactly in the format the YOLO-IOD configs expect:
       train_part{t}.json  : images containing stage-t classes, only stage-t
                             annotations, categories = classes of stages 0..t
       val_part{t}.json    : images containing any class of stages 0..t,
                             annotations of stages 0..t (cumulative eval)
       texts_stage{t}.json : [[name], ...] for stages 0..t
       texts_cur{t}.json   : [[name], ...] for stage t only
     LoCo settings use the paper's protocol: classes are grouped to minimise
     cross-group co-occurrence, then every training image is randomly
     assigned (seed 42) to ONE of the groups it contains.
  4. Write a manifest.json per setting (used by the pipeline driver).

BTPYOLOAITOD: the same per-setting logic serves several datasets
(aitod/common.py DATASETS; V2 adds dior_iod, see aitod/dior.py):
  aitod      : AI-TOD-v2 train -> val (exactly as above, = v1)
  aitod_test : AI-TOD-v2 trainval -> test. Labels from AITOD_V2_FULL_ROOT,
               images from DATASET_ROOT. A held-out 3 % of the trainval
               images (seeded) is NOT trained on and is the validation set
               used to pick 'best'; every stage also gets test_part{t}.json
               (all classes seen so far, like val_part) for the final
               evaluation. The test set is never used for any choice.
  coco       : MS COCO 2017 train -> val2017 (YOLO-IOD's benchmark). Ids and
               polygons are kept as released (the mask-refine pipeline uses
               the polygons); the image order of the json is kept, so the
               LoCo random assignment (seed 42) is the one of the released
               script/loco_coco_split.py, whose fixed LoCo groups are used.
"""
import importlib.util
import argparse
import collections
import itertools
import os
import os.path as osp
import random

from aitod.common import (AITOD_NAMES, AITOD_RAW_NAMES, AITOD_V2_FULL_ROOT,
                          COCO_NAMES, COCO_ROOT, DATASET_ROOT, DATASETS,
                          LOCO_MIN_STAGE_IMAGES, LOCO_RELEASE_SCRIPT,
                          RAW_TO_TEXT, SETTINGS, SMOKE_HP, atomic_write_json,
                          dataset_settings, load_json, log, setting_groups)

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


# --------------------------------------------------------------------------
def find_annotation(root, name):
    """Find an annotation file (e.g. aitod_train_v2.json) under root."""
    hits = []
    for dirpath, _, files in os.walk(root):
        if name in files:
            hits.append(osp.join(dirpath, name))
    if not hits:
        raise FileNotFoundError(
            f'{name} not found anywhere under {root}. '
            'Did setup/02_download_dataset.sh finish?')
    hits.sort(key=len)
    return hits[0]


def index_images(root):
    """basename -> list of directories containing it."""
    index = collections.defaultdict(list)
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                index[f].append(dirpath)
    return index


def resolve_image_dir(file_names, index, link_dir):
    """Return one directory holding all images of a split.

    If the images of a split are not all in one folder, a folder of symlinks
    is created in link_dir so the configs can still use one data_prefix.
    """
    missing = [f for f in file_names if f not in index]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} images listed in the annotations were not found '
            f'under the dataset folder (first few: {missing[:5]}).')
    counter = collections.Counter()
    for f in file_names:
        for d in index[f]:
            counter[d] += 1
    best_dir, best_n = counter.most_common(1)[0]
    if best_n == len(file_names):
        return best_dir
    os.makedirs(link_dir, exist_ok=True)
    for f in file_names:
        dst = osp.join(link_dir, f)
        if not osp.lexists(dst):
            os.symlink(osp.join(index[f][0], f), dst)
    return link_dir


# --------------------------------------------------------------------------
def clean_split(raw):
    """Clean one raw AI-TOD v2 json (see module docstring)."""
    raw_cat_name = {c['id']: c['name'] for c in raw['categories']}
    unknown = set(raw_cat_name.values()) - set(AITOD_RAW_NAMES)
    assert not unknown, f'unexpected categories {unknown}'
    name_to_newid = {RAW_TO_TEXT.get(n, n): i + 1
                     for i, n in enumerate(AITOD_RAW_NAMES)}
    categories = [{'id': i + 1, 'name': n, 'supercategory': 'object'}
                  for i, n in enumerate(AITOD_NAMES)]

    images, img_map = [], {}
    for new_id, im in enumerate(sorted(raw['images'], key=lambda x: x['id']),
                                start=1):
        img_map[im['id']] = new_id
        images.append({'id': new_id, 'file_name': im['file_name'],
                       'width': im['width'], 'height': im['height']})
    img_wh = {im['id']: (im['width'], im['height']) for im in images}

    anns, dropped = [], 0
    for a in sorted(raw['annotations'], key=lambda x: x['id']):
        x, y, w, h = [float(v) for v in a['bbox']]
        iid = img_map[a['image_id']]
        W, H = img_wh[iid]
        inter_w = max(0.0, min(x + w, W) - max(x, 0.0))
        inter_h = max(0.0, min(y + h, H) - max(y, 0.0))
        if w < 1 or h < 1 or inter_w * inter_h <= 0:
            dropped += 1
            continue
        name = RAW_TO_TEXT.get(raw_cat_name[a['category_id']],
                               raw_cat_name[a['category_id']])
        anns.append({
            'id': len(anns) + 1, 'image_id': iid,
            'category_id': name_to_newid[name],
            'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0,
            'segmentation': [[x, y, x + w, y, x + w, y + h, x, y + h]]})
    return {'images': images, 'annotations': anns,
            'categories': categories}, dropped


def subset_for_smoke(data, per_class, seed=0, max_objs=None):
    """Small deterministic subset that still contains every class.
    Images with more than `max_objs` objects are avoided (when a class has
    enough other images) so the smoke test needs little GPU memory."""
    n_objs = collections.Counter(a['image_id'] for a in data['annotations'])
    by_class = collections.defaultdict(list)
    for a in data['annotations']:
        by_class[a['category_id']].append(a['image_id'])
    if max_objs:
        for cid in by_class:
            small = [i for i in by_class[cid] if n_objs[i] <= max_objs]
            if len(set(small)) >= per_class:
                by_class[cid] = small
    rng = random.Random(seed)
    chosen = set()
    for cid in sorted(by_class):
        ids = sorted(set(by_class[cid]))
        rng.shuffle(ids)
        n = 0
        for iid in ids:
            if n >= per_class:
                break
            if iid not in chosen:
                chosen.add(iid)
                n += 1
    return {'images': [im for im in data['images'] if im['id'] in chosen],
            'annotations': [a for a in data['annotations']
                            if a['image_id'] in chosen],
            'categories': data['categories']}


# --------------------------------------------------------------------------
def remap_categories(data, order):
    """Category ids 1..N following `order` (label index = position in order).

    mmdet maps labels by the order of the categories list, so the category
    list must follow the class order of the setting.
    """
    old_name = {c['id']: c['name'] for c in data['categories']}
    new_id = {n: i + 1 for i, n in enumerate(order)}
    cats = [{'id': i + 1, 'name': n, 'supercategory': 'object'}
            for i, n in enumerate(order)]
    anns = []
    for a in data['annotations']:
        b = dict(a)
        b['category_id'] = new_id[old_name[a['category_id']]]
        anns.append(b)
    return {'images': data['images'], 'annotations': anns,
            'categories': cats}


def image_class_sets(data):
    s = collections.defaultdict(set)
    for a in data['annotations']:
        s[a['image_id']].add(a['category_id'])
    return s


def cooccurrence(data, names):
    cid_name = {c['id']: c['name'] for c in data['categories']}
    idx = {n: i for i, n in enumerate(names)}
    A = [[0] * len(names) for _ in names]
    for cats in image_class_sets(data).values():
        ns = sorted(idx[cid_name[c]] for c in cats)
        for i, j in itertools.combinations(ns, 2):
            A[i][j] += 1
            A[j][i] += 1
    return A


def _partitions(items, sizes):
    if not sizes:
        yield []
        return
    for comb in itertools.combinations(items, sizes[0]):
        rest = [x for x in items if x not in comb]
        for p in _partitions(rest, sizes[1:]):
            yield [list(comb)] + p


def loco_groups(train, order, sizes):
    """LoCo class grouping: the partition with the given group sizes that
    minimises the number of images whose classes fall in different groups
    (sum of cross-group co-occurrence weights), as in the paper. Exhaustive
    search is exact for 8 classes. Ties -> first in `order` enumeration.
    Groups of equal size are ordered by their first class in `order`."""
    A = cooccurrence(train, order)
    n = len(order)
    best = None
    for p in _partitions(list(range(n)), sizes):
        g_of = {c: gi for gi, g in enumerate(p) for c in g}
        cost = sum(A[i][j] for i in range(n) for j in range(i + 1, n)
                   if g_of[i] != g_of[j])
        if best is None or cost < best[0]:
            best = (cost, p)
    cost, p = best
    if len(set(sizes)) == 1:
        p = sorted(p, key=min)
    return [[order[i] for i in g] for g in p], cost, A


# --------------------------------------------------------------------------
def build_train_parts(train, groups, protocol, seed=42):
    """Returns list of per-stage train jsons."""
    cid = {c['name']: c['id'] for c in train['categories']}
    group_ids = [set(cid[n] for n in g) for g in groups]
    cls_sets = image_class_sets(train)
    anns_by_img = collections.defaultdict(list)
    for a in train['annotations']:
        anns_by_img[a['image_id']].append(a)

    assign = {}
    if protocol == 'loco':
        rng = random.Random(seed)
        for im in train['images']:
            present = sorted(gi for gi, gids in enumerate(group_ids)
                             if cls_sets.get(im['id'], set()) & gids)
            if present:
                assign[im['id']] = rng.choice(present)

    parts = []
    cum_cats = []
    for t, gids in enumerate(group_ids):
        cum_cats += [c for c in train['categories'] if c['id'] in gids]
        imgs, anns = [], []
        for im in train['images']:
            if protocol == 'loco':
                if assign.get(im['id']) != t:
                    continue
            elif not (cls_sets.get(im['id'], set()) & gids):
                continue
            sel = [a for a in anns_by_img[im['id']] if a['category_id'] in gids]
            imgs.append(im)
            anns.extend(sel)
        parts.append({'images': imgs, 'annotations': anns,
                      'categories': list(cum_cats)})
    return parts


def build_val_parts(val, groups, protocol):
    cid = {c['name']: c['id'] for c in val['categories']}
    cls_sets = image_class_sets(val)
    anns_by_img = collections.defaultdict(list)
    for a in val['annotations']:
        anns_by_img[a['image_id']].append(a)
    parts, cum_ids, cum_cats = [], set(), []
    for g in groups:
        gids = set(cid[n] for n in g)
        cum_ids |= gids
        cum_cats += [c for c in val['categories'] if c['id'] in gids]
        imgs, anns = [], []
        for im in val['images']:
            present = cls_sets.get(im['id'], set())
            # LoCo split_val keeps images without any annotation as well
            keep = bool(present & cum_ids) or (protocol == 'loco'
                                               and not present)
            if not keep:
                continue
            imgs.append(im)
            anns.extend(a for a in anns_by_img[im['id']]
                        if a['category_id'] in cum_ids)
        parts.append({'images': imgs, 'annotations': anns,
                      'categories': list(cum_cats)})
    return parts


def part_stats(part):
    cname = {c['id']: c['name'] for c in part['categories']}
    per_cls = collections.Counter(cname[a['category_id']]
                                  for a in part['annotations'])
    return {'images': len(part['images']),
            'annotations': len(part['annotations']),
            'per_class_annotations': dict(per_cls)}


# --------------------------------------------------------------------------
def find_json(root, must, must_not=()):
    """Annotation file under root whose path (lower case) contains every
    word of `must` and none of `must_not` (AI-TOD-v2 full release)."""
    hits = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith('.json'):
                continue
            path = osp.join(dirpath, f)
            low = path.lower()
            if all(w in low for w in must) and \
                    not any(w in low for w in must_not):
                hits.append(path)
    if not hits:
        raise FileNotFoundError(
            f'no annotation json with {must} (and without {list(must_not)}) '
            f'under {root}. Did setup/05_download_aitod_v2_full.sh finish?')
    hits.sort(key=len)
    if len(hits) > 1:
        log(f'several candidates for {must}: {hits}; using {hits[0]}')
    return hits[0]


def heldout_split(data, share, seed):
    """(train_part, heldout_part): a seeded random share of the images."""
    ids = sorted(im['id'] for im in data['images'])
    rng = random.Random(seed)
    rng.shuffle(ids)
    held = set(ids[:max(1, int(round(share * len(ids))))])

    def pick(keep):
        return {'images': [im for im in data['images']
                           if (im['id'] in held) == keep],
                'annotations': [a for a in data['annotations']
                                if (a['image_id'] in held) == keep],
                'categories': data['categories']}
    return pick(False), pick(True)


def load_coco_split(path):
    """COCO json -> same structure with category names; image order, ids,
    boxes, crowd flags and polygons kept as released."""
    raw = load_json(path)
    names = {c['id']: c['name'] for c in raw['categories']}
    assert sorted(names.values()) == sorted(COCO_NAMES), 'not COCO-80'
    by_name = {n: i + 1 for i, n in enumerate(COCO_NAMES)}
    cats = [{'id': i + 1, 'name': n, 'supercategory': 'object'}
            for i, n in enumerate(COCO_NAMES)]
    anns = []
    for a in raw['annotations']:
        b = dict(a)
        b['category_id'] = by_name[names[a['category_id']]]
        anns.append(b)
    assert min((a['id'] for a in anns), default=1) >= 1
    imgs = [{'id': im['id'], 'file_name': im['file_name'],
             'width': im['width'], 'height': im['height']}
            for im in raw['images']]
    return {'images': imgs, 'annotations': anns, 'categories': cats}


def release_loco_groups(var_name):
    """Fixed LoCo groups of the released script/loco_coco_split.py, each
    group sorted in COCO category order (the order the released script's
    category lists end up in)."""
    spec = importlib.util.spec_from_file_location('loco_coco_split',
                                                  LOCO_RELEASE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pos = {n: i for i, n in enumerate(COCO_NAMES)}
    return [sorted(g, key=pos.__getitem__) for g in getattr(mod, var_name)]


def load_dataset(dataset, smoke):
    """Returns dict(train, val, test (or None), image_root, dropped)."""
    spec = DATASETS[dataset]
    if dataset == 'aitod':
        log(f'Preparing AI-TOD-v2 train -> val from {DATASET_ROOT}')
        train, d_tr = clean_split(load_json(
            find_annotation(DATASET_ROOT, 'aitod_train_v2.json')))
        val, d_va = clean_split(load_json(
            find_annotation(DATASET_ROOT, 'aitod_val_v2.json')))
        return dict(train=train, val=val, test=None, image_root=DATASET_ROOT,
                    dropped={'train': d_tr, 'val': d_va})
    if dataset == 'aitod_test':
        log(f'Preparing AI-TOD-v2 trainval -> test: labels from '
            f'{AITOD_V2_FULL_ROOT}, images from {DATASET_ROOT}')
        tv, d_tv = clean_split(load_json(find_json(
            AITOD_V2_FULL_ROOT, ['trainval', 'v2'])))
        test, d_te = clean_split(load_json(find_json(
            AITOD_V2_FULL_ROOT, ['test', 'v2'], must_not=['trainval'])))
        train, held = heldout_split(tv, spec['heldout_share'],
                                    spec['heldout_seed'])
        log(f'trainval {len(tv["images"])} images -> train '
            f'{len(train["images"])} + held-out {len(held["images"])} '
            f'(used only to pick the best checkpoint)')
        return dict(train=train, val=held, test=test,
                    image_root=DATASET_ROOT,
                    dropped={'trainval': d_tv, 'test': d_te})
    if dataset == 'dior_iod':
        # V2: DIOR-IOD, STAR-IOD protocol (aitod/dior.py): train -> test;
        # val = a fixed seeded subset of the test images, used only for the
        # monitoring validations inside the trainings (never for a choice);
        # every stage's final evaluation uses test_part{t}.json
        from aitod import dior
        d = dior.load()
        val = dior.monitor_subset(d['test'], spec['monitor_images'],
                                  spec['monitor_seed'])
        log(f'DIOR-IOD ({d["source"]}): train {len(d["train"]["images"])} '
            f'images, test {len(d["test"]["images"])} images, monitoring '
            f'subset of the test images {len(val["images"])}')
        return dict(train=d['train'], val=val, test=d['test'],
                    image_root=d['image_root'], dropped=d['dropped'])
    if dataset == 'coco':
        log(f'Preparing MS COCO 2017 train -> val from {COCO_ROOT}')
        train = load_coco_split(find_annotation(COCO_ROOT,
                                                'instances_train2017.json'))
        val = load_coco_split(find_annotation(COCO_ROOT,
                                              'instances_val2017.json'))
        return dict(train=train, val=val, test=None, image_root=COCO_ROOT,
                    dropped={})
    raise KeyError(dataset)


def prepare(out_dir, smoke=False, dataset='aitod', settings=None):
    os.makedirs(out_dir, exist_ok=True)
    log(f'Preparing data ({dataset}) -> {out_dir} (smoke={smoke})')
    d = load_dataset(dataset, smoke)
    train, val, test = d['train'], d['val'], d['test']
    log(f'train {len(train["images"])} imgs / {len(train["annotations"])} '
        f'boxes, val {len(val["images"])} imgs / {len(val["annotations"])} '
        f'boxes' + (f', test {len(test["images"])} imgs / '
                    f'{len(test["annotations"])} boxes' if test else '')
        + f' (dropped degenerate boxes: {d["dropped"]})')
    if smoke:
        train = subset_for_smoke(train, SMOKE_HP['train_imgs_per_class'],
                                 max_objs=SMOKE_HP['max_objs_per_img'])
        val = subset_for_smoke(val, SMOKE_HP['val_imgs_per_class'], seed=1,
                               max_objs=SMOKE_HP['max_objs_per_img'])
        if test:
            test = subset_for_smoke(test, SMOKE_HP['val_imgs_per_class'],
                                    seed=2,
                                    max_objs=SMOKE_HP['max_objs_per_img'])
        log(f'smoke subset: train {len(train["images"])} imgs, '
            f'val {len(val["images"])} imgs')

    dataset_root = d['image_root']
    log('indexing image files ...')
    index = index_images(dataset_root)
    train_dir = resolve_image_dir([im['file_name'] for im in train['images']],
                                  index, osp.join(out_dir, 'image_links',
                                                  'train'))
    val_dir = resolve_image_dir([im['file_name'] for im in val['images']],
                                index, osp.join(out_dir, 'image_links', 'val'))
    test_dir = resolve_image_dir([im['file_name'] for im in test['images']],
                                 index, osp.join(out_dir, 'image_links',
                                                 'test')) if test else None
    log(f'train images: {train_dir}')
    log(f'val images  : {val_dir}')
    if test_dir:
        log(f'test images : {test_dir}')
    if dataset == 'aitod':
        atomic_write_json(train, osp.join(out_dir, 'aitod_train_clean.json'))
        atomic_write_json(val, osp.join(out_dir, 'aitod_val_clean.json'))

    summary = {'dataset': dataset, 'dataset_root': dataset_root,
               'smoke': smoke,
               'train_img_dir': train_dir, 'val_img_dir': val_dir,
               'test_img_dir': test_dir,
               'dropped_degenerate_boxes': d['dropped'],
               'train': part_stats(train), 'val': part_stats(val),
               'test': part_stats(test) if test else None,
               'settings': {}}

    for name in (settings or dataset_settings(dataset)):
        spec = SETTINGS[name]
        sdir = osp.join(out_dir, name)
        os.makedirs(sdir, exist_ok=True)
        protocol, sizes, order = spec['protocol'], spec['sizes'], spec['order']
        loco_info = None
        if protocol == 'loco' and spec.get('release_groups'):
            groups = release_loco_groups(spec['release_groups'])
            assert [len(g) for g in groups] == list(sizes), (name, sizes)
            loco_info = {'groups_from': LOCO_RELEASE_SCRIPT + ':'
                         + spec['release_groups']}
            order = [n for g in groups for n in g]
        elif protocol == 'loco':
            tr_tmp = remap_categories(train, order)
            groups, cost, A = loco_groups(tr_tmp, order, sizes)
            loco_info = {'cross_group_cooccurrence': cost,
                         'cooccurrence_matrix': {'classes': order, 'A': A}}
            order = [n for g in groups for n in g]
        else:
            groups = setting_groups(order, sizes)
        tr = remap_categories(train, order)
        va = remap_categories(val, order)
        te = remap_categories(test, order) if test else None

        manifest = {'setting': name, 'protocol': protocol,
                    'paper_equivalent': spec['paper'], 'order': order,
                    'groups': groups, 'num_stages': len(groups),
                    'train_img_dir': train_dir, 'val_img_dir': val_dir,
                    'skipped': False, 'skip_reason': '', 'stages': []}
        if loco_info:
            manifest['loco'] = loco_info
        if te is not None:
            manifest['test_img_dir'] = test_dir

        if protocol == 'joint':
            tr_path = osp.join(sdir, 'train_all.json')
            va_path = osp.join(sdir, 'val_all.json')
            atomic_write_json(tr, tr_path)
            atomic_write_json(va, va_path)
            tx = osp.join(sdir, 'texts_all.json')
            atomic_write_json([[n] for n in order], tx)
            manifest['stages'].append({
                'stage': 0, 'classes': order, 'cumulative_classes': order,
                'train_json': tr_path, 'val_json': va_path,
                'texts_stage': tx, 'texts_cur': tx,
                'train_stats': part_stats(tr), 'val_stats': part_stats(va)})
            if te is not None:
                te_path = osp.join(sdir, 'test_all.json')
                atomic_write_json(te, te_path)
                manifest['stages'][0]['test_json'] = te_path
        else:
            tparts = build_train_parts(tr, groups, protocol)
            vparts = build_val_parts(va, groups, protocol)
            teparts = build_val_parts(te, groups, protocol) \
                if te is not None else [None] * len(groups)
            cum = []
            for t, (g, tp, vp) in enumerate(zip(groups, tparts, vparts)):
                cum = cum + g
                tr_path = osp.join(sdir, f'train_part{t}.json')
                va_path = osp.join(sdir, f'val_part{t}.json')
                ts_path = osp.join(sdir, f'texts_stage{t}.json')
                tc_path = osp.join(sdir, f'texts_cur{t}.json')
                atomic_write_json(tp, tr_path)
                atomic_write_json(vp, va_path)
                atomic_write_json([[n] for n in cum], ts_path)
                atomic_write_json([[n] for n in g], tc_path)
                manifest['stages'].append({
                    'stage': t, 'classes': g, 'cumulative_classes': list(cum),
                    'train_json': tr_path, 'val_json': va_path,
                    'texts_stage': ts_path, 'texts_cur': tc_path,
                    'train_stats': part_stats(tp),
                    'val_stats': part_stats(vp)})
                if teparts[t] is not None:
                    te_path = osp.join(sdir, f'test_part{t}.json')
                    atomic_write_json(teparts[t], te_path)
                    manifest['stages'][-1]['test_json'] = te_path
            if protocol == 'loco' and not smoke:
                small = [s['stage'] for s in manifest['stages']
                         if s['train_stats']['images'] < LOCO_MIN_STAGE_IMAGES]
                if small:
                    manifest['skipped'] = True
                    manifest['skip_reason'] = (
                        f'LoCo grouping {groups} leaves stage(s) {small} with '
                        f'fewer than {LOCO_MIN_STAGE_IMAGES} training images '
                        '(degenerate split), so this LoCo setting is not run.')
        atomic_write_json(manifest, osp.join(sdir, 'manifest.json'), indent=1)
        summary['settings'][name] = {
            'groups': groups, 'skipped': manifest['skipped'],
            'skip_reason': manifest['skip_reason'],
            'train_images_per_stage': [s['train_stats']['images']
                                       for s in manifest['stages']],
            'val_images_per_stage': [s['val_stats']['images']
                                     for s in manifest['stages']]}
        log(f'{name:12s} groups={groups} train imgs/stage='
            f'{summary["settings"][name]["train_images_per_stage"]}'
            + ('  [SKIPPED: degenerate LoCo split]'
               if manifest['skipped'] else ''))
    atomic_write_json(summary, osp.join(out_dir, 'data_summary.json'),
                      indent=1)
    log('data preparation finished')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--dataset', default='aitod', choices=sorted(DATASETS))
    ap.add_argument('--settings', default='',
                    help='comma-separated settings (default: all of the '
                         'dataset)')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    sets = [x for x in args.settings.split(',') if x] or None
    prepare(args.out_dir, smoke=args.smoke, dataset=args.dataset,
            settings=sets)


if __name__ == '__main__':
    main()
