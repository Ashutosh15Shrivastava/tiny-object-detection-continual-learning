"""V2, improvement C1: class-balanced exemplar replay (DECLARED variant).

This is NOT exemplar-free: a small memory of earlier-stage training images
is trained on again in stage t. Results with C1 are reported separately
from the exemplar-free comparison.

build  : memory for stage t. Pool = images of the training sets of stages
         0..t-1 that are NOT in stage t's training set. Size =
         ceil(share x |pool|), raised if needed so that every old class has
         at least min_per_class memory images (all of its pool images if it
         has fewer). Old classes are filled rarest first (fewest pool
         images), each with a seeded random order; the rest of the budget
         is filled round-robin over the classes, rarest first. A memory
         image keeps the ground truth it had in the earlier stage(s) (old
         classes only). Writes
           <out-mem>         memory images + their old-class boxes
           <out-combined>    stage t's training json + the memory images
                             (input of the old model's pseudo-labelling)
           <out-mem>_stats   counts per class
split  : the memory images (with their boxes after the old model's
         pseudo-labelling) out of train_part{t}_ps.json -> input of the
         current-stage teacher's new-class pseudo-labelling
merge  : train_part{t}_ps.json with the memory images' boxes replaced by
         the teacher-labelled ones -> the task model's training json
Category ids are those of the setting (same order in every stage file).
"""
import argparse
import collections
import math
import random

from aitod.common import atomic_write_json, load_json, log


def build_memory(stage_jsons, t, share, min_per_class, seed):
    """stage_jsons: list of train_part{s}.json dicts for s = 0..t.
    Returns (memory dict, stats)."""
    cur_ids = {im['id'] for im in stage_jsons[t]['images']}
    images, anns = {}, collections.defaultdict(dict)
    cname = {}
    for s in range(t):
        d = stage_jsons[s]
        cname.update({c['id']: c['name'] for c in d['categories']})
        for im in d['images']:
            if im['id'] not in cur_ids:
                images[im['id']] = im
        for a in d['annotations']:
            if a['image_id'] not in cur_ids:
                anns[a['image_id']][a['id']] = a
    pool = sorted(images)
    by_cls = collections.defaultdict(set)
    for iid in pool:
        for a in anns[iid].values():
            by_cls[a['category_id']].add(iid)
    old_cls = sorted(by_cls, key=lambda c: (len(by_cls[c]), c))
    budget = math.ceil(share * len(pool))
    rng = random.Random(seed)
    order = {c: sorted(by_cls[c]) for c in old_cls}
    for c in old_cls:
        rng.shuffle(order[c])
    chosen, pos = [], {c: 0 for c in old_cls}
    chosen_set = set()

    def count(c):
        return sum(1 for i in chosen if i in by_cls[c])

    def take(c):
        while pos[c] < len(order[c]):
            i = order[c][pos[c]]
            pos[c] += 1
            if i not in chosen_set:
                chosen.append(i)
                chosen_set.add(i)
                return True
        return False

    for c in old_cls:                       # minimum per class, rarest first
        while count(c) < min(min_per_class, len(by_cls[c])) and take(c):
            pass
    progress = True
    while len(chosen) < budget and progress:   # fill round-robin
        progress = False
        for c in old_cls:
            if len(chosen) >= budget:
                break
            progress |= take(c)
    mem_imgs = [images[i] for i in sorted(chosen_set)]
    mem_anns = [a for i in sorted(chosen_set)
                for _, a in sorted(anns[i].items())]
    mem = {'images': mem_imgs, 'annotations': mem_anns,
           'categories': stage_jsons[t]['categories']}
    per_cls_imgs = {cname[c]: sum(1 for i in chosen_set if i in by_cls[c])
                    for c in old_cls}
    per_cls_boxes = collections.Counter(cname[a['category_id']]
                                        for a in mem_anns)
    stats = {'stage': t, 'pool_images': len(pool), 'budget': budget,
             'memory_images': len(mem_imgs), 'memory_boxes': len(mem_anns),
             'share_of_pool': len(mem_imgs) / max(1, len(pool)),
             'images_per_old_class': per_cls_imgs,
             'boxes_per_old_class': dict(per_cls_boxes),
             'pool_images_per_old_class': {cname[c]: len(by_cls[c])
                                           for c in old_cls}}
    return mem, stats


def combine(base, extra):
    """base + extra images/annotations (annotation ids renumbered)."""
    ids = {im['id'] for im in base['images']}
    assert not ids & {im['id'] for im in extra['images']}, 'image overlap'
    out = {'images': list(base['images']) + list(extra['images']),
           'categories': base['categories'], 'annotations': []}
    for a in list(base['annotations']) + list(extra['annotations']):
        b = dict(a)
        b['id'] = len(out['annotations']) + 1
        out['annotations'].append(b)
    return out


def cmd_build(a):
    man = load_json(a.manifest)
    t = a.stage
    stage_jsons = [load_json(man['stages'][s]['train_json'])
                   for s in range(t + 1)]
    mem, stats = build_memory(stage_jsons, t, a.share, a.min_per_class,
                              a.seed)
    atomic_write_json(mem, a.out_mem)
    atomic_write_json(combine(stage_jsons[t], mem), a.out_combined)
    atomic_write_json(stats, a.out_mem.replace('.json', '_stats.json'),
                      indent=1)
    log(f'C1 replay memory for stage {t}: {stats["memory_images"]} images '
        f'({100 * stats["share_of_pool"]:.1f} % of a pool of '
        f'{stats["pool_images"]}), {stats["memory_boxes"]} old-class boxes; '
        f'images per old class: {stats["images_per_old_class"]}')


def cmd_split(a):
    ps, mem = load_json(a.ps), load_json(a.mem)
    ids = {im['id'] for im in mem['images']}
    out = {'images': [im for im in ps['images'] if im['id'] in ids],
           'annotations': [x for x in ps['annotations']
                           if x['image_id'] in ids],
           'categories': ps['categories']}
    assert len(out['images']) == len(ids), 'memory images missing in ps json'
    atomic_write_json(out, a.out)
    log(f'C1: {len(ids)} memory images with {len(out["annotations"])} boxes '
        f'-> {a.out}')


def cmd_merge(a):
    ps, new = load_json(a.ps), load_json(a.mem_new)
    # Second audit, CRITICAL-1 (29 Nov 2026): the training dataset
    # (CocoScoreDataset) asserts a 'score' on every box. Ground truth gets
    # score 1.0, exactly as pseudo_label.py gives it to ground-truth boxes.
    for x in new['annotations']:
        x.setdefault('score', 1.0)
    ids = {im['id'] for im in new['images']}
    base = {'images': [im for im in ps['images'] if im['id'] not in ids],
            'annotations': [x for x in ps['annotations']
                            if x['image_id'] not in ids],
            'categories': ps['categories']}
    out = combine(base, new)
    missing = [x['id'] for x in out['annotations'] if 'score' not in x]
    assert not missing, f'{len(missing)} boxes without a score, e.g. {missing[:3]}'
    atomic_write_json(out, a.out)
    n_drop = sum(1 for x in ps['annotations'] if x['image_id'] in ids)
    log(f'C1: training json {a.out}: {len(out["images"])} images '
        f'({len(ids)} memory), {len(out["annotations"])} boxes; memory '
        f'images: {len(new["annotations"])} boxes from --mem-new (with the '
        f'audit fix C4: their own ground truth) replace {n_drop} boxes of '
        f'the pseudo-labelled json')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--manifest', required=True)
    b.add_argument('--stage', type=int, required=True)
    b.add_argument('--share', type=float, required=True)
    b.add_argument('--min-per-class', type=int, required=True)
    b.add_argument('--seed', type=int, default=0)
    b.add_argument('--out-mem', required=True)
    b.add_argument('--out-combined', required=True)
    s = sub.add_parser('split')
    s.add_argument('--ps', required=True)
    s.add_argument('--mem', required=True)
    s.add_argument('--out', required=True)
    m = sub.add_parser('merge')
    m.add_argument('--ps', required=True)
    m.add_argument('--mem-new', required=True)
    m.add_argument('--out', required=True)
    a = ap.parse_args()
    {'build': cmd_build, 'split': cmd_split, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    main()
