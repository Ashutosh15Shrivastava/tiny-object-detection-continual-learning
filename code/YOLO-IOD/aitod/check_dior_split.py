"""V2: split check for DIOR-IOD (CPU, login node; run before any DIOR run).

    bash run/check_dior_split.sh            (or python -m aitod.check_dior_split)

Checks that our DIOR-IOD data are exactly STAR-IOD's:
  1. per-class instance counts of the training and the test set equal
     STAR-IOD Table 1 (all 40 numbers, after our cleaning);
  2. every image listed in the annotations exists (once) under the root;
  3. per stage of 10+10 and 5+5+5+5 (their class order): training images
     and boxes (only new + co-occurrence, the rule of prepare_data.py),
     test images and boxes, and the share of co-occurrence images in each
     incremental stage (STAR-IOD reports 23.5 % for DIOR-IOD; their exact
     definition is not given, so this number is printed for comparison and
     only flagged, it does not decide PASS / FAIL).
For the official DIOR (DIOR_SOURCE=official) it also tries the other
official splits (train / val / trainval) and says which one matches.
Exit code 0 = PASSED (counts identical), 1 = FAILED.
"""
import argparse
import collections
import sys

from aitod import dior
from aitod.common import (DIOR_OFFICIAL_TRAIN, DIOR_SOURCE, SETTINGS,
                          STAR_IOD_COOCCURRENCE_DIOR, STAR_IOD_TABLE1,
                          setting_groups)
from aitod.prepare_data import (build_train_parts, build_val_parts,
                                image_class_sets, index_images,
                                remap_categories)


def per_class(d):
    name = {c['id']: c['name'] for c in d['categories']}
    return collections.Counter(name[a['category_id']]
                               for a in d['annotations'])


def table(train_c, test_c, train_dropped=None):
    """train_dropped: {class: n} zero-area training boxes we drop on
    purpose (STAR-IOD release); train counts must then equal Table 1 minus
    exactly these. Test counts must equal Table 1 exactly."""
    rows, bad = [], 0
    train_dropped = train_dropped or {}
    for c, (tr, te) in STAR_IOD_TABLE1.items():
        ok = (train_c.get(c, 0) + train_dropped.get(c, 0) == tr and
              test_c.get(c, 0) == te)
        bad += not ok
        rows.append(f'  {c:24s} train {train_c.get(c, 0):6d} / {tr:6d}   '
                    f'test {test_c.get(c, 0):6d} / {te:6d}   '
                    f'{"OK" if ok else "MISMATCH"}'
                    + (f'  (train: {train_dropped[c]} zero-area box(es) '
                       'dropped on purpose)' if train_dropped.get(c) else ''))
    return rows, bad


def stage_report(train, test, name):
    spec = SETTINGS[name]
    groups = setting_groups(spec['order'], spec['sizes'])
    tr = remap_categories(train, spec['order'])
    te = remap_categories(test, spec['order'])
    tparts = build_train_parts(tr, groups, 'conventional')
    teparts = build_val_parts(te, groups, 'conventional')
    cls_sets = image_class_sets(tr)
    cid = {c['name']: c['id'] for c in tr['categories']}
    print(f'\n{name} ({spec["paper"]}), groups:')
    shares = []
    for t, (g, tp, ep) in enumerate(zip(groups, tparts, teparts)):
        old = {cid[n] for gg in groups[:t] for n in gg}
        co = sum(1 for im in tp['images'] if cls_sets.get(im['id'], set())
                 & old)
        share = co / max(1, len(tp['images'])) if t else None
        if t:
            shares.append(share)
        print(f'  stage {t}: {g}')
        print(f'     train {len(tp["images"]):6d} images {len(tp["annotations"]):7d}'
              f' boxes | test (classes so far) {len(ep["images"]):6d} images '
              f'{len(ep["annotations"]):7d} boxes'
              + (f' | co-occurrence images {co} ({100 * share:.1f} %)'
                 if t else ''))
    return shares


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default=None,
                    choices=['stariod', 'official'])
    a = ap.parse_args()
    d = dior.load(a.source)
    a.source = d['source']
    print(f'DIOR-IOD split check, source = {a.source}')
    train, test = d['train'], d['test']
    print(f'files: {d["files"]}')
    print(f'train {len(train["images"])} images / '
          f'{len(train["annotations"])} boxes, test {len(test["images"])} '
          f'images / {len(test["annotations"])} boxes, dropped degenerate '
          f'boxes {d["dropped"]}')
    print('\n1) instances per class, ours / STAR-IOD Table 1:')
    rows, bad = table(per_class(train), per_class(test),
                      d.get('dropped_by_class', {}).get('train'))
    print('\n'.join(rows))
    if bad and a.source == 'official':
        print('\n   other official training splits (which one matches?):')
        ids = dior.official_split_ids()
        test_c = per_class(test)
        for which in ('train', 'val', 'trainval'):
            tr, _ = dior.load_official_split(
                dior.official_train_ids(ids, which))
            _, b = table(per_class(tr), test_c)
            print(f'   DIOR_OFFICIAL_TRAIN={which:8s}: {20 - b}/20 classes '
                  'match' + ('   <- MATCHES: set it in config.env'
                             if b == 0 else ''))
    print('\n2) image files:')
    index = index_images(d['image_root'])
    missing, dup = [], []
    for part in (train, test):
        for im in part['images']:
            n = len(index.get(im['file_name'], []))
            if n == 0:
                missing.append(im['file_name'])
            elif n > 1:
                dup.append(im['file_name'])
    print(f'  image root: {d["image_root"]}')
    print(f'  missing: {len(missing)} {sorted(missing)[:50]}  | found in '
          f'more than one folder: {len(dup)} {dup[:5]}')
    shares = stage_report(train, test, 'dior_10_10')
    stage_report(train, test, 'dior_5x4')
    print(f'\n3) co-occurrence share of the 10+10 incremental stage: '
          f'{100 * shares[0]:.1f} % (STAR-IOD reports '
          f'{100 * STAR_IOD_COOCCURRENCE_DIOR:.1f} %'
          + (')' if abs(shares[0] - STAR_IOD_COOCCURRENCE_DIOR) <= 0.02 else
             '; differs by more than 2 points: their definition may differ'
             ' - report it, the class counts above decide)'))
    ok = bad == 0 and not missing
    print('\n' + '=' * 70)
    if ok:
        print(f' DIOR SPLIT CHECK PASSED ({a.source}'
              + (f', train = {DIOR_OFFICIAL_TRAIN}' if a.source == 'official'
                 else '') + '): all 40 class counts equal STAR-IOD Table 1,'
              ' every image found.')
    else:
        print(f' DIOR SPLIT CHECK FAILED: {bad} class(es) differ from STAR-'
              f'IOD Table 1, {len(missing)} image(s) missing. Do NOT run '
              'DIOR experiments; send this output.')
    print('=' * 70)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
