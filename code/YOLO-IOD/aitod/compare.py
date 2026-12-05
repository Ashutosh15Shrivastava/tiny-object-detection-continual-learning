"""Ablation table: every finished experiment of a dataset side by side.

For each experiment and setting: AP, AP50, AP75, size APs, AP old / new,
RelGap, and the change of AP against the all-OFF baseline experiment of this
project and against the v1 run (BTPNEWYOLOTEST, read-only) when available.
Written to outputs/_comparison/<dataset>.md and .csv.

  python -m aitod.compare                    # AI-TOD train -> val
  python -m aitod.compare --dataset coco
"""
import argparse
import csv
import os
import os.path as osp

from aitod.common import (DATASETS, EXPERIMENTS, OUTPUTS_DIR, V1_PROJECT_ROOT,
                          atomic_write_text, load_json)
from aitod.summarize import SIZE_COLS, summarize

BASELINE = {'aitod': 'aitod_baseline', 'aitod_test': 'aitodtest_baseline',
            'coco': 'coco_yoloiod_40_40'}
# YOLO-IOD's published COCO numbers (Table 1/2 of the paper), for reference
YOLOIOD_PAPER_COCO = {'coco_joint': 54.5, 'coco_40_40': 53.0,
                      'coco_70_10': 52.4, 'coco_40_10x4': 50.6,
                      'coco_40_20x2': 51.9, 'coco_20x4': 51.7,
                      'coco_10x8': 49.7, 'coco_loco_40_40': 52.2}


def final_rows(run_dir):
    f = osp.join(run_dir, 'results', 'all_results.json')
    if not osp.isfile(f):
        try:
            summarize(run_dir)
        except Exception:
            return {}
    if not osp.isfile(f):
        return {}
    return {r['setting']: r for r in load_json(f)['final']}


def pct(v):
    return '-' if v is None else f'{100 * v:.1f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='aitod', choices=sorted(DATASETS))
    a = ap.parse_args()
    spec = DATASETS[a.dataset]
    sizes = SIZE_COLS[spec['size_protocol']]
    base = final_rows(osp.join(OUTPUTS_DIR, BASELINE[a.dataset]))
    v1 = final_rows(osp.join(V1_PROJECT_ROOT, 'outputs', 'main')) \
        if a.dataset == 'aitod' else {}
    rows = []
    for name, e in EXPERIMENTS.items():
        if e['dataset'] != a.dataset:
            continue
        run = osp.join(OUTPUTS_DIR, name)
        if not osp.isfile(osp.join(run, 'experiment.json')):
            continue
        rec = load_json(osp.join(run, 'experiment.json'))
        for s, r in final_rows(run).items():
            row = {'experiment': name, 'switches_on': rec.get('improve_tag'),
                   'setting': s, 'AP': r.get('AP'), 'AP50': r.get('AP50'),
                   'AP75': r.get('AP75')}
            for c in sizes:
                row[c] = r.get(c)
            row.update({'AP_old': r.get('AP_old'), 'AP_new': r.get('AP_new'),
                        'RelGap_%': r.get('RelGap_%')})
            b = base.get(s, {}).get('AP')
            row['dAP_vs_baseline'] = (None if b is None or r.get('AP') is None
                                      else r['AP'] - b)
            w = v1.get(s, {}).get('AP')
            row['dAP_vs_v1'] = (None if w is None or r.get('AP') is None
                                else r['AP'] - w)
            if a.dataset == 'coco':
                p = YOLOIOD_PAPER_COCO.get(s)
                row['YOLO-IOD_paper_AP'] = p
                row['dAP_vs_paper'] = (None if p is None or r.get('AP') is
                                       None else 100 * r['AP'] - p)
            rows.append(row)
    out_dir = osp.join(OUTPUTS_DIR, '_comparison')
    os.makedirs(out_dir, exist_ok=True)
    if not rows:
        print('no finished experiments yet')
        return
    cols = list(rows[0].keys())
    md = (f'# Comparison of experiments ({a.dataset})\n\nAP in %. dAP = AP '
          'difference in AP points against the all-OFF baseline of this '
          'project' + (' and against v1 (BTPNEWYOLOTEST)'
                       if a.dataset == 'aitod' else '')
          + (' and against the YOLO-IOD paper' if a.dataset == 'coco'
             else '') + '.\n\n')
    md += '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    for r in sorted(rows, key=lambda x: (x['setting'], x['experiment'])):
        cells = []
        for c in cols:
            v = r[c]
            if c in ('RelGap_%',):
                cells.append('-' if v is None else f'{v:.1f}')
            elif c in ('YOLO-IOD_paper_AP', 'dAP_vs_paper'):
                cells.append('-' if v is None else f'{v:+.1f}'
                             if c.startswith('d') else f'{v:.1f}')
            elif c.startswith('dAP'):
                cells.append('-' if v is None else f'{100 * v:+.1f}')
            elif isinstance(v, float):
                cells.append(pct(v))
            else:
                cells.append('-' if v is None else str(v))
        md += '| ' + ' | '.join(cells) + ' |\n'
    atomic_write_text(md, osp.join(out_dir, f'{a.dataset}.md'))
    with open(osp.join(out_dir, f'{a.dataset}.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print(md)


if __name__ == '__main__':
    main()
