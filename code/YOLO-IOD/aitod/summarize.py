"""Collect all evaluation results into tables (markdown + csv + json).

Metrics follow the paper: AP (AP@[.5:.95]), AP50, AP75 of the final model on
all classes, AbsGap / RelGap to joint training, plus AI-TOD size APs,
old/new class-group APs, stage-by-stage AP and per-class AP.

BTPYOLOAITOD: works for every dataset (AI-TOD sizes vt/t/s/m, COCO sizes
s/m/l). An experiment without its own joint model takes the joint AP for
AbsGap / RelGap from its joint_ref experiment (experiment.json).
"""
import argparse
import csv
import glob
import os
import os.path as osp

from aitod.common import (DATASETS, OUTPUTS_DIR, SETTINGS, atomic_write_json,
                          atomic_write_text, load_json)

SIZE_COLS = {'aitod': ['AP_vt', 'AP_t', 'AP_s', 'AP_m'],
             'coco': ['AP_s', 'AP_m', 'AP_l']}


def _strip(metrics):
    return {k.split('/', 1)[-1]: v for k, v in metrics.items()}


def _pct(v, allow_negative=False):
    # AP of -1 means "no ground truth for this class/size" -> shown as '-'
    if v is None or (v < 0 and not allow_negative):
        return '-'
    return f'{100 * v:.1f}'


def collect(run_dir):
    data = {}
    for sdir in sorted(glob.glob(osp.join(run_dir, 'eval', '*'))):
        name = osp.basename(sdir)
        man_path = osp.join(run_dir, 'data', name, 'manifest.json')
        if not osp.isfile(man_path):
            continue
        man = load_json(man_path)
        stages = {}
        for f in glob.glob(osp.join(sdir, 'stage*.json')):
            t = int(osp.basename(f)[5:-5])
            stages[t] = _strip(load_json(f)['metrics'])
        data[name] = {'manifest': man, 'stages': stages}
    return data


def class_ap(m, cls):
    v = m.get(f'{cls}_precision')
    return None if v is None or v < 0 else v


def group_ap(m, classes):
    vals = [class_ap(m, c) for c in classes]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def build_tables(data, joint=None, all_classes=None, joint_name='joint'):
    if joint is None:
        joint = data.get(joint_name, {}).get('stages', {}).get(0)
    rows_main, rows_stage, rows_cls = [], [], []
    if all_classes is None:
        all_classes = SETTINGS['joint']['order']
    for name in [n for n in SETTINGS if n in data]:
        d = data[name]
        man, st = d['manifest'], d['stages']
        T = man['num_stages']
        final = st.get(T - 1)
        if final is None:
            continue
        groups = man['groups']
        old_cls = [c for g in groups[:-1] for c in g]
        new_cls = groups[-1]
        is_joint = man['protocol'] == 'joint'
        row = {'setting': name, 'paper_equivalent': man['paper_equivalent'],
               'groups': ' | '.join('+'.join(g) for g in groups),
               'AP': final.get('bbox_mAP'), 'AP50': final.get('bbox_mAP_50'),
               'AP75': final.get('bbox_mAP_75'),
               'AP_vt': final.get('bbox_mAP_vt'),
               'AP_t': final.get('bbox_mAP_t'),
               'AP_s': final.get('bbox_mAP_s'),
               'AP_m': final.get('bbox_mAP_m'),
               'AP_l': final.get('bbox_mAP_l'),
               'AP_old': group_ap(final, old_cls) if not is_joint else None,
               'AP_new': group_ap(final, new_cls) if not is_joint else None,
               'joint_AP': None, 'AbsGap': None, 'RelGap_%': None}
        if joint is not None and not is_joint:
            j = joint.get('bbox_mAP')
            row['joint_AP'] = j
            if j and row['AP'] is not None:
                row['AbsGap'] = j - row['AP']
                row['RelGap_%'] = 100 * (j - row['AP']) / j
        rows_main.append(row)
        for t in range(T):
            m = st.get(t)
            if m is None:
                continue
            rows_stage.append({
                'setting': name, 'stage': t,
                'classes_learned': '+'.join(c for g in groups[:t + 1]
                                            for c in g),
                'AP': m.get('bbox_mAP'), 'AP50': m.get('bbox_mAP_50'),
                'AP_base_classes': group_ap(m, groups[0]),
                'AP_this_stage_classes': group_ap(m, groups[t])})
        r = {'setting': name}
        for c in all_classes:
            r[c] = class_ap(final, c)
        rows_cls.append(r)
    # LoCo vs conventional (CoGap, as in the paper)
    rows_loco = []
    pairs = [('c4_4', 'loco4_4'), ('c7_1', 'loco7_1'),
             ('c2_2_2_2', 'loco2_2_2_2')] + \
        [(n, n.replace('coco_', 'coco_loco_', 1)) for n in SETTINGS
         if n.startswith('coco_') and not n.startswith('coco_loco')]
    for conv, loco in pairs:
        a = next((r for r in rows_main if r['setting'] == conv), None)
        b = next((r for r in rows_main if r['setting'] == loco), None)
        if a and b and a['AP']:
            rows_loco.append({'conventional': conv, 'loco': loco,
                              'AP_conventional': a['AP'], 'AP_loco': b['AP'],
                              'CoGap_%': 100 * (a['AP'] - b['AP']) / a['AP']})
    return rows_main, rows_stage, rows_cls, rows_loco


def to_md(rows, cols, pct_cols=()):
    if not rows:
        return '_no results yet_\n'
    out = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n'
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                cells.append(_pct(v, c == 'AbsGap') if c in pct_cols
                             else f'{v:.2f}')
            else:
                cells.append('-' if v is None else str(v))
        out += '| ' + ' | '.join(cells) + ' |\n'
    return out


def write_csv(rows, path):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(run_dir):
    data = collect(run_dir)
    rec_path = osp.join(run_dir, 'experiment.json')
    rec = load_json(rec_path) if osp.isfile(rec_path) else {}
    dataset = rec.get('dataset', 'aitod')
    spec = DATASETS[dataset]
    size_cols = SIZE_COLS[spec['size_protocol']]
    joint, joint_src = None, None
    if spec['joint'] not in data and rec.get('joint_ref'):
        f = osp.join(OUTPUTS_DIR, rec['joint_ref'], 'eval', spec['joint'],
                     'stage0.json')
        if osp.isfile(f):
            joint = _strip(load_json(f)['metrics'])
            joint_src = rec['joint_ref']
    main_rows, stage_rows, cls_rows, loco_rows = build_tables(
        data, joint=joint, all_classes=spec['class_names'],
        joint_name=spec['joint'])
    res = osp.join(run_dir, 'results')
    os.makedirs(res, exist_ok=True)
    ap_cols = ['AP', 'AP50', 'AP75'] + size_cols + [
        'AP_old', 'AP_new', 'joint_AP', 'AbsGap']
    skipped = [(n, d['manifest']['skip_reason']) for n, d in data.items()
               if d['manifest'].get('skipped')]
    title = {'aitod': 'AI-TOD-v2 (train -> val)',
             'aitod_test': 'AI-TOD-v2 (trainval -> test)',
             'coco': 'MS COCO 2017 (train -> val)',
             'dior_iod': 'DIOR-IOD, STAR-IOD protocol (train -> test)'
             }[dataset]
    md = f'# {rec.get("experiment", "YOLO-IOD")} on {title} - results\n\n'
    if rec.get('gpus'):
        md += (f'GPUs: **{rec["gpus"]}** (runs are only compared with runs '
               'on the same GPU count)\n\n')
    if rec:
        md += (f'Improvements ON: **{rec.get("improve_tag")}**'
               + (f'; hyper-parameter changes: {rec["hp_override"]}'
                  if rec.get('hp_override') else '') + '\n\n')
    if spec['size_protocol'] == 'aitod':
        md += ('All AP values in % (AI-TOD protocol, maxDets=1500). '
               'AP_vt/t/s/m = very tiny (<8px) / tiny (8-16) / small (16-32)'
               ' / medium (>32). AbsGap / RelGap = gap to joint training.')
    else:
        md += ('All AP values in % (COCO protocol, maxDets=100). AP_s/m/l = '
               'small (<32^2 px^2) / medium / large (>96^2). AbsGap / RelGap'
               ' = gap to joint training.')
    if joint_src:
        md += f' Joint AP taken from experiment `{joint_src}`.'
    md += '\n\n'
    md += '## Final model of each setting\n\n'
    md += to_md(main_rows, ['setting', 'paper_equivalent'] + ap_cols +
                ['RelGap_%'], pct_cols=ap_cols)
    md += '\n## AP after each stage (on all classes learned so far)\n\n'
    md += to_md(stage_rows, ['setting', 'stage', 'classes_learned', 'AP',
                             'AP50', 'AP_base_classes',
                             'AP_this_stage_classes'],
                pct_cols=['AP', 'AP50', 'AP_base_classes',
                          'AP_this_stage_classes'])
    cls_cols = ['setting'] + list(spec['class_names'])
    if len(cls_cols) <= 13:
        md += '\n## Per-class AP of the final models\n\n'
        md += to_md(cls_rows, cls_cols, pct_cols=cls_cols[1:])
    else:
        md += ('\n(per-class AP of the final models: results/per_class.csv)'
               '\n')
    md += '\n## LoCo vs conventional split (CoGap)\n\n'
    md += to_md(loco_rows, ['conventional', 'loco', 'AP_conventional',
                            'AP_loco', 'CoGap_%'],
                pct_cols=['AP_conventional', 'AP_loco'])
    if skipped:
        md += '\n## Settings not run\n\n'
        for n, r in skipped:
            md += f'* **{n}**: {r}\n'
    atomic_write_text(md, osp.join(res, 'summary.md'))
    write_csv(main_rows, osp.join(res, 'final_models.csv'))
    write_csv(stage_rows, osp.join(res, 'per_stage.csv'))
    write_csv(cls_rows, osp.join(res, 'per_class.csv'))
    write_csv(loco_rows, osp.join(res, 'loco_cogap.csv'))
    atomic_write_json({'final': main_rows, 'per_stage': stage_rows,
                       'per_class': cls_rows, 'loco': loco_rows},
                      osp.join(res, 'all_results.json'), indent=1)
    print(md, flush=True)
    return md


def summarize_interp(run_dir):
    """V2, C4: final-stage AP of the interpolated models next to the
    normal final model (alpha 0) -> results/interp.md / interp.csv."""
    data = collect(run_dir)
    rows = []
    for name, d in data.items():
        man = d['manifest']
        if man['protocol'] == 'joint' or not d['stages']:
            continue
        T = man['num_stages'] - 1
        groups = man['groups']
        old_cls = [c for g in groups[:-1] for c in g]
        new_cls = list(groups[-1])
        variants = []
        if T in d['stages']:
            variants.append((0.0, d['stages'][T]))
        for f in sorted(glob.glob(osp.join(run_dir, 'eval_interp', name,
                                           f'stage{T}_a*.json'))):
            alpha = float(osp.basename(f)[len(f'stage{T}_a'):-5])
            variants.append((alpha, _strip(load_json(f)['metrics'])))
        for alpha, m in variants:
            rows.append({'setting': name, 'alpha': alpha,
                         'AP': m.get('bbox_mAP'), 'AP50': m.get('bbox_mAP_50'),
                         'AP_old': group_ap(m, old_cls),
                         'AP_new': group_ap(m, new_cls)})
    res = osp.join(run_dir, 'results')
    os.makedirs(res, exist_ok=True)
    md = ('# C4 weight interpolation (final stage; alpha 0 = the normal '
          'final model)\n\ntheta = alpha x old + (1 - alpha) x new; '
          'evaluation only.\n\n')
    md += to_md(rows, ['setting', 'alpha', 'AP', 'AP50', 'AP_old', 'AP_new'],
                pct_cols=['AP', 'AP50', 'AP_old', 'AP_new'])
    atomic_write_text(md, osp.join(res, 'interp.md'))
    if rows:
        write_csv(rows, osp.join(res, 'interp.csv'))
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    summarize(ap.parse_args().run_dir)


if __name__ == '__main__':
    main()
