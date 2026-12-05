"""Calibrate improvement B2 (adaptive IKS ratio) on the v1 runs.

The v1 runs saved, for every IKS training, the importance of every
(kernel, input-channel) pair (importance_iks.pt for base / teacher stages,
importance_iod.pt for incremental stages). For each file this script
computes the coverage C(K0) that the PAPER ratio K0 reached (share of each
layer's importance held by the selected kernels, averaged over layers; see
yolo_world/engine/runner/iks_adaptive.py), and averages it per role:
    base    (K0 = 0.20)   from <setting>/s0_base/importance_iks.pt
    teacher (K0 = 0.20)   from <setting>/s{t}_teacher/importance_iks.pt
    task    (K0 = 0.12)   from <setting>/s{t}_task/importance_iod.pt
over the conventional settings c4_4, c7_1, c2_2_2_2 (LoCo is not used).
B2 then gives every new stage the ratio that reaches the same coverage.
Only reads the v1 folder. CPU only, about a minute.

  python -m aitod.calibrate_iks --v1-work /home/ashutosh/BTPNEWYOLOTEST/outputs/main/work \\
      --out outputs/_shared/iks_calibration.json
"""
import argparse
import glob
import os.path as osp
import re

import numpy as np

from aitod.common import HP, atomic_write_json, log, now
from yolo_world.engine.runner import iks_adaptive

SETTINGS_USED = ('c4_4', 'c7_1', 'c2_2_2_2')
ROLE_FILES = {'base': 's0_base/importance_iks.pt',
              'teacher': 's*_teacher/importance_iks.pt',
              'task': 's*_task/importance_iod.pt'}


def file_coverage(path, K0, up_ratio):
    import torch
    imp = torch.load(path, map_location='cpu')
    importance = {k: v.float().numpy() for k, v in imp.items()}
    w = iks_adaptive.layer_weights(importance)
    curves = iks_adaptive.coverage_curves(importance)
    return iks_adaptive.coverage(curves, w, K0, up_ratio), len(importance)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1-work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--settings', default=','.join(SETTINGS_USED))
    a = ap.parse_args()
    settings_used = [x for x in a.settings.split(',') if x]
    up = HP['up_ratio']
    result = {'created': now(), 'v1_work': a.v1_work, 'up_ratio': up,
              'settings_used': settings_used, 'roles': {}}
    for role, pattern in ROLE_FILES.items():
        K0 = HP['gps_ratio'][role]
        rows = []
        for s in settings_used:
            for f in sorted(glob.glob(osp.join(a.v1_work, s, pattern))):
                c, n_layers = file_coverage(f, K0, up)
                stage = re.search(r'/(s\d+)_', f).group(1)
                rows.append({'file': f, 'setting': s, 'stage': stage,
                             'layers': n_layers, 'coverage_at_paper_ratio':
                             round(c, 6)})
                log(f'B2 calibration {role:7s} {s}/{stage}: {n_layers} '
                    f'layers, coverage at K0={K0} -> {c:.4f}')
        if not rows:
            raise SystemExit(f'no importance files for role {role} under '
                             f'{a.v1_work}')
        vals = [r['coverage_at_paper_ratio'] for r in rows]
        result['roles'][role] = {
            'paper_ratio': K0, 'target': float(np.mean(vals)),
            'min': float(np.min(vals)), 'max': float(np.max(vals)),
            'files': rows}
        log(f'B2 calibration {role}: target coverage {np.mean(vals):.4f} '
            f'(min {np.min(vals):.4f}, max {np.max(vals):.4f}, '
            f'{len(vals)} files)')
    atomic_write_json(result, a.out, indent=1)
    log(f'B2 calibration written to {a.out}')


if __name__ == '__main__':
    main()
