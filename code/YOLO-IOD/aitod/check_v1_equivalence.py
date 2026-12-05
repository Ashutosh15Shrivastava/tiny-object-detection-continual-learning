"""Check that BTPYOLOAITOD with every switch OFF generates the SAME training
configs as v1 (BTPNEWYOLOTEST).

v1 kept its generated configs, data manifests and batch sizes in its run
folder (on the PC: BTPDGXV1RESULTS/outputs/main). This script rebuilds every
config of every v1 setting with the code of THIS project, from the same v1
manifests and batch sizes, and compares the text. Only the folder names may
differ (project root and run folder), so those are replaced by <ROOT> and
<RUN> before comparing.

  python -m aitod.check_v1_equivalence --v1-run <v1 run folder>
  python -m aitod.check_v1_equivalence --v1-run <...> --improve rfs
      (shows what a switch changes in the configs, for documentation)

Exit code 0 = identical (or only the documented engineering-only changes
differ, listed in ENGINEERING_CHANGES), 1 = a real difference.
Reads the v1 folder only; writes into a temporary folder.
"""
import argparse
import difflib
import glob
import os
import os.path as osp
import shutil
import sys
import tempfile

from aitod import common
from aitod.pipeline import Pipeline

# Text changes that the ENGINEERING changes of BTPYOLOAITOD make in every
# config and that cannot change training results: (v1 text, new text).
# * best checkpoint: the CheckpointHook additionally keeps the checkpoint
#   with the higher validation AP of the two validations v1 already ran
#   (epochs 10 and 20). Saving a file does not change training.
ENGINEERING_CHANGES = [
    ("        save_best=None,\n",
     "        save_best='coco/bbox_mAP',\n        rule='greater',\n"),
]
# Speed changes of 1 Dec 2026 (HP train_val / save_epoch_intervals /
# find_unused_parameters): no validation inside the trainings (monitoring
# only, never used for a choice), a checkpoint every 5 epochs instead of
# every epoch, and DDP without the unused-parameter search (same gradients;
# the IKS freezing happens before DDP is built). None changes training.
if not common.HP.get('train_val', True):
    from aitod.gen_configs import VAL_BEGIN_OFF
    ENGINEERING_CHANGES.append(
        ("    val_interval=10,\n", VAL_BEGIN_OFF + "    val_interval=10,\n"))
if int(common.HP.get('save_epoch_intervals', 1)) != 1:
    ENGINEERING_CHANGES.append(
        ("save_epoch_intervals = 1\n",
         f"save_epoch_intervals = {int(common.HP['save_epoch_intervals'])}\n"))
if not common.HP.get('find_unused_parameters', True):
    ENGINEERING_CHANGES.append(("find_unused_parameters = True\n",
                                "find_unused_parameters = False\n"))

# folders the two runs were made in (they appear inside the generated configs)
V1_DGX_ROOT = os.environ.get('V1_PROJECT_ROOT', '/home/ashutosh/BTPNEWYOLOTEST')
NEW_DGX_ROOT = common.PROJECT_ROOT


class ConfigOnlyPipeline(Pipeline):
    """Walks the normal pipeline plan but only WRITES configs (no training,
    no state files). Data manifests and batch sizes come from the v1 run."""

    def __init__(self, v1_run, out_run, improve_on=()):
        self.run_name = 'main'
        self.smoke = False
        self.exp_name = 'v1-equivalence-check'
        self.exp = common.get_experiment('aitod_v1_full')
        overrides = {k: True for k in improve_on}
        self.improve = common.resolve_improve(overrides)
        self.options = dict(common.OPTIONS)
        self.dataset = 'aitod'
        self.dspec = common.DATASETS['aitod']
        self.check_setting = None
        self.ref_name = self.ref_dir = None
        self._code_fp = None
        self._iks_targets = {'base': 0.5, 'teacher': 0.5, 'task': 0.5} \
            if self.improve['adaptive_iks'] else None
        self.run_dir = out_run
        self.data_dir = osp.join(v1_run, 'data')     # read only
        self.state_dir = osp.join(v1_run, 'state')   # read only
        self.cfg_dir = osp.join(out_run, 'configs')
        self.work_root = osp.join(out_run, 'work')
        self.eval_dir = osp.join(out_run, 'eval')
        self.slog_dir = osp.join(out_run, 'step_logs')
        self.hp = dict(common.HP)
        self.order = list(common.RUN_ORDER)
        self.written = []

    # nothing is ever "done", nothing is run
    def is_done(self, sid):
        return False

    def batch_state(self, sid, role):
        path = osp.join(self.state_dir, sid.replace('/', '__') + '.batch.json')
        if not osp.isfile(path):
            raise SystemExit(f'v1 batch file missing: {path}')
        return common.load_json(path), None

    def step_cpr(self, sid, setting):
        self.written.append(self.write_cpr_cfg(setting))

    def step_train(self, sid, kind, setting, stage, name, values, role,
                   **kw):
        bs, _ = self.batch_state(sid, role)
        self.written.append(self.write_cfg(kind, setting, stage, name,
                                           values, bs))

    def step_eval(self, *a, **k):
        pass

    def step_pseudo(self, *a, **k):
        pass

    def step_merge(self, *a, **k):
        pass

    # V2 steps (C1 replay, C4 interpolation): no config of their own
    def step_replay_build(self, *a, **k):
        pass

    def step_replay_new(self, *a, **k):
        pass

    def step_interp(self, *a, **k):
        pass


def normalise(text, mapping):
    for src, dst in mapping:
        text = text.replace(src, dst)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1-run', required=True,
                    help='v1 run folder (contains configs/ data/ state/)')
    ap.add_argument('--improve', default='',
                    help='comma-separated switches to turn ON (diff only)')
    ap.add_argument('--show', type=int, default=40,
                    help='max diff lines printed per file')
    a = ap.parse_args()
    v1_run = osp.abspath(a.v1_run)
    on = [x.strip() for x in a.improve.split(',') if x.strip()]
    tmp = tempfile.mkdtemp(prefix='btp_equiv_')
    out_run = osp.join(tmp, 'outputs', 'main')
    try:
        p = ConfigOnlyPipeline(v1_run, out_run, on)
        for s in p.order:
            if not osp.isdir(osp.join(v1_run, 'configs', s)):
                continue
            p.run_setting(s)
        mapping = sorted({
            (V1_DGX_ROOT + '/outputs/main', '<RUN>'),
            (NEW_DGX_ROOT + '/outputs/main', '<RUN>'),
            (v1_run, '<RUN>'),
            (out_run, '<RUN>'),
            (V1_DGX_ROOT, '<ROOT>'),
            (NEW_DGX_ROOT, '<ROOT>'),
            (common.PROJECT_ROOT, '<ROOT>'),
        }, key=lambda m: -len(m[0]))
        n_same = n_diff = n_allowed = 0
        v1_files = sorted(glob.glob(osp.join(v1_run, 'configs', '*', '*.py')))
        new_files = {osp.relpath(f, p.cfg_dir) for f in p.written}
        for f in v1_files:
            rel = osp.relpath(f, osp.join(v1_run, 'configs'))
            new = osp.join(p.cfg_dir, rel)
            if not osp.isfile(new):
                print(f'MISSING  {rel}: v1 has it, new code did not write it')
                n_diff += 1
                continue
            old_raw = normalise(open(f).read(), mapping)
            new_raw = normalise(open(new).read(), mapping)
            if old_raw == new_raw:
                n_same += 1
                continue
            old_eng = old_raw
            for a_, b_ in ENGINEERING_CHANGES:
                old_eng = old_eng.replace(a_, b_)
            if old_eng == new_raw:
                n_allowed += 1
                continue
            old_t, new_t = old_eng.splitlines(), new_raw.splitlines()
            diff = list(difflib.unified_diff(old_t, new_t, 'v1/' + rel,
                                             'new/' + rel, lineterm='', n=1))
            n_diff += 1
            print(f'DIFFERENT {rel}')
            for line in diff[:a.show]:
                print('   ' + line)
        extra = sorted(new_files - {osp.relpath(f, osp.join(v1_run,
                                                            'configs'))
                                    for f in v1_files})
        for rel in extra:
            print(f'EXTRA    {rel}: written by new code, not in v1')
        print(f'\nconfigs compared: {len(v1_files)}  identical: {n_same}  '
              f'engineering-only differences: {n_allowed}  '
              f'real differences: {n_diff}  (switches ON: '
              f'{common.improve_tag(p.improve)})')
        if n_diff == 0 and not on:
            print('RESULT: all switches OFF reproduce the v1 configs')
        return 1 if (n_diff and not on) else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
