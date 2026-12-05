"""Step-by-step driver for the whole YOLO-IOD-on-AI-TOD experiment.

Runs every step of every setting in series. Each finished step writes a
marker in outputs/<run>/state/, so when the job is submitted again (after the
2-day limit, a crash or scancel) finished steps are skipped and an unfinished
training continues from its last saved epoch.

Per setting (YOLO-IOD paper / README order):
  stage 0 : CPR unknown pseudo labels -> base training (unknown head + IKS)
            -> evaluation
  stage t : CPR pseudo labels from the stage t-1 model
            -> current-stage teacher (for CAKD)
            -> merge weights -> incremental training (CAKD + IKS + EPL)
            -> evaluation on all classes seen so far
Joint training (upper bound) runs first. A summary table is written at the
end (and refreshed after every evaluation).

BTPYOLOAITOD: what is run is an EXPERIMENT (aitod/common.py EXPERIMENTS):
a dataset, a list of settings and the improvement switches that are ON
(all others OFF; all OFF = v1). Outputs go to outputs/<experiment>/.

Usage:
  python -m aitod.pipeline --experiment aitod_baseline          # real run
  python -m aitod.pipeline --experiment aitod_baseline --status # progress
  python -m aitod.pipeline --smoke [--improve rfs,nwd]          # smoke test
"""
import argparse
import glob
import hashlib
import json
import os
import os.path as osp
import re
import signal
import socket
import subprocess
import sys
import time

from aitod.common import (AITOD_SYNONYMS, DATASETS, DEFAULT_EXPERIMENT, HP,
                          IKS_CALIBRATION_SOURCE, IMPROVE_HP, OPTIONS,
                          OUTPUTS_DIR, QUICK_CHECK_SETTINGS,
                          QUICK_CHECK_SETTINGS_COCO,
                          QUICK_CHECK_SETTINGS_DIOR, REPO_DIR, SETTINGS,
                          SMOKE_HP, VOCAB_JSON, YOLOW_CKPT, atomic_write_json,
                          atomic_write_text, get_experiment, improve_tag,
                          is_valid_torch_file, load_json, log, now,
                          resolve_improve)
from aitod.direct_run import (PIPE_MEMORY_STOP, fmt_free, is_direct,
                              mem_cap_gb, need_gb)

# direct run (aitod/direct_run.py): the user's 2 chosen GPUs, outside Slurm
DIRECT_RUN = is_direct()
RUNNER_DESC = os.environ.get('BTP_RUNNER_DESC') or (
    'slurm job ' + os.environ['SLURM_JOB_ID']
    if os.environ.get('SLURM_JOB_ID') else 'direct (smoke test or by hand)')
# files that only control running/stopping/reporting: not part of the code
# fingerprint, so changing them never invalidates finished steps for reuse
# V2: dior.py / check_dior_split.py only read DIOR files; excluding them
# means a later fix of the DIOR loader cannot change the fingerprint (and so
# the reuse of finished AI-TOD steps) of jobs that are already queued
FINGERPRINT_EXCLUDE = {'pipeline.py', 'direct_run.py', 'checks.py',
                       'compare.py', 'check_v1_equivalence.py', 'dior.py',
                       'check_dior_split.py', 'check_speedups.py'}

OOM_PATTERNS = ('CUDA out of memory', 'OutOfMemoryError',
                'CUBLAS_STATUS_ALLOC_FAILED', 'CUDNN_STATUS_ALLOC_FAILED')
# DDP with find_unused_parameters=False stops with this message when a
# parameter got no gradient -> the training is repeated with True (the
# setting used before 1 Dec 2026; same gradients either way)
DDP_UNUSED_PATTERNS = ('Expected to have finished reduction in the prior '
                       'iteration', 'parameters that were not used in '
                       'producing loss')
MAX_OOM_RETRIES = 3
_CHILD = {'proc': None}


class StepFailed(Exception):
    def __init__(self, sid, log_path, msg):
        super().__init__(msg)
        self.sid, self.log_path, self.msg = sid, log_path, msg


class DirectMemoryStop(Exception):
    """Direct run only: not enough GPU memory -> stop (no smaller-batch
    retry, the user decided that a direct run gives way at once)."""
    def __init__(self, sid, msg):
        super().__init__(msg)
        self.sid, self.msg = sid, msg


def _stop_child_group(p, grace=120):
    """SIGTERM to the child's process group, wait until all its processes
    are gone (GPU memory released), SIGKILL after `grace` seconds."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except Exception:
        return
    t0 = time.time()
    while time.time() - t0 < grace:
        p.poll()
        try:
            os.killpg(p.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(1)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        pass


def _on_sigterm(signum, frame):
    how = ('run the same command again' if DIRECT_RUN else
           'submit the same sbatch file again')
    try:
        log(f'Received signal {signum} (stop requested, time limit reached '
            f'or job cancelled). Stopping. Finished steps and finished '
            f'epochs are saved; {how} to continue.', err=True)
    except Exception:   # output may be gone (runner killed)
        pass
    p = _CHILD['proc']
    if p is not None and p.poll() is None:
        _stop_child_group(p)
    sys.exit(143)


SMOKE_KILL_RETRIES = 3


def with_new_port(cmd):
    """Same command with a fresh torchrun --master_port (if it has one)."""
    return [f'--master_port={free_port()}' if str(c).startswith(
        '--master_port=') else c for c in cmd]


def free_port():
    s = socket.socket()
    s.bind(('', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def visible_gpus():
    v = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not v:
        raise SystemExit(
            'CUDA_VISIBLE_DEVICES is not set. In the sbatch job Slurm sets it '
            '(#SBATCH --gres=gpu:2). For the smoke test set it yourself, e.g. '
            'export CUDA_VISIBLE_DEVICES=6,7')
    return [g for g in v.split(',') if g.strip()]


def gpu_memory_report():
    ids = ','.join(visible_gpus())
    try:
        out = subprocess.run(
            ['nvidia-smi', '-i', ids, '--query-gpu=index,name,memory.used,'
             'memory.total,utilization.gpu', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f'(nvidia-smi failed: {e})'
    lines, warn = [], False
    for line in out.splitlines():
        lines.append('    ' + line)
        m = re.search(r',\s*(\d+)\s*MiB,', line)
        if m and int(m.group(1)) > 2000:
            warn = True
    txt = 'GPU memory before this step (assigned GPUs):\n' + '\n'.join(lines)
    if warn and DIRECT_RUN:
        txt += ('\n    NOTE: these GPUs are shared with other processes; this '
                'direct run stops if one of them falls below 10 GB free.')
    elif warn:
        txt += ('\n    WARNING: memory is already in use on an assigned GPU '
                '(another process?). If this step fails with out-of-memory, '
                'it is retried automatically with a smaller per-GPU batch.')
    return txt


# ==========================================================================
class Pipeline:

    def __init__(self, run_name, smoke=False, experiment=DEFAULT_EXPERIMENT,
                 extra_on=()):
        self.run_name = run_name
        self.smoke = smoke
        self.exp_name = experiment
        self.exp = get_experiment(experiment)
        overrides = dict(self.exp['improve'])
        overrides.update({k: True for k in extra_on})
        self.improve = resolve_improve(overrides)
        self.options = dict(OPTIONS)
        self.dataset = self.exp['dataset']
        self.dspec = DATASETS[self.dataset]
        if self.improve['aerial_vocab'] and not self.dataset.startswith(
                'aitod'):
            raise SystemExit('aerial_vocab (A4) is an AI-TOD improvement '
                             '(aerial object names); not for ' + self.dataset)
        if self.improve['adaptive_pseudo'] and self.improve['precise_pseudo']:
            raise SystemExit('adaptive_pseudo (B1) and precise_pseudo (C2) '
                             'both set the pseudo-label thresholds: turn on '
                             'only one of them')
        # V2: GPU count the experiment must run on (comparability)
        self.need_gpus = int(self.exp.get('gpus', 2))
        self.run_dir = osp.join(OUTPUTS_DIR, run_name)
        self.data_dir = osp.join(self.run_dir, 'data')
        self.cfg_dir = osp.join(self.run_dir, 'configs')
        self.work_root = osp.join(self.run_dir, 'work')
        self.eval_dir = osp.join(self.run_dir, 'eval')
        self.state_dir = osp.join(self.run_dir, 'state')
        self.slog_dir = osp.join(self.run_dir, 'step_logs')
        for d in [self.run_dir, self.state_dir, self.slog_dir]:
            os.makedirs(d, exist_ok=True)
        self.hp = dict(HP)
        self.hp.update(self.exp.get('hp_override', {}))
        if smoke:
            self.hp.update(max_epochs=SMOKE_HP['max_epochs'],
                           close_mosaic_epochs=SMOKE_HP['close_mosaic_epochs'],
                           val_interval=SMOKE_HP['val_interval'],
                           save_epoch_intervals=SMOKE_HP[
                               'save_epoch_intervals'])
        quick = {'coco': QUICK_CHECK_SETTINGS_COCO,
                 'dior_iod': QUICK_CHECK_SETTINGS_DIOR}.get(
                     self.dataset, QUICK_CHECK_SETTINGS)
        self.order = list(quick) if smoke else list(self.exp['settings'])
        # the setting on which the smoke test tests resume + OOM retry
        self.check_setting = self.order[1] if smoke else None
        if DIRECT_RUN:
            # the direct-run smoke test checks stopping/handover instead;
            # the simulated OOM would stop a direct run (no retry there)
            self.check_setting = None
        self.last_oom = False
        self.last_ddp_unused = False
        self.ref_name = None if smoke else self.exp.get('reuse_from')
        self.ref_dir = osp.join(OUTPUTS_DIR, self.ref_name) \
            if self.ref_name else None
        self._code_fp = None
        self._iks_targets = None
        self.smoke_checks = {}
        self.smoke_multi_gpu_fail = []

    # ------------------------------------------------------------ experiment
    def experiment_record(self):
        return {'experiment': self.exp_name, 'dataset': self.exp['dataset'],
                'settings': self.order, 'improve': self.improve,
                'improve_tag': improve_tag(self.improve),
                'improve_hp': {k: IMPROVE_HP.get(k) for k, v in
                               self.improve.items() if v},
                'hp_override': self.exp.get('hp_override', {}),
                'options': self.options,
                'joint_ref': self.exp.get('joint_ref'),
                'reuse_from': self.exp.get('reuse_from'),
                'gpus': len(visible_gpus()),
                'quick_check': self.smoke}

    def check_experiment_record(self):
        """The switches of a run folder must never change between
        submissions (otherwise finished steps of one configuration would be
        mixed with steps of another). First run: write the record."""
        path = osp.join(self.run_dir, 'experiment.json')
        rec = self.experiment_record()
        if osp.isfile(path):
            old = load_json(path)
            for key in ('dataset', 'improve', 'options', 'hp_override'):
                if old.get(key, {} if key == 'hp_override' else None) != \
                        rec[key]:
                    raise SystemExit(
                        f'{path} was written with {key}={old.get(key)} but '
                        f'this run has {key}={rec[key]}. A run folder must '
                        'keep its switches: use a new experiment name '
                        '(or move the old folder away).')
            rec['first_started'] = old.get('first_started', now())
        else:
            rec['first_started'] = now()
        atomic_write_json(rec, path, indent=1)

    # ------------------------------------------------------------ reuse
    # A step of an ablation run is REUSED from the reference run
    # (EXPERIMENTS[...]['reuse_from']) only if its signature is identical:
    # same code (fingerprint of every source file), same generated config
    # (run folder name normalised), same command arguments and the same
    # signatures of all steps it depends on. Then its outputs are linked
    # (symbolic links) instead of computed again. Results are the same as
    # running it again, up to GPU non-determinism.
    def code_fingerprint(self):
        if self._code_fp is None:
            h = hashlib.md5()
            roots = [osp.join(REPO_DIR, d) for d in
                     ('aitod', 'yolo_world', 'configs', 'data',
                      osp.join('third_party', 'mmyolo', 'mmyolo'),
                      osp.join('third_party', 'mmyolo', 'configs'),
                      'script')]
            files = []
            for r in roots:
                for dp, _, fs in os.walk(r):
                    files += [osp.join(dp, f) for f in fs
                              if f.endswith(('.py', '.json')) and not (
                                  osp.basename(dp) == 'aitod'
                                  and f in FINGERPRINT_EXCLUDE)]
            for f in sorted(files):
                h.update(osp.relpath(f, REPO_DIR).encode())
                with open(f, 'rb') as fh:
                    h.update(fh.read())
            self._code_fp = h.hexdigest()
        return self._code_fp

    def norm(self, x):
        return str(x).replace(self.run_dir, '<RUN>')

    def signature(self, sid, **payload):
        payload.update(step=sid, code=self.code_fingerprint(),
                       dataset=self.dataset, smoke=self.smoke)
        txt = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.md5(self.norm(txt).encode()).hexdigest()

    def sig_of(self, sid):
        """Signature recorded when step `sid` finished in THIS run."""
        f = self.state_file(sid)
        if not osp.isfile(f):
            raise RuntimeError(f'step {sid} has not finished')
        return load_json(f)['info'].get('signature', 'none')

    def ref_info(self, sid):
        if not self.ref_dir:
            return None
        f = osp.join(self.ref_dir, 'state', sid.replace('/', '__') + '.done')
        return load_json(f)['info'] if osp.isfile(f) else None

    def try_reuse(self, sid, sig, links):
        """links: list of (path in this run, same path in the ref run).
        Returns True if the step was reused (and marked done)."""
        info = self.ref_info(sid)
        if not info or info.get('signature') != sig:
            return False
        pairs = []
        for mine, ref in links:
            if not osp.exists(ref):
                return False
            if osp.lexists(mine):
                if osp.islink(mine) and os.readlink(mine) == ref:
                    continue
                if osp.isdir(mine) and not os.listdir(mine):
                    os.rmdir(mine)     # empty folder made by this run
                else:
                    return False       # this run already has own outputs
            pairs.append((mine, ref))
        for mine, ref in pairs:
            os.makedirs(osp.dirname(mine), exist_ok=True)
            os.symlink(ref, mine)
        new_info = dict(info)
        new_info.update(signature=sig, reused_from=self.ref_name)
        self.mark_done(sid, new_info)
        log(f'REUSED {sid} from experiment {self.ref_name} (identical '
            'step: same code, config, inputs)')
        return True

    def ref_path(self, path):
        return path.replace(self.run_dir, self.ref_dir, 1)

    # ------------------------------------------------------------ B2
    def iks_targets(self):
        """Calibrated coverage targets per role for adaptive_iks (B2)."""
        if self._iks_targets is not None:
            return self._iks_targets
        src = IKS_CALIBRATION_SOURCE[self.dataset]
        out = src['out']
        if self.smoke:
            # smoke test: own file; COCO's real source (the COCO
            # reproduction run) does not exist yet -> use the v1 AI-TOD runs
            out = osp.join(self.run_dir, 'iks_calibration.json')
            if not osp.isdir(src['work']):
                src = IKS_CALIBRATION_SOURCE['aitod']
        if not osp.isfile(out):
            sid = 'calibrate_iks'
            cmd = [sys.executable, '-m', 'aitod.calibrate_iks', '--v1-work',
                   src['work'], '--settings', ','.join(src['settings']),
                   '--out', out]
            rc, _, _ = self.run_cmd(sid, cmd, cuda='')
            if rc != 0 or not osp.isfile(out):
                self.fail(sid, 'B2 calibration failed (are the importance '
                          f'files of the all-OFF run under {src["work"]}?)')
        cal = load_json(out)
        self._iks_targets = {r: v['target'] for r, v in cal['roles'].items()}
        log(f'B2 adaptive_iks targets (from {out}): {self._iks_targets}')
        return self._iks_targets

    # ------------------------------------------------------------ utils
    def env(self):
        e = dict(os.environ)
        e['PYTHONPATH'] = REPO_DIR + (':' + e['PYTHONPATH']
                                      if e.get('PYTHONPATH') else '')
        e.update(TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1',
                 HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                 OMP_NUM_THREADS=e.get('OMP_NUM_THREADS', '4'),
                 PYTHONUNBUFFERED='1')
        return e

    def state_file(self, sid):
        return osp.join(self.state_dir, sid.replace('/', '__') + '.done')

    def is_done(self, sid):
        return osp.isfile(self.state_file(sid))

    def mark_done(self, sid, info=None):
        atomic_write_json({'step': sid, 'finished': now(),
                           'info': info or {}}, self.state_file(sid),
                          indent=1)

    def step_log(self, sid):
        return osp.join(self.slog_dir, sid.replace('/', '__') + '.log')

    def run_cmd(self, sid, cmd, cuda=None, watch=None, retry_killed=True,
                extra_env=None):
        """Run a command; in the smoke test, a command that is killed from
        outside (SIGKILL by the node's watchdog, not by our code) is simply
        started again (max SMOKE_KILL_RETRIES times)."""
        for attempt in range(SMOKE_KILL_RETRIES + 1):
            rc, oom, interrupted, killed = self._run_cmd_once(
                sid, cmd, cuda, watch, extra_env)
            if not (self.smoke and killed and retry_killed
                    and attempt < SMOKE_KILL_RETRIES):
                return rc, oom, interrupted
            log(f'[SMOKE] {sid} was killed from outside (SIGKILL, not an '
                f'error of the code; GPUs are shared) -> starting it again '
                f'({attempt + 1}/{SMOKE_KILL_RETRIES})', err=True)
            time.sleep(15)
            cmd = with_new_port(cmd)
        return rc, oom, interrupted

    def _run_cmd_once(self, sid, cmd, cuda=None, watch=None,
                      extra_env=None):
        """Run a command, stream its output to the job log and a step log.
        Returns (returncode, oom_detected, interrupted_by_watch,
        killed_from_outside)."""
        log_path = self.step_log(sid)
        env = self.env()
        if cuda is not None:
            env['CUDA_VISIBLE_DEVICES'] = cuda
        if self.smoke:
            env['AITOD_GPU_MEM_GB'] = str(SMOKE_HP['gpu_mem_gb'])
        if DIRECT_RUN and (cuda is None or str(cuda).strip()):
            # (CPU-only steps such as merge get cuda='': no GPU check)
            # cap this step's GPU memory so that it alone never pushes a GPU
            # below the 10 GB stop margin; stop if not enough is free
            ids = [cuda] if cuda is not None else visible_gpus()
            cap, free = mem_cap_gb(ids, self.smoke)
            if cap is None:
                raise DirectMemoryStop(sid, 'nvidia-smi could not read the '
                                       'GPUs')
            if cap < need_gb(self.smoke):
                raise DirectMemoryStop(
                    sid, f'not enough free GPU memory to start this step '
                    f'({fmt_free(free)}; a step needs '
                    f'{need_gb(self.smoke)} GB + 13 GB margin)')
            env['AITOD_GPU_MEM_GB'] = f'{cap:.1f}'
            log(f'{sid}: direct run, GPU memory cap {cap:.1f} GB per process '
                f'({fmt_free(free)})')
        if extra_env:
            env.update(extra_env)
        pgid_file = os.environ.get('BTP_CHILD_PGID_FILE')
        with open(log_path, 'a') as lf:
            lf.write(f'\n===== {now()} : {" ".join(cmd)}\n')
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=REPO_DIR, env=env,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    bufsize=1, start_new_session=True)
            _CHILD['proc'] = proc
            if pgid_file:
                atomic_write_text(f'{proc.pid}\n', pgid_file)
            oom, interrupted, sigkill = False, False, False
            ddp_unused = False
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
                if any(p in line for p in OOM_PATTERNS):
                    oom = True
                if any(p in line for p in DDP_UNUSED_PATTERNS):
                    ddp_unused = True
                if 'Signal 9 (SIGKILL)' in line or 'exitcode  : -9' in line:
                    sigkill = True
                if watch is not None and not interrupted and watch():
                    interrupted = True
                    log(f'[SMOKE] simulating an interruption of {sid} now')
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        pass
            rc = proc.wait()
            _CHILD['proc'] = None
            if pgid_file:
                atomic_write_text('\n', pgid_file)
        sys.stdout.flush()
        self.last_oom = oom
        self.last_ddp_unused = ddp_unused
        killed = (not interrupted and rc != 0 and
                  (rc == -signal.SIGKILL or sigkill))
        return rc, oom, interrupted, killed

    def tail(self, sid, n=80):
        try:
            with open(self.step_log(sid)) as f:
                return ''.join(f.readlines()[-n:])
        except Exception:
            return ''

    def fail(self, sid, msg):
        if DIRECT_RUN and self.last_oom:
            raise DirectMemoryStop(sid, 'CUDA out of memory: ' + msg)
        raise StepFailed(sid, self.step_log(sid), msg)

    def torchrun(self, script, args, nproc=None):
        n = nproc or len(visible_gpus())
        return [sys.executable, '-m', 'torch.distributed.run',
                f'--nproc_per_node={n}', f'--master_port={free_port()}',
                script] + args

    # ------------------------------------------------------------ data
    def manifest(self, setting):
        return load_json(osp.join(self.data_dir, setting, 'manifest.json'))

    def step_prepare(self):
        sid = 'prepare_data'
        if self.is_done(sid):
            return
        cmd = [sys.executable, '-m', 'aitod.prepare_data',
               '--out-dir', self.data_dir, '--dataset', self.dataset,
               '--settings', ','.join(self.order)]
        if self.smoke:
            cmd.append('--smoke')
        rc, _, _ = self.run_cmd(sid, cmd)
        if rc != 0:
            self.fail(sid, 'data preparation failed')
        # the files of a setting do not depend on which other settings are
        # prepared, so the signature is the same for every experiment of
        # this dataset (same code, same dataset)
        self.mark_done(sid, {'signature': self.signature(sid)})

    # ------------------------------------------------------------ configs
    def cfg_path(self, setting, name):
        return osp.join(self.cfg_dir, setting, f'{name}.py')

    def work_dir(self, setting, name):
        return osp.join(self.work_root, setting, name)

    def final_ckpt(self, setting, name):
        """The LAST checkpoint (end of the stage). Reports always use it."""
        return osp.join(self.work_dir(setting, name),
                        f'epoch_{self.hp["max_epochs"]}.pth')

    def best_ckpt(self, setting, name):
        """Checkpoint with the higher validation AP of epochs 10 and 20
        (CheckpointHook save_best), or None."""
        c = sorted(glob.glob(osp.join(self.work_dir(setting, name),
                                      'best_*.pth')))
        return c[-1] if c else None

    def next_ckpt(self, setting, name):
        """Model handed to the next stage: last (v1) unless the option
        use_best_for_next_stage is ON."""
        if self.options.get('use_best_for_next_stage'):
            b = self.best_ckpt(setting, name)
            if b and is_valid_torch_file(b):
                return b
        return self.final_ckpt(setting, name)

    def batch_state(self, sid, role):
        path = osp.join(self.state_dir, sid.replace('/', '__') + '.batch.json')
        if osp.isfile(path):
            return load_json(path), path
        from aitod.gen_configs import _batch
        if self.smoke:
            pg, acc = SMOKE_HP['per_gpu'], SMOKE_HP['accum']
        else:
            pg, acc, _ = _batch(role, num_gpus=len(visible_gpus()))
        return {'per_gpu': pg, 'accum': acc}, path

    def write_cfg(self, kind, setting, stage, name, values, bs):
        from aitod.gen_configs import config_values_for, write_config
        man = self.manifest(setting)
        p = config_values_for(kind, man, stage, values)
        hp_cfg = {k: self.hp[k] for k in ['max_epochs', 'close_mosaic_epochs',
                                          'val_interval', 'gps_ratio',
                                          'train_val', 'save_epoch_intervals',
                                          'find_unused_parameters']}
        if self.improve['strong_base_teacher'] and \
                not self.improve['full_base']:
            # D1: base stage with the released IKS ratio (0.8 instead of the
            # paper's 0.2); the teacher is trained fully (no IKS, below).
            # (D2: the base has no IKS at all, so no ratio is needed.)
            gr = dict(hp_cfg['gps_ratio'])
            gr['base'] = IMPROVE_HP['strong_base_teacher']['base_gps_ratio']
            hp_cfg['gps_ratio'] = gr
        p.update(per_gpu=bs['per_gpu'], accum=bs['accum'],
                 # True only after DDP reported an unused parameter for
                 # this training (step_train); else HP's value (False)
                 find_unused=bool(bs.get(
                     'find_unused', self.hp['find_unused_parameters'])),
                 improve=self.improve,
                 # E0 (task configs only); dry runs without GPUs -> 2
                 num_gpus=len([g for g in os.environ.get(
                     'CUDA_VISIBLE_DEVICES', '').split(',') if g.strip()])
                 or 2,
                 base_config=self.dspec['base_config'],
                 max_dets=self.dspec['max_dets'],
                 size_protocol=self.dspec['size_protocol'],
                 hp_override=hp_cfg)
        if self.improve['adaptive_iks'] and kind in ('base', 'teacher',
                                                     'task'):
            p['iks_target'] = self.iks_targets()[kind]
        return write_config(self.cfg_path(setting, name), kind, setting,
                            stage, p)

    # ------------------------------------------------------------ resume
    def prepare_work_dir(self, wd, gps):
        """True -> resume from a valid checkpoint; False -> fresh start."""
        if not osp.isdir(wd):
            return False
        ckpts = []
        for f in glob.glob(osp.join(wd, 'epoch_*.pth')):
            m = re.match(r'epoch_(\d+)\.pth$', osp.basename(f))
            if m:
                ckpts.append((int(m.group(1)), f))
        ckpts.sort(reverse=True)
        valid = [(e, f) for e, f in ckpts if is_valid_torch_file(f)]
        for e, f in ckpts:
            if (e, f) not in valid:
                bad = f + '.incomplete'
                log(f'checkpoint {f} is incomplete (job stopped while '
                    f'saving) -> renamed to {bad}')
                os.replace(f, bad)
        state_ok = (not gps) or is_valid_torch_file(
            osp.join(wd, 'iks_state.pth'))
        if valid and state_ok:
            e, f = valid[0]
            atomic_write_text(f, osp.join(wd, 'last_checkpoint'))
            log(f'found checkpoint of epoch {e} -> training will RESUME '
                f'from it')
            return True
        if os.listdir(wd):
            stale = f'{wd}.stale_{time.strftime("%Y%m%d_%H%M%S")}'
            log(f'{wd} has no usable checkpoint (stopped before the first '
                f'epoch finished) -> moved to {stale}; restarting this step '
                'from the beginning')
            os.replace(wd, stale)
        return False

    # ------------------------------------------------------------ steps
    def step_train(self, sid, kind, setting, stage, name, values, role,
                   sim_oom=False, interrupt=False, upstream=()):
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        bs, bs_path = self.batch_state(sid, role)
        wd = self.work_dir(setting, name)
        # signature of this training (for reuse by / from other runs)
        cfg0 = self.write_cfg(kind, setting, stage, name, values, bs)
        sig = self.signature(sid, kind=kind, config=open(cfg0).read(),
                             upstream=[self.sig_of(u) for u in upstream])
        if self.ref_dir and not osp.isdir(wd) and self.try_reuse(
                sid, sig, [(wd, self.ref_path(wd))]):
            return
        gps = kind != 'joint' and not (
            kind == 'teacher' and self.improve['strong_base_teacher']) \
            and not (kind == 'base' and self.improve['full_base'])
        first = True
        oom_retries = 0
        kill_retries = 0
        single_gpu = False   # smoke diagnosis: retry a 2-GPU failure on 1 GPU
        diag_env = None
        if self.smoke and kind == 'task':
            # a hang between the GPUs becomes an error with stack traces
            # (instead of waiting until the node's watchdog kills it)
            diag_env = {'TORCH_DISTRIBUTED_DEBUG': 'DETAIL',
                        'NCCL_ASYNC_ERROR_HANDLING': '1',
                        'AITOD_DIST_TIMEOUT_S': '240',
                        'AITOD_HANG_DUMP_S': '120'}
        while True:
            cfg = self.write_cfg(kind, setting, stage, name, values, bs)
            atomic_write_json(bs, bs_path)
            resume = self.prepare_work_dir(wd, gps)
            log(gpu_memory_report())
            log(f'{sid}: per-GPU batch {bs["per_gpu"]} x accumulation '
                f'{bs["accum"]} x {len(visible_gpus())} GPU(s), '
                f'{"RESUME" if resume else "fresh start"}, runner: '
                f'{RUNNER_DESC}')
            args = [osp.join('aitod', 'train.py'), cfg, '--work-dir', wd,
                    '--launcher', 'pytorch', '--amp']
            if resume:
                args.append('--resume')
            # the simulated OOM stays armed until it has really happened
            # (an outside kill of the first attempt must not skip it)
            if sim_oom and bs['per_gpu'] > 1 and \
                    not self.smoke_checks.get('oom_retry_done'):
                args.append('--simulate-oom')
            watch = None
            if interrupt and not self.smoke_checks.get('interrupt_done'):
                ck = osp.join(wd, 'epoch_1.pth')
                watch = (lambda ck=ck: is_valid_torch_file(ck) and
                         osp.isfile(osp.join(osp.dirname(ck),
                                             'last_checkpoint')))
            if single_gpu:
                rc, oom, interrupted, killed = self._run_cmd_once(
                    sid, self.torchrun(args[0], args[1:], nproc=1),
                    cuda=visible_gpus()[0], watch=watch, extra_env=diag_env)
            else:
                rc, oom, interrupted, killed = self._run_cmd_once(
                    sid, self.torchrun(args[0], args[1:]), watch=watch,
                    extra_env=diag_env)
            first = False
            max_kill = 1 if kind == 'task' else SMOKE_KILL_RETRIES
            if self.smoke and killed and kill_retries < max_kill:
                kill_retries += 1
                log(f'[SMOKE] {sid} was killed from outside (SIGKILL, not an '
                    f'error of the code; GPUs are shared) -> starting it '
                    f'again, resuming if a checkpoint exists '
                    f'({kill_retries}/{max_kill})', err=True)
                time.sleep(15)
                continue
            if interrupted:
                self.smoke_checks['interrupt_done'] = True
                log('[SMOKE] process stopped on purpose; restarting the step '
                    '- it must resume from epoch 1')
                time.sleep(5)
                continue
            if rc == 0:
                final = self.final_ckpt(setting, name)
                if not is_valid_torch_file(final):
                    self.fail(sid, f'training ended but {final} is missing')
                self.mark_done(sid, {'config': cfg, 'checkpoint': final,
                                     'best_checkpoint': self.best_ckpt(
                                         setting, name),
                                     'per_gpu': bs['per_gpu'],
                                     'accum': bs['accum'],
                                     'gpus': len(visible_gpus()),
                                     'runner': RUNNER_DESC,
                                     'signature': sig})
                if single_gpu:
                    self.smoke_multi_gpu_fail.append(sid)
                    log(f'[SMOKE-DIAG] {sid} WORKS on 1 GPU but FAILED on '
                        f'{len(visible_gpus())} GPUs -> a multi-GPU problem; '
                        f'continuing the smoke test with the 1-GPU result',
                        err=True)
                log(f'DONE {sid}')
                return
            if self.last_ddp_unused and not bs.get('find_unused'):
                # speed change of 1 Dec 2026: this training has a parameter
                # without gradient, so DDP needs find_unused_parameters=True
                # (the earlier setting; same gradients). Repeat it with True,
                # resuming from its last checkpoint if there is one.
                bs = dict(bs, find_unused=True)
                log(f'{sid}: DDP reports a parameter without gradient -> '
                    'repeating this training with find_unused_parameters='
                    'True (setting before 1 Dec; results unaffected)',
                    err=True)
                time.sleep(10)
                continue
            if oom and not DIRECT_RUN and bs['per_gpu'] > 1 and \
                    oom_retries < MAX_OOM_RETRIES:
                oom_retries += 1
                bs = dict(bs, per_gpu=max(1, bs['per_gpu'] // 2),
                          accum=bs['accum'] * 2)
                if sim_oom:
                    self.smoke_checks['oom_retry_done'] = True
                log(f'{sid}: CUDA out of memory -> retry {oom_retries}/'
                    f'{MAX_OOM_RETRIES} with per-GPU batch {bs["per_gpu"]} '
                    f'and accumulation {bs["accum"]} (same effective batch)',
                    err=True)
                time.sleep(10)
                continue
            if (self.smoke and kind == 'task' and not single_gpu and not oom
                    and len(visible_gpus()) > 1):
                single_gpu = True
                log(f'[SMOKE-DIAG] {sid} failed on {len(visible_gpus())} '
                    f'GPUs -> trying it once on 1 GPU to see whether the '
                    f'problem is multi-GPU only', err=True)
                time.sleep(10)
                continue
            self.fail(sid, f'training process exited with code {rc}'
                      + (' (on 1 GPU too)' if single_gpu else '')
                      + (' (out of memory, retries exhausted)' if oom else ''))

    def step_eval(self, sid, setting, name, stage, upstream=()):
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        out = osp.join(self.eval_dir, setting, f'stage{stage}.json')
        st = self.manifest(setting)['stages'][stage]
        sig = self.signature(sid, test=st.get('test_json'),
                             upstream=[self.sig_of(u) for u in upstream])
        if self.ref_dir and not osp.exists(out):
            info = self.ref_info(sid)
            ref_out = self.ref_path(out)
            if info and info.get('signature') == sig and \
                    osp.isfile(ref_out):
                os.makedirs(osp.dirname(out), exist_ok=True)
                atomic_write_json(load_json(ref_out), out, indent=1)
                info = dict(info, signature=sig, metrics_file=out,
                            reused_from=self.ref_name)
                self.mark_done(sid, info)
                log(f'REUSED {sid} from experiment {self.ref_name}')
                self.summary(quiet=True)
                return
        log(gpu_memory_report())
        # wd/eval of a reused (linked) training lives in the reference run:
        # write the evaluation work files into this run instead
        args = [osp.join('aitod', 'evaluate.py'),
                self.cfg_path(setting, name), self.final_ckpt(setting, name),
                '--work-dir', osp.join(self.run_dir, 'eval_work', setting,
                                       name),
                '--out', out, '--launcher', 'pytorch']
        if st.get('test_json'):
            # trainval -> test protocol: final numbers on the TEST set
            args += ['--test-ann', st['test_json'], '--test-img-dir',
                     self.manifest(setting)['test_img_dir']]
        rc, _, _ = self.run_cmd(sid, self.torchrun(args[0], args[1:]))
        if rc != 0 or not osp.isfile(out):
            self.fail(sid, f'evaluation failed (exit code {rc})')
        m = load_json(out)['metrics']
        ap = next((v for k, v in m.items() if k.endswith('bbox_mAP')), None)
        self.mark_done(sid, {'metrics_file': out, 'mAP': ap,
                             'evaluated_on': 'test' if st.get('test_json')
                             else 'val', 'signature': sig})
        log(f'DONE {sid}: AP = {ap}')
        self.summary(quiet=True)

    def write_cpr_cfg(self, setting):
        st0 = self.manifest(setting)['stages'][0]
        return self.write_cfg('cpr', setting, 0, 'cpr_yoloworld',
                              {'classes': st0['classes'],
                               'load_from': YOLOW_CKPT},
                              {'per_gpu': 1, 'accum': 1})

    def step_cpr(self, sid, setting):
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        man = self.manifest(setting)
        st0 = man['stages'][0]
        cfg = self.write_cpr_cfg(setting)
        out_dir = osp.join(self.data_dir, setting, 'cpr')
        skip, score = self.hp['cpr_skip_scores'], \
            self.hp['cpr_score_threshold']
        extra = []
        if self.improve['aerial_vocab']:
            # A4: aerial vocabulary; synonyms of the CURRENT stage's classes
            # count as known (future-class names stay, as in YOLO-IOD)
            h = IMPROVE_HP['aerial_vocab']
            skip, score = h['skip_scores'], h['score_threshold']
            excl = sorted({n for c in st0['classes']
                           for n in AITOD_SYNONYMS.get(c, [c])})
            excl_path = osp.join(self.data_dir, setting,
                                 'cpr_exclude_names.json')
            atomic_write_json(excl, excl_path, indent=1)
            extra = ['--vocab', osp.join(REPO_DIR, 'data', 'texts',
                                         h['vocab']),
                     '--exclude-names', excl_path]
        cmd = [sys.executable, '-m', 'aitod.cpr_unknown', '--config', cfg,
               '--ckpt', YOLOW_CKPT, '--ann-file', st0['train_json'],
               '--img-dir', man['train_img_dir'], '--out-dir', out_dir,
               '--skip-scores', str(skip),
               '--score-threshold', str(score),
               '--iou-threshold', str(self.hp['cpr_iou_threshold']),
               '--num-clusters', str(self.hp['num_clusters'])] + extra
        sig = self.signature(sid, config=open(cfg).read(), cmd=cmd[2:],
                             upstream=[self.sig_of('prepare_data')])
        if self.ref_dir and not osp.isdir(out_dir) and self.try_reuse(
                sid, sig, [(out_dir, self.ref_path(out_dir))]):
            return
        rc, _, _ = self.run_cmd(sid, cmd, cuda=visible_gpus()[0])
        stem = osp.join(out_dir, 'train_part0')
        if rc != 0 or not osp.isfile(stem + '_cpr_info.json'):
            self.fail(sid, f'CPR unknown pseudo labelling failed ({rc})')
        info = load_json(stem + '_cpr_info.json')
        info['signature'] = sig
        self.mark_done(sid, info)

    def cpr_outputs(self, setting):
        stem = osp.join(self.data_dir, setting, 'cpr', 'train_part0')
        info = load_json(stem + '_cpr_info.json')
        return dict(classes=info['classes'], train_ann=stem + '_cls_out.json',
                    train_texts=stem + '_cls_out_cls_txt.json',
                    centers=stem + '_cls_out_cluster_centers.pt',
                    num_known=len(info['classes']) -
                    info['num_clusters_used'])

    def step_pseudo(self, sid, setting, t, prev_name, upstream=()):
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        man = self.manifest(setting)
        st = man['stages'][t]
        out = osp.join(self.data_dir, setting, f'train_part{t}_ps.json')
        # Third audit, MEDIUM-1 (29 Nov 2026): only stage t's own images are
        # pseudo-labelled, also with C1. The memory images keep exactly their
        # ground truth (step_replay_new), and labelling them would only add
        # false positives to C2's threshold estimate (their true positives
        # overlap the ground truth and are dropped).
        ann = st['train_json']
        cmd = [sys.executable, '-m', 'aitod.pseudo_label',
               '--config', self.cfg_path(setting, prev_name),
               '--ckpt', self.next_ckpt(setting, prev_name),
               '--class-json', man['stages'][t - 1]['texts_stage'],
               '--ann-file', ann,
               '--img-dir', man['train_img_dir'], '--out', out] + \
            self.pseudo_thr_args()
        sig = self.signature(sid, cmd=cmd[2:],
                             upstream=[self.sig_of(u) for u in upstream])
        stats = out.replace('.json', '_stats.json')
        if self.ref_dir and not osp.exists(out) and self.try_reuse(
                sid, sig, [(out, self.ref_path(out)),
                           (stats, self.ref_path(stats))]):
            return
        rc, _, _ = self.run_cmd(sid, cmd, cuda=visible_gpus()[0])
        if rc != 0 or not osp.isfile(out):
            self.fail(sid, f'pseudo labelling failed ({rc})')
        self.mark_done(sid, {'pseudo_json': out, 'signature': sig})

    def pseudo_thr_args(self):
        """Threshold arguments of aitod/pseudo_label.py (v1, B1 or C2)."""
        a = ['--score-thr', str(self.hp['ps_score_thr']),
             '--iou-thr', str(self.hp['ps_iou_thr'])]
        if self.improve['adaptive_pseudo']:
            h = IMPROVE_HP['adaptive_pseudo']
            a += ['--adaptive', f"{h['base_thr']},{h['min_thr']},"
                                f"{h['max_thr']}"]
        if self.improve['precise_pseudo']:
            h = IMPROVE_HP['precise_pseudo']
            a += ['--kmeans', f"{h['collect_thr']},{h['floor']},"
                              f"{h['ceil']},{h['min_candidates']}",
                  '--agnostic-nms', str(h['agnostic_iou'])]
        return a

    # ------------------------------------------------------------ C1 replay
    def replay_paths(self, setting, t):
        d = osp.join(self.data_dir, setting)
        return {'mem': osp.join(d, f'train_part{t}_mem.json'),
                'combined': osp.join(d, f'train_part{t}_with_mem.json'),
                'mem_stats': osp.join(d, f'train_part{t}_mem_stats.json'),
                'mem_ps': osp.join(d, f'train_part{t}_mem_ps.json'),
                'mem_new': osp.join(d, f'train_part{t}_mem_new.json'),
                'final': osp.join(d, f'train_part{t}_ps_replay.json')}

    def step_replay_build(self, sid, setting, t):
        """C1: choose the memory images for stage t (CPU, seconds)."""
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        P = self.replay_paths(setting, t)
        h = IMPROVE_HP['replay']
        cmd = [sys.executable, '-m', 'aitod.replay', 'build',
               '--manifest', osp.join(self.data_dir, setting,
                                      'manifest.json'),
               '--stage', str(t), '--share', str(h['share']),
               '--min-per-class', str(h['min_per_class']),
               '--seed', str(h['seed']), '--out-mem', P['mem'],
               '--out-combined', P['combined']]
        sig = self.signature(sid, cmd=cmd[2:],
                             upstream=[self.sig_of('prepare_data')])
        links = [(P[k], self.ref_path(P[k])) for k in
                 ('mem', 'combined', 'mem_stats')] if self.ref_dir else []
        if self.ref_dir and not osp.exists(P['mem']) and self.try_reuse(
                sid, sig, links):
            return
        rc, _, _ = self.run_cmd(sid, cmd, cuda='')
        if rc != 0 or not osp.isfile(P['combined']):
            self.fail(sid, f'replay memory selection failed ({rc})')
        self.mark_done(sid, {'memory': P['mem'], 'signature': sig,
                             'stats': load_json(P['mem_stats'])})

    def step_replay_new(self, sid, setting, t, teacher, upstream=()):
        """C1: the final training json of stage t: stage t's pseudo-labelled
        json with the memory images' boxes replaced by their own ground truth.

        Audit fix C4 (29 Nov 2026): memory images are
        images that are NOT in stage t's training set, so (exhaustive
        labels, conventional split) they contain no object of stage t's
        classes, and their old-class ground truth is complete. The earlier
        version let the current-stage teacher add new-class pseudo-labels
        to them (all false positives by construction) and kept the old
        model's extra old-class pseudo-labels. Now they keep exactly their
        ground truth; no teacher labelling is run on them."""
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        man = self.manifest(setting)
        st = man['stages'][t]
        P = self.replay_paths(setting, t)
        ps = osp.join(self.data_dir, setting, f'train_part{t}_ps.json')
        c_split = [sys.executable, '-m', 'aitod.replay', 'split', '--ps', ps,
                   '--mem', P['mem'], '--out', P['mem_ps']]
        c_label = [sys.executable, '-m', 'aitod.pseudo_label',
                   '--config', self.cfg_path(setting, teacher),
                   '--ckpt', self.next_ckpt(setting, teacher),
                   '--class-json', st['texts_cur'],
                   '--ann-file', P['mem_ps'],
                   '--img-dir', man['train_img_dir'], '--out',
                   P['mem_new']] + self.pseudo_thr_args()
        c_merge = [sys.executable, '-m', 'aitod.replay', 'merge', '--ps', ps,
                   '--mem-new', P['mem'], '--out', P['final']]
        sig = self.signature(sid, cmd=['C4fix', c_merge[2:]],
                             upstream=[self.sig_of(u) for u in upstream])
        keys = ('final',)
        if self.ref_dir and not osp.exists(P['final']) and self.try_reuse(
                sid, sig, [(P[k], self.ref_path(P[k])) for k in keys]):
            return
        del c_split, c_label        # not run any more (audit fix C4)
        for c, cuda in ((c_merge, ''),):
            rc, _, _ = self.run_cmd(sid, c, cuda=cuda)
            if rc != 0:
                self.fail(sid, f'replay labelling failed ({rc})')
        if not osp.isfile(P['final']):
            self.fail(sid, 'replay labelling wrote no training json')
        self.mark_done(sid, {'train_json': P['final'], 'signature': sig})

    # ------------------------------------------------------------ C4
    def interp_out(self, setting, t, alpha):
        return osp.join(self.run_dir, 'eval_interp', setting,
                        f'stage{t}_a{alpha}.json')

    def step_interp(self, sid, setting, t, prev, task, alpha):
        """C4: evaluate alpha x old + (1 - alpha) x new (evaluation only)."""
        if self.is_done(sid):
            log(f'SKIP {sid} (already finished)')
            return
        out = self.interp_out(setting, t, alpha)
        ckpt = osp.join(self.run_dir, 'interp_ckpt', setting,
                        f's{t}_task_a{alpha}.pth')
        c1 = [sys.executable, '-m', 'aitod.interpolate_weights', '--old',
              self.next_ckpt(setting, prev), '--new',
              self.final_ckpt(setting, task), '--alpha', str(alpha),
              '--out', ckpt]
        if not is_valid_torch_file(ckpt):
            rc, _, _ = self.run_cmd(sid, c1, cuda='')
            if rc != 0 or not is_valid_torch_file(ckpt):
                self.fail(sid, 'weight interpolation failed')
        st = self.manifest(setting)['stages'][t]
        args = [osp.join('aitod', 'evaluate.py'), self.cfg_path(setting, task),
                ckpt, '--work-dir', osp.join(self.run_dir, 'eval_work',
                                             setting, f'{task}_a{alpha}'),
                '--out', out, '--launcher', 'pytorch']
        if st.get('test_json'):
            args += ['--test-ann', st['test_json'], '--test-img-dir',
                     self.manifest(setting)['test_img_dir']]
        log(gpu_memory_report())
        rc, _, _ = self.run_cmd(sid, self.torchrun(args[0], args[1:]))
        if rc != 0 or not osp.isfile(out):
            self.fail(sid, f'evaluation of the interpolated model failed '
                      f'({rc})')
        m = load_json(out)['metrics']
        ap = next((v for k, v in m.items() if k.endswith('bbox_mAP')), None)
        self.mark_done(sid, {'metrics_file': out, 'mAP': ap, 'alpha': alpha})
        log(f'DONE {sid}: AP = {ap} (alpha {alpha})')
        try:
            from aitod.summarize import summarize_interp
            summarize_interp(self.run_dir)
        except Exception as e:      # never stops the pipeline
            log(f'(interpolation table not written yet: {e})')

    def step_merge(self, sid, setting, prev_name, teacher_name, out,
                   upstream=()):
        if self.is_done(sid) and is_valid_torch_file(out):
            log(f'SKIP {sid} (already finished)')
            return
        cmd = [sys.executable, '-m', 'aitod.merge_weights', '--ori-ckpt',
               self.next_ckpt(setting, prev_name), '--cur-ckpt',
               self.next_ckpt(setting, teacher_name), '--out', out]
        sig = self.signature(sid, cmd=cmd[2:],
                             upstream=[self.sig_of(u) for u in upstream])
        if self.ref_dir and not osp.exists(out) and self.try_reuse(
                sid, sig, [(out, self.ref_path(out))]):
            return
        rc, _, _ = self.run_cmd(sid, cmd, cuda='')
        if rc != 0 or not is_valid_torch_file(out):
            self.fail(sid, 'merging teacher weights failed')
        self.mark_done(sid, {'merged': out, 'signature': sig})

    # ------------------------------------------------------------ plan
    def run_setting(self, setting):
        man = self.manifest(setting)
        if man.get('skipped'):
            log(f'SETTING {setting} skipped: {man["skip_reason"]}')
            return
        if man['protocol'] == 'joint':
            sid = f'{setting}/train'
            self.step_train(sid, 'joint', setting, 0, 'joint',
                            {'load_from': YOLOW_CKPT}, 'joint',
                            upstream=['prepare_data'])
            self.step_eval(f'{setting}/eval', setting, 'joint', 0,
                           upstream=[sid])
            return
        T = man['num_stages']
        check = self.smoke and setting == self.check_setting
        self.step_cpr(f'{setting}/s0_cpr', setting)
        base_vals = self.cpr_outputs(setting)
        base_vals.update(load_from=YOLOW_CKPT, importance=osp.join(
            self.work_dir(setting, 's0_base'), 'importance_iks.pt'))
        self.step_train(f'{setting}/s0_base', 'base', setting, 0, 's0_base',
                        base_vals, 'base', interrupt=check,
                        upstream=[f'{setting}/s0_cpr'])
        self.step_eval(f'{setting}/s0_eval', setting, 's0_base', 0,
                       upstream=[f'{setting}/s0_base'])
        prev = 's0_base'
        for t in range(1, T):
            prev_sid = f'{setting}/{prev}'
            ps_up = [prev_sid]
            if self.improve['replay']:
                # the memory is no longer an input of s{t}_pseudo (third
                # audit, MEDIUM-1); s{t}_replay_new depends on it
                self.step_replay_build(f'{setting}/s{t}_replay_mem', setting,
                                       t)
            self.step_pseudo(f'{setting}/s{t}_pseudo', setting, t, prev,
                             upstream=ps_up)
            teacher = f's{t}_teacher'
            self.step_train(f'{setting}/{teacher}', 'teacher', setting, t,
                            teacher, {'load_from': YOLOW_CKPT,
                                      'importance': osp.join(
                                          self.work_dir(setting, teacher),
                                          'importance_iks.pt')}, 'teacher',
                            sim_oom=check, upstream=['prepare_data'])
            merged = osp.join(self.work_root, setting, f's{t}_task_init.pth')
            self.step_merge(f'{setting}/s{t}_merge', setting, prev, teacher,
                            merged, upstream=[prev_sid,
                                              f'{setting}/{teacher}'])
            task = f's{t}_task'
            train_ann = osp.join(self.data_dir, setting,
                                 f'train_part{t}_ps.json')
            task_up = [f'{setting}/s{t}_pseudo', f'{setting}/s{t}_merge',
                       prev_sid, f'{setting}/{teacher}']
            if self.improve['replay']:
                self.step_replay_new(f'{setting}/s{t}_replay_new', setting, t,
                                     teacher, upstream=[
                                         f'{setting}/s{t}_pseudo',
                                         f'{setting}/{teacher}',
                                         f'{setting}/s{t}_replay_mem'])
                train_ann = self.replay_paths(setting, t)['final']
                task_up.append(f'{setting}/s{t}_replay_new')
            vals = {'load_from': merged,
                    'train_ann': train_ann,
                    'ori_cfg': self.cfg_path(setting, prev),
                    'ori_ckpt': self.next_ckpt(setting, prev),
                    'cur_cfg': self.cfg_path(setting, teacher),
                    'cur_ckpt': self.next_ckpt(setting, teacher),
                    'importance': osp.join(self.work_dir(setting, task),
                                           'importance_iod.pt')}
            self.step_train(f'{setting}/{task}', 'task', setting, t, task,
                            vals, 'task', upstream=task_up)
            self.step_eval(f'{setting}/s{t}_eval', setting, task, t,
                           upstream=[f'{setting}/{task}'])
            if self.improve['weight_interp'] and t == T - 1:
                # C4: final model only (evaluation; nothing is trained)
                for a in IMPROVE_HP['weight_interp']['alphas']:
                    self.step_interp(f'{setting}/s{t}_interp_a{a}', setting,
                                     t, prev, task, a)
            prev = task

    def summary(self, quiet=False):
        from aitod.summarize import summarize
        try:
            if quiet:
                import contextlib
                import io
                with contextlib.redirect_stdout(io.StringIO()):
                    summarize(self.run_dir)
            else:
                summarize(self.run_dir)
        except Exception as e:  # summary must never kill the pipeline
            log(f'(summary table could not be written yet: {e})')

    def run(self):
        t0 = time.time()
        log(f'===== PIPELINE START  experiment={self.exp_name}  '
            f'run={self.run_name}  quick_check={self.smoke}  '
            f'GPUs={visible_gpus()}  output={self.run_dir}')
        log(f'improvements ON: {improve_tag(self.improve)}  |  settings: '
            f'{", ".join(self.order)}')
        if not self.smoke and len(visible_gpus()) != self.need_gpus:
            raise SystemExit(
                f'experiment {self.exp_name} is defined for '
                f'{self.need_gpus} GPU(s) but this job has '
                f'{len(visible_gpus())} ({visible_gpus()}). Runs that are '
                'compared must use the same GPU count: submit it with '
                'run/submit.sh, which asks Slurm for the right number.')
        self.check_experiment_record()
        self.step_prepare()
        failed = []
        for s in self.order:
            log(f'===== SETTING {s} ({SETTINGS[s]["paper"]})')
            if not self.smoke:
                self.run_setting(s)
                continue
            # smoke test: a failing setting does not stop the others, so one
            # smoke run shows every problem at once
            try:
                self.run_setting(s)
            except StepFailed as e:
                failed.append(e)
                log('#' * 70, err=True)
                log(f'[SMOKE] setting {s} FAILED at step "{e.sid}": {e.msg}'
                    f' -> continuing with the next setting', err=True)
                log(f'Full log of this step: {e.log_path}', err=True)
                tail = self.tail(e.sid, 40)
                if tail:
                    print('----- last lines of the step log -----',
                          file=sys.stderr)
                    print(tail, file=sys.stderr, flush=True)
        log('===== SUMMARY')
        self.summary()
        for sid in self.smoke_multi_gpu_fail:
            failed.append(StepFailed(sid, self.step_log(sid),
                                     'fails on 2 GPUs (hang/error between '
                                     'GPUs), works on 1 GPU'))
        if failed:
            for e in failed:
                log(f'[SMOKE] FAILED: {e.sid}: {e.msg}  (log: {e.log_path})',
                    err=True)
            raise StepFailed(', '.join(e.sid for e in failed),
                             failed[0].log_path,
                             f'{len(failed)} setting(s) failed (see the '
                             f'[SMOKE] FAILED lines above)')
        if self.smoke:
            self.verify_smoke()
        log(f'===== PIPELINE FINISHED in {(time.time() - t0) / 3600:.2f} h')

    # ------------------------------------------------------------ smoke
    def verify_smoke(self):
        problems = []
        if DIRECT_RUN:
            # resume and OOM retry are tested by the normal smoke test; the
            # direct-run test (run/smoke_direct.sh) checks stop/handover
            for s in self.order:
                man = self.manifest(s)
                for t in range(man['num_stages']):
                    f = osp.join(self.eval_dir, s, f'stage{t}.json')
                    if not osp.isfile(f):
                        problems.append(f'missing evaluation {f}')
            if problems:
                for p in problems:
                    log('SMOKE CHECK FAILED: ' + p, err=True)
                raise StepFailed('smoke_verification', self.slog_dir,
                                 '; '.join(problems))
            log('SMOKE CHECKS (direct run): all evaluations present')
            return
        cs = self.check_setting
        base_log = self.step_log(f'{cs}/s0_base')
        txt = open(base_log).read() if osp.isfile(base_log) else ''
        if not self.is_done(f'{cs}/s0_base'):
            problems.append(f'base training of {cs} did not finish')
        if '[AITOD-RESUME]' not in txt or (
                self.improve['full_base'] and 'resumed epoch' not in txt):
            # (D2: the base runs the standard loop; mmengine's own line
            #  "resumed epoch: ..." proves the resume)
            problems.append('resume after interruption was NOT observed in '
                            f'the {cs} base training log')
        if not self.hp.get('train_val', True) and 'Epoch(val)' in txt:
            # speed change of 1 Dec 2026: no validation inside trainings
            problems.append(f'the {cs} base training still validated '
                            '(HP train_val=False expects no Epoch(val))')
        tlog = self.step_log(f'{cs}/s1_teacher')
        ttxt = open(tlog).read() if osp.isfile(tlog) else ''
        if 'SIMULATED by the smoke test' not in ttxt:
            problems.append('simulated out-of-memory test did not run')
        bs = osp.join(self.state_dir, f'{cs}__s1_teacher.batch.json')
        if not osp.isfile(bs) or load_json(bs)['per_gpu'] != max(
                1, SMOKE_HP['per_gpu'] // 2):
            problems.append('automatic OOM retry with smaller batch was not '
                            'observed')
        for s in self.order:
            man = self.manifest(s)
            for t in range(man['num_stages']):
                f = osp.join(self.eval_dir, s, f'stage{t}.json')
                if not osp.isfile(f):
                    problems.append(f'missing evaluation {f}')
            T = man['num_stages']
            if man['protocol'] == 'joint':
                continue
            for t in range(1, T):     # V2 switches: their outputs exist
                if self.improve['replay'] and not osp.isfile(
                        self.replay_paths(s, t)['final']):
                    problems.append(f'C1 replay json missing ({s} stage {t})')
            if self.improve['weight_interp']:
                for a in IMPROVE_HP['weight_interp']['alphas']:
                    if not osp.isfile(self.interp_out(s, T - 1, a)):
                        problems.append(f'C4 evaluation missing ({s}, '
                                        f'alpha {a})')
            if self.improve['old_score_protect']:
                lg = self.step_log(f'{s}/s1_task')
                if not (osp.isfile(lg) and '[C3]' in open(lg).read()):
                    problems.append(f'C3 was not active in {s}/s1_task '
                                    '(no [C3] line in its log)')
            e0_cfg = self.improve['kd_gpu_norm'] and len(visible_gpus()) \
                != int(IMPROVE_HP['kd_gpu_norm']['ref_gpus'])
            for on, tag, what in (
                    (self.improve['teacher_bn_eval'], '[E1]',
                     'E1 teacher BN eval'),
                    (e0_cfg, '[E0]', 'E0 distillation GPU scale')):
                if on:
                    lg = self.step_log(f'{s}/s1_task')
                    if not (osp.isfile(lg) and tag in open(lg).read()):
                        problems.append(f'{what} was not active in '
                                        f'{s}/s1_task (no {tag} line)')
            if self.improve['full_base']:
                lg = self.step_log(f'{s}/s0_base')
                if osp.isfile(lg) and '[AITOD] importance estimation' in \
                        open(lg).read():
                    problems.append(f'D2: {s}/s0_base still ran the IKS '
                                    'importance pass')
            if self.improve['precise_pseudo']:
                st = osp.join(self.data_dir, s, 'train_part1_ps_stats.json')
                if not (osp.isfile(st) and load_json(st).get('kmeans')):
                    problems.append(f'C2 thresholds not used in {s}')
        if problems:
            for p in problems:
                log('SMOKE CHECK FAILED: ' + p, err=True)
            raise StepFailed('smoke_verification', base_log,
                             '; '.join(problems))
        log('SMOKE CHECKS: resume after interruption OK, OOM retry OK, all '
            'evaluations present')

    # ------------------------------------------------------------ status
    def status(self):
        print(f'Experiment: {self.exp_name}  (improvements ON: '
              f'{improve_tag(self.improve)})')
        print(f'Run: {self.run_dir}')
        if not self.is_done('prepare_data'):
            print('  prepare_data : pending (nothing has run yet)')
            return
        print('  prepare_data : done')
        for s in self.order:
            man = self.manifest(s)
            if man.get('skipped'):
                print(f'  {s:12s}: skipped ({man["skip_reason"]})')
                continue
            joint = man['protocol'] == 'joint'
            sids = ([f'{s}/train', f'{s}/eval'] if joint else
                    [f'{s}/s0_cpr', f'{s}/s0_base', f'{s}/s0_eval'] +
                    [f'{s}/s{t}_{k}' for t in range(1, man['num_stages'])
                     for k in (['replay_mem'] if self.improve['replay']
                               else []) + ['pseudo', 'teacher', 'merge'] +
                     (['replay_new'] if self.improve['replay'] else []) +
                     ['task', 'eval']] +
                    ([f'{s}/s{man["num_stages"] - 1}_interp_a{a}' for a in
                      IMPROVE_HP['weight_interp']['alphas']]
                     if self.improve['weight_interp'] else []))
            for sid in sids:
                st = 'done' if self.is_done(sid) else 'pending'
                extra = ''
                if st == 'pending' and sid.endswith(('train', 'base',
                                                     'teacher', 'task')):
                    name = 'joint' if joint else sid.split('/')[1]
                    eps = glob.glob(osp.join(self.work_dir(s, name),
                                             'epoch_*.pth'))
                    if eps:
                        last = max(int(re.findall(r'\d+', osp.basename(e))[0])
                                   for e in eps)
                        extra = f' (epoch {last}/{self.hp["max_epochs"]} saved)'
                print(f'  {sid:28s}: {st}{extra}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment',
                    default=os.environ.get('RUN_NAME', DEFAULT_EXPERIMENT),
                    help='name from aitod/common.py EXPERIMENTS')
    ap.add_argument('--run-name', default=None,
                    help='output folder name (default: the experiment name; '
                         '"smoke" for the quick check)')
    ap.add_argument('--smoke', action='store_true',
                    help='quick check: tiny data, 2 epochs')
    ap.add_argument('--improve', default='',
                    help='quick check only: comma-separated switches to '
                         'turn ON in addition to the experiment\'s')
    ap.add_argument('--status', action='store_true')
    a = ap.parse_args()
    extra = [x.strip() for x in a.improve.split(',') if x.strip()]
    if extra and not a.smoke:
        raise SystemExit('--improve is only for the quick check (--smoke); '
                         'real runs take their switches from the experiment')
    run_name = a.run_name or ('smoke' if a.smoke else a.experiment)
    exp_name = a.experiment
    if a.status:
        # show the run with the switches it was started with
        rec = osp.join(OUTPUTS_DIR, run_name, 'experiment.json')
        if osp.isfile(rec):
            r = load_json(rec)
            exp_name = r.get('experiment', exp_name)
            extra = [k for k, v in r.get('improve', {}).items() if v]
    p = Pipeline(run_name, smoke=a.smoke, experiment=exp_name,
                 extra_on=extra)
    if a.status:
        p.status()
        return 0
    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)
    try:
        p.run()
    except DirectMemoryStop as e:
        log(f'DIRECT RUN STOPPED at step "{e.sid}": {e.msg}', err=True)
        atomic_write_text(f'{now()} direct run stopped at {e.sid}: {e.msg}\n',
                          osp.join(p.state_dir, 'LAST_STOP.txt'))
        return PIPE_MEMORY_STOP
    except StepFailed as e:
        log('#' * 70, err=True)
        log(f'PIPELINE STOPPED: step "{e.sid}" failed: {e.msg}', err=True)
        log(f'Full log of this step: {e.log_path}', err=True)
        tail = p.tail(e.sid)
        if tail:
            print('----- last lines of the step log -----', file=sys.stderr)
            print(tail, file=sys.stderr, flush=True)
        log('Finished steps are kept. Fix the problem (or send the log), then '
            'submit the same sbatch file again: it continues from here.',
            err=True)
        atomic_write_text(f'{now()} step {e.sid} failed: {e.msg}\n'
                          f'log: {e.log_path}\n',
                          osp.join(p.state_dir, 'LAST_FAILURE.txt'))
        return 1
    atomic_write_text(f'{now()} pipeline finished\n',
                      osp.join(p.state_dir, 'COMPLETED.txt'))
    lf = osp.join(p.state_dir, 'LAST_FAILURE.txt')
    if osp.isfile(lf):
        os.replace(lf, lf + '.resolved')
    return 0


if __name__ == '__main__':
    sys.exit(main())
