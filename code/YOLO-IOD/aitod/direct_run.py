"""Direct run: the same experiments as the sbatch job, run directly on two
GPUs chosen by the user (CUDA_VISIBLE_DEVICES) while the job waits in the
Slurm queue. Start it with run/run_direct.sh (inside screen):

    export CUDA_VISIBLE_DEVICES=0,3
    bash run/run_direct.sh aitod_ablations

Rules (decided by the user, 19 Nov 2026):
  * exactly 2 GPUs (same as the sbatch job, so every experiment is trained
    the same way);
  * the run STOPS at once when either GPU has less than 10 GB free (another
    user needs the memory), when its own sbatch job starts (handover), on
    Ctrl+C, or when a step runs out of memory. A stop loses only the epoch
    in progress; finished epochs and steps are kept;
  * it never restarts by itself: the user starts it again (same command),
    and it continues where it stopped;
  * its own GPU memory is capped so that it never pushes a GPU below the
    10 GB margin by itself (only other users' processes can).

Only one runner (this or the sbatch job) works on the project at a time:
both take the lock outputs/_runner/runner.lock. When the sbatch job starts
it writes outputs/_runner/STOP_DIRECT and waits for the lock; this runner
sees the file, stops cleanly and exits, then the job continues
(run/runner_lock.sh).

This file only controls starting and stopping. It does not change how
anything is trained, and it is excluded from the code fingerprint used for
step reuse (pipeline.code_fingerprint).
"""
import argparse
import fcntl
import os
import os.path as osp
import re
import signal
import subprocess
import sys
import threading
import time

from aitod.common import (OUTPUTS_DIR, REPO_DIR, expand_experiments,
                          get_experiment, now)

# ---------------------------------------------------------------- settings
DIRECT = dict(
    stop_free_gb=10,   # stop when a GPU has less free memory than this
    margin_gb=3,       # CUDA context, NCCL buffers (outside the cap)
    min_cap_gb=32,     # real run: least memory cap per process (v1 steady
                       # use 20-24 GB/GPU; the ~64 GB peaks at the start of
                       # each training are cuDNN autotuning, which adapts to
                       # the memory available)
    max_cap_gb=48,     # real run: most memory taken per GPU (leaves room
                       # for the other users of a shared GPU)
    smoke_cap_gb=16,   # smoke test: same cap as the normal smoke test
    poll_s=5,          # how often the GPUs and stop requests are checked
)
EXIT = dict(done=0, usage=2, locked=3, low_memory=4, handover=5,
            interrupted=6, failed=7)
PIPE_MEMORY_STOP = 75   # pipeline exit code: stopped for lack of memory

STOP_REASONS = {
    'low_memory': 'a GPU has less than {g} GB free (another user needs the '
                  'memory)'.format(g=DIRECT['stop_free_gb']),
    'handover': 'your sbatch job has started and takes over from here',
    'interrupted': 'stopped by you (Ctrl+C or kill)',
}


def is_direct():
    return os.environ.get('BTP_RUNNER') == 'direct'


def runner_dir(smoke):
    return osp.join(OUTPUTS_DIR, '_runner_smoke' if smoke else '_runner')


def gpu_ids():
    v = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    return [g.strip() for g in v.split(',') if g.strip()]


def gpu_free_mb(ids):
    """{gpu index: free MiB} for the given nvidia-smi indices, or None."""
    try:
        r = subprocess.run(
            ['nvidia-smi', '-i', ','.join(ids),
             '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if r.returncode != 0:
        return None
    out = {}
    for line in r.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out if len(out) == len(ids) else None


def need_gb(smoke):
    """Least memory cap a step may get."""
    return DIRECT['smoke_cap_gb'] if smoke else DIRECT['min_cap_gb']


def required_free_gb(smoke):
    """Free memory a GPU needs before a step starts."""
    return need_gb(smoke) + DIRECT['stop_free_gb'] + DIRECT['margin_gb']


def mem_cap_gb(ids, smoke):
    """Memory cap for the next step (used by the pipeline in a direct run):
    (least free memory of the two GPUs) - 10 GB stop margin - 3 GB context
    margin, at most max_cap_gb (smoke: 16). Returns (cap or None, free)."""
    free = gpu_free_mb(ids)
    if free is None:
        return None, None
    fmin = min(free.values()) / 1024
    top = DIRECT['smoke_cap_gb'] if smoke else DIRECT['max_cap_gb']
    cap = min(top, fmin - DIRECT['stop_free_gb'] - DIRECT['margin_gb'])
    return cap, free


def fmt_free(free):
    return ', '.join(f'GPU {i}: {m / 1024:.0f} GB free'
                     for i, m in sorted(free.items()))


def slurm_job_state(job_id):
    try:
        r = subprocess.run(['squeue', '-h', '-j', str(job_id), '-o', '%T'],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip()
    except Exception:
        return ''


def my_queued_jobs():
    try:
        r = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', ''),
                            '-o', '%i %j %T'],
                           capture_output=True, text=True, timeout=30)
        return [l for l in r.stdout.splitlines() if 'yoloaitod' in l]
    except Exception:
        return []


# ---------------------------------------------------------------- output
class Out:
    """Everything goes to the log file; the terminal copy may fail (closed
    ssh session) without stopping the run."""

    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)
        self.lock = threading.Lock()

    def write(self, text):
        with self.lock:
            self.f.write(text)
            try:
                sys.stdout.write(text)
                sys.stdout.flush()
            except Exception:
                pass

    def msg(self, text):
        self.write(f'[{now()}] [DIRECT] {text}\n')


def pump(stream, out):
    for line in iter(stream.readline, ''):
        out.write(line)
    stream.close()


# ---------------------------------------------------------------- runner
class Runner:
    def __init__(self, a, out):
        self.a, self.out = a, out
        self.smoke = a.smoke
        self.rdir = runner_dir(a.smoke)
        self.ids = gpu_ids()
        self.signal_seen = None
        self.lock_fd = None
        self.proc = None

    # ---- checks before starting
    def check_gpus(self):
        if len(self.ids) != 2 or len(set(self.ids)) != 2:
            self.out.msg('A direct run uses exactly 2 GPUs (like the sbatch '
                         'job). Set them first, e.g.:  export '
                         'CUDA_VISIBLE_DEVICES=0,3   (see bash '
                         'run/gpu_free.sh). Now: CUDA_VISIBLE_DEVICES='
                         + os.environ.get('CUDA_VISIBLE_DEVICES', ''))
            return False
        if not all(i.isdigit() for i in self.ids):
            self.out.msg('CUDA_VISIBLE_DEVICES must be GPU numbers as shown '
                         'by nvidia-smi, e.g. 0,3')
            return False
        free = gpu_free_mb(self.ids)
        if free is None:
            self.out.msg('nvidia-smi could not read GPUs '
                         + ','.join(self.ids))
            return False
        need = required_free_gb(self.smoke)
        low = [i for i, m in free.items() if m / 1024 < need]
        self.out.msg(f'GPUs {",".join(self.ids)}: {fmt_free(free)} '
                     f'(needed: {need} GB free on each)')
        if low:
            self.out.msg(f'NOT STARTED: GPU {", ".join(low)} has less than '
                         f'{need} GB free. Choose other GPUs (bash '
                         'run/gpu_free.sh) or try again later.')
            return False
        return True

    def take_lock(self):
        os.makedirs(self.rdir, exist_ok=True)
        stop = osp.join(self.rdir, 'STOP_DIRECT')
        if osp.isfile(stop):
            txt = open(stop).read().strip()
            m = re.search(r'slurm job (\d+)', txt)
            st = slurm_job_state(m.group(1)) if m else ''
            if st in ('RUNNING', 'CONFIGURING', 'COMPLETING'):
                self.out.msg(f'NOT STARTED: {txt} is running and is taking '
                             'over this project.')
                return False
            os.replace(stop, stop + '.stale_' + time.strftime('%Y%m%d_%H%M%S'))
        fd = os.open(osp.join(self.rdir, 'runner.lock'),
                     os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            cur = osp.join(self.rdir, 'current.txt')
            who = open(cur).read().strip() if osp.isfile(cur) else '?'
            self.out.msg('NOT STARTED: another run is working on this '
                         f'project now ({who}). Only one run at a time.')
            return False
        self.lock_fd = fd
        return True

    def note(self, text):
        with open(osp.join(self.rdir, 'history.log'), 'a') as f:
            f.write(f'{now()} direct run (pid {os.getpid()}, GPUs '
                    f'{",".join(self.ids)}): {text}\n')

    def write_current(self, exp):
        pp = self.proc.pid if self.proc else ''
        tmp = osp.join(self.rdir, 'current.txt.tmp')
        with open(tmp, 'w') as f:
            f.write(f'direct run pid {os.getpid()} (pipeline pid {pp}) on '
                    f'GPUs {",".join(self.ids)}, experiment {exp}, since '
                    f'{now()}\n')
        os.replace(tmp, osp.join(self.rdir, 'current.txt'))
        tmp = osp.join(self.rdir, 'direct.pids.tmp')
        with open(tmp, 'w') as f:
            f.write(f'{os.getpid()} {pp}\n')
        os.replace(tmp, osp.join(self.rdir, 'direct.pids'))

    # ---- signals
    def on_signal(self, signum, frame):
        self.signal_seen = signum

    # ---- watching a running pipeline
    def watch(self):
        """Wait for the pipeline; return a stop reason, or None when the
        pipeline ended by itself."""
        stop = osp.join(self.rdir, 'STOP_DIRECT')
        sim = osp.join(self.rdir, 'SIMULATE_LOW_MEMORY')
        while True:
            try:
                self.proc.wait(timeout=DIRECT['poll_s'])
                return None
            except subprocess.TimeoutExpired:
                pass
            if self.signal_seen is not None:
                return 'interrupted'
            if osp.isfile(stop):
                return 'handover'
            if self.smoke and osp.isfile(sim):
                self.out.msg('[SMOKE] simulated low GPU memory')
                return 'low_memory'
            free = gpu_free_mb(self.ids)
            if free is not None and min(free.values()) < \
                    DIRECT['stop_free_gb'] * 1024:
                self.out.msg('low GPU memory: ' + fmt_free(free))
                return 'low_memory'

    def stop_pipeline(self):
        """Stop the pipeline and its training processes; wait until they
        are gone (GPU memory released)."""
        p = self.proc
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=180)
        except subprocess.TimeoutExpired:
            self.out.msg('pipeline did not stop within 3 min -> killing it')
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        self.kill_leftover_children()

    def child_group(self):
        """Process group of the pipeline's current training/eval process
        (written by the pipeline, blanked when that process has ended)."""
        f = osp.join(self.rdir, 'child.pgid')
        try:
            pg = int(open(f).read().strip())
        except Exception:
            return None
        try:
            os.killpg(pg, 0)
        except (ProcessLookupError, PermissionError):
            return None
        return pg

    def kill_leftover_children(self):
        pg = self.child_group()
        if pg is None:
            return
        try:
            os.killpg(pg, signal.SIGTERM)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < 60:
            time.sleep(1)
            if self.child_group() is None:
                return
        self.out.msg(f'processes of group {pg} still alive after 60 s -> '
                     'killing them')
        try:
            os.killpg(pg, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(3)

    # ---- main
    def run(self, experiments):
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, self.on_signal)
        # a closed terminal (ssh without screen) must not stop the run
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        if not self.check_gpus():
            return EXIT['usage']
        if not self.take_lock():
            return EXIT['locked']
        pg = self.child_group()
        if pg is not None:
            self.out.msg(f'NOT STARTED: processes of an earlier run are still '
                         f'alive (process group {pg}). Stop them first:  '
                         f'kill -TERM -{pg}')
            return EXIT['locked']
        if not self.smoke and not my_queued_jobs():
            self.out.msg('NOTE: no yoloaitod sbatch job is in the queue. The '
                         'direct run only bridges the queue wait; submit the '
                         'job too (bash run/submit.sh aitod_ablations).')
        self.note('start, experiments ' + ' '.join(experiments))
        self.out.msg(f'START  experiments (in order): {" ".join(experiments)}'
                     f'  GPUs {",".join(self.ids)}')
        self.out.msg(f'Stops when a GPU has < {DIRECT["stop_free_gb"]} GB '
                     'free, when the sbatch job starts, or on Ctrl+C.')
        env = dict(os.environ)
        env.update(BTP_RUNNER='direct',
                   BTP_RUNNER_DESC=f'direct run on GPUs {",".join(self.ids)}',
                   BTP_CHILD_PGID_FILE=osp.join(self.rdir, 'child.pgid'),
                   PYTHONUNBUFFERED='1')
        for exp in experiments:
            if self.signal_seen is not None:
                return self.finish('interrupted', exp)
            cmd = [sys.executable, '-m', 'aitod.pipeline', '--experiment',
                   exp]
            if self.smoke:
                cmd += ['--smoke', '--run-name', self.a.run_name]
            self.out.msg(f'EXPERIMENT {exp} starts')
            self.proc = subprocess.Popen(
                cmd, cwd=REPO_DIR, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
                start_new_session=True, pass_fds=(self.lock_fd,))
            reader = threading.Thread(target=pump,
                                      args=(self.proc.stdout, self.out),
                                      daemon=True)
            reader.start()
            self.write_current(exp)
            reason = self.watch()
            if reason:
                self.out.msg(f'STOPPING: {STOP_REASONS[reason]}')
                self.stop_pipeline()
                reader.join(timeout=10)
                return self.finish(reason, exp)
            reader.join(timeout=10)
            self.kill_leftover_children()
            rc = self.proc.returncode
            if rc == 0:
                self.out.msg(f'EXPERIMENT {exp} FINISHED')
                self.note(f'experiment {exp} finished')
                continue
            if rc == PIPE_MEMORY_STOP:
                return self.finish('low_memory', exp)
            self.out.msg(f'EXPERIMENT {exp} FAILED (pipeline exit code {rc})')
            return self.finish('failed', exp)
        self.out.msg('ALL EXPERIMENTS OF THIS DIRECT RUN ARE FINISHED.')
        self.note('all finished')
        return EXIT['done']

    def finish(self, reason, exp):
        self.note(f'stopped in {exp}: {reason}')
        free = gpu_free_mb(self.ids)
        if free:
            self.out.msg('GPU memory now: ' + fmt_free(free))
        if reason == 'failed':
            self.out.msg(f'STOPPED: experiment {exp} failed. Send the log '
                         f'(outputs/{exp}/state/LAST_FAILURE.txt names the '
                         'step log). Finished steps are kept.')
        elif reason == 'handover':
            self.out.msg('STOPPED: the sbatch job has started and continues '
                         'from here. Nothing to do.')
        else:
            why = STOP_REASONS.get(reason, reason)
            if reason == 'low_memory':
                why = ('not enough free GPU memory (a GPU fell below '
                       f'{DIRECT["stop_free_gb"]} GB free, or a step ran out '
                       'of memory)')
            self.out.msg(f'STOPPED: {why}. Finished steps and epochs are '
                         'saved (only the epoch in progress is lost). To '
                         'continue, choose free GPUs and run the same command '
                         'again.')
        return EXIT[reason]


def main():
    ap = argparse.ArgumentParser(
        description='direct run on 2 chosen GPUs while the sbatch job waits')
    ap.add_argument('names', nargs='+',
                    help='experiments or groups (as for run/submit.sh)')
    ap.add_argument('--smoke', action='store_true',
                    help='smoke test of the direct run (tiny data)')
    ap.add_argument('--run-name', default='smoke_direct',
                    help='smoke only: output folder name')
    ap.add_argument('--log', default=None, help='log file')
    a = ap.parse_args()
    exps = expand_experiments(a.names)
    for e in exps:
        get_experiment(e)
    if a.smoke and len(exps) != 1:
        raise SystemExit('--smoke takes one experiment')
    log_path = a.log or osp.join(
        osp.dirname(OUTPUTS_DIR), 'logs',
        'direct_' + time.strftime('%Y%m%d_%H%M%S') + '.log')
    os.makedirs(osp.dirname(log_path), exist_ok=True)
    out = Out(log_path)
    out.msg(f'log file: {log_path}')
    return Runner(a, out).run(exps)


if __name__ == '__main__':
    sys.exit(main())
