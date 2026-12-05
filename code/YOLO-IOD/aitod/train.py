"""Resumable training entry point (replaces tools/train_gps.py / train.py).

Behaviour is identical to the original YOLO-IOD training except that a run
that was stopped (2-day limit, crash, out-of-memory) can continue from its
last saved epoch.

Original IKS flow (GPSRunner.train):
  1. load `load_from` weights
  2. one importance-estimation epoch (run_cal_grad) -> kernel masks
  3. reload `load_from` weights, then the normal 20-epoch training in which
     only the selected kernels are allowed to change.
Resumable flow used here:
  * fresh start: exactly the steps above; after step 2 the kernel masks are
    saved to <work_dir>/iks_state.pth (and the importance-estimation epoch no
    longer writes a checkpoint, so it can never be mistaken for epoch 1).
  * resume: load `load_from` (gives the frozen "original" weights that IKS
    restores for unselected kernels), load the saved masks, then resume the
    model / optimizer / EMA / epoch counter from the last checkpoint. The
    importance epoch is NOT repeated, so the masks stay the same.
Joint training (no IKS) uses the standard mmengine runner with auto-resume.

BTPYOLOAITOD additions (no effect on training results):
  * checkpoints are written atomically (temporary file + rename), so a job
    stopped while saving never leaves a truncated checkpoint behind;
  * kernels of NEW layers (A5 P2 head, config full_train_patterns) that got
    no valid gradient in the importance pass are made trainable instead of
    frozen (they have no pre-trained values to keep);
  * the IKS ratio actually used (B2 adaptive_iks) is stored in iks_state.pth.
"""
import argparse
import os
import os.path as osp
import sys

import torch
from mmengine.config import Config
from mmengine.dist import barrier, is_main_process
from mmengine.hooks import CheckpointHook
from mmengine.logging import print_log
from mmengine.runner import Runner
from mmengine.runner.checkpoint import find_latest_checkpoint
from mmyolo.utils import is_metainfo_lower

from yolo_world.engine.runner import GPSRunner

from aitod.common import apply_gpu_mem_cap

IKS_STATE = 'iks_state.pth'


def use_atomic_checkpoint_saving():
    """mmengine writes checkpoints straight into the final file. Save to
    <file>.tmp first and rename (atomic on the same file system)."""
    import mmengine.runner.checkpoint as ck
    import mmengine.runner.runner as mm_runner
    import yolo_world.engine.runner.runner as yw_runner
    orig = ck.save_checkpoint
    if getattr(orig, '_aitod_atomic', False):
        return

    def atomic_save_checkpoint(checkpoint, filename, *args, **kwargs):
        if isinstance(filename, str) and '://' not in filename:
            tmp = filename + '.tmp'
            orig(checkpoint, tmp, *args, **kwargs)
            os.replace(tmp, filename)
        else:
            orig(checkpoint, filename, *args, **kwargs)
    atomic_save_checkpoint._aitod_atomic = True
    ck.save_checkpoint = atomic_save_checkpoint
    mm_runner.save_checkpoint = atomic_save_checkpoint
    yw_runner.save_checkpoint = atomic_save_checkpoint


class _ModulePrefixView:
    """named_parameters() of a bare model with the 'module.' prefix that
    the parameters get inside DDP, so _freeze_all_linear's name rules
    ('module.backbone.text_model', 'module.backbone.image_model.stem')
    match exactly as they do after wrapping."""

    def __init__(self, model):
        self._m = model

    def named_parameters(self):
        for name, p in self._m.named_parameters():
            yield 'module.' + name, p


def arm_hang_dump(loop):
    """Smoke test only (AITOD_HANG_DUMP_S set): if one iteration takes longer
    than AITOD_HANG_DUMP_S seconds, print the Python stack of this rank."""
    sec = os.environ.get('AITOD_HANG_DUMP_S')
    if not sec or getattr(loop, '_aitod_hang_armed', False):
        return
    import faulthandler
    sec = int(sec)

    def wrap(fn):
        def inner(*a, **k):
            faulthandler.dump_traceback_later(sec, repeat=True,
                                              file=sys.stderr)
            return fn(*a, **k)
        return inner
    loop.run_iter = wrap(loop.run_iter)
    loop.run_cal_grad_iter = wrap(loop.run_cal_grad_iter)
    loop._aitod_hang_armed = True
    faulthandler.dump_traceback_later(sec, repeat=True, file=sys.stderr)
    print_log(f'[AITOD] smoke diagnostics: stack dump if an iteration takes '
              f'> {sec} s', logger='current')


def disarm_hang_dump():
    if os.environ.get('AITOD_HANG_DUMP_S'):
        import faulthandler
        faulthandler.cancel_dump_traceback_later()


class ResumableGPSRunner(GPSRunner):
    """GPSRunner whose train() can resume after an interruption."""

    def wrap_model(self, model_wrapper_cfg, model):
        """Speed change of 1 Dec 2026: apply the IKS freezing rules of
        EpochBasedTrainGPSLoop (_freeze_all_linear: stem, guide_fc,
        cls_contrasts, every 1-D tensor) BEFORE DDP is built, instead of
        only when the loop is built (after DDP). DDP then knows from the
        start which parameters get gradients, so it can run with
        find_unused_parameters=False. The same parameters are frozen
        (the loop applies the rules again, a no-op), the optimizer is built
        after both, and the gradients are the same."""
        from mmengine.model import is_model_wrapper
        from yolo_world.engine.runner.gps_loops import _freeze_all_linear
        if not is_model_wrapper(model):
            _freeze_all_linear(_ModulePrefixView(model))
        return super().wrap_model(model_wrapper_cfg, model)

    def _checkpoint_hooks(self):
        return [h for h in self.hooks if isinstance(h, CheckpointHook)]

    def train(self):
        from mmengine.model import is_model_wrapper
        ori_model = self.model.module if is_model_wrapper(self.model) \
            else self.model
        assert hasattr(ori_model, 'train_step')
        if self._train_loop is None:
            raise RuntimeError('train_loop is None')

        # ---- identical preparation to GPSRunner.train -------------------
        self._train_loop = self.build_train_loop(self._train_loop)
        self.optim_wrapper = self.build_optim_wrapper(self.optim_wrapper)
        self.scale_lr(self.optim_wrapper, self.auto_scale_lr)
        if self.param_schedulers is not None:
            self.param_schedulers = self.build_param_scheduler(
                self.param_schedulers)
        if self._val_loop is not None:
            self._val_loop = self.build_val_loop(self._val_loop)
        self.call_hook('before_run')
        self._init_model_weights()

        loop = self.train_loop
        state_path = osp.join(self.work_dir, IKS_STATE)
        resume_ckpt = find_latest_checkpoint(self.work_dir) \
            if self._resume else None

        if resume_ckpt is not None and osp.isfile(state_path):
            # ---------------- resume path -------------------------------
            print_log(f'[AITOD-RESUME] resuming from {resume_ckpt} '
                      f'(IKS masks from {state_path})', logger='current')
            saved_resume = self._resume
            self._resume = False          # plain load, like a fresh start
            self.load_checkpoint(self._load_from)
            self._resume = saved_resume
            loop.init_ori_model()         # original weights for IKS restore
            state = torch.load(state_path, map_location='cpu')
            device = next(self.model.parameters()).device
            loop.grad_mask = {k: v.to(device=device, dtype=torch.float32)
                              for k, v in state['masks'].items()}
            self.resume(resume_ckpt)      # model, optimizer, EMA, epoch
            self._has_loaded = True
            self.optim_wrapper.initialize_count_status(
                self.model, loop.iter, loop.max_iters)
            print_log(f'[AITOD-RESUME] continuing at epoch {loop.epoch} / '
                      f'{loop.max_epochs}', logger='current')
        else:
            # ---------------- fresh path (original behaviour) -----------
            self._resume = False
            self.load_or_resume()
            self.optim_wrapper.initialize_count_status(
                self.model, loop.iter, loop.max_iters)
            self._maybe_compile('train_step')
            hooks = self._checkpoint_hooks()
            saved = [(h.interval, h.save_last) for h in hooks]
            for h in hooks:               # no checkpoint in importance epoch
                h.interval, h.save_last = 10 ** 9, False
            print_log('[AITOD] importance estimation epoch (IKS)',
                      logger='current')
            arm_hang_dump(loop)
            loop.run_cal_grad()
            for h, (iv, sl) in zip(hooks, saved):
                h.interval, h.save_last = iv, sl
            # The importance pass ignores inf/nan gradients (normal in the
            # first mixed-precision iterations). A kernel that never got a
            # valid gradient has no mask, and the original run_iter() would
            # crash with a KeyError. Such kernels have no measured importance
            # -> "not selected" (mask 0): they keep their initial weights,
            # exactly like every other unselected kernel in IKS.
            missing = []
            import re
            new_layer = getattr(loop, 'full_train_patterns', [])
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.dim() > 2 and \
                        name not in loop.grad_mask:
                    fill = torch.ones_like if any(
                        re.search(pt, name) for pt in new_layer) \
                        else torch.zeros_like
                    loop.grad_mask[name] = fill(param, dtype=torch.float32)
                    missing.append(name)
            print_log(f'[AITOD] IKS: {len(missing)} kernels had no valid '
                      f'gradient in the importance pass -> kept frozen'
                      + (f' (e.g. {missing[:3]})' if missing else ''),
                      logger='current')
            if is_main_process():
                masks = {k: (v > 0.5).to(torch.uint8).cpu()
                         for k, v in loop.grad_mask.items()}
                tmp = state_path + '.tmp'
                torch.save({'masks': masks,
                            'gps_ratio_used': float(loop.gps_ratio)}, tmp)
                os.replace(tmp, state_path)
                print_log(f'[AITOD] IKS masks saved to {state_path}',
                          logger='current')
            barrier()
            # Audit fix C1 (29 Nov 2026, Google Cloud copies): each GPU
            # computed its own masks from its own (partly unsynchronised)
            # gradients, so with gradient accumulation the masks could
            # differ between GPUs and the two model copies drifted apart.
            # Every GPU now uses GPU 0's saved masks (as the resume path
            # already did), so all GPUs update exactly the same kernels.
            state = torch.load(state_path, map_location='cpu')
            device = next(self.model.parameters()).device
            loop.grad_mask = {k: v.to(device=device, dtype=torch.float32)
                              for k, v in state['masks'].items()}
            n_sel = int(sum(float(v.sum()) for v in loop.grad_mask.values()))
            print(f'[AITOD] IKS masks loaded from {state_path} on rank '
                  f'{int(os.environ.get("RANK", 0))}: {n_sel} selected '
                  f'kernel weights (identical on every GPU)', flush=True)
            self.load_checkpoint(self._load_from)
            self._has_loaded = True
            # The importance pass also advanced the optimizer's iteration
            # counter (used for gradient accumulation). Left as is, the
            # counter passes max_iters one epoch early and mmengine stops
            # with "loss_factor should be larger than zero" at the start of
            # the last epoch (the released code hides this with
            # accumulation 1). Restart the counter at the real iteration 0
            # and drop gradients left over from the importance pass.
            self.optim_wrapper.zero_grad()
            self.optim_wrapper.initialize_count_status(
                self.model, loop.iter, loop.max_iters)
            print_log(f'[AITOD] optimizer counter reset after IKS: iter '
                      f'{loop.iter} / {loop.max_iters}', logger='current')

        arm_hang_dump(loop)
        model = loop.run()
        disarm_hang_dump()
        self.call_hook('after_run')
        return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('--work-dir', required=True)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--resume', action='store_true',
                   help='continue from the last checkpoint in work-dir')
    p.add_argument('--simulate-oom', action='store_true',
                   help='smoke test only: fail with a CUDA OOM error')
    p.add_argument('--launcher', default='pytorch',
                   choices=['none', 'pytorch', 'slurm', 'mpi'])
    p.add_argument('--local-rank', '--local_rank', type=int, default=0)
    a = p.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(a.local_rank)
    return a


def main():
    args = parse_args()
    apply_gpu_mem_cap()
    use_atomic_checkpoint_saving()
    if args.simulate_oom:
        # used by the smoke test to check the automatic OOM retry logic
        raise torch.cuda.OutOfMemoryError(
            'CUDA out of memory. (SIMULATED by the smoke test, not real)')
    cfg = Config.fromfile(args.config)
    # smoke-test diagnostics only (these variables are not set in sbatch):
    # a short timeout for communication between the GPUs (a hang becomes an
    # error) and stack traces of all ranks if one iteration hangs
    if os.environ.get('AITOD_DIST_TIMEOUT_S'):
        import datetime
        import torch.distributed as tdist
        _orig_init = tdist.init_process_group
        _timeout = datetime.timedelta(
            seconds=int(os.environ['AITOD_DIST_TIMEOUT_S']))

        def _init_with_timeout(*a, **k):
            k['timeout'] = _timeout
            return _orig_init(*a, **k)
        tdist.init_process_group = _init_with_timeout
    cfg.launcher = args.launcher
    cfg.work_dir = args.work_dir
    if args.amp:
        if cfg.optim_wrapper.get('type', 'OptimWrapper') != 'AmpOptimWrapper':
            assert cfg.optim_wrapper.get('type', 'OptimWrapper') == \
                'OptimWrapper'
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'
    is_metainfo_lower(cfg)
    gps = cfg.train_cfg.get('type', '') == 'EpochBasedTrainGPSLoop'
    if gps:
        cfg.resume = bool(args.resume)   # keep load_from (needed by IKS)
        runner = ResumableGPSRunner.from_cfg(cfg)
    else:
        if args.resume:
            cfg.resume = True
            cfg.load_from = None          # mmengine auto-resume
            # (mmengine then logs "resumed epoch: <n>, iter: <i>")
            print_log('[AITOD-RESUME] standard loop: mmengine resumes from '
                      'the last checkpoint of the work dir', logger='current')
        runner = Runner.from_cfg(cfg)
    runner.train()
    print_log('[AITOD] training finished normally', logger='current')


if __name__ == '__main__':
    sys.exit(main())
