# Added for BTPYOLOAITOD: improvement A1 (stage_warmup).
"""Warm-up that fits the length of the stage.

mmyolo's YOLOv5ParamSchedulerHook warms the learning rate up linearly over
    W_v1 = max(warmup_epochs x iterations_per_epoch, warmup_mim_iter)
loader iterations (v1: max(3 epochs, 2000 iterations)). A short incremental
stage (60-800 iterations in total on AI-TOD) therefore never leaves the
warm-up and trains at 1-11 % of the set learning rate.

This hook uses
    W = min(W_v1, round(warmup_ratio x max_epochs x iterations_per_epoch))
(at least 1 iteration), i.e. at most `warmup_ratio` of the whole stage.
With warmup_ratio = 0.15 = 3/20 (the 3 warm-up epochs of the YOLOv5
schedule over 20 epochs) every stage with more than ~667 iterations per
epoch keeps exactly the v1 warm-up; only shorter stages, which the
2000-iteration minimum stretched, are changed. The iteration count is
taken from the real data loader of this run, so it follows the real number
of images, the number of GPUs and an automatic batch-size change after an
out-of-memory error. Everything else (linear decay, bias warm-up, momentum)
is the parent hook unchanged.
"""
from mmengine.logging import print_log
from mmyolo.engine.hooks import YOLOv5ParamSchedulerHook
from mmyolo.registry import HOOKS


@HOOKS.register_module()
class StageWarmupParamSchedulerHook(YOLOv5ParamSchedulerHook):

    def __init__(self, warmup_ratio: float = 0.15, **kwargs):
        super().__init__(**kwargs)
        assert 0 < warmup_ratio <= 1
        self.warmup_ratio = warmup_ratio
        self._v1_warmup_epochs = self.warmup_epochs
        self._v1_warmup_min_iter = self.warmup_mim_iter

    def before_train(self, runner) -> None:
        super().before_train(runner)
        per_epoch = len(runner.train_dataloader)
        max_epochs = runner.train_loop.max_epochs
        v1 = max(round(self._v1_warmup_epochs * per_epoch),
                 self._v1_warmup_min_iter)
        cap = max(1, round(self.warmup_ratio * max_epochs * per_epoch))
        total = min(v1, cap)
        # the parent computes max(warmup_epochs * per_epoch, warmup_mim_iter)
        self.warmup_epochs = 0
        self.warmup_mim_iter = total
        print_log(f'[A1 stage_warmup] {per_epoch} iterations/epoch x '
                  f'{max_epochs} epochs: warm-up {total} iterations '
                  f'(v1 would use {v1}; cap = {self.warmup_ratio:.0%} of the '
                  f'stage)', logger='current')
