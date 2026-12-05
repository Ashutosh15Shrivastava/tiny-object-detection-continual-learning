# Added for the AI-TOD project (BTPNEWYOLOTEST).
"""Keep the global iteration counter consistent after a resume.

Training is resumed only at epoch boundaries (one checkpoint per epoch), so
the correct global iteration is always  epoch * len(train_dataloader).
Normally the value stored in the checkpoint already equals this, so the hook
changes nothing. It matters only when the per-GPU batch size was reduced
after an out-of-memory error (gradient accumulation keeps the effective batch
the same, but the number of loader iterations per epoch changes). Without
this, the YOLOv5 warm-up schedule, which is driven by the iteration counter,
would be evaluated at the wrong position.
"""
from mmengine.hooks import Hook
from mmengine.logging import print_log
from mmengine.registry import HOOKS


@HOOKS.register_module()
class IterAlignHook(Hook):
    priority = 'VERY_HIGH'

    def before_train(self, runner) -> None:
        loop = runner.train_loop
        expected = loop.epoch * len(loop.dataloader)
        if loop.iter != expected:
            print_log(
                f'[IterAlignHook] iteration counter {loop.iter} -> {expected} '
                f'(epoch {loop.epoch} x {len(loop.dataloader)} iters/epoch)',
                logger='current')
            loop._iter = expected
            runner.optim_wrapper.initialize_count_status(
                runner.model, expected, loop.max_iters)
