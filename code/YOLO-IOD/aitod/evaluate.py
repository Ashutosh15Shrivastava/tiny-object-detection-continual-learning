"""Evaluate a trained checkpoint with the AI-TOD protocol and save metrics.

Uses the training config's test set (val_part{t}.json = all classes seen so
far) and the EMA weights stored in the checkpoint, exactly like the
validation done during training.

BTPYOLOAITOD: --test-ann / --test-img-dir evaluate on another annotation
file with the same pipeline and metric (AI-TOD trainval -> test protocol:
the config's validation set is the held-out slice, the final numbers come
from the test set).
"""
import argparse
import os
import os.path as osp

from mmengine.config import Config
from mmengine.dist import is_main_process
from mmengine.runner import Runner

from aitod.common import apply_gpu_mem_cap, atomic_write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--launcher', default='pytorch')
    ap.add_argument('--test-ann', default=None)
    ap.add_argument('--test-img-dir', default=None)
    ap.add_argument('--local-rank', '--local_rank', type=int, default=0)
    a = ap.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(a.local_rank)
    apply_gpu_mem_cap()
    cfg = Config.fromfile(a.config)
    cfg.launcher = a.launcher
    cfg.work_dir = a.work_dir
    cfg.load_from = a.checkpoint
    cfg.resume = False
    if a.test_ann:
        ds = cfg.test_dataloader.dataset
        inner = ds.dataset if 'dataset' in ds else ds
        inner.ann_file = a.test_ann
        if a.test_img_dir:
            d = a.test_img_dir
            inner.data_prefix = dict(img=d if d.endswith('/') else d + '/')
        cfg.test_evaluator.ann_file = a.test_ann
    runner = Runner.from_cfg(cfg)
    metrics = runner.test()
    if is_main_process():
        atomic_write_json({'config': osp.abspath(a.config),
                           'checkpoint': osp.abspath(a.checkpoint),
                           'val_ann': cfg.test_evaluator.ann_file,
                           'classes': list(cfg.classes),
                           'metrics': {k: float(v) for k, v in
                                       metrics.items()}},
                          a.out, indent=1)
        print(f'[AITOD] metrics written to {a.out}', flush=True)


if __name__ == '__main__':
    main()
