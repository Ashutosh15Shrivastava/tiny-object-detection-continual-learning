# Copyright (c) OpenMMLab. All rights reserved.
import bisect
import copy
import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from mmengine.logging import print_log
from mmengine.registry import LOOPS
from mmengine.runner.base_loop import BaseLoop
from torch.utils.data import DataLoader

from .utils import calc_dynamic_intervals
from . import iks_adaptive  # BTPYOLOAITOD (B2)
import re as _re


def _freeze_all_linear(model):
    """Freeze the model."""
    for name, param in model.named_parameters():
        if 'module.backbone.text_model' in name:
            continue
        if 'module.backbone.image_model.stem' in name:
            param.requires_grad = False
        elif 'attn_block.guide_fc' in name:
            param.requires_grad = False
        elif 'cls_contrasts' in name:
            param.requires_grad = False
        elif len(param.shape) <= 1:
            param.requires_grad = False

@LOOPS.register_module()
class EpochBasedTrainGPSLoop(BaseLoop):
    """Loop for epoch-based training.

    Args:
        runner (Runner): A reference of runner.
        dataloader (Dataloader or dict): A dataloader object or a dict to
            build a dataloader.
        max_epochs (int): Total training epochs.
        val_begin (int): The epoch that begins validating.
            Defaults to 1.
        val_interval (int): Validation interval. Defaults to 1.
        dynamic_intervals (List[Tuple[int, int]], optional): The
            first element in the tuple is a milestone and the second
            element is a interval. The interval is used after the
            corresponding milestone. Defaults to None.
    """

    def __init__(
            self,
            runner,
            dataloader: Union[DataLoader, Dict],
            max_epochs: int,
            gps_ratio: float,
            up_ratio: float,
            val_begin: int = 1,
            val_interval: int = 1,
            importance_save_path=None,
            dynamic_intervals: Optional[List[Tuple[int, int]]] = None,
            adaptive_iks: Optional[dict] = None,
            full_train_patterns: Optional[List[str]] = None) -> None:
        super().__init__(runner, dataloader)
        self._max_epochs = int(max_epochs)
        assert self._max_epochs == max_epochs, \
            f'`max_epochs` should be a integer number, but get {max_epochs}.'
        self._max_iters = self._max_epochs * len(self.dataloader)
        self._epoch = 0
        self._iter = 0
        self.val_begin = val_begin
        self.val_interval = val_interval
        # This attribute will be updated by `EarlyStoppingHook`
        # when it is enabled.
        self.stop_training = False
        if hasattr(self.dataloader.dataset, 'metainfo'):
            self.runner.visualizer.dataset_meta = \
                self.dataloader.dataset.metainfo
        else:
            print_log(
                f'Dataset {self.dataloader.dataset.__class__.__name__} has no '
                'metainfo. ``dataset_meta`` in visualizer will be '
                'None.',
                logger='current',
                level=logging.WARNING)

        self.dynamic_milestones, self.dynamic_intervals = \
            calc_dynamic_intervals(
                self.val_interval, dynamic_intervals)

        self.grad_accum_map = {}
        self.grad_mask = {}
        self.gps_ratio = gps_ratio
        self.up_ratio = up_ratio

        _freeze_all_linear(self.runner.model)

        self.ori_model = None
        self._restore_cache = None   # run_iter(): built on first use

        self.importance_save_path = importance_save_path
        # BTPYOLOAITOD: B2 (adaptive IKS ratio) and A5 (new P2 layers fully
        # trainable in the stage that creates them). None = original IKS.
        self.adaptive_iks = adaptive_iks
        self.full_train_patterns = list(full_train_patterns or [])
        self.paper_gps_ratio = gps_ratio

    def init_ori_model(self):
        # Speed/memory change of 1 Dec 2026: run_iter() reads ori_model only
        # for trainable kernels (requires_grad and dim > 2). Keep exact
        # copies of just those tensors instead of deep-copying the whole
        # model (teachers, CLIP text models, buffers): same values, less
        # GPU memory.
        self.ori_model = {
            name: param.detach().clone()
            for name, param in self.runner.model.named_parameters()
            if param.requires_grad and len(param.shape) > 2}
        self._restore_cache = None


    @property
    def max_epochs(self):
        """int: Total epochs to train model."""
        return self._max_epochs

    @property
    def max_iters(self):
        """int: Total iterations to train model."""
        return self._max_iters

    @property
    def epoch(self):
        """int: Current epoch."""
        return self._epoch

    @property
    def iter(self):
        """int: Current iteration."""
        return self._iter

    def run_cal_grad(self) -> torch.nn.Module:
        """Launch training."""
        self.runner.call_hook('before_train')
        self.run_cal_grad_epoch()
        # self.runner.val_loop.run()
        self.runner.call_hook('after_train')
        self._iter = 0
        return self.runner.model

    def run(self) -> torch.nn.Module:
        """Launch training."""
        self.runner.call_hook('before_train')

        if self.ori_model is None:
            self.init_ori_model()

        while self._epoch < self._max_epochs and not self.stop_training:
            self.run_epoch()

            self._decide_current_val_interval()
            if (self.runner.val_loop is not None
                    and self._epoch >= self.val_begin
                    and (self._epoch % self.val_interval == 0
                         or self._epoch == self._max_epochs)):
                self.runner.val_loop.run()

        self.runner.call_hook('after_train')
        return self.runner.model

    def run_epoch(self) -> None:
        """Iterate one epoch."""
        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()
        for idx, data_batch in enumerate(self.dataloader):
            self.run_iter(idx, data_batch)

        self.runner.call_hook('after_train_epoch')
        self._epoch += 1

    def run_cal_grad_epoch(self) -> None:
        """Iterate one epoch."""
        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()
        for idx, data_batch in enumerate(self.dataloader):
            self.run_cal_grad_iter(idx, data_batch)
        grad_accum_weight = self.prune_with_layer_weighting(self.grad_accum_map)
        self.grad_mask = self.prune_by_percentile_gradient_per_cell(self.grad_accum_map, weight_map=grad_accum_weight)
        self.runner.call_hook('after_train_epoch')

    @staticmethod
    def prune_with_layer_weighting(grad_accum_map):
        """
        对每一层的梯度根据其均值进行加权，再调用原始的梯度裁剪函数
        """

        # Step 1: 计算每一层的权重（均值绝对值作为权重指标）
        layer_weights = {}
        for name, param in grad_accum_map.items():
            grad_tensor = param['grad'].data.cpu().numpy()

            if grad_tensor is None or grad_tensor.size == 0:
                continue

            # 若为标量，跳过
            if len(grad_tensor.shape) == 0:
                continue

            # 使用绝对值均值作为层的重要性
            importance = np.mean(np.abs(grad_tensor))
            layer_weights[name] = importance

        # Step 2: 归一化所有层的权重
        total_importance = sum(layer_weights.values()) / len(layer_weights)
        for name in layer_weights:
            layer_weights[name] /= total_importance

        # Step 4: 调用原始裁剪函数进行处理
        return layer_weights

    def _adaptive_gps_ratio(self, grad_accum_map, weight_map):
        """BTPYOLOAITOD B2: K from the importance mass (iks_adaptive.py)."""
        importance = {}
        for name, param in grad_accum_map.items():
            g = param['grad'].data.cpu().numpy()
            if g.ndim == 4:
                importance[name] = iks_adaptive.kernel_importance(g)
        curves = iks_adaptive.coverage_curves(importance)
        cfg = self.adaptive_iks
        K0 = self.paper_gps_ratio
        target = float(cfg['target'])
        K = iks_adaptive.solve_ratio(curves, weight_map, target, K0,
                                     float(cfg.get('lo', 0.5)),
                                     float(cfg.get('hi', 2.0)),
                                     self.up_ratio)
        c0 = iks_adaptive.coverage(curves, weight_map, K0, self.up_ratio)
        c1 = iks_adaptive.coverage(curves, weight_map, K, self.up_ratio)
        print_log(f'[B2 adaptive_iks] paper ratio {K0:.4f} would cover '
                  f'{c0:.4f} of the importance; target {target:.4f} -> '
                  f'ratio {K:.4f} (covers {c1:.4f})', logger='current',
                  level=logging.INFO)
        return K

    def prune_by_percentile_gradient_per_cell(self, grad_accum_map, weight_map=None):
        statistic = {}
        new_masks = {}
        model_importance_save = {}
        if self.adaptive_iks:
            self.gps_ratio = self._adaptive_gps_ratio(grad_accum_map,
                                                      weight_map)

        for name, param in grad_accum_map.items():

            new_mask = None
            grad_tensor = param['grad'].data.cpu().numpy()

            if len(grad_tensor.shape) == 0:
                continue

            ratio = min(weight_map[name] * self.gps_ratio, self.up_ratio)

            # bn and bias
            if len(grad_tensor.shape) == 1:
                # Step 1: 计算每个 bias 元素的重要性（通常使用绝对值）
                importance = np.abs(grad_tensor)  # shape: [n]

                # Step 2: 获取 top 5% 的元素索引
                top_k = int(max(1, ratio * grad_tensor.shape[0]))  # 至少保留一个
                top_indices = np.argsort(importance)[-top_k:]  # 从小到大排序后取最后 top_k 个

                # Step 3: 构造掩码
                new_mask = np.zeros_like(grad_tensor, dtype=np.float32)
                new_mask[top_indices] = 1.0  # 设置被保留的位置为 1

            if len(grad_tensor.shape) == 4:

                # 参数定义
                total_channels = grad_tensor.shape[0] * grad_tensor.shape[1]
                top_n = int(max(1, int(ratio * total_channels)))

                # Step 1: reshape to [kernel_size, c_in, -1]
                grad_tensor_flat = grad_tensor.reshape(grad_tensor.shape[0], grad_tensor.shape[1],
                                                       -1)  # [kernel_size, c_in, K*K]

                # Step 2: compute importance per (kernel, channel) pair
                importance = np.mean(np.abs(grad_tensor_flat), axis=2)  # shape: [kernel_size, c_in]

                model_importance_save[name] = torch.from_numpy(importance).cuda()  # [k, c]

                # Step 3: flatten importance and get top-N indices
                importance_flat = importance.flatten()  # shape: [kernel_size * c_in]
                top_indices = np.argsort(importance_flat)[-top_n:]  # indices of most important kernel-channel pairs

                # Step 4: map back to (kernel, channel) indices
                kernel_indices, channel_indices = np.unravel_index(top_indices, importance.shape)

                # Step 5: initialize mask and set selected positions to 1
                new_mask = np.zeros_like(grad_tensor, dtype=np.float32)
                for k, c in zip(kernel_indices, channel_indices):
                    new_mask[k, c, :, :] = 1.0

            # BTPYOLOAITOD A5: layers that are new in this stage (P2) have
            # no pre-trained values to keep -> every kernel trainable
            if self.full_train_patterns and new_mask is not None and any(
                    _re.search(pt, name) for pt in self.full_train_patterns):
                new_mask = np.ones_like(grad_tensor, dtype=np.float32)

            trainable_param = len(np.nonzero(new_mask)[0])
            total_para = len(new_mask.reshape(-1))
            statistic[name] = [trainable_param, total_para]
            print(name, ": ", trainable_param, "/", total_para, "(", np.round((trainable_param / total_para) * 100, 4),"%)", new_mask.shape)

            new_masks[name] = torch.from_numpy(new_mask).cuda()

        print_log("---------------------------------------------------------------", logger='current', level=logging.INFO)
        print_log(f"base_ratio: {self.gps_ratio}", logger='current', level=logging.INFO)

        trainable_head = 0
        total_head = 0
        for na, [trainable_p, t_p] in statistic.items():
            trainable_head = trainable_head + trainable_p
            total_head = total_head + t_p
        print_log("---------------------------------------------------------------", logger='current', level=logging.INFO)

        print_log("---------------------------------------------------------------", logger='current', level=logging.INFO)
        print_log(f"Trainable parameter / Total (total): {trainable_head} \\/ {total_head} : {np.round(((trainable_head) / (total_head)) * 100, 4)}", logger='current', level=logging.INFO)

        print_log("#######################################################################", logger='current', level=logging.INFO)

        # Second audit, HIGH-1 (29 Nov 2026): only rank 0 writes the file
        # (both ranks used to write the same path at the same time), via a
        # temporary file and an atomic rename.
        import os
        from mmengine.dist import is_main_process
        if self.importance_save_path is not None and is_main_process():
            print_log(f"save importance to {self.importance_save_path}", logger='current', level=logging.INFO)
            _tmp = self.importance_save_path + '.tmp'
            torch.save(model_importance_save, _tmp)
            os.replace(_tmp, self.importance_save_path)

        return new_masks

    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """Iterate one min-batch.

        Args:
            data_batch (Sequence[dict]): Batch of data from dataloader.
        """

        step_kwargs = {}
        zero_kwargs = {}

        self.runner.call_hook(
            'before_train_iter', batch_idx=idx, data_batch=data_batch)
        # Enable gradient accumulation mode and avoid unnecessary gradient
        # synchronization during gradient accumulation process.
        # outputs should be a dict of loss.
        with self.runner.optim_wrapper.optim_context(self):
            data = self.runner.model.module.data_preprocessor(data_batch, training=True)
            losses = self.runner.model._run_forward(data, mode='loss')

        parsed_losses, log_vars = self.runner.model.module.parse_losses(losses)  # type: ignore
        outputs = log_vars

        loss = self.runner.optim_wrapper.scale_loss(parsed_losses)
        self.runner.optim_wrapper.backward(loss)

        if self.runner.optim_wrapper.should_update():
            self.runner.optim_wrapper.step(**step_kwargs)

            # 参数mask赋值: param = param * mask + ori * (1 - mask) for every
            # trainable kernel. Speed change of 1 Dec 2026: ori * (1 - mask)
            # is constant, so it is computed once (same operation, same
            # values: the mask is 0/1), and the update runs as two _foreach
            # calls instead of 3 kernels + 1 temporary per tensor.
            if self._restore_cache is None:
                self._restore_cache = self._build_restore_cache()
            params, masks, ori_rest = self._restore_cache
            if params:
                with torch.no_grad():
                    torch._foreach_mul_(params, masks)
                    torch._foreach_add_(params, ori_rest)

            self.runner.optim_wrapper.zero_grad(**zero_kwargs)

        self.runner.call_hook(
            'after_train_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)
        self._iter += 1

    def _build_restore_cache(self):
        """(params, masks, ori * (1 - mask)) of every trainable kernel, in
        named_parameters() order (the tensors and masks do not change during
        the training; ori_model and grad_mask are final when run() starts)."""
        params, masks, ori_rest = [], [], []
        with torch.no_grad():
            for param_name, param in self.runner.model.named_parameters():
                if not param.requires_grad or len(param.shape) <= 2:
                    continue
                mask_ = self.grad_mask[param_name]
                params.append(param)
                masks.append(mask_)
                ori_rest.append(self.ori_model[param_name] * (1 - mask_))
        return params, masks, ori_rest

    def run_cal_grad_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """Iterate one min-batch.

        Args:
            data_batch (Sequence[dict]): Batch of data from dataloader.
        """
        step_kwargs = {}
        zero_kwargs = {}

        self.runner.call_hook(
            'before_train_iter', batch_idx=idx, data_batch=data_batch)
        # Enable gradient accumulation mode and avoid unnecessary gradient
        # synchronization during gradient accumulation process.
        # outputs should be a dict of loss.
        with self.runner.optim_wrapper.optim_context(self):
            data = self.runner.model.module.data_preprocessor(data_batch, training=True)
            losses = self.runner.model._run_forward(data, mode='loss')

        # for k in losses.keys():
        #     if 'distill' in k:
        #         losses[k] = losses[k] * 0.00001

        parsed_losses, log_vars = self.runner.model.module.parse_losses(losses)  # type: ignore
        outputs = log_vars

        loss = self.runner.optim_wrapper.scale_loss(parsed_losses)
        self.runner.optim_wrapper.backward(loss)

        # === 使用 map 累加梯度 ===
        # Speed change of 1 Dec 2026: the finite test of all gradients is
        # read back from the GPU ONCE per iteration (it was two GPU->CPU
        # syncs per parameter). Same rule: a gradient with any nan/inf is
        # skipped for this iteration; the others are accumulated as before.
        cand = []
        for name, param in self.runner.model.named_parameters():

            if 'contrasts' in name:
                continue
            if 'module.backbone.image_model.stem.conv.weight' in name:
                continue
            if 'module.backbone.text_model.unknown_text_feats' in name:
                continue

            if param.grad is not None:
                cand.append((name, param))
        if cand:
            finite = torch.stack([torch.isfinite(p.grad).all()
                                  for _, p in cand]).tolist()
            for (name, param), ok in zip(cand, finite):
                if not ok:
                    continue
                if name not in self.grad_accum_map:
                    self.grad_accum_map[name] = {'grad': torch.abs(param.grad.detach()), 'param': param}
                else:
                    self.grad_accum_map[name]['grad'] += torch.abs(param.grad.detach())

        if self.runner.optim_wrapper.should_update():
            self.runner.optim_wrapper.step(**step_kwargs)
            self.runner.optim_wrapper.zero_grad(**zero_kwargs)

        # outputs = self.runner.model.train_step(
        #     data_batch, optim_wrapper=self.runner.optim_wrapper)

        self.runner.call_hook(
            'after_train_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)
        self._iter += 1


    def _decide_current_val_interval(self) -> None:
        """Dynamically modify the ``val_interval``."""
        step = bisect.bisect(self.dynamic_milestones, (self.epoch + 1))
        self.val_interval = self.dynamic_intervals[step - 1]