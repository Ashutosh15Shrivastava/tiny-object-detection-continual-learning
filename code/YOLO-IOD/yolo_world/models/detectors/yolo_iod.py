# Copyright (c) Tencent Inc. All rights reserved.

import os
from pathlib import Path
from typing import List, Union
from typing import Tuple

import torch
from mmengine.model import revert_sync_batchnorm
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from mmdet.structures import SampleList
from mmdet.utils import (ConfigType, OptConfigType)
from mmengine.config import Config
from mmyolo.models.detectors import YOLODetector
from mmyolo.registry import MODELS
from torch import Tensor
from torchvision.ops import generalized_box_iou  # noqa: F401 (reference)


def _upcast(t: Tensor) -> Tensor:
    # same as torchvision.ops.boxes._upcast (torchvision 0.15.2)
    if t.is_floating_point():
        return t if t.dtype in (torch.float32, torch.float64) else t.float()
    return t if t.dtype in (torch.int32, torch.int64) else t.int()


def aligned_generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """GIoU of the matched pairs (boxes1[i], boxes2[i]), shape (K,).

    Speed change of 1 Dec 2026: equals
    torchvision.ops.generalized_box_iou(boxes1, boxes2).diag() (which builds
    the full K x K matrix and keeps its diagonal) with the same operations
    in the same order on each pair, so the values and gradients are the
    same (checked bit for bit by aitod/check_speedups.py)."""
    b1, b2 = _upcast(boxes1), _upcast(boxes2)
    area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh = _upcast(rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = area1 + area2 - inter
    iou = inter / union
    lti = torch.min(boxes1[:, :2], boxes2[:, :2])
    rbi = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    whi = _upcast(rbi - lti).clamp(min=0)
    areai = whi[:, 0] * whi[:, 1]
    return iou - (areai - union) / areai


@MODELS.register_module()
class YOLOIODDetector(YOLODetector):
    """Implementation of YOLOW Series"""

    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 load_from_weight=None,
                 ori_setting: ConfigType = None,
                 cur_setting: ConfigType = None,
                 kd_cfg: OptConfigType = None,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        super().__init__(*args, **kwargs)

        # Build old model
        assert isinstance(ori_setting.config, (str, Path)), 'ori_setting config must be str or Path'
        assert ori_setting.ckpt is not None, 'ori_setting ckpt must not be None'
        ori_config = Config.fromfile(ori_setting.config)

        if 'load_from_weight' in ori_config["model"]:
            ori_config['model']['type'] = 'YOLOWorldDetector'
            ori_config["model"].__delattr__('load_from_weight')
            ori_config["model"].__delattr__('ori_setting')
            ori_config["model"].__delattr__('cur_setting')
            ori_config["model"].__delattr__('kd_cfg')
        if 'known_cls_num' in ori_config["model"]['bbox_head']:
            ori_config["model"]['bbox_head'].__delattr__('known_cls_num')
            ori_config["model"]['bbox_head']['head_module'].__delattr__('known_cls_num')

        ori_config["model"]["bbox_head"]["type"] = 'YOLOWorldCrossKdHead'
        ori_config["model"]["bbox_head"]["head_module"]["type"] = 'YOLOWorldCrossKdHeadModule'
        self.ori_model = MODELS.build(ori_config['model'])
        # Build cur model
        assert isinstance(cur_setting.config, (str, Path)), 'cur_setting config must be str or Path'
        assert cur_setting.ckpt is not None, 'cur_setting ckpt must not be None'
        cur_config = Config.fromfile(cur_setting.config)
        cur_config["model"]["bbox_head"]["type"] = 'YOLOWorldCrossKdHead'
        cur_config["model"]["bbox_head"]["head_module"]["type"] = 'YOLOWorldCrossKdHeadModule'
        self.cur_model = MODELS.build(cur_config['model'])
        # AI-TOD project: the teachers are frozen, so their BatchNorm layers
        # must not communicate between GPUs. YOLODetector turned them into
        # SyncBatchNorm; when one GPU's KD loss is a constant 0 (no confident
        # teacher box) that GPU skips the teachers' layers in the backward
        # pass and multi-GPU training deadlocks. Plain BatchNorm behaves
        # exactly like the released code on a single GPU.
        self.ori_model = revert_sync_batchnorm(self.ori_model)
        self.cur_model = revert_sync_batchnorm(self.cur_model)
        # freeze
        self.freeze(self.cur_model)
        self.freeze(self.ori_model)
        # kd loss
        self.loss_cls_kd_temperature_old = kd_cfg['loss_cls_kd_temperature_old']
        self.loss_reg_kd_temperature_old = kd_cfg['loss_reg_kd_temperature_old']
        self.loss_cls_kd_temperature_new = kd_cfg['loss_cls_kd_temperature_new']
        self.loss_reg_kd_temperature_new = kd_cfg['loss_reg_kd_temperature_new']
        self.kd_new = kd_cfg['kd_new']
        self.class_names = kd_cfg.get('class_names', ())
        self.ori_num_classes = kd_cfg.get('ori_num_classes', 5)
        # BTPYOLOAITOD B3: size-weighted distillation (None = original CAKD)
        self.scale_kd = kd_cfg.get('scale_kd', None)
        # BTPYOLOAITODV2 C3: old-class score protection (None = original)
        self.old_score_protect = kd_cfg.get('old_score_protect', None)
        self._c3_logged = False
        # BTPYOLOAITODV2 E0: distillation losses x (GPUs / ref_gpus)
        # (None = original: distillation : detection = 1 / GPUs)
        self.kd_gpu_norm = kd_cfg.get('gpu_norm', None)
        self._e0_logged = False
        # BTPYOLOAITODV2 E1: BN layers of both frozen teachers stay in eval
        # mode (False = original: runner.model.train() every epoch puts them
        # back in train mode -> batch statistics, running statistics drift)
        self.teacher_bn_eval = bool(kd_cfg.get('teacher_bn_eval', False))
        self._e1_logged = False
        # 参数重组
        self.parameter_reorganization(ori_setting, cur_setting, load_from_weight)
        # kd_loss
        self.loss_cls_kd = MODELS.build(kd_cfg['loss_cls_kd'])
        self.loss_reg_kd = MODELS.build(kd_cfg['loss_reg_kd'])

    @staticmethod
    def parameter_reorganization(ori_setting, cur_setting, load_from_weight):
        assert os.path.isfile(ori_setting['ckpt']), '{} is not a valid file'.format(ori_setting['ckpt'])
        assert os.path.isfile(cur_setting['ckpt']), '{} is not a valid file'.format(cur_setting['ckpt'])

        # AI-TOD project: the pipeline builds this merged file once, before
        # the distributed job starts (aitod/merge_weights.py, same logic as
        # below). Every rank builds this model, so re-writing the same file
        # from all ranks at once could corrupt it -> skip if already there.
        if load_from_weight is not None and os.path.isfile(load_from_weight):
            print(f'Merged weights already present: {load_from_weight}')
            return

        target_model_weight = torch.load(ori_setting['ckpt'], map_location='cpu')
        ori_model_weight = torch.load(ori_setting['ckpt'], map_location='cpu')
        cur_model_weight = torch.load(cur_setting['ckpt'], map_location='cpu')

        # ori_model_copy weights from source to target model
        target_model_state_dict = target_model_weight['state_dict']
        ori_model_state_dict = ori_model_weight['state_dict']
        cur_model_state_dict = cur_model_weight['state_dict']

        for key in ori_model_state_dict:
            target_model_state_dict[f'ori_model.{key}'] = ori_model_state_dict[key]
        for key in cur_model_state_dict:
            target_model_state_dict[f'cur_model.{key}'] = cur_model_state_dict[key]

        # ori_model_save the updated target model (atomic write)
        tmp_path = f'{load_from_weight}.tmp{os.getpid()}'
        torch.save(target_model_weight, tmp_path)
        os.replace(tmp_path, load_from_weight)
        print("Model weights copied successfully.")

    @staticmethod
    def freeze(model: nn.Module):
        """Freeze the model."""
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

    # ------------------------------------------------------------------
    # BTPYOLOAITODV2 E1: teachers' BN in eval mode
    # ------------------------------------------------------------------
    def _teacher_bns(self):
        for t in (self.ori_model, self.cur_model):
            for m in t.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    yield m

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, 'teacher_bn_eval', False):
            for m in self._teacher_bns():
                m.eval()
        return self

    @torch.no_grad()
    def _e1_diagnostic(self, batch_inputs, batch_data_samples):
        """One batch: the old model's scores with BN in train mode (batch
        statistics, the original behaviour) vs eval mode (E1). BN buffers
        are restored afterwards, so the diagnostic changes nothing."""
        bns = [m for m in self.ori_model.modules()
               if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        saved = [{k: v.clone() for k, v in m.state_dict().items()}
                 for m in bns]
        modes = [m.training for m in bns]
        texts_old = list(self.class_names[:self.ori_num_classes])
        self.ori_model.bbox_head.num_classes = len(texts_old)
        res = {}
        for name, train_mode in (('BN train', True), ('BN eval', False)):
            for m in bns:
                m.train(train_mode)
            f, t = self.extract_feat(batch_inputs, batch_data_samples,
                                     ps_texts=texts_old,
                                     ps_backbone=self.ori_model.backbone,
                                     ps_neck=self.ori_model.neck)
            _, cls, _ = self.ori_model.bbox_head.forward_with_feat(
                f, t, batch_data_samples)
            mx = cls.float().sigmoid().max(dim=2)[0]
            res[name] = (float(mx.mean()), float((mx > 0.1).float().mean()),
                         mx.flatten())
        for m, st, md in zip(bns, saved, modes):
            m.load_state_dict(st)
            m.train(md)
        a, b = res['BN train'], res['BN eval']
        rel = abs(a[0] - b[0]) / max(b[0], 1e-12)
        top = int(min(1000, b[2].numel()))
        ia = set(a[2].topk(top).indices.tolist())
        ib = set(b[2].topk(top).indices.tolist())
        print(f'[E1] old model on one batch: mean max score BN-train '
              f'{a[0]:.4f} vs BN-eval {b[0]:.4f} (relative difference '
              f'{100 * rel:.1f} %); anchors with max score > 0.1: '
              f'{100 * a[1]:.2f} % vs {100 * b[1]:.2f} %; overlap of the '
              f'top-{top} anchors {100 * len(ia & ib) / max(top, 1):.0f} %; '
              f'{len(bns)} BN layers; teachers now use BN eval', flush=True)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.
        BTPYOLOAITODV2: wrapper for E1 (one-batch diagnostic) and E0
        (distillation scale); with both OFF it is exactly loss_iod()."""
        if self.teacher_bn_eval and not self._e1_logged:
            self._e1_logged = True
            self._e1_diagnostic(batch_inputs, batch_data_samples)
        losses = self.loss_iod(batch_inputs, batch_data_samples)
        if self.kd_gpu_norm:
            from mmengine.dist import get_world_size
            ref = int(self.kd_gpu_norm.get('ref_gpus', 2))
            scale = get_world_size() / ref
            if not self._e0_logged:
                self._e0_logged = True
                print(f'[E0] distillation losses x {scale:g} '
                      f'({get_world_size()} GPU(s), reference {ref} GPUs)',
                      flush=True)
            if scale != 1:
                for k in list(losses):
                    if k.startswith('distill_'):
                        losses[k] = losses[k] * scale
        return losses

    def loss_iod(self, batch_inputs: Tensor,
                 batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        if self.old_score_protect:
            return self.loss_old_score_protect(batch_inputs,
                                               batch_data_samples)
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)

        # old_model forward kd
        texts_old = list(self.class_names[:self.ori_num_classes])
        self.ori_model.bbox_head.num_classes = len(texts_old)
        img_feats_old, txt_feats_old = self.extract_feat(batch_inputs, batch_data_samples, ps_texts=texts_old,
                                                         ps_backbone=self.ori_model.backbone,
                                                         ps_neck=self.ori_model.neck)
        flatten_cls_embeds_old, flatten_cls_preds_old, flatten_pred_bboxes_old = self.ori_model.bbox_head.forward_with_feat(
            img_feats_old, txt_feats_old, batch_data_samples)

        image_feat_scale_old = [self.align_scale(im, im_old) for im, im_old in zip(img_feats, img_feats_old)]

        flatten_cls_embeds_target_old, flatten_cls_preds_target_old, flatten_pred_bboxes_target_old = self.ori_model.bbox_head.forward_with_feat(
            image_feat_scale_old, txt_feats_old, batch_data_samples)

        size_w_old = self.size_weight(
            flatten_pred_bboxes_old, self.ori_model.bbox_head.stride_tensor,
            self.scale_kd) if self.scale_kd else None
        loss_cls_kd_old = self.calc_cls_distill_loss(
            flatten_cls_preds_old=flatten_cls_preds_old,  # 旧 logits
            flatten_cls_embeds=flatten_cls_embeds_target_old,  # 新特征
            flatten_cls_embeds_old=flatten_cls_embeds_old,  # 旧特征
            size_weight=size_w_old,
        )

        # 计算回归蒸馏损失
        loss_reg_kd_old = self.loss_bbox_iou_kd(
            pred_bboxes=flatten_pred_bboxes_target_old,
            gt_bboxes=flatten_pred_bboxes_old,
            cls_scores=flatten_cls_preds_old.max(dim=2)[0],  # max over classes -> shape (B, N)
            size_weight=size_w_old,
        )

        losses['distill_loss_cls_old'] = loss_cls_kd_old * self.loss_cls_kd_temperature_old
        losses['distill_loss_reg_old'] = loss_reg_kd_old * self.loss_reg_kd_temperature_old

        if not self.kd_new:
            return losses

        # new model forward kd
        texts_new = list(self.class_names[self.ori_num_classes:])
        self.cur_model.bbox_head.num_classes = len(texts_new)
        img_feats_new, txt_feats_new = self.extract_feat(batch_inputs, batch_data_samples, ps_texts=texts_new,
                                                         ps_backbone=self.cur_model.backbone,
                                                         ps_neck=self.cur_model.neck)
        flatten_cls_embeds_new, flatten_cls_preds_new, flatten_pred_bboxes_new = self.cur_model.bbox_head.forward_with_feat(
            img_feats_new, txt_feats_new, batch_data_samples)

        image_feat_scale_new = [self.align_scale(im, im_new) for im, im_new in zip(img_feats, img_feats_new)]

        flatten_cls_embeds_target_new, flatten_cls_preds_target_new, flatten_pred_bboxes_target_new = self.cur_model.bbox_head.forward_with_feat(
            image_feat_scale_new, txt_feats_new, batch_data_samples)

        size_w_new = self.size_weight(
            flatten_pred_bboxes_new, self.cur_model.bbox_head.stride_tensor,
            self.scale_kd) if self.scale_kd else None
        loss_cls_kd_new = self.calc_cls_distill_loss(flatten_cls_preds_old=flatten_cls_preds_new,
                                                     flatten_cls_embeds=flatten_cls_embeds_target_new,
                                                     flatten_cls_embeds_old=flatten_cls_embeds_new,
                                                     size_weight=size_w_new)
        # 计算回归蒸馏损失
        loss_reg_kd_new = self.loss_bbox_iou_kd(
            pred_bboxes=flatten_pred_bboxes_target_new,
            gt_bboxes=flatten_pred_bboxes_new,
            cls_scores=flatten_cls_preds_new.max(dim=2)[0],  # max over classes -> shape (B, N)
            size_weight=size_w_new,
        )

        losses['distill_loss_cls_new'] = loss_cls_kd_new * self.loss_cls_kd_temperature_new
        losses['distill_loss_reg_new'] = loss_reg_kd_new * self.loss_reg_kd_temperature_new

        return losses

    # ------------------------------------------------------------------
    # BTPYOLOAITODV2 C3: old-class score protection
    # ------------------------------------------------------------------
    def c3_soft_targets(self, cls_preds_old: Tensor, batch_data_samples,
                        num_channels: int):
        """Old model's scores, re-ordered into the student's channels.

        The student's class channels follow each image's own text list
        (RandomLoadText shuffles the classes per image), so channel j of
        image b is the class batch_data_samples['texts'][b][j]. For every
        channel that is an OLD class, take the old model's score of that
        class at the same anchor. Returns (soft [B, N, C], is_old [B, 1, C]).
        """
        texts = batch_data_samples['texts']
        old = list(self.class_names[:self.ori_num_classes])
        pos = {n: i for i, n in enumerate(old)}
        B, N, C_old = cls_preds_old.shape
        idx = torch.full((B, num_channels), -1, dtype=torch.long,
                         device=cls_preds_old.device)
        for b, tb in enumerate(texts):
            for j, name in enumerate(list(tb)[:num_channels]):
                if name in pos:
                    idx[b, j] = pos[name]
        prob = cls_preds_old.detach().sigmoid()
        soft = prob.gather(2, idx.clamp(min=0)[:, None, :].expand(
            B, N, num_channels))
        return soft, (idx >= 0)[:, None, :]

    def loss_old_score_protect(self, batch_inputs: Tensor,
                               batch_data_samples: SampleList) -> dict:
        """Same losses as loss(), except that the classification loss of
        the OLD-class channels uses the old model's score as target where
        an anchor is not a positive of that class (instead of 0). The old
        model's forward pass is therefore computed first; everything else
        (CAKD terms, new-model distillation) is unchanged."""
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        texts_old = list(self.class_names[:self.ori_num_classes])
        self.ori_model.bbox_head.num_classes = len(texts_old)
        img_feats_old, txt_feats_old = self.extract_feat(
            batch_inputs, batch_data_samples, ps_texts=texts_old,
            ps_backbone=self.ori_model.backbone, ps_neck=self.ori_model.neck)
        flatten_cls_embeds_old, flatten_cls_preds_old, \
            flatten_pred_bboxes_old = \
            self.ori_model.bbox_head.forward_with_feat(
                img_feats_old, txt_feats_old, batch_data_samples)
        soft, is_old = self.c3_soft_targets(
            flatten_cls_preds_old, batch_data_samples, self.num_train_classes)
        w = float(self.old_score_protect.get('weight', 1.0))
        if not self._c3_logged:
            print(f'[C3] old-class score protection active: '
                  f'{len(texts_old)} old classes, weight {w}, '
                  f'{int(is_old.sum())} old channels in this batch',
                  flush=True)
            self._c3_logged = True
        self.bbox_head.c3_soft = (soft, is_old, w)
        try:
            losses = self.bbox_head.loss(img_feats, txt_feats,
                                         batch_data_samples)
        finally:
            self.bbox_head.c3_soft = None

        image_feat_scale_old = [self.align_scale(im, im_old) for im, im_old
                                in zip(img_feats, img_feats_old)]
        flatten_cls_embeds_target_old, flatten_cls_preds_target_old, \
            flatten_pred_bboxes_target_old = \
            self.ori_model.bbox_head.forward_with_feat(
                image_feat_scale_old, txt_feats_old, batch_data_samples)
        size_w_old = self.size_weight(
            flatten_pred_bboxes_old, self.ori_model.bbox_head.stride_tensor,
            self.scale_kd) if self.scale_kd else None
        loss_cls_kd_old = self.calc_cls_distill_loss(
            flatten_cls_preds_old=flatten_cls_preds_old,
            flatten_cls_embeds=flatten_cls_embeds_target_old,
            flatten_cls_embeds_old=flatten_cls_embeds_old,
            size_weight=size_w_old)
        loss_reg_kd_old = self.loss_bbox_iou_kd(
            pred_bboxes=flatten_pred_bboxes_target_old,
            gt_bboxes=flatten_pred_bboxes_old,
            cls_scores=flatten_cls_preds_old.max(dim=2)[0],
            size_weight=size_w_old)
        losses['distill_loss_cls_old'] = \
            loss_cls_kd_old * self.loss_cls_kd_temperature_old
        losses['distill_loss_reg_old'] = \
            loss_reg_kd_old * self.loss_reg_kd_temperature_old
        if not self.kd_new:
            return losses
        texts_new = list(self.class_names[self.ori_num_classes:])
        self.cur_model.bbox_head.num_classes = len(texts_new)
        img_feats_new, txt_feats_new = self.extract_feat(
            batch_inputs, batch_data_samples, ps_texts=texts_new,
            ps_backbone=self.cur_model.backbone, ps_neck=self.cur_model.neck)
        flatten_cls_embeds_new, flatten_cls_preds_new, \
            flatten_pred_bboxes_new = \
            self.cur_model.bbox_head.forward_with_feat(
                img_feats_new, txt_feats_new, batch_data_samples)
        image_feat_scale_new = [self.align_scale(im, im_new) for im, im_new
                                in zip(img_feats, img_feats_new)]
        flatten_cls_embeds_target_new, flatten_cls_preds_target_new, \
            flatten_pred_bboxes_target_new = \
            self.cur_model.bbox_head.forward_with_feat(
                image_feat_scale_new, txt_feats_new, batch_data_samples)
        size_w_new = self.size_weight(
            flatten_pred_bboxes_new, self.cur_model.bbox_head.stride_tensor,
            self.scale_kd) if self.scale_kd else None
        loss_cls_kd_new = self.calc_cls_distill_loss(
            flatten_cls_preds_old=flatten_cls_preds_new,
            flatten_cls_embeds=flatten_cls_embeds_target_new,
            flatten_cls_embeds_old=flatten_cls_embeds_new,
            size_weight=size_w_new)
        loss_reg_kd_new = self.loss_bbox_iou_kd(
            pred_bboxes=flatten_pred_bboxes_target_new,
            gt_bboxes=flatten_pred_bboxes_new,
            cls_scores=flatten_cls_preds_new.max(dim=2)[0],
            size_weight=size_w_new)
        losses['distill_loss_cls_new'] = \
            loss_cls_kd_new * self.loss_cls_kd_temperature_new
        losses['distill_loss_reg_new'] = \
            loss_reg_kd_new * self.loss_reg_kd_temperature_new
        return losses

    @staticmethod
    def size_weight(teacher_bboxes: Tensor, stride_tensor: Tensor,
                    cfg) -> Tensor:
        """BTPYOLOAITOD B3: per-anchor weight from the size of the teacher's
        box. teacher_bboxes (B, N, 4) are in stride units (the cross-kd head
        divides by the stride), stride_tensor (N, 1).
            s = sqrt(w * h) in pixels,  weight = clip((s_ref / s)^gamma,
            1, w_max)
        -> objects smaller than s_ref get up to w_max times more weight."""
        with torch.no_grad():
            b = teacher_bboxes.detach().float() * stride_tensor.float().view(
                1, -1, 1)
            wh = (b[..., 2:] - b[..., :2]).clamp(min=1e-3)
            s = (wh[..., 0] * wh[..., 1]).sqrt()
            w = (float(cfg.get('s_ref', 32.0)) / s).pow(
                float(cfg.get('gamma', 1.0)))
            return w.clamp(min=1.0, max=float(cfg.get('w_max', 4.0)))

    @staticmethod
    def calc_cls_distill_loss(flatten_cls_preds_old: torch.Tensor,
                              flatten_cls_embeds: torch.Tensor,
                              flatten_cls_embeds_old: torch.Tensor,
                              size_weight: torch.Tensor = None,
                              ) -> torch.Tensor:
        """
        计算分类特征蒸馏损失（置信度加权的 MSE）。

        Args:
            flatten_cls_preds_old (Tensor): 旧模型的分类 logits，形状 [B, N, C]。
            flatten_cls_embeds (Tensor): 当前模型提取的特征，形状 [B, N, D]。
            flatten_cls_embeds_old (Tensor): 旧模型提取的特征，形状 [B, N, D]。
            score_thresh (float): anchor 置信度阈值；默认 0.1。

        Returns:
            distill_loss_cls (Tensor): 累加后的蒸馏损失（标量）。
            num_valid_anchors (int): 置信度 ≥ 阈值的 anchor 数量。
        """
        # 1️⃣ 取每个 anchor 在所有类别上的最大置信度
        flatten_cls_scores = flatten_cls_preds_old.sigmoid()  # [B, N, C] → prob
        max_scores, _ = flatten_cls_scores.max(dim=-1)  # [B, N]
        max_scores = max_scores.detach()  # 仅作权重

        # 3️⃣ L2‑normalize 特征
        flatten_cls_embeds = F.normalize(flatten_cls_embeds, p=2, dim=-1)
        flatten_cls_embeds_old = F.normalize(flatten_cls_embeds_old, p=2, dim=-1)

        # 4️⃣ MSE（逐 anchor）
        mse_per_anchor = F.mse_loss(flatten_cls_embeds,
                                    flatten_cls_embeds_old,
                                    reduction='none'  # [B, N, D]
                                    ).mean(dim=-1)  # → [B, N]

        # BTPYOLOAITOD B3: weight x size weight, rescaled so the total weight
        # (and therefore the overall distillation strength) is unchanged
        if size_weight is not None:
            w_new = max_scores * size_weight
            max_scores = w_new * (max_scores.sum() /
                                  w_new.sum().clamp(min=1e-12))

        # 5️⃣ 置信度加权并汇聚
        weighted_mse = mse_per_anchor * max_scores  # [B, N]

        return weighted_mse.sum()  # 标量

    @staticmethod
    def loss_bbox_iou_kd(pred_bboxes: Tensor, gt_bboxes: Tensor, cls_scores: Tensor, iou_thresh: float = 0.1,
                         size_weight: Tensor = None) -> Tensor:
        """
        Regression distillation loss.
        Args:
            pred_bboxes: (B, N, 4) - student predicted bboxes
            gt_bboxes: (B, N, 4) - teacher predicted bboxes
            cls_scores: (B, N) - classification logits from teacher
            iou_thresh: threshold for selecting boxes
        Returns:
            weighted IoU loss
        """
        # Sigmoid the classification scores
        cls_probs = cls_scores.sigmoid()  # (B, N)

        # Create mask for boxes with prob > 0.1
        mask = cls_probs > iou_thresh  # (B, N)

        # BTPYOLOAITOD B3: size weights, rescaled over the selected boxes so
        # the total weight is unchanged (None = original)
        size_factor = None
        if size_weight is not None:
            sel = cls_probs * mask
            size_factor = size_weight * (
                sel.sum() / (sel * size_weight).sum().clamp(min=1e-12))

        total_loss = 0.0
        total_weight = 0.0

        B, N, _ = pred_bboxes.shape
        for b in range(B):
            valid_idx = mask[b].nonzero(as_tuple=False).squeeze(1)  # indices of valid boxes
            if valid_idx.numel() == 0:
                continue

            pb = pred_bboxes[b][valid_idx]  # (K, 4)
            gb = gt_bboxes[b][valid_idx]  # (K, 4)
            ws = cls_probs[b][valid_idx]  # (K,)
            if size_factor is not None:
                ws = ws * size_factor[b][valid_idx].to(ws.dtype)

            # IoU loss: 1 - IoU
            iou = aligned_generalized_box_iou(pb, gb)  # (K,) = pairwise .diag()
            iou_loss = 1.0 - iou

            weighted_loss = (iou_loss * ws).sum()
            total_loss += weighted_loss
            total_weight += ws.sum()

        if total_weight > 0:
            return total_loss
        else:
            return torch.tensor(0.0, device=pred_bboxes.device)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        # self.bbox_head.num_classes = self.num_test_classes
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        results_list = self.bbox_head.predict(img_feats,
                                              txt_feats,
                                              batch_data_samples,
                                              rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats = self.backbone.forward_text(texts)

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    @staticmethod
    def align_scale(stu_feat, tea_feat):
        N, C, H, W = stu_feat.size()
        # normalize student feature
        stu_feat = stu_feat.permute(1, 0, 2, 3).reshape(C, -1)
        stu_mean = stu_feat.mean(dim=-1, keepdim=True)
        stu_std = stu_feat.std(dim=-1, keepdim=True)
        stu_feat = (stu_feat - stu_mean) / (stu_std + 1e-6)
        #
        tea_feat = tea_feat.permute(1, 0, 2, 3).reshape(C, -1)
        tea_mean = tea_feat.mean(dim=-1, keepdim=True)
        tea_std = tea_feat.std(dim=-1, keepdim=True)
        stu_feat = stu_feat * tea_std + tea_mean
        return stu_feat.reshape(C, N, H, W).permute(1, 0, 2, 3)

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList, ps_texts=None, ps_backbone=None, ps_neck=None) -> Tuple[
        Tuple[Tensor], Tensor]:
        """Extract features."""
        txt_feats = None
        if batch_data_samples is None:
            texts = self.texts
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples,
                        dict) and 'texts' in batch_data_samples:
            texts = batch_data_samples['texts']
        elif isinstance(batch_data_samples, list) and hasattr(
                batch_data_samples[0], 'texts'):
            texts = [data_sample.texts for data_sample in batch_data_samples]
        elif hasattr(self, 'text_feats'):
            texts = self.texts
            txt_feats = self.text_feats
        else:
            raise TypeError('batch_data_samples should be dict or list.')
        if txt_feats is not None:
            # forward image only
            img_feats = self.backbone.forward_image(batch_inputs)
        else:
            if ps_texts is not None:
                texts = [ps_texts for _ in range(len(texts))]
            if ps_backbone is not None:
                img_feats, txt_feats = ps_backbone(batch_inputs, texts)
            else:
                img_feats, txt_feats = self.backbone(batch_inputs, texts)
        if self.with_neck:
            if self.mm_neck:
                if ps_neck is not None:
                    img_feats = ps_neck(img_feats, txt_feats)
                else:
                    img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats
