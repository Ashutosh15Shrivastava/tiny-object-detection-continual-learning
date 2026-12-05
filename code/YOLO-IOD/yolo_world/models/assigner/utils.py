# Copyright (c) OpenMMLab. All rights reserved.

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def select_candidates_in_gts(priors_points: Tensor,
                             gt_bboxes: Tensor,
                             eps: float = 1e-9) -> Tensor:
    """Select the positive priors' center in gt.

    Args:
        priors_points (Tensor): Model priors points,
            shape(num_priors, 2)
        gt_bboxes (Tensor): Ground true bboxes,
            shape(batch_size, num_gt, 4)
        eps (float): Default to 1e-9.
    Return:
        (Tensor): shape(batch_size, num_gt, num_priors)
    """
    batch_size, num_gt, _ = gt_bboxes.size()
    gt_bboxes = gt_bboxes.reshape([-1, 4])

    priors_number = priors_points.size(0)
    priors_points = priors_points.unsqueeze(0).repeat(batch_size * num_gt, 1,
                                                      1)

    # calculate the left, top, right, bottom distance between positive
    # prior center and gt side
    gt_bboxes_lt = gt_bboxes[:, 0:2].unsqueeze(1).repeat(1, priors_number, 1)
    gt_bboxes_rb = gt_bboxes[:, 2:4].unsqueeze(1).repeat(1, priors_number, 1)
    bbox_deltas = torch.cat(
        [priors_points - gt_bboxes_lt, gt_bboxes_rb - priors_points], dim=-1)
    bbox_deltas = bbox_deltas.reshape([batch_size, num_gt, priors_number, -1])

    return (bbox_deltas.min(axis=-1)[0] > eps).to(gt_bboxes.dtype)


def select_highest_overlaps(pos_mask: Tensor, overlaps: Tensor,
                            num_gt: int) -> Tuple[Tensor, Tensor, Tensor]:
    """If an anchor box is assigned to multiple gts, the one with the highest
    iou will be selected.

    Args:
        pos_mask (Tensor): The assigned positive sample mask,
            shape(batch_size, num_gt, num_priors)
        overlaps (Tensor): IoU between all bbox and ground truth,
            shape(batch_size, num_gt, num_priors)
        num_gt (int): Number of ground truth.
    Return:
        gt_idx_pre_prior (Tensor): Target ground truth index,
            shape(batch_size, num_priors)
        fg_mask_pre_prior (Tensor): Force matching ground truth,
            shape(batch_size, num_priors)
        pos_mask (Tensor): The assigned positive sample mask,
            shape(batch_size, num_gt, num_priors)
    """
    fg_mask_pre_prior = pos_mask.sum(axis=-2)

    # Make sure the positive sample matches the only one and is the largest IoU
    if fg_mask_pre_prior.max() > 1:
        mask_multi_gts = (fg_mask_pre_prior.unsqueeze(1) > 1).repeat(
            [1, num_gt, 1])
        index = overlaps.argmax(axis=1)
        is_max_overlaps = F.one_hot(index, num_gt)
        is_max_overlaps = \
            is_max_overlaps.permute(0, 2, 1).to(overlaps.dtype)

        pos_mask = torch.where(mask_multi_gts, is_max_overlaps, pos_mask)
        fg_mask_pre_prior = pos_mask.sum(axis=-2)

    gt_idx_pre_prior = pos_mask.argmax(axis=-2)
    return gt_idx_pre_prior, fg_mask_pre_prior, pos_mask


# TODO:'mmdet.BboxOverlaps2D' will cause gradient inconsistency,
# which will be found and solved in a later version.
def yolov6_iou_calculator(bbox1: Tensor,
                          bbox2: Tensor,
                          eps: float = 1e-9) -> Tensor:
    """Calculate iou for batch.

    Args:
        bbox1 (Tensor): shape(batch size, num_gt, 4)
        bbox2 (Tensor): shape(batch size, num_priors, 4)
        eps (float): Default to 1e-9.
    Return:
        (Tensor): IoU, shape(size, num_gt, num_priors)
    """
    bbox1 = bbox1.unsqueeze(2)  # [N, M1, 4] -> [N, M1, 1, 4]
    bbox2 = bbox2.unsqueeze(1)  # [N, M2, 4] -> [N, 1, M2, 4]

    # calculate xy info of predict and gt bbox
    bbox1_x1y1, bbox1_x2y2 = bbox1[:, :, :, 0:2], bbox1[:, :, :, 2:4]
    bbox2_x1y1, bbox2_x2y2 = bbox2[:, :, :, 0:2], bbox2[:, :, :, 2:4]

    # calculate overlap area
    overlap = (torch.minimum(bbox1_x2y2, bbox2_x2y2) -
               torch.maximum(bbox1_x1y1, bbox2_x1y1)).clip(0).prod(-1)

    # calculate bbox area
    bbox1_area = (bbox1_x2y2 - bbox1_x1y1).clip(0).prod(-1)
    bbox2_area = (bbox2_x2y2 - bbox2_x1y1).clip(0).prod(-1)

    union = bbox1_area + bbox2_area - overlap + eps

    return overlap / union


# --------------------------------------------------------------------------
# Added for the AI-TOD project (BTPNEWYOLOTEST): memory-safe assignment.
# AI-TOD images can hold >1000 objects (several thousand after mosaic), and
# the task-aligned assigner builds (batch x num_gt x num_priors) tensors.
# The two helpers below give exactly the same assignment with far less memory:
#   * topk_candidates_mask(): replaces F.one_hot(topk_idxs, P).sum(-2), which
#     materialises a (batch x num_gt x topk x P) int64 tensor, by scatter_add.
#   * assign_in_chunks(): runs the assigner image by image when the batch is
#     large. Assignment is independent per image, so results are identical.
# --------------------------------------------------------------------------
import os as _os

_ASSIGN_MAX_ELEMENTS = int(float(
    _os.environ.get('AITOD_ASSIGN_MAX_ELEMENTS', '3e7')))


def topk_candidates_mask(topk_idxs: Tensor, num_priors: int) -> Tensor:
    """Count how often each prior index appears in topk_idxs (last dim).

    Equivalent to ``F.one_hot(topk_idxs, num_priors).sum(axis=-2)``.
    """
    counts = torch.zeros(
        topk_idxs.shape[:-1] + (num_priors, ),
        dtype=torch.int32,
        device=topk_idxs.device)
    counts.scatter_add_(-1, topk_idxs,
                        torch.ones_like(topk_idxs, dtype=torch.int32))
    return counts


# 1 Dec 2026 (speed): trim padded ground-truth rows and group images into
# sub-batches (see assign_in_chunks). AITOD_ASSIGN_TRIM=0 restores the
# previous behaviour exactly.
_ASSIGN_TRIM = _os.environ.get('AITOD_ASSIGN_TRIM', '1') != '0'


def _assign_in_chunks_v1(single_fn, pred_bboxes: Tensor, pred_scores: Tensor,
                         priors: Tensor, *batched: Tensor) -> dict:
    """Previous version: the whole batch, or image by image when the
    (batch x num_gt x num_priors) problem is large."""
    batch_size, num_priors = pred_scores.shape[:2]
    num_gt = batched[0].shape[1]
    if batch_size <= 1 or \
            batch_size * num_gt * num_priors <= _ASSIGN_MAX_ELEMENTS:
        return single_fn(pred_bboxes, pred_scores, priors, *batched)
    outs = [
        single_fn(pred_bboxes[i:i + 1], pred_scores[i:i + 1], priors,
                  *[x[i:i + 1] for x in batched]) for i in range(batch_size)
    ]
    return {k: torch.cat([o[k] for o in outs], dim=0) for k in outs[0]}


def assign_in_chunks(single_fn, pred_bboxes: Tensor, pred_scores: Tensor,
                     priors: Tensor, *batched: Tensor) -> dict:
    """Call ``single_fn`` on sub-batches of consecutive images. ``batched``
    are the per-image tensors (gt_labels first, pad_bbox_flag LAST), shape
    (batch, num_gt, ...), padded to the largest ground-truth count.

    Speed change of 1 Dec 2026. Each image keeps only its rows up to its last
    real box (at least one row); a sub-batch is padded to its own largest
    count, and grows while sub-batch x rows x priors stays within
    AITOD_ASSIGN_MAX_ELEMENTS (an image above it is assigned alone, as
    before). The result is identical: every step of the task-aligned
    assigners treats a padded row only through masks (pad_bbox_flag), and
    the cross-row reductions (sum / max over rows, argmax with the real rows
    first) give the same values without the trailing all-zero rows. Not used
    for A3 (nwd_cfg): NWD gives padded rows a positive overlap there, so
    those keep the previous behaviour, as does AITOD_ASSIGN_TRIM=0."""
    batch_size, num_priors = pred_scores.shape[:2]
    num_gt = batched[0].shape[1]
    owner = getattr(single_fn, '__self__', None)
    if (not _ASSIGN_TRIM or num_gt == 0 or
            getattr(owner, 'nwd_cfg', None) is not None):
        return _assign_in_chunks_v1(single_fn, pred_bboxes, pred_scores,
                                    priors, *batched)
    real = batched[-1][..., 0] > 0                       # (B, G)
    pos = torch.arange(1, num_gt + 1, device=real.device)
    rows = (real.long() * pos).max(dim=1)[0].clamp(min=1).tolist()
    groups, start = [], 0
    while start < batch_size:
        end, g = start + 1, rows[start]
        while end < batch_size:
            g2 = max(g, rows[end])
            if (end + 1 - start) * g2 * num_priors > _ASSIGN_MAX_ELEMENTS:
                break
            g, end = g2, end + 1
        groups.append((start, end, g))
        start = end
    if len(groups) == 1 and groups[0][2] == num_gt:
        return single_fn(pred_bboxes, pred_scores, priors, *batched)
    outs = [
        single_fn(pred_bboxes[s:e], pred_scores[s:e], priors,
                  *[x[s:e, :g] for x in batched]) for s, e, g in groups
    ]
    if len(outs) == 1:
        return outs[0]
    return {k: torch.cat([o[k] for o in outs], dim=0) for k in outs[0]}


# --------------------------------------------------------------------------
# Added for BTPYOLOAITOD: tiny-object options of the task-aligned assigners
# (used only when the config passes nwd_cfg / tiny_cfg; default None keeps
# the original assignment) and a diagnostic counter (logging only).
# --------------------------------------------------------------------------
def nwd_overlaps(pred_bboxes: Tensor, gt_bboxes: Tensor,
                 constant: float) -> Tensor:
    """Normalized Wasserstein Distance (Wang et al. 2021, arXiv 2110.13389).

    A box (cx, cy, w, h) is modelled as a 2-D Gaussian N((cx, cy),
    diag(w^2/4, h^2/4)). The 2nd-order Wasserstein distance of two such
    Gaussians is the Euclidean distance of (cx, cy, w/2, h/2), and
        NWD = exp(-W2 / constant).
    pred_bboxes (B, P, 4) and gt_bboxes (B, G, 4), xyxy in pixels.
    Returns (B, G, P), values in (0, 1].
    """
    pcx = (pred_bboxes[..., 0] + pred_bboxes[..., 2]) / 2
    pcy = (pred_bboxes[..., 1] + pred_bboxes[..., 3]) / 2
    phw = (pred_bboxes[..., 2] - pred_bboxes[..., 0]).clamp(min=0) / 2
    phh = (pred_bboxes[..., 3] - pred_bboxes[..., 1]).clamp(min=0) / 2
    gcx = (gt_bboxes[..., 0] + gt_bboxes[..., 2]) / 2
    gcy = (gt_bboxes[..., 1] + gt_bboxes[..., 3]) / 2
    ghw = (gt_bboxes[..., 2] - gt_bboxes[..., 0]).clamp(min=0) / 2
    ghh = (gt_bboxes[..., 3] - gt_bboxes[..., 1]).clamp(min=0) / 2
    w2 = (gcx[:, :, None] - pcx[:, None, :]) ** 2
    w2 += (gcy[:, :, None] - pcy[:, None, :]) ** 2
    w2 += (ghw[:, :, None] - phw[:, None, :]) ** 2
    w2 += (ghh[:, :, None] - phh[:, None, :]) ** 2
    return torch.exp(-w2.clamp(min=0).sqrt() / constant)


def blend_nwd(overlaps: Tensor, pred_bboxes: Tensor, gt_bboxes: Tensor,
              nwd_cfg) -> Tensor:
    """overlap = (1 - w) * IoU-type overlap + w * NWD  (improvement A3)."""
    w = float(nwd_cfg.get('weight', 0.5))
    nwd = nwd_overlaps(pred_bboxes, gt_bboxes, float(nwd_cfg.get(
        'constant', 12.8))).to(overlaps.dtype)
    return (1.0 - w) * overlaps + w * nwd


def add_tiny_candidates(is_in_gts: Tensor, priors: Tensor,
                        gt_bboxes: Tensor, pad_bbox_flag: Tensor,
                        k: int) -> Tensor:
    """Improvement A3b. A real ground-truth box that contains NO prior centre
    (any level) never gets a positive sample. Such a box gets the k priors
    of the finest level whose centres are nearest to its centre as
    candidates. Boxes that already have candidates are unchanged.
    is_in_gts (B, G, P); priors (P, 4) = (x, y, stride_w, stride_h)."""
    need = (is_in_gts.sum(-1) == 0) & (pad_bbox_flag[..., 0] > 0)
    if not bool(need.any()):
        return is_in_gts
    stride = priors[:, 2]
    fine = torch.nonzero(stride == stride.min(), as_tuple=False).squeeze(1)
    pts = priors[fine, :2]
    b_idx, g_idx = torch.nonzero(need, as_tuple=True)
    ctr = (gt_bboxes[b_idx, g_idx, :2] + gt_bboxes[b_idx, g_idx, 2:]) / 2
    d2 = ((ctr[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    kk = min(int(k), pts.shape[0])
    nearest = d2.topk(kk, dim=-1, largest=False).indices
    out = is_in_gts.clone()
    out[b_idx[:, None].expand(-1, kk), g_idx[:, None].expand(-1, kk),
        fine[nearest]] = 1
    return out


class AssignDiagnostics:
    """Counts real ground-truth boxes without any candidate prior (their
    centre-in-box test fails at every level, so they cannot be learned).
    Logging only; checked every `every` calls to avoid GPU syncs."""

    def __init__(self, name, every=200):
        self.name, self.every = name, every
        self.calls = 0
        self.n_gt = 0
        self.n_none = 0
        self.n_none_after = 0

    def update(self, is_in_gts, pad_bbox_flag, is_in_gts_after=None):
        self.calls += 1
        if self.calls % self.every:
            return
        real = pad_bbox_flag[..., 0] > 0
        self.n_gt += int(real.sum())
        none = (is_in_gts.sum(-1) == 0) & real
        self.n_none += int(none.sum())
        if is_in_gts_after is not None:
            self.n_none_after += int(((is_in_gts_after.sum(-1) == 0)
                                      & real).sum())
        else:
            self.n_none_after += int(none.sum())
        if self.calls % (self.every * 10) == 0:
            try:
                from mmengine.logging import print_log
                print_log(f'[assigner diagnostics] {self.name}: sampled '
                          f'{self.n_gt} GT boxes, {self.n_none} '
                          f'({100.0 * self.n_none / max(1, self.n_gt):.1f}%)'
                          f' without any candidate prior; after tiny_assign:'
                          f' {self.n_none_after}', logger='current')
            except Exception:
                pass
