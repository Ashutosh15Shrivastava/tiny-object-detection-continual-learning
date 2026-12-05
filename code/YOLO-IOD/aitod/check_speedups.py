"""Equality tests for the speed changes of 1 Dec 2026 (CPU, a few minutes).

Every new code path is compared with the code it replaces (kept here, or
the library function), and must give EXACTLY the same numbers
(torch.equal / ==, not "close"):

  1. metric      parallel COCOeval + in-memory results  vs  pycocotools
                 evaluate() + results2json() JSON file (dense synthetic
                 AI-TOD-like data; AI-TOD and COCO protocols): every
                 evalImgs entry, precision / recall / scores, every metric
  2. assigner    trimmed sub-batches  vs  the previous assign_in_chunks
                 (all three task-aligned assigners, several budgets, with
                 and without A3b, images with 0 .. 200 boxes)
  3. giou        aligned GIoU  vs  torchvision generalized_box_iou().diag()
                 (values and gradients)
  4. iks         gps_loops: importance accumulation (with nan/inf grads),
                 slim ori_model, cached _foreach mask restore  vs  the
                 original code, over several optimizer steps
  5. freeze      pre-DDP freezing (train.py)  vs  _freeze_all_linear after
                 wrapping
  6. configs     generated configs: no validation inside trainings,
                 checkpoint every 5 epochs, find_unused_parameters=False;
                 the smoke settings keep a checkpoint every epoch

  cd ~/BTPYOLOAITODV2 && bash run/check_speedups.sh       (CPU, login node)
  python -m aitod.check_speedups --device cuda            (also on a GPU)
Exit code 0 = all identical.
"""
import argparse
import contextlib
import copy
import json
import os
import os.path as osp
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

RESULTS = []


def check(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            print(f'\n--- {name}', flush=True)
            try:
                msg = fn(*a, **k)
                RESULTS.append((name, True, msg or ''))
                print(f'    IDENTICAL ({time.time() - t0:.0f}s) {msg or ""}',
                      flush=True)
            except Exception as e:
                traceback.print_exc()
                RESULTS.append((name, False, f'{type(e).__name__}: {e}'))
                print(f'    FAIL: {type(e).__name__}: {e}', flush=True)
        return run
    return deco


@contextlib.contextmanager
def env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update({k: str(v) for k, v in kv.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ==========================================================================
# 1. metric
# ==========================================================================
def _dense_data(rng, n_img=60, n_cls=4):
    gt = {'images': [], 'categories': [{'id': c + 1, 'name': f'c{c}'}
                                       for c in range(n_cls)],
          'annotations': []}
    preds, aid = [], 0
    for i in range(1, n_img + 1):
        gt['images'].append({'id': i, 'file_name': f'{i}.png',
                             'width': 800, 'height': 800})
        n = int(rng.choice([0, 3, 40, 300, 800]))
        boxes = []
        for _ in range(n):
            w, h = rng.uniform(2, 60, 2)
            x, y = rng.uniform(0, 790 - w), rng.uniform(0, 790 - h)
            c = int(rng.integers(n_cls))
            aid += 1
            gt['annotations'].append({
                'id': aid, 'image_id': i, 'category_id': c + 1,
                'bbox': [float(x), float(y), float(w), float(h)],
                'area': float(w * h), 'iscrowd': 0})
            boxes.append((x, y, w, h, c))
        det_b, det_s, det_l = [], [], []
        for (x, y, w, h, c) in boxes:            # matches (some shifted)
            if rng.random() < 0.85:
                dx, dy = rng.normal(0, 0.15 * w), rng.normal(0, 0.15 * h)
                det_b.append([x + dx, y + dy, x + dx + w, y + dy + h])
                det_s.append(rng.random())
                det_l.append(c if rng.random() < 0.9 else
                             int(rng.integers(n_cls)))
        for _ in range(int(rng.integers(0, 900))):   # false positives
            w, h = rng.uniform(2, 50, 2)
            x, y = rng.uniform(0, 790 - w), rng.uniform(0, 790 - h)
            det_b.append([x, y, x + w, y + h])
            det_s.append(rng.random() * 0.6)
            det_l.append(int(rng.integers(n_cls)))
        k = min(1500, len(det_b))
        order = np.argsort(-np.asarray(det_s), kind='mergesort')[:k] \
            if det_b else np.zeros(0, int)
        preds.append(({'img_id': i, 'width': 800, 'height': 800},
                      {'img_id': i,
                       'bboxes': np.asarray(det_b, np.float32).reshape(
                           -1, 4)[order],
                       'scores': np.asarray(det_s, np.float32)[order],
                       'labels': np.asarray(det_l, np.int64)[order]}))
    return gt, preds


def _same(a, b, path='x'):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f'{path}[{i}]')
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype and \
            np.array_equal(a, b, equal_nan=a.dtype.kind == 'f'), path
    else:
        assert (a == b) or (a != a and b != b), f'{path}: {a!r} != {b!r}'


@check('1. metric: parallel COCOeval + in-memory results == pycocotools')
def t_metric(tmp):
    import yolo_world  # noqa: F401
    from mmdet.datasets.api_wrappers import COCO, COCOeval
    from mmdet.registry import METRICS
    from mmengine.fileio import load
    from yolo_world.evaluation import aitod_metric as am
    rng = np.random.default_rng(0)
    gt, preds = _dense_data(rng)
    path = osp.join(tmp, 'gt.json')
    with open(path, 'w') as f:
        json.dump(gt, f)
    n_det = sum(len(p[1]['scores']) for p in preds)
    msgs = []
    for proto, md in (('aitod', (1, 100, 1500)), ('coco', (1, 10, 100))):
        def metric():
            m = METRICS.build(dict(type='mmdet.AITODCocoMetric',
                                   ann_file=path, classwise=True,
                                   max_dets=md, size_protocol=proto))
            m.dataset_meta = {'classes': tuple(c['name']
                                               for c in gt['categories'])}
            return m
        # (a) in-memory list == results2json() file read back
        m = metric()
        m.cat_ids = m._coco_api.get_cat_ids(
            cat_names=m.dataset_meta['classes'])
        files = m.results2json([p[1] for p in preds],
                               osp.join(tmp, f'res_{proto}'))
        _same(load(files['bbox']), m.bbox_json_results(
            [p[1] for p in preds]), 'results')
        # (b) COCOeval internals: serial vs parallel
        outs = []
        for par in (False, True):
            coco = COCO(path)
            dt = coco.loadRes(copy.deepcopy(load(files['bbox'])))
            ev = COCOeval(coco, dt, 'bbox')
            ev.params.catIds = m.cat_ids
            ev.params.imgIds = coco.get_img_ids()
            ev.params.maxDets = list(md)
            ev.params.areaRng = [list(r) for r in am.PROTOCOLS[proto][0]]
            ev.params.areaRngLbl = list(am.PROTOCOLS[proto][1])
            if par:
                am.evaluate_parallel(ev, 6)
            else:
                ev.evaluate()
            ev.accumulate()
            outs.append(ev)
        a, b = outs
        _same(a.evalImgs, b.evalImgs, 'evalImgs')
        for k in ('precision', 'recall', 'scores', 'counts'):
            _same(a.eval[k], b.eval[k], k)
        # (c) whole metric: old path (file + single process) vs new
        with env(AITOD_EVAL_PROCS=1, AITOD_EVAL_JSON_FILE=1):
            old = metric().compute_metrics(preds)
        with env(AITOD_EVAL_PROCS=6):
            new = metric().compute_metrics(preds)
        _same(dict(old), dict(new), 'metrics')
        msgs.append(f'{proto}: mAP {new["bbox_mAP"]}')
    return f'{len(preds)} images, {n_det} detections; ' + ', '.join(msgs)


# ==========================================================================
# 2. assigner
# ==========================================================================
def _priors(img=320, strides=(8, 16, 32)):
    out = []
    for s in strides:
        n = img // s
        ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n),
                                indexing='ij')
        pts = torch.stack([xs.flatten() * s + s / 2, ys.flatten() * s + s / 2,
                           torch.full((n * n,), float(s)),
                           torch.full((n * n,), float(s))], -1)
        out.append(pts)
    return torch.cat(out).float()


def _assign_batch(g, dev, counts, P, C, img=320):
    B, G = len(counts), max(counts)
    priors = _priors(img).to(dev)
    ctr = priors[:, :2].unsqueeze(0).repeat(B, 1, 1)
    wh = torch.rand(B, P, 2, generator=g).to(dev) * 30 + 2
    jit = (torch.rand(B, P, 2, generator=g).to(dev) - 0.5) * 6
    pb = torch.cat([ctr + jit - wh / 2, ctr + jit + wh / 2], -1)
    ps = torch.rand(B, P, C, generator=g).to(dev)
    ps[ps < 0.2] = 0.0                       # ties at zero
    gb = torch.zeros(B, G, 4)
    gl = torch.zeros(B, G, 1)
    gs = torch.zeros(B, G, 1)
    pad = torch.zeros(B, G, 1)
    for b, n in enumerate(counts):
        if n == 0:
            continue
        w = torch.rand(n, 2, generator=g) * 40 + 1.5   # tiny and small
        xy = torch.rand(n, 2, generator=g) * (img - 45)
        gb[b, :n] = torch.cat([xy, xy + w], -1)
        gl[b, :n, 0] = torch.randint(0, C, (n,), generator=g).float()
        gs[b, :n, 0] = torch.rand(n, generator=g)
        pad[b, :n] = 1
    return pb, ps, priors, gl.to(dev), gb.to(dev), gs.to(dev), pad.to(dev)


@check('2. assigner: trimmed sub-batches == previous chunking')
def t_assigner(dev):
    import yolo_world  # noqa: F401
    from mmyolo.registry import TASK_UTILS
    from mmyolo.models.task_modules.assigners import utils as mu
    import yolo_world.models.assigner.utils as yu
    g = torch.Generator().manual_seed(0)
    C = 5
    P = _priors().shape[0]
    batches = [[0, 3, 200, 1, 50, 0], [7, 7, 7], [0, 0], [120],
               [1, 180, 2, 0, 33, 90, 4, 150]]
    n_cmp = 0
    for typ in ('BatchTaskAlignedAssigner', 'BatchTaskAlignedScoreAssigner',
                'BatchTaskAlignedScoreV2Assigner'):
        for tiny in (None, dict(k=4)):
            cfg = dict(type=typ, num_classes=C, use_ciou=True, topk=10,
                       alpha=0.5, beta=6.0, eps=1e-9)
            if tiny is not None:
                cfg['tiny_cfg'] = tiny
            try:
                a = TASK_UTILS.build(cfg)
            except TypeError:
                continue                     # assigner without A3b
            mod = sys.modules[type(a).__module__]
            ut = yu if mod.__name__.startswith('yolo_world') else mu
            score = 'Score' in typ
            for counts in batches:
                data = _assign_batch(g, dev, counts, P, C)
                args = data[:5] + ((data[5],) if score else ()) + (data[6],)
                G = max(counts)
                for budget in (3e7, 0, 3 * 60 * P, 2 * 200 * P):
                    saved = (mod.assign_in_chunks, ut._ASSIGN_MAX_ELEMENTS)
                    try:
                        ut._ASSIGN_MAX_ELEMENTS = budget
                        mod.assign_in_chunks = ut._assign_in_chunks_v1
                        ref = a(*args)
                        mod.assign_in_chunks = ut.assign_in_chunks
                        new = a(*args)
                    finally:
                        mod.assign_in_chunks, ut._ASSIGN_MAX_ELEMENTS = saved
                    assert ref.keys() == new.keys(), typ
                    for k in ref:
                        assert ref[k].dtype == new[k].dtype and \
                            torch.equal(ref[k], new[k]), \
                            f'{typ} tiny={tiny} counts={counts} ' \
                            f'budget={budget}: {k} differs'
                    n_cmp += 1
            del G
    return f'{n_cmp} assignments compared on {dev}'


# ==========================================================================
# 3. giou
# ==========================================================================
@check('3. GIoU: aligned == torchvision generalized_box_iou().diag()')
def t_giou(dev):
    from torchvision.ops import generalized_box_iou
    from yolo_world.models.detectors.yolo_iod import \
        aligned_generalized_box_iou
    g = torch.Generator().manual_seed(0)
    n = 0
    for dtype in (torch.float32, torch.float64, torch.float16):
        for K in (1, 7, 600):
            xy = torch.rand(K, 2, generator=g) * 100
            wh = torch.rand(K, 2, generator=g) * 20 + 0.5
            b1 = torch.cat([xy, xy + wh], -1)
            sh = (torch.rand(K, 2, generator=g) - 0.5) * 30
            wh2 = wh * (0.5 + torch.rand(K, 2, generator=g))
            b2 = torch.cat([xy + sh, xy + sh + wh2], -1)
            b2[::5] = b1[::5]                         # identical boxes
            b2[1::7] = b1[1::7] + 200                 # far apart
            w = torch.rand(K, generator=g)
            try:
                p1 = b1.to(dev, dtype).requires_grad_()
                p2 = b2.to(dev, dtype).requires_grad_()
                ref = generalized_box_iou(p1, p2).diag()
                (ref * w.to(dev, ref.dtype)).sum().backward()
            except RuntimeError as e:
                if dtype == torch.float16:
                    print(f'    (float16 not supported on {dev}: {e})')
                    break
                raise
            q1 = b1.to(dev, dtype).requires_grad_()
            q2 = b2.to(dev, dtype).requires_grad_()
            new = aligned_generalized_box_iou(q1, q2)
            (new * w.to(dev, new.dtype)).sum().backward()
            assert ref.dtype == new.dtype and torch.equal(ref, new), \
                f'values differ ({dtype}, K={K}): max ' \
                f'{(ref - new).abs().max().item()}'
            assert torch.equal(p1.grad, q1.grad) and \
                torch.equal(p2.grad, q2.grad), \
                f'gradients differ ({dtype}, K={K}): max ' \
                f'{(p1.grad - q1.grad).abs().max().item()}'
            n += 1
    return f'{n} cases (values + gradients) on {dev}'


# ==========================================================================
# 4. IKS loop
# ==========================================================================
class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.image_model = nn.Module()
        self.backbone.image_model.stem = nn.Module()
        self.backbone.image_model.stem.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.backbone.image_model.c1 = nn.Conv2d(8, 16, 3, padding=1)
        self.backbone.image_model.bn = nn.BatchNorm2d(16)
        self.neck = nn.Module()
        self.neck.attn_block = nn.Module()
        self.neck.attn_block.guide_fc = nn.Linear(16, 16)
        self.neck.c2 = nn.Conv2d(16, 16, 1)
        self.bbox_head = nn.Module()
        self.bbox_head.cls_contrasts = nn.Conv2d(16, 4, 1)
        self.bbox_head.reg = nn.Conv2d(16, 4, 3, padding=1)
        self.bbox_head.lin = nn.Linear(4, 4)

    def data_preprocessor(self, batch, training=True):
        return batch

    def parse_losses(self, losses):
        return losses['loss'], {}

    def forward(self, x):
        y = self.backbone.image_model.stem.conv(x)
        y = self.backbone.image_model.bn(self.backbone.image_model.c1(y))
        y = self.neck.c2(y) + self.neck.attn_block.guide_fc(
            y.mean((2, 3)))[:, :, None, None]
        o = self.bbox_head.reg(y) + self.bbox_head.cls_contrasts(y)
        o = self.bbox_head.lin(o.mean((2, 3)))
        return {'loss': (o ** 2).mean()}


class _Wrap(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.module = inner

    def _run_forward(self, data, mode='loss'):
        return self.module(data)


class _OW:
    def __init__(self, params, every, poison):
        self.opt = torch.optim.AdamW(params, lr=1e-2)
        self.every, self.n, self.poison = every, 0, poison
        self.model = None

    def optim_context(self, loop):
        return contextlib.nullcontext()

    def scale_loss(self, loss):
        return loss

    def backward(self, loss):
        loss.backward()
        self.n += 1
        for name, p in self.model.named_parameters():   # nan / inf grads
            if p.grad is not None and (name, self.n) in self.poison:
                p.grad.view(-1)[0] = self.poison[(name, self.n)]

    def should_update(self):
        return self.n % self.every == 0

    def step(self):
        # like AMP's GradScaler: a step with nan/inf gradients is skipped
        if all(bool(torch.isfinite(p.grad).all())
               for g in self.opt.param_groups for p in g['params']
               if p.grad is not None):
            self.opt.step()

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=False)


def _ref_accum(model, gmap):            # original run_cal_grad_iter body
    for name, param in model.named_parameters():
        if 'contrasts' in name:
            continue
        if 'module.backbone.image_model.stem.conv.weight' in name:
            continue
        if 'module.backbone.text_model.unknown_text_feats' in name:
            continue
        if param.grad is not None:
            if torch.isnan(param.grad).any() or \
                    torch.isinf(param.grad).any():
                continue
            if name not in gmap:
                gmap[name] = {'grad': torch.abs(
                    param.grad.detach().clone()), 'param': param}
            else:
                gmap[name]['grad'] += torch.abs(param.grad.detach())


@check('4. IKS loop: nan check, slim ori_model, _foreach restore == original')
def t_iks(dev):
    from yolo_world.engine.runner.gps_loops import (EpochBasedTrainGPSLoop,
                                                    _freeze_all_linear)
    # two model copies are trained side by side: on a GPU, cuDNN's default
    # (non-deterministic) convolution backward would make even two runs of
    # the SAME code differ in the last bits, so use deterministic kernels
    saved = (torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        return _t_iks_body(dev, EpochBasedTrainGPSLoop, _freeze_all_linear)
    finally:
        (torch.backends.cudnn.deterministic,
         torch.backends.cudnn.benchmark) = saved


def _t_iks_body(dev, EpochBasedTrainGPSLoop, _freeze_all_linear):
    torch.manual_seed(0)
    base = _Wrap(_Inner()).to(dev)
    _freeze_all_linear(base)
    m_new, m_ref = copy.deepcopy(base), copy.deepcopy(base)
    poison = {('module.neck.c2.weight', 2): float('nan'),
              ('module.bbox_head.reg.weight', 3): float('inf'),
              ('module.backbone.image_model.c1.weight', 5): float('-inf')}
    data = [torch.randn(2, 3, 8, 8, device=dev) for _ in range(12)]

    def make_loop(model, every):
        ow = _OW([p for p in model.parameters() if p.requires_grad], every,
                 poison)
        ow.model = model
        runner = SimpleNamespace(model=model, optim_wrapper=ow,
                                 call_hook=lambda *a, **k: None)
        loop = EpochBasedTrainGPSLoop.__new__(EpochBasedTrainGPSLoop)
        # BaseLoop.runner is a read-only property over _runner
        loop._runner, loop.grad_accum_map, loop._iter = runner, {}, 0
        loop.ori_model, loop._restore_cache = None, None
        return loop, ow

    # (a) importance pass (accumulation 2, as on 2 GPUs)
    loop, _ = make_loop(m_new, 2)
    ow_ref = _OW([p for p in m_ref.parameters() if p.requires_grad], 2,
                 poison)
    ow_ref.model = m_ref
    gref = {}
    for i, x in enumerate(data[:6]):
        loop.run_cal_grad_iter(i, x)
        loss = m_ref._run_forward(x)['loss']
        ow_ref.backward(loss)
        _ref_accum(m_ref, gref)
        if ow_ref.should_update():
            ow_ref.step()
            ow_ref.zero_grad()
    assert loop.grad_accum_map.keys() == gref.keys()
    for k in gref:
        assert torch.equal(loop.grad_accum_map[k]['grad'], gref[k]['grad']), k
    # (b) training with masks: slim ori_model + cached _foreach restore
    torch.manual_seed(1)
    m_new, m_ref = copy.deepcopy(base), copy.deepcopy(base)
    masks = {n: (torch.rand_like(p) > 0.7).float()
             for n, p in base.named_parameters()
             if p.requires_grad and p.dim() > 2}
    loop, _ = make_loop(m_new, 2)
    loop.grad_mask = {k: v.clone() for k, v in masks.items()}
    loop.init_ori_model()
    ori_full = copy.deepcopy(m_ref)                 # original init_ori_model
    ori_ref = {n: p for n, p in ori_full.named_parameters()}
    for n, t in loop.ori_model.items():
        assert torch.equal(t, ori_ref[n]), n
    ow_ref = _OW([p for p in m_ref.parameters() if p.requires_grad], 2, {})
    ow_ref.model = m_ref
    loop.runner.optim_wrapper.poison = {}
    for i, x in enumerate(data):
        loop.run_iter(i, x)
        ow_ref.backward(m_ref._run_forward(x)['loss'])
        if ow_ref.should_update():
            ow_ref.step()
            for pn, p in m_ref.named_parameters():   # original restore
                if not p.requires_grad:
                    continue
                if len(p.shape) > 2:
                    with torch.no_grad():
                        mk = masks[pn]
                        p.mul_(mk).add_(ori_ref[pn] * (1 - mk))
            ow_ref.zero_grad()
    for (n, a), (_, b) in zip(m_new.named_parameters(),
                              m_ref.named_parameters()):
        assert torch.equal(a, b), f'parameter {n} differs'
    return (f'{len(gref)} importance maps, {len(masks)} masked kernels, '
            f'{len(data)} iterations on {dev}')


# ==========================================================================
# 5. freeze before DDP
# ==========================================================================
@check('5. freeze before DDP == _freeze_all_linear after wrapping')
def t_freeze():
    from yolo_world.engine.runner.gps_loops import _freeze_all_linear
    from aitod.train import _ModulePrefixView
    inner = _Inner()
    inner.backbone.text_model = nn.Linear(4, 4)        # skipped by name
    a, b = copy.deepcopy(inner), copy.deepcopy(inner)
    _freeze_all_linear(_Wrap(a))                       # after wrapping
    _freeze_all_linear(_ModulePrefixView(b))           # train.py, before
    ra = {n: p.requires_grad for n, p in a.named_parameters()}
    rb = {n: p.requires_grad for n, p in b.named_parameters()}
    assert ra == rb, (ra, rb)
    return f'{sum(not v for v in ra.values())}/{len(ra)} tensors frozen ' \
           'in both'


# ==========================================================================
# 6. configs
# ==========================================================================
@check('6. configs: no validation in trainings, checkpoint every 5 epochs, '
       'find_unused_parameters=False')
def t_configs(tmp):
    from mmengine.config import Config
    from aitod.common import HP, SMOKE_HP, YOLOW_CKPT
    from aitod.gen_configs import write_config
    d = osp.join(tmp, 'cfg')
    os.makedirs(d, exist_ok=True)
    p0 = dict(classes=['a', 'b'], train_ann='t.json', train_img='/i/',
              train_texts='tt.json', val_ann='v.json', val_img='/i/',
              val_texts='vt.json', load_from=YOLOW_CKPT, importance=None,
              per_gpu=2, accum=1)
    msgs = []
    for kind in ('teacher', 'joint'):
        cfg = Config.fromfile(write_config(osp.join(d, f'{kind}.py'), kind,
                                           'c4_4', 1, dict(p0)))
        assert cfg.train_cfg.val_begin == cfg.max_epochs + 1 == \
            HP['max_epochs'] + 1, cfg.train_cfg
        assert cfg.default_hooks.checkpoint.interval == 5
        assert cfg.find_unused_parameters is False
        smoke = dict(p0, hp_override=dict(
            max_epochs=SMOKE_HP['max_epochs'],
            save_epoch_intervals=SMOKE_HP['save_epoch_intervals']))
        cs = Config.fromfile(write_config(osp.join(d, f'{kind}_s.py'), kind,
                                          'c4_4', 1, smoke))
        assert cs.default_hooks.checkpoint.interval == 1
        assert cs.train_cfg.val_begin == cs.max_epochs + 1
        fb = Config.fromfile(write_config(osp.join(d, f'{kind}_f.py'), kind,
                                          'c4_4', 1, dict(p0,
                                                          find_unused=True)))
        assert fb.find_unused_parameters is True
        old = Config.fromfile(write_config(
            osp.join(d, f'{kind}_o.py'), kind, 'c4_4', 1, dict(
                p0, hp_override=dict(train_val=True,
                                     save_epoch_intervals=1,
                                     find_unused_parameters=True))))
        assert 'val_begin' not in old.train_cfg
        assert old.default_hooks.checkpoint.interval == 1
        msgs.append(f'{kind}: val_begin={cfg.train_cfg.val_begin}')
    return ', '.join(msgs)


def run_all(tmp, device='cpu'):
    t_metric(tmp)
    t_assigner(device)
    t_giou(device)
    t_iks(device)
    t_freeze()
    t_configs(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        run_all(tmp, a.device)
    print('\n' + '=' * 70)
    for name, ok, msg in RESULTS:
        print(f'[{"IDENTICAL" if ok else "FAIL"}] {name}' +
              ('' if ok else f'\n        -> {msg}'))
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print('=' * 70 + f'\n({time.time() - t0:.0f} s)')
    if n_fail:
        print(f'RESULT: {n_fail} SPEED CHECK(S) FAILED -> do not use the '
              'new code; send this output')
        return 1
    print('RESULT: ALL SPEED CHANGES GIVE IDENTICAL RESULTS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
