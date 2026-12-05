"""BTP live demo, DGX side: turn trained checkpoints into small stand-alone
detectors that a laptop can load, and check that they give the same boxes.

Read-only for every project: it reads configs + checkpoints and writes only
into --pack (e.g. /home/ashutosh/BTPDEMO/live_pack).

  --mode ref     run the ORIGINAL model (its own repo/venv) on the check
                 images and save the boxes            -> <pack>/_check/<name>_ref.json
  --mode deploy  (V2 repo/venv) write the stand-alone config + student-only
                 fp16 weights, load them like the laptop will, run the same
                 images and compare with the reference -> PASS / FAIL

Stand-alone model = the student of a YOLO-IOD stage (the weights the AP
numbers come from: EMA weights in ckpt['state_dict']), without the two
frozen teachers (keys ori_model.* / cur_model.*) and without optimizer state.
For a task config, the detector type becomes YOLOWorldDetector and the
teacher/KD settings are removed: the same conversion yolo_iod.py itself does
when it builds a teacher from a task config.
"""
import argparse
import json
import os
import os.path as osp
import shutil
import sys


def load_texts(classes):
    return [[c.strip()] for c in classes.split(',')]


def run_model(model, images, texts, inference_detector):
    import torch
    out = {}
    for p in images:
        with torch.no_grad():
            r = inference_detector(model, p, texts).pred_instances
        k = r.scores >= 0.05
        out[osp.basename(p)] = [b + [int(l), float(s)] for b, l, s in zip(
            r.bboxes[k].tolist(), r.labels[k].tolist(), r.scores[k].tolist())]
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['ref', 'deploy'], required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--label', default='')
    ap.add_argument('--dataset', default='aitod')
    ap.add_argument('--repo', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--classes', required=True)
    ap.add_argument('--images', required=True, help='comma-separated image paths for the check')
    ap.add_argument('--pack', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    sys.path.insert(0, osp.join(a.repo, 'script'))
    import torch
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 16 * 2**30 / tot), 0)
    from inference import inference_detector
    from mmdet.apis import init_detector
    texts = load_texts(a.classes)
    images = [p for p in a.images.split(',') if p]
    chk = osp.join(a.pack, '_check')
    os.makedirs(chk, exist_ok=True)
    ref_path = osp.join(chk, a.name + '_ref.json')

    if a.mode == 'ref':
        model = init_detector(a.config, a.ckpt, device='cuda:0')
        json.dump(run_model(model, images, texts, inference_detector), open(ref_path, 'w'))
        print(f'[pack] reference boxes saved: {ref_path}', flush=True)
        return

    # ---------- deploy: stand-alone config ----------
    from mmengine.config import Config
    cfg = Config.fromfile(a.config)
    m = cfg.model
    if m.get('type') == 'YOLOIODDetector':
        m['type'] = 'YOLOWorldDetector'
        for k in ('load_from_weight', 'ori_setting', 'cur_setting', 'kd_cfg'):
            m.pop(k, None)
    cfg.load_from = None
    tm = m['backbone']['text_model']
    meta = {'name': a.name, 'label': a.label, 'dataset': a.dataset,
            'classes': [t[0] for t in texts], 'unknown_file': None,
            'source_config': a.config, 'source_ckpt': a.ckpt}
    unk = tm.get('cls_unknown_weight_path')
    if unk:  # base stage: unknown-class prototypes (small .pt)
        meta['unknown_file'] = a.name + '_unknown.pt'
        shutil.copy(unk, osp.join(a.pack, meta['unknown_file']))
    clip_src = tm['model_name']
    cfg_path = osp.join(a.pack, a.name + '.py')
    cfg.dump(cfg_path)
    # ---------- deploy: student-only fp16 weights ----------
    ck = torch.load(a.ckpt, map_location='cpu')
    sd = {k: (v.half() if torch.is_floating_point(v) else v)
          for k, v in ck['state_dict'].items()
          if not (k.startswith('ori_model.') or k.startswith('cur_model.'))}
    w_path = osp.join(a.pack, a.name + '.pth')
    torch.save({'state_dict': sd, 'meta': {'classes': meta['classes']}}, w_path)
    del ck
    json.dump(meta, open(osp.join(a.pack, a.name + '.json'), 'w'), indent=1)
    # CLIP text encoder folder (shared by all models), needed files only
    clip_dst = osp.join(a.pack, 'clip-vit-base-patch32')
    if not osp.isdir(clip_dst):
        os.makedirs(clip_dst)
        have_st = osp.exists(osp.join(clip_src, 'model.safetensors'))
        for f in os.listdir(clip_src):
            if f.endswith(('.h5', '.msgpack', '.onnx')) or f.startswith('.'):
                continue
            if have_st and f == 'pytorch_model.bin':
                continue
            if osp.isfile(osp.join(clip_src, f)):
                shutil.copy(osp.join(clip_src, f), clip_dst)
    # ---------- load exactly like the laptop and compare ----------
    lcfg = Config.fromfile(cfg_path)
    lcfg.model['backbone']['text_model']['model_name'] = clip_dst
    if meta['unknown_file']:
        lcfg.model['backbone']['text_model']['cls_unknown_weight_path'] = osp.join(a.pack, meta['unknown_file'])
    model = init_detector(lcfg, w_path, device='cuda:0')
    got = run_model(model, images, texts, inference_detector)
    ref = json.load(open(ref_path))
    n = ok = 0
    for f, rb in ref.items():
        gb = got.get(f, [])
        for r in rb:
            if r[5] < 0.1:
                continue
            n += 1
            if any(g[4] == r[4] and abs(g[5] - r[5]) < 0.02 and iou(g, r) > 0.95 for g in gb):
                ok += 1
    frac = ok / n if n else 1.0
    res = 'PASS' if frac >= 0.97 else 'FAIL'
    print(f'[pack] {a.name}: {ok}/{n} reference boxes (score >= 0.1) reproduced '
          f'({frac:.1%}) -> {res}; weights {osp.getsize(w_path) / 2**20:.0f} MB', flush=True)
    open(osp.join(chk, a.name + '_' + res), 'w').write(f'{ok}/{n}\n')
    if res == 'FAIL':
        sys.exit(2)


if __name__ == '__main__':
    main()
