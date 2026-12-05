"""V2, improvement C4: weight interpolation between the old and the new model
(evaluation only; no training).

    theta = alpha x theta_old + (1 - alpha) x theta_new

for every parameter / buffer of the incremental (new) model that the old
model has under the same name with the same shape and a floating-point
type, in the model weights ('state_dict') and in the EMA weights
('ema_state_dict', which the evaluation uses). Everything else (the frozen
teachers inside the incremental checkpoint, integer buffers such as BN
counters, layers the old model does not have) is kept from the new model.
The new checkpoint is written next to the run (atomic) and evaluated with
the incremental model's config by the pipeline.
"""
import argparse
import os

import torch

SKIP_PREFIXES = ('ori_model.', 'cur_model.')


def blend(new_sd, old_sd, alpha, prefix=''):
    """Returns (blended dict, number of blended tensors, names kept)."""
    out, n, kept = {}, 0, []
    for k, v in new_sd.items():
        core = k[len(prefix):] if prefix and k.startswith(prefix) else k
        o = old_sd.get(k)
        if (torch.is_tensor(v) and torch.is_tensor(o) and
                v.shape == o.shape and v.is_floating_point() and
                not core.startswith(SKIP_PREFIXES)):
            out[k] = (alpha * o.to(v.dtype) + (1 - alpha) * v).clone()
            n += 1
        else:
            out[k] = v
            if torch.is_tensor(v) and not core.startswith(SKIP_PREFIXES):
                kept.append(k)
    return out, n, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True, help='previous-stage checkpoint')
    ap.add_argument('--new', required=True, help='incremental checkpoint')
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert 0.0 <= a.alpha <= 1.0
    old = torch.load(a.old, map_location='cpu')
    new = torch.load(a.new, map_location='cpu')
    out = dict(new)
    sd, n_sd, kept = blend(new['state_dict'], old['state_dict'], a.alpha)
    out['state_dict'] = sd
    msg = f'state_dict: {n_sd} tensors blended, {len(kept)} kept from new'
    if 'ema_state_dict' in new and 'ema_state_dict' in old:
        ema, n_ema, kept_e = blend(new['ema_state_dict'],
                                   old['ema_state_dict'], a.alpha,
                                   prefix='module.')
        out['ema_state_dict'] = ema
        msg += f'; ema_state_dict: {n_ema} blended, {len(kept_e)} kept'
    elif 'ema_state_dict' in new:
        raise SystemExit('the old checkpoint has no EMA weights: cannot blend '
                         'the EMA weights used by the evaluation')
    if n_sd == 0:
        raise SystemExit('no parameter could be blended (different models?)')
    out.pop('optimizer', None)       # not needed for evaluation
    out.setdefault('meta', {})
    out['meta'] = dict(out['meta'], c4_weight_interp=dict(
        alpha=a.alpha, old=os.path.abspath(a.old),
        new=os.path.abspath(a.new)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + '.tmp'
    torch.save(out, tmp)
    os.replace(tmp, a.out)
    print(f'[C4] alpha={a.alpha}: {msg} -> {a.out}', flush=True)
    if kept:
        print(f'[C4] kept from the new model (no match in the old one), '
              f'first few: {kept[:8]}', flush=True)


if __name__ == '__main__':
    main()
