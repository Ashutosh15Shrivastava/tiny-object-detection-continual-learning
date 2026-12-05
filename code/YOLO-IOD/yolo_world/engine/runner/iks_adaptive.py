# Added for BTPYOLOAITOD: improvement B2 (adaptive_iks). numpy only, so the
# same code is used in training and in aitod/calibrate_iks.py.
"""Choose the IKS base ratio K of a stage from the importance mass.

YOLO-IOD's IKS (gps_loops.py) keeps, in every conv layer l, the
    n_l = int(min(w_l * K, up_ratio) * N_l)
(kernel, input-channel) pairs with the largest importance I (accumulated
|gradient| of one pass over the stage's data), where w_l is the layer's mean
importance divided by the mean over all layers and N_l the number of pairs.
K is fixed in v1 (paper: 20 % base stage, 12 % incremental stages).

Coverage of K: the share of each layer's total importance held by its
selected pairs, averaged over the layers:
    C(K) = mean_l  sum_{top n_l} I / sum_all I
C grows with K. B2 picks the smallest K with C(K) >= target, inside
[lo * K0, hi * K0] (K0 = the paper ratio). The target is the coverage that
the paper ratio reached in the v1 runs (calibrate_iks.py), so a stage whose
importance is spread out (much new knowledge to learn) gets more trainable
kernels and a stage whose importance is concentrated gets fewer.
"""
import numpy as np


def kernel_importance(grad_abs_4d):
    """(out, in, kh, kw) accumulated |grad| -> (out, in) importance, exactly
    as gps_loops.prune_by_percentile_gradient_per_cell computes it."""
    g = np.asarray(grad_abs_4d)
    return np.mean(np.abs(g.reshape(g.shape[0], g.shape[1], -1)), axis=2)


def layer_weights(importance):
    """name -> w_l (same formula as prune_with_layer_weighting)."""
    means = {n: float(np.mean(np.abs(v))) for n, v in importance.items()}
    avg = sum(means.values()) / max(1, len(means))
    return {n: m / avg if avg > 0 else 1.0 for n, m in means.items()}


def coverage_curves(importance):
    """name -> (cumulative share of importance, sorted from the largest)."""
    curves = {}
    for n, v in importance.items():
        flat = np.sort(np.abs(np.asarray(v, dtype=np.float64)).ravel())[::-1]
        tot = flat.sum()
        if flat.size == 0:
            continue
        cum = np.cumsum(flat) / tot if tot > 0 else \
            np.linspace(1.0 / flat.size, 1.0, flat.size)
        curves[n] = cum
    return curves


def coverage(curves, weights, K, up_ratio):
    vals = []
    for n, cum in curves.items():
        ratio = min(weights.get(n, 1.0) * K, up_ratio)
        top_n = int(max(1, int(ratio * cum.size)))
        vals.append(float(cum[min(top_n, cum.size) - 1]))
    return float(np.mean(vals)) if vals else 0.0


def solve_ratio(curves, weights, target, K0, lo, hi, up_ratio, iters=40):
    """Smallest K in [lo*K0, hi*K0] with coverage(K) >= target."""
    a, b = lo * K0, hi * K0
    if coverage(curves, weights, a, up_ratio) >= target:
        return a
    if coverage(curves, weights, b, up_ratio) < target:
        return b
    for _ in range(iters):
        m = (a + b) / 2
        if coverage(curves, weights, m, up_ratio) >= target:
            b = m
        else:
            a = m
    return b
