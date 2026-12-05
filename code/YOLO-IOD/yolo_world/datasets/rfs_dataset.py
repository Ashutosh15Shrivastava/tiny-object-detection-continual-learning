# Added for BTPYOLOAITOD: improvement A2 (rfs).
"""Repeat-factor sampling (Gupta et al., LVIS, CVPR 2019) for one stage.

For every class c of the stage:
    f_c = (training images of this stage that contain c) / (all images)
For every image i (its classes C_i, ground truth only):
    r_i = max(1, max_{c in C_i} sqrt(thr / f_c)),   capped at max_repeat
An image is used r_i times per epoch on average: floor(r_i) times, plus one
more time with probability r_i - floor(r_i) (drawn once with a fixed seed,
so every epoch and every resumed run uses the same list).
Classes that are rare in the stage (f_c < thr) are seen more often; images
with only frequent classes keep r_i = 1. Only real ground truth counts:
CPR "unknown_*" boxes and old-class pseudo-labels (score < 1) are ignored.
The epoch becomes longer by the number of extra repeats.
The mosaic / mix-up partners are drawn from the same repeated list.
"""
import math
import random
from collections import Counter

from mmengine.dataset.base_dataset import force_full_init
from mmengine.logging import print_log
from mmyolo.registry import DATASETS

from .mm_dataset import MultiModalDataset


def repeat_factors(image_classes, thr, max_repeat):
    """image_classes: list (one entry per image) of sets of class names.
    Returns (per-image repeat factors, per-class (f_c, r_c))."""
    n = max(1, len(image_classes))
    count = Counter(c for cs in image_classes for c in cs)
    cls = {c: (k / n, min(max_repeat, max(1.0, math.sqrt(thr / (k / n)))))
           for c, k in count.items()}
    factors = [max([cls[c][1] for c in cs], default=1.0)
               for cs in image_classes]
    return factors, cls


def repeated_indices(factors, seed):
    rng = random.Random(seed)
    idx = []
    for i, r in enumerate(factors):
        k = int(math.floor(r))
        if rng.random() < r - k:
            k += 1
        idx.extend([i] * k)
    return idx


@DATASETS.register_module()
class RepeatFactorMultiModalDataset(MultiModalDataset):
    """MultiModalDataset whose index list repeats rare-class images."""

    def __init__(self, *args, repeat_thr: float = 0.2,
                 max_repeat: float = 4.0, repeat_seed: int = 0, **kwargs):
        self.repeat_thr = float(repeat_thr)
        self.max_repeat = float(max_repeat)
        self.repeat_seed = int(repeat_seed)
        self._indices = None
        super().__init__(*args, **kwargs)

    def full_init(self) -> None:
        if self._fully_initialized:
            return
        super().full_init()          # sets self._ori_len = len(inner)
        n_inner = self._ori_len
        names = list(self.dataset.metainfo.get('classes', ()))
        image_classes = []
        for i in range(n_inner):
            info = self.dataset.get_data_info(i)
            cs = set()
            for ins in info.get('instances', []):
                if ins.get('ignore_flag', 0):
                    continue
                if float(ins.get('bbox_score', 1.0)) < 1.0:
                    continue          # old-class pseudo label
                lab = ins['bbox_label']
                name = names[lab] if lab < len(names) else str(lab)
                if name.startswith('unknown'):
                    continue          # CPR unknown box
                cs.add(name)
            image_classes.append(cs)
        factors, cls = repeat_factors(image_classes, self.repeat_thr,
                                      self.max_repeat)
        self._indices = repeated_indices(factors, self.repeat_seed)
        self._ori_len = len(self._indices)
        lines = [f'[A2 rfs] thr={self.repeat_thr} max_repeat='
                 f'{self.max_repeat}: {n_inner} images -> {self._ori_len} '
                 f'samples per epoch (x{self._ori_len / max(1, n_inner):.2f})']
        for c, (f, r) in sorted(cls.items(), key=lambda x: x[1][0]):
            lines.append(f'    {c:16s} f_c = {f:.4f}   r_c = {r:.2f}')
        print_log('\n'.join(lines), logger='current')

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        # mosaic draws random.randint(0, len(dataset)), which can be len
        inner = self._indices[idx % len(self._indices)]
        return super().get_data_info(inner)
