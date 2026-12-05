# Added for BTPYOLOAITOD: improvement A5 (p2_head).
"""MultiModalYOLOBackbone whose image backbone also returns stage 1 (C2,
stride 4). The image backbone itself (and its pre-trained weights) is
unchanged; only the list of returned stages grows from (2, 3, 4) to
(1, 2, 3, 4). The P2 neck (necks/p2_pafpn.py) uses C2."""
from typing import Sequence

from mmyolo.registry import MODELS

from .mm_backbone import MultiModalYOLOBackbone


@MODELS.register_module()
class MultiModalYOLOBackboneP2(MultiModalYOLOBackbone):

    def __init__(self, *args, image_out_indices: Sequence[int] = (1, 2, 3, 4),
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.image_model.out_indices = tuple(image_out_indices)
