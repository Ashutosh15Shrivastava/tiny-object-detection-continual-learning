# Added for BTPYOLOAITOD: improvement A5 (p2_head).
"""YOLO-World PAFPN with an extra stride-4 (P2) output.

The original neck turns the backbone outputs C3, C4, C5 (strides 8, 16, 32)
into P3, P4, P5. Very tiny objects (< 8 px) are smaller than one stride-8
cell, so most of them cannot get a positive sample at P3.
This neck runs the ORIGINAL neck unchanged on (C3, C4, C5) and adds
    P2 = CSPLayerWithTwoConv( concat( upsample_x2(P3), C2 ) )
where C2 is the backbone stage-1 output (stride 4). The outputs are returned
in the order (P3, P4, P5, P2): the pre-trained neck and head layers keep
their names and indices, so the YOLO-World checkpoint loads into them
exactly as before; only the P2 layers (names starting with 'p2_') and the
4th head level are new. Strides in the config: [8, 16, 32, 4].
"""
from typing import List

import torch
import torch.nn as nn
from torch import Tensor

from mmyolo.models.layers import CSPLayerWithTwoConv
from mmyolo.models.utils import make_divisible, make_round
from mmyolo.registry import MODELS

from .yolo_world_pafpn import YOLOWorldPAFPN


@MODELS.register_module()
class YOLOWorldPAFPNWithP2(YOLOWorldPAFPN):

    def __init__(self, *args, p2_in_channels: int = 128,
                 p2_out_channels: int = 256, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        out0 = self.out_channels[0] if isinstance(
            self.out_channels, (list, tuple)) else self.out_channels
        c3 = make_divisible(out0, self.widen_factor)
        c2 = make_divisible(p2_in_channels, self.widen_factor)
        cout = make_divisible(p2_out_channels, self.widen_factor)
        self.p2_upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.p2_block = CSPLayerWithTwoConv(
            c3 + c2, cout,
            num_blocks=make_round(self.num_csp_blocks, self.deepen_factor),
            add_identity=False, norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

    def forward(self, img_feats: List[Tensor], txt_feats: Tensor = None):
        assert len(img_feats) == len(self.in_channels) + 1, \
            'P2 neck expects (C2, C3, C4, C5) from the backbone'
        outs = super().forward(list(img_feats[1:]), txt_feats)
        p2 = self.p2_block(torch.cat([self.p2_upsample(outs[0]),
                                      img_feats[0]], 1))
        return tuple(outs) + (p2, )
