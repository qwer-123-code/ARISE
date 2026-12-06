# Copyright (c) Open-CD. All rights reserved.
"""Segmentor that hands the input tensor to a cell-gate decode head.

Same contract as ``DIEncoderDecoder_MoE_FRR``: stash the backbone input only
when the head sets ``requires_image``. A separate class so the FRR run keeps
its own type name.
"""

from opencd.registry import MODELS
from .dual_input_encoder_decoder import DIEncoderDecoder_MoE


@MODELS.register_module()
class DIEncoderDecoder_MoE_CellGate(DIEncoderDecoder_MoE):
    """``DIEncoderDecoder_MoE`` that exposes the input to the cell-gate head."""

    def extract_feat(self, inputs, data_samples=None):
        outputs = super().extract_feat(inputs, data_samples)
        if getattr(self.decode_head, 'requires_image', False):
            self.decode_head.set_image(inputs)
        return outputs

    def train(self, mode=True):
        super().train(mode)
        if not (mode and getattr(self.decode_head, 'freeze_coarse', False)):
            return self
        self.backbone.eval()
        self.decode_head.eval()
        for name, param in self.named_parameters():
            param.requires_grad = ('cell_fc' in name) or ('refine_scale' in name)
        return self
