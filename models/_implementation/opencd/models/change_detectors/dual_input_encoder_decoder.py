# Copyright (c) Open-CD. All rights reserved.
from typing import List, Optional

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from opencd.registry import MODELS
from mmseg.models.segmentors.base import BaseSegmentor
from mmseg.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         OptSampleList, SampleList, add_prefix)

from .siamencoder_decoder import SiamEncoderDecoder


def _branch_modality_from_samples(data_samples, device):
    """Read per-sample modality tags from metainfo (0=optical, 1=SAR)."""
    if not data_samples:
        return None
    if not all(
            hasattr(s, 'metainfo') and 'modality_from' in s.metainfo
            and 'modality_to' in s.metainfo for s in data_samples):
        return None
    mod_from = torch.tensor(
        [int(s.metainfo['modality_from']) for s in data_samples],
        device=device,
        dtype=torch.long)
    mod_to = torch.tensor(
        [int(s.metainfo['modality_to']) for s in data_samples],
        device=device,
        dtype=torch.long)
    return mod_from, mod_to


def _branch_modality_from_metas(batch_img_metas, device):
    if not batch_img_metas:
        return None
    if not all('modality_from' in m and 'modality_to' in m for m in batch_img_metas):
        return None
    mod_from = torch.tensor(
        [int(m['modality_from']) for m in batch_img_metas],
        device=device,
        dtype=torch.long)
    mod_to = torch.tensor(
        [int(m['modality_to']) for m in batch_img_metas],
        device=device,
        dtype=torch.long)
    return mod_from, mod_to


@MODELS.register_module()
class DIEncoderDecoder_MoE(SiamEncoderDecoder):
    """SiamEncoderDecoder with MoE (Mixture of Experts) support.

    This class extends SiamEncoderDecoder to handle the additional gate_loss
    returned by the MoE-enabled backbone.
    """

    def extract_feat(self, inputs: Tensor, data_samples: SampleList = None):
        """Extract features from images and return gate_loss from MoE.

        Args:
            inputs (Tensor): Input tensor with shape (N, C, H, W).
            data_samples (list[:obj:`SegDataSample`], optional): Used to pass
                modality tags to modality-aware backbones.

        Returns:
            Tuple[List[Tensor], Tensor]: A tuple containing:
                - List of feature maps from the backbone.
                - Gate loss from the MoE modules.
        """
        # Split input into two images (from and to)
        img_from, img_to = torch.split(inputs, self.backbone_inchannels, dim=1)
        branch_modality = _branch_modality_from_samples(data_samples, inputs.device)
        backbone_outputs = self.backbone(
            img_from, img_to, branch_modality=branch_modality)
        if isinstance(backbone_outputs, tuple):
            if len(backbone_outputs) == 3:
                features, gate_loss, uncertainty_loss = backbone_outputs
            elif len(backbone_outputs) == 2:
                features, gate_loss = backbone_outputs
                uncertainty_loss = None
            else:
                raise ValueError(
                    f'Unexpected MoE backbone output arity: {len(backbone_outputs)}')
        else:
            features = backbone_outputs
            gate_loss = None
            uncertainty_loss = None

        # Apply neck if exists
        if self.with_neck:
            features = self.neck(features)

        return features, gate_loss, uncertainty_loss

    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            inputs (Tensor): Input images.
            data_samples (list[:obj:`SegDataSample`]): The seg data samples.
                It usually includes information such as `metainfo` and `gt_sem_seg`.

        Returns:
            dict[str, Tensor]: A dictionary of loss components, including:
                - Main segmentation loss.
                - Auxiliary loss (if applicable).
                - Gate loss from MoE modules.
        """
        # Extract features and gate_loss
        features, gate_loss, uncertainty_loss = self.extract_feat(
            inputs, data_samples)

        # Calculate main segmentation loss
        losses = dict()
        loss_decode = self._decode_head_forward_train(features, data_samples)
        losses.update(loss_decode)

        # Calculate auxiliary loss (if applicable)
        if self.with_auxiliary_head:
            loss_aux = self._auxiliary_head_forward_train(features, data_samples)
            losses.update(loss_aux)

        # Add gate_loss to the loss dictionary
        if gate_loss is not None:
            losses['gate_loss'] = gate_loss
        if uncertainty_loss is not None:
            losses['uncertainty_loss'] = uncertainty_loss

        return losses

    def _forward(self, inputs, data_samples=None):
        features, _, _ = self.extract_feat(inputs, data_samples)
        return self.decode_head.forward(features)

    def encode_decode(self, inputs, batch_img_metas):
        features, _, _ = self.extract_feat(inputs)
        return self.decode_head.predict(features, batch_img_metas, self.test_cfg)
