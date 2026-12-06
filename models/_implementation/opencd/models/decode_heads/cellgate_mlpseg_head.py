# Copyright (c) Open-CD. All rights reserved.
"""Cell-gate sub-cell placement on ``MLPSegHead``.

The stock head predicts coarse logits on a fixed grid (128x128 in ARISE).
SCG pools the coarse class margin onto the H/4 by W/4 grid to guide one
correction per 4x4 input cell. The baseline is the bilinearly upsampled logits.

This head leaves uniform cells on that interpolation. A cell is refined only
when a continuous gate opens, and the gate has no learned scale that could
open the whole map:

* the coarse margin is near zero (``1 - |tanh(margin)|``);
* the cell's margin disagrees with its four neighbours;
* both input slots are rougher inside this cell than in their neighbouring
  cells, so a thin structure the coarse grid averaged away can still be
  placed. One slot alone (SAR speckle) does not open the gate.

The three terms are combined by a hard max and then a steep sigmoid centred
at 0.5, so a uniform cell lands near 0 rather than at a log-sum-exp floor.
The coarse margin is detached before the gate, so opening the gate cannot
push the stock head toward "uncertain everywhere".

The residual reads that cell's own 4x4 input patch, its coarse margin, and the
four neighbouring margins. The last linear is zero-initialised, so step 0 is
still the bilinear upsample of the stock head. The mix scale starts away from
0: if both the last linear and the scale start at 0, the product has no
gradient and the branch stays identically zero.

The input tensor is handed over by ``DIEncoderDecoder_MoE_CellGate``.
``pad_shape == img_shape`` is assumed, as for the other heads in this project.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.models.utils import resize

from opencd.registry import MODELS
from .mlpseg_head import MLPSegHead


@MODELS.register_module()
class ChangeClassDiceLoss(nn.Module):
    """Per-image softmax Dice for the changed class of a binary mask."""

    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = float(loss_weight)

    @property
    def loss_name(self):
        return 'loss_change_dice'

    def forward(self, logits, target, weight=None, ignore_index=255):
        if weight is not None:
            raise ValueError('ChangeClassDiceLoss expects all valid pixels and no sampler.')
        valid = target.ne(ignore_index)
        changed = (target.eq(1) & valid).flatten(1)
        probability = logits.float().softmax(dim=1)[:, 1]
        probability = probability.masked_fill(~valid, 0).flatten(1)
        intersection = (probability * changed).sum(dim=1)
        denominator = probability.sum(dim=1) + changed.sum(dim=1)
        epsilon = 1e-6
        dice = (2 * intersection + epsilon) / (denominator + epsilon)
        return self.loss_weight * (1 - dice).mean()


def _neighbor_mean_abs(margin):
    """Mean absolute difference between each cell and its four neighbours."""
    padded = F.pad(margin.unsqueeze(1), (1, 1, 1, 1), mode='replicate').squeeze(1)
    center = padded[:, 1:-1, 1:-1]
    acc = (padded[:, :-2, 1:-1] - center).abs()
    acc = acc + (padded[:, 2:, 1:-1] - center).abs()
    acc = acc + (padded[:, 1:-1, :-2] - center).abs()
    acc = acc + (padded[:, 1:-1, 2:] - center).abs()
    return acc / 4


def _neighbor_mean(values):
    """Mean of the four adjacent cells. ``values`` is ``(N, H, W)``."""
    padded = F.pad(values.unsqueeze(1), (1, 1, 1, 1), mode='replicate').squeeze(1)
    return (
        padded[:, :-2, 1:-1] + padded[:, 2:, 1:-1]
        + padded[:, 1:-1, :-2] + padded[:, 1:-1, 2:]) / 4


def _neighbor_stack(values):
    """Four adjacent cells stacked on a new last axis, order up, down, left, right."""
    padded = F.pad(values.unsqueeze(1), (1, 1, 1, 1), mode='replicate').squeeze(1)
    return torch.stack([
        padded[:, :-2, 1:-1],
        padded[:, 2:, 1:-1],
        padded[:, 1:-1, :-2],
        padded[:, 1:-1, 2:],
    ], dim=-1)


@MODELS.register_module()
class CellGateMLPSegHead(MLPSegHead):
    """Stock head plus a per-cell residual that is gated off on uniform cells.

    Args:
        out_size (tuple): Coarse logit size, as in ``MLPSegHead``.
        img_channels (int): Channels of the concatenated two-date input.
        cell (int): Output pixels on one side of an H/4 cell. 4 for a 256
            tile whose finest backbone grid is 64.
        hidden (int): Width of the per-cell MLP.
        residual_mix (float): Constant in front of ``tanh(s)``.
        init_scale (float): Initial ``s``. Must be non-zero. Step 0 is the
            baseline because the last linear is zero; a zero scale would
            also zero the gradient into that linear.
        gate_steepness (float): Slope of the sigmoid applied after the max of
            the three gate terms. Centred at 0.5.
        anchor_coarse (bool): Train the stock bilinear map with its own
            segmentation loss, and stop the cell residual from sending
            gradient into that map. The residual is added on top of a
            detached coarse map, so the shared backbone keeps the four-path
            objective. Used by historical presets.
        coarse_loss_weight (float): Weight of the coarse segmentation loss
            when training both predictions end to end. ARISE uses 0.5.
    """

    requires_image = True

    def __init__(self,
                 out_size,
                 img_channels=6,
                 cell=4,
                 hidden=32,
                 residual_mix=0.25,
                 init_scale=0.08,
                 gate_steepness=12.0,
                 anchor_coarse=False,
                 bound_residual=False,
                 use_cell_feat=False,
                 freeze_coarse=False,
                 coarse_loss_weight=0.0,
                 **kwargs):
        super().__init__(out_size=out_size, **kwargs)
        if self.num_classes < 2:
            raise ValueError('CellGateMLPSegHead expects a changed class at index 1.')
        if int(img_channels) % 2:
            raise ValueError('img_channels must split into two equal slots.')
        self.img_channels = int(img_channels)
        self.cell = int(cell)
        self.residual_mix = float(residual_mix)
        self.gate_steepness = float(gate_steepness)
        self.anchor_coarse = bool(anchor_coarse)
        self.bound_residual = bool(bound_residual)
        self.use_cell_feat = bool(use_cell_feat)
        self.freeze_coarse = bool(freeze_coarse)
        self.coarse_loss_weight = float(coarse_loss_weight)
        if self.coarse_loss_weight and (self.anchor_coarse or self.freeze_coarse):
            raise ValueError('Joint coarse supervision requires a trainable, attached coarse head.')

        # The input patch, this cell's margin, and the four neighbouring margins.
        # Optional: the fused feature already computed on this H/4 cell.
        in_dim = self.img_channels * self.cell * self.cell + 5
        if self.use_cell_feat:
            in_dim += int(self.channels)
        out_dim = self.num_classes * self.cell * self.cell
        self.cell_fc1 = nn.Linear(in_dim, hidden)
        self.cell_fc2 = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.cell_fc2.weight)
        nn.init.zeros_(self.cell_fc2.bias)
        self.refine_scale = nn.Parameter(torch.tensor([float(init_scale)]))

        self._cell_img = None
        self.last_residual = None
        self.last_gate = None

    def set_image(self, img):
        self._cell_img = img

    def _coarse(self, inputs):
        inputs = self._transform_inputs(inputs)
        outs = []
        for idx in range(len(inputs)):
            outs.append(
                resize(
                    input=self.convs[idx](inputs[idx]),
                    size=self.out_size,
                    mode=self.interpolate_mode,
                    align_corners=self.align_corners))
        fused = self.fusion_conv(torch.cat(outs, dim=1))
        return fused, self.cls_seg(fused)

    def _cell_std(self, img, gh, gw):
        cell = self.cell
        patches = img[:, :, :gh * cell, :gw * cell]
        patches = patches.reshape(
            img.shape[0], img.shape[1], gh, cell, gw, cell)
        var = patches.var(dim=(3, 5), unbiased=False).mean(dim=1)
        return var.clamp_min(0).sqrt()

    def _slot_excess(self, slot, gh, gw):
        """How much rougher this cell is than the mean of its four neighbours."""
        rough = self._cell_std(slot, gh, gw)
        excess = F.relu(rough - _neighbor_mean(rough))
        return (excess / (rough + 1e-6)).tanh()

    def _gate(self, coarse, img):
        """Per-cell gate in ``(0, 1)``. Uniform cells sit near 0.

        The coarse margin is detached: the gate reads it and does not train
        the stock head to become uncertain.
        """
        _, _, full_h, full_w = img.shape
        cell = self.cell
        if full_h % cell or full_w % cell:
            raise RuntimeError(
                f'image size {(full_h, full_w)} is not divisible by cell {cell}.')
        gh, gw = full_h // cell, full_w // cell
        # Coarse logits stay at out_size (128). TTA also feeds 192 and 320.
        # Adaptive pooling lands the margin on the H/4 cell grid. At 256 this
        # is the same 2x2 average as a fixed kernel.
        margin = coarse[:, 1] - coarse[:, 0]
        margin = F.adaptive_avg_pool2d(margin.unsqueeze(1), (gh, gw)).squeeze(1)
        # Gate path only. The residual still receives the live margin.
        frozen = margin.detach()

        uncertain = 1 - frozen.tanh().abs()
        disagree = _neighbor_mean_abs(frozen).tanh()

        half = img.shape[1] // 2
        texture = torch.minimum(
            self._slot_excess(img[:, :half], gh, gw),
            self._slot_excess(img[:, half:], gh, gw))

        raw = torch.maximum(torch.maximum(uncertain, disagree), texture)
        gate = torch.sigmoid(self.gate_steepness * (raw - 0.5))
        return gate, margin

    def _cell_residual(self, img, margin, cell_feat=None):
        b, channels, full_h, full_w = img.shape
        cell = self.cell
        gh, gw = full_h // cell, full_w // cell
        patches = img[:, :, :gh * cell, :gw * cell]
        patches = patches.reshape(b, channels, gh, cell, gw, cell)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(b, gh, gw, -1)
        neighbours = _neighbor_stack(margin)
        parts = [patches, margin.unsqueeze(-1), neighbours]
        if cell_feat is not None:
            parts.append(cell_feat)
        feat = torch.cat(parts, dim=-1)
        hidden = F.relu(self.cell_fc1(feat))
        out = self.cell_fc2(hidden)
        out = out.view(b, gh, gw, self.num_classes, cell, cell)
        out = out.permute(0, 3, 1, 4, 2, 5).contiguous()
        return out.view(b, self.num_classes, gh * cell, gw * cell)

    def _refine(self, inputs, detach_coarse=False):
        fused, coarse = self._coarse(inputs)
        img = self._cell_img
        if img is None:
            raise RuntimeError(
                'CellGateMLPSegHead needs the input tensor. Use '
                "model.type='DIEncoderDecoder_MoE_CellGate'.")

        size = img.shape[2:]
        logits = resize(
            input=coarse,
            size=size,
            mode='bilinear',
            align_corners=self.align_corners)

        gate, margin = self._gate(coarse, img)
        # The residual reads the margin. Detach it together with the coarse
        # map so this branch cannot move the four-path through the loss on
        # the refined output.
        margin_res = margin.detach() if detach_coarse else margin
        cell_feat = None
        if self.use_cell_feat:
            gh, gw = img.shape[2] // self.cell, img.shape[3] // self.cell
            pooled = F.adaptive_avg_pool2d(fused, (gh, gw))
            cell_feat = pooled.permute(0, 2, 3, 1).contiguous()
            if detach_coarse:
                cell_feat = cell_feat.detach()
        residual = self._cell_residual(img, margin_res, cell_feat)
        # Last linear is zero, so tanh(0) is still 0 at step 0. Bounding
        # keeps a larger mix from writing an unbounded offset.
        if self.bound_residual:
            residual = residual.tanh()
        gate_full = gate.repeat_interleave(self.cell, dim=-2)
        gate_full = gate_full.repeat_interleave(self.cell, dim=-1)
        if gate_full.shape[-2:] != residual.shape[-2:]:
            raise RuntimeError(
                f'gate {tuple(gate_full.shape)} vs residual {tuple(residual.shape)}.')

        if not self.training:
            self.last_residual = residual.detach()
            self.last_gate = gate.detach()

        scale = self.residual_mix * self.refine_scale.tanh()
        base = logits.detach() if detach_coarse else logits
        refined = base + scale * gate_full.unsqueeze(1) * residual
        return logits, refined

    def forward(self, inputs):
        _, refined = self._refine(inputs, detach_coarse=False)
        return refined

    def loss(self, inputs, batch_data_samples, train_cfg):
        if not (self.anchor_coarse or self.coarse_loss_weight):
            return super().loss(inputs, batch_data_samples, train_cfg)
        coarse, refined = self._refine(inputs, detach_coarse=self.anchor_coarse)
        coarse_losses = self.loss_by_feat(coarse, batch_data_samples)
        refined_losses = self.loss_by_feat(refined, batch_data_samples)
        if self.anchor_coarse:
            coarse_losses.update({'refine_' + key: value for key, value in refined_losses.items()})
            return coarse_losses
        for key, value in coarse_losses.items():
            if key.startswith('loss_'):
                value = self.coarse_loss_weight * value
            refined_losses['coarse_' + key] = value
        return refined_losses
