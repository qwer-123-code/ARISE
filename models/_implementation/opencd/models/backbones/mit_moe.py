# Copyright (c) Open-CD. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
from mmseg.models.utils import nlc_to_nchw
from mmseg.models.backbones import MixVisionTransformer
from mmcv.cnn import build_activation_layer
from opencd.registry import MODELS


class F2HeavyV1FrequencyAdapter(nn.Module):
    """Heavy F²-V1: 3-band MLP + content-adaptive spatial gates on delta FFT.

    Capacity-first design (not lightweight). Compatible with ExchangeTime:
    no optical/SAR identity assumption. Soft learnable L/M/H radial bands,
    per-band C→2C→C MLP, spatial gates from |delta|, then fuse with spatial
    high-pass. Zero-init fusion keeps early training near-identity.
    """

    def __init__(self,
                 channels,
                 reduction=4,
                 freq_mix=0.25,
                 init_scale=0.08,
                 use_delta=True,
                 mlp_expand=2,
                 cut1_init=0.08,
                 cut2_init=0.25,
                 soft_tau=0.02):
        super().__init__()
        if mlp_expand < 1:
            raise ValueError(f'mlp_expand must be >= 1, got {mlp_expand}')
        hidden = max(channels // reduction, 8)
        self.freq_mix = freq_mix
        self.use_delta = use_delta
        self.soft_tau = float(soft_tau)
        self.adapter_scale = nn.Parameter(torch.tensor(float(init_scale)))
        # Learnable radial cut ratios in (0, 1) relative to Nyquist radius.
        self.cut1 = nn.Parameter(torch.tensor(float(cut1_init)))
        self.cut2 = nn.Parameter(torch.tensor(float(cut2_init)))

        expand = int(mlp_expand)
        mid = channels * expand

        def _band_mlp():
            mlp = nn.Sequential(
                nn.Conv2d(channels, mid, kernel_size=1, bias=False),
                nn.GELU(),
                nn.Conv2d(mid, channels, kernel_size=1, bias=False))
            # Keep the branch output non-zero so the zero-initialized fuse can
            # receive gradients for every band on the first optimizer step.
            # Zero-initializing both layers creates a dead branch: the branch
            # output and the downstream weight multiply each other's gradients
            # by zero, so neither parameter can ever leave zero.
            return mlp

        def _band_gate():
            # Inputs: |delta|, |band_spatial|, GAP(|delta|) → 3C channels.
            return nn.Sequential(
                nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
                nn.Sigmoid())

        self.band_mlps = nn.ModuleList([_band_mlp() for _ in range(3)])
        self.band_gates = nn.ModuleList([_band_gate() for _ in range(3)])
        self.high_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.fuse = nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False)
        self._init_fusion_paths()
        self.mix_gate = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid())
        self.last_gate = None
        self.last_frequency_response = None
        self.last_band_weights = None
        self.last_band_spatial = None
        self.last_high_spatial = None
        self.last_band_outs = None
        self.last_high_feat = None
        self.last_freq_feat = None
        # Inference ablation: drop subset of {'L','M','H','HP'} (paper P-F2).
        self.ablation_drop_paths = set()

    def _init_fusion_paths(self):
        nn.init.zeros_(self.fuse.weight)

    def _soft_band_weights(self, height, width, device, dtype):
        fy = torch.fft.fftfreq(height, device=device, dtype=dtype)[:, None]
        fx = torch.fft.rfftfreq(width, device=device, dtype=dtype)[None, :]
        radius = torch.sqrt(fy * fy + fx * fx)
        nyq = (0.5 ** 0.5)
        c1 = self.cut1.clamp(0.02, 0.45)
        c2 = torch.maximum(self.cut2.clamp(0.05, 0.90), c1 + 0.05)
        tau = max(self.soft_tau, 1e-3) * nyq
        # Soft low / high membership; mid is the residual mass.
        w_l = torch.sigmoid((c1 * nyq - radius) / tau)
        w_h = torch.sigmoid((radius - c2 * nyq) / tau)
        w_m = (1.0 - w_l - w_h).clamp_min(0.0)
        s = (w_l + w_m + w_h).clamp_min(1e-6)
        weights = torch.stack([w_l / s, w_m / s, w_h / s], dim=0)
        return weights.view(3, 1, 1, *weights.shape[-2:])

    def forward(self, x, ref=None):
        if ref is not None and self.use_delta:
            freq_source = x - ref
            spatial_delta = torch.abs(freq_source)
        else:
            freq_source = x
            spatial_delta = torch.zeros_like(x)

        freq = torch.fft.rfft2(freq_source, norm='ortho')
        magnitude = torch.abs(freq)
        magnitude = magnitude / (magnitude.mean(dim=(-2, -1), keepdim=True) + 1e-6)

        band_w = self._soft_band_weights(
            x.shape[-2], x.shape[-1], x.device, magnitude.dtype)
        gap = spatial_delta.mean(dim=(-2, -1), keepdim=True).expand_as(spatial_delta)

        band_names = ('L', 'M', 'H')
        band_outs = []
        band_spatials = []
        for i in range(3):
            mag_b = magnitude * band_w[i]
            spat_b = torch.fft.irfft2(
                torch.polar(mag_b, torch.zeros_like(mag_b)),
                s=x.shape[-2:],
                norm='ortho')
            feat_b = self.band_mlps[i](spat_b)
            gate_b = self.band_gates[i](
                torch.cat([spatial_delta, spat_b.abs(), gap], dim=1))
            out_i = feat_b * gate_b
            if band_names[i] in self.ablation_drop_paths:
                out_i = torch.zeros_like(out_i)
            band_outs.append(out_i)
            band_spatials.append(spat_b.abs())

        high_delta = freq_source - F.avg_pool2d(
            freq_source, kernel_size=3, stride=1, padding=1)
        high_feat = self.high_proj(high_delta)
        if 'HP' in self.ablation_drop_paths:
            high_feat = torch.zeros_like(high_feat)
        freq_feat = self.fuse(torch.cat(band_outs + [high_feat], dim=1))

        mix_gate = self.mix_gate(torch.cat([x, freq_feat, spatial_delta], dim=1))
        if not self.training:
            self.last_gate = mix_gate.detach()
            self.last_frequency_response = freq_feat.detach()
            self.last_band_weights = band_w.detach()
            self.last_band_spatial = [t.detach() for t in band_spatials]
            self.last_high_spatial = high_delta.abs().detach()
            self.last_band_outs = [t.detach() for t in band_outs]
            self.last_high_feat = high_feat.detach()
            self.last_freq_feat = freq_feat.detach()
        mixed = mix_gate * x + (1.0 - mix_gate) * freq_feat
        return x + self.freq_mix * self.adapter_scale.tanh() * (mixed - x)


def _build_f_adapters(stage_channels, f_adapter_cfg):
    """Build the ARISE frequency-spatial adapters."""
    options = dict(f_adapter_cfg or {})
    apply_to = options.pop('apply_to', 'second')
    adapter_type = options.pop('adapter_type', 'F2HeavyV1FrequencyAdapter')
    adapters = {
        'F2HeavyV1FrequencyAdapter': F2HeavyV1FrequencyAdapter,
    }
    if adapter_type not in adapters:
        raise ValueError(f'Unknown ARISE adapter: {adapter_type}')
    adapter = adapters[adapter_type]
    return nn.ModuleList([adapter(channels=ch, **options) for ch in stage_channels]), apply_to


@MODELS.register_module()
class IA_MixVisionTransformer_MoE(MixVisionTransformer):
    def __init__(self,
                 interaction_cfg=(None, None, None, None),
                 use_f_adapter=False,
                 f_adapter_cfg=None,
                 emit_uncertainty_map=False,
                 **kwargs):
        super().__init__(**kwargs)
        assert self.num_stages == len(interaction_cfg), \
            'The length of the `interaction_cfg` should be same as the `num_stages`.'
        self.use_f_adapter = use_f_adapter
        self.emit_uncertainty_map = emit_uncertainty_map
        # cross-correlation
        self.ccs = []
        for ia_cfg in interaction_cfg:
            if ia_cfg is None:
                ia_cfg = dict(type='TwoIdentity')
            elif ia_cfg == "MoE_layer":
                # 定义稀疏MoE的配置
                ia_cfg = dict(
                    type='MoE_layer',
                    moe_cfg=dict(
                        num_experts=4,  # 专家数量
                        top_k=2,  # 每个token选择的前k个专家
                        in_channels=256,  # 输入通道数
                        mid_channels=1024,  # FFN中间层维度
                        pw_conv='nn.Linear',  # 点卷积的实现方式
                        act_cfg=dict(type='GELU'),  # 激活函数配置
                        noisy_gating=True,  # 是否使用噪声门控
                        use_grn=False,  # 是否使用GRN
                        gating='cosine'  # 门控类型
                    )
                )
            self.ccs.append(MODELS.build(ia_cfg))
        self.ccs = nn.ModuleList(self.ccs)
        self.last_routing = {}
        stage_channels = [self.embed_dims * head for head in self.num_heads]
        if self.use_f_adapter:
            self.f_adapters, self.f_adapter_apply_to = _build_f_adapters(
                stage_channels, f_adapter_cfg)
        else:
            self.f_adapters = None
            self.f_adapter_apply_to = 'both'

    def init_weights(self):
        if self.is_init:
            return
        super().init_weights()
        if self.init_cfg is None:
            # MMSeg's scratch initializer rewrites every Linear and Conv2d
            # in this backbone, including ARISE's zero-initialized layers.
            for router in self.ccs:
                if isinstance(router, UGMoE_layer):
                    router._init_uncertainty_weights()
            if self.f_adapters is not None:
                for adapter in self.f_adapters:
                    adapter._init_fusion_paths()
            self._is_init = True

    def _apply_f_adapter(self, stage_idx, x1, x2):
        adapter = self.f_adapters[stage_idx]
        x1_ref, x2_ref = x1, x2
        if self.f_adapter_apply_to in ('first', 'both'):
            x1 = adapter(x1, x2_ref)
        if self.f_adapter_apply_to in ('second', 'both'):
            x2 = adapter(x2, x1_ref)
        return x1, x2

    def forward(self, x1, x2, branch_modality=None):
        # The two calls share router weights but have different token scores.
        self.last_routing = {}
        outs = []
        total_gate_loss = 0  # 用于存储所有MoE模块的gate_loss
        total_uncertainty_loss = 0

        for i, layer in enumerate(self.layers):
            x1, hw_shape = layer[0](x1)
            x2, hw_shape = layer[0](x2)
            for block in layer[1]:
                x1 = block(x1, hw_shape)
                x2 = block(x2, hw_shape)
            x1 = layer[2](x1)
            x2 = layer[2](x2)

            x1 = nlc_to_nchw(x1, hw_shape)
            x2 = nlc_to_nchw(x2, hw_shape)

            # 使用稀疏MoE模块
            uncertainty_1 = None
            uncertainty_2 = None
            if isinstance(self.ccs[i], (MoE_layer, UGMoE_layer)):
                x1 = x1.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
                x2 = x2.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
                x1_result = self.ccs[i](x1)
                if isinstance(self.ccs[i], UGMoE_layer):
                    uncertainty_1 = self.ccs[i].last_uncertainty
                    if not self.training:
                        self.last_routing[i] = {
                            'optical': self.ccs[i].routing_maps(x1.shape[:3])}
                x2_result = self.ccs[i](x2)
                if isinstance(self.ccs[i], UGMoE_layer):
                    uncertainty_2 = self.ccs[i].last_uncertainty
                    if not self.training:
                        self.last_routing[i]['sar'] = self.ccs[i].routing_maps(x2.shape[:3])
                if len(x1_result) == 3:
                    x1, gate_loss1, uncertainty_loss1 = x1_result
                    x2, gate_loss2, uncertainty_loss2 = x2_result
                    total_uncertainty_loss += uncertainty_loss1 + uncertainty_loss2
                else:
                    x1, gate_loss1 = x1_result
                    x2, gate_loss2 = x2_result
                x1 = x1.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
                x2 = x2.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
                total_gate_loss += gate_loss1 + gate_loss2
            else:
                x1, x2 = self.ccs[i](x1, x2)

            if self.use_f_adapter:
                x1, x2 = self._apply_f_adapter(i, x1, x2)

            if i in self.out_indices:
                output = torch.cat([x1, x2], dim=1)
                if self.emit_uncertainty_map:
                    if uncertainty_1 is None or uncertainty_2 is None:
                        raise RuntimeError(
                            'emit_uncertainty_map requires UGMoE at every '
                            'output stage.')
                    batch_size, height, width = x1.shape[0], x1.shape[2], x1.shape[3]
                    uncertainty_map = 0.5 * (uncertainty_1 + uncertainty_2)
                    uncertainty_map = uncertainty_map.reshape(
                        batch_size, height, width, 1).permute(0, 3, 1, 2)
                    output = torch.cat([output, uncertainty_map], dim=1)
                outs.append(output)

        # 如果有gate_loss，则返回输出和总gate_loss
        if total_gate_loss > 0 and total_uncertainty_loss > 0:
            return outs, total_gate_loss, total_uncertainty_loss
        if total_gate_loss > 0:
            return outs, total_gate_loss
        return outs






@MODELS.register_module()
class MoE_layer(nn.Module):
    def __init__(self, moe_cfg):
        super(MoE_layer, self).__init__()
        self.noisy_gating = moe_cfg['noisy_gating']
        self.num_experts = moe_cfg['num_experts']
        self.input_size = moe_cfg['in_channels']
        self.k = moe_cfg['top_k']

        # 动态加载 pw_conv
        pw_conv = moe_cfg['pw_conv']
        if isinstance(pw_conv, str):
            if pw_conv not in ('nn.Linear', 'torch.nn.Linear', 'Linear'):
                raise ValueError('Pass nn.Linear or a callable pointwise layer.')
            pw_conv = nn.Linear

        # 实例化专家
        self.gating = moe_cfg['gating']
        self.experts = nn.ModuleList([
            FFN(
                in_channels=self.input_size,
                mid_channels=moe_cfg['mid_channels'],
                pw_conv=pw_conv,
                act_cfg=moe_cfg['act_cfg'],
                use_grn=moe_cfg['use_grn']
            ) for i in range(self.num_experts)
        ])
        self.infer_expert = None

        if moe_cfg['gating'] == 'linear':
            self.w_gate = nn.Parameter(torch.zeros(self.input_size, self.num_experts), requires_grad=True)
        elif moe_cfg['gating'] == 'cosine':
            self.w_gate = CosineTopKGate(self.input_size, self.num_experts)
        self.w_noise = nn.Parameter(torch.zeros(self.input_size, self.num_experts), requires_grad=True)

        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(-1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

        assert(self.k <= self.num_experts)

    def cv_squared(self, x):
        eps = 1e-10
        # if only num_experts = 1
        if x.shape[0] == 1:
            return torch.Tensor([0])
        if len(x.shape) == 2:
            x = x.sum(dim=0)
        return x.float().var() / (x.float().mean()**2 + eps)

    def _gates_to_load(self, gates):
        return (gates > 0).sum(0)

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten() # (bs x m)
        threshold_positions_if_in = torch.arange(batch) * m + self.k # bs
        threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in.to(top_values_flat.device)), 1)

        if len(noisy_values.shape) == 3:
            threshold_if_in = threshold_if_in.unsqueeze(1)

        is_in = torch.gt(noisy_values, threshold_if_in)
        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat,0 , threshold_positions_if_out.to(top_values_flat.device)), 1)
        if len(noisy_values.shape) == 3:
            threshold_if_out = threshold_if_out.unsqueeze(1)

        # is each value currently in the top k.
        normal = Normal(self.mean.to(noise_stddev.device), self.std.to(noise_stddev.device))
        prob_if_in = normal.cdf((clean_values - threshold_if_in)/noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out)/noise_stddev)
        prob = torch.where(is_in, prob_if_in, prob_if_out)
        return prob

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        if self.gating == 'linear':
            clean_logits = x @ self.w_gate
        elif self.gating == 'cosine':
            clean_logits = self.w_gate(x)

        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = ((self.softplus(raw_noise_stddev) + noise_epsilon) * train)
            noisy_logits = clean_logits + ( torch.randn_like(clean_logits) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits

        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim= -1)

        top_k_logits = top_logits[:, :self.k] if len(top_logits.shape) == 2 else top_logits[:, :, :self.k]
        top_k_indices = top_indices[:, :self.k] if len(top_indices.shape) == 2 else top_indices[:, :, :self.k]

        top_k_gates = self.softmax(top_k_logits)

        zeros = torch.zeros_like(logits, requires_grad=True)

        gates = zeros.scatter(-1, top_k_indices, top_k_gates)

        if self.noisy_gating and self.k < self.num_experts and train:
            load = (self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits)).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load


    def forward(self, x, loss_coef=1e-2):
        train = self.training

        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        x_shape = x.shape
        x = x.reshape(-1,x.shape[-1])
        gates, load = self.noisy_top_k_gating(x, train)
        importance = gates.sum(dim=0)

        # calculate loss
        loss = self.cv_squared(importance) + self.cv_squared(load)
        loss *= loss_coef

        dispatcher = SparseDispatcher(self.num_experts, gates)

        expert_inputs = dispatcher.dispatch(x)
        gates = dispatcher.expert_to_gates()
        expert_outputs = [self.experts[i](expert_inputs[i]).reshape(-1, x_shape[-1]) for i in range(self.num_experts)]
        y = dispatcher.combine(expert_outputs)
        y = y.reshape(x_shape)
        # assert False, (y.shape, y[0][0][0])
        return y, loss


@MODELS.register_module()
class UGMoE_layer(MoE_layer):
    """Uncertainty-guided MoE layer.

    Compared with :class:`MoE_layer`, this layer predicts per-token uncertainty,
    uses it to adapt routing temperature and optionally selects the expert
    count per token in both training and inference.
    """

    def __init__(self, moe_cfg):
        super().__init__(moe_cfg)
        self.tau0 = moe_cfg.get('tau0', 1.0)
        self.uncertainty_alpha = moe_cfg.get('uncertainty_alpha', 1.0)
        self.max_top_k = min(moe_cfg.get('max_top_k', self.k), self.num_experts)
        self.enable_dynamic_topk = moe_cfg.get('enable_dynamic_topk', False)
        self.uncertainty_loss_weight = moe_cfg.get('uncertainty_loss_weight', 1e-4)
        self.uncertainty_balance_weight = moe_cfg.get('uncertainty_balance_weight', 1e-4)
        self.uncertainty_residual_scale = nn.Parameter(
            torch.tensor(float(moe_cfg.get('uncertainty_residual_scale', 0.2))))
        self.w_uncertainty = nn.Linear(self.input_size, 1)
        self.w_uncertainty_gate = nn.Linear(self.input_size, self.num_experts, bias=False)
        self._init_uncertainty_weights()
        self.last_gates = None
        self.last_uncertainty = None
        self.last_k_map = None

    def routing_maps(self, shape):
        """Return detached maps for the most recent evaluation call (N, H, W)."""
        if self.training or self.last_gates is None:
            raise RuntimeError('Run an evaluation forward pass before reading routing maps.')
        return dict(
            guidance=self.last_uncertainty.detach().reshape(*shape),
            count=self.last_k_map.detach().reshape(*shape),
            weights=self.last_gates.detach().reshape(*shape, self.num_experts))

    def _init_uncertainty_weights(self):
        nn.init.zeros_(self.w_uncertainty.weight)
        nn.init.constant_(self.w_uncertainty.bias, -2.0)
        nn.init.zeros_(self.w_uncertainty_gate.weight)

    def _token_dynamic_top_k(self, uncertainty):
        """Per-token adaptive expert count k(x) in {1, ..., max_top_k} driven by u(x)."""
        u = uncertainty.squeeze(-1).detach()
        if u.dtype in (torch.float16, torch.bfloat16):
            u = u.float()
        if u.numel() == 0:
            return torch.full_like(u, self.k, dtype=torch.long)
        q_lo = torch.quantile(u, 0.35)
        q_hi = torch.quantile(u, 0.75)
        k_tok = torch.full_like(u, 2, dtype=torch.long)
        k_tok = torch.where(u <= q_lo, torch.ones_like(k_tok), k_tok)
        k_tok = torch.where(u >= q_hi, torch.full_like(k_tok, self.max_top_k), k_tok)
        return k_tok.clamp(1, self.max_top_k)

    def _prob_in_token_top_k(self, clean_logits, noisy_logits, noise_stddev,
                             top_logits, token_k):
        """Differentiable load estimate using the dispatched count per token."""
        # When the expert is already selected, its competitors' threshold is
        # the (K+1)-th score. Otherwise it is the K-th score.
        k = token_k.unsqueeze(-1)
        threshold_in = top_logits.gather(-1, k.clamp_max(top_logits.size(-1) - 1))
        threshold_out = top_logits.gather(-1, k - 1)
        threshold = torch.where(noisy_logits > threshold_in, threshold_in, threshold_out)
        if clean_logits.dtype in (torch.float16, torch.bfloat16):
            clean_logits = clean_logits.float()
            threshold = threshold.float()
            noise_stddev = noise_stddev.float()
        normal = Normal(self.mean, self.std)
        probability = normal.cdf((clean_logits - threshold) / noise_stddev)
        return torch.where(k == self.num_experts, torch.ones_like(probability), probability)

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        if self.gating == 'linear':
            clean_logits = x @ self.w_gate
        elif self.gating == 'cosine':
            clean_logits = self.w_gate(x)
        else:
            raise ValueError(f'Unsupported gating type: {self.gating}')

        uncertainty = torch.sigmoid(self.w_uncertainty(x))
        clean_logits = clean_logits + (
            self.uncertainty_alpha * uncertainty * self.w_uncertainty_gate(x))
        token_temperature = self.tau0 * (1.0 + self.uncertainty_alpha * uncertainty)
        clean_logits = clean_logits / token_temperature.clamp_min(1e-6)

        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = ((self.softplus(raw_noise_stddev) + noise_epsilon) * train)
            noisy_logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits

        # Keep the archived fixed-routing candidate count for checkpoint parity.
        top_logits, top_indices = logits.topk(
            min(max(self.k, self.max_top_k) + 1, self.num_experts), dim=-1)
        if self.enable_dynamic_topk:
            k_max = self.max_top_k
            top_k_logits = top_logits[:, :k_max] if len(top_logits.shape) == 2 else top_logits[:, :, :k_max]
            top_k_indices = top_indices[:, :k_max] if len(top_indices.shape) == 2 else top_indices[:, :, :k_max]
            k_tok = self._token_dynamic_top_k(uncertainty)
            self.last_k_map = k_tok
            rank_idx = torch.arange(k_max, device=logits.device).unsqueeze(0)
            active_mask = rank_idx < k_tok.unsqueeze(-1)
            masked_logits = top_k_logits.masked_fill(~active_mask, float('-inf'))
            top_k_gates = self.softmax(masked_logits)
            zeros = torch.zeros_like(logits, requires_grad=True)
            gates = zeros.scatter(-1, top_k_indices, top_k_gates)
        else:
            self.last_k_map = torch.full((logits.shape[0],), self.k, device=logits.device, dtype=torch.long)
            top_k_logits = top_logits[..., :self.k]
            top_k_indices = top_indices[..., :self.k]
            top_k_gates = self.softmax(top_k_logits)
            zeros = torch.zeros_like(logits, requires_grad=True)
            gates = zeros.scatter(-1, top_k_indices, top_k_gates)

        if self.noisy_gating and train and self.enable_dynamic_topk:
            load = self._prob_in_token_top_k(
                clean_logits, noisy_logits, noise_stddev, top_logits, k_tok).sum(0)
        elif self.noisy_gating and train and self.k < self.num_experts:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load, uncertainty

    def forward(self, x, loss_coef=1e-2):
        train = self.training
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        x_shape = x.shape
        x = x.reshape(-1, x.shape[-1])

        x_identity = x
        gates, load, uncertainty = self.noisy_top_k_gating(x, train)
        self.last_uncertainty = uncertainty
        if not train:
            self.last_gates = gates.detach()
        importance = gates.sum(dim=0)
        gate_loss = self.cv_squared(importance) + self.cv_squared(load)
        gate_loss *= loss_coef

        # Keep uncertainty informative without forcing every token to become
        # over-confident. A small target avoids routing collapse while keeping
        # the auxiliary term much weaker than segmentation loss.
        target_uncertainty = 0.2
        uncertainty_loss = self.uncertainty_loss_weight * uncertainty.mean()
        uncertainty_loss = uncertainty_loss + self.uncertainty_balance_weight * (
            uncertainty.mean() - target_uncertainty).pow(2)

        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_inputs = dispatcher.dispatch(x)
        expert_outputs = [
            self.experts[i](expert_inputs[i]).reshape(-1, x_shape[-1])
            for i in range(self.num_experts)
        ]
        y = dispatcher.combine(expert_outputs)
        residual_gain = self.uncertainty_residual_scale.tanh() * uncertainty
        y = y + residual_gain * (y - x_identity)
        y = y.reshape(x_shape)
        return y, gate_loss, uncertainty_loss


class SparseDispatcher(object):
    def __init__(self, num_experts, gates):
        self._gates = gates
        self._num_experts = num_experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)  # torch.nonzero:
        _, self._expert_index = sorted_experts.split(1, dim=1)
        # get according batch index for each expert
        self._batch_index = sorted_experts[index_sorted_experts[:, 1],0]
        # calculate num samples that each expert gets
        self._part_sizes = list((gates > 0).sum(0).cpu().numpy())
        # expand gates to match with self._batch_index
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)


    def combine(self, expert_out, multiply_by_gates=True):
        stitched = torch.cat(expert_out, 0)

        if multiply_by_gates:
            if len(stitched.shape) == 3:
                stitched = stitched.mul(self._nonzero_gates.unsqueeze(1))
            else:
                stitched = stitched.mul(self._nonzero_gates)

        if len(stitched.shape) == 3:
            zeros = torch.zeros(self._gates.size(0), expert_out[-1].size(1), expert_out[-1].size(-1), requires_grad=True, device=stitched.device)
        else:
            zeros = torch.zeros(self._gates.size(0), expert_out[-1].size(1), requires_grad=True, device=stitched.device)
        # combine samples that have been processed by the same k experts
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        return combined

    def expert_to_gates(self):
        """Gate values corresponding to the examples in the per-expert `Tensor`s.
        Returns:
          a list of `num_experts` one-dimensional `Tensor`s with type `tf.float32`
              and shapes `[expert_batch_size_i]`
        """
        # split nonzero gates for each expert
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)


class FFN(nn.Module):
    def __init__(self,
                 in_channels,
                 mid_channels,
                 pw_conv,
                 act_cfg=dict(type='GELU'),
                 use_grn=False):
        super().__init__()
        self.pointwise_conv1 = pw_conv(in_channels, mid_channels)
        self.act = build_activation_layer(act_cfg)
        self.pointwise_conv2 = pw_conv(mid_channels, in_channels)

        if use_grn:
            self.grn = GRN(mid_channels)
        else:
            self.grn = None
    def forward(self, x):
        x = self.pointwise_conv1(x)
        # print(x)
        x = self.act(x)
        if self.grn is not None:
            x = self.grn(x, data_format='channel_last')

        x = self.pointwise_conv2(x)
        return x


class GRN(nn.Module):
    def __init__(self, in_channels, eps=1e-6):
        super().__init__()
        self.in_channels = in_channels
        self.gamma = nn.Parameter(torch.zeros(in_channels))
        self.beta = nn.Parameter(torch.zeros(in_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor, data_format='channel_first'):
        if data_format == 'channel_last':
            gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
            x = self.gamma * (x * nx) + self.beta + x
        elif data_format == 'channel_first':
            gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
            x = self.gamma.view(1, -1, 1, 1) * (x * nx) + self.beta.view(
                1, -1, 1, 1) + x
        return x


class CosineTopKGate(nn.Module):
    def __init__(self, model_dim, num_global_experts, init_t=0.5):
        super(CosineTopKGate, self).__init__()
        proj_dim = min(model_dim // 2, 256)
        self.temperature = nn.Parameter(torch.log(torch.full([1], 1.0 / init_t)), requires_grad=True)
        self.cosine_projector = nn.Linear(model_dim, proj_dim)
        self.sim_matrix = nn.Parameter(torch.randn(size=(proj_dim, num_global_experts)), requires_grad=True)
        self.clamp_max = torch.log(torch.tensor(1. / 0.01)).item()
        nn.init.normal_(self.sim_matrix, 0, 0.01)

    def forward(self, x):
        # x 的形状是 (batch_size * height * width, model_dim)
        cosine_projector = self.cosine_projector
        sim_matrix = self.sim_matrix
        logits = torch.matmul(F.normalize(cosine_projector(x), dim=1),
                             F.normalize(sim_matrix, dim=0))
        logit_scale = torch.clamp(self.temperature, max=self.clamp_max).exp()
        logits = logits * logit_scale
        return logits
