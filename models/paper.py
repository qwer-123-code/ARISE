"""Model-only reference for the manuscript. No checkpoint or dataset is loaded."""


def model_config():
    """Return a fresh model config for inputs ordered as optical RGB, then SAR."""
    widths = [64, 128, 320, 512]
    routing = [
        dict(type='UGMoE_layer', moe_cfg=dict(
            num_experts=4, in_channels=c, mid_channels=4 * c,
            pw_conv='nn.Linear', act_cfg=dict(type='GELU'), use_grn=False,
            gating='cosine', noisy_gating=True, top_k=2, max_top_k=3,
            enable_dynamic_topk=True, tau0=0.9, uncertainty_alpha=0.75,
            uncertainty_residual_scale=0.15, uncertainty_loss_weight=1e-4,
            uncertainty_balance_weight=1e-4))
        for c in widths
    ]
    return dict(
        type='DIEncoderDecoder_MoE_CellGate',
        backbone=dict(
            type='IA_MixVisionTransformer_MoE', embed_dims=64,
            num_layers=[2, 2, 2, 2], num_heads=[1, 2, 5, 8],
            sr_ratios=[8, 4, 2, 1], drop_path_rate=0.1,
            interaction_cfg=routing, use_f_adapter=True,
            f_adapter_cfg=dict(apply_to='second', use_delta=True,
                               freq_mix=0.25, init_scale=0.08,
                               cut1_init=0.08, cut2_init=0.25, soft_tau=0.02)),
        decode_head=dict(
            type='CellGateMLPSegHead', in_channels=[2 * c for c in widths],
            channels=256, in_index=[0, 1, 2, 3], num_classes=2,
            norm_cfg=dict(type='SyncBN'), dropout_ratio=0.0,
            out_size=(128, 128), align_corners=False, img_channels=6,
            cell=4, hidden=32, init_scale=0.08, residual_mix=0.25,
            anchor_coarse=False, coarse_loss_weight=0.5, sampler=None,
            loss_decode=[
                dict(type='mmseg.CrossEntropyLoss', use_sigmoid=False,
                     avg_non_ignore=True, loss_weight=1.0),
                dict(type='opencd.ChangeClassDiceLoss', loss_weight=0.5)]),
        train_cfg=dict(), test_cfg=dict(mode='whole'))


def build_model():
    """Construct an untrained model without downloading weights."""
    from mmengine.config import ConfigDict
    from mmengine.registry import DefaultScope
    from opencd.registry import MODELS
    import opencd.models  # Register bundled modules.

    with DefaultScope.overwrite_default_scope('opencd'):
        return MODELS.build(ConfigDict(model_config()))
