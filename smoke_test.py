"""CPU checks with synthetic inputs. Run from the repository root."""
import torch
import torch.nn.functional as F
from mmengine.structures import PixelData
from mmseg.structures import SegDataSample

from models.paper import build_model


@torch.no_grad()
def check_inference(model):
    model.eval()
    image = torch.randn(1, 6, 256, 256)
    views, metadata, probabilities = [], [], []
    for size in (192, 256, 320):
        scaled = F.interpolate(image, size=(size, size), mode='bilinear',
                               align_corners=False)
        for flip in (False, True):
            view = scaled.flip(-1) if flip else scaled
            meta = dict(ori_shape=(256, 256), img_shape=(size, size),
                        pad_shape=(size, size), flip=flip,
                        flip_direction='horizontal', padding_size=[0] * 4)
            views.append(view)
            metadata.append([meta])
            logits = model.inference(view, [meta])
            assert logits.shape == (1, 2, size, size)
            if flip:
                logits = logits.flip(-1)
            aligned = F.interpolate(logits, size=(256, 256), mode='bilinear',
                                    align_corners=False)
            probabilities.append(aligned.softmax(1))
    expected = torch.stack(probabilities).mean(0).argmax(1)
    actual = torch.stack(model.aug_test(views, metadata))
    torch.testing.assert_close(actual, expected)
    print('Six-view probability fusion passed.')

    # Capture both invocations independently to check the shared router cache.
    calls = []
    router = model.backbone.ccs[1]
    # With the original constant initialization all quantiles coincide.
    # Vary the projection temporarily to exercise all three routing counts.
    original = router.w_uncertainty.weight.clone()
    router.w_uncertainty.weight.normal_(0, 0.01)
    hook = router.register_forward_hook(
        lambda layer, args, output: calls.append(layer.last_gates.clone()))
    try:
        model.predict(image)
    finally:
        hook.remove()
        router.w_uncertainty.weight.copy_(original)
    assert len(calls) == 2
    for i, name in enumerate(('optical', 'sar')):
        maps = model.backbone.last_routing[1][name]
        assert maps['count'].shape == (1, 32, 32)
        assert maps['guidance'].shape == (1, 32, 32)
        assert set(maps['count'].unique().tolist()) == {1, 2, 3}
        weights = maps['weights']
        torch.testing.assert_close(weights.reshape(-1, 4), calls[i])
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(maps['guidance']))
        assert torch.equal((weights > 0).sum(-1), maps['count'])
    print('Optical and SAR routing caches passed.')


def check_training(model):
    model.train()
    sample = SegDataSample()
    target = torch.randint(0, 2, (1, 128, 128))
    target[:, :4] = 255
    sample.gt_sem_seg = PixelData(data=target)
    losses = model.loss(torch.randn(1, 6, 128, 128), [sample])
    assert not model.backbone.last_routing
    for key in ('loss_ce', 'loss_change_dice'):
        # The SCG output projection is zero-initialized.
        torch.testing.assert_close(losses['decode.coarse_' + key],
                                   0.5 * losses['decode.' + key])
    total = sum(value for key, value in losses.items() if 'loss' in key)
    assert torch.isfinite(total)
    total.backward()
    for p in (model.backbone.ccs[1].w_uncertainty.weight,
              model.backbone.f_adapters[1].fuse.weight,
              model.decode_head.cell_fc2.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    print('Joint loss and gradients passed.')


if __name__ == '__main__':
    torch.manual_seed(8)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = build_model()
    check_inference(model)
    check_training(model)
