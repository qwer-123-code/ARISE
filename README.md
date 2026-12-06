# ARISE

**ARISE: Seeing Beyond the Modality Gap in Optical–SAR Change Detection**

We provide the core implementation of ARISE. The full code and experimental configurations will be made publicly available upon acceptance.

[Model configuration](models/paper.py) implements the architecture and objective described in the manuscript. The example initializes random weights. It does not include the original training runs, datasets, or checkpoints and cannot reproduce benchmark scores on its own.

## Installation

Use an isolated Python environment. Install a compatible pair of PyTorch and torchvision builds, then install **full MMCV 2.1.0** for your PyTorch and CUDA versions following the [MMCV installation guide](https://mmcv.readthedocs.io/en/latest/get_started/installation.html). MMSegmentation imports compiled operators, so installing only mmcv-lite can cause a missing mmcv._ext error. Do not install both variants together.

From the repository root, run:

```sh
python -m pip install -r requirements.txt
python smoke_test.py
```

The CPU check uses synthetic inputs. It checks six-view probability fusion, the two routing caches, coarse and refined losses, and gradients through all three modules. It does not download weights.

## Minimal inference

```python
import torch
from models.paper import build_model

model = build_model().eval()
# Preprocessed NCHW input: optical RGB followed by SAR replicated to three channels.
pair = torch.randn(1, 6, 256, 256)
with torch.no_grad():
    prediction = model.predict(pair)[0].pred_sem_seg.data  # [1, 256, 256]
    optical = model.backbone.last_routing[1]["optical"]
    sar = model.backbone.last_routing[1]["sar"]
```

The input is already normalized when calling `predict` directly. Each spatial dimension must be divisible by four. Use one image pair per inference batch to keep routing percentiles independent of other pairs. The model returns class 0 for unchanged pixels and class 1 for changed pixels.

## Model settings

- **SGMoE** uses four shared experts and selects one to three per token from the 35th and 75th percentiles of guidance scores. The reference configuration explicitly enables dynamic routing. In evaluation mode, `last_routing[stage]` stores separate `optical` and `sar` maps for the most recent forward pass. Stages are zero-indexed. For Fig. 6, read stage 1 after a single native-resolution pass. Each entry exposes `guidance` and `count` shaped (N, H, W), and `weights` shaped (N, H, W, 4). The shared expert layer's own last-call attributes describe only the second stream.
- **F²** adapts the second stream using the first as reference. The update uses `freq_mix=0.25` and `init_scale=0.08`. When loading older weights, set the original non-learned options explicitly.
- **SCG** uses a 128 × 128 coarse grid and 4 × 4 cells. The gate reads detached margins while the residual predictor receives differentiable margins.
- **Loss** combines valid-pixel cross-entropy and 0.5 times per-image changed-class softmax Dice, with no pixel sampler. Label 255 is ignored. The refined and coarse predictions have weights 1.0 and 0.5, respectively. Expert balancing and guidance penalties are added separately.
- **Test-time augmentation** uses scales 0.75, 1.0, and 1.25 with and without horizontal flipping. Pass the six views and their per-image metadata to `model.aug_test`. Each view is aligned to the original grid before softmax probabilities are averaged. Use either this entry point or MMSegmentation's SegTTAModel, without applying both.

See [smoke_test.py](smoke_test.py) for the complete six-view example and [NOTICE](models/_implementation/NOTICE) for the bundled Open-CD attribution.
