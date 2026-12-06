# ARISE

We provide the core implementation of ARISE. The full code and experimental configurations will be made publicly available upon acceptance.

The core includes score-guided mixture-of-experts routing (SGMoE), frequency-spatial residual adaptation (F²), and subcell gating (SCG). The shared objective in Section III-E uses valid-pixel cross-entropy and per-image Dice on the changed-class softmax probability. The refined prediction has weight 1.0 and the coarse prediction has weight 0.5. The SCG gate reads detached margins, while its residual predictor receives differentiable margins.

The SCG head and Dice implementation are in [cellgate_mlpseg_head.py](models/_implementation/opencd/models/decode_heads/cellgate_mlpseg_head.py). Use `coarse_loss_weight=0.5` and `ChangeClassDiceLoss(loss_weight=0.5)` with `CrossEntropyLoss(avg_non_ignore=True)` and no pixel sampler to select the objective described in the paper.
