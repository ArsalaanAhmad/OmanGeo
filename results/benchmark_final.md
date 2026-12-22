# Final benchmark results (Colab, 2026-12-21)

Setup: 60 epochs, batch 8, ce_dice loss, balanced sampler, no test-time augmentation.
- Fixed split: best epoch chosen on val, 3 seeds (0, 1, 2).
- Spatial CV: 5 folds, 1 seed, final epoch (no val set).
- Std is the population std (ddof = 0).

## Fixed split, test set (mean ± std over 3 seeds)

| model | OA | mIoU | mF1 | mIoU (10-px boundary tolerant) | Ophiolite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|---|
| Random forest (1 seed) | 0.452 | 0.280 | 0.413 | 0.288 | 0.597 | 0.296 | 0.111 | 0.224 | 0.174 |
| U-Net R34 | 0.798 ± 0.006 | 0.614 ± 0.011 | 0.751 ± 0.009 | 0.665 ± 0.012 | 0.790 ± 0.014 | 0.650 ± 0.008 | 0.436 ± 0.032 | 0.475 ± 0.005 | 0.718 ± 0.003 |
| DeepLabV3+ R50 | 0.795 ± 0.017 | 0.613 ± 0.026 | 0.749 ± 0.023 | 0.664 ± 0.028 | 0.757 ± 0.027 | 0.712 ± 0.019 | 0.372 ± 0.082 | 0.550 ± 0.031 | 0.672 ± 0.019 |
| SegFormer-B2 | 0.805 ± 0.019 | 0.623 ± 0.029 | 0.757 ± 0.024 | 0.674 ± 0.033 | 0.791 ± 0.020 | 0.713 ± 0.048 | 0.417 ± 0.039 | 0.492 ± 0.034 | 0.702 ± 0.010 |

The per-class columns give IoU.

mIoU per seed (seeds 0 / 1 / 2):
- U-Net: 0.599 / 0.617 / 0.624
- DeepLabV3+: 0.578 / 0.622 / 0.638
- SegFormer: 0.635 / 0.583 / 0.651

## Probe set: Listwaenite IoU (2 chips, mean ± std over 3 seeds)

| model | IoU | per seed |
|---|---|---|
| Random forest | 0.258 | (1 seed) |
| U-Net R34 | 0.000 ± 0.000 | 0 / 0 / 0 |
| DeepLabV3+ R50 | 0.000 ± 0.000 | 0 / 0 / 0 |
| SegFormer-B2 | 0.285 ± 0.210 | 0.501 / 0.000 / 0.354 |

## Spatial 5-fold CV (mean ± std over folds)

| model | OA | mIoU | mF1 | mIoU (boundary tolerant) | Ophiolite | Listwaenite* | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|---|---|
| Random forest | 0.512 ± 0.065 | 0.297 ± 0.027 | 0.425 ± 0.034 | 0.309 ± 0.027 | 0.59 | 0.016 | 0.377 | 0.324 | 0.133 | 0.170 |
| U-Net R34 | 0.858 ± 0.017 | 0.657 ± 0.065 | 0.765 ± 0.069 | 0.715 ± 0.058 | 0.827 ± 0.020 | 0.000 | 0.802 ± 0.048 | 0.577 ± 0.082 | 0.575 ± 0.089 | 0.740 ± 0.044 |
| DeepLabV3+ R50 | 0.853 ± 0.015 | 0.649 ± 0.049 | 0.762 ± 0.055 | 0.706 ± 0.043 | 0.823 ± 0.023 | 0.042 | 0.794 ± 0.048 | 0.563 ± 0.065 | 0.550 ± 0.067 | 0.734 ± 0.051 |
| SegFormer-B2 | 0.853 ± 0.018 | 0.659 ± 0.042 | 0.776 ± 0.042 | 0.712 ± 0.038 | 0.822 ± 0.020 | 0.152 | 0.808 ± 0.031 | 0.543 ± 0.059 | 0.572 ± 0.079 | 0.735 ± 0.047 |

\* Listwaenite occurs only in folds cv2 and cv3 (24,141 and 31,651 px), so its value is the mean of those two folds:
- U-Net: 0 / 0
- DeepLabV3+: 0.083 / 0
- SegFormer: 0.217 / 0.088

Folds cv2 and cv3 average 6 classes; the other folds average 5.

### mIoU per fold

| model | cv0 | cv1 | cv2 | cv3 | cv4 |
|---|---|---|---|---|---|
| Random forest | 0.343 | 0.304 | 0.286 | 0.289 | 0.261 |
| U-Net R34 | 0.766 | 0.682 | 0.597 | 0.585 | 0.653 |
| DeepLabV3+ R50 | 0.710 | 0.686 | 0.614 | 0.574 | 0.659 |
| SegFormer-B2 | 0.722 | 0.687 | 0.641 | 0.603 | 0.639 |

## Takeaways

1. **Spatial context is the main effect.** The deep models reach about 0.61–0.62 mIoU on the fixed split and about 0.65–0.66 in CV, against 0.28–0.30 for the per-pixel random forest. That is more than double, and it holds in every fold.
2. **The three architectures are statistically tied.** Their differences (≤ 0.01 mIoU) are smaller than the seed-to-seed spread (± 0.01–0.03) and the fold-to-fold spread (± 0.04–0.07). SegFormer's lead in Phase A was a favourable seed: its 3 seeds range from 0.583 to 0.651.
3. **Region difficulty dominates.** Fold mIoU ranges from 0.57 to 0.77 for the same model. The central folds (cv2, cv3) are hardest: they hold the rare Listwaenite and mixed terrain.
4. **Class difficulty is consistent:** Ophiolite (about 0.8) ≥ Hajar ≈ Alluvium (0.65–0.8) > Huqf ≈ Hawasina (0.37–0.58). Huqf has high recall but low precision on the fixed test set, so it is over-predicted there.
5. **Boundary tolerance adds about 0.05 mIoU everywhere.** Part of the error is imprecision in the map boundaries.
6. **Listwaenite:** the CNNs never detect it, in any seed or fold. SegFormer detects it inconsistently (probe 0–0.50; CV 0.09–0.22). It is too rare to learn reliably from one outcrop. Present this as an open challenge of the dataset.
7. **The fixed test set is in the harder part of the range:** 0.61–0.62, against a CV mean of 0.65–0.66.
