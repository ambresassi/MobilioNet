# Reference results

What the published checkpoints scored, so you can tell whether a retrain
worked. The `.json` files are the raw output of the `evaluation/` scripts —
per-class IoU, confusion matrix, GT pixel share, and both depth bins.

| file | model | split | frames |
|---|---|---|---|
| `MobilioNet-B_sanpo_chest.json` | B | chest TEST | 15,287 |
| `MobilioNet-B_sanpo_chest+head.json` | B | chest ∪ head TEST | 23,073 |
| `MobilioNet-D_sanpo_chest.json` | D | chest TEST | 15,287 |

Headline numbers:

| model | split | mIoU | δ<1.25 (obstacle, <10 m) | AbsRel (obstacle) |
|---|---|---|---|---|
| MobilioNet-B | chest | 0.775 | 0.824 | 0.154 |
| MobilioNet-B | chest+head | 0.828 | 0.753 | 0.229 |
| MobilioNet-D | chest | 0.737 | 0.771 | 0.196 |

The `*_train_history.json` files are the training curves of those same runs —
loss, val mIoU, AbsRel, δ<1.25 and the two Kendall sigmas, sampled every 200
(train) and 1000 (val) steps. Plot yours against these to see whether a retrain
is tracking or has diverged; `viz/plot_utils.py:save_curves` reads exactly this
format and writes `curves.png` in every run directory.

Training is unseeded by default, so a retrain will not reproduce these to the
third decimal. Landing within a point or two of mIoU means it worked. Pass
`--seed` to get runs that are comparable to each other step for step.
