#!/usr/bin/env bash
# Stage 1 for MobilioNet-D: segmentation-only pretrain on Mapillary Vistas v2.0.
# RUN THIS BEFORE scripts/train_MobilioNet-D.sh — that script aborts without it.
#
# Mapillary has dense segmentation labels but no depth, hence --task seg. It
# teaches the backbone what a walkable surface, a road and a crosswalk look
# like, from far more varied imagery than SANPO's chest split; the depth head
# is trained later, on SANPO.
#
# The 256-wide seg head here is deliberate even though MobilioNet-D uses 128:
# that run passes --reset-seg-head and inherits the backbone only. Matching the
# original width keeps the recipe faithful.
#
# ~5-6 h on one A100. If it is interrupted, re-run with
#   --resume checkpoints/mapillary_pretrain/latest.pt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python models/train.py \
    --train-data mapillary \
    --task seg \
    --max-steps 15000 \
    --lr 1e-4 \
    --taxonomy 4safety_xwalk_v3 \
    --seg-head fpn \
    --unfreeze-last 2 \
    --run-name mapillary_pretrain \
    --run-dir checkpoints/mapillary_pretrain

echo "Done. Next: scripts/train_MobilioNet-D.sh"
