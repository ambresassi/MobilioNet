#!/usr/bin/env bash
# MobilioNet-B — segmentation-focused, 3safety taxonomy.
# Two stages, both from scratch. ~7 h total on one A100.
#
# If a stage is interrupted, re-run this script with
#   --resume outputs/MobilioNet-B/<stage>/latest.pt
# appended to that stage's command; the step loop is a no-op once it is done.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT=outputs/MobilioNet-B
TAXONOMY=3safety

# --- Stage 1: pretrain on SANPO synthetic ---------------------------------
# --synth-frac 0 disables the session cap. That cap is sized as a fraction of
# the REAL session count, which only means something when synthetic is MIXED
# INTO real; on this synth-only path it would throw away 725 of 773 sessions.
python models/train.py \
    --train-data synth --synth-frac 0 \
    --task mtl \
    --max-steps 20000 \
    --lr 1e-4 \
    --taxonomy "$TAXONOMY" \
    --seg-head fpn \
    --unfreeze-last 2 \
    --run-name MobilioNet-B_pretrain \
    --run-dir "$OUT/pretrain"

# --- Stage 2: finetune on SANPO real, chest + head ------------------------
# Weights only: optimizer, scheduler and step counter all reset.
python models/train.py \
    --train-data real \
    --task mtl --add-head \
    --max-steps 10000 \
    --lr 5e-5 \
    --finetune-from "$OUT/pretrain/best.pt" \
    --taxonomy "$TAXONOMY" \
    --seg-head fpn \
    --unfreeze-last 2 \
    --run-name MobilioNet-B_finetune \
    --run-dir "$OUT/finetune"

# --- Evaluate -------------------------------------------------------------
# best.pt, not best_combined.pt: this model is reported on segmentation.
CKPT="$OUT/finetune/best.pt"
mkdir -p "$OUT/eval"

python evaluation/eval_sanpo_chest.py \
    --ckpt "$CKPT" --taxonomy "$TAXONOMY" \
    --batch-size 16 --num-workers 8 \
    --out-json "$OUT/eval/sanpo_chest.json"

# Trained with --add-head, so the head arm must be the held-out head TEST split.
python evaluation/eval_sanpo_chest_head.py \
    --ckpt "$CKPT" --taxonomy "$TAXONOMY" \
    --batch-size 16 --num-workers 8 \
    --out-json "$OUT/eval/sanpo_chest+head.json"

echo "Done. Compare $OUT/eval/ against results/."
