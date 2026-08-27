#!/usr/bin/env bash
# MobilioNet-D — balanced segmentation + depth, 4safety_xwalk_v3 taxonomy.
# One stage: it finetunes the Mapillary pretrain. ~2.5 h on one A100.
#
# Run scripts/pretrain_mapillary.sh first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUT=outputs/MobilioNet-D
TAXONOMY=4safety_xwalk_v3
PRETRAIN=checkpoints/mapillary_pretrain/best.pt

if [[ ! -f "$PRETRAIN" ]]; then
    echo "✗ Stage-1 checkpoint not found: $PRETRAIN"
    echo "  Run scripts/pretrain_mapillary.sh first (~5-6 h)."
    exit 1
fi

# --- Finetune on SANPO real, chest + head ---------------------------------
# --reset-seg-head: the pretrain's seg head is 256 wide and this one is 128, so
#   only the backbone transfers and the seg head starts fresh.
# --depth-head conv1x1: the legacy 1x1 conv on stage 3, which is what this
#   model was trained with. The default is the 120x120 FPN depth head.
# --depth-target clip: far pixels train as a saturated 10 m rather than being
#   masked out. See the depth conventions in README.md.
python models/train.py \
    --train-data real \
    --task mtl --add-head \
    --max-steps 10000 \
    --lr 5e-5 \
    --finetune-from "$PRETRAIN" \
    --reset-seg-head \
    --taxonomy "$TAXONOMY" \
    --seg-head fpn --fpn-dim 128 \
    --depth-head conv1x1 \
    --depth-target clip \
    --unfreeze-last 2 \
    --run-name MobilioNet-D_finetune \
    --run-dir "$OUT/finetune"

# best_combined.pt (2*mIoU + delta), not best.pt: this model is reported on
# segmentation AND depth together.
CKPT="$OUT/finetune/best_combined.pt"
mkdir -p "$OUT/eval"

# --- Evaluate -------------------------------------------------------------
python evaluation/eval_sanpo_chest.py \
    --ckpt "$CKPT" --taxonomy "$TAXONOMY" \
    --batch-size 16 --num-workers 8 \
    --out-json "$OUT/eval/sanpo_chest.json"

# --- Export for Unity -----------------------------------------------------
python export/export_onnx.py \
    --ckpt "$CKPT" \
    --out "$OUT/MobilioNet-D_op15.onnx" \
    --num-classes 4 --seg-head fpn

python export/patch_onnx.py \
    --src "$OUT/MobilioNet-D_op15.onnx" \
    --dst "$OUT/MobilioNet-D_unity.onnx"

echo "Done. Compare $OUT/eval/ against results/."
