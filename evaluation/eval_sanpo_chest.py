"""Scores a checkpoint on the SANPO chest test split (30 sessions, 15,287
frames), the deployment-matched one. Reports per-class IoU, a confusion matrix,
and depth both full-frame and on obstacle pixels under 10 m.
"""
import json
import time
import random
from pathlib import Path
from collections import defaultdict

import torch, argparse, numpy as np
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset.dataloader import (SanpoDataset, get_taxonomy, IMAGE_SIZE,
                                get_pred_remap, remap_prediction, remap_target)
from models.metrics import IoUMeter, DepthMeter
from torch.utils.data import DataLoader, Subset
from torch.optim.swa_utils import AveragedModel
from export.export_onnx import build_backbone, build_seg_head, build_depth_head

SANPO_ROOT = Path("/n/holylabs/pslade_lab/Lab/asassi/sanpo")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_DIR = str(PROJECT_ROOT / "third_party/dinov3")
WEIGHTS_PATH = str(PROJECT_ROOT / "checkpoints/backbone/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--taxonomy", default=None, help="Override taxonomy; default: read from config.json")
parser.add_argument("--remap-to", default=None,
                    help="Score in this DEPLOYMENT taxonomy instead of the model's native "
                         "one (--taxonomy): argmax over the native classes, THEN merge raw "
                         "SANPO ids -> target classes with that taxonomy's own LUT — the "
                         "same LUT that builds its ground truth, so a post-hoc-merged "
                         "fine-grained model and a directly-supervised one are scored "
                         "identically. Every reported number (per-class IoU, mIoU, "
                         "confusion, obstacle depth bin) then lives in the target taxonomy. "
                         "A no-op when it equals --taxonomy, so both arms of a merge-timing "
                         "ablation can pass it unconditionally.")
parser.add_argument("--sessions", default=None,
                    help="Path to a session-id txt list; default: test_session_ids_chest.txt")
parser.add_argument("--root", default=None,
                    help="Dataset root holding the sessions; default: <SANPO_ROOT>/real")
parser.add_argument("--cameras", nargs="+", default=["camera_chest"],
                    help="Camera subtrees to evaluate on. e.g. 'camera_chest' (default, "
                         "deployment-matched), 'camera_head', or both: 'camera_chest camera_head'. "
                         "Sessions missing a requested camera are skipped gracefully.")
parser.add_argument("--obstacle-name", default="obstacle",
                    help="Class name (prefix) to treat as the obstacle class")
parser.add_argument("--min-depth", type=float, default=0.0, help="Lower depth bound (m) for the binned metric")
parser.add_argument("--max-depth", type=float, default=10.0, help="Upper depth bound (m) for the binned metric")
parser.add_argument("--subset", type=int, default=0,
                    help="If >0, evaluate on a stratified subset of this size instead of the full set")
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--num-workers", type=int, default=8)
parser.add_argument("--out-json", default=None,
                    help="Path to write metrics JSON; default: <ckpt_dir>/eval_metrics_<taxonomy>.json")
args = parser.parse_args()

ckpt_path = Path(args.ckpt)
if args.taxonomy is None:
    cfg_path = ckpt_path.parent / "config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            args.taxonomy = json.load(f).get("taxonomy", "6bg")
        print(f"→ Taxonomy from config.json: {args.taxonomy}")
    else:
        args.taxonomy = "6bg"
        print(f"⚠ No config.json found, defaulting to {args.taxonomy}")

class_names, _, _ = get_taxonomy(args.taxonomy)
NUM_CLASSES = len(class_names)          # model's native output channels

# ----- Post-hoc merge (see --remap-to) -----------------------------------
# REMAP is None when scoring natively. Otherwise CLASS_NAMES / SCORE_CLASSES are
# the TARGET taxonomy: predictions are argmaxed natively then merged, and GT is
# merged through the identical LUT, so nothing below needs to know which arm of
# the ablation it is scoring.
if args.remap_to is None or args.remap_to == args.taxonomy:
    REMAP = None
    SCORE_TAXONOMY = args.taxonomy
    CLASS_NAMES = class_names
else:
    REMAP = get_pred_remap(args.taxonomy, args.remap_to)   # raises if not remappable
    SCORE_TAXONOMY = args.remap_to
    CLASS_NAMES, _, _ = get_taxonomy(args.remap_to)
    print(f"→ Remapping predictions: '{args.taxonomy}' ({NUM_CLASSES} classes) "
          f"-> '{args.remap_to}' ({len(CLASS_NAMES)} classes) AFTER argmax")
SCORE_CLASSES = len(CLASS_NAMES)

# Resolve the obstacle class index by name (don't hardcode the integer).
# Resolved in the SCORING taxonomy: with --remap-to, the obstacle depth bin is
# taken on merged GT obstacle pixels, matching the directly-supervised arm.
obstacle_matches = [i for i, n in enumerate(CLASS_NAMES)
                    if n.lower().startswith(args.obstacle_name.lower())]
assert len(obstacle_matches) == 1, (
    f"Expected exactly one class starting with '{args.obstacle_name}', "
    f"got {[CLASS_NAMES[i] for i in obstacle_matches]} in taxonomy {SCORE_TAXONOMY}"
)
OBSTACLE_IDX = obstacle_matches[0]
print(f"→ Obstacle class: '{CLASS_NAMES[OBSTACLE_IDX]}' (index {OBSTACLE_IDX})")

device = "cuda" if torch.cuda.is_available() else "cpu"
# Fixed 480x480 input -> let cuDNN pick the fastest conv algo once.
torch.backends.cudnn.benchmark = True

ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
backbone = build_backbone(device).eval()
head = build_seg_head(ckpt, device, num_classes=NUM_CLASSES)
depth_head = build_depth_head(ckpt, device)

# -----------------------------------------------------------------------------
# Load EMA weights — these are the deployment weights that produced best_miou
# (0.7606) and match the exported ONNX. EMA wraps each module, so we load via
# AveragedModel and take .module (backbone, seg head, AND depth head).
# -----------------------------------------------------------------------------
ema_head = AveragedModel(head)
ema_head.load_state_dict(ckpt["ema_head_state"])
head = ema_head.module
head.eval()

ema_backbone = AveragedModel(backbone)
ema_backbone.load_state_dict(ckpt["ema_backbone_state"])
backbone = ema_backbone.module
backbone.eval()

ema_depth_head = AveragedModel(depth_head)
ema_depth_head.load_state_dict(ckpt["ema_depth_head_state"])
depth_head = ema_depth_head.module
depth_head.eval()
print("✓ Loaded EMA backbone + EMA seg head + EMA depth head")

print(f"\nCheckpoint step:   {ckpt.get('step', 'unknown')}")
print(f"Checkpoint best_miou (logged during training): {ckpt.get('best_miou', 'not stored')}")
print(f"Checkpoint best_delta (logged during training): {ckpt.get('best_delta', 'not stored')}")

# val data helpers (same as classes_diagnose.py)
def load_roots(split_file, root):
    return [root / l.strip() for l in open(split_file) if (root / l.strip()).exists()]

def subset(ds, n, seed=0):
    rng = random.Random(seed)
    by_s = defaultdict(list)
    for i, s in enumerate(ds.samples):
        by_s[s["id"].split("/")[0]].append(i)
    per = max(1, n // len(by_s))
    chosen = []
    for idxs in by_s.values():
        chosen += rng.sample(idxs, min(per, len(idxs)))
    return Subset(ds, chosen[:n])

def _json_num(x):
    """NaN-safe float for JSON (head-only eval can leave classes absent -> NaN IoU)."""
    if x is None:
        return None
    xf = float(x)
    return None if np.isnan(xf) else xf

if __name__ == '__main__':
    split_file = Path(args.sessions) if args.sessions else \
        SANPO_ROOT / "_meta/real/splits/test_session_ids_chest.txt"
    data_root = Path(args.root) if args.root else SANPO_ROOT / "real"
    print(f"→ Sessions: {split_file}")
    print(f"→ Root:     {data_root}")
    print(f"→ Cameras:  {tuple(args.cameras)}")

    val_full = SanpoDataset(
        session_roots=load_roots(split_file, data_root),
        image_size=IMAGE_SIZE,
        taxonomy=args.taxonomy,
        cameras=tuple(args.cameras),
    )
    if args.subset > 0:
        val_ds = subset(val_full, args.subset)
        print(f"→ Evaluating on stratified subset of {args.subset} samples")
    else:
        val_ds = val_full
        print(f"→ Evaluating on full set ({len(val_full)} samples)")

    # I/O-bound eval -> parallelize the dataloader. pin_memory + persistent_workers
    # + prefetch keep the GPU fed. Allocate at least --num-workers cores.
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )
    n_batches = len(val_loader)

    iou_meter = IoUMeter(num_classes=SCORE_CLASSES, ignore_index=255)
    # Native-taxonomy IoU, kept alongside when remapping: it is the "what did the
    # fine-grained model actually learn" number, not the comparison metric.
    iou_meter_native = None if REMAP is None else \
        IoUMeter(num_classes=NUM_CLASSES, ignore_index=255)
    depth_meter_full = DepthMeter()      # full map, all classes  -> reproduces the ~0.938 baseline
    depth_meter_obstacle = DepthMeter()  # obstacle pixels only, [min,max] m -> SANPO Table 5 comparison

    # Accumulate obstacle pixel count on-device to avoid a CUDA sync every batch.
    n_obstacle_px_t = torch.zeros((), device=device, dtype=torch.long)
    n_unmappable_t = torch.zeros((), device=device, dtype=torch.long)

    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(val_loader):
            if bi % 50 == 0:
                done = bi * args.batch_size
                rate = done / max(1e-9, time.time() - t0)
                eta = (n_batches - bi) * args.batch_size / max(1e-9, rate)
                print(f"  [{bi:>4}/{n_batches} batches | ~{done:>6} frames | "
                      f"{rate:5.1f} fr/s | ETA {eta/60:4.1f} min]", flush=True)

            img = batch["image"].to(device, non_blocking=True)
            seg = batch["seg"].to(device, non_blocking=True)                  # [B, H, W] long
            depth = batch["depth"].to(device, non_blocking=True)              # [B, 1, H, W] float
            depth_valid = batch["depth_valid"].to(device, non_blocking=True)  # [B, 1, H, W] bool (capped at 10m)

            feats = backbone.get_intermediate_layers(
                img, n=[0, 1, 2, 3], reshape=True,
                return_class_token=False, norm=True,
            )
            seg_logits = F.interpolate(head(feats), size=seg.shape[-2:],
                                       mode="bilinear", align_corners=False)
            depth_pred = F.interpolate(depth_head(feats) if hasattr(depth_head, "laterals") else depth_head(feats[3]),
                                       size=depth.shape[-2:],
                                       mode="bilinear", align_corners=False)

            # --- segmentation IoU (also fills iou_meter.confusion) ---
            if REMAP is None:
                seg_score = seg
                iou_meter.update(seg_logits.argmax(dim=1), seg)
            else:
                # Merge AFTER argmax; merge GT through the SAME LUT. Everything
                # downstream (IoU, confusion, obstacle depth bin) is then in the
                # deployment taxonomy and comparable to the direct-supervision arm.
                iou_meter_native.update(seg_logits.argmax(dim=1), seg)
                pred_score, n_unmap = remap_prediction(seg_logits, REMAP)
                seg_score = remap_target(seg, REMAP)
                iou_meter.update(pred_score, seg_score)
                n_unmappable_t += n_unmap

            # --- full-map depth delta (all classes) ---
            depth_meter_full.update(depth_pred, depth, depth_valid)

            # --- obstacle-only depth delta within [min_depth, max_depth] ---
            # obstacle pixels: use GROUND TRUTH obstacle pixels, matching SANPO's
            # protocol (metric is reported on obstacle-class GT pixels).
            obstacle_gt = (seg_score == OBSTACLE_IDX).unsqueeze(1)        # [B, 1, H, W] bool
            # GT depth is now clipped at MAX_DEPTH, so pixels sitting exactly on the cap
            # mean "10 m or further", not a real 10 m measurement. Strict upper bound
            # excludes them, keeping this the same <10m bin as the pre-clip runs.
            in_range = (depth >= args.min_depth) & (depth < args.max_depth)
            obstacle_valid = depth_valid & obstacle_gt & in_range
            depth_meter_obstacle.update(depth_pred, depth, obstacle_valid)
            n_obstacle_px_t += obstacle_valid.sum()

    n_obstacle_px = int(n_obstacle_px_t.item())
    n_unmappable = int(n_unmappable_t.item())
    elapsed_min = (time.time() - t0) / 60
    print(f"\n✓ Eval finished in {elapsed_min:.1f} min "
          f"({len(val_ds)} frames, {n_batches} batches)")

    # ---------------- segmentation ----------------
    per_class, miou = iou_meter.compute()
    print(f"\n=== SEGMENTATION ({SCORE_TAXONOMY}) ===")
    if REMAP is not None:
        print(f"(post-hoc merge of '{args.taxonomy}' predictions; "
              f"{n_unmappable:,} px had an unmappable native argmax, excluded from it)")
    print(f"mIoU: {miou:.4f}")
    print("Per-class IoU:")
    for name, iou in zip(CLASS_NAMES, per_class):
        # NaN-safe bar: a class absent from the eval set (common on head-only) -> NaN IoU
        bar = "█" * int((0.0 if np.isnan(iou) else iou) * 30)
        print(f"  {name:12s} {iou:.3f}  {bar}")

    # ---------------- confusion matrix (recall + precision) ----------------
    cm = iou_meter.confusion                        # [K, K] int64, rows = TRUE, cols = PRED
    row_sums = cm.sum(axis=1, keepdims=True)         # GT pixels per true class  (recall denom)
    col_sums = cm.sum(axis=0, keepdims=True)         # pred pixels per pred class (precision denom)
    cm_recall = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)   # row-normalized
    cm_prec   = np.where(col_sums > 0, cm / np.maximum(col_sums, 1), 0.0)   # column-normalized

    def print_cm(matrix, title, axis_note):
        print(f"\n{title}")
        print(f"  ({axis_note})")
        header = " " * 12 + "".join(f"{n[:8]:>10}" for n in CLASS_NAMES)
        print(header)
        for i, name in enumerate(CLASS_NAMES):
            row = "".join(f"{matrix[i, j]:>10.2f}" for j in range(SCORE_CLASSES))
            print(f"  {name:10s}{row}")

    def binary_iou(cm_counts, positive_idxs):
        """IoU of (union of positive classes) vs everything else, from the raw cm.

        TP = positive predicted positive, FP = negative predicted positive,
        FN = positive predicted negative. Collapsing the matrix this way is
        exactly the binary problem "is this pixel walkable", which is the
        decision the navigation app actually makes.
        """
        pos = np.zeros(cm_counts.shape[0], dtype=bool)
        pos[list(positive_idxs)] = True
        tp = int(cm_counts[np.ix_(pos, pos)].sum())
        fn = int(cm_counts[np.ix_(pos, ~pos)].sum())
        fp = int(cm_counts[np.ix_(~pos, pos)].sum())
        denom = tp + fp + fn
        return (tp / denom) if denom > 0 else float("nan"), tp, fp, fn

    print(f"\n=== CONFUSION ===")
    print_cm(cm_recall, "Row-normalized confusion (RECALL):",
             "rows = TRUE, cols = pred | diagonal = recall = 'of all real X, how many found'")
    print_cm(cm_prec, "Column-normalized confusion (PRECISION):",
             "rows = true, cols = PRED | diagonal = precision = 'when it says X, is it right' — safety-critical")

    print("\nPer-class recall / precision (diagonals):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:12s} recall={cm_recall[i, i]:.3f}   precision={cm_prec[i, i]:.3f}")

    # ---------------- binary safe-vs-rest (derived from the confusion matrix) ----------------
    # Two readings, because "safe" is ambiguous once crosswalk is its own class:
    # the safe class alone, and safe + crosswalk (both are surfaces to walk on).
    _safe_idx = [i for i, n in enumerate(CLASS_NAMES) if n.lower().startswith("safe")]
    _xwalk_idx = [i for i, n in enumerate(CLASS_NAMES) if n.lower().startswith("crosswalk")]
    binary = {}
    if _safe_idx:
        iou_b, tp_b, fp_b, fn_b = binary_iou(cm, _safe_idx)
        binary["safe_vs_rest"] = {
            "positive_classes": [CLASS_NAMES[i] for i in _safe_idx],
            "iou": _json_num(iou_b), "tp": tp_b, "fp": fp_b, "fn": fn_b,
        }
        if _xwalk_idx:
            iou_w, tp_w, fp_w, fn_w = binary_iou(cm, _safe_idx + _xwalk_idx)
            binary["walkable_vs_rest"] = {
                "positive_classes": [CLASS_NAMES[i] for i in _safe_idx + _xwalk_idx],
                "iou": _json_num(iou_w), "tp": tp_w, "fp": fp_w, "fn": fn_w,
            }
        print("\nBinary IoU (collapsed from the confusion matrix):")
        for k, v in binary.items():
            print(f"  {k:20s} IoU={v['iou']:.4f}   "
                  f"({'+'.join(v['positive_classes'])} vs rest)")

    # ---------------- GT pixel share per class ----------------
    # Why this matters for the not_safe diagnostic: not_safe folds road/curb/terrain/SKY
    # into one class. Chest vs head differ a lot in how much of the frame is each of
    # those. If not_safe's pixel SHARE jumps on head AND its IoU rises with it, the
    # gap-vs-SANPO is an eval-distribution effect (more easy ground/sky), not a weaker
    # model. (Caveat: TOTAL not_safe pixels — sky already merged by the LUT.)
    total_gt = int(cm.sum())
    print("\nGT pixel count / share per class (labelled pixels only):")
    for i, name in enumerate(CLASS_NAMES):
        n_px = int(row_sums[i, 0])
        frac = n_px / max(1, total_gt)
        print(f"  {name:12s} {n_px:>13,}  ({frac * 100:5.2f}%)")

    # ---------------- depth ----------------
    abs_rel_full, delta_full = depth_meter_full.compute()
    abs_rel_obs, delta_obs = depth_meter_obstacle.compute()

    print(f"\n=== DEPTH ===")
    print(f"Full map (all classes, valid<=10m):")
    print(f"  AbsRel  = {abs_rel_full:.4f}")
    print(f"  δ<1.25  = {delta_full:.4f}   <- sanity check vs headline 0.938")
    print(f"\nObstacle-only, GT depth in [{args.min_depth:.0f}, {args.max_depth:.0f}] m:")
    print(f"  AbsRel  = {abs_rel_obs:.4f}")
    print(f"  δ<1.25  = {delta_obs:.4f}   <- APPLES-TO-APPLES vs SANPO Table 5")
    print(f"  (obstacle pixels scored: {n_obstacle_px:,})")

    print(f"\n--- SANPO Table 5 reference (on-device baseline) ---")
    print(f"  Segmentation mIoU:  safe = 83.4 | not_safe = 64.5 | obstacle = 85.9")
    print(f"  Obstacle δ<1.25:    <10m = 0.27 | <15m = 0.25 | <80m = 0.20")
    print(f"  (model is capped at 10m, so only the <10m bin is comparable)")

    # ---------------- write metrics JSON ----------------
    out_json = Path(args.out_json) if args.out_json \
        else ckpt_path.parent / f"eval_metrics_{SCORE_TAXONOMY}.json"
    results = {
        "ckpt": str(ckpt_path),
        "backbone": "dinov3_convnext_tiny",
        "taxonomy": args.taxonomy,            # what the model was TRAINED on
        "score_taxonomy": SCORE_TAXONOMY,     # what every number below is IN
        "remap_to": args.remap_to,
        "native_class_names": list(class_names),
        "class_names": list(CLASS_NAMES),
        "sessions": str(split_file),
        "root": str(data_root),
        "cameras": list(args.cameras),
        "subset": args.subset,
        "n_frames": len(val_ds),
        "checkpoint_step": ckpt.get("step", None),
        "eval_minutes": round(elapsed_min, 2),
        "segmentation": {
            "mIoU": _json_num(miou),
            "per_class_iou": {n: _json_num(v) for n, v in zip(CLASS_NAMES, per_class)},
            "per_class_recall": {n: float(cm_recall[i, i]) for i, n in enumerate(CLASS_NAMES)},
            "per_class_precision": {n: float(cm_prec[i, i]) for i, n in enumerate(CLASS_NAMES)},
            "gt_pixels": {n: int(row_sums[i, 0]) for i, n in enumerate(CLASS_NAMES)},
            "gt_share": {n: (int(row_sums[i, 0]) / max(1, total_gt)) for i, n in enumerate(CLASS_NAMES)},
            "confusion": {
                "labels": list(CLASS_NAMES),
                "counts": cm.astype(np.int64).tolist(),        # rows=TRUE, cols=PRED
                "recall_rownorm": cm_recall.tolist(),           # row-normalized
                "precision_colnorm": cm_prec.tolist(),          # column-normalized
            },
            "binary": binary,   # safe-vs-rest / walkable-vs-rest, collapsed from `counts`
        },
        "depth": {
            "full_map": {
                "abs_rel": _json_num(abs_rel_full),
                "delta_1.25": _json_num(delta_full),
            },
            "obstacle_only": {
                "min_depth_m": args.min_depth,
                "max_depth_m": args.max_depth,
                "abs_rel": _json_num(abs_rel_obs),
                "delta_1.25": _json_num(delta_obs),
                "n_pixels_scored": int(n_obstacle_px),
            },
        },
    }
    # With --remap-to, also keep the model's own fine-grained numbers. They are
    # NOT the comparison metric (the two arms don't share a label space there),
    # but they say what the fine-grained arm actually learned before the merge.
    if REMAP is not None:
        per_class_nat, miou_nat = iou_meter_native.compute()
        cm_nat = iou_meter_native.confusion
        results["native_segmentation"] = {
            "taxonomy": args.taxonomy,
            "mIoU": _json_num(miou_nat),
            "per_class_iou": {n: _json_num(v) for n, v in zip(class_names, per_class_nat)},
            "gt_pixels": {n: int(cm_nat[i].sum()) for i, n in enumerate(class_names)},
            "confusion": {
                "labels": list(class_names),
                "counts": cm_nat.astype(np.int64).tolist(),   # rows=TRUE, cols=PRED
            },
            "unmappable_argmax_pixels": n_unmappable,
        }
        print(f"\n=== NATIVE SEGMENTATION ({args.taxonomy}) ===")
        print(f"mIoU: {miou_nat:.4f}  (over {NUM_CLASSES} classes — NOT comparable "
              f"across taxonomies, reported for reference only)")

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Metrics written to {out_json}")
