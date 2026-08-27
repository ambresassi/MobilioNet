"""Trains a DINOv3 ConvNeXt-Tiny backbone with a segmentation head and a depth
head, jointly or one task at a time. Also defines the three head modules, which
export/ and evaluation/ import from here.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import ConcatDataset, DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset.dataloader import (SanpoDataset, MapillaryDataset, NYUv2DepthDataset,
                                TAXONOMIES, get_taxonomy, IMAGE_SIZE,
                                get_pred_remap, remap_prediction, remap_target)
from models.lovasz_losses import lovasz_softmax
from models.metrics import IoUMeter, DepthMeter
from viz.plot_utils import save_qualitative, save_curves


# ================== Paths ==================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# SANPO lives outside the repo. The DINOv3 clone and its pretrained weights live
# inside it, so both are derived from PROJECT_ROOT and the repo stays movable.
SANPO_ROOT = Path("/n/holylabs/pslade_lab/Lab/asassi/sanpo")
REPO_DIR = str(PROJECT_ROOT / "third_party/dinov3")
WEIGHTS_PATH = str(PROJECT_ROOT / "checkpoints/backbone/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth")


# ================== Helper functions ==================

def load_session_roots(split_file, dataset_root):
    """Read a SANPO split .txt and return the session directories that exist."""
    with open(split_file) as f:
        ids = [l.strip() for l in f if l.strip()]
    roots = [dataset_root / sid for sid in ids]
    roots = [r for r in roots if r.exists()]
    print(f"Loaded {len(roots)} sessions from {split_file.name}")
    return roots

def subset_across_sessions(dataset, n_total, seed=0, rare_classes=None,
                           oversample_factor=3):
    """
    Sample balanced across sessions. If rare_classes is given, FRAMES containing
    any of those classes are oversampled by oversample_factor.
    """
    import hashlib, json, pickle
    from PIL import Image

    rng = random.Random(seed)
    by_session = defaultdict(list)
    for i, s in enumerate(dataset.samples):
        by_session[s["id"].split("/")[0]].append(i)

    print(f"  → {len(by_session)} sessions, "
          f"~{len(dataset)//max(1,len(by_session))} frames/session avg")

    # ---------- Frame-level rare-class scan with cache ----------
    rare_frame_idxs = set()
    if rare_classes is not None:
        cache_dir = Path("data/rare_class_cache")
        cache_dir.mkdir(exist_ok=True)
        key = hashlib.md5(
            json.dumps({
                "sessions": sorted(str(p) for p in dataset.session_roots),
                "taxonomy": dataset.taxonomy,
                "rare":     sorted(rare_classes),
            }, sort_keys=True).encode()
        ).hexdigest()
        cache_path = cache_dir / f"frames_{key}.pkl"

        if cache_path.exists():
            with open(cache_path, "rb") as f:
                rare_frame_idxs = pickle.load(f)
            print(f"  → loaded {len(rare_frame_idxs)} rare frames from cache")
        else:
            rare_set = set(rare_classes)
            for sess, idxs in by_session.items():
                for i in idxs:
                    seg_path = dataset.samples[i]["seg"]
                    seg = np.array(Image.open(seg_path), dtype=np.uint8)
                    if seg.ndim == 3:
                        seg = seg[..., 0]
                    remapped = dataset.lut[seg]
                    if rare_set & set(np.unique(remapped).tolist()):
                        rare_frame_idxs.add(i)
            with open(cache_path, "wb") as f:
                pickle.dump(rare_frame_idxs, f)
            print(f"  → scanned & cached {len(rare_frame_idxs)} rare frames "
                  f"(out of {len(dataset)}, "
                  f"~{100*len(rare_frame_idxs)/max(1,len(dataset)):.1f}%)")

    # ---------- Build the subset ----------
    per_session = max(1, n_total // len(by_session))
    chosen = []
    for sess, idxs in by_session.items():
        rare_here   = [i for i in idxs if i in rare_frame_idxs]
        normal_here = [i for i in idxs if i not in rare_frame_idxs]

        chosen += rng.sample(normal_here, min(per_session, len(normal_here)))
        for _ in range(oversample_factor):
            chosen += rare_here

    rng.shuffle(chosen)
    return Subset(dataset, chosen[:n_total])

class _SeedWorker:
    """Picklable worker_init_fn: seeds each DataLoader worker from --seed alone.

    Must be a module-level class, not a closure: this env is Python 3.14, whose
    default multiprocessing start method on Linux is `forkserver`, so worker
    arguments are PICKLED (a nested function raises PicklingError) and workers do
    NOT inherit the parent's RNG state by fork. The augmentation in
    augment_triplet draws from the `random` module inside those workers, so
    without this the augmentation stream depends on process-start details rather
    than on the seed.
    """
    def __init__(self, seed: int):
        self.seed = seed

    def __call__(self, worker_id: int):
        s = self.seed + worker_id
        random.seed(s)
        np.random.seed(s % (2 ** 32))


def masked_l1_loss(pred, target, valid):
    """L1 loss over the valid pixels only.

    pred, target, valid: all [B, 1, H, W]; valid is bool. A batch with no valid
    pixel at all returns a differentiable scalar 0 rather than NaN.
    """
    diff = (pred - target).abs()
    diff = diff[valid]
    if diff.numel() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return diff.mean()

def infinite_loader(loader):
    """Yield batches forever, so the training loop counts steps, not epochs."""
    while True:
        for batch in loader:
            yield batch

class Conv1x1SegHead(nn.Module):
    """Simple 1x1 conv head on stage 3 only (legacy baseline)."""
    def __init__(self, in_channels=768, num_classes=None):
        super().__init__()
        self.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, feats):
        return self.classifier(feats[3])   # coarsest stage only, 15x15 for a 480 input

class FPNSegHead(nn.Module):
    """Lightweight FPN: lateral 1x1 convs on each stage, top-down upsample+add,
    then a 3x3 conv on the highest-resolution merged map → class logits."""
    def __init__(self, in_channels=(96, 192, 384, 768), out_channels=256, num_classes=None):
        super().__init__()
        # 1x1 lateral convs bring all stages to a common channel count
        self.laterals = nn.ModuleList(
            [nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels]
        )
        # 3x3 smoothing conv after merging (FPN trick to reduce aliasing)
        self.smooth = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # final classifier
        self.classifier = nn.Conv2d(out_channels, num_classes, kernel_size=1)

    def forward(self, feats):
        # feats: [stage0, stage1, stage2, stage3], each [B, C_i, H_i, W_i].
        # Project every stage to the same channel count.
        c0, c1, c2, c3 = [lat(f) for lat, f in zip(self.laterals, feats)]

        # Top-down: start from coarsest, upsample and add
        p3 = c3
        p2 = c2 + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = c1 + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        p0 = c0 + F.interpolate(p1, size=c0.shape[-2:], mode="bilinear", align_corners=False)

        # Smooth + classify at highest resolution (stage 0 = 120x120 for 480 input)
        return self.classifier(self.smooth(p0))


class FPNDepthHead(nn.Module):
    """Same FPN fusion as FPNSegHead, but classifying to 1 depth channel.
    Predicts at p0 (120x120, stage-0 resolution) instead of a 1x1 conv on the
    coarsest stage (15x15) — the caller still bilinearly upsamples p0's
    prediction to full resolution, but the 120x120 grid is a real per-pixel
    prediction using stage-0 spatial features, not just a smoother upsample."""
    def __init__(self, in_channels=(96, 192, 384, 768), out_channels=256):
        super().__init__()
        self.laterals = nn.ModuleList(
            [nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels]
        )
        self.smooth = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.classifier = nn.Conv2d(out_channels, 1, kernel_size=1)

    def forward(self, feats):
        c0, c1, c2, c3 = [lat(f) for lat, f in zip(self.laterals, feats)]

        p3 = c3
        p2 = c2 + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = c1 + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        p0 = c0 + F.interpolate(p1, size=c0.shape[-2:], mode="bilinear", align_corners=False)

        return self.classifier(self.smooth(p0))


# ================== Main ==================

# Defaults. --val-every, --max-steps and --lr override theirs from the CLI.
VAL_EVERY = 1000
LOG_EVERY = 200
N_VAL_SUBSET = 3000
TRAIN_BATCH_SIZE = 16
VAL_BATCH_SIZE = 32     # val has no grads, so it fits a larger batch

# Per-stage backbone LR, deepest unfrozen stage first (index 0 = deepest).
# Each shallower stage gets a smaller LR; extend the list for a deeper backbone.
BACKBONE_STAGE_LRS = [1e-5, 5e-6, 2.5e-6, 1.25e-6]


def main():

    # ----------- Run setup -----------
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None,
                    help="If provided, use this dir; otherwise auto-generate")
    parser.add_argument("--run-name", default="unnamed", help="Short descriptive name")
    parser.add_argument("--week", default="08", help="Week number")
    parser.add_argument("--no-save", action="store_true", help="Don't save anything to disk")
    parser.add_argument("--resume", default=None,
                    help="Path to checkpoint to resume from")
    parser.add_argument("--seg-head", default="fpn", choices=["fpn", "conv1x1"],
                    help="Seg head architecture")
    parser.add_argument("--task", default="mtl", choices=["seg", "depth", "mtl"],
                    help="Which task(s) to train")
    parser.add_argument("--taxonomy", default="6bg", choices=list(TAXONOMIES),
                    help="Class taxonomy to use")
    parser.add_argument("--finetune-from", default=None,
                    help="Load weights from this ckpt but reset optimizer/scheduler/step")
    parser.add_argument("--train-data", default="real", choices=["real", "synth", "mapillary"],
                    help="Which dataset to train on. 'mapillary' trains on Mapillary Vistas "
                         "only (no SANPO, --add-mapillary implicit, validation is Mapillary-val only)")
    parser.add_argument("--human-only", action="store_true",
                    help="Train on human-annotated frames only (real data)")
    parser.add_argument("--add-head", action="store_true",
                        help="Also use head (ZED-M) annotated sessions as auxiliary seg training data (train only)")
    parser.add_argument("--add-mapillary", action="store_true",
                        help="Add Mapillary Vistas v2.0 training data for segmentation (no depth)")
    parser.add_argument("--add-depth-aux", action="store_true",
                        help="Add NYUv2 (labeled) as depth-only auxiliary training data. Real "
                             "metric depth + dummy ignore-seg, so only the depth head learns from "
                             "it. Fills SANPO's near-empty sub-1 m supervision. Works with "
                             "--task depth or mtl (a no-op for --task seg).")
    parser.add_argument("--depth-aux-repeat", type=int, default=0,
                        help="How many times to repeat the NYUv2 aux set in the ConcatDataset. "
                             "0 (default) auto-balances to ~SANPO:NYU = 1:1 like --add-mapillary; "
                             "set an explicit integer to control the SANPO:NYU ratio (NYU labeled "
                             "is only 1449 images, so high repeats risk overfitting to indoor).")
    parser.add_argument("--depth-head", default="fpn", choices=["fpn", "conv1x1"],
                        help="Depth head architecture. 'fpn' (default) is FPNDepthHead, which "
                             "fuses all four backbone stages at 120x120. 'conv1x1' is the legacy "
                             "bare 1x1 conv on stage 3 (15x15) used by every run before W21R1 — "
                             "pass it to reproduce or extend a pre-2026-07-21 ablation.")
    parser.add_argument("--depth-target", default="clip", choices=["clip", "mask"],
                        help="Depth supervision policy. 'clip' (default) clamps the target at "
                             "MAX_DEPTH so far pixels train as saturated 10 m, and treats depth==0 "
                             "as the no-data sentinel. 'mask' is the pre-2026-07-22 policy: no "
                             "clamp, >10 m masked out of supervision, 0 m kept as a valid target. "
                             "Only pass 'mask' to sit in the same regime as a run trained before "
                             "that change — its metrics are not comparable to 'clip' runs.")
    parser.add_argument("--synth-frac", type=float, default=0.42,
                        help="How many synthetic chest sessions to keep, as a fraction of the "
                             "REAL train session count (default 0.42 -> int(116*0.42)=48 sessions, "
                             "sized to give ~30%% synthetic frames when mixing synth into real). "
                             "Pass 0 to disable the cap and use every synthetic session in the "
                             "split — meaningful for --train-data synth, where there is no real "
                             "data to balance against and the default throws away 725 of 773.")
    parser.add_argument("--unfreeze-last", type=int, default=2,
                    help="Number of last backbone stages to unfreeze (1=stage3 only, 2=stage2+3, 3=stage1+2+3, 4=whole)")
    parser.add_argument("--fpn-dim", type=int, default=256,
                    help="FPN out_channels / width (only used when --seg-head fpn), e.g. 128 or 256")
    parser.add_argument("--remap-to", default=None, choices=list(TAXONOMIES),
                    help="Score validation in this DEPLOYMENT taxonomy instead of the "
                         "model's native one: argmax over the native classes, then merge "
                         "raw SANPO ids -> target classes with that taxonomy's own LUT — "
                         "the same LUT that builds its ground truth. The remapped mIoU is "
                         "what drives best.pt and best_combined.pt (S = 2*mIoU + delta<1.25), "
                         "so a fine-grained model and a directly-supervised deployment model "
                         "are selected under the SAME criterion. Native mIoU is still logged "
                         "as val_mIoU_native. A no-op when it equals --taxonomy, so it can be "
                         "passed unconditionally across both arms of a merge-timing ablation. "
                         "Requires --taxonomy to be a raw-SANPO-id taxonomy (e.g. sanpo31).")
    parser.add_argument("--reset-seg-head", action="store_true",
                    help="With --finetune-from: do NOT load the checkpoint's seg head "
                         "(or its EMA copy) — keep the fresh random init and load only the "
                         "backbone + depth head. Mandatory when the checkpoint's head has a "
                         "different class count than --taxonomy; pass it to the matching arm "
                         "too so both start from an equally untrained head.")
    parser.add_argument("--seed", type=int, default=None,
                    help="Seed python/numpy/torch AND the train DataLoader's shuffle + "
                         "worker RNGs. Default None = unseeded, i.e. exactly the "
                         "pre-existing behaviour of every run before this flag. Pass the "
                         "same value to two runs of an ablation and they see the same "
                         "frames in the same order with the same augmentations, so the "
                         "arms differ only by what the ablation changes. (Head init still "
                         "differs when the arms' class counts differ — different tensor "
                         "shapes cannot share weights — but it is drawn from the same "
                         "seeded stream, and the data stream is generator-isolated from it.)")
    parser.add_argument("--val-every", type=int, default=VAL_EVERY,
                    help=f"Validate + checkpoint every N steps (default {VAL_EVERY}). "
                         "Short runs need a finer grid so the selected checkpoint is not "
                         "quantised to a coarse validation schedule.")
    parser.add_argument("--max-steps", type=int, default=10000,
                    help="Total number of training steps")
    parser.add_argument("--lr", type=float, default=5e-5,
                    help="Base learning rate (head / log-variance params)")
    args = parser.parse_args()

    MAPILLARY_TAXONOMIES = ("4safety_xwalk_v2", "4safety_xwalk_v3")
    if (args.add_mapillary or args.train_data == "mapillary") and args.taxonomy not in MAPILLARY_TAXONOMIES:
        parser.error(f"--add-mapillary / --train-data mapillary requires --taxonomy in {MAPILLARY_TAXONOMIES}")

    # ----------- Seeding (opt-in, see --seed) -----------
    # loader_generator stays None when unseeded so DataLoader keeps its default
    # global-RNG behaviour and nothing about existing runs changes.
    loader_generator = None
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        loader_generator = torch.Generator()
        loader_generator.manual_seed(args.seed)
        print(f"→ Seeded with {args.seed} (python/numpy/torch + train loader shuffle & workers)")

    worker_init = _SeedWorker(args.seed) if args.seed is not None else None

    class_names, _, _ = get_taxonomy(args.taxonomy)
    NUM_CLASSES = len(class_names)

    # ----------- Post-hoc merge for checkpoint selection (see --remap-to) -----------
    # REMAP is None when scoring natively; otherwise validation argmaxes over the
    # native classes and merges afterwards, and SCORE_CLASS_NAMES / SCORE_NUM_CLASSES
    # are the taxonomy every reported mIoU lives in.
    if args.remap_to is None or args.remap_to == args.taxonomy:
        REMAP = None
        SCORE_CLASS_NAMES, SCORE_NUM_CLASSES = class_names, NUM_CLASSES
    else:
        REMAP = get_pred_remap(args.taxonomy, args.remap_to)   # raises if not remappable
        SCORE_CLASS_NAMES, _, _ = get_taxonomy(args.remap_to)
        SCORE_NUM_CLASSES = len(SCORE_CLASS_NAMES)
        print(f"→ Validation scored in '{args.remap_to}' ({SCORE_NUM_CLASSES} classes) "
              f"by remapping '{args.taxonomy}' predictions after argmax; "
              f"checkpoint selection uses the REMAPPED mIoU.")

    # ----------- Datasets and dataloaders -----------
    # Train on the 116 real chest-train sessions, validate on the 30 chest-test ones.
    real_train_roots = load_session_roots(
        SANPO_ROOT / "_meta/real/splits/train_session_ids_chest.txt",
        SANPO_ROOT / "real")

    synth_train_roots = load_session_roots(
        SANPO_ROOT / "_meta/synthetic/splits/train_session_ids_chest.txt",
        SANPO_ROOT / "synthetic")

    # Cap the synthetic sessions at a fraction of the REAL session count, which
    # is what makes a mixed real+synth batch land near 30% synthetic. That ratio
    # is meaningless on the --train-data synth path (no real data to balance
    # against), where the cap would starve the pretrain — hence --synth-frac 0.
    random.Random(0).shuffle(synth_train_roots)
    if args.synth_frac > 0:
        n_synth = int(len(real_train_roots) * args.synth_frac)
        synth_train_roots = synth_train_roots[:n_synth]

    print(f"  → {len(real_train_roots)} real + {len(synth_train_roots)} synthetic sessions")


    if args.train_data == "mapillary":
        print("  → --train-data mapillary: skipping SANPO train sessions entirely")
    else:
        if args.train_data == "synth":
            chosen_roots = synth_train_roots
            train_cameras = ("camera_chest",)
        else:
            chosen_roots = real_train_roots
            train_cameras = ("camera_chest",)

        # Auxiliary head-camera (ZED-M) sessions — TRAIN ONLY, eval stays chest.
        if args.add_head:
            head_train_roots = load_session_roots(
                SANPO_ROOT / "_meta/real/splits/train_session_ids_head.txt",
                SANPO_ROOT / "real")
            chosen_roots = chosen_roots + head_train_roots
            train_cameras = ("camera_chest", "camera_head")
            print(f"  → +{len(head_train_roots)} head sessions (auxiliary, train only)")

        train_full = SanpoDataset(
            session_roots=chosen_roots,
            image_size=IMAGE_SIZE,
            augment=True,
            taxonomy=args.taxonomy,
            human_only=args.human_only,
            cameras=train_cameras,
            depth_target=args.depth_target,
        )

    MAPILLARY_ROOT = Path("/n/holylabs/pslade_lab/Lab/asassi/mapillary_vistas")
    NYU_DEPTH_ROOT = Path("/n/holylabs/pslade_lab/Lab/asassi/nyu_depth_v2/extracted")

    # --train-data mapillary implies Mapillary is the (sole) training set, same as --add-mapillary
    USE_MAPILLARY = args.add_mapillary or args.train_data == "mapillary"
    if USE_MAPILLARY:
        map_train = MapillaryDataset(
            root=MAPILLARY_ROOT,
            split="training",
            image_size=IMAGE_SIZE,
            normalize_rgb=True,
            augment=True,
            taxonomy=args.taxonomy,
        )
        print(f"  → Mapillary training: {len(map_train)} samples")

    # No subsampling: the "subset" is the whole training set.
    N_TRAIN_SUBSET = len(map_train) if args.train_data == "mapillary" else len(train_full)

    if args.train_data == "mapillary":
        # No SANPO val in this mode — validation is Mapillary-val only (see map_val below).
        train_dataset = map_train
    else:
        val_full = SanpoDataset(
            session_roots=load_session_roots(
                SANPO_ROOT / "_meta/real/splits/test_session_ids_chest.txt",
                SANPO_ROOT / "real"),
            image_size=IMAGE_SIZE,
            taxonomy=args.taxonomy,
            depth_target=args.depth_target,
        )

        print(f"Full train: {len(train_full)} samples")
        print(f"Full val:   {len(val_full)} samples")

        train_dataset = subset_across_sessions(
            train_full,
            n_total=N_TRAIN_SUBSET,
            seed=0,
            oversample_factor=1,   # 1 = no rare-class oversampling
        )
        val_dataset   = subset_across_sessions(val_full,   n_total=N_VAL_SUBSET,  seed=0)

        n_sanpo_subset = len(train_dataset)  # pure SANPO train size, before any aux concat

        if args.add_mapillary:
            n_sanpo = len(train_dataset)
            n_map = len(map_train)
            repeats = max(1, round(n_sanpo / n_map))
            train_dataset = ConcatDataset([train_dataset] + [map_train] * repeats)
            n_map_total = n_map * repeats
            print(f"  → Combined training: {len(train_dataset)} samples "
                  f"(SANPO {n_sanpo} + Mapillary {n_map_total} = {n_map} x{repeats}, "
                  f"ratio SANPO:Mapillary = {n_sanpo / n_map_total:.2f}:1)")

        # NYUv2 depth-only auxiliary data (mirror of --add-mapillary, for the depth head).
        # No-op for --task seg: NYU seg is all-ignore, so it would only waste compute and
        # risk an all-ignore-seg batch — skip it entirely there.
        if args.add_depth_aux and args.task != "seg":
            nyu_train = NYUv2DepthDataset(
                root=NYU_DEPTH_ROOT,
                image_size=IMAGE_SIZE,
                normalize_rgb=True,
                augment=True,
            )
            n_nyu = len(nyu_train)
            # Auto-balance to ~SANPO:NYU = 1:1 by default; else use the explicit repeat.
            nyu_repeats = args.depth_aux_repeat if args.depth_aux_repeat > 0 \
                else max(1, round(n_sanpo_subset / n_nyu))
            train_dataset = ConcatDataset([train_dataset] + [nyu_train] * nyu_repeats)
            n_nyu_total = n_nyu * nyu_repeats
            print(f"  → +NYUv2 depth aux: {len(train_dataset)} total samples "
                  f"(NYU {n_nyu_total} = {n_nyu} x{nyu_repeats}, "
                  f"ratio SANPO:NYU = {n_sanpo_subset / n_nyu_total:.2f}:1)")
        elif args.add_depth_aux and args.task == "seg":
            print("  → --add-depth-aux ignored: --task seg has no depth head to train")

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        generator=loader_generator,   # None unless --seed: unchanged default behaviour
        worker_init_fn=worker_init,
    )

    if args.train_data != "mapillary":
        val_loader = DataLoader(
            val_dataset,
            batch_size=VAL_BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

    if USE_MAPILLARY:
        map_val = MapillaryDataset(
            root=MAPILLARY_ROOT,
            split="validation",
            image_size=IMAGE_SIZE,
            normalize_rgb=True,
            augment=False,
            taxonomy=args.taxonomy,
        )
        map_val_loader = DataLoader(
            map_val,
            batch_size=VAL_BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )
        print(f"  → Mapillary validation: {len(map_val)} samples")



    SAVE = not args.no_save

    if SAVE:
        if args.run_dir:
            run_dir = Path(args.run_dir)
        else:
            run_dir = Path("outputs/testing_output") / f"week_{args.week}" / f"{datetime.now():%m%d_%H%M}_{args.run_name}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "qualitative").mkdir(exist_ok=True)
        RUN_NAME = run_dir.name

        config = {
            "run_name": args.run_name,
            "week": args.week,
            "saved": not args.no_save,
            "command": " ".join(sys.argv),
            "image_size": list(IMAGE_SIZE),   # JSON has no tuple type
            "lr": args.lr,
            "seed": args.seed,
            "max_steps": args.max_steps,
            "val_every": args.val_every,
            "log_every": LOG_EVERY,
            "train batch_size": TRAIN_BATCH_SIZE,
            "val batch_size":   VAL_BATCH_SIZE,
            "n_train_subset": N_TRAIN_SUBSET,
            "n_val_subset":   N_VAL_SUBSET,
            "active_loss": args.task,
            "split": "real_chest",
            "seg_head": args.seg_head,
            "fpn_dim": args.fpn_dim if args.seg_head == "fpn" else None,
            "depth_head": "fpn (120x120) + 1x1 conv" if args.depth_head == "fpn"
                          else "simple 1x1 conv",   # legacy stage-3 (15x15) head
            "depth_target": args.depth_target,      # "clip" (current) vs "mask" (pre-2026-07-22)
            "loss_seg": "lovasz_softmax",
            "loss_depth": "masked_l1",
            "loss_mtl": "kendall",
            "optimizer": "AdamW decay 1e-4",
            "scheduler": "linear_warmup_500 + cosine",
            "backbone_unfrozen_stages": f"last_{args.unfreeze_last}",
            "train_data": args.train_data,
            "n_real_sessions": len(real_train_roots),
            "taxonomy": args.taxonomy,
            "num_classes": NUM_CLASSES,
            "class_names": class_names,
            # Scoring taxonomy: what val_mIoU / best.pt / best_combined.pt are in.
            # Equal to the native taxonomy unless --remap-to merged after argmax.
            "remap_to": args.remap_to,
            "score_taxonomy": args.remap_to or args.taxonomy,
            "score_class_names": SCORE_CLASS_NAMES,
            "reset_seg_head": args.reset_seg_head,
            "human_only": args.human_only,
            "add_mapillary": args.add_mapillary,
            "n_mapillary_train": len(map_train) if USE_MAPILLARY else 0,
        }
        with open(run_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"→ Saving to {run_dir}")
    else:
        run_dir = None
        RUN_NAME = "throwaway"
        print("→ Throwaway run, nothing saved to disk")

    # ----------- Model and training setup -----------

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # torch.hub runs third_party/dinov3/hubconf.py, which does
    # `from dinov3.hub.backbones import ...`. PROJECT_ROOT is on sys.path (see the
    # top of this file), so `dinov3` would resolve to whatever sits at the repo
    # root instead of the inner package. Drop PROJECT_ROOT, put REPO_DIR first,
    # evict any half-imported dinov3 module, then restore sys.path. This avoids
    # having to pip-install the DINOv3 package.
    _orig_path = list(sys.path)
    sys.path = [p for p in sys.path
                if Path(p).resolve() != PROJECT_ROOT]
    sys.path.insert(0, REPO_DIR)

    for mod_name in list(sys.modules):
        if mod_name == "dinov3" or mod_name.startswith("dinov3."):
            del sys.modules[mod_name]

    try:
        backbone = torch.hub.load(
            REPO_DIR,
            "dinov3_convnext_tiny",
            source="local",
            weights=WEIGHTS_PATH,
        ).to(device)
    finally:
        sys.path = _orig_path

    # ----------- Configuration sanity -----------
    assert len(class_names) == NUM_CLASSES, \
        f"class_names has {len(class_names)} entries, expected {NUM_CLASSES}"

    # ----------- Backbone freezing (see --unfreeze-last) -----------
    num_stages = len(backbone.stages)
    n_unfreeze = min(args.unfreeze_last, num_stages)
    unfrozen_idxs = list(range(num_stages - n_unfreeze, num_stages))  # absolute stage indices, shallow→deep
    print(f"→ Unfreezing last {n_unfreeze} of {num_stages} backbone stages: {unfrozen_idxs}")

    # Freeze everything, then re-enable and re-train() only the last n stages.
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False
    for i in unfrozen_idxs:
        for param in backbone.stages[i].parameters():
            param.requires_grad = True
        backbone.stages[i].train()

    # ----------- Decoding heads -----------
    if args.seg_head == "fpn":
            head = FPNSegHead(in_channels=(96, 192, 384, 768),
                            out_channels=args.fpn_dim,
                            num_classes=NUM_CLASSES).to(device)
    elif args.seg_head == "conv1x1":
        head = Conv1x1SegHead(in_channels=768, num_classes=NUM_CLASSES).to(device)
    if args.depth_head == "fpn":
        depth_head = FPNDepthHead(in_channels=(96, 192, 384, 768),
                                   out_channels=args.fpn_dim).to(device)
    else:
        depth_head = nn.Conv2d(768, 1, kernel_size=1).to(device)

    # ----------- Head architecture sanity -----------
    # FPNDepthHead hides its output conv behind .classifier; the legacy head IS the conv.
    _depth_out = depth_head.classifier if hasattr(depth_head, "laterals") else depth_head
    assert _depth_out.out_channels == 1, \
        f"depth head output channels {_depth_out.out_channels} != 1"

    EMA_DECAY = 0.999
    ema_avg = lambda avg_p, p, n: EMA_DECAY * avg_p + (1 - EMA_DECAY) * p

    ema_backbone   = AveragedModel(backbone,   avg_fn=ema_avg)
    ema_head       = AveragedModel(head,       avg_fn=ema_avg)
    ema_depth_head = AveragedModel(depth_head, avg_fn=ema_avg)

    # Learnable log-variance for each task (Kendall & Gal MTL)
    log_s_seg   = nn.Parameter(torch.zeros((), device=device))
    log_s_depth = nn.Parameter(torch.zeros((), device=device))

    # ----------- Loss functions -----------
    # Kept for reference / quick A-B against Lovasz; the training loop below uses
    # lovasz_softmax for segmentation and masked_l1_loss for depth.
    loss_fn = nn.CrossEntropyLoss(ignore_index=255)

    # ----------- Optimizer -----------
    # Per-stage param groups: deepest unfrozen stage gets the highest LR (BACKBONE_STAGE_LRS[0]),
    # each shallower stage a smaller one.
    backbone_param_groups = []
    backbone_params = []   # flat list, for grad clipping
    for d, i in enumerate(reversed(unfrozen_idxs)):   # d=0 → deepest unfrozen stage
        stage_params = list(backbone.stages[i].parameters())
        lr_i = BACKBONE_STAGE_LRS[min(d, len(BACKBONE_STAGE_LRS) - 1)]
        print(f"   stage {i}: lr={lr_i}")
        backbone_param_groups.append({"params": stage_params, "lr": lr_i})
        backbone_params += stage_params
    if args.task == "seg":
        optimizer = torch.optim.AdamW(
            [{"params": head.parameters(), "lr": args.lr}]
            + backbone_param_groups
            + [{"params": [log_s_seg], "lr": args.lr}],
            weight_decay=1e-4)
    elif args.task == "depth":
        optimizer = torch.optim.AdamW(
            [{"params": depth_head.parameters(), "lr": args.lr}]
            + backbone_param_groups
            + [{"params": [log_s_depth], "lr": args.lr}],
            weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(
            [{"params": list(head.parameters()) + list(depth_head.parameters()), "lr": args.lr}]
            + backbone_param_groups
            + [{"params": [log_s_seg, log_s_depth], "lr": args.lr}],
            weight_decay=1e-4)

    # ----------- LR schedule: 500-step linear warmup, then cosine to 1e-6 -----------
    warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=500)
    cosine = CosineAnnealingLR(optimizer, T_max=args.max_steps - 500, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[500])

    # ----------- Plotting setup -----------
    # Three fixed train + three fixed val frames (first / middle / last), re-rendered
    # at every validation so the qualitative panels are comparable across steps.
    if args.train_data == "mapillary":
        viz_samples = (
        [train_dataset[i] for i in [0, len(train_dataset)//2, len(train_dataset)-1]]  # train
        + [map_val[i] for i in [0, len(map_val)//2, len(map_val)-1]]                  # val (Mapillary — no SANPO val in this mode)
        )
    else:
        viz_samples = (
        [train_dataset[i] for i in [0, len(train_dataset)//2, len(train_dataset)-1]]  # train
        + [val_dataset[i] for i in [0, len(val_dataset)//2, len(val_dataset)-1]]       # val
        )
    # Metrics over time, dumped to history.json and plotted by save_curves.
    history = {k: [] for k in
               ["train_mtl","train_seg","train_depth","train_step",
                "val_mtl","val_seg","val_depth","val_mIoU",
                "val_abs_rel","val_delta_1","val_step","sigma_seg","sigma_depth"]}

    if USE_MAPILLARY:
        history.update({
            "val_map_seg": [], "val_map_mIoU": [], "val_map_step": [],
        })

    if REMAP is not None:
        # val_mIoU stays the SELECTION metric (remapped); the native-taxonomy
        # mIoU is logged alongside it for the training curves.
        history.update({"val_mIoU_native": []})

    # ----------- Validation function -----------
    def validate(step):
        backbone.eval()
        head.eval(); depth_head.eval()
        iou_meter = IoUMeter(num_classes=NUM_CLASSES, ignore_index=255)
        # Second meter in the deployment taxonomy, fed by the post-hoc merge.
        iou_meter_remap = None if REMAP is None else \
            IoUMeter(num_classes=SCORE_NUM_CLASSES, ignore_index=255)
        n_unmappable = 0
        depth_meter = DepthMeter()
        rv = {"mtl": 0., "seg": 0., "depth": 0., "n": 0}   # running sums, averaged at the end

        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device)
                seg = batch["seg"].to(device)
                depth = batch["depth"].to(device)
                depth_valid = batch["depth_valid"].to(device)

                # Validation runs the EMA weights, not the live ones — that is what
                # export/ ships and what the reported metrics refer to.
                feats = ema_backbone.module.get_intermediate_layers(
                img, n=[0,1,2,3], reshape=True, return_class_token=False, norm=True)
                seg_logits = F.interpolate(ema_head(feats), size=seg.shape[-2:],
                           mode="bilinear", align_corners=False)
                # FPNDepthHead fuses all stages -> takes feats; the legacy 1x1 conv
                # takes feats[3] only. Duck-type on the FPN head's `laterals` attr
                # (same idiom as viz/plot_utils.py and the eval scripts).
                _edh = ema_depth_head.module
                depth_pred = F.interpolate(
                           _edh(feats) if hasattr(_edh, "laterals") else _edh(feats[3]),
                           size=depth.shape[-2:],
                           mode="bilinear", align_corners=False)

                seg_loss = lovasz_softmax(F.softmax(seg_logits, dim=1), seg, ignore=255)
                depth_loss = masked_l1_loss(depth_pred, depth, depth_valid)
                rv["mtl"]   += (seg_loss + depth_loss).item()
                rv["seg"]   += seg_loss.item()
                rv["depth"] += depth_loss.item()
                rv["n"]     += 1
                iou_meter.update(seg_logits.argmax(dim=1), seg)
                if iou_meter_remap is not None:
                    # Merge AFTER argmax, then score against the same GT merged
                    # through the same LUT -> directly comparable to a model
                    # supervised on that merged taxonomy from the start.
                    pred_r, n_unmap = remap_prediction(seg_logits, REMAP)
                    iou_meter_remap.update(pred_r, remap_target(seg, REMAP))
                    n_unmappable += int(n_unmap.item())
                depth_meter.update(depth_pred, depth, depth_valid)

        n = rv["n"]
        miou_native = iou_meter.compute()[1]   # compute() -> (iou_per_class, mean_iou)
        # Selection metric: remapped when --remap-to is active, else native.
        miou = miou_native if iou_meter_remap is None else iou_meter_remap.compute()[1]
        abs_rel, delta_1 = depth_meter.compute()
        history["val_mtl"].append(rv["mtl"]/n)   # mean over the n validation batches
        history["val_seg"].append(rv["seg"]/n)
        history["val_depth"].append(rv["depth"]/n)
        history["val_mIoU"].append(miou)
        history["val_step"].append(step)
        history["val_abs_rel"].append(abs_rel)
        history["val_delta_1"].append(delta_1)
        extra = ""
        if iou_meter_remap is not None:
            history["val_mIoU_native"].append(miou_native)
            extra = (f"  mIoU_native={miou_native:.3f}"
                     f"  (unmappable argmax px: {n_unmappable:,})")
        print(f"  [val @ step {step}] mtl={rv['mtl']/n:.4f}  seg={rv['seg']/n:.4f}  "
              f"depth={rv['depth']/n:.4f}  mIoU={miou:.3f}  AbsRel={abs_rel:.3f}  δ<1.25={delta_1:.3f}"
              + extra)
        # mIoU and delta<1.25 only: those are the two SANPO headline metrics, and
        # the only ones checkpoint selection reads. AbsRel is logged, not returned.
        return miou, delta_1

    def validate_mapillary(step):
        """Validation pass on Mapillary Vistas val set (segmentation only, no depth)."""
        backbone.eval()
        head.eval()
        iou_meter_map = IoUMeter(num_classes=NUM_CLASSES, ignore_index=255)
        seg_running = 0.0
        n = 0

        with torch.no_grad():
            for batch in map_val_loader:
                img = batch["image"].to(device)
                seg = batch["seg"].to(device)

                feats = ema_backbone.module.get_intermediate_layers(
                    img, n=[0,1,2,3], reshape=True, return_class_token=False, norm=True)
                seg_logits = F.interpolate(ema_head(feats), size=seg.shape[-2:],
                               mode="bilinear", align_corners=False)

                seg_loss = lovasz_softmax(F.softmax(seg_logits, dim=1), seg, ignore=255)
                seg_running += seg_loss.item()
                n += 1
                iou_meter_map.update(seg_logits.argmax(dim=1), seg)

        miou_map = iou_meter_map.compute()[1]
        history["val_map_seg"].append(seg_running / n)
        history["val_map_mIoU"].append(miou_map)
        history["val_map_step"].append(step)
        print(f"  [val-MAP @ step {step}] seg={seg_running/n:.4f}  mIoU={miou_map:.3f}")
        return miou_map

    # ----------- Training loop -----------

    train_iter = infinite_loader(train_loader)
    head.train(); depth_head.train()
    running = {"mtl": 0., "seg": 0., "depth": 0., "n": 0}   # summed over LOG_EVERY steps

    # -1 so the first validation always beats them.
    best_miou = -1
    best_delta = -1
    best_combined = -1   # 2*mIoU + delta_1: the seg-weighted joint score
    if args.add_mapillary:
        best_map_miou = -1

    def save_ckpt(path):
        """Write a resumable checkpoint: weights, EMA weights, optimizer, history.

        Only the UNFROZEN backbone stages are stored — the frozen ones are still
        exactly the DINOv3 init, so reloading rebuilds the backbone from
        WEIGHTS_PATH first and then applies these. A .pt file is therefore not
        standalone; export/ and evaluation/ do that rebuild for you.
        """
        torch.save({
            "step": step,
            "head_state": head.state_dict(),
            "depth_head_state": depth_head.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            **{f"backbone_stage{i}_state": backbone.stages[i].state_dict() for i in unfrozen_idxs},
            "history": history,
            "best_miou": best_miou,
            "best_delta": best_delta,
            "best_combined": best_combined,
            "ema_backbone_state":   ema_backbone.state_dict(),
            "ema_head_state":       ema_head.state_dict(),
            "ema_depth_head_state": ema_depth_head.state_dict(),
            "log_s_seg": log_s_seg.detach().cpu(),
            "log_s_depth": log_s_depth.detach().cpu(),
        }, path)

    # --resume continues a run exactly (optimizer, scheduler, step, history);
    # --finetune-from starts a NEW run from another run's weights. --resume wins
    # if both are passed, so a requeued two-stage job picks up where it stopped.
    start_step = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        head.load_state_dict(ckpt["head_state"])
        depth_head.load_state_dict(ckpt["depth_head_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        history.update(ckpt["history"])
        best_miou = ckpt.get("best_miou", -1)
        best_delta = ckpt.get("best_delta", -1)
        best_combined = ckpt.get("best_combined", -1)
        start_step = ckpt["step"] + 1
        ema_backbone.load_state_dict(ckpt["ema_backbone_state"])
        ema_head.load_state_dict(ckpt["ema_head_state"])
        ema_depth_head.load_state_dict(ckpt["ema_depth_head_state"])
        for i in unfrozen_idxs:
            key = f"backbone_stage{i}_state"
            if key in ckpt:
                backbone.stages[i].load_state_dict(ckpt[key])
        if "log_s_seg" in ckpt:
            log_s_seg.data.copy_(ckpt["log_s_seg"].to(device))
        if "log_s_depth" in ckpt:
            log_s_depth.data.copy_(ckpt["log_s_depth"].to(device))
        print(f"→ Resumed from step {ckpt['step']}")

    elif args.finetune_from:
        # Weights only — NOT optimizer, scheduler, step or history.
        ckpt = torch.load(args.finetune_from, map_location=device, weights_only=False)
        if args.reset_seg_head:
            # Backbone (+ depth head) transfer only. Required when the checkpoint's
            # head has a different class count than --taxonomy, and used
            # deliberately in the matching arm of a taxonomy ablation so both arms
            # start their seg head from the same (fresh) place.
            print("  → --reset-seg-head: seg head + its EMA keep their fresh init "
                  "(checkpoint head_state / ema_head_state ignored)")
        else:
            head.load_state_dict(ckpt["head_state"])
        try:
            depth_head.load_state_dict(ckpt["depth_head_state"])
        except RuntimeError as e:
            # depth_head is never in the optimizer during a seg-only pretrain stage
            # (see task=="seg" param groups above), so a --finetune-from checkpoint
            # coming from that stage carries an untrained depth_head. An
            # architecture mismatch here (e.g. finetuning a new FPNDepthHead run
            # from a pre-FPNDepthHead pretrain checkpoint) just means those
            # never-trained weights can't be reused -- keep depth_head's fresh
            # init instead of crashing.
            print(f"  ⚠ depth_head_state incompatible with current depth head "
                  f"architecture (ckpt predates it?) — keeping fresh init:\n    {e}")
        for i in unfrozen_idxs:
            key = f"backbone_stage{i}_state"
            if key in ckpt:
                backbone.stages[i].load_state_dict(ckpt[key])
            else:
                print(f"  ⚠ {key} not in checkpoint — stage {i} keeps its DINOv3 init")
        ema_backbone.load_state_dict(ckpt["ema_backbone_state"])
        if not args.reset_seg_head:
            ema_head.load_state_dict(ckpt["ema_head_state"])
        try:
            ema_depth_head.load_state_dict(ckpt["ema_depth_head_state"])
        except RuntimeError as e:
            # Same reasoning as the raw depth_head load above -- an incompatible
            # EMA depth head just means those never-trained weights don't carry
            # over; ema_depth_head keeps tracking the fresh-init depth_head instead.
            print(f"  ⚠ ema_depth_head_state incompatible with current depth head "
                  f"architecture (ckpt predates it?) — keeping fresh init:\n    {e}")
        if "log_s_seg" in ckpt:
            log_s_seg.data.copy_(ckpt["log_s_seg"].to(device))
            log_s_depth.data.copy_(ckpt["log_s_depth"].to(device))
        print(f"→ Finetuning from {args.finetune_from} (fresh optimizer/scheduler/step)")

    # --- Training loop ---
    # A batch is {image, seg, depth, depth_valid}; see dataset/dataloader.py.
    for step in range(start_step, args.max_steps + 1):
        batch = next(train_iter)
        img = batch["image"].to(device)
        seg = batch["seg"].to(device)
        depth = batch["depth"].to(device)
        depth_valid = batch["depth_valid"].to(device)

        feats = backbone.get_intermediate_layers(
            img, n=[0,1,2,3], reshape=True,
            return_class_token=False, norm=True)

        seg_logits = F.interpolate(head(feats), size=seg.shape[-2:],
                                   mode="bilinear", align_corners=False)
        depth_pred = F.interpolate(
                           depth_head(feats) if hasattr(depth_head, "laterals") else depth_head(feats[3]),
                           size=depth.shape[-2:],
                                   mode="bilinear", align_corners=False)

        # Guard the all-ignore-seg batch: a batch composed entirely of NYU depth-aux
        # samples (seg all 255) makes lovasz_softmax return an empty [0, C] tensor rather
        # than a scalar 0, which then breaks loss.backward() and the .item() logging below.
        # Fall back to a scalar 0 so only the depth loss drives such (rare) steps.
        if (seg != 255).any():
            seg_loss = lovasz_softmax(F.softmax(seg_logits, dim=1), seg, ignore=255)
        else:
            seg_loss = torch.zeros((), device=seg_logits.device, requires_grad=True)
        depth_loss = masked_l1_loss(depth_pred, depth, depth_valid)

        if args.task == "seg":
            loss = seg_loss
        elif args.task == "depth":
            loss = depth_loss
        else:
            # Kendall & Gal uncertainty weighting (arxiv 1705.07115): the two
            # log-variances are learned, so the seg/depth balance is not a fixed
            # hyperparameter. sigma_seg / sigma_depth are logged every LOG_EVERY.
            loss = (torch.exp(-log_s_seg) * seg_loss   + 0.5 * log_s_seg + torch.exp(-log_s_depth) * depth_loss + 0.5 * log_s_depth)

        optimizer.zero_grad()
        loss.backward()
        mtl_loss   = seg_loss + depth_loss   # logged unweighted, so runs stay comparable

        torch.nn.utils.clip_grad_norm_(
            list(head.parameters()) + list(depth_head.parameters()) + backbone_params,
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()

        ema_backbone.update_parameters(backbone)
        ema_head.update_parameters(head)
        ema_depth_head.update_parameters(depth_head)

        running["mtl"]   += mtl_loss.item()
        running["seg"]   += seg_loss.item()
        running["depth"] += depth_loss.item()
        running["n"]     += 1

        if step == 1:
            B = img.shape[0]
            H,W = IMAGE_SIZE
            assert seg_logits.shape == (B, NUM_CLASSES, H, W)
            assert depth_pred.shape == (B, 1, H, W)
            assert torch.isfinite(mtl_loss)
            print("✓ First-step sanity checks passed")

        if step % LOG_EVERY == 0:
            n = running["n"]
            history["train_mtl"].append(running["mtl"]/n)
            history["train_seg"].append(running["seg"]/n)
            history["train_depth"].append(running["depth"]/n)
            history["train_step"].append(step)
            print(f"step {step:5d} | mtl={running['mtl']/n:.4f}  "
                  f"seg={running['seg']/n:.4f}  depth={running['depth']/n:.4f}")
            running = {"mtl": 0., "seg": 0., "depth": 0., "n": 0}
            # Convert log-variance → σ for readability
            history["sigma_seg"].append(torch.exp(0.5 * log_s_seg).item())
            history["sigma_depth"].append(torch.exp(0.5 * log_s_depth).item())
            print(f"          σ_seg={history['sigma_seg'][-1]:.3f}  σ_depth={history['sigma_depth'][-1]:.3f}")

        # --- Validation and checkpointing ---
        if step % args.val_every == 0:
            if args.train_data == "mapillary":
                # No SANPO val in this mode — Mapillary val mIoU drives best.pt directly.
                miou = validate_mapillary(step)
                if SAVE:
                    save_qualitative(viz_samples, ema_backbone.module, ema_head.module, ema_depth_head.module,
                                     device, run_dir, step, RUN_NAME, taxonomy = args.taxonomy, labels= ["train", "train", "train", "val", "val", "val"])
                    save_curves(history, run_dir, RUN_NAME)
                save_ckpt(run_dir / "latest.pt")          # always overwrite
                if miou > best_miou:
                    best_miou = miou
                    save_ckpt(run_dir / "best.pt")        # only when better (Mapillary val mIoU)
            else:
                miou, delta_1 = validate(step)
                if SAVE:
                    save_qualitative(viz_samples, ema_backbone.module, ema_head.module, ema_depth_head.module,
                                     device, run_dir, step, RUN_NAME, taxonomy = args.taxonomy, labels= ["train", "train", "train", "val", "val", "val"])
                    save_curves(history, run_dir, RUN_NAME)
                save_ckpt(run_dir / "latest.pt")          # always overwrite
                if miou > best_miou:
                    best_miou = miou
                    save_ckpt(run_dir / "best.pt")        # only when better
                if delta_1 > best_delta:
                    best_delta = delta_1
                    save_ckpt(run_dir / "best_depth.pt")
                # Joint pick: near-peak mIoU at a point where depth has converged.
                # Weight 2 on mIoU because delta<1.25 saturates near 0.93 and would
                # otherwise contribute almost no discrimination between steps.
                combined = 2 * miou + delta_1
                if combined > best_combined:
                    best_combined = combined
                    save_ckpt(run_dir / "best_combined.pt")

                if args.add_mapillary:
                    miou_map = validate_mapillary(step)
                    if SAVE and miou_map > best_map_miou:
                        best_map_miou = miou_map
                        save_ckpt(run_dir / "best_mapillary.pt")

            head.train(); depth_head.train()
            for i in unfrozen_idxs:
                backbone.stages[i].train()

    if SAVE:
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
