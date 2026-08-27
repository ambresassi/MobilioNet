"""The three datasets (SANPO, Mapillary Vistas, NYUv2) and the class taxonomies
they map raw labels through. All yield the same {image, seg, depth,
depth_valid, id} dict at IMAGE_SIZE.
"""
import gzip
import json
import random as _random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnF
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import InterpolationMode


IGNORE_INDEX = 255
IMAGENET_MEAN = [0.485, 0.456, 0.406]   # the backbone was pretrained with these
IMAGENET_STD = [0.229, 0.224, 0.225]

MIN_DEPTH = 0.0
# Depth is CLIPPED at 10 m, not masked: ~16% of SANPO pixels are farther than
# that, and masking them would throw away a sixth of the supervision. They train
# as a saturated 10 m target instead. Consequence: full-frame depth metrics
# include that saturated band and are not comparable to pre-clip runs — compare
# the obstacle-only <10 m bin in evaluation/ instead.
MAX_DEPTH = 10.0

IMAGE_SIZE = (480, 480)  # (H, W)

# ============================================================
#                  TAXONOMY REGISTRY
# ============================================================
# Each entry defines: class_names, palette (RGB uint8), and a
# `lut_builder` that returns a 256-entry np.uint8 LUT mapping
# raw SANPO ids -> taxonomy class id (or IGNORE_INDEX).
# ============================================================

def _lut_6_background(ignore_index=IGNORE_INDEX):
    """6 classes, background-dominant: background, road, crosswalk, sidewalk, curb, terrain."""
    BACKGROUND, ROAD, CROSSWALK, SIDEWALK, CURB, TERRAIN = 0, 1, 2, 3, 4, 5
    lut = np.full(256, BACKGROUND, dtype=np.uint8)
    lut[0] = ignore_index            # unlabeled
    lut[1] = ROAD
    lut[5] = CROSSWALK
    lut[3] = SIDEWALK                # sidewalk
    lut[6] = SIDEWALK                # paved trail
    lut[17] = SIDEWALK               # other walkable surface
    lut[2] = CURB
    lut[30] = TERRAIN
    return lut

def _lut_6_ignore(ignore_index=IGNORE_INDEX):
    """6 classes, ignore-dominant: sidewalk, road, crosswalk, curb, terrain, stairs."""
    SIDEWALK, ROAD, CROSSWALK, CURB, TERRAIN, STAIRS = 0, 1, 2, 3, 4, 5
    lut = np.full(256, ignore_index, dtype=np.uint8)
    lut[3]  = SIDEWALK
    lut[6]  = SIDEWALK
    lut[17] = SIDEWALK
    lut[1]  = ROAD
    lut[5]  = CROSSWALK
    lut[2]  = CURB
    for tid in [16, 18, 19, 30]:
        lut[tid] = TERRAIN
    lut[15] = STAIRS
    return lut

def _lut_3_safety(ignore_index=IGNORE_INDEX):
    """3 classes: safe_to_walk, not_safe_to_walk, obstacle."""
    SAFE, NOT_SAFE, OBSTACLE = 0, 1, 2
    lut = np.full(256, ignore_index, dtype=np.uint8)
    for tid in [3, 5, 6, 15, 17, 30]:           # safe
        lut[tid] = SAFE
    for tid in [0, 1, 2, 16, 18, 19, 27]:       # not safe
        lut[tid] = NOT_SAFE
    for tid in [4, 7, 8, 9, 10, 11, 12, 13, 14,
                20, 21, 22, 23, 24, 25, 26, 28, 29]:
        lut[tid] = OBSTACLE
    return lut

def _lut_4_safety_crosswalk(ignore_index=IGNORE_INDEX):
    """4 classes: safe_to_walk, not_safe_to_walk, obstacle, crosswalk."""
    SAFE, NOT_SAFE, OBSTACLE, CROSSWALK = 0, 1, 2, 3
    lut = np.full(256, ignore_index, dtype=np.uint8) # unlabeled (id = 0) in ignore -> maybe also should ignore sky , added sky 27
    for tid in [3, 6, 15, 17, 30]:              # safe (without crosswalk)
        lut[tid] = SAFE
    for tid in [1, 2, 16, 18, 19, 27]: #sky 27
        lut[tid] = NOT_SAFE
    for tid in [4, 7, 8, 9, 10, 11, 12, 13, 14,
                20, 21, 22, 23, 24, 25, 26, 28, 29]:
        lut[tid] = OBSTACLE
    lut[5] = CROSSWALK
    return lut

def _lut_4_safety_crosswalk_v2(ignore_index=IGNORE_INDEX):
    """4 classes: safe_to_walk, not_safe_to_walk, obstacle, crosswalk.

    Same as _lut_4_safety_crosswalk, except terrain (30) -> NOT_SAFE
    and stairs (15) -> OBSTACLE (instead of SAFE for both)."""
    SAFE, NOT_SAFE, OBSTACLE, CROSSWALK = 0, 1, 2, 3
    lut = np.full(256, ignore_index, dtype=np.uint8) # unlabeled (id = 0) in ignore
    for tid in [3, 6, 17]:                      # safe (without crosswalk)
        lut[tid] = SAFE
    for tid in [1, 2, 16, 18, 19, 27, 30]:      # sky 27, terrain 30
        lut[tid] = NOT_SAFE
    for tid in [4, 7, 8, 9, 10, 11, 12, 13, 14,
                15, 20, 21, 22, 23, 24, 25, 26, 28, 29]:  # stairs 15
        lut[tid] = OBSTACLE
    lut[5] = CROSSWALK
    return lut

def _lut_4_safety_crosswalk_v3(ignore_index=IGNORE_INDEX):
    """4 classes: safe_to_walk, not_safe_to_walk, obstacle, crosswalk.

    Same as _lut_4_safety_crosswalk_v2, except sky (27) -> OBSTACLE
    (instead of NOT_SAFE)."""
    SAFE, NOT_SAFE, OBSTACLE, CROSSWALK = 0, 1, 2, 3
    lut = np.full(256, ignore_index, dtype=np.uint8) # unlabeled (id = 0) in ignore
    for tid in [3, 6, 17]:                      # safe (without crosswalk)
        lut[tid] = SAFE
    for tid in [1, 2, 16, 18, 19, 30]:          # terrain 30 (sky moved to obstacle)
        lut[tid] = NOT_SAFE
    for tid in [4, 7, 8, 9, 10, 11, 12, 13, 14,
                15, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]:  # stairs 15, sky 27
        lut[tid] = OBSTACLE
    lut[5] = CROSSWALK
    return lut


def _lut_sanpo31(ignore_index=IGNORE_INDEX):
    """31 classes = SANPO's own label set, IDENTITY over raw ids 1..30.

    Class id == raw SANPO id, so this taxonomy is the "no merge at all" arm of
    the merge-timing ablation: it has COMPLETE label coverage (every raw id that
    exists is a class of its own), which makes the merge to a deployment
    taxonomy fully deferrable to after training — see get_pred_remap.

    id 0 ("unlabeled") -> ignore_index, the same convention as
    _lut_4_safety_crosswalk_v3. Index 0 therefore stays a live output channel of
    the head (31 channels, ids 0..30) but never appears as a target, so it gets
    no gradient. get_pred_remap excludes it from the remapped argmax.
    """
    lut = np.arange(256, dtype=np.uint8)   # identity
    lut[0] = ignore_index                  # unlabeled
    lut[31:] = ignore_index                # ids 31..255 don't exist in SANPO
    return lut


# Verbatim from /n/holylabs/pslade_lab/Lab/asassi/sanpo/_meta/labelmap.json,
# ordered by raw id 0..30. Do not rename: these are the dataset's own names.
_SANPO31_CLASS_NAMES = [
    "unlabeled", "road", "curb", "sidewalk", "guard rail/road barrier",
    "crosswalk", "paved trail", "building", "wall/fence", "hand rail",
    "opening-door", "opening-gate", "pedestrian", "rider", "animal",
    "stairs", "water body", "other walkable surface", "inaccessible surface",
    "railway track", "obstacle", "vehicle", "traffic sign", "traffic light",
    "pole", "bus stop", "bike rack", "sky", "tree", "vegetation", "terrain",
]

# 31 distinguishable colors: black for id 0 (unlabeled, never a target), then
# tab20 (minus its near-duplicate grey) + tab20b. Visualization only.
_SANPO31_PALETTE = np.array([
    [  0,   0,   0],  #  0 unlabeled
    [ 31, 119, 180],  #  1 road
    [174, 199, 232],  #  2 curb
    [255, 127,  14],  #  3 sidewalk
    [255, 187, 120],  #  4 guard rail/road barrier
    [ 44, 160,  44],  #  5 crosswalk
    [152, 223, 138],  #  6 paved trail
    [214,  39,  40],  #  7 building
    [255, 152, 150],  #  8 wall/fence
    [148, 103, 189],  #  9 hand rail
    [197, 176, 213],  # 10 opening-door
    [140,  86,  75],  # 11 opening-gate
    [196, 156, 148],  # 12 pedestrian
    [227, 119, 194],  # 13 rider
    [247, 182, 210],  # 14 animal
    [127, 127, 127],  # 15 stairs
    [188, 189,  34],  # 16 water body
    [219, 219, 141],  # 17 other walkable surface
    [ 23, 190, 207],  # 18 inaccessible surface
    [158, 218, 229],  # 19 railway track
    [ 57,  59, 121],  # 20 obstacle
    [ 82,  84, 163],  # 21 vehicle
    [107, 110, 207],  # 22 traffic sign
    [156, 158, 222],  # 23 traffic light
    [ 99, 121,  57],  # 24 pole
    [140, 162,  82],  # 25 bus stop
    [181, 207, 107],  # 26 bike rack
    [206, 219, 156],  # 27 sky
    [140, 109,  49],  # 28 tree
    [189, 158,  57],  # 29 vegetation
    [231, 186,  82],  # 30 terrain
], dtype=np.uint8)


TAXONOMIES = {
    "6bg": {
        "class_names": ["background", "road", "crosswalk", "sidewalk", "curb", "terrain"],
        "palette": np.array([
            [ 80,  80,  80],
            [244,  35, 232],
            [220, 220,   0],
            [128,  64, 128],
            [255,   0,   0],
            [  0, 128,   0],
        ], dtype=np.uint8),
        "lut_builder": _lut_6_background,
    },
    "6ignore": {
        "class_names": ["sidewalk", "road", "crosswalk", "curb", "terrain", "stairs"],
        "palette": np.array([
            [128,  64, 128],
            [244,  35, 232],
            [220, 220,   0],
            [255,   0,   0],
            [  0, 128,   0],
            [  0,   0, 255],
        ], dtype=np.uint8),
        "lut_builder": _lut_6_ignore,
    },
    "3safety": {
        "class_names": ["safe_to_walk", "not_safe_to_walk", "obstacle"],
        "palette": np.array([
            [  0, 200,  83],
            [229,  57,  53],
            [255, 193,   7],
        ], dtype=np.uint8),
        "lut_builder": _lut_3_safety,
    },
    "4safety_xwalk": {
        "class_names": ["safe_to_walk", "not_safe_to_walk", "obstacle", "crosswalk"],
        "palette": np.array([
            [  0, 200,  83],
            [229,  57,  53],
            [255, 193,   7],
            [220, 220,   0],
        ], dtype=np.uint8),
        "lut_builder": _lut_4_safety_crosswalk,
    },
    "4safety_xwalk_v2": {
        "class_names": ["safe_to_walk", "not_safe_to_walk", "obstacle", "crosswalk"],
        "palette": np.array([
            [  0, 200,  83],
            [229,  57,  53],
            [255, 193,   7],
            [220, 220,   0],
        ], dtype=np.uint8),
        "lut_builder": _lut_4_safety_crosswalk_v2,
    },
    "4safety_xwalk_v3": {
        "class_names": ["safe_to_walk", "not_safe_to_walk", "obstacle", "crosswalk"],
        "palette": np.array([
            [  0, 200,  83],
            [229,  57,  53],
            [ 80,  80,  80],
            [220, 220,   0],
        ], dtype=np.uint8),
        "lut_builder": _lut_4_safety_crosswalk_v3,
    },
    "sanpo31": {
        "class_names": _SANPO31_CLASS_NAMES,
        "palette": _SANPO31_PALETTE,
        "lut_builder": _lut_sanpo31,
        "raw_ids": True,   # class id == raw SANPO id -> predictions are remappable
    },
}

DEFAULT_TAXONOMY = "6bg"


def get_taxonomy(name: str):
    """Return (class_names, palette, lut) for a named taxonomy."""
    if name not in TAXONOMIES:
        raise ValueError(f"Unknown taxonomy {name!r}. Choices: {list(TAXONOMIES)}")
    tax = TAXONOMIES[name]
    return tax["class_names"], tax["palette"], tax["lut_builder"]()


# ============================================================
#         POST-HOC PREDICTION REMAP (merge after training)
# ============================================================
# A model trained on a fine-grained taxonomy can be scored in a coarser
# deployment taxonomy by merging its ARGMAX after the fact, instead of being
# supervised on the merged labels in the first place. The merge must go through
# the SAME lut_builder that produced the coarse ground truth, otherwise the two
# arms of the ablation differ by more than merge timing.
#
# This is only well-defined when the source taxonomy's class ids ARE raw SANPO
# ids (`raw_ids: True`), because every lut_builder is keyed on raw SANPO ids.
# ============================================================

def get_pred_remap(src_taxonomy: str, dst_taxonomy: str):
    """LUT mapping a src-taxonomy PREDICTED class id -> dst-taxonomy class id.

    Returns (lut, mappable):
      lut       int64 [n_src], entry i = dst class for src class i (IGNORE_INDEX
                where src class i has no dst class)
      mappable  bool  [n_src], False exactly where lut == IGNORE_INDEX

    Identity (and all-True mappable) when src == dst, so callers can pass
    --remap-to unconditionally and get a no-op for an already-deployment-taxonomy
    model.
    """
    if src_taxonomy not in TAXONOMIES:
        raise ValueError(f"Unknown source taxonomy {src_taxonomy!r}")
    if dst_taxonomy not in TAXONOMIES:
        raise ValueError(f"Unknown target taxonomy {dst_taxonomy!r}")

    n_src = len(TAXONOMIES[src_taxonomy]["class_names"])
    if src_taxonomy == dst_taxonomy:
        lut = np.arange(n_src, dtype=np.int64)
        return lut, np.ones(n_src, dtype=bool)

    if not TAXONOMIES[src_taxonomy].get("raw_ids", False):
        raise ValueError(
            f"Cannot remap predictions from {src_taxonomy!r} to {dst_taxonomy!r}: "
            f"{src_taxonomy!r} class ids are not raw SANPO ids, so its classes "
            f"carry no raw id to look up in the {dst_taxonomy!r} LUT. Only "
            f"taxonomies flagged raw_ids=True (or src == dst) can be remapped."
        )

    # src class id == raw SANPO id, so the dst lut_builder indexes straight in.
    dst_lut = TAXONOMIES[dst_taxonomy]["lut_builder"]()      # 256-entry, raw id -> dst
    lut = dst_lut[:n_src].astype(np.int64)
    mappable = lut != IGNORE_INDEX
    return lut, mappable


def remap_prediction(seg_logits: torch.Tensor, remap) -> tuple[torch.Tensor, torch.Tensor]:
    """argmax over the model's native classes, then merge raw ids -> dst classes.

    `remap` is the (lut, mappable) pair from get_pred_remap.

    Native classes with no dst class (e.g. sanpo31's id 0 "unlabeled", which is
    an ignore target and so never trained) are excluded from the argmax rather
    than predicted and then dropped: dropping them would silently shrink the
    confusion-matrix denominator and inflate IoU. The count of pixels whose
    UNMASKED argmax would have landed on such a class is returned so it can be
    reported — it should be ~0.

    Returns (pred_dst [B, H, W] long, n_unmappable_argmax scalar tensor).
    """
    lut, mappable = remap
    lut_t = torch.as_tensor(lut, device=seg_logits.device, dtype=torch.long)
    mappable_t = torch.as_tensor(mappable, device=seg_logits.device)

    raw_argmax = seg_logits.argmax(dim=1)
    n_unmappable = (~mappable_t[raw_argmax]).sum()

    if bool(mappable_t.all()):
        masked_argmax = raw_argmax
    else:
        masked = seg_logits.masked_fill(
            ~mappable_t.view(1, -1, *([1] * (seg_logits.dim() - 2))), float("-inf"))
        masked_argmax = masked.argmax(dim=1)

    return lut_t[masked_argmax], n_unmappable


def remap_target(seg: torch.Tensor, remap) -> torch.Tensor:
    """Merge a src-taxonomy GROUND TRUTH map into the dst taxonomy.

    Same LUT as remap_prediction, so `remap_target(gt_sanpo31)` is pixel-identical
    to loading the frame with the dst taxonomy directly (the dataset applies its
    LUT before a NEAREST resize/crop, and nearest sampling commutes with a LUT).
    IGNORE_INDEX in, IGNORE_INDEX out.
    """
    lut, _ = remap
    lut_t = torch.as_tensor(lut, device=seg.device, dtype=torch.long)
    out = torch.full_like(seg, IGNORE_INDEX)
    known = seg < lut_t.numel()          # leaves IGNORE_INDEX (255) untouched
    out[known] = lut_t[seg[known]]
    return out


def unnormalize_image(image_t: torch.Tensor) -> np.ndarray:
    image = image_t.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0, 1)
    return image.permute(1, 2, 0).numpy()

def load_depth_gz(depth_path: Path) -> np.ndarray:
    """
    Load a gzipped float16 depth map.

    The depth sze H*W are stored in the first 2 data of the buffer, followed by the H*W pixels as float16.
    If `expected_hw` is given, this function reshapes to that size.
    """
    with gzip.open(depth_path, "rb") as f:
        depth = np.frombuffer(f.read(), dtype=np.float16)

    #expected h w are the 2 first values so we can just extract them from the depth array and then reshape the rest of the values to h w
    h, w = int(depth[0]), int(depth[1])
    depth_values = depth[2:] # remove the first 2 values which are the height and width
    expected_count = h * w
    if depth_values.size != expected_count:
        raise ValueError(
            f"Depth file {depth_path} has {depth_values.size} depth values, expected {expected_count} "
            f"for shape {(h, w)}."
        )

    return depth_values.reshape(h, w).astype(np.float32) #float32 because we want to convert the float16 depth values to float32 for better precision and compatibility with PyTorch tensors, which typically use float32 for floating-point data. This conversion allows us to work with the depth values more effectively in our dataset and model training.


def resize_and_crop_triplet(
    image: Image.Image,
    mask: Image.Image,
    depth: np.ndarray,
    size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[Image.Image, Image.Image, np.ndarray]:
    target_h, target_w = size
    w0, h0 = image.size  # PIL: (W, H)

    # Scale so both dims are >= target (so the crop fits)
    scale = max(target_h / h0, target_w / w0)
    new_h, new_w = int(round(h0 * scale)), int(round(w0 * scale))

    image = F.resize(image, [new_h, new_w], interpolation=InterpolationMode.BILINEAR)
    mask  = F.resize(mask,  [new_h, new_w], interpolation=InterpolationMode.NEAREST)

    depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
    depth_t = nnF.interpolate(depth_t, size=(new_h, new_w), mode="bilinear")
    depth = depth_t.squeeze(0).squeeze(0).numpy()

    top  = (new_h - target_h) // 2
    left = (new_w - target_w) // 2
    image = F.crop(image, top, left, target_h, target_w)
    mask  = F.crop(mask,  top, left, target_h, target_w)
    depth = depth[top:top + target_h, left:left + target_w]
    return image, mask, depth


def default_depth_valid_mask(  # no max_depth arg any more: the cap is a clip, not a mask
    depth: torch.Tensor,
    min_depth: float = MIN_DEPTH,
) -> torch.Tensor:
    """Return a boolean valid-pixel mask for depth.

    Far pixels (> MAX_DEPTH) are NOT invalidated any more: the depth target is
    clipped to MAX_DEPTH instead (see __getitem__), so the model learns
    "anything past 10 m = 10 m" rather than getting no gradient there.
    Only depth == 0 is dropped: it is SANPO's no-data sentinel (stereo failure),
    not a real measurement — ~70% of those pixels are sky, and keeping them
    valid was training the model to predict 0 m (= very close obstacle) on sky.
    """
    valid = torch.isfinite(depth)
    valid &= depth > min_depth  # strict: 0 = no-data sentinel, a real depth is always > 0
    return valid


def legacy_depth_valid_mask(
    depth: torch.Tensor,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    """Pre-2026-07-22 valid mask, kept verbatim for reproducing older runs.

    Differs from default_depth_valid_mask on two points, both deliberate at the
    time and both since judged wrong (see the depth notes in README.md):
      - `depth >= min_depth` is NON-strict, so the 0-metre no-data sentinel
        counts as a valid 0 m target;
      - `depth <= max_depth` masks everything past 10 m out of supervision
        instead of clipping it to a saturated target.
    Only reachable via SanpoDataset(depth_target="mask"); nothing selects it by
    default. Use it when a new run has to sit in the same regime as a run
    trained before that change (e.g. the week-15 unfreezing ablation).
    """
    valid = torch.isfinite(depth)
    valid &= depth >= min_depth
    valid &= depth <= max_depth
    return valid

def augment_triplet(image, seg, depth, size = IMAGE_SIZE):
    """
    Random horizontal flip + random scale crop, applied consistently to all three modalities.
    image: PIL Image, seg: PIL Image, depth: np.ndarray [H, W]
    Returns same types.
    """
    target_h, target_w = size

    # Random horizontal flip (50%)
    if _random.random() < 0.5:
        image = F.hflip(image)
        seg   = F.hflip(seg)
        depth = depth[:, ::-1].copy()

    # Random scale crop: zoom in between 80% and 100% of the image, then resize back
    scale = _random.uniform(0.8, 1.0)
    w, h  = image.size                        # PIL: (W, H)
    crop_w = int(w * scale)
    crop_h = int(h * scale)
    left   = _random.randint(0, w - crop_w)
    top    = _random.randint(0, h - crop_h)

    image = F.crop(image, top, left, crop_h, crop_w)
    seg   = F.crop(seg,   top, left, crop_h, crop_w)
    depth = depth[top:top+crop_h, left:left+crop_w]

    # Resize back to target size
    image = F.resize(image, [target_h, target_w], interpolation=InterpolationMode.BILINEAR)
    seg   = F.resize(seg,   [target_h, target_w], interpolation=InterpolationMode.NEAREST)
    depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)
    depth_t = nnF.interpolate(depth_t, size=(target_h, target_w), mode="bilinear")
    depth = depth_t.squeeze(0).squeeze(0).numpy()
    return image, seg, depth

class SanpoDataset(Dataset): # inherit from torch.utils.data.Dataset to create a custom dataset class for the SANPO dataset, which allows to easily load and preprocess the data for training and evaluation in PyTorch
    """
    SANPO dataset for RGB + semantic segmentation + dense depth.

    Current choices:
    - chest / left camera only
    - segmentation PNG: R channel contains semantic class ids
    - depth is stored as gzipped float16 and matches the RGB size

    Returns a dict with:
    - image: float tensor [3, H, W], normalized to [0,1] and with ImageNet stats
    - seg: long tensor [H, W]
    - depth: float tensor [1, H, W]
    - depth_valid: bool tensor [1, H, W]
    - id: frame stem
    """

    def __init__( #constructor (runs when we instancie) for the SanpoDataset class, which initializes the dataset by collecting samples from the specified session roots and setting up parameters for image processing and normalization. The constructor takes several arguments, including session_roots (which can be a string, Path, or list of strings/Paths), image_size (the desired size for resizing images), train (a boolean indicating whether the dataset is for training or evaluation), normalize_rgb (a boolean indicating whether to normalize RGB images using ImageNet statistics), and depth_min/depth_max (optional parameters for filtering valid depth values). The constructor also builds a label lookup table (LUT) for mapping raw semantic ids to custom classes and collects samples from the provided session roots.
        self,
        session_roots: str | Path | list[str | Path], #can b either a Path a string or a list of path or string fro scalability
        image_size: tuple[int, int] = IMAGE_SIZE,
        normalize_rgb: bool = True,
        augment: bool = False, # data augmentation
        taxonomy: str = DEFAULT_TAXONOMY,
        human_only: bool = False, # if True, only use samples with human annotations (exclude synthetic and machine-annotated real data)
        cameras: tuple[str,] = ("camera_chest",),  # ajoute "camera_head" pour les sessions ZED-M
        depth_target: str = "clip",  # "clip" = current policy; "mask" = pre-2026-07-22, see legacy_depth_valid_mask
    ) -> None:
        if isinstance(session_roots, (str, Path)): # if session_roots is a single string or Path, convert it to a list containing that single element for consistent processing later on. This allows the rest of the code to treat session_roots as a list regardless of whether the user provided a single path or multiple paths.
            session_roots = [session_roots]# convert to list if a single path is provided, so that we can iterate over it in the _collect_samples method without needing to check the type again.

        self.session_roots = [Path(p) for p in session_roots]# convert all session roots to Path objects for easier path manipulation and consistency throughout the code. This allows us to use Path methods for file handling later on when collecting samples and loading data.
        self.image_size = image_size
        self.normalize_rgb = normalize_rgb
        self.taxonomy = taxonomy
        if depth_target not in ("clip", "mask"):
            raise ValueError(f"depth_target must be 'clip' or 'mask', got {depth_target!r}")
        self.depth_target = depth_target
        self.class_names, self.palette, self.lut = get_taxonomy(taxonomy)
        self.num_classes = len(self.class_names)
        self.cameras = cameras
        self.samples = self._collect_samples(self.session_roots, cameras=cameras) # collect samples from the provided session roots using the _collect_samples method, which returns a list of dictionaries containing paths to RGB images, segmentation masks, depth maps, and unique identifiers for each sample. This list is stored in self.samples for later use when accessing individual samples in the dataset.
        self.augment = augment

        if human_only:
            n_before = len(self.samples)
            self.samples = [s for s in self.samples if s["is_human"]]
            print(f"  human_only=True: {n_before} → {len(self.samples)} samples")

        if not self.samples:
            raise ValueError("No aligned RGB / segmentation / depth triplets were found.")

    @staticmethod
    def _collect_samples(session_roots: list[Path],
                         cameras: tuple[str, ...] = ("camera_chest",)) -> list[dict]:
        samples = []
        for session_root in session_roots:
            for camera in cameras:                         # chest et/ou head
                left_root = session_root / camera / "left"
                rgb_dir = left_root / "video_frames"
                seg_dir = left_root / "segmentation_masks"
                depth_dir = left_root / "depth_maps"
                anno_type_path = left_root / "frame_segmentation_annotation_type.json"

                if not (rgb_dir.exists() and seg_dir.exists() and depth_dir.exists()):
                    continue   # cette caméra absente pour cette session → skip

                # Load human/machine flag. Missing file (e.g. synthetic) → treat all as "human"
                # since synth annotations are pixel-perfect ground truth.
                if anno_type_path.exists():
                    with open(anno_type_path) as f:
                        anno_type = json.load(f)
                else:
                    anno_type = None  # signals "no filtering applies, treat as clean"

                rgb_files = {p.stem: p for p in rgb_dir.glob("*.png")}
                seg_files = {p.stem: p for p in seg_dir.glob("*.png")}
                depth_files = {p.name[:-11]: p for p in depth_dir.glob("*.gz")}

                common_ids = sorted(set(rgb_files) & set(seg_files) & set(depth_files))
                for frame_id in common_ids:
                    if anno_type is None:
                        is_human = True  # synth: clean GT
                    else:
                        # PNG stems are zero-padded ("000000"); JSON keys aren't ("0").
                        # Strip leading zeros, but keep "0" itself.
                        frame_key = frame_id.lstrip("0") or "0"
                        is_human = anno_type.get(frame_key) == "HUMAN_ANNOTATED"

                    samples.append({
                        "id": f"{session_root.name}/{frame_id}",
                        "rgb": rgb_files[frame_id],
                        "seg": seg_files[frame_id],
                        "depth": depth_files[frame_id],
                        "is_human": is_human,
                    })
        return samples

    def __len__(self) -> int: # the __len__ method is a special method in Python that is used to define the behavior of the built-in len() function when called on an instance of the SanpoDataset class. In this case, it returns the number of samples collected in the dataset, which is determined by the length of the self.samples list. This allows users to easily get the number of samples in the dataset by calling len(dataset_instance).
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[idx]

        image = Image.open(sample["rgb"]).convert("RGB")
        seg_img = Image.open(sample["seg"])

        # Extract semantic ids from the R channel if the file is RGB.
        if seg_img.mode == "RGB":
            seg = np.array(seg_img, dtype=np.uint8)[..., 0]   # class id is in R
        else:
            seg = np.array(seg_img, dtype=np.uint8)   # already a grayscale mask

        # Remap raw SANPO classes -> 6 classes + ignore.
        seg = self.lut[seg]
        # Back to PIL so the mask goes through the exact same resize/crop as the RGB.
        seg = Image.fromarray(seg)

        # float32, not the float16 the .gz stores: nearest-neighbour depth resize
        # and the L1 loss both want the wider range.
        depth = load_depth_gz(sample["depth"])

        image, seg, depth = resize_and_crop_triplet(
            image=image,
            mask=seg,
            depth=depth,
            size=self.image_size,
        )

        if self.augment:
            image, seg, depth = augment_triplet(image, seg, depth, size=self.image_size)


        image = F.to_tensor(image)
        if self.normalize_rgb:
            image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        seg = torch.as_tensor(np.array(seg), dtype=torch.long)
        depth = torch.from_numpy(depth).unsqueeze(0).to(torch.float32)
        if self.depth_target == "clip":
            # Clip far depth to MAX_DEPTH: everything past 10 m becomes a 10 m target,
            # so those ~16% of pixels are supervised (saturated) instead of discarded.
            depth = depth.clamp(max=MAX_DEPTH)
            depth_valid = default_depth_valid_mask(depth)
        else:
            # "mask": pre-2026-07-22 policy — no clip, >10 m masked out, 0 m kept valid.
            depth_valid = legacy_depth_valid_mask(depth)

        # ----- Sanity checks -----
        H, W = self.image_size
        assert image.shape == (3, H, W), \
            f"image shape {image.shape} != expected (3, {H}, {W})"
        assert image.dtype == torch.float32, f"image dtype {image.dtype}"
        # Normalized image: most values should be in [-3, 3] , after ImageNet norm
        assert image.min() > -3 and image.max() < 3, \
            f"image range [{image.min():.2f}, {image.max():.2f}] suspicious — did normalize run?"

        assert seg.shape == (H, W), f"seg shape {seg.shape}"
        assert seg.dtype == torch.long, f"seg dtype {seg.dtype} — CE loss requires long" # long is an integer type in PyTorch that can represent a wider range of integer values than the default int type
        unique = torch.unique(seg) # check that the unique values in the segmentation mask are either valid class labels (0 to 5) or the ignore index (255)
        assert ((unique < self.num_classes) | (unique == 255)).all(), \
            f"seg has invalid labels: {unique.tolist()}"

        assert depth.shape == (1, H, W), f"depth shape {depth.shape}"
        assert depth.dtype == torch.float32, f"depth dtype {depth.dtype}"
        # correct: valid pixels must be finite, but non-valid pixels can be anything):
        assert torch.isfinite(depth[depth_valid]).all(), \
            "depth has non-finite values at positions marked valid"

        assert depth_valid.shape == (1, H, W)
        assert depth_valid.dtype == torch.bool

        return {
            "image": image,
            "seg": seg,
            "depth": depth,
            "depth_valid": depth_valid,
            "id": sample["id"],
        }


def _lut_mapillary_v2_to_4safety(ignore_index=IGNORE_INDEX, taxonomy="4safety_xwalk_v2"):
    """256-entry LUT mapping Mapillary Vistas v2.0 class ids -> 4safety_xwalk_{v2,v3} classes.

    Identical for both taxonomies except nature--sky (Mapillary v2.0 raw id 61):
    NOT_SAFE under 4safety_xwalk_v2, OBSTACLE under 4safety_xwalk_v3 — matching
    the same sky reassignment made to SANPO raw id 27 in _lut_4_safety_crosswalk_v3,
    so mixed SANPO+Mapillary training has consistent sky semantics."""
    if taxonomy not in ("4safety_xwalk_v2", "4safety_xwalk_v3"):
        raise ValueError(f"No Mapillary remap defined for taxonomy {taxonomy!r}")
    SAFE, NOT_SAFE, OBSTACLE, CROSSWALK = 0, 1, 2, 3
    lut = np.full(256, ignore_index, dtype=np.uint8)

    for tid in [19, 24]:                        # safe_to_walk
        lut[tid] = SAFE

    not_safe_ids = [4, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25,   # not_safe_to_walk
                     35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                     46, 47, 48, 49, 50, 51, 52, 53, 54,
                     55, 57, 58,
                     60, 61, 62, 63, 65]
    obstacle_ids = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12,       # obstacle
                     26, 27, 28, 29, 30, 31, 32, 33, 34,
                     59, 64,
                     66, 67, 68, 70, 71, 72, 73, 75, 76,
                     78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
                     89, 90, 91, 92, 93, 94, 95,
                     96, 97, 98, 99, 100, 101, 102, 103,
                     104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116]

    if taxonomy == "4safety_xwalk_v3":
        not_safe_ids.remove(61)                 # nature--sky
        obstacle_ids.append(61)

    for tid in not_safe_ids:
        lut[tid] = NOT_SAFE
    for tid in obstacle_ids:
        lut[tid] = OBSTACLE

    for tid in [14, 45, 56]:                     # crosswalk
        lut[tid] = CROSSWALK

    # ignore (default from np.full): 69, 74, 77, 117, 118, 119, 120, 121, 122, 123
    return lut


class MapillaryDataset(Dataset):
    """
    Mapillary Vistas v2.0 dataset for RGB + semantic segmentation (no depth).

    Remaps raw Mapillary v2.0 class ids to the given 4safety_xwalk_{v2,v3}
    taxonomy via _lut_mapillary_v2_to_4safety. Depth and depth_valid are dummy
    zeros/False so this dataset can be mixed with SanpoDataset in the same
    training loop without any changes to the masked depth loss.

    Returns a dict with:
    - image: float tensor [3, H, W], normalized to [0,1] and with ImageNet stats
    - seg: long tensor [H, W]
    - depth: float tensor [1, H, W], all zeros
    - depth_valid: bool tensor [1, H, W], all False
    - id: frame stem
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "training",
        image_size: tuple[int, int] = IMAGE_SIZE,
        normalize_rgb: bool = True,
        augment: bool = False,
        taxonomy: str = "4safety_xwalk_v2",
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.normalize_rgb = normalize_rgb
        self.augment = augment
        self.taxonomy = taxonomy

        self.images_dir = self.root / split / "images"
        self.labels_dir = self.root / split / "v2.0" / "labels"

        self.samples = self._collect_samples(self.images_dir, self.labels_dir)

        if not self.samples:
            raise ValueError("No aligned Mapillary RGB / segmentation pairs were found.")

        self.lut = _lut_mapillary_v2_to_4safety(taxonomy=taxonomy)
        self.num_classes = 4

    @staticmethod
    def _collect_samples(images_dir: Path, labels_dir: Path) -> list[dict]:
        samples = []
        for rgb_path in sorted(images_dir.glob("*.jpg")):
            stem = rgb_path.stem
            seg_path = labels_dir / f"{stem}.png"
            if not seg_path.exists():
                continue
            samples.append({
                "id": stem,
                "rgb": rgb_path,
                "seg": seg_path,
            })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[idx]

        image = Image.open(sample["rgb"]).convert("RGB")
        seg_img = Image.open(sample["seg"])
        seg = np.array(seg_img, dtype=np.uint8)

        # Remap raw Mapillary v2.0 classes -> 4safety_xwalk_v2 classes.
        seg = self.lut[seg]
        seg = Image.fromarray(seg)

        w0, h0 = image.size  # PIL: (W, H)
        dummy_depth = np.zeros((h0, w0), dtype=np.float32)

        image, seg, dummy_depth = resize_and_crop_triplet(
            image=image,
            mask=seg,
            depth=dummy_depth,
            size=self.image_size,
        )

        if self.augment:
            image, seg, dummy_depth = augment_triplet(image, seg, dummy_depth, size=self.image_size)

        image = F.to_tensor(image)
        if self.normalize_rgb:
            image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        seg = torch.as_tensor(np.array(seg), dtype=torch.long)

        H, W = self.image_size
        depth = torch.zeros(1, H, W, dtype=torch.float32)
        depth_valid = torch.zeros(1, H, W, dtype=torch.bool)

        # ----- Sanity checks -----
        assert image.shape == (3, H, W), \
            f"image shape {image.shape} != expected (3, {H}, {W})"
        assert image.dtype == torch.float32, f"image dtype {image.dtype}"
        assert image.min() > -3 and image.max() < 3, \
            f"image range [{image.min():.2f}, {image.max():.2f}] suspicious — did normalize run?"

        assert seg.shape == (H, W), f"seg shape {seg.shape}"
        assert seg.dtype == torch.long, f"seg dtype {seg.dtype} — CE loss requires long"
        unique = torch.unique(seg)
        assert ((unique < self.num_classes) | (unique == 255)).all(), \
            f"seg has invalid labels: {unique.tolist()}"

        assert depth.shape == (1, H, W), f"depth shape {depth.shape}"
        assert depth.dtype == torch.float32, f"depth dtype {depth.dtype}"

        assert depth_valid.shape == (1, H, W)
        assert depth_valid.dtype == torch.bool

        return {
            "image": image,
            "seg": seg,
            "depth": depth,
            "depth_valid": depth_valid,
            "id": sample["id"],
        }


class NYUv2DepthDataset(Dataset):
    """
    NYUv2 (labeled) as a DEPTH-ONLY auxiliary dataset — the exact mirror of
    MapillaryDataset. Where Mapillary gives real seg + dummy depth (all-False
    depth_valid) so the depth loss ignores it, this gives real metric depth +
    dummy seg (all IGNORE_INDEX) so the seg loss ignores it and only the depth
    head learns. It can be ConcatDataset-mixed with SanpoDataset unchanged.

    Purpose: fill SANPO's near-empty sub-1 m depth supervision (chest cam has
    ~0.38% of pixels below 1 m; NYUv2 has ~4.6%). NYUv2 is Kinect v1 metric
    depth in meters, in-painted (dense, no zero holes), range ~0.7-10 m — so it
    covers the 0.5-1 m gap but NOT below ~0.5 m (Kinect's near floor).

    Reads per-frame files produced by the one-time extraction of
    nyu_depth_v2_labeled.mat: `<root>/rgb/<stem>.png` + `<root>/depth/<stem>.npy`
    (both [H0, W0]; depth float32 metres). Reading pre-extracted files rather
    than the 2.8 GB HDF5 avoids h5py-across-DataLoader-workers issues and matches
    the file-per-sample pattern of SanpoDataset / MapillaryDataset.

    Depth is clipped to MAX_DEPTH and masked with default_depth_valid_mask
    exactly like SanpoDataset. Seg is a dummy tensor filled with IGNORE_INDEX.

    Returns a dict with:
    - image: float tensor [3, H, W], normalized to [0,1] and with ImageNet stats
    - seg: long tensor [H, W], all IGNORE_INDEX (255)
    - depth: float tensor [1, H, W], metric metres, clipped to MAX_DEPTH
    - depth_valid: bool tensor [1, H, W]
    - id: frame stem
    """

    def __init__(
        self,
        root: str | Path,
        image_size: tuple[int, int] = IMAGE_SIZE,
        normalize_rgb: bool = True,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.normalize_rgb = normalize_rgb
        self.augment = augment

        self.rgb_dir = self.root / "rgb"
        self.depth_dir = self.root / "depth"

        self.samples = self._collect_samples(self.rgb_dir, self.depth_dir)

        if not self.samples:
            raise ValueError(
                f"No aligned NYUv2 RGB / depth pairs were found under {self.root}. "
                "Did the nyu_depth_v2_labeled.mat extraction run?")

    @staticmethod
    def _collect_samples(rgb_dir: Path, depth_dir: Path) -> list[dict]:
        samples = []
        for rgb_path in sorted(rgb_dir.glob("*.png")):
            stem = rgb_path.stem
            depth_path = depth_dir / f"{stem}.npy"
            if not depth_path.exists():
                continue
            samples.append({
                "id": stem,
                "rgb": rgb_path,
                "depth": depth_path,
            })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[idx]

        image = Image.open(sample["rgb"]).convert("RGB")
        depth = np.load(sample["depth"]).astype(np.float32)  # [H0, W0] metres

        w0, h0 = image.size  # PIL: (W, H)
        # Dummy seg: all IGNORE_INDEX so lovasz_softmax / CE skip every NYU pixel.
        dummy_seg = Image.fromarray(np.full((h0, w0), IGNORE_INDEX, dtype=np.uint8))

        image, seg, depth = resize_and_crop_triplet(
            image=image,
            mask=dummy_seg,
            depth=depth,
            size=self.image_size,
        )

        if self.augment:
            image, seg, depth = augment_triplet(image, seg, depth, size=self.image_size)

        image = F.to_tensor(image)
        if self.normalize_rgb:
            image = F.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        seg = torch.as_tensor(np.array(seg), dtype=torch.long)
        depth = torch.from_numpy(depth).unsqueeze(0).to(torch.float32)
        # Same clip + valid-mask policy as SanpoDataset (see MAX_DEPTH docstring).
        depth = depth.clamp(max=MAX_DEPTH)
        depth_valid = default_depth_valid_mask(depth)

        # ----- Sanity checks (mirror SanpoDataset) -----
        H, W = self.image_size
        assert image.shape == (3, H, W), \
            f"image shape {image.shape} != expected (3, {H}, {W})"
        assert image.dtype == torch.float32, f"image dtype {image.dtype}"
        assert image.min() > -3 and image.max() < 3, \
            f"image range [{image.min():.2f}, {image.max():.2f}] suspicious — did normalize run?"

        assert seg.shape == (H, W), f"seg shape {seg.shape}"
        assert seg.dtype == torch.long, f"seg dtype {seg.dtype} — CE loss requires long"
        # NYU seg is dummy: every pixel must be the ignore index.
        assert (torch.unique(seg) == IGNORE_INDEX).all(), \
            f"NYU dummy seg has non-ignore labels: {torch.unique(seg).tolist()}"

        assert depth.shape == (1, H, W), f"depth shape {depth.shape}"
        assert depth.dtype == torch.float32, f"depth dtype {depth.dtype}"
        assert torch.isfinite(depth[depth_valid]).all(), \
            "depth has non-finite values at positions marked valid"

        assert depth_valid.shape == (1, H, W)
        assert depth_valid.dtype == torch.bool

        return {
            "image": image,
            "seg": seg,
            "depth": depth,
            "depth_valid": depth_valid,
            "id": sample["id"],
        }
