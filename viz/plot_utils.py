"""Writes the qualitative panel and the training curves that models/train.py
dumps at every validation, using the EMA weights.
"""
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset.dataloader import get_taxonomy


# Repeated here rather than imported so this module stays usable standalone.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def _build_cmap(taxonomy: str):
    """Build colormap, label list, and num_classes for a given taxonomy.
    Appends black at the end for the ignore index."""
    class_names, palette, _ = get_taxonomy(taxonomy)
    colors = np.vstack([palette / 255.0, [[0, 0, 0]]])  # append black for ignore
    return ListedColormap(colors), class_names + ["ignore"], len(class_names)


def make_seg_legend(ax, cmap, seg_labels):
    """Add a legend mapping colors to class names."""
    colors = cmap.colors  # ListedColormap stores its colors as a list/array
    patches = [
        mpatches.Patch(color=colors[i], label=seg_labels[i])
        for i in range(len(seg_labels))
    ]
    ax.legend(handles=patches, bbox_to_anchor=(1.05, 1),
              loc="upper left", fontsize=9)


def unnormalize_image(img_tensor):
    """Convert normalized [3,H,W] tensor → [H,W,3] numpy in [0,1]."""
    img = img_tensor.cpu().permute(1, 2, 0).numpy()
    return np.clip(img * IMAGENET_STD + IMAGENET_MEAN, 0, 1)


def save_qualitative(
    viz_samples, backbone, head, depth_head, device,
    run_dir, epoch, run_name, taxonomy, labels=None,
):
    """One row per sample: RGB | GT seg | pred seg | GT depth | pred depth.

    `epoch` is really the training STEP — models/train.py passes step here, and
    the filename and title follow suit.
    """
    cmap, seg_labels, num_classes = _build_cmap(taxonomy)

    head.eval()
    depth_head.eval()
    n = len(viz_samples)
    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n))
    if n == 1:
        axes = axes[None, :]

    with torch.no_grad():
        for i, sample in enumerate(viz_samples):

            img = sample["image"].unsqueeze(0).to(device)
            seg_gt = sample["seg"]
            depth_gt = sample["depth"][0]
            depth_valid = sample["depth_valid"][0]

            feats = backbone.get_intermediate_layers(
                img, n=[0, 1, 2, 3], reshape=True,
                return_class_token=False, norm=True,
            )

            seg_logits = F.interpolate(head(feats), size=seg_gt.shape,
                                       mode="bilinear", align_corners=False)
            seg_pred = seg_logits.argmax(dim=1).squeeze(0).cpu()

            # FPNDepthHead fuses all four stages, so it takes the whole feats
            # list; the legacy 1x1-conv depth head takes feats[3] only.
            # Duck-type on the FPN head's `laterals` attribute — the same test
            # models/train.py and the eval scripts use.
            depth_pred = depth_head(feats) if hasattr(depth_head, "laterals") else depth_head(feats[3])
            depth_pred = F.interpolate(depth_pred, size=seg_gt.shape,
                                       mode="bilinear", align_corners=False)
            depth_pred = depth_pred.squeeze(0).squeeze(0).cpu()

            axes[i, 0].imshow(unnormalize_image(sample["image"]))
            label = f" [{labels[i]}]" if labels is not None else ""
            axes[i, 0].set_title(f"RGB{label}"); axes[i, 0].axis("off")

            gt_plot = seg_gt.clone()
            gt_plot[gt_plot == 255] = num_classes   # ignore -> the black slot appended by _build_cmap
            axes[i, 1].imshow(gt_plot, cmap=cmap, vmin=0, vmax=num_classes)
            axes[i, 1].set_title("GT seg"); axes[i, 1].axis("off")

            axes[i, 2].imshow(seg_pred, cmap=cmap, vmin=0, vmax=num_classes)
            axes[i, 2].set_title("Pred seg"); axes[i, 2].axis("off")

            gt_depth_disp = depth_gt.clone()
            gt_depth_disp[~depth_valid] = float("nan")
            im_gt = axes[i, 3].imshow(gt_depth_disp, cmap="viridis", vmin=0, vmax=10)
            axes[i, 3].set_title("GT depth (m)"); axes[i, 3].axis("off")
            if i == 0:
                plt.colorbar(im_gt, ax=axes[i, 3], fraction=0.046, pad=0.04, label="meters")

            im_pred = axes[i, 4].imshow(depth_pred, cmap="viridis", vmin=0, vmax=10)
            axes[i, 4].set_title("Pred depth (m)"); axes[i, 4].axis("off")
            if i == 0:
                plt.colorbar(im_pred, ax=axes[i, 4], fraction=0.046, pad=0.04, label="meters")


            if i == 0:   # top row only, otherwise the legend repeats n times
                make_seg_legend(axes[i, 2], cmap, seg_labels)

    plt.suptitle(f"Epoch {epoch} | {run_name}", fontsize=14)
    plt.tight_layout()
    out_dir = run_dir / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f"epoch_{epoch:03d}.png", dpi=100)
    plt.close()

    # Restore train mode: this function flipped it to eval, so it puts it back
    # rather than relying on the caller to do so.
    head.train()
    depth_head.train()


def save_curves(history, run_dir, run_name):
    """Save training curves from history dict (step-based)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    train_steps = history["train_step"]
    val_steps   = history["val_step"]

    # Top row: losses (train + val on same plot)
    axes[0, 0].plot(train_steps, history["train_mtl"],   "o-", label="train")
    axes[0, 0].plot(val_steps,   history["val_mtl"],     "s-", label="val")
    axes[0, 0].set_title("MTL loss"); axes[0, 0].legend()

    axes[0, 1].plot(train_steps, history["train_seg"],   "o-", label="train")
    axes[0, 1].plot(val_steps,   history["val_seg"],     "s-", label="val")
    axes[0, 1].set_title("Seg loss"); axes[0, 1].legend()

    axes[0, 2].plot(train_steps, history["train_depth"], "o-", label="train")
    axes[0, 2].plot(val_steps,   history["val_depth"],   "s-", label="val")
    axes[0, 2].set_title("Depth loss"); axes[0, 2].legend()

    # Bottom row: val metrics
    axes[1, 0].plot(val_steps, history["val_mIoU"], "s-", color="tab:blue", label="SANPO val")
    if history.get("val_map_mIoU"):
        axes[1, 0].plot(history["val_map_step"], history["val_map_mIoU"],
                         "s-", color="tab:orange", label="Mapillary val")
        axes[1, 0].legend()
    if history.get("val_mIoU_native"):
        # --remap-to run: val_mIoU is the post-hoc-merged (selection) metric,
        # this is the model's own fine-grained taxonomy.
        axes[1, 0].plot(val_steps, history["val_mIoU_native"],
                         "s--", color="tab:green", label="native taxonomy")
        axes[1, 0].legend()
    axes[1, 0].set_title("Val mIoU (↑ better)")
    axes[1, 1].plot(val_steps, history["val_abs_rel"], "s-")
    axes[1, 1].set_title("Val AbsRel (↓ better)")
    axes[1, 2].plot(val_steps, history["val_delta_1"], "s-")
    axes[1, 2].set_title("Val δ<1.25 (↑ better)")

    for ax in axes.flat:
        ax.set_xlabel("Step"); ax.grid(True)

    plt.suptitle(run_name, fontsize=14)
    plt.tight_layout()
    plt.savefig(run_dir / "curves.png", dpi=100)
    plt.close()
