"""Exports a checkpoint to ONNX opset 15, reading the head types and FPN width
back off the checkpoint. Exports the EMA weights, which are the ones validation
scored.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse the EXACT head definitions + paths from the training code so there is
# zero risk of an architecture mismatch. (Importing models.train is safe: main() is
# guarded by __main__, so nothing runs on import.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.train import (FPNSegHead, Conv1x1SegHead, FPNDepthHead,
                               REPO_DIR, WEIGHTS_PATH, PROJECT_ROOT)
from dataset.dataloader import IMAGE_SIZE  # (480, 480)


def strip_ema(state_dict):
    """Turn an AveragedModel state_dict back into a plain module one.

    AveragedModel wraps the real module, so every key is prefixed 'module.' and
    there is an extra 'n_averaged' counter buffer to drop.
    """
    out = {}
    for k, v in state_dict.items():
        if k == "n_averaged":
            continue
        out[k.replace("module.", "", 1)] = v
    return out


def build_backbone(device):
    """Load DINOv3 ConvNeXt-Tiny exactly as models/train.py does.

    Including the sys.path dance, so `dinov3` resolves to the inner package of
    the vendored repo and not to the repo directory itself.
    """
    orig_path = list(sys.path)
    sys.path = [p for p in sys.path
                if Path(p).resolve() != PROJECT_ROOT]
    sys.path.insert(0, REPO_DIR)
    for mod in list(sys.modules):
        if mod == "dinov3" or mod.startswith("dinov3."):
            del sys.modules[mod]
    try:
        backbone = torch.hub.load(
            REPO_DIR, "dinov3_convnext_tiny",
            source="local", weights=WEIGHTS_PATH,
        ).to(device)
    finally:
        sys.path = orig_path
    return backbone


def infer_fpn_dim(state_dict):
    """Infer the FPN width from a saved state_dict by reading the first lateral."""
    for k, v in state_dict.items():
        if "laterals.0.weight" in k:
            return int(v.shape[0])
    raise KeyError("could not infer FPN width: no laterals.0.weight key found")


def build_seg_head(ckpt, device, num_classes, seg_head=None):
    """Auto-detect FPN-vs-conv1x1 seg head and, for FPN, its width."""
    state = ckpt.get("ema_head_state", ckpt.get("head_state"))
    is_fpn = any("laterals" in k for k in state)
    if seg_head == "conv1x1" and not is_fpn:
        return Conv1x1SegHead(in_channels=768, num_classes=num_classes).to(device)
    if seg_head == "fpn" or is_fpn:
        return FPNSegHead(
            in_channels=(96, 192, 384, 768),
            out_channels=infer_fpn_dim(state),
            num_classes=num_classes,
        ).to(device)
    return Conv1x1SegHead(in_channels=768, num_classes=num_classes).to(device)


def build_depth_head(ckpt, device):
    """Auto-detect FPN (120x120, train.py's FPNDepthHead) vs the legacy
    plain 1x1-conv-on-stage-3 depth head from the checkpoint's key names,
    mirroring eval_sanpo_chest.py's existing seg-head auto-detection."""
    state = ckpt.get("ema_depth_head_state", ckpt.get("depth_head_state"))
    if any("laterals" in k for k in state):
        return FPNDepthHead(
            in_channels=(96, 192, 384, 768),
            out_channels=infer_fpn_dim(state),
        ).to(device)
    return nn.Conv2d(768, 1, kernel_size=1).to(device)


class ExportModel(nn.Module):
    """Wraps backbone + both heads into a single forward that mirrors the
    validation forward pass in train.py, and upsamples to the input size."""
    def __init__(self, backbone, seg_head, depth_head, out_size):
        super().__init__()
        self.backbone = backbone
        self.seg_head = seg_head
        self.depth_head = depth_head
        self.out_size = out_size  # (H, W)

    def forward(self, x):
        # Same call as training/validation: 4 intermediate stages, normed, reshaped to BCHW.
        feats = self.backbone.get_intermediate_layers(
            x, n=[0, 1, 2, 3], reshape=True, return_class_token=False, norm=True)
        seg = self.seg_head(feats)
        seg = F.interpolate(seg, size=self.out_size, mode="bilinear", align_corners=False)
        # FPNDepthHead fuses all 4 stages -> needs the full feats list; the legacy
        # plain nn.Conv2d depth head still takes feats[3] only. Duck-type on `laterals`.
        depth = self.depth_head(feats) if hasattr(self.depth_head, "laterals") else self.depth_head(feats[3])
        depth = F.interpolate(depth, size=self.out_size, mode="bilinear", align_corners=False)
        return seg, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="Checkpoint to export, e.g. checkpoints/MobilioNet-D/best_combined.pt")
    ap.add_argument("--out", required=True,
                    help="Output .onnx path")
    ap.add_argument("--num-classes", type=int, default=4,
                    help="Must match the checkpoint's taxonomy: 4 for 4safety_xwalk_v3 "
                         "(MobilioNet-D), 3 for 3safety (MobilioNet-B)")
    ap.add_argument("--seg-head", default="fpn", choices=["fpn", "conv1x1"])
    ap.add_argument("--opset", type=int, default=17,
                    help="Lower it if Sentis rejects an op; the shipped models use 15")
    args = ap.parse_args()

    device = "cpu"  # CPU export is deterministic and avoids GPU contention
    H, W = IMAGE_SIZE

    # --- Build modules ---
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    backbone = build_backbone(device)
    seg_head = build_seg_head(ckpt, device, num_classes=args.num_classes, seg_head=args.seg_head)
    depth_head = build_depth_head(ckpt, device)

    # --- EMA weights: what validation scored, so what the metrics describe ---
    backbone.load_state_dict(strip_ema(ckpt["ema_backbone_state"]))
    seg_head.load_state_dict(strip_ema(ckpt["ema_head_state"]))
    depth_head.load_state_dict(strip_ema(ckpt["ema_depth_head_state"]))
    print(f"Loaded EMA weights from {args.ckpt} (step {ckpt.get('step')}, "
          f"best_miou {ckpt.get('best_miou')})")

    model = ExportModel(backbone, seg_head, depth_head, out_size=(H, W)).to(device)
    model.eval()

    # --- Export ---
    dummy = torch.randn(1, 3, H, W, device=device)
    with torch.no_grad():
        seg_ref, depth_ref = model(dummy)
    print(f"PyTorch output shapes  seg={tuple(seg_ref.shape)}  depth={tuple(depth_ref.shape)}")

    torch.onnx.export(
        model, dummy, args.out,
        input_names=["image"],
        output_names=["seg", "depth"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,   # fully static: batch=1, 480x480
        dynamo=False,        # use legacy TorchScript exporter (no onnxscript, Sentis-friendly)

    )
    print(f"Exported -> {args.out}")

    # --- Smoke test: the graph is valid and matches PyTorch numerically ---
    try:
        import onnx
        onnx.checker.check_model(onnx.load(args.out))
        print("onnx.checker: OK")
    except Exception as e:
        print(f"onnx.checker FAILED: {e}")

    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        outs = sess.run(None, {"image": dummy.numpy()})
        print(f"onnxruntime output shapes  seg={outs[0].shape}  depth={outs[1].shape}")
        # Parity check. Anything above ~1e-3 means the export changed the model.
        d_seg = np.abs(outs[0] - seg_ref.numpy()).max()
        d_depth = np.abs(outs[1] - depth_ref.numpy()).max()
        print(f"max|PyTorch-ONNX|  seg={d_seg:.2e}  depth={d_depth:.2e}  "
              f"(want < ~1e-3)")
    except ImportError:
        print("onnxruntime not installed — skipping the smoke test")
    except Exception as e:
        print(f"onnxruntime run FAILED: {e}")


if __name__ == "__main__":
    main()
