"""Segmentation and depth metrics that accumulate across batches, so the result
does not depend on batch size.
"""
import numpy as np
import torch


class IoUMeter:
    """Per-class IoU and mean IoU, accumulated in a confusion matrix.

    Pixels whose TARGET is ignore_index are dropped. Note this filters the
    target only: a model that can predict the ignore value itself (some external
    baselines do) must have those predictions masked out before update().
    """
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """pred, target: [B, H, W] long tensors of class indices."""
        pred = pred.flatten().cpu().numpy()
        target = target.flatten().cpu().numpy()

        mask = target != self.ignore_index
        pred = pred[mask]
        target = target[mask]

        # Flatten each (true, pred) pair to one integer so a single bincount
        # counts the whole matrix: index = true * num_classes + pred.
        idx = target * self.num_classes + pred
        bincount = np.bincount(idx, minlength=self.num_classes ** 2)
        self.confusion += bincount.reshape(self.num_classes, self.num_classes)

    def compute(self):
        # Per-class IoU from the confusion matrix
        tp = np.diag(self.confusion)
        fp = self.confusion.sum(axis=0) - tp
        fn = self.confusion.sum(axis=1) - tp
        denom = tp + fp + fn
        # A class absent from BOTH prediction and target has denom == 0. Score it
        # NaN and drop it from the mean rather than counting it as a zero.
        iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
        miou = np.nanmean(iou)

        assert 0.0 <= np.nanmin(iou) <= np.nanmax(iou) <= 1.0 or np.isnan(miou), \
            f"IoU out of [0,1]: {iou}"

        return iou, miou


class DepthMeter:
    """Accumulate depth metrics across validation batches."""

    def __init__(self):
        self.abs_rel_sum = 0.0   # sum of |pred - gt| / gt across valid pixels
        self.delta_sum = 0.0     # count of pixels where max(pred/gt, gt/pred) < 1.25
        self.n_valid = 0         # total count of valid pixels

    def update(self, pred, target, valid):
        """pred, target: [B, 1, H, W] float. valid: [B, 1, H, W] bool."""
        pred = pred[valid]
        target = target[valid]

        # Both metrics divide by the target, so a zero target would blow up.
        positive = target > 0
        pred = pred[positive]
        target = target[positive]

        if pred.numel() == 0:
            return

        abs_rel = ((pred - target).abs() / target).sum().item()

        # delta<1.25: the share of pixels within a 25% ratio of the truth, in
        # either direction — hence the max of the two ratios.
        ratio = torch.max(pred / target, target / pred)
        delta = (ratio < 1.25).sum().item()

        self.abs_rel_sum += abs_rel
        self.delta_sum += delta
        self.n_valid += pred.numel()

    def compute(self):
        if self.n_valid == 0:
            return float("nan"), float("nan")

        abs_rel = self.abs_rel_sum / self.n_valid
        delta_1 = self.delta_sum / self.n_valid

        assert 0.0 <= delta_1 <= 1.0, f"delta_1 = {delta_1}, should be in [0,1]"
        assert abs_rel >= 0, f"abs_rel = {abs_rel}, should be >= 0"

        # Means over every valid pixel seen since construction.
        return abs_rel, delta_1
