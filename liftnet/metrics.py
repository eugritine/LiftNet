"""Per-image segmentation metrics at the annotation resolution."""

import cv2
import numpy as np


def boundary(mask):
    binary = mask.astype(np.uint8)
    eroded = cv2.erode(binary, np.ones((3, 3), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return binary - eroded


class Annotation:
    """Native lesion components and boundary tolerance shared across runs."""

    def __init__(self, mask, value, domain):
        if mask.ndim != 2 or (domain == "dad" and value != 170):
            raise ValueError("Invalid annotation or lesion class")
        self.target = mask == value
        self.healthy = mask == 255 if domain == "dad" else None
        self.positive = int(self.target.sum())
        if not self.positive:
            raise ValueError("Expected a lesion-positive validation image")
        count, components, stats, _ = cv2.connectedComponentsWithStats(
            self.target.astype(np.uint8), connectivity=8)
        self.labels = components[self.target]
        areas = stats[1:count, cv2.CC_STAT_AREA].astype(np.int64)
        length = max(mask.shape)
        self.small = areas * 512**2 < 64 * length**2
        self.areas = areas[self.small]
        radius = max(1, round(2 * length / 512))
        y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        self.disk = (x*x + y*y <= radius**2).astype(np.uint8)
        self.edge = boundary(self.target)
        self.near = cv2.dilate(self.edge, self.disk)

    def score(self, pred):
        if pred.shape != self.target.shape:
            raise ValueError("Mask dimensions do not match the annotation")
        pred = pred.astype(bool, copy=False)
        overlap = pred[self.target]
        hits = np.bincount(self.labels[overlap], minlength=len(self.small) + 1)[1:]
        found = int(np.count_nonzero(2 * hits[self.small] >= self.areas))
        tp = int(overlap.sum())
        total = self.positive + int(pred.sum())
        edge = boundary(pred)
        a = int(np.count_nonzero(edge & self.near))
        b = int(np.count_nonzero(self.edge & cv2.dilate(edge, self.disk)))
        denom = a * int(self.edge.sum()) + b * int(edge.sum())
        healthy = None
        if self.healthy is not None and self.healthy.any():
            healthy = float(pred[self.healthy].mean())
        return {
            "dice": 2 * tp / total,
            "iou": tp / (total - tp),
            "bf1": 2 * a * b / denom if denom else 0.0,
            "recall": tp / self.positive,
            "small_recall": found / len(self.areas) if len(self.areas) else None,
            "healthy": healthy,
        }
