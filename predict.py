"""Run LiftNet on one RGB image or a validation split."""

import argparse
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from liftnet import build
from liftnet.optimization import TrainingConfig
from train import batch, sha256


def inputs(data, rows):
    for row in rows:
        path = Path(row["image"])
        if row["split"] != "val" or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid validation entry: {path}")
        source = data / "raw" / path
        if sha256(source) != row["sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
        yield source


def encode(paths, size, device):
    pixels = np.zeros((len(paths), size, size, 3), dtype=np.uint8)
    padding = np.full((len(paths), size, size), 255, dtype=np.uint8)
    shapes, boxes = [], []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            shapes.append(image.size)
            w, h = (max(1, round(k * size / max(image.size))) for k in image.size)
            x, y = (size - w) // 2, (size - h) // 2
            boxes.append((x, y, w, h))
            pixels[i, y:y+h, x:x+w] = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            padding[i, y:y+h, x:x+w] = 0
    images = torch.as_tensor(pixels, device=device)
    labels = torch.as_tensor(padding, device=device)
    normalized, _, _ = batch((images, labels, boxes), slice(None))
    return normalized, boxes, shapes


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
        return dict(dice=2*tp/total, iou=tp/(total-tp), bf1=2*a*b/denom if denom else 0.,
                    recall=tp/self.positive, small_recall=found/len(self.areas) if len(self.areas) else None,
                    healthy=healthy)


def annotation(row, data, labels):
    if labels:
        name = f"{int(row['id'].split('_')[-1])}_label.png"
        member = name if name in labels.namelist() else f"Labeled Images/{name}"
        with Image.open(BytesIO(labels.read(member))) as image:
            return Annotation(np.array(image.getchannel(0)), row["value"], "dad")
    with Image.open(data / "raw" / row["mask"]) as image:
        return Annotation(np.array(image), row["value"], "plant")


def restore(probability, box, size):
    x, y, w, h = box
    native = cv2.resize(probability[y:y+h, x:x+w], size, interpolation=cv2.INTER_LINEAR)
    return native >= TrainingConfig.threshold


def summary(label, records):
    parts = []
    for key in records[0]:
        values = [row[key] for row in records if row[key] is not None]
        if values:
            parts.append(f"{key}={fmean(values):.4%}")
    print(label, *parts, flush=True)


@torch.no_grad()
def predict(weights, paths, device):
    model = build()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"], strict=True)
    model.to(device).eval()
    step = TrainingConfig.microbatch if device == "cuda" else 1
    predictions = []
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        for start in range(0, len(paths), step):
            x, boxes, sizes = encode(paths[start:start + step], TrainingConfig.image_size, device)
            p = model(x).float().sigmoid().cpu().numpy()
            if not np.isfinite(p).all():
                raise FloatingPointError("Non-finite prediction")
            predictions.extend(zip(p, boxes, sizes))
    return predictions


def validate(args):
    rows = json.loads((args.data / "val.json").read_text(encoding="utf-8"))
    if bool(args.labels) != (rows[0]["value"] == 170):
        raise ValueError("DADLPTL uses --labels with the original Labeled Images.zip")
    paths = list(inputs(args.data, rows))
    runs = [predict(weights, paths, args.device) for weights in args.weights]
    scores = [[] for _ in runs]
    with ZipFile(args.labels) if args.labels else nullcontext() as labels:
        for i, row in enumerate(rows):
            mask = annotation(row, args.data, labels)
            size = mask.target.shape[::-1]
            for run, records in zip(runs, scores):
                p, box, _ = run[i]
                records.append(mask.score(restore(p, box, size)))
    for weights, records in zip(args.weights, scores):
        summary(weights.name, records)
    if len(scores) > 1:
        summary("Mean", [record for run in scores for record in run])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, nargs="+", help="LiftNet checkpoints")
    parser.add_argument("--output", type=Path, default=Path("runs/prediction"), help="Directory for mask.png")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Single RGB image")
    source.add_argument("--data", type=Path, help="Prepared dataset directory")
    parser.add_argument("--labels", type=Path, help="DADLPTL Labeled Images.zip")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.image and (args.labels or len(args.weights) != 1):
        parser.error("Use one checkpoint and an RGB image for single-image prediction")
    if len(set(args.weights)) != len(args.weights):
        parser.error("Duplicate checkpoint paths")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("CUDA inference requires BF16 support")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.image:
        p, box, size = predict(args.weights[0], [args.image], args.device)[0]
        mask = restore(p, box, size)
        args.output.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / "mask.png")
    else:
        validate(args)


if __name__ == "__main__":
    main()
