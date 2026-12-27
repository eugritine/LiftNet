"""Evaluate segmentation probabilities at the original annotation resolution."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image


METRICS = ("dice", "iou", "bf1", "recall", "small_recall", "healthy")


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


def load_mask(data, row, labels):
    if labels is None:
        path = Path(row["mask"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid mask path: {path}")
        blob = (data / "raw" / path).read_bytes()
        if "mask_sha256" in row and hashlib.sha256(blob).hexdigest() != row["mask_sha256"]:
            raise ValueError(f"Mask checksum mismatch: {path}")
    else:
        name = f"{int(row['id'].split('_')[-1])}_label.png"
        if isinstance(labels, ZipFile):
            member = f"Labeled Images/{name}"
            blob = labels.read(name if name in labels.namelist() else member)
        else:
            folder = labels if (labels / name).is_file() else labels / "Labeled Images"
            blob = (folder / name).read_bytes()
    with Image.open(BytesIO(blob)) as image:
        return np.asarray(image.getchannel(0) if labels is not None else image)


def read_predictions(path, rows):
    with np.load(path, allow_pickle=False) as archive:
        p, boxes = archive["p"], archive["boxes"]
        if "ids" in archive and archive["ids"].tolist() != [r["id"] for r in rows]:
            raise ValueError(f"Image order mismatch: {path}")
    if (p.shape != (len(rows), 352, 352) or not np.issubdtype(p.dtype, np.floating)
            or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
        raise ValueError(f"Invalid probabilities: {path}")
    if boxes.shape != (len(rows), 4) or not np.issubdtype(boxes.dtype, np.integer):
        raise ValueError(f"Invalid prediction boxes: {path}")
    return p.astype(np.float32, copy=False), boxes


def restore(probability, box, shape):
    h, w = shape
    bw, bh = [round(size * 352 / max(w, h)) for size in (w, h)]
    x, y = (352-bw)//2, (352-bh)//2
    if list(box) != [x, y, bw, bh]:
        raise ValueError(f"Prediction box {box} does not match annotation size {shape}")
    crop = probability[y:y+bh, x:x+bw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR) >= .5


def average(rows):
    result = {}
    for key in METRICS:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = fmean(values) if values else None
    return result


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(data, domain, predictions, labels=None, source=None, output=None, seeds=None):
    source = source or domain
    if (source, domain) not in {("plant", "plant"), ("dad", "dad"), ("plant", "dad")}:
        raise ValueError("Expected same-domain evaluation or PlantSeg to DADLPTL transfer")
    if (domain == "dad") != (labels is not None):
        raise ValueError("Use --labels for DADLPTL evaluation")
    if not predictions or len(set(predictions)) != len(predictions):
        raise ValueError("Expected distinct prediction files")
    if seeds is not None and (len(seeds) != len(predictions) or len(set(seeds)) != len(seeds)):
        raise ValueError("Supply one distinct seed per prediction file")
    rows = json.loads((data / "val.json").read_text(encoding="utf-8"))
    if not rows or len({r["id"] for r in rows if r["split"] == "val"}) != len(rows):
        raise ValueError("Expected a validation manifest with unique image IDs")
    arrays = [read_predictions(path, rows) for path in predictions]
    by_run = [[] for _ in arrays]
    images = []
    by_group = defaultdict(list)
    context = ZipFile(labels) if labels and labels.is_file() else nullcontext(labels)
    with context as original:
        for i, row in enumerate(rows):
            mask = load_mask(data, row, original)
            annotation = Annotation(mask, row["value"], domain)
            for scores, (p, boxes) in zip(by_run, arrays):
                scores.append(annotation.score(restore(p[i], boxes[i], mask.shape)))
            image = dict(id=row["id"], group=row["group"], small=len(annotation.areas),
                         **average([run[-1] for run in by_run]))
            images.append(image)
            by_group[row["group"]].append(image)
    groups = [dict(group=k, images=len(v), **average(v)) for k, v in by_group.items()]
    runs = [dict(run=i+1, seed=seeds[i] if seeds else None, **average(scores))
            for i, scores in enumerate(by_run)]
    # Each eligible image has equal weight, including images from shared source groups.
    result = dict(source=source, target=domain, images=len(images), groups=len(groups),
                  small_images=sum(bool(im["small"]) for im in images),
                  small_lesions=sum(im["small"] for im in images), mean=average(images), runs=runs)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "images.csv", images)
        write_csv(output / "groups.csv", groups)
        write_csv(output / "runs.csv", runs)
        (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with val.json and raw/")
    parser.add_argument("--domain", required=True, choices=("plant", "dad"), help="Validation dataset")
    parser.add_argument("--predictions", type=Path, required=True, nargs="+", help="One NPZ per run")
    parser.add_argument("--seeds", type=int, nargs="+", help="Seeds in prediction file order")
    parser.add_argument("--labels", type=Path, help="DADLPTL Labeled Images.zip or extracted label directory")
    parser.add_argument("--source", choices=("plant", "dad"), help="Training dataset, defaults to --domain")
    parser.add_argument("--output", type=Path, help="Directory for the JSON and CSV reports")
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
