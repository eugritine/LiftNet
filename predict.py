"""Segment a photograph or score a validation split with LiftNet."""

import argparse
from contextlib import nullcontext
import csv
import hashlib
from io import BytesIO
import os
from pathlib import Path
from statistics import fmean
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

from liftnet.config import TrainingConfig
from liftnet.data import batch, letterbox, load_images, read_split, sha256
from liftnet.metrics import Annotation


def encode(paths, size, device):
    data, sizes = load_images(paths, size, device)
    normalized, _, _ = batch(data, slice(None))
    return normalized, data[2], sizes


def annotation(row, data, labels):
    if labels:
        name = f"{int(row['id'].split('_')[-1])}_label.png"
        member = next((p for p in labels.namelist() if Path(p).name.lower() == name), None)
        if member is None:
            raise ValueError(f"{name} is missing from {labels.filename}")
        payload = labels.read(member)
        if "native_mask_sha256" in row and hashlib.sha256(payload).hexdigest() != row["native_mask_sha256"]:
            raise ValueError(f"Checksum mismatch for {member} in {labels.filename}")
        with Image.open(BytesIO(payload)) as image:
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


def predict(weights, paths, device):
    import torch
    from liftnet import build

    model = build()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"], strict=True)
    model.to(device).eval()
    step = TrainingConfig.microbatch if device == "cuda" else 1
    predictions = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        for start in range(0, len(paths), step):
            x, boxes, sizes = encode(paths[start:start + step], TrainingConfig.image_size, device)
            p = model(x).float().sigmoid().cpu().numpy()
            if not np.isfinite(p).all():
                raise FloatingPointError("Non-finite prediction")
            predictions.extend(zip(p, boxes, sizes))
    return predictions


def load_predictions(path, ids, sizes, *, image_sha256=None):
    """Check the correspondence between saved maps and the supplied images."""
    side = TrainingConfig.image_size
    with np.load(path, allow_pickle=False) as archive:
        p, boxes = archive["p"], archive["boxes"]
        if image_sha256 is not None:
            # A single file can come from any position in a validation archive.
            hashes = archive["image_sha256"].tolist() if "image_sha256" in archive else []
            if image_sha256 not in hashes or len(hashes) != len(p):
                raise ValueError(f"No saved prediction for this photograph in {path}")
            index = hashes.index(image_sha256)
            p, boxes = p[[index]], boxes[[index]]
        elif "ids" in archive and archive["ids"].tolist() != ids:
            raise ValueError(f"Image IDs or order differ from {path}")
    if p.shape != (len(ids), side, side) or not 0 <= p.min() <= p.max() <= 1:
        raise ValueError(f"Invalid probability maps in {path}")
    expected = [letterbox(size, side) for size in sizes]
    if not np.issubdtype(boxes.dtype, np.integer) or not np.array_equal(boxes, expected):
        raise ValueError(f"Invalid crop boxes in {path}")
    return list(zip(p.astype(np.float32, copy=False), boxes, sizes))


def segment(args):
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if args.weights:
        p, box, size = predict(args.weights[0], [args.image], args.device)[0]
    else:
        p, box, size = load_predictions(
            args.predictions[0], [args.image.stem], [image.size], image_sha256=sha256(args.image)
        )[0]

    mask = Image.fromarray(restore(p, box, size).astype(np.uint8) * 255)
    overlay = Image.blend(image, Image.new("RGB", size, (247, 78, 42)), 0.58)
    folder = args.output or Path("runs/prediction")
    if args.image.resolve() in {(folder / name).resolve() for name in ("mask.png", "overlay.png")}:
        raise ValueError("Choose a different output folder to avoid overwriting the input photograph")
    folder.mkdir(parents=True, exist_ok=True)
    mask.save(folder / "mask.png")
    Image.composite(overlay, image, mask).save(folder / "overlay.png")
    print(f"Saved {folder / 'mask.png'} and {folder / 'overlay.png'}")


def validate(args):
    rows = read_split(args.data, "val")
    if any((row["value"] == 170) != bool(args.labels) for row in rows):
        raise ValueError("Only DADLPTL requires --labels pointing to Labeled Images.zip")
    paths = [args.data / "raw" / row["image"] for row in rows]
    if args.weights:
        runs = [predict(weights, paths, args.device) for weights in args.weights]
    else:
        sizes = []
        for path in paths:
            with Image.open(path) as photo:
                sizes.append(photo.size)
        ids = [row["id"] for row in rows]
        runs = [load_predictions(path, ids, sizes) for path in args.predictions]

    scores = [[] for _ in runs]
    with ZipFile(args.labels) if args.labels else nullcontext() as labels:
        for i, row in enumerate(rows):
            mask = annotation(row, args.data, labels)
            # DADLPTL images are downsampled for training. Score at native resolution.
            size = mask.target.shape[::-1]
            for run, records in zip(runs, scores):
                p, box, _ = run[i]
                records.append(mask.score(restore(p, box, size)))
    files = args.weights or args.predictions
    for source, records in zip(files, scores):
        summary(source, records)
    if len(scores) > 1:
        summary("Mean", [record for run in scores for record in run])
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run", "id", "group", *scores[0][0]])
            for source, records in zip(files, scores):
                for row, record in zip(rows, records):
                    writer.writerow([source, row["id"], row["group"], *record.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--weights", type=Path, nargs="+", help="LiftNet checkpoints")
    inputs.add_argument("--predictions", type=Path, nargs="+", help="Saved probability maps (.npz)")
    parser.add_argument("--output", type=Path, help="Save mask.png and overlay.png, or validation scores.csv")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Single RGB image")
    source.add_argument("--data", type=Path, help="Prepared dataset directory")
    parser.add_argument("--labels", type=Path, help="DADLPTL Labeled Images.zip")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    files = args.weights or args.predictions
    if args.image and (args.labels or len(files) != 1):
        parser.error("Use one checkpoint or one saved prediction with --image")
    if len({path.resolve() for path in files}) != len(files):
        parser.error("Duplicate input paths")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.weights:
        try:
            import torch
        except ImportError:
            parser.error("For model inference, install the dependencies in requirements.txt")
        if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            parser.error("CUDA inference requires BF16 support")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        if args.image:
            segment(args)
        else:
            validate(args)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
