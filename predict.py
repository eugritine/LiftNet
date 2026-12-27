"""Run LiftNet on one RGB image or a validation split."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from liftnet import build
from optimization import TrainingConfig
from train import batch, sha256


def inputs(image, data):
    if image:
        yield image.stem, image
        return
    rows = json.loads((data / "val.json").read_text(encoding="utf-8"))
    for row in rows:
        path = Path(row["image"])
        if row["split"] != "val" or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid validation entry: {path}")
        source = data / "raw" / path
        if sha256(source) != row["sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
        yield row["id"], source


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


@torch.no_grad()
def predict(weights, output, device, image=None, data=None):
    config = TrainingConfig()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = build()
    model.load_state_dict(checkpoint["state"], strict=True)
    model.to(device).eval()
    items = list(inputs(image, data))
    if not items:
        raise ValueError("Empty image list")
    output.mkdir(parents=True, exist_ok=True)
    step = config.microbatch if device == "cuda" else 1
    boxes, probabilities = [], []
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        for start in range(0, len(items), step):
            paths = [path for _, path in items[start:start + step]]
            x, crops, sizes = encode(paths, config.image_size, device)
            p = model(x).float().sigmoid().cpu().numpy()
            if not np.isfinite(p).all():
                raise FloatingPointError("Non-finite prediction")
            boxes.extend(crops)
            probabilities.append(p)
            if image:
                left, top, w, h = crops[0]
                crop = p[0, top:top+h, left:left+w]
                native = cv2.resize(crop, sizes[0], interpolation=cv2.INTER_LINEAR)
                mask = (native >= config.threshold).astype(np.uint8) * 255
                Image.fromarray(mask).save(output / "mask.png")
    np.savez_compressed(output / "predictions.npz", p=np.concatenate(probabilities),
                        boxes=np.asarray(boxes), ids=np.asarray([key for key, _ in items]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="LiftNet training checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Destination for predictions.npz")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Single image, also writes mask.png")
    source.add_argument("--data", type=Path, help="Dataset directory with val.json and raw/")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("CUDA inference requires BF16 support")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    predict(**vars(args))


if __name__ == "__main__":
    main()
