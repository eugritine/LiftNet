"""Train LiftNet for 20 epochs and export validation probabilities."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from liftnet.optimization import MicrobatchGraph, TrainingConfig, make_optimizer, sampling_plan


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_splits(data: Path):
    splits = {}
    for split in ("train", "val"):
        rows = json.loads((data / f"{split}.json").read_text(encoding="utf-8"))
        if not rows or any(row["split"] != split for row in rows):
            raise ValueError(f"Invalid {split} manifest")
        for row in rows:
            for key, checksum in (("image", "sha256"), ("mask", "mask_sha256")):
                path = Path(row[key])
                if path.is_absolute() or ".." in path.parts or split not in path.parts:
                    raise ValueError(f"Invalid {split} path: {path}")
                if sha256(data / "raw" / path) != row[checksum]:
                    raise ValueError(f"SHA-256 mismatch: {path}")
        splits[split] = rows

    train, val = splits["train"], splits["val"]
    for field in ("group", "id", "sha256"):
        if {r[field] for r in train}.intersection(r[field] for r in val):
            raise ValueError(f"Train and validation splits overlap by {field}")
    return train, val


def prepare(raw: Path, rows, size: int, device):
    """Letterbox RGB images and binary masks, keeping the valid crop for each image."""
    images = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    images[:] = (124, 116, 104)
    masks = np.full((len(rows), size, size), 255, dtype=np.uint8)
    boxes = []
    for i, row in enumerate(rows):
        with Image.open(raw / row["image"]) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Expected upright images: {row['image']}")
            width, height = image.size
            w, h = (round(side * size / max(width, height)) for side in image.size)
            x, y = (size - w) // 2, (size - h) // 2
            crop = np.s_[i, y:y+h, x:x+w]
            images[crop] = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))
        with Image.open(raw / row["mask"]) as mask:
            if mask.size != (width, height):
                raise ValueError(f"Image and mask dimensions differ: {row['id']}")
            labels = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST))
            if labels.ndim != 2 or not np.isin(labels, [0, row["value"]]).all():
                raise ValueError(f"Expected binary class labels: {row['mask']}")
            masks[crop] = labels == row["value"]
        boxes.append((x, y, w, h))
    return torch.as_tensor(images, device=device), torch.as_tensor(masks, device=device), boxes


def batch(data, indices, flips=None):
    images, masks, _ = data
    x = images[indices].permute(0, 3, 1, 2).float() / 255
    labels = masks[indices]
    valid = labels != 255
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = ((x - mean) / std).masked_fill(~valid[:, None], 0)
    x = x.contiguous(memory_format=torch.channels_last)
    target, weight = (labels == 1).float(), valid.float()
    if flips is not None:
        flip = flips.bool()[:, None, None]
        x = torch.where(flip[:, None], x.flip(-1), x)
        target = torch.where(flip, target.flip(-1), target)
        weight = torch.where(flip, weight.flip(-1), weight)
    return x.contiguous(), target, weight


def fit(model, data, plan, config, output):
    optimizer, schedule = make_optimizer(model, config)
    backward = MicrobatchGraph(model, config)
    start = perf_counter()
    with (output / "history.jsonl").open("x", encoding="utf-8") as history:
        for epoch, (indices, flags) in enumerate(zip(*plan), start=1):
            model.train()
            total = 0
            for ids, bits in zip(indices.split(config.batch), flags.split(config.batch)):
                # Keep the gradient storage referenced by the captured graph.
                optimizer.zero_grad(set_to_none=False)
                tensors = batch(data, ids.cuda(), bits.cuda())
                step = 0
                for micro in zip(*(t.split(config.microbatch) for t in tensors)):
                    step = step + backward(*micro)
                optimizer.step()
                total += step
            loss = total.item() / (len(indices) // config.batch)
            if not math.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            record = {"epoch": epoch, "loss": loss, "seconds": perf_counter() - start,
                      "lr": schedule.get_last_lr()}
            print(json.dumps(record), file=history, flush=True)
            print(f"Epoch {epoch:02d}/{config.epochs}  loss {loss:.6f}", flush=True)
            schedule.step()


@torch.no_grad()
def predict(model, data, config):
    model.eval()
    probabilities = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for ids in torch.arange(len(data[2]), device="cuda").split(config.microbatch):
            images, _, _ = batch(data, ids)
            probabilities.append(model(images).float().sigmoid().cpu().numpy())
    result = np.concatenate(probabilities)
    if result.shape != (len(data[2]), config.image_size, config.image_size) or not np.isfinite(result).all():
        raise ValueError("Invalid validation probabilities")
    return result


def train(args):
    train_rows, val_rows = read_splits(args.data)
    config = TrainingConfig()
    settings = {**asdict(config), "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
                "augmentation": "hflip", "pretrained_sha256": sha256(args.pretrained)}
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {args.output}")
    (args.output / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    from liftnet import build

    model = build(pretrained=str(args.pretrained)).cuda()
    plan = sampling_plan(len(train_rows), args.seed, config)
    np.save(args.output / "order.npy", plan.numpy())
    raw = args.data / "raw"
    train_data = prepare(raw, train_rows, config.image_size, "cuda")
    fit(model, train_data, plan, config, args.output)
    del train_data

    checkpoint = {"state": model.state_dict(), "config": settings, "domain": args.domain,
                  "seed": args.seed, "model": "liftnet"}
    torch.save(checkpoint, args.output / "checkpoint.pt")
    val_data = prepare(raw, val_rows, config.image_size, "cuda")
    probabilities = predict(model, val_data, config)
    np.savez_compressed(args.output / "predictions.npz", p=probabilities, boxes=np.asarray(val_data[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("plant", "dad"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Directory with train.json, val.json and raw/")
    parser.add_argument("--pretrained", type=Path, required=True, help="PVTv2-B4 initialization weights")
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    parser.add_argument("--output", type=Path, required=True, help="New or empty run directory")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Training requires a CUDA device with BF16 support")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
