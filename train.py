"""Train LiftNet for 20 epochs and export validation probabilities."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from liftnet.data import batch, load_images, read_split, sha256
from liftnet.optimization import MicrobatchGraph, TrainingConfig, make_optimizer, sampling_plan


def read_splits(data: Path):
    train = read_split(data, "train")
    val = read_split(data, "val")
    for field in ("group", "id", "sha256"):
        if {r[field] for r in train}.intersection(r[field] for r in val):
            raise ValueError(f"Train and validation splits overlap by {field}")
    return train, val


def prepare(raw: Path, rows, size: int, device):
    images = [raw / r["image"] for r in rows]
    masks = [(raw / r["mask"], r["value"]) for r in rows]
    tensors, _ = load_images(images, size, device, masks)
    return tensors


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
    if any((row["value"] == 170) != (args.domain == "dad") for row in train_rows + val_rows):
        raise ValueError(f"Training data does not match --domain {args.domain}")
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
    np.savez_compressed(
        args.output / "predictions.npz", p=probabilities, boxes=np.asarray(val_data[2]),
        ids=[row["id"] for row in val_rows], image_sha256=[row["sha256"] for row in val_rows],
        domain=args.domain, seed=args.seed,
    )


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
