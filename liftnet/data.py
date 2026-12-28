"""Split files and the image geometry shared by training and prediction."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_split(data, split):
    rows = json.loads((data / f"{split}.json").read_text(encoding="utf-8"))
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError(f"Invalid {split} manifest")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate image ID in {split} manifest")
    for row in rows:
        for key, checksum in (("image", "sha256"), ("mask", "mask_sha256")):
            path = Path(row[key])
            if path.is_absolute() or ".." in path.parts or split not in path.parts:
                raise ValueError(f"Invalid {split} path: {path}")
            if sha256(data / "raw" / path) != row[checksum]:
                raise ValueError(f"SHA-256 mismatch: {path}")
    return rows


def letterbox(size, side):
    """Return left, top, width and height within the square model input."""
    w, h = (max(1, round(k * side / max(size))) for k in size)
    return (side - w) // 2, (side - h) // 2, w, h


def load_images(paths, side, device, annotations=None):
    """Use label 255 only for padding. The preprocessed masks contain 0 or 1."""
    import torch

    images = np.zeros((len(paths), side, side, 3), dtype=np.uint8)
    masks = np.full(images.shape[:3], 255, dtype=np.uint8)
    boxes, sizes = [], []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            if annotations is None:
                image = ImageOps.exif_transpose(image)
            elif image.getexif().get(274, 1) != 1:
                raise ValueError(f"Expected an upright image: {path}")
            sizes.append(image.size)
            x, y, w, h = letterbox(image.size, side)
            boxes.append((x, y, w, h))
            crop = np.s_[i, y:y+h, x:x+w]
            images[crop] = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        if annotations is None:
            masks[crop] = 0
            continue
        mask_path, value = annotations[i]
        with Image.open(mask_path) as mask:
            if mask.size != sizes[-1]:
                raise ValueError(f"Image and mask dimensions differ: {path}")
            labels = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST))
            if labels.ndim != 2 or not np.isin(labels, [0, value]).all():
                raise ValueError(f"Expected binary class labels: {mask_path}")
            masks[crop] = labels == value
    return (torch.as_tensor(images, device=device), torch.as_tensor(masks, device=device), boxes), sizes


def batch(data, indices, flips=None):
    import torch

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
