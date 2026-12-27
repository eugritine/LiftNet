"""Prepare the PlantSeg or DADLPTL training and validation splits."""

import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image


SPLITS = Path(__file__).resolve().parent / "splits"
COUNTS = {"plant": {"train": 317, "val": 42}, "dad": {"train": 112, "val": 26}}
DAD_SIZE = (1152, 768)
# Hash leaf IDs and decoded RGB and mask pixels in split order.
DAD_PIXELS = {
    "train": "83664757c3146e07ce4fd4e4b350dd46d381f62a37e869917e49926bfee58df2",
    "val": "d83e672e414a89d5178cb8e8e7f07d0d6096a492a57718571a1e02b4cb609766",
}


def load_splits(domain):
    splits = {}
    for split, count in COUNTS[domain].items():
        path = SPLITS / domain / f"{split}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) != count or len({r["id"] for r in rows if r["split"] == split}) != count:
            raise ValueError(f"Invalid split: {path}")
        for row in rows:
            for field in ("image", "mask"):
                rel = Path(row[field])
                if rel.is_absolute() or ".." in rel.parts or split not in rel.parts:
                    raise ValueError(f"Invalid sample path: {rel}")
        splits[split] = rows
    for field in ("id", "group", "sha256"):
        if {r[field] for r in splits["train"]}.intersection(r[field] for r in splits["val"]):
            raise ValueError(f"Training and validation overlap by {field}")
    return splits


def save_split(path, rows):
    lines = ["  " + json.dumps(r, separators=(",", ":")) for r in rows]
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")


class LeafArchives:
    """Read DADLPTL image and annotation pairs."""

    def __init__(self, folder, stack):
        self.photos = stack.enter_context(ZipFile(folder / "Images of Original Leaves.zip"))
        self.labels = stack.enter_context(ZipFile(folder / "Labeled Images.zip"))
        # The original archive mixes .jpg and .JPG extensions.
        self.names = {Path(s).name.lower(): s for s in self.photos.namelist()}
        self.masks = {Path(s).name.lower(): s for s in self.labels.namelist()}

    def render(self, row, output):
        number = int(row["id"].removeprefix("leaf_"))
        with Image.open(BytesIO(self.photos.read(self.names[f"{number}.jpg"]))) as photo:
            if photo.getexif().get(274, 1) != 1:
                raise ValueError(f"Unexpected orientation: {row['id']}")
            size = photo.size
            rgb = photo.convert("RGB").resize(DAD_SIZE, Image.Resampling.BILINEAR)
            rgb.save(output / row["image"], compress_level=2)
        with Image.open(BytesIO(self.labels.read(self.masks[f"{number}_label.png"]))) as label:
            if size != label.size or row["value"] != 170:
                raise ValueError(f"Invalid DADLPTL pair: {row['id']}")
            channel = label.getchannel(0).resize(DAD_SIZE, Image.Resampling.NEAREST)
            binary = channel.point([170 if i == 170 else 0 for i in range(256)])
            binary.save(output / row["mask"], compress_level=2)


def materialize(domain, split, rows, raw, output, archives):
    pixels = hashlib.sha256()
    reencoded = 0
    for row in rows:
        for field in ("image", "mask"):
            (output / row[field]).parent.mkdir(parents=True, exist_ok=True)
        if archives is not None:
            archives.render(row, output)
        else:
            for field in ("image", "mask"):
                source = Path(row[field])
                if raw.name == source.parts[0]:
                    source = source.relative_to(raw.name)
                shutil.copyfile(raw / source, output / row[field])

        pixels.update(row["id"].encode("ascii"))
        for field, key, mode in (("image", "sha256", "RGB"), ("mask", "mask_sha256", "L")):
            path = output / row[field]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if domain == "dad":
                with Image.open(path) as image:
                    if image.format != "PNG" or image.size != DAD_SIZE or image.mode != mode:
                        raise ValueError(f"Expected a {mode} PNG of size {DAD_SIZE}: {path}")
                    pixels.update(image.tobytes())
                if digest != row[key]:
                    row[key] = digest
                    reencoded += 1
            elif digest != row[key]:
                raise ValueError(f"SHA-256 mismatch: {row[field]}")
    if domain == "dad" and pixels.hexdigest() != DAD_PIXELS[split]:
        raise ValueError(f"Decoded DADLPTL pixels differ from the reference {split} split")
    return reencoded


def prepare(domain: str, raw: Path, output: Path):
    """Validate all selected pairs before making the prepared directory visible."""
    splits = load_splits(domain)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as tmp, ExitStack() as stack:
        work = Path(tmp) / "data"
        archives = None
        if domain == "dad" and (raw / "Images of Original Leaves.zip").is_file():
            archives = LeafArchives(raw, stack)
        for split, rows in splits.items():
            changed = materialize(domain, split, rows, raw, work / "raw", archives)
            save_split(work / f"{split}.json", rows)
            print(f"{split}: {len(rows)} verified pairs")
            if changed:
                print(f"Updated {changed} PNG checksums after verifying decoded pixels")
        work.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(COUNTS), required=True)
    parser.add_argument("--raw", type=Path, required=True,
                        help="PlantSeg root, DADLPTL ZIP directory, or prepared raw directory")
    parser.add_argument("--output", type=Path, required=True, help="New or empty dataset directory")
    args = parser.parse_args()
    prepare(args.domain, args.raw.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
