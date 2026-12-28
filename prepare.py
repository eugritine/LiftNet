"""Build a verified copy of the tomato train/validation splits."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from PIL import Image


SPLITS = Path(__file__).resolve().parent / "splits"
COUNTS = {"plant": {"train": 317, "val": 42}, "dad": {"train": 112, "val": 26}}
DAD_SIZE = (1152, 768)


def load_splits(domain):
    splits = {"train": [], "val": []}
    with (SPLITS / f"{domain}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            split, name = row["split"], row["id"]
            if split not in splits or not name or Path(name).name != name:
                raise ValueError(f"Invalid entry in {domain}.csv: {name!r} ({split})")
            row["value"] = int(row["value"])
            if domain == "plant":
                row["image"] = f"plantseg/images/{split}/{name}.jpg"
                row["mask"] = f"plantseg/annotations/{split}/{name}.png"
            else:
                row["image"] = f"dad/image/{split}/{name}.png"
                row["mask"] = f"dad/mask/{split}/{name}.png"
            splits[split].append(row)

    for split, rows in splits.items():
        if len(rows) != COUNTS[domain][split] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid {split} split")
    for field in ("id", "group"):
        if {r[field] for r in splits["train"]}.intersection(r[field] for r in splits["val"]):
            raise ValueError(f"Training and validation overlap by {field}")
    return splits


class LeafArchives:
    """Read the original photographs and four-class masks from DADLPTL."""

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


def verify(path, expected, mode=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    content = digest
    if mode:
        # PNG compression varies across Pillow versions. Compare decoded pixels.
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != DAD_SIZE or image.mode != mode:
                raise ValueError(f"Expected a {mode} PNG of size {DAD_SIZE}: {path.name}")
            content = hashlib.sha256(image.tobytes()).hexdigest()
    if content != expected:
        raise ValueError(f"Checksum mismatch for {path.name}: expected {expected}, got {content}")
    return digest


def materialize(domain, rows, raw, output, archives):
    dad = domain == "dad"
    for row in rows:
        for field in ("image", "mask"):
            (output / row[field]).parent.mkdir(parents=True, exist_ok=True)
        if archives:
            archives.render(row, output)
        else:
            for field in ("image", "mask"):
                source = Path(row[field])
                if raw.name == source.parts[0]:
                    source = source.relative_to(raw.name)
                shutil.copyfile(raw / source, output / row[field])

        row["sha256"] = verify(output / row["image"], row.pop("image_sha256"), "RGB" if dad else None)
        row["mask_sha256"] = verify(output / row["mask"], row["mask_sha256"], "L" if dad else None)


def prepare(domain: str, raw: Path, output: Path):
    splits = load_splits(domain)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as tmp, ExitStack() as stack:
        work = Path(tmp) / "data"
        archives = None
        if domain == "dad" and not (raw / "dad/image").is_dir() and not (raw / "image").is_dir():
            archives = LeafArchives(raw, stack)
        for split, rows in splits.items():
            materialize(domain, rows, raw, work / "raw", archives)
            manifest = work / f"{split}.json"
            manifest.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
            print(f"{split}: {len(rows)} verified pairs")
        work.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(COUNTS), required=True)
    parser.add_argument("--raw", type=Path, required=True,
                        help="PlantSeg root, DADLPTL ZIP directory, or prepared raw directory")
    parser.add_argument("--output", type=Path, required=True, help="New or empty dataset directory")
    args = parser.parse_args()
    try:
        prepare(args.domain, args.raw.resolve(strict=True), args.output.resolve())
    except (ValueError, OSError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
