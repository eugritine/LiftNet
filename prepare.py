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


# Commas join samples from the same source. A "g" denotes a google_ filename suffix.
PLANT_CLASSES = {
    97: "bacterial_leaf_spot",
    98: "early_blight",
    99: "late_blight",
    100: "leaf_mold",
    101: "mosaic_virus",
    102: "septoria_leaf_spot",
    103: "yellow_leaf_curl_virus",
}
PLANT_GROUPS = {
    "train": {
        97: (
            "1 10 104,77 11 122 127,16 128 147,33,57 15 153,44 169 17 176 184 198 24 36 4 5 "
            "6 64 65 76 8 80 81 g0000 g0004 g0021 g0033 g0034,g0411 g0036 g0037 g0040 g0050 "
            "g0051 g0061 g0111 g0113 g0144 g0254 g0315 g0324 g0338"
        ),
        98: (
            "165 178 183 21 242 246 316 55 86 g0003 g0013 g0015 g0018,g0044,g0101,g0271 "
            "g0020 g0021 g0040 g0042 g0047 g0053 g0055,g0224 g0071 g0077 g0093 g0098 g0099 "
            "g0103 g0120 g0123 g0130 g0140 g0143 g0146 g0149 g0173 g0178 g0179 g0181 g0183 "
            "g0200 g0211 g0219 g0223 g0246 g0259 g0305 g0349 g0358 g0386"
        ),
        99: (
            "100 107,190 122,127 13 130 159 16,171 163 166 168,179 170,24,g0000,g0058 173 "
            "18 186 189 198 216 220 223 234 3 30 36 39 4,6 44 5 50 51 56 57 66 7 75 78 83 "
            "g0005 g0012 g0013 g0015 g0016 g0021 g0043 g0044 g0066 g0077 g0083 g0091 g0092 "
            "g0101 g0110 g0116 g0142 g0157 g0188 g0189 g0194 g0205 g0206 g0220,g0262 g0235 "
            "g0244 g0263 g0271"
        ),
        100: (
            "136,155 154 171,22 174 180 181 21 210 215 216 227,77 240,45 262,60 281 38 41 "
            "47 48 5 63 71 88 89 94 g0006 g0032 g0054 g0083 g0129 g0277 g0282"
        ),
        101: "112,173,23 132,152 184 228 24 249 32 35 4 5 g0009 g0046 g0063 g0092 g0093 g0106",
        102: (
            "155 16,25 17 2 24 241 26 34 37 4,5 49,g0141 66 7 g0000 g0004 g0005 g0007 g0010 "
            "g0012 g0014 g0020 g0030 g0036,g0093 g0037 g0038 g0039 g0042,g0153 g0043 g0059 "
            "g0069 g0078 g0084 g0091 g0097,g0224 g0098 g0132 g0137 g0149 g0155 g0156 g0158 "
            "g0195 g0223"
        ),
        103: (
            "13 149 152 162 19 2 21 23 24 25 27 28 31 37 45 5 51 68 69 7 78 8 g0000 g0001 "
            "g0005,g0027,g0095 g0012 g0013 g0048 g0066 g0068 g0075 g0077 g0096 g0139 g0147 "
            "g0172"
        ),
    },
    "val": {
        97: "3 30 79 g0066 g0188",
        98: "1 143 g0048 g0052 g0088 g0160 g0230 g0406",
        99: "33 79 g0048 g0087 g0100 g0120 g0124 g0140 g0150 g0240",
        100: "183 34 46 66 g0001 g0017 g0038 g0246",
        101: "19 g0020 g0204",
        102: "g0003 g0029 g0032 g0060 g0115 g0255",
        103: "6 g0080",
    },
}
DAD_GROUPS = {
    "train": (
        "124 72 146 42 65,147 138 18,101 9 39 93 125 103 81,149 99 135,136 "
        "7,16,20,21,22,24,37,40,43,46,54,58,59,60,63,69,77,78,79,83,100,104,105,118,163,168,169 "
        "57,155,161 30 23 137 64 34 123 157 38 15,26,67,108,114,158 88 109,112,150 164 "
        "52,128,151,152,153,156,166,170 111 74 2 91,113,126,139 142 119 33 172 45 62 127 "
        "1:28 6 141 106 129 68,80 27 12,66,167 32 3,41,120 4,154 98 102 44 61 11"
    ),
    "val": (
        "70,115 90,92 25 51 56 107 131 71,87,159,160,162,165 143 122 82 148 47 85 121 "
        "8,53,171 14"
    ),
}

# PlantSeg files are copied verbatim. DADLPTL is verified after PNG decoding.
PLANT_FILES = {
    "train": "8fe4c8c7441ec21ee58d05a1c34624f3e3ebdfe065917644034ba17d81ee4bbf",
    "val": "46683e96b3f6cea18a06b0803e83da97be15d280c66656f677781551a94dd84e",
}
COUNTS = {"plant": {"train": 317, "val": 42}, "dad": {"train": 112, "val": 26}}
DAD_SIZE = (1152, 768)
# Hash leaf IDs and decoded RGB and mask pixels in split order.
DAD_PIXELS = {
    "train": "83664757c3146e07ce4fd4e4b350dd46d381f62a37e869917e49926bfee58df2",
    "val": "d83e672e414a89d5178cb8e8e7f07d0d6096a492a57718571a1e02b4cb609766",
}


def plant_rows(split):
    rows = []
    for value, groups in PLANT_GROUPS[split].items():
        prefix = f"tomato_{PLANT_CLASSES[value]}_"
        for group in groups.split():
            ids = sorted(prefix + part.replace("g", "google_") for part in group.split(","))
            key = hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]
            for name in ids:
                rows.append(dict(id=name, split=split, group=key, value=value,
                                 image=f"plantseg/images/{split}/{name}.jpg",
                                 mask=f"plantseg/annotations/{split}/{name}.png"))
    return sorted(rows, key=lambda row: row["id"])


def dad_rows(split):
    rows = []
    for group in DAD_GROUPS[split].split():
        # An explicit prefix preserves the group ID when its first leaf is excluded.
        key, _, members = group.rpartition(":")
        numbers = members.split(",")
        source = int(key or numbers[0])
        for number in numbers:
            name = f"leaf_{int(number):03d}"
            rows.append(dict(id=name, split=split, group=f"dad_{source:03d}", value=170,
                             image=f"dad/image/{split}/{name}.png", mask=f"dad/mask/{split}/{name}.png"))
    return rows


def load_splits(domain):
    build = plant_rows if domain == "plant" else dad_rows
    splits = {split: build(split) for split in ("train", "val")}
    for split, rows in splits.items():
        if len(rows) != COUNTS[domain][split] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid {split} split")
    for field in ("id", "group"):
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
    fingerprint = hashlib.sha256()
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

        fingerprint.update(row["id"].encode("ascii"))
        for field, key, mode in (("image", "sha256", "RGB"), ("mask", "mask_sha256", "L")):
            path = output / row[field]
            row[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            if domain == "plant":
                fingerprint.update(row[key].encode("ascii"))
            else:
                with Image.open(path) as image:
                    if image.format != "PNG" or image.size != DAD_SIZE or image.mode != mode:
                        raise ValueError(f"Expected a {mode} PNG of size {DAD_SIZE}: {path}")
                    fingerprint.update(image.tobytes())
    expected = DAD_PIXELS if domain == "dad" else PLANT_FILES
    if fingerprint.hexdigest() != expected[split]:
        raise ValueError(f"Data mismatch for {domain} {split}")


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
            materialize(domain, split, rows, raw, work / "raw", archives)
            save_split(work / f"{split}.json", rows)
            print(f"{split}: {len(rows)} verified pairs")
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
