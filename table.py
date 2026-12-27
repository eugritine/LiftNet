"""Compute the validation results from per-image counts across three seeds."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
COUNTS = ROOT / "metrics" / "validation.csv"
COLUMNS = ("dice", "iou", "bf1", "small_recall", "healthy")
SEEDS = (17, 29, 43)


def scores(path):
    samples = defaultdict(set)
    measures = defaultdict(lambda: defaultdict(list))
    expected = {(domain, seed, i) for domain, size in (("plant", 42), ("dad", 26))
                for seed in SEEDS for i in range(size)}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method, domain = row["method"], row["domain"]
            key = domain, int(row["seed"]), int(row["index"])
            if key in samples[method] or key not in expected:
                raise ValueError((method, key))
            samples[method].add(key)
            values = measures[method]
            if domain == "dad":
                values["healthy"].append(Fraction(int(row["healthy_fp"]), int(row["healthy_n"])))
                continue

            tp, gt, pred = (int(row[k]) for k in ("tp", "positive", "predicted"))
            a, n, b, m = (int(row["boundary_" + k]) for k in "anbm")
            values["dice"].append(Fraction(2 * tp, gt + pred))
            values["iou"].append(Fraction(tp, gt + pred - tp))
            values["bf1"].append(Fraction(2 * a * b, a * m + b * n or 1))
            if int(row["small"]):
                values["small_recall"].append(Fraction(int(row["found"]), int(row["small"])))

    if len(samples) != 9 or "LiftNet" not in samples:
        raise ValueError("Expected nine methods including LiftNet")
    for method, records in samples.items():
        if records != expected or len(measures[method]["small_recall"]) != 4 * len(SEEDS):
            raise ValueError(f"Incomplete validation counts for {method}")
    return {m: {col: mean(vals[col]) * 100 for col in COLUMNS} for m, vals in measures.items()}


def render(results):
    def rank(method, field):
        direction = -1 if field == "healthy" else 1
        score = results[method][field]
        return sum(direction * (row[field] - score) >= 0 for row in results.values())

    lines = [
        '<div align="center">',
        "",
        "# LiftNet",
        "",
        "**Fine-grained lesion segmentation in tomato leaf images**",
        "",
        "</div>",
        "",
        "## Validation results",
        "",
        "This table compares **LiftNet** with eight other segmentation models. "
        "Scores are percentages averaged over three training runs (seeds 17, 29, and 43).",
        "",
        "We measured Dice, IoU, and boundary F1 on **42 PlantSeg validation images** "
        "and small-lesion recall on the four images containing small lesions. "
        "On **26 DADLPTL validation images**, the false positive rate (FPR) measures the "
        "fraction of healthy leaf pixels classified as lesions.",
        "",
        "| Method | Dice ↑ | IoU ↑ | Boundary F1 ↑ | Small-lesion recall ↑ | Healthy-pixel FPR ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    order = sorted((m for m in results if m != "LiftNet"), key=lambda m: -results[m]["dice"])
    for method in [*order, "LiftNet"]:
        cells = ["**LiftNet**" if method == "LiftNet" else method]
        for field in COLUMNS:
            precision = 4 if field == "healthy" else 3
            text = f"{float(results[method][field]):.{precision}f}"
            cells.append(f"**{text}**" if rank(method, field) == 1 else text)
        lines.append("| " + " | ".join(cells) + " |")
    ranks = [f"**{rank('LiftNet', col)}**" for col in COLUMNS]
    lines.append("| **LiftNet rank** | " + " | ".join(ranks) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=COUNTS)
    print(render(scores(parser.parse_args().counts)), end="")
