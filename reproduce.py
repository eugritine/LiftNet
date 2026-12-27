"""Train and evaluate LiftNet on both datasets, including PlantSeg to DADLPTL transfer."""

import argparse
from pathlib import Path
import subprocess
import sys

from evaluate import evaluate
from table import SEEDS


ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, "-B", ROOT / script, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant", required=True, type=Path, help="Prepared PlantSeg directory")
    parser.add_argument("--dad", required=True, type=Path, help="Prepared DADLPTL directory")
    parser.add_argument("--labels", required=True, type=Path, help="Original DADLPTL labels or ZIP")
    parser.add_argument("--output", required=True, type=Path, help="New experiment directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pretrained", type=Path, help="Train six models from a PVTv2-B4 checkpoint")
    mode.add_argument("--weights", type=Path, nargs=6, metavar="FILE",
                      help="Evaluate six checkpoints in PlantSeg then DADLPTL order, seeds 17, 29, 43")
    args = parser.parse_args()
    if args.pretrained and args.device != "cuda":
        parser.error("Training requires a CUDA device")
    datasets = {"plant": args.plant, "dad": args.dad}
    for domain, folder in datasets.items():
        for split in (["train", "val"] if args.pretrained else ["val"]):
            if not (folder / f"{split}.json").is_file():
                parser.error(f"Missing {domain} {split} manifest")
    for file in [args.labels, *(args.weights or [args.pretrained])]:
        if not file.exists():
            parser.error(f"Missing input: {file}")

    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = {}
    for i, domain in enumerate(datasets):
        for j, seed in enumerate(SEEDS):
            if args.weights:
                checkpoints[domain, seed] = args.weights[i * len(SEEDS) + j]
            else:
                folder = args.output / domain / str(seed)
                run("train.py", "--domain", domain, "--data", datasets[domain],
                    "--pretrained", args.pretrained, "--seed", str(seed), "--output", folder)
                checkpoints[domain, seed] = folder / "checkpoint.pt"

    for source, target in (("plant", "plant"), ("dad", "dad"), ("plant", "dad")):
        task = source if source == target else f"{source}_to_{target}"
        predictions = []
        for seed in SEEDS:
            folder = args.output / task / str(seed)
            if args.weights or source != target:
                run("predict.py", "--data", datasets[target], "--weights", checkpoints[source, seed],
                    "--device", args.device, "--output", folder)
            predictions.append(folder / "predictions.npz")
        metrics = evaluate(datasets[target], target, predictions, seeds=SEEDS, source=source,
                           labels=args.labels if target == "dad" else None,
                           output=args.output / task / "scores")
        print(task, *(f"{k}={v:.4%}" for k, v in metrics["mean"].items() if v is not None), flush=True)


if __name__ == "__main__":
    main()
