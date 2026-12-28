# Training and evaluating LiftNet

[Back to the project](../README.md) · [Datasets](#prepare-the-datasets) · [Training](#train-liftnet) · [Evaluation](#score-the-models)

Start in the repository root with the [Python 3.12 environment](../README.md#quick-start) active. The commands use Bash. Training requires a CUDA GPU with BF16 support. We ran the paper experiments on an RTX 5090 with PyTorch 2.9.1 and CUDA 12.8.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
mkdir -p weights data/raw/dadlptl
```

## Prepare the datasets

| Source | Files to download | Training | Validation | Validation groups |
|---|---|---:|---:|---:|
| [PlantSeg v7](https://zenodo.org/records/17719108) | `plantseg.zip` | 317 | 42 | 42 |
| [DADLPTL](https://zenodo.org/records/17273189) | `Images of Original Leaves.zip`, `Labeled Images.zip` | 112 | 26 | 17 |

Extract PlantSeg under `data/raw/` so that `data/raw/plantseg/` contains `images/` and `annotations/`. Place the two DADLPTL archives in `data/raw/dadlptl/` and leave them zipped. For the first PlantSeg run you only need the first command.

```bash
python prepare.py --domain plant --raw data/raw/plantseg --output data/plant
python prepare.py --domain dad --raw data/raw/dadlptl --output data/dad
```

The [PlantSeg](../splits/plant.csv) and [DADLPTL](../splits/dad.csv) lists fix the file order, class values and source groups. Preparation checks each photograph and mask before writing `train.json`, `val.json` and `raw/` to a new or empty directory. If a checksum fails, restore the named file from the corresponding dataset release.

For DADLPTL, training uses 1152 × 768 copies. Evaluation reads the original four-class annotations from `Labeled Images.zip`. Class 170 marks lesions and class 255 marks healthy tissue.

## Train LiftNet

Download the [PVTv2-B4 encoder initialization](https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b4.pth) and check the file before the first run.

```bash
curl -fL https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b4.pth \
  -o weights/pvt_v2_b4.pth
echo "0952b4c89f7cb1b75527ffef7665be487911cc9177c03c735d6b64ddcedf88ed  weights/pvt_v2_b4.pth" | sha256sum -c -
```

Train one PlantSeg model. This produces the checkpoint used in the [single-image example](../README.md#quick-start).

```bash
python train.py --domain plant --data data/plant \
  --pretrained weights/pvt_v2_b4.pth --seed 17 --output runs/plant_17
```

To complete the experiment, run the two remaining PlantSeg jobs and all three DADLPTL jobs. For the two comparison tables on the project page, only the three PlantSeg models are needed. The separately trained DADLPTL models supply the illustrative predictions and the within-dataset evaluation.

```bash
for run in plant_29 plant_43 dad_17 dad_29 dad_43; do
  domain=${run%_*}
  seed=${run#*_}
  python train.py --domain "$domain" --data "data/$domain" \
    --pretrained weights/pvt_v2_b4.pth --seed "$seed" --output "runs/$run" || break
done
```

Each run saves `config.json`, `order.npy`, `history.jsonl`, `checkpoint.pt` and `predictions.npz`. Use a fresh directory for a new run. The checkpoint and validation probabilities both come from epoch 20.

The [training configuration](../liftnet/config.py) uses 352 × 352 inputs, horizontal flips and batches of 12 split into two microbatches of six. AdamW starts at 0.0001 for the encoder and 0.001 for the decoder with cosine decay and weight decay of 0.0001. The [loss](../liftnet/optimization.py) supervises the mask at three scales and the contour at the finest scale.

## Score the models

**PlantSeg.** Score the validation maps saved at the end of training. To evaluate a single run, replace `plant_{17,29,43}` with `plant_17`.

```bash
python predict.py --data data/plant \
  --predictions runs/plant_{17,29,43}/predictions.npz --output runs/plant_scores
```

**Generalization from PlantSeg to DADLPTL.** Run each PlantSeg checkpoint on the DADLPTL photographs without further training.

```bash
python predict.py --data data/dad --labels "data/raw/dadlptl/Labeled Images.zip" \
  --weights runs/plant_{17,29,43}/checkpoint.pt --device cuda --output runs/transfer_scores
```

**DADLPTL.** Score the validation maps from the three models trained on DADLPTL.

```bash
python predict.py --data data/dad --labels "data/raw/dadlptl/Labeled Images.zip" \
  --predictions runs/dad_{17,29,43}/predictions.npz --output runs/dad_scores
```

The terminal reports percentages for each run and their mean. Each `scores.csv` contains one row per run and image, with scores in [0, 1]. Blank entries indicate that the image has no eligible pixels or components for that metric. The [scoring code](../liftnet/metrics.py) works at the original annotation resolution.

| Metric | Measurement |
|---|---|
| Dice and IoU | Overlap between the predicted and annotated lesions. |
| BF1 | Boundary F1 with a tolerance of two pixels at a long side of 512 pixels, scaled to the image size. |
| Recall | Fraction of all annotated lesion pixels recovered. |
| SCR | Fraction of small lesions with at least half of their pixels recovered. |
| H-FPR | Fraction of healthy leaf pixels labeled as lesions on DADLPTL. |

A small lesion is an eight-connected component with area below 64 pixels after scaling the long side to 512 pixels. SCR is averaged over the four eligible PlantSeg images (46 components) or 21 eligible DADLPTL images (238 components).

The [prediction script](../predict.py) removes padding, interpolates probabilities to the requested resolution and applies a threshold of 0.5. Inference from weights uses FP32 on CPU and BF16 on CUDA.

The reported scores come from the original epoch-20 probability maps. The seeds fix sampling and horizontal flips. CUDA operations such as the backward pass of adaptive average pooling can vary across runs. To repeat an evaluation exactly, keep the corresponding probability maps and use `--predictions`.
