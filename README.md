<div align="center">

# LiftNet

**Fine-grained lesion segmentation in tomato leaf images**

[Method](#how-liftnet-works) · [Reproduction](#reproduction) · [Training](#training) · [Results](#validation-results)

</div>

LiftNet takes an RGB photograph and returns a binary mask of visible lesions. Each white pixel in the mask marks a predicted lesion. The model uses both the shape of a candidate region and its color relative to the surrounding tissue.

## How LiftNet works

1. **Preserve fine detail across scales.** A [PVTv2-B4 encoder](liftnet/pvt.py) produces four feature maps. At each step toward the coarsest scale, LiftNet splits every 2 × 2 block into its mean and the four deviations from that mean. The decoder reuses both when reconstructing the lesion mask.
2. **Control how features cross a boundary.** At each of three [decoding stages](liftnet/model.py), the model compares the saved detail with the detail in the upsampled features. It uses this difference to predict a contour. Neighboring pixels exchange less information when either pixel has a strong contour response.
3. **Compare each pixel with its surroundings.** The two intermediate predictions identify likely lesion tissue and nearby background. [Region contrast](liftnet/regions.py) compares fine features with both groups using cosine similarity. A final correction uses local RGB statistics to raise or lower each pixel's lesion score.

## Reproduction

### 1. Set up the environment

Run the commands below in Bash with Python 3.12. The experiments used PyTorch 2.9.1, CUDA 12.8 and an RTX 5090. Training uses BF16. Single-image inference also runs on a CPU.

```bash
git clone https://github.com/eugritine/LiftNet.git
cd LiftNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p weights data/raw/dadlptl
```

### 2. Segment one image

Place the six LiftNet checkpoints in `weights/`. Use `liftnet_plant_17.pt` for the example below. Each filename identifies the training dataset and seed. Replace `leaf.jpg` with an RGB image.

```bash
python predict.py --weights weights/liftnet_plant_17.pt \
  --image leaf.jpg --output runs/example
```

The output is `runs/example/mask.png`. LiftNet fits the image into a 352 × 352 canvas while preserving its aspect ratio. It removes the padding, resizes the probability map to the original dimensions and applies a threshold of 0.5.

### 3. Prepare the datasets

- Download `plantseg.zip` from [PlantSeg v7](https://zenodo.org/records/17719108) and extract it under `data/raw/`. The extracted `plantseg/` directory contains `images/` and `annotations/`.
- Download `Images of Original Leaves.zip` and `Labeled Images.zip` from [DADLPTL](https://zenodo.org/records/17273189). Place both ZIP files in `data/raw/dadlptl/` and keep them compressed.

```bash
python prepare.py --domain plant --raw data/raw/plantseg --output data/plant
python prepare.py --domain dad --raw data/raw/dadlptl --output data/dad
```

The fixed splits contain **317 training and 42 validation images** for PlantSeg and **112 training and 26 validation images** for DADLPTL. The original DADLPTL labels distinguish lesion pixels (170) from healthy tissue (255).

### 4. Score the checkpoints

Each command prints per-seed scores followed by their mean. Use `--device cuda` for BF16 inference or `--device cpu` for FP32. The first command measures segmentation on PlantSeg. The second also measures false positives on healthy DADLPTL tissue.

```bash
python predict.py --weights weights/liftnet_plant_{17,29,43}.pt \
  --data data/plant --device cuda

python predict.py --weights weights/liftnet_dad_{17,29,43}.pt \
  --data data/dad --labels "data/raw/dadlptl/Labeled Images.zip" --device cuda
```

For **PlantSeg → DADLPTL** transfer, apply the same PlantSeg checkpoints directly to the DADLPTL split.

```bash
python predict.py --weights weights/liftnet_plant_{17,29,43}.pt \
  --data data/dad --labels "data/raw/dadlptl/Labeled Images.zip" --device cuda
```

## Training

Download the [PVTv2-B4 initialization weights](https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b4.pth) to `weights/pvt_v2_b4.pth`. After preparing the datasets, run the six training jobs sequentially. Each run creates a new output directory.

```bash
for domain in plant dad; do
  for seed in 17 29 43; do
    python train.py --domain "$domain" --data "data/$domain" \
      --pretrained weights/pvt_v2_b4.pth --seed "$seed" \
      --output "runs/${domain}_${seed}"
  done
done
```

Each run saves its final weights as `checkpoint.pt`. Score the newly trained models with the same validation splits.

```bash
python predict.py --weights runs/plant_{17,29,43}/checkpoint.pt \
  --data data/plant --device cuda

python predict.py --weights runs/dad_{17,29,43}/checkpoint.pt \
  --data data/dad --labels "data/raw/dadlptl/Labeled Images.zip" --device cuda
```

We train for 20 epochs with AdamW, cosine learning rate decay and horizontal flips. The initial learning rates are 0.0001 for the encoder and 0.001 for the decoder. Each batch of 12 images uses two microbatches of six. The [loss](liftnet/optimization.py) combines binary cross-entropy and soft Dice at three scales with a separate Dice loss on the finest contour prediction.

## Validation results

This table compares **LiftNet** with eight other models. Each score is a percentage averaged over seeds 17, 29 and 43. Dice, IoU and boundary F1 use all 42 PlantSeg validation images. Small-lesion recall uses the four images that contain small lesions. Healthy-pixel FPR measures the fraction of healthy leaf pixels classified as lesions on the 26 DADLPTL validation images.

| Method | Dice ↑ | IoU ↑ | Boundary F1 ↑ | Small-lesion recall ↑ | Healthy-pixel FPR ↓ |
|---|---:|---:|---:|---:|---:|
| SEPNet | 73.143 | 60.849 | 36.685 | 34.524 | 1.0259 |
| ZoomNeXt | 63.706 | 50.063 | 21.702 | 16.865 | **0.2508** |
| UDTransNet | 58.073 | 44.244 | 15.554 | 11.508 | 1.9114 |
| FocalTransNet | 55.766 | 42.116 | 15.368 | 22.619 | 0.6678 |
| UKAN-CBAM | 50.787 | 37.380 | 14.413 | 14.286 | 0.5473 |
| UltraLight VM-UNet | 45.505 | 32.500 | 11.637 | 26.389 | 3.4363 |
| MHorUNet | 45.333 | 31.867 | 12.358 | 13.294 | 1.6960 |
| UltraLightCPS | 39.564 | 27.353 | 10.713 | 15.873 | 1.7336 |
| **LiftNet** | **74.045** | **61.964** | **38.237** | **39.286** | 0.5599 |
| **LiftNet rank** | **1** | **1** | **1** | **1** | **3** |
