<p align="center">
  <img src="docs/cover.jpg" width="100%" alt="LiftNet for tomato leaf disease segmentation. Leaf 051, its reference annotation and the predicted lesion.">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="#results"><b>Results</b></a> &nbsp; · &nbsp;
  <a href="#architecture"><b>Architecture</b></a> &nbsp; · &nbsp;
  <a href="docs/reproduction.md"><b>Training and evaluation</b></a>
</p>

**LiftNet** draws a pixel-level mask of diseased tissue in a tomato leaf photograph. It keeps fine detail as the image resolution decreases, then uses the predicted lesion boundary to control how neighboring regions share information.

## Quick start

Recreate the prediction on the cover with Python 3.12. This example uses a saved probability map from the DADLPTL validation run, so it works on a CPU with just NumPy, Pillow and OpenCV.

```bash
git clone https://github.com/eugritine/LiftNet.git
cd LiftNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt

python predict.py --image examples/leaf_051.png \
  --predictions examples/leaf_051.npz --output runs/demo
```

Open `runs/demo/overlay.png` to inspect the lesions in orange. The companion `mask.png` marks the same pixels in white at the input image size.

**For your own photographs**, [train LiftNet](docs/reproduction.md#train-liftnet) to create the checkpoint used below. The repository does not include trained weights.

```bash
python predict.py --image leaf.jpg \
  --weights runs/plant_17/checkpoint.pt --output runs/leaf
```

## Results

### Lesions along the leaf margin

<img src="docs/comparison.jpg" width="100%" alt="Four matching crops from DADLPTL. Each column shows the original photograph, the reference in green and predictions from SEPNet and LiftNet in orange.">

Both models used the same DADLPTL training and validation splits. On leaf 092, LiftNet follows the tapered tip more closely. Dice over the **whole photograph** rises from 55.62% with SEPNet to **78.74%** with LiftNet.

### PlantSeg

LiftNet ranked first on all four measures across 42 validation images. Compared with GBNet, it improved boundary F1 by **1.07 percentage points** and small-component recall by **1.59 points**.

| Method | Dice ↑ | IoU ↑ | BF1 ↑ | SCR ↑ |
|---|---:|---:|---:|---:|
| **LiftNet** | **74.045** | **61.964** | **38.237** | **39.286** |
| GBNet | 73.989 | 61.809 | 37.167 | 37.698 |
| SEPNet | 73.143 | 60.849 | 36.685 | 34.524 |
| ZoomNeXt | 63.706 | 50.063 | 21.702 | 16.865 |
| UDTransNet | 58.073 | 44.244 | 15.554 | 11.508 |
| FocalTransNet | 55.766 | 42.116 | 15.368 | 22.619 |
| UKAN-CBAM | 50.787 | 37.380 | 14.413 | 14.286 |
| UltraLight VM-UNet | 45.505 | 32.500 | 11.637 | 26.389 |
| MHorUNet | 45.333 | 31.867 | 12.358 | 13.294 |
| UltraLightCPS | 39.564 | 27.353 | 10.713 | 15.873 |

### Generalization from PlantSeg to DADLPTL

We applied the PlantSeg checkpoints directly to the 26 DADLPTL validation photographs. LiftNet achieved the highest Dice, IoU, boundary F1 and lesion-pixel recall.

| Method | Dice ↑ | IoU ↑ | BF1 ↑ | Recall ↑ | SCR ↑ | H-FPR ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **LiftNet** | **15.317** | **9.225** | **19.784** | **75.143** | 52.364 | 16.802 |
| SEPNet | 14.669 | 8.782 | 17.230 | 73.350 | 54.382 | **15.390** |
| GBNet | 13.609 | 8.061 | 18.841 | 69.841 | 49.463 | 17.779 |
| ZoomNeXt | 10.851 | 6.314 | 11.909 | 55.411 | 42.461 | 20.874 |
| UDTransNet | 7.141 | 4.108 | 7.881 | 28.654 | 24.023 | 16.941 |
| FocalTransNet | 6.737 | 3.745 | 9.669 | 50.226 | 48.184 | 41.007 |
| UKAN-CBAM | 6.218 | 3.443 | 6.813 | 52.252 | 43.737 | 41.633 |
| UltraLightCPS | 4.686 | 2.613 | 7.227 | 33.610 | 32.488 | 35.616 |
| MHorUNet | 3.497 | 1.936 | 9.011 | 55.798 | **55.394** | 68.206 |
| UltraLight VM-UNet | 2.965 | 1.636 | 6.698 | 50.809 | 37.173 | 67.466 |

Scores are percentages averaged over three runs. **BF1** measures boundary agreement. **SCR** measures recall of small connected lesions. **H-FPR** is the fraction of healthy tissue classified as diseased. [Metric definitions and evaluation commands](docs/reproduction.md#score-the-models)

## Architecture

<img src="docs/architecture.png" width="100%" alt="LiftNet architecture with a PVTv2-B4 encoder, three reconstruction stages and image-specific lesion and background prototypes.">

The [encoder](liftnet/pvt.py) extracts features at four resolutions. The [decoder](liftnet/model.py) stores the mean and local deviations of each 2 × 2 block. During reconstruction, a contour prediction limits feature exchange across the lesion margin.

The final stage [compares each location](liftnet/regions.py) with two groups of pixels from the same photograph, one inside the predicted lesion and one just outside it. Local RGB statistics refine the final mask.

---

Photographs and reference masks come from [K. Nazari, DADLPTL (2025)](https://doi.org/10.5281/zenodo.17273189), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example photograph is resized. The figures show cropped photographs with color overlays.

The encoder adapts [PVT v2](https://github.com/whai362/PVT/tree/v2) by Wang et al. under the [Apache 2.0 license](liftnet/PVT-LICENSE).
