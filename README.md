## Table 4. Tomato leaf lesion segmentation on PlantSeg and DADLPTL

Mean validation scores (%) over three seeds (17, 29, 43). The first four metrics use PlantSeg. The false positive rate (FPR) measures the fraction of healthy leaf pixels classified as lesions on DADLPTL.

| Method | Dice ↑ | IoU ↑ | Boundary F1 ↑ | Small-lesion recall ↑ | Healthy-pixel FPR ↓ |
|---|---:|---:|---:|---:|---:|
| SEPNet | 73.143 | 60.849 | 36.685 | 34.524 | 1.0259 |
| EHANet | 65.051 | 51.824 | 26.300 | **41.667** | 1.4628 |
| ZoomNeXt | 63.706 | 50.063 | 21.702 | 16.865 | **0.2508** |
| UDTransNet | 58.073 | 44.244 | 15.554 | 11.508 | 1.9114 |
| FocalTransNet | 55.766 | 42.116 | 15.368 | 22.619 | 0.6678 |
| UKAN-CBAM | 50.787 | 37.380 | 14.413 | 14.286 | 0.5473 |
| UltraLight VM-UNet | 45.505 | 32.500 | 11.637 | 26.389 | 3.4363 |
| MHorUNet | 45.333 | 31.867 | 12.358 | 13.294 | 1.6960 |
| UltraLightCPS | 39.564 | 27.353 | 10.713 | 15.873 | 1.7336 |
| **LiftNet (ours)** | **74.045** | **61.964** | **38.237** | 39.286 | 0.5599 |
| **LiftNet rank** | **1** | **1** | **1** | **2** | **3** |
