# Original vs background replacement vs eleventh class

MobileNetV2, INT8 post-training quantisation, the configuration the app ships. Each arm differs from the one above by one change; hyperparameters are identical throughout. Values are the mean across seeds with half-range after ±, and the seed count in brackets where fewer than three were available.

Arm C's PlantVillage and PlantDoc figures cover the 2,398 tomato test images only. A tomato image that arm C labels `Not_tomato_leaf` is counted **wrong**, not abstained: the app refuses to name a disease the leaf really has.

## 1. PlantVillage test split (in-distribution)

| Arm | Accuracy | Macro F1 |
|---|---:|---:|
| A. original | 95.22% ±0.27 | 0.9444 ±0.0039 |
| B. + background replacement | 92.56% ±0.92 | 0.9109 ±0.0119 |
| C. + background + 11th class | 92.45% ±0.21 | 0.9126 ±0.0032 |

## 2. Background perturbation (accuracy with the leaf kept, the background replaced)

| Arm | Unperturbed | Uniform | Noise | Soil | Foliage | Worst drop |
|---|---:|---:|---:|---:|---:|---:|
| A. original | 95.25% ±0.19 | 62.64% ±2.03 | 50.12% ±3.29 | 53.28% ±2.77 | 57.01% ±2.31 | -45.13 pp |
| B. + background replacement | 92.42% ±1.03 | 90.01% ±1.49 | 86.81% ±0.96 | 90.91% ±1.46 | 91.39% ±1.21 | -5.62 pp |
| C. + background + 11th class | 92.28% ±0.19 | 89.09% ±0.42 | 87.28% ±1.34 | 91.20% ±0.71 | 91.28% ±0.69 | -5.00 pp |

## 3. PlantDoc tomato subset (out-of-distribution, 726 field photographs)

| Arm | Accuracy | Macro recall |
|---|---:|---:|
| A. original | 27.04% ±0.69 | 20.57% ±0.12 |
| B. + background replacement | 31.31% ±2.34 | 24.55% ±1.93 |
| C. + background + 11th class | 25.57% ±1.17 | 19.61% ±0.67 |

## 4. The leaf check, as the app runs it

Percentage of each set shown a tomato disease name. For sets c and d every name shown is a false accept, so lower is better; for sets a and b a name is wanted, so higher is better.

Unlike the tables above, **this section is a single seed per arm**, not a mean: the leaf check is run once per arm because it measures the pipeline's decision rule rather than the model's accuracy. The seed used is the first available of 42, 1337, 2026.

| Set | A. original | B. background | C. + 11th class |
|---|---:|---:|---:|
| a. PlantVillage test split | 83.03% | 79.86% | 70.59% |
| b. PlantDoc tomato subset | 51.79% | 37.47% | 27.82% |
| c. PlantDoc non-tomato leaves | 40.47% | 31.85% | 12.44% |
| d. Non-plant negatives | 18.00% | 4.80% | 1.00% |

Arm C runs the loosened rule: colour gate 0.02 green / 0.05 plant-hue (shipped: 0.18 / 0.45), entropy check removed, a `Not_tomato_leaf` prediction counted as a rejection.


## 5. PlantDoc non-tomato, trained crops vs unseen crops

| Group | n | A. original | B. background-only | C. + 11th class | of which sent to `Not_tomato_leaf` (C) |
|---|---:|---:|---:|---:|---:|
| trained crops (bell pepper, potato) | 337 | 59.94% | 50.45% | 18.40% | 54.01% |
| unseen crops (all others) | 1415 | 35.83% | 27.42% | 11.02% | 60.35% |

False accept is the share shown a tomato disease name; no image in either group is a tomato leaf. Arms A and B have no eleventh class, so their rejections come entirely from the colour gate and the confidence threshold.

