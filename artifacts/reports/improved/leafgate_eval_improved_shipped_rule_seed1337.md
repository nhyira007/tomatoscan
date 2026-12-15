# LeafGate and abstention evaluation

Model: `artifacts/tflite/improved/mobilenetv2_seed1337/c1_int8_ptq.tflite`  
Thresholds (colour gate unchanged): green 0.18, plant-hue 0.45, confidence 0.60, entropy 0.80  
Counted as a rejection: a prediction of `Not_tomato_leaf`  
Gate input: centre-cropped square at native resolution, as traced through CameraFragment -> ClassificationViewModel  
Decision order: gate -> not-a-tomato-leaf -> confidence -> entropy

## Where each image is stopped

| Set | n | Gate | Not-a-leaf | Confidence | Entropy | Shown a name |
|---|---:|---:|---:|---:|---:|---:|
| a. PlantVillage test split | 2880 | 9.65% | 11.35% | 14.41% | 0.00% | **64.58%** |
| b. PlantDoc tomato subset | 726 | 1.79% | 30.44% | 47.52% | 0.00% | **20.25%** |
| c. PlantDoc non-tomato leaves | 1752 | 5.71% | 53.42% | 31.96% | 0.00% | **8.90%** |
| d. Non-plant negatives | 500 | 63.20% | 32.80% | 3.80% | 0.00% | **0.20%** |

## Accuracy on images that were shown a name

| Set | Shown | Correct | Accuracy |
|---|---:|---:|---:|
| a. PlantVillage test split | 1860 | 1811 | 0.9737 |
| b. PlantDoc tomato subset | 147 | 75 | 0.5102 |

## Checks taken independently (share of images that reached the model)

| Set | Reached model | Below confidence | Above entropy | Both |
|---|---:|---:|---:|---:|
| a. PlantVillage test split | 2602 | 17.26% | 0.96% | 0.96% |
| b. PlantDoc tomato subset | 713 | 68.44% | 12.62% | 12.62% |
| c. PlantDoc non-tomato leaves | 1652 | 57.20% | 14.41% | 14.41% |
| d. Non-plant negatives | 184 | 44.02% | 11.41% | 11.41% |

## Gate rejections per class — a. PlantVillage test split

| Class | n | Gate-rejected | % |
|---|---:|---:|---:|
| Tomato___Bacterial_spot | 319 | 3 | 0.94% |
| Tomato___Early_blight | 150 | 9 | 6.00% |
| Tomato___Late_blight | 285 | 81 | 28.42% |
| Tomato___Leaf_Mold | 143 | 5 | 3.50% |
| Tomato___Septoria_leaf_spot | 265 | 25 | 9.43% |
| Tomato___Spider_mites_Two-spotted_spider_mite | 252 | 0 | 0.00% |
| Tomato___Target_Spot | 210 | 0 | 0.00% |
| Tomato___Tomato_mosaic_virus | 56 | 4 | 7.14% |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 481 | 2 | 0.42% |
| Tomato___healthy | 237 | 1 | 0.42% |
| Not_tomato_leaf | 482 | 148 | 30.71% |

## Gate rejections per class — b. PlantDoc tomato subset

| Class | n | Gate-rejected | % |
|---|---:|---:|---:|
| Tomato___Bacterial_spot | 105 | 3 | 2.86% |
| Tomato___Early_blight | 84 | 0 | 0.00% |
| Tomato___Late_blight | 110 | 1 | 0.91% |
| Tomato___Leaf_Mold | 85 | 1 | 1.18% |
| Tomato___Septoria_leaf_spot | 149 | 7 | 4.70% |
| Tomato___Spider_mites_Two-spotted_spider_mite | 2 | 0 | 0.00% |
| Tomato___Tomato_mosaic_virus | 54 | 0 | 0.00% |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 75 | 0 | 0.00% |
| Tomato___healthy | 62 | 1 | 1.61% |
