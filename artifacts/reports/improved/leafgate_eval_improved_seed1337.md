# LeafGate and abstention evaluation

Model: `artifacts/tflite/improved/mobilenetv2_seed1337/c1_int8_ptq.tflite`  
Thresholds (colour gate loosened): green 0.02, plant-hue 0.05, confidence 0.60, entropy check REMOVED  
Counted as a rejection: a prediction of `Not_tomato_leaf`  
Gate input: centre-cropped square at native resolution, as traced through CameraFragment -> ClassificationViewModel  
Decision order: gate -> not-a-tomato-leaf -> confidence (entropy check removed)

## Where each image is stopped

| Set | n | Gate | Not-a-leaf | Confidence | Entropy | Shown a name |
|---|---:|---:|---:|---:|---:|---:|
| a. PlantVillage test split | 2880 | 2.64% | 13.82% | 15.21% | 0.00% | **68.33%** |
| b. PlantDoc tomato subset | 726 | 0.14% | 31.13% | 48.35% | 0.00% | **20.39%** |
| c. PlantDoc non-tomato leaves | 1752 | 0.17% | 57.71% | 32.93% | 0.00% | **9.19%** |
| d. Non-plant negatives | 500 | 6.00% | 86.00% | 7.60% | 0.00% | **0.40%** |

## Accuracy on images that were shown a name

| Set | Shown | Correct | Accuracy |
|---|---:|---:|---:|
| a. PlantVillage test split | 1968 | 1917 | 0.9741 |
| b. PlantDoc tomato subset | 148 | 76 | 0.5135 |

## Checks taken independently (share of images that reached the model)

| Set | Reached model | Below confidence | Above entropy | Both |
|---|---:|---:|---:|---:|
| a. PlantVillage test split | 2804 | 16.87% | 0.00% | 0.00% |
| b. PlantDoc tomato subset | 725 | 68.28% | 0.00% | 0.00% |
| c. PlantDoc non-tomato leaves | 1749 | 57.06% | 0.00% | 0.00% |
| d. Non-plant negatives | 470 | 45.11% | 0.00% | 0.00% |

## Gate rejections per class — a. PlantVillage test split

| Class | n | Gate-rejected | % |
|---|---:|---:|---:|
| Tomato___Bacterial_spot | 319 | 0 | 0.00% |
| Tomato___Early_blight | 150 | 0 | 0.00% |
| Tomato___Late_blight | 285 | 0 | 0.00% |
| Tomato___Leaf_Mold | 143 | 0 | 0.00% |
| Tomato___Septoria_leaf_spot | 265 | 0 | 0.00% |
| Tomato___Spider_mites_Two-spotted_spider_mite | 252 | 0 | 0.00% |
| Tomato___Target_Spot | 210 | 0 | 0.00% |
| Tomato___Tomato_mosaic_virus | 56 | 0 | 0.00% |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 481 | 0 | 0.00% |
| Tomato___healthy | 237 | 0 | 0.00% |
| Not_tomato_leaf | 482 | 76 | 15.77% |

## Gate rejections per class — b. PlantDoc tomato subset

| Class | n | Gate-rejected | % |
|---|---:|---:|---:|
| Tomato___Bacterial_spot | 105 | 0 | 0.00% |
| Tomato___Early_blight | 84 | 0 | 0.00% |
| Tomato___Late_blight | 110 | 0 | 0.00% |
| Tomato___Leaf_Mold | 85 | 0 | 0.00% |
| Tomato___Septoria_leaf_spot | 149 | 1 | 0.67% |
| Tomato___Spider_mites_Two-spotted_spider_mite | 2 | 0 | 0.00% |
| Tomato___Tomato_mosaic_virus | 54 | 0 | 0.00% |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 75 | 0 | 0.00% |
| Tomato___healthy | 62 | 0 | 0.00% |
