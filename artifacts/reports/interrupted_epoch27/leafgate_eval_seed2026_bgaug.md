# LeafGate and abstention evaluation

Model: `artifacts/tflite/mobilenetv2_seed2026_bgaug/c1_int8_ptq.tflite`  
Thresholds (colour gate unchanged): green 0.18, plant-hue 0.45, confidence 0.60, entropy 0.80  
Gate input: centre-cropped square at native resolution, as traced through CameraFragment -> ClassificationViewModel  
Decision order: gate -> confidence -> entropy

## Where each image is stopped

| Set | n | Gate | Not-a-leaf | Confidence | Entropy | Shown a name |
|---|---:|---:|---:|---:|---:|---:|
| a. PlantVillage test split | 2398 | 5.42% | 0.00% | 15.76% | 0.00% | **78.82%** |
| b. PlantDoc tomato subset | 726 | 1.79% | 0.00% | 62.53% | 0.00% | **35.67%** |
| c. PlantDoc non-tomato leaves | 1752 | 5.71% | 0.00% | 62.96% | 0.00% | **31.34%** |
| d. Non-plant negatives | 500 | 63.20% | 0.00% | 33.20% | 0.00% | **3.60%** |

## Accuracy on images that were shown a name

| Set | Shown | Correct | Accuracy |
|---|---:|---:|---:|
| a. PlantVillage test split | 1890 | 1837 | 0.9720 |
| b. PlantDoc tomato subset | 259 | 121 | 0.4672 |

## Checks taken independently (share of images that reached the model)

| Set | Reached model | Below confidence | Above entropy | Both |
|---|---:|---:|---:|---:|
| a. PlantVillage test split | 2268 | 16.67% | 1.19% | 1.19% |
| b. PlantDoc tomato subset | 713 | 63.67% | 15.29% | 15.29% |
| c. PlantDoc non-tomato leaves | 1652 | 66.77% | 21.00% | 21.00% |
| d. Non-plant negatives | 184 | 90.22% | 52.17% | 52.17% |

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
