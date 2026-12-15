# PlantDoc non-tomato leaves, by whether the crop was trained on

Model: `artifacts/tflite/improved/mobilenetv2_seed2026/c1_int8_ptq.tflite`  
Colour gate: loosened  
Entropy check: removed  
Counted as rejection: Not_tomato_leaf

Every image here is a non-tomato leaf, so **shown a name** is the false-accept rate and every other column is a save.

| Group | n | Gate | Not-a-leaf | Confidence | Entropy | False accept |
|---|---:|---:|---:|---:|---:|---:|
| trained crops (bell pepper, potato) | 337 | 0.30% | 53.12% | 31.45% | 0.00% | **15.13%** |
| unseen crops (all others) | 1415 | 0.14% | 59.65% | 29.12% | 0.00% | **11.10%** |
