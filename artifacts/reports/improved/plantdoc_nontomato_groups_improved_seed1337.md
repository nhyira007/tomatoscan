# PlantDoc non-tomato leaves, by whether the crop was trained on

Model: `artifacts/tflite/improved/mobilenetv2_seed1337/c1_int8_ptq.tflite`  
Colour gate: loosened  
Entropy check: removed  
Counted as rejection: Not_tomato_leaf

Every image here is a non-tomato leaf, so **shown a name** is the false-accept rate and every other column is a save.

| Group | n | Gate | Not-a-leaf | Confidence | Entropy | False accept |
|---|---:|---:|---:|---:|---:|---:|
| trained crops (bell pepper, potato) | 337 | 0.30% | 51.04% | 33.83% | 0.00% | **14.84%** |
| unseen crops (all others) | 1415 | 0.14% | 59.29% | 32.72% | 0.00% | **7.84%** |
