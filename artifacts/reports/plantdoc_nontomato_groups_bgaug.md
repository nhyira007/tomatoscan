# PlantDoc non-tomato leaves, by whether the crop was trained on

Model: `artifacts/tflite/mobilenetv2_seed42_bgaug/c1_int8_ptq.tflite`  
Colour gate: as shipped  
Entropy check: active  
Counted as rejection: nothing beyond the usual checks

Every image here is a non-tomato leaf, so **shown a name** is the false-accept rate and every other column is a save.

| Group | n | Gate | Not-a-leaf | Confidence | Entropy | False accept |
|---|---:|---:|---:|---:|---:|---:|
| trained crops (bell pepper, potato) | 337 | 1.48% | 0.00% | 48.07% | 0.00% | **50.45%** |
| unseen crops (all others) | 1415 | 6.71% | 0.00% | 65.87% | 0.00% | **27.42%** |
