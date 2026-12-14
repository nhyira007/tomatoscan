# data/raw/PlantVillage-Extra — pepper and potato leaves

Plant-leaf component of the `Not_tomato_leaf` class (class 11). The non-plant
component is `data/negatives_train/` (DTD textures); the test negatives are
`data/negatives/` (COCO), which are never trained on.

## Source

- **Repository:** https://github.com/spMohanty/PlantVillage-Dataset
- **Commit:** `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`
- **Path in repo:** `raw/color/`
- **Retrieved:** 14 December 2026
- **Method:** partial clone with sparse checkout, so only these five
  directories were ever materialised:

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git
cd PlantVillage-Dataset
git sparse-checkout set "raw/color/Pepper,_bell___Bacterial_spot" \
                        "raw/color/Pepper,_bell___healthy" \
                        "raw/color/Potato___Early_blight" \
                        "raw/color/Potato___Late_blight" \
                        "raw/color/Potato___healthy"
```

The GitHub Contents API was tried first and abandoned: it is limited to 60
unauthenticated requests per hour and the paginated listings for these five
classes need roughly 47, which the project had already exhausted on other
calls. `git` does not consume that quota.

## Why this source rather than Kaggle

The brief assumed these classes were already in `data/raw` from the original
Kaggle download. They were not — that download was the tomato subset only, so
`data/raw` held `PlantVillage-Tomato` and nothing else. This repository is the
upstream source from which the Kaggle PlantVillage mirrors are themselves
derived, so the images are the same ones the brief intended, obtained without
needing Kaggle credentials.

## Contents

| Class | Images |
|---|---:|
| Pepper_bell___Bacterial_spot | 997 |
| Pepper_bell___healthy | 1,477 |
| Potato___Early_blight | 1,000 |
| Potato___Late_blight | 1,000 |
| Potato___healthy | 152 |
| **Total** | **4,626** |

**No tomato directory from this repository is used, checked out, or present.**
The sparse-checkout specification names only the five directories above, and
`data/raw/PlantVillage-Extra` is verified to contain no path matching "tomato".
The project's tomato images continue to come solely from the original
`data/raw/PlantVillage-Tomato` download, and the ten tomato classes keep exactly
their original train/val/test assignment (enforced by
`assert_tomato_unchanged()` in `src/splits_improved.py`).

## Licence

PlantVillage is released for research use. Hughes, D.P., Salathé, M. (2015).
*An open access repository of images on plant health to enable the development
of mobile disease diagnostics.* arXiv:1511.08060.

No image is redistributed here — `data/` is excluded by `.gitignore`.

## Why pepper and potato specifically

They are the hardest honest negatives available: solanaceous crops photographed
in the same PlantVillage sessions, against the same uniform backgrounds, under
the same lighting, often with visually similar lesions. A `Not_tomato_leaf`
class trained only on textures and indoor scenes would learn "leaf vs not-leaf".
Trained on these as well, it must learn something closer to "tomato leaf vs
other leaf" — which is the distinction that actually fails in the field, where
709 of 1,752 non-tomato leaves were given a confident tomato diagnosis
(`artifacts/reports/leafgate_eval.md`, set c).
