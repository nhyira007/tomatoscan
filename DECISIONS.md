# Decisions taken without the user present

Overnight 13-14 December 2026. The user was asleep and asked that reasonable
decisions be taken and recorded rather than waited on.

## 1. Class 11 capped at 2,246 training images
All available material came to ~10,300 images (5,640 DTD + ~4,600 pepper and
potato). Used whole, Not_tomato_leaf would have been 39% of the training set and
3.2x the largest tomato class, making "say Not_tomato_leaf" the cheapest way for
the network to cut its loss. The cap equals the largest existing class
(Tomato___Tomato_Yellow_Leaf_Curl_Virus, 2,246), so imbalance stays at 8.6:1 -
exactly what it already was - and the existing class weighting handles it on
unchanged terms. Filled half from pepper/potato, half from DTD.
Recorded in: src/splits_improved.py module docstring.

## 2. Set (d) filtered by COCO label only, never by colour
Thresholding green fraction would have been the obvious way to drop plant-heavy
frames, but that is exactly what LeafGate.assess() computes. The test set would
have been guaranteed to be rejected and the measured rate would describe the
filter, not the gate. Labels only; then two 64-image samples reviewed by eye.
Recorded in: data/negatives/SOURCE.md.

## 3. No masks for DTD textures
Otsu on woven fabric returns a confident mask of nothing; compositing that onto
soil manufactures something that is neither texture nor leaf. Textures are
excluded from the mask cache, so make_dataset() leaves them untouched. Pepper
and potato leaves do get masks, so "tomato and not-tomato" still holds for
everything with a leaf in it.
Recorded in: src/segmentation.py build_cache(), data/negatives_train/SOURCE.md.

## 4. Pepper/potato sourced from the public mirror, not Kaggle
The brief assumed these were in data/raw from the original Kaggle download. They
were not - that download was tomato-only. Taken instead from
github.com/spMohanty/PlantVillage-Dataset, the upstream source the Kaggle
mirrors derive from. Same dataset, no credentials needed.
Recorded in: data/raw/NOT_TOMATO_SOURCE.md.

## 5. Phase 2 reported on two seeds first
Per the updated brief: seeds 42 and 1337 converted and evaluated immediately for
Friday; seed 2026 added when its training finishes. Means should be read as
two-seed means until then and are labelled as such in the report.

## 6. Phone benchmarks skipped for tonight
`adb devices` listed nothing attached at 01:45 on 14 December. Per the user's
instruction ("If the S24 Ultra is not connected, skip it and do everything
else"), item 3 is not started. The Pixel 6 results are untouched. Nothing about
the benchmark protocol has been changed, so item 3 can run unmodified once a
phone is plugged in.
