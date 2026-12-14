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

## 7. Phase 2 seed 2026 is reported from its interrupted checkpoint
At 03:15 on 14 December a session teardown killed every background job. Phase 2
seed 2026 was at epoch 28 of 40 in stage 2, with `best.keras` holding the epoch
27 checkpoint (val macro-F1 0.9196). Phase 2 evaluation was midway through, and
the eleven-class run had not started.

Retraining seed 2026 from scratch costs about four hours, which is the same
compute as the entire eleven-class experiment — an experiment that had not yet
begun and which the brief asks for. Seeds 42 and 1337 had already produced
0.9266 and 0.9232, a half-range of 0.0017, so a third replicate of an effect
that consistent adds very little, while the eleven-class arm adds a whole
condition to the comparison.

So the eleven-class run was given the compute, and seed 2026 is converted and
evaluated from its epoch-27 checkpoint. **It is labelled throughout as
interrupted at epoch 27 of 40, not early-stopped**, and should be described that
way in the thesis. Seeds 42 and 1337 ran to completion (40 and 38 epochs) and
are the two that carry the Phase 2 claim; seed 2026 is supporting evidence, and
its slightly lower figure is partly an artefact of stopping early rather than a
seed effect.

If time allows before the seminar, rerunning seed 2026 to completion would
remove the asterisk. Nothing else depends on it.

## 8. Background jobs are now started detached
The overnight jobs were launched with `nohup ... &` from the Bash tool, and all
of them died when the Claude Code process exited. They are now started with
PowerShell `Start-Process -WindowStyle Hidden`, which puts them outside that
process tree and lets them survive a session restart.
