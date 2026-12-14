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

## 7. Phase 2 seed 2026 is retrained to completion; the checkpoint result is interim
At 03:15 on 14 December a session teardown killed every background job. Phase 2
seed 2026 was at epoch 28 of 40 in stage 2, with `best.keras` holding the epoch
27 checkpoint (val macro-F1 0.9196). Phase 2 evaluation was midway through, and
the eleven-class run had not started.

Overnight, with no one to ask, the compute went to the eleven-class experiment
instead: retraining seed 2026 costs about four hours, the same as that entire
experiment, and seeds 42 and 1337 already agreed to within 0.0017 (0.9266 and
0.9232). The epoch-27 checkpoint was converted and evaluated so the Phase 2
table had a third seed.

**Nhyira has since asked for seed 2026 to be retrained to completion (40
epochs), and that is what now stands.** The epoch-27 numbers are interim only.
They are kept until the full run replaces them, and are marked as interim
wherever they appear; when the rerun finishes, its reports take the canonical
file names and the interim ones move to
`artifacts/reports/interrupted_epoch27/`, whose README states plainly that
nothing in it is to be quoted as a result. The interrupted Keras and TFLite
files move to sibling directories suffixed `.interrupted-epoch27`, so the
interruption stays on record without any risk of a stale file being read as the
real one.

### Why it is queued rather than run alongside
The eleven-class seed 42 training has priority and must not be slowed. This
machine has **no GPU** — `tf.config.list_physical_devices('GPU')` returns `[]`
and every run so far has been on CPU, at roughly 1 s/step — so the two
trainings would not contend for GPU memory, they would contend for CPU cores,
and each would take about twice as long. There is no configuration in which
running them together is free. Seed 2026 therefore waits for
`artifacts/models/improved/mobilenetv2_seed42/run.json`, which `src.train`
writes only after its last epoch, and also for pipeline A to finish, because
pipeline A reads seed 2026's `best.keras` and training would overwrite it
mid-conversion. The wait has an 8 hour cap so a dead job cannot stall the rerun
indefinitely.

Until the rerun lands, the Phase 2 claim rests on seeds 42 and 1337, which ran
to completion at 40 and 38 epochs.

## 8. Background jobs are now started detached
The overnight jobs were launched with `nohup ... &` from the Bash tool, and all
of them died when the Claude Code process exited. They are now started with
PowerShell `Start-Process -WindowStyle Hidden`, which puts them outside that
process tree and lets them survive a session restart.
