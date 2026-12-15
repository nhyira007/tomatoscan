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

## 9. Run order, and what Wednesday's chapters report
Every job on this machine is CPU bound — `tf.config.list_physical_devices('GPU')`
returns `[]` — so two trainings at once do not fail, they simply halve each
other's throughput. Everything is therefore queued rather than parallelised,
each pipeline detached with PowerShell `Start-Process` and gated on the one
before it:

| Pipeline | Work | Gate |
|---|---|---|
| A | Phase 2 evaluations, all three seeds | none, already running |
| B | Eleven-class seed 42 | none, already running |
| C | Phase 2 seed 2026, retrained to completion | A finished **and** B's training ended |
| D | Eleven-class seeds 1337 and 2026 | C finished |

Each gate has a cap (8 h for C, 24 h for D) so that a job which dies cannot
stall the queue indefinitely; D also proceeds, with a note in its log, if C
reports a failure rather than success.

**Wednesday's chapters report the eleven-class arm on seed 42 alone.** Seeds
1337 and 2026 cannot start until the Phase 2 rerun frees the cores, which puts
them at Tuesday evening at the earliest — feasible, but with no slack if
anything fails. A single seed is already enough to say whether the eleventh
class helps, so the arm is reported on seed 42 for the chapters and the
remaining seeds are added for the seminar when they land. Any single-seed figure
must be labelled as such in the text, since the two arms above it are
three-seed means.

`src.comparison_table` reads the per-seed eleven-class reports automatically, so
the final table picks the other seeds up with no edit once they exist. Its
leaf-check section (§4) is a single seed per arm by design, and now says so in
the generated file: that section measures the pipeline's decision rule, not the
model's accuracy, so it is not averaged the way the accuracy tables are.

## 10. The S24 Ultra sweep ran twice: an on-charger pilot, then a canonical rerun
The first S24 Ultra sweep was taken with the phone on the charger at 92-93% and
39.8-42.1 C, which is outside the controls Chapter 3 commits to (40-80% battery,
device cool, aeroplane mode). It is kept, in
`artifacts/reports/device/SM-S928U/`, as a **pilot**: `run_conditions.json`
records the actual battery level, temperature, power state and aeroplane-mode
setting, and the generated table labels the sweep "pilot, conditions as
recorded" rather than presenting it as protocol-compliant.

It is worth keeping and worth not quoting. Twelve of its eighteen combinations
were measured while the device reported **severe** thermal throttling, so the
EfficientNet-Lite0 and ResNet50 latencies understate the hardware by an unknown
margin. The MobileNetV2 rows, taken first while the phone was still only
"moderate", are the usable part.

The canonical sweep runs on battery and will land in a separate
`SM-S928U_canonical/` directory, so the two can never be read as one.
`run_device_benchmark_s24.ps1 -Canonical` refuses to measure anything unless the
phone is unplugged, between 40 and 80 percent, below 35 C and in aeroplane mode,
writing `run_conditions_REFUSED.json` naming the condition that failed. It also
re-reads battery and temperature at the end, because a sweep that began cool and
ended throttled is a different measurement.

### Two constraints that are not obvious
- `adb shell svc power stayon true` holds the screen awake **only while
  charging**. On battery the benchmark activity would be backgrounded mid-sweep
  and the suite would stop silently, so the script sets a 30 minute
  `screen_off_timeout` instead and restores the previous value afterwards.
- Aeroplane mode switches Wi-Fi off, which kills the wireless adb connection the
  unplugged sweep depends on. Wi-Fi has to be re-enabled by hand after aeroplane
  mode is turned on; Android permits that, and cellular and Bluetooth stay off,
  which is what the control is for.

## 11. The extra architectures are benchmarked without touching the Android code
Only MobileNetV2 was bundled in the app, so EfficientNet-Lite0 and ResNet50 could
not be measured on the phone. `TomatoClassifier.loadModelFile()` reads from
assets only — there is no path-based loader — so the models had to go into the
APK and the APK had to be rebuilt.

No Kotlin changed. `BenchmarkActivity` already accepts `--es model <asset>`, and
`TomatoClassifier.normalizationFor()` already selects CAFFE for an asset whose
name contains "resnet" and IMAGENET for one containing "efficientnet" or
"lite0", so the four new assets were named
`resnet50_c0_fp32.tflite`, `resnet50_c1_int8_ptq.tflite`,
`efficientnet_lite0_c0_fp32.tflite` and `efficientnet_lite0_c1_int8_ptq.tflite`
and each is preprocessed correctly by the code as it stands. MobileNetV2 keeps
the names `c0_fp32.tflite` and `c1_int8_ptq.tflite`, which the app itself loads
at runtime, so the shipping path is untouched.

The assets are copies of `artifacts/tflite/<arch>_seed42/`, verified identical
by SHA-1 for the two that were already present. They are not committed (the
repository excludes `*.tflite`), and they inflate the debug APK from 42 MB to
about 160 MB, so they belong in the benchmark build only and should be removed
from `android/app/src/main/assets/` before any release build.

## 12. The 11-class run wrote its training log into the baseline's log directory

Found while assembling the Phase 2 tables on 2026-12-14, with the 11-class
seed 42 training at epoch 26 of 40.

`configs/config_improved.yaml` redirects `paths.models`, `paths.tflite` and
`paths.reports` into `*/improved/` so the original run is never touched, but it
inherited `paths.artifacts: "artifacts"`, and `src/train.py` derived the log
directory from `paths.artifacts` rather than from a path of its own. The
11-class run is invoked without `--tag`, so its run name is also
`mobilenetv2_seed42`, and its `CSVLogger` and `TensorBoard` writer opened
`artifacts/logs/mobilenetv2_seed42/` — the 10-class baseline's log directory.

What this did and did not affect:

- `CSVLogger` is constructed with `append=True`, so the baseline's 50 epoch
  rows were **appended to, not replaced**. The file now describes two
  experiments with the epoch counter restarting in the middle.
- Nothing under `src/` reads `history.csv`; every metric in every report comes
  from the evaluation scripts and the per-run `run.json`. **No number reported
  anywhere in the thesis is affected.** The damage is confined to the
  training-curve record.
- The models, TFLite artefacts and reports were never at risk; those three
  paths were correctly redirected.

Three things were done rather than one, because the training was still live:

1. `src/train.py` now reads an optional `paths.logs`, falling back to the
   previous location when the key is absent. `configs/config.yaml` does not set
   it, so every existing run name and path is unchanged, and the Phase 2 seed
   2026 rerun (pipeline C) is unaffected.
2. `configs/config_improved.yaml` sets `logs: "artifacts/logs/improved"`, so
   11-class seeds 1337 and 2026 (pipeline D) write to their own directory. D
   had not started, so it never inherited the fault.
3. `fix_log_collision.sh` separates the two records for seed 42 after the
   training finishes. The live directory was deliberately left alone until
   then: moving a file that a `CSVLogger` or `TensorBoard` callback holds open
   can kill a run, and at epoch 26 that would have cost about five hours. The
   baseline's pristine `history.csv` was copied out of git to
   `history_baseline_10class.csv` first, so the clean record exists on disk
   independently of the fix.

The script tells the two runs' TensorBoard files apart by the writer pid in the
filename, not by whether git tracks them: one of the 11-class event files had
already been committed earlier that day, before the collision was noticed, so
git tracking is not a reliable test.

## 13. The canonical S24 Ultra sweep was blocked by temperature, twice

The S24 Ultra is borrowed, not owned, which is the governing constraint on this
measurement.

First attempt, 14 December: an on-charger pilot, kept as a pilot. All 18
combinations completed, with `run_conditions.json` recording the deviation
(92-93% charge, 39.8-42.1 C, on mains). Twelve of the eighteen were measured at
`thermal_status: severe`. The MobileNetV2 rows went first, while the status was
still `moderate`, and are the usable part; the EfficientNet-Lite0 and ResNet50
rows understate the hardware by an unknown margin and are **not quoted as
capability**.

Second attempt, 15 December: refused. The phone came back off the charger with
aeroplane mode on and the battery at 77%, inside the 40-80% window, but at
**38.7 C against the 35 C ceiling** and not yet falling, because the screen had
been awake. It had to leave before it could cool. No numbers were taken; the app
was uninstalled and wireless adb disconnected before it went.

Cooling is therefore the binding constraint on this device, not availability.
`run_s24_canonical_evening.ps1` exists so the next attempt does not depend on
anyone being free to wait: given a reachable adb address it installs the APK,
polls until all four conditions hold, runs the sweep, rebuilds the cross-device
table, uninstalls, and pushes. It uninstalls only when all 18 result files are
present, so an incomplete run leaves the app in place to be retried rather than
forcing a reinstall.

Connection is made with the cable for about 30 seconds (`adb tcpip 5555`, then
`adb connect <ip>:5555`, then unplug), not with the pairing-code flow. Wireless
debugging's pairing screen was not findable on this handset under One UI, and
the `tcpip` route needs no pairing code and survives the cable coming out.

What this means for Friday: the **Pixel 6 is the canonical device**, and the S24
Ultra is a secondary observation with its conditions stated. The two findings
that do not depend on thermal state, because they concern which delegate ran
rather than how fast it ran, stand either way:

- all six S24 GPU requests silently resolved to `cpu-xnnpack`, so its GPU and
  CPU rows are the same code path measured twice;
- the Pixel 6's GPU delegate genuinely ran, and its Tensor TPU via NNAPI gave
  the fastest figure in the whole table.

The newer and more expensive handset is the one that could not use its own
accelerators. That is a result about deployment fragility on real devices, and
it needs no canonical rerun to be reportable.
