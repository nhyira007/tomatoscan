# Project status — 18 August 2026

Working state of the MEng thesis project, written so that work can resume from a
fresh session without reconstructing context from conversation history.

---

## Deliverables

| File | Contents |
|---|---|
| **`TomatoScan_Thesis_Full.docx`** | **All five chapters merged, ~25,000 words** |
| `Scope_Amendments_Ch1_Ch3.docx` | Edits to apply to Ch1/Ch3 — **not yet applied** |
| `Chapter_3_Methodology.docx` | ~7,600 words |
| `Chapter_4_Results.docx` | ~4,000 words, 11 tables |
| `Chapter_5_Discussion.docx` | ~3,900 words |
| `colab_resnet50.ipynb` | ResNet50 on free GPU; needs `PlantVillage-Tomato.zip` in Drive |
| `PlantVillage-Tomato.zip` | On Desktop, 248.6 MB, for the Colab upload |
| **`ANDROID_APP.md`** | **The application: build, architecture, decisions, defects fixed, harness usage** |

The Android application is a deliverable in its own right (Objective 4):
2,251 lines of Kotlin across 13 files, 8 layouts, 20 drawables, a working debug
APK at 42.4 MB. It is documented separately in `ANDROID_APP.md` rather than
summarised here.

**Chapters 1 and 2 inside the merged file are the UNAMENDED originals.** Until
`Scope_Amendments_Ch1_Ch3.docx` is applied, Chapter 1 promises a stratified
device sample and a Ghanaian field set that Chapter 4 does not deliver. That
internal contradiction is the highest-priority outstanding item.

---

## Environment

| Thing | Where |
|---|---|
| Python venv (3.11.9) | `.venv/` — TensorFlow 2.16.1, Keras 3.15.1, keras-hub 0.31.0 |
| JDK 17 | `C:\Users\USER\.jdks\jdk-17.0.20+8` (pinned in `android/gradle.properties`) |
| Android SDK | `C:\Users\USER\Android\Sdk` — deliberately NOT under AppData |
| Gradle 8.7 | scratchpad tools dir; use `--max-workers 1` while training runs |
| Test device | Pixel 6 (oriole), API 37 |

Run Python with `.venv\Scripts\python.exe` — system default is 3.14, which
TensorFlow does not support.

---

## Results — all measured, all in `artifacts/reports/`

### MobileNetV2, 3 seeds, complete

| Config | Accuracy | Macro-F1 | ECE | Size |
|---|---|---|---|---|
| FP32 | 96.20% ± 0.23 | 95.93% ± 0.17 | 0.1095 | 8.51 MB |
| INT8 PTQ | 95.22% ± 0.28 | 94.44% ± 0.40 | 0.1189 | 2.60 MB |

Quantization costs 0.98 points; significant under McNemar in 2 of 3 seeds
(Bonferroni α = 0.0033, 15 comparisons). Between-seed comparisons at equal
precision are all non-significant, so seeds are interchangeable. Conversion
fidelity: FP32 100% agreement; INT8 92.8–94.2%, all fully integer.

### On-device benchmark, Pixel 6, six delegate combinations

| Model | Delegate | Median | p95 | Peak MB | Load ms |
|---|---|---|---|---|---|
| FP32 | CPU (XNNPACK) | 24.4 | 25.5 | 131 | 45 |
| FP32 | NNAPI | 23.2 | 25.1 | 117 | 76 |
| FP32 | GPU | 7.0 | 7.6 | 256 | 507 |
| INT8 | CPU (XNNPACK) | 8.0 | 8.7 | 173 | 33 |
| INT8 | GPU | 7.3 | 8.2 | 128 | 639 |
| **INT8** | **NNAPI** | **2.3** | **4.2** | **107** | 1760 |

Quantization gives 3.1× on CPU but 10.1× on the accelerator — integer
conversion is the precondition for acceleration, not a size optimisation.
Delegate dispatch was non-deterministic and the runtime deadlocked three times
in native code on differing combinations.

### Background perturbation, 3 seeds × 2 configs, full test set

Leaf pixels untouched; only background replaced. Drop in points:

| Background | FP32 | INT8 | INT8 − FP32 | Seeds agreeing |
|---|---|---|---|---|
| Uniform grey | −29.12 | −32.61 | **+3.48** | 3/3 |
| Random noise | −41.13 | −45.13 | **+4.00** | 3/3 |
| Soil texture | −44.15 | −41.97 | **−2.18** | 3/3 |
| Foliage texture | −41.84 | −38.24 | **−3.60** | 3/3 |

Quantization increases sensitivity to synthetic backgrounds, decreases it to
naturalistic ones. Consistent across every seed. Field backgrounds are soil and
foliage, so the deployment-relevant direction is favourable.

### PlantDoc out-of-distribution, 726 images, 9 classes

| | Value |
|---|---|
| PlantVillage | 95.71% |
| **PlantDoc** | **26.61% ± 0.89** |
| **Gap** | **−69.1 points** |
| Macro recall | 0.203 (chance 0.111) |
| Confidence separation (correct − wrong) | **0.060** |

Per-class recall collapses unevenly: early blight 0.691 and late blight 0.573
survive; **healthy scores 0.000 out of 62 images**; mosaic virus 0.000. Mean
confidence on wrong predictions is 0.627, above the 0.60 abstention threshold —
the safety mechanism does not function out of distribution.

Limits: Target Spot absent from PlantDoc (9-class figures); spider mites n=2,
reported as n rather than a percentage.

### EfficientNet-Lite0 — training COMPLETE, all three seeds

| Seed | Val macro-F1 | Epochs |
|---|---|---|
| 42 | 0.9689 | 40 (full schedule) |
| 1337 | 0.9696 | 36 (early stopped) |
| 2026 | 0.9660 | 40 (full schedule) |
| **Mean ± SD** | **0.9682 ± 0.0019** | — |

**EfficientNet-Lite0 beats MobileNetV2 by 1.58 points** (0.9682 vs 0.9524) at
3,425,834 parameters against 2,270,794. The margin is roughly eight times the
seed-to-seed standard deviation of either architecture, so it is a real
architectural difference rather than run-to-run variation.

Two of three seeds ran the full 40-epoch schedule without early stopping, so the
figure understates what a longer schedule would give. The ceiling is a
limitation to state, and it is conservative in the direction that disfavours the
better model.

Conversion, evaluation, perturbation and PlantDoc pipeline running at time of
writing: `run_efficientnet_pipeline.py`, logs in `effnet_pipeline.log`.

### ResNet50 — training on Colab

Running in the candidate's Colab session using `colab_resnet50.ipynb`. Three
seeds, roughly 1–2 hours each on a T4. Returns `resnet50_models.zip` for local
conversion, so every artefact in the study passes through the same conversion
path and verification.

---

## Outstanding

| Item | Owner | Priority |
|---|---|---|
| Apply `Scope_Amendments_Ch1_Ch3.docx` | user | **highest — resolves a contradiction** |
| Finish ResNet50 on Colab | user | in progress |
| EfficientNet conversion + evaluation | machine | **running now** |
| C3 pruning | machine | ~5 hrs, queue after the above |
| Update Ch4 §4.2.2/§4.2.3, §4.3, §4.5 and Table 5.1 | both | after results land |
| Add the Windows/Linux path finding to Ch3 §3.10.2 | user | a fourth portability result |
| Insert Table of Contents in Word | user | References → Table of Contents |
| Add Singh et al. (2020) to references | user | cited in Ch3–5, not yet listed |
| Rewrite Ch5 in the candidate's voice | user | examiner probes this chapter hardest |

`COLAB_UPLOAD` on the Desktop holds everything needed for the Colab run:
the notebook, `data.py`, `train.py`, `config.yaml`, the corrected `splits.json`,
and `PlantVillage-Tomato.zip`.

---

## Decisions taken, with reasons

1. **No Ghanaian field set** — not collectable in the timeline. OOD evaluation
   re-specified against PlantDoc. Revisit if the deadline proves distant; it is
   the single biggest strengthener available.
2. **Single device** — minimum-viable-spec claim withdrawn, replaced with a
   headroom analysis (every configuration clears 500 ms by at least 20×).
3. **C2 (QAT) infeasible** — tfmot 0.8.0 cannot quantize a model nested inside
   another model, independent of Keras version. Reported as attempted, not
   omitted.
4. **ResNet50 on Colab GPU** — 3–7 days locally versus one afternoon. It is the
   only conventional convolutional architecture, so without it the Section 2.8.1
   quantization-sensitivity prediction has no control group.
5. **EfficientNet-Lite0 from KerasHub**, not TF Hub — the tfhub.dev module is
   TF1-format and cannot be fine-tuned at all.
6. **Single-device results are NOT to be presented as three tiers.** This was
   asked and declined as fabrication; the honest reframing in the amendments
   document was adopted instead.

---

## Decisions that must not be quietly reversed

1. **`artifacts/splits.json` is written once and never regenerated.** Every
   architecture, seed and evaluation reads it. Regenerating makes results
   incomparable and nothing in the pipeline would report the error.
2. **EfficientNet-Lite0 uses ImageNet mean/std, NOT [-1,1].** The KerasHub
   checkpoint declares this in its own preprocessor config. `src/data.py` and
   `ImagePreprocessor.kt` both implement it. Reverting one without the other
   yields an app that runs and misclassifies.
3. **TFLite conversion goes via SavedModel export.** `from_keras_model` crashes
   in MLIR on Keras 3 nested models.
4. **Chapter 5 states the system is not fit for deployment.** That is the honest
   reading of a 69-point gap and should not be softened.

---

## Traps already hit

- **EfficientNet-Lite0 from tfhub.dev** cannot be fine-tuned (TF1 Hub format).
- **Android build needs JDK 17** — Android Studio bundles Java 25, which
  Gradle 8.7's Kotlin compiler cannot parse.
- **The Android SDK once vanished from `%LOCALAPPDATA%`** — hence the relocation.
- **Benchmark harness:** TFLite delegates deadlock intermittently in native code,
  on different delegates between runs. A JNI hang cannot be cancelled from
  Kotlin — `withTimeoutOrNull` does not fire. `run_device_benchmark.ps1`
  isolates each combination in its own process. Keep the screen awake with
  `adb shell svc power stayon true` or the activity is backgrounded mid-run.
- **Benchmark output goes to internal storage**, retrieved with
  `adb exec-out run-as gh.ug.tomatoscan cat files/<name>`. Android 11+ makes
  `Android/data` unreadable to adb, so `adb pull` does not work.
- **Large downloads fail on this connection.** PlantDoc's archive timed out;
  `src/plantdoc.py` fetches file by file with per-request retries and resumes.
- **Word auto-numbering breaks on merge** — Chapter 5's guidelines use literal
  numerals for that reason.
- **A manifest written on Windows is unusable on Linux.** `str(Path)` yields
  backslashes; on Linux a backslash is an ordinary filename character, so
  TensorFlow looks for a file literally named `data\raw\PlantVillage-Tomato\...`
  and reports it missing — at the first training batch, not at load time.
  `src/data.py` now writes `Path.as_posix()`, and the existing manifest was
  normalised in place (15,997 paths; separator characters only, the split is
  unchanged). This surfaced when ResNet50 was first launched on Colab.
  **The verification cell in the Colab notebook originally normalised paths
  before checking them, so it passed while training failed.** A check must
  exercise the same strings the consumer does; it has been rewritten to.
  Worth recording in Chapter 3 Section 3.10.2 as a fourth portability finding.
