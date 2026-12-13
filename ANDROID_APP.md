# TomatoScan Android application

Implementation notes for the deployed application (Objective 4, Section 1.4.2;
design rationale in Chapter 3 Section 3.7).

Package `gh.ug.tomatoscan` · minSdk 24 · targetSdk 34 · Kotlin ·
2,251 lines across 13 source files · debug APK 42.4 MB.

---

## Building and installing

```
cd android
set JAVA_HOME=C:\Users\USER\.jdks\jdk-17.0.20+8
gradle assembleDebug --no-daemon
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

JDK 17 is mandatory and is pinned in `gradle.properties`. Android Studio bundles
Java 25, whose version string Gradle 8.7's embedded Kotlin compiler cannot parse;
it fails with `IllegalArgumentException: 25.0.2` before compiling anything.

Add `--max-workers 1` while model training is running, or the build starves the
training process and both slow to a crawl.

---

## Source layout

```
app/src/main/java/gh/ug/tomatoscan/
├── TomatoScanApplication.kt        15   Application entry point
├── domain/
│   ├── TomatoClassifier.kt        306   Interpreter, delegates, benchmarking
│   ├── ImagePreprocessor.kt       188   Normalisation, YUV conversion, EXIF
│   ├── LeafGate.kt                129   Out-of-distribution rejection
│   ├── DiseaseInfo.kt             238   Treatment guidance, ten classes
│   ├── ScanHistory.kt             124   On-device scan record
│   └── ModelChoice.kt              54   Runtime model switching
├── ui/
│   ├── CameraFragment.kt          462   Live classification, gallery, results
│   ├── HomeFragment.kt            221   Landing screen
│   ├── ClassificationViewModel.kt 119   State, gate integration
│   ├── Sheets.kt                  130   Guidance and history bottom sheets
│   └── MainActivity.kt             64   Single-activity host, splash
└── benchmark/
    └── BenchmarkActivity.kt       201   Latency/memory/thermal harness
```

Plus 8 layouts, 20 vector drawables, 3 values files, and 6 Plus Jakarta Sans
weights (SIL OFL, licence shipped in assets).

---

## What the application does

**Home** establishes what the app is before handing the user a camera: brand,
one primary action, recent scans, the ten classes it can identify read from
`labels.txt`, and a provenance panel showing the model actually running with its
measured accuracy. A toggle switches between INT8 and FP32 at runtime.

**Scan** is a full-bleed camera with a corner-bracket reticle marking the centre
square — which is exactly the region `ImagePreprocessor.centreCropSquare` crops
and classifies, so the viewfinder does not overstate what the model sees.
Results appear on a dark card over the feed with a severity accent, confidence
meter, runner-up classes, and a telemetry chip showing latency, the delegate
that actually initialised, and the normalised entropy of the full distribution.

**Guidance** opens from the result card: urgency band, symptoms to confirm the
diagnosis against, concrete actions, how the disease spreads, and the full
ten-way probability breakdown.

**History** stores confident readings on long-press of the shutter — thumbnail,
timestamp, confidence, severity stripe — so a grower can see whether something
is spreading rather than only what is on one leaf today. JSON index plus JPEG
thumbnails in internal storage, capped at 200 entries.

**Gallery** classifies an existing photo, decoding with EXIF rotation honoured
and applying the identical centre-crop as the camera path.

---

## Design decisions worth defending

**No INTERNET permission.** The offline guarantee is enforced by the operating
system and verifiable by inspecting the installed package, rather than resting
on an assurance about behaviour. This converts a design intention into a
checkable property.

**The delegate that actually initialised is recorded, not the one requested.**
Delegate dispatch proved non-deterministic during benchmarking. A latency figure
that does not state which processor executed the model is uninterpretable.

**Inference is serialised behind a lock.** The interpreter is not thread-safe and
concurrent invocation corrupts silently rather than throwing.

**Input dtype is read from the model, not assumed**, so one implementation serves
both float and integer artefacts and the model can be switched without touching
inference code.

**Camera back-pressure drops frames rather than queuing them.** Queuing produces
steadily growing latency and results for frames the user has already moved past.

**Severity is carried by colour and by the written disease name**, and the bands
are green / amber / magenta-red so they remain distinguishable under red-green
colour blindness. Colour is never the only carrier of meaning.

**Guidance excludes all chemical products and rates**, deliberately. Those depend
on local registration, resistance status and pre-harvest intervals, and wrong
advice causes real harm. Cultural and sanitary practice only, always ending at
"confirm with an agricultural extension officer".

---

## The out-of-distribution gate

`LeafGate` decides whether a frame plausibly contains foliage **before**
inference runs.

It exists because of an observed failure: pointed at an interior wall, the
deployed model reported "Late Blight, 61.3%" — above the 0.60 abstention
threshold, so the app would have shown a confident diagnosis of a painted wall.
The model has ten classes and no "not a leaf" class, so softmax must place all
its mass on tomato diseases regardless of what it is shown.

The gate computes green-channel dominance and a broader plant-tissue hue
fraction over the frame, and rejects frames failing both. A second criterion
operates on the model side: the normalised Shannon entropy of the full ten-class
distribution, where a distribution too flat to indicate commitment is treated as
uncertain. Because the gate precedes inference, a rejected frame costs no
interpreter invocation.

**State its nature accurately.** It is a colour-statistics heuristic, not a
learned OOD detector, and it is a deployment mitigation rather than a
contribution. Its limitation follows from its construction: keying on foliage
colour, it may reject a severely necrotic fully-browned leaf, which biases
rejection toward the most advanced disease presentations. That bias was not
quantified. Chapter 5 Section 5.5.3 identifies the principled alternatives.

**It does not rescue the generalisation failure.** Chapter 4 Section 4.5.5 shows
confidence separating correct from incorrect predictions by 0.060 on field
imagery. The gate stops obvious non-leaves; it cannot tell a correct diagnosis
from a wrong one.

---

## Defects found in the supplied sources and corrected

The `android/` directory as supplied contained the classifier, preprocessing,
camera pipeline and benchmark harness, but not a buildable application. The
following were missing or wrong and were fixed:

| Problem | Resolution |
|---|---|
| `TomatoScanApplication` referenced in manifest, absent | written |
| `ui.MainActivity` referenced in manifest, absent | written, with layout |
| `Theme.TomatoScan` referenced, absent | `themes.xml` written |
| `@color/surface`, `on_surface`, `on_surface_variant` used, absent | `colors.xml` written |
| `@drawable/bg_focus_frame`, `ic_camera` used, absent | written as vectors |
| `@mipmap/ic_launcher` referenced, absent | adaptive icon written |
| `fragment_camera.xml` used `tools:text` without declaring the namespace | declaration added — this alone failed the build |
| Layout root is `ConstraintLayout`, dependency absent from Gradle | added |
| No Gradle project — no settings file, no root build file | written |
| `proguard-rules.pro` referenced by the release build, absent | written, with TFLite keep rules |
| **Gallery review saved the live camera frame, not the reviewed image** | the analyser now ignores frames while a still is under review |
| Guidance text lingered over a confident result | `statusText` hidden in the success branch |
| EfficientNet-Lite0 would have used `[-1,1]` normalisation | `IMAGENET` mode added; see below |

**The preprocessing defect is the one that would have been hardest to find.**
The KerasHub EfficientNet-Lite0 checkpoint requires ImageNet mean/standard-
deviation standardisation, not the `[-1,1]` scaling MobileNetV2 uses. The
constants were read from the checkpoint's own preprocessor configuration and
implemented in `src/data.py` and `ImagePreprocessor.kt` together. Reverting
either without the other produces an application that runs and misclassifies —
exactly the failure mode `ImagePreprocessor.kt`'s own header warns about.

---

## Benchmark harness

```
adb shell svc power stayon true
powershell -File run_device_benchmark.ps1
```

Runs each model × delegate combination in its own process, pulling results to
`artifacts/reports/device/`.

**Process isolation is not optional.** The TFLite delegates deadlock
intermittently inside native code — observed three times on three different
combinations, including the plain CPU path. A JNI hang cannot be cancelled from
Kotlin: `withTimeoutOrNull` never fires because the blocked thread reaches no
suspension point. Isolating each combination means a hang costs one measurement,
clearable with `am force-stop`, instead of discarding the whole suite.

The activity is exported for debug builds only, through
`app/src/debug/AndroidManifest.xml`; release builds keep it unreachable.

Keep the screen awake, or the activity is backgrounded mid-run and the suite
stops silently. Results go to internal storage and are read with
`adb exec-out run-as gh.ug.tomatoscan cat files/<name>` — `adb pull` from
`Android/data` has not worked since Android 11.

To run a single combination:

```
adb shell am start -n gh.ug.tomatoscan/.benchmark.BenchmarkActivity \
  --es model c1_int8_ptq.tflite --es delegate NNAPI
```

---

## Assets

| File | Size | Notes |
|---|---|---|
| `c0_fp32.tflite` | 8.5 MB | FP32 baseline |
| `c1_int8_ptq.tflite` | 2.6 MB | INT8, fully integer, the deployed default |
| `labels.txt` | — | **generated from `configs/config.yaml`, never typed** |
| `benchmark_leaf.jpg` | 18 KB | fixed benchmark image |
| `FONT_LICENSE_OFL.txt` | 4 KB | Plus Jakarta Sans licence |

`noCompress += "tflite"` in `build.gradle.kts` is mandatory: without it the
build compresses model assets, the interpreter cannot memory-map them, and
latency measurements are silently wrong.

`labels.txt` order must match `data.classes` exactly. `TomatoClassifier` asserts
the line count against the model's output dimension, but cannot detect a wrong
*order* — that produces an app confidently reporting the wrong disease for every
image. Regenerate rather than edit:

```
python -c "import yaml;print('\n'.join(yaml.safe_load(open('configs/config.yaml'))['data']['classes']))" > labels.txt
```

---

## Known limitations

- Guidance is generic tomato agronomy, **not reviewed by an agronomist** and not
  validated for Ghanaian conditions, varieties or seasons. Must be reviewed
  before the application reaches real users.
- The OOD gate is a heuristic and may preferentially reject necrotic leaves.
- No usability evaluation with intended users was conducted.
- Only MobileNetV2 artefacts ship; EfficientNet-Lite0 and ResNet50 are not yet
  packaged. When they are, `TomatoClassifier.normalizationFor()` selects
  preprocessing from the asset filename, so the files must carry the
  architecture in their names.
- The application inherits the generalisation failure of Chapter 4 Section 4.5:
  it runs correctly and fast, on a model that does not transfer to field
  imagery.
