# TomatoScan — MEng thesis implementation

Optimization and comparative evaluation of CNN architectures for real-time
tomato leaf disease classification on resource-constrained mobile devices.

Nhyira Akosua Boateng · University of Ghana · Supervisor: Prof. Sowah

---

## Layout

```
configs/config.yaml           Single source of truth for every hyperparameter
src/data.py                   Leak-safe splitting, tf.data pipeline, augmentation
src/train.py                  Two-stage transfer learning, 3 architectures × 3 seeds
src/optimize.py               PTQ / QAT / pruning + TFLite conversion + verification
src/evaluate.py               Metrics, confusion matrix, McNemar, bootstrap CIs, calibration
android/kotlin/               Classifier, preprocessing, CameraX UI, benchmark harness
android/build.gradle.kts      Module Gradle config
android/AndroidManifest.xml   Note: no INTERNET permission — offline by construction
```

## Run order

```bash
pip install -r requirements.txt

# 1. Place PlantVillage tomato images in data/raw/PlantVillage-Tomato/<class>/
#    Folder names must match configs/config.yaml exactly.

# 2. Build the split manifest ONCE. Never regenerate it mid-project.
python -m src.data build

# 3. Train. Start with one architecture/seed to validate the pipeline end to end.
python -m src.train --arch mobilenetv2 --seed 42
python -m src.train --arch all --seed all          # full grid: 9 runs

# 4. Compress and convert.
python -m src.optimize --arch mobilenetv2 --seed 42 --configs all

# 5. Evaluate the .tflite artefacts (not the Keras models).
python -m src.evaluate --model artifacts/tflite/mobilenetv2_seed42/c1_int8_ptq.tflite \
                       --arch mobilenetv2 --split test
python -m src.evaluate --model ... --split field    # once you have the field set

# 6. Paired statistical comparison across saved predictions.
python -m src.evaluate --compare "artifacts/reports/preds_*_test.npz"

# 7. Copy .tflite files + labels.txt into app/src/main/assets/, build, benchmark.
```

## Five things that will cost you weeks if you get them wrong

**1. Validate the conversion path in week one.** Before you train anything
properly, take an untrained MobileNetV2, convert it to `.tflite`, put it in the
app, and confirm it runs on a phone. Discovering a conversion problem in April
with a submission deadline in May is the most common way this kind of project
fails.

**2. Split before you balance.** `src/data.py` enforces this. If you ever
oversample or augment before splitting, duplicate images land on both sides and
your test accuracy becomes meaningless. This is the single most damaging error
in applied deep learning, and it is invisible in the results — everything just
looks great.

**3. Preprocessing must match between Python and Kotlin.** Same resize, same
interpolation, same normalisation, same channel order. `src/optimize.py`
verifies Keras against TFLite; you must additionally verify TFLite-in-Python
against TFLite-in-the-app on the same images. A mismatch typically costs 20–40
accuracy points and looks like "the model doesn't work on phones".

**4. Unstructured pruning does not make inference faster.** `tfmot`'s magnitude
pruning produces sparse weights, and the standard TFLite CPU path has no sparse
kernels. Expect smaller files with unchanged latency. Report that honestly —
it is a finding, and claiming an unmeasured speed-up is worse than reporting a
null result.

**5. `noCompress += "tflite"` in Gradle is mandatory.** Without it the build
compresses your model assets, the interpreter cannot memory-map them, and your
latency measurements are silently wrong.

## The most valuable thing you can still add

A field validation set of 300–500 tomato leaf images photographed in Ghanaian
plots, expert-labelled, used for testing only. See §3.2.2 of the chapters draft.

Models trained on PlantVillage have been shown to fall from ~99% to ~31%
accuracy on field imagery, and PlantVillage is known to contain label-correlated
background artefacts that networks exploit as a shortcut. Without field data
your thesis can report that your models are accurate on PlantVillage; with it,
your thesis can report whether they *work*. That is the difference between a
replication and a contribution.
