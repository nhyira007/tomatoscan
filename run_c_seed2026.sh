#!/bin/bash
# Phase 2 seed 2026, rerun from scratch to completion.
#
# The first attempt at this run was killed at epoch 28 of 40 by a session
# teardown, and pipeline A converts and evaluates that epoch-27 checkpoint so
# there is an interim third seed. This script replaces it with a complete run.
#
# Nothing here starts until both gates below clear.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe

# Two gates before any work starts.
#
# 1. Pipeline A reads best.keras for seed 2026, so training here would
#    overwrite it mid-conversion.
# 2. The eleven-class seed 42 training has priority. This machine has no GPU
#    (tf.config.list_physical_devices('GPU') returns []), so both runs would
#    compete for the same CPU cores and each would take roughly twice as long.
#    Seed 2026 therefore waits for the eleven-class training to write its
#    run.json, which src.train does only after the last epoch.
#
# The 8 hour cap stops this waiting forever if either job dies; the
# eleven-class training had about 4.5 hours left when this was written.
B_RUNJSON=artifacts/models/improved/mobilenetv2_seed42/run.json
START=$(date +%s)
echo "=== waiting: pipeline A to finish, and 11-class seed 42 training to end ==="
while :; do
  a=0; b=0
  grep -q "A_DONE" runA.log 2>/dev/null && a=1
  { [ -f "$B_RUNJSON" ] || grep -q "B_DONE" runB.log 2>/dev/null; } && b=1
  [ "$a" = 1 ] && [ "$b" = 1 ] && break
  if [ $(( $(date +%s) - START )) -gt 28800 ]; then
    echo "[warn] 8 h cap reached with A=$a B=$b; starting anyway"
    break
  fi
  sleep 60
done
echo "=== gates cleared at $(date) (A=$a, 11-class training ended=$b) ==="

# Keep the interrupted run as evidence of what happened rather than deleting it.
ARCH=artifacts/reports/interrupted_epoch27
mkdir -p "$ARCH"
if [ -d artifacts/models/mobilenetv2_seed2026_bgaug ] && \
   [ ! -d artifacts/models/mobilenetv2_seed2026_bgaug.interrupted-epoch27 ]; then
  mv artifacts/models/mobilenetv2_seed2026_bgaug \
     artifacts/models/mobilenetv2_seed2026_bgaug.interrupted-epoch27
  echo "[archived] model dir -> .interrupted-epoch27"
fi
if [ -d artifacts/tflite/mobilenetv2_seed2026_bgaug ] && \
   [ ! -d artifacts/tflite/mobilenetv2_seed2026_bgaug.interrupted-epoch27 ]; then
  mv artifacts/tflite/mobilenetv2_seed2026_bgaug \
     artifacts/tflite/mobilenetv2_seed2026_bgaug.interrupted-epoch27
  echo "[archived] tflite dir -> .interrupted-epoch27"
fi
for f in artifacts/reports/*seed2026_bgaug*; do
  [ -e "$f" ] || continue
  mv "$f" "$ARCH/" && echo "[archived] $(basename "$f")"
done
cat > "$ARCH/README.md" <<'MD'
# Interim seed 2026 results (superseded)

These are the Phase 2 seed 2026 numbers from a training run that a session
teardown killed at epoch 28 of 40. `best.keras` held the best checkpoint to that
point (epoch 27, val macro-F1 0.91958), and it was converted and evaluated so
that the Phase 2 table had a third seed while the rerun was in progress.

**They are interim and superseded.** The complete 40 epoch rerun is in
`artifacts/reports/` under the same file names, and that is what the thesis
reports. Nothing in this directory should be quoted as a result; it is kept only
as a record of the interruption.

The Keras and TFLite files of the interrupted run are at
`artifacts/models/mobilenetv2_seed2026_bgaug.interrupted-epoch27/` and
`artifacts/tflite/mobilenetv2_seed2026_bgaug.interrupted-epoch27/`.
MD
echo "[archived] wrote $ARCH/README.md"

echo "=== seed 2026 bgaug: training from scratch, started $(date) ==="
$PY -m src.train --arch mobilenetv2 --seed 2026 --tag bgaug --bg-replace \
    --config configs/config.yaml || { echo "C_TRAIN_FAILED"; exit 1; }

echo "=== seed 2026 bgaug: converting ==="
$PY -m src.optimize --arch mobilenetv2 --seed 2026 --tag bgaug \
    --configs fp32,int8_ptq || { echo "C_CONVERT_FAILED"; exit 1; }

for c in c0_fp32 c1_int8_ptq; do
  M="artifacts/tflite/mobilenetv2_seed2026_bgaug/${c}.tflite"
  [ -f "$M" ] || { echo "[missing] $M"; continue; }
  echo "=== seed 2026 $c : PlantVillage test ==="
  $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test
  echo "=== seed 2026 $c : background perturbation ==="
  $PY -m src.perturb --model "$M" --arch mobilenetv2
  echo "=== seed 2026 $c : PlantDoc tomato ==="
  $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2
done

M=artifacts/tflite/mobilenetv2_seed2026_bgaug/c1_int8_ptq.tflite
if [ -f "$M" ]; then
  echo "=== seed 2026 : leaf check, four sets ==="
  $PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 \
      --out leafgate_eval_seed2026_bgaug
fi
echo "C_DONE"
