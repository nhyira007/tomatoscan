#!/bin/bash
# Phase 2 (background replacement, ten classes) evaluation.
# Waits for the conversion job, then mirrors exactly the evaluations the
# baseline seeds already have, so the comparison is like for like.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe

echo "waiting for conversion ..."
until grep -q "CONVERT_DONE" convert_bgaug.log 2>/dev/null; do
  if grep -qE "Traceback" convert_bgaug.log 2>/dev/null; then
    echo "CONVERSION FAILED - stopping"; exit 1
  fi
  sleep 60
done
echo "conversion finished, evaluating"

for seed in 42 1337; do
  for c in c0_fp32 c1_int8_ptq; do
    M="artifacts/tflite/mobilenetv2_seed${seed}_bgaug/${c}.tflite"
    [ -f "$M" ] || { echo "[missing] $M"; continue; }
    echo "=== seed $seed $c : PlantVillage test ==="
    $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test
    echo "=== seed $seed $c : background perturbation ==="
    $PY -m src.perturb --model "$M" --arch mobilenetv2
    echo "=== seed $seed $c : PlantDoc tomato ==="
    $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2
  done
  echo "=== seed $seed int8 : leaf-check pipeline (4 sets) ==="
  $PY -m src.leafgate_eval \
      --model "artifacts/tflite/mobilenetv2_seed${seed}_bgaug/c1_int8_ptq.tflite" \
      --arch mobilenetv2 --out "leafgate_eval_seed${seed}_bgaug"
done
echo "PHASE2_EVAL_DONE"
