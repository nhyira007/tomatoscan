#!/bin/bash
# Phase 2: finish the evaluations the teardown interrupted, then convert and
# evaluate the seed 2026 checkpoint.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe

# seed 42 int8 (fp32 already banked), then seed 1337 both.
for spec in "42 c1_int8_ptq" "1337 c0_fp32" "1337 c1_int8_ptq"; do
  set -- $spec; seed=$1; c=$2
  M="artifacts/tflite/mobilenetv2_seed${seed}_bgaug/${c}.tflite"
  [ -f "$M" ] || { echo "[missing] $M"; continue; }
  echo "=== seed $seed $c : PlantVillage test ==="
  $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test
  echo "=== seed $seed $c : background perturbation ==="
  $PY -m src.perturb --model "$M" --arch mobilenetv2
  echo "=== seed $seed $c : PlantDoc tomato ==="
  $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2
done

# Seed 2026: training was interrupted at epoch 27 of 40 by a session teardown.
# best.keras holds the best checkpoint to that point, so it is converted and
# evaluated as an interrupted run rather than retrained from scratch.
if [ -f artifacts/models/mobilenetv2_seed2026_bgaug/best.keras ] && \
   [ ! -f artifacts/tflite/mobilenetv2_seed2026_bgaug/c1_int8_ptq.tflite ]; then
  echo "=== seed 2026 (interrupted at epoch 27): converting ==="
  $PY -m src.optimize --arch mobilenetv2 --seed 2026 --tag bgaug --configs fp32,int8_ptq
  for c in c0_fp32 c1_int8_ptq; do
    M="artifacts/tflite/mobilenetv2_seed2026_bgaug/${c}.tflite"
    [ -f "$M" ] || continue
    $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test
    $PY -m src.perturb  --model "$M" --arch mobilenetv2
    $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2
  done
fi

for seed in 42 1337 2026; do
  M="artifacts/tflite/mobilenetv2_seed${seed}_bgaug/c1_int8_ptq.tflite"
  [ -f "$M" ] || continue
  echo "=== seed $seed : leaf check, four sets ==="
  $PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 \
      --out "leafgate_eval_seed${seed}_bgaug"
done

echo "=== baseline non-tomato groups (arm A) ==="
$PY -m src.nontomato_groups \
    --model artifacts/tflite/mobilenetv2_seed42/c1_int8_ptq.tflite \
    --arch mobilenetv2 --out plantdoc_nontomato_groups
echo "A_DONE"
