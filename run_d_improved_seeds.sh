#!/bin/bash
# Eleven-class experiment, seeds 1337 and 2026: train, convert, evaluate.
#
# Seed 42 is pipeline B and is reported on its own in Wednesday's chapters;
# these two seeds complete the arm for the seminar. They are queued rather than
# run alongside anything else because this machine has no GPU and every run is
# CPU bound, so concurrent trainings simply halve each other's throughput.
#
# Gate: the Phase 2 seed 2026 rerun (pipeline C) must finish first. The 8 hour
# cap past its expected finish stops a dead job stalling this queue for good.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe
CFG=configs/config_improved.yaml

START=$(date +%s)
echo "=== waiting for the Phase 2 seed 2026 rerun (C_DONE) ==="
while ! grep -qE "C_DONE|C_TRAIN_FAILED|C_CONVERT_FAILED" runC.log 2>/dev/null; do
  if [ $(( $(date +%s) - START )) -gt 86400 ]; then
    echo "[warn] 24 h cap reached without C_DONE; starting anyway"
    break
  fi
  sleep 120
done
echo "=== gate cleared at $(date) ==="
grep -qE "C_TRAIN_FAILED|C_CONVERT_FAILED" runC.log 2>/dev/null && \
  echo "[note] pipeline C reported a failure; continuing with the 11-class seeds anyway"

for seed in 1337 2026; do
  D="artifacts/tflite/improved/mobilenetv2_seed${seed}"
  echo "=== eleven-class training, seed $seed, started $(date) ==="
  $PY -m src.train --arch mobilenetv2 --seed "$seed" --config "$CFG" \
    || { echo "D_TRAIN_FAILED_$seed"; continue; }
  echo "=== converting seed $seed ==="
  $PY -m src.optimize --arch mobilenetv2 --seed "$seed" --config "$CFG" \
      --configs fp32,int8_ptq || { echo "D_CONVERT_FAILED_$seed"; continue; }

  for c in c0_fp32 c1_int8_ptq; do
    M="$D/${c}.tflite"
    [ -f "$M" ] || { echo "[missing] $M"; continue; }
    echo "=== seed $seed $c : PlantVillage test ==="
    $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test --config "$CFG"
    echo "=== seed $seed $c : background perturbation (tomato classes only) ==="
    $PY -m src.perturb  --model "$M" --arch mobilenetv2 --config "$CFG" --tomato-only
    echo "=== seed $seed $c : PlantDoc tomato ==="
    $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2 --config "$CFG"
  done

  M="$D/c1_int8_ptq.tflite"
  [ -f "$M" ] || continue
  echo "=== seed $seed : leaf check, improved rules ==="
  $PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 --config "$CFG" \
      --loose-gate --no-entropy --reject-class Not_tomato_leaf \
      --out "leafgate_eval_improved_seed${seed}"
  echo "=== seed $seed : leaf check, shipped rules ==="
  $PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 --config "$CFG" \
      --reject-class Not_tomato_leaf \
      --out "leafgate_eval_improved_shipped_rule_seed${seed}"
  echo "=== seed $seed : non-tomato groups ==="
  $PY -m src.nontomato_groups --model "$M" --arch mobilenetv2 --config "$CFG" \
      --loose-gate --no-entropy --reject-class Not_tomato_leaf \
      --out "plantdoc_nontomato_groups_improved_seed${seed}"
  echo "=== seed $seed complete at $(date) ==="
done
echo "D_DONE"
