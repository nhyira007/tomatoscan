#!/bin/bash
# Eleven-class evaluation, seed 42. Fires when its training and conversion end.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe
CFG=configs/config_improved.yaml
D=artifacts/tflite/improved/mobilenetv2_seed42

until grep -qE "IMPROVED_SEED42_CONVERT_DONE" improved_train.log 2>/dev/null; do
  if grep -qE "Traceback|MemoryError|ResourceExhausted" improved_train.log 2>/dev/null; then
    echo "IMPROVED TRAIN/CONVERT FAILED"; exit 1
  fi
  sleep 120
done
echo "=== eleven-class artefacts ready, evaluating ==="

for c in c0_fp32 c1_int8_ptq; do
  M="$D/${c}.tflite"
  [ -f "$M" ] || { echo "[missing] $M"; continue; }
  echo "=== $c : PlantVillage test (all 11 classes; table restricts to tomato) ==="
  $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test --config "$CFG"
  echo "=== $c : background perturbation (tomato classes only) ==="
  $PY -m src.perturb --model "$M" --arch mobilenetv2 --config "$CFG" --tomato-only
  echo "=== $c : PlantDoc tomato ==="
  $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2 --config "$CFG"
done

M="$D/c1_int8_ptq.tflite"
echo "=== leaf check, loosened rule (gate 0.02/0.05, no entropy, class 11 = reject) ==="
$PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 --config "$CFG" \
    --loose-gate --no-entropy --reject-class Not_tomato_leaf \
    --out leafgate_eval_improved
echo "=== leaf check, shipped rule, for reference ==="
$PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 --config "$CFG" \
    --reject-class Not_tomato_leaf --out leafgate_eval_improved_shipped_rule
echo "=== PlantDoc non-tomato, trained vs unseen crops ==="
$PY -m src.nontomato_groups --model "$M" --arch mobilenetv2 --config "$CFG" \
    --loose-gate --no-entropy --reject-class Not_tomato_leaf \
    --out plantdoc_nontomato_groups_improved
echo "IMPROVED_EVAL_DONE"
