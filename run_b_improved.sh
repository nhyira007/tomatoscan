#!/bin/bash
# Eleven-class experiment, seed 42: train, convert, evaluate.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe
CFG=configs/config_improved.yaml
D=artifacts/tflite/improved/mobilenetv2_seed42

echo "=== eleven-class training, seed 42 ==="
$PY -m src.train --arch mobilenetv2 --seed 42 --config "$CFG" || exit 1
echo "=== converting ==="
$PY -m src.optimize --arch mobilenetv2 --seed 42 --config "$CFG" --configs fp32,int8_ptq || exit 1

for c in c0_fp32 c1_int8_ptq; do
  M="$D/${c}.tflite"
  [ -f "$M" ] || continue
  $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test --config "$CFG"
  $PY -m src.perturb  --model "$M" --arch mobilenetv2 --config "$CFG" --tomato-only
  $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2 --config "$CFG"
done

M="$D/c1_int8_ptq.tflite"
$PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 --config "$CFG" \
    --loose-gate --no-entropy --reject-class Not_tomato_leaf \
    --out leafgate_eval_improved
$PY -m src.leafgate_eval --model "$M" --arch mobilenetv2 --config "$CFG" \
    --reject-class Not_tomato_leaf --out leafgate_eval_improved_shipped_rule
$PY -m src.nontomato_groups --model "$M" --arch mobilenetv2 --config "$CFG" \
    --loose-gate --no-entropy --reject-class Not_tomato_leaf \
    --out plantdoc_nontomato_groups_improved
echo "B_DONE"
