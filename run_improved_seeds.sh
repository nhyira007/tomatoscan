#!/bin/bash
# Eleven-class seeds 1337 and 2026, after seed 42 has been evaluated and pushed.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe
CFG=configs/config_improved.yaml

until grep -qE "IMPROVED_EVAL_DONE|FAILED" improved_eval.log 2>/dev/null; do sleep 180; done
for s in 1337 2026; do
  echo "=== eleven-class training, seed $s ==="
  $PY -m src.train --arch mobilenetv2 --seed $s --config "$CFG" || continue
  $PY -m src.optimize --arch mobilenetv2 --seed $s --config "$CFG" --configs fp32,int8_ptq || continue
  for c in c0_fp32 c1_int8_ptq; do
    M="artifacts/tflite/improved/mobilenetv2_seed${s}/${c}.tflite"
    [ -f "$M" ] || continue
    $PY -m src.evaluate --model "$M" --arch mobilenetv2 --split test --config "$CFG"
    $PY -m src.perturb --model "$M" --arch mobilenetv2 --config "$CFG" --tomato-only
    $PY -m src.plantdoc eval --model "$M" --arch mobilenetv2 --config "$CFG"
  done
  echo "IMPROVED_SEED${s}_DONE"
done
echo "IMPROVED_ALL_SEEDS_DONE"
