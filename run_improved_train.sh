#!/bin/bash
# Eleven-class training. Waits for the Phase 2 seed-2026 run to finish so the
# machine never has three TensorFlow processes competing for cores and memory.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe

echo "waiting for phase 2 seed 2026 to finish ..."
until [ -f artifacts/models/mobilenetv2_seed2026_bgaug/run.json ]; do
  if grep -qE "Traceback|MemoryError|ResourceExhausted" train_bgaug_resume.log 2>/dev/null; then
    echo "phase 2 training failed; starting eleven-class run anyway"; break
  fi
  sleep 120
done
echo "starting eleven-class training, seed 42"
$PY -m src.train --arch mobilenetv2 --seed 42 --config configs/config_improved.yaml
echo "IMPROVED_SEED42_TRAIN_DONE"
$PY -m src.optimize --arch mobilenetv2 --seed 42 --config configs/config_improved.yaml --configs fp32,int8_ptq
echo "IMPROVED_SEED42_CONVERT_DONE"
