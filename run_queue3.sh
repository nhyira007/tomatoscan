#!/bin/bash
# After the phase 2 evaluations: baseline two-group non-tomato numbers, so
# arm A has a figure to compare arm C against in section 5.
cd /c/Users/USER/Desktop/tomato-disease-detection || exit 1
PY=./.venv/Scripts/python.exe
until grep -qE "PHASE2_EVAL_DONE|CONVERSION FAILED" phase2_eval.log 2>/dev/null; do sleep 90; done
echo "=== baseline non-tomato groups (arm A, shipped rule) ==="
$PY -m src.nontomato_groups \
    --model artifacts/tflite/mobilenetv2_seed42/c1_int8_ptq.tflite \
    --arch mobilenetv2 --out plantdoc_nontomato_groups
echo "QUEUE3_DONE"
