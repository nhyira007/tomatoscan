#!/usr/bin/env bash
# Separates the 11-class seed 42 training log from the 10-class baseline's.
#
# Why this is needed: configs/config_improved.yaml redirected paths.models,
# paths.tflite and paths.reports but inherited paths.artifacts, and src/train.py
# derived log_dir from paths.artifacts. With no --tag the 11-class run is also
# named mobilenetv2_seed42, so its CSVLogger (append=True) and TensorBoard
# writer used artifacts/logs/mobilenetv2_seed42/. The baseline's rows were
# appended to, never replaced, and nothing in src/ reads history.csv, so no
# metric reported anywhere is affected. Only the curve record is.
#
# configs/config_improved.yaml now sets paths.logs, so seeds 1337 and 2026
# (pipeline D) write to artifacts/logs/improved/ and do not need this.
#
# RUN ONLY AFTER the 11-class seed 42 training has finished. Moving files a
# live CSVLogger or TensorBoard callback holds open can kill the run.
set -e
cd "$(dirname "$0")"

SRC=artifacts/logs/mobilenetv2_seed42
DST=artifacts/logs/improved/mobilenetv2_seed42
CLEAN=$SRC/history_baseline_10class.csv

if [ ! -f "$CLEAN" ]; then
  echo "[abort] $CLEAN is missing; recover it with:"
  echo "  git show HEAD:artifacts/logs/mobilenetv2_seed42/history.csv > $CLEAN"
  exit 1
fi
if [ -f artifacts/models/improved/mobilenetv2_seed42/run.json ]; then
  :
else
  echo "[abort] 11-class seed 42 has not finished training; refusing to touch live logs"
  exit 1
fi

mkdir -p "$DST"

BASE_ROWS=$(( $(wc -l < "$CLEAN") ))
TOTAL_ROWS=$(( $(wc -l < "$SRC/history.csv") ))
echo "baseline rows (incl. header): $BASE_ROWS ; combined file rows: $TOTAL_ROWS"

# The 11-class rows are everything after the baseline's rows. Re-add the header.
head -1 "$CLEAN" > "$DST/history.csv"
tail -n +$(( BASE_ROWS + 1 )) "$SRC/history.csv" >> "$DST/history.csv"
echo "wrote $DST/history.csv ($(( $(wc -l < "$DST/history.csv") - 1 )) epochs)"

# Restore the baseline's own file to exactly what it was.
cp "$CLEAN" "$SRC/history.csv"
echo "restored $SRC/history.csv ($(( BASE_ROWS - 1 )) epochs)"

# TensorBoard events cannot be split by row. Each file is named
# events.out.tfevents.<unixtime>.<host>.<pid>.<n>.v2, and one training process
# writes every file it produces under the same pid. The 11-class run is the
# most recent writer, so the pid on the newest file identifies it, and every
# file carrying that pid belongs to it. Git tracking is NOT a safe test here:
# one of the 11-class event files was committed earlier in the session, before
# the collision was noticed.
NEW_PID=$(ls -t "$SRC"/train/events.out.tfevents.* "$SRC"/validation/events.out.tfevents.* 2>/dev/null \
          | head -1 | sed -E 's/.*\.([0-9]+)\.[0-9]+\.v2$/\1/')
if [ -z "$NEW_PID" ]; then
  echo "[warn] could not determine the 11-class writer pid; leaving events alone"
else
  echo "11-class writer pid: $NEW_PID"
  for sub in train validation; do
    [ -d "$SRC/$sub" ] || continue
    mkdir -p "$DST/$sub"
    for f in "$SRC/$sub"/events.out.tfevents.*; do
      [ -e "$f" ] || continue
      case "$(basename "$f")" in
        *".$NEW_PID."*) mv "$f" "$DST/$sub/"; echo "  moved: $(basename "$f")" ;;
        *)              echo "  keep (baseline): $(basename "$f")" ;;
      esac
    done
  done
fi
echo "moved 11-class TensorBoard events to $DST/"
echo "FIX_DONE"
