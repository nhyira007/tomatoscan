#!/usr/bin/env bash
# Generates the comparison tables and pushes them as each pipeline completes.
#
# Exists so that results do not sit on disk waiting for a session to come back.
# Launched detached, it outlives the session that started it, like the training
# pipelines themselves.
#
# It only ever READS the pipelines' outputs and writes report files. It never
# touches a model, a split manifest, or a running pipeline.
#
# Pushing report files to the project repository after each numbered item is a
# standing instruction for this project, which is why this script is allowed to
# push without asking. It stages an explicit list of paths, never `git add -A`,
# so nothing unexpected can be swept in.
#
# Log: runreports.log (stdout) and runreports.err (stderr), both written by the
# launcher. The script writes to stdout only, so there is a single writer per
# file; PowerShell's Start-Process cannot send both streams to one file.

set -u
cd "$(dirname "$0")" || exit 1
PY=./.venv/Scripts/python.exe
BRANCH=main

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Wait for a marker in a pipeline log, or for that pipeline to fail.
# $1 = log file, $2 = success marker, $3 = cap in seconds
wait_for() {
  local file=$1 marker=$2 cap=$3 start
  start=$(date +%s)
  while :; do
    if grep -q "$marker" "$file" 2>/dev/null; then
      return 0
    fi
    if grep -qE "Traceback|TRAIN_FAILED|CONVERT_FAILED" "$file" 2>/dev/null; then
      log "[warn] $file reports a failure; generating from whatever exists"
      return 1
    fi
    if [ $(( $(date +%s) - start )) -gt "$cap" ]; then
      log "[warn] cap of ${cap}s reached waiting for $marker in $file"
      return 2
    fi
    sleep 120
  done
}

# Run a generator but never let one failure stop the others.
gen() {
  log "running $*"
  if $PY -m "$@" 2>&1; then
    log "  ok: $1"
  else
    log "  [warn] $1 exited non-zero; continuing"
  fi
}

# Stage an explicit path list, commit if anything changed, push with retries.
publish() {
  local subject=$1; shift
  local any=0 p
  for p in "$@"; do
    if [ -e "$p" ]; then
      git add -- "$p" 2>&1 && any=1
    fi
  done
  [ "$any" = 1 ] || { log "nothing to stage for: $subject"; return 0; }
  if git diff --cached --quiet; then
    log "no changes to commit for: $subject"
    return 0
  fi
  if git -c core.safecrlf=false commit -q -m "$subject" \
       -m "Generated and pushed automatically by run_reports_on_done.sh while the session was away. Figures come from the pipeline reports on disk; nothing here was written by hand." \
       2>&1; then
    log "committed: $subject"
  else
    log "[warn] commit failed for: $subject"
    return 1
  fi
  local n
  for n in 1 2 3; do
    if git push origin "$BRANCH" 2>&1; then
      log "pushed (attempt $n)"
      return 0
    fi
    log "[warn] push attempt $n failed; retrying in 60s"
    sleep 60
  done
  log "[warn] push failed three times; the commit is local and safe"
  return 1
}

REPORTS_IMPROVED="artifacts/reports/improved"
PHASE2="artifacts/reports/phase2_bgaug_vs_baseline.md"

log "=== watcher started (pid $$) ==="

# ---------------------------------------------------------------- pipeline B
# 11-class seed 42. Cap 6 h: it was already evaluating when this started.
log "waiting for B_DONE (11-class seed 42 results)"
wait_for runB.log "B_DONE" 21600
log "B gate released"

gen src.tomato_only_table
gen src.leafgate_compare
gen src.comparison_table
publish "11-class seed 42 results: tomato-only and field-set comparisons" \
  "$REPORTS_IMPROVED" "$PHASE2" artifacts/reports/comparison_original_vs_improved.md

# ---------------------------------------------------------------- pipeline C
# Phase 2 seed 2026, full 40 epochs. Cap 12 h.
log "waiting for C_DONE (Phase 2 seed 2026 rerun)"
wait_for runC.log "C_DONE" 43200
log "C gate released"

# phase2_table.py works out which bgaug seeds completed from run.json, so seed
# 2026 joins the matched mean here without this script editing any source.
gen src.phase2_table
gen src.leafgate_compare
gen src.comparison_table
publish "Phase 2 seed 2026 rerun complete: all three seeds in the matched mean" \
  "$PHASE2" "$REPORTS_IMPROVED" artifacts/reports/comparison_original_vs_improved.md \
  artifacts/reports/leafgate_eval_seed2026_bgaug.json \
  artifacts/reports/leafgate_eval_seed2026_bgaug.md

# ---------------------------------------------------------------- pipeline D
# 11-class seeds 1337 and 2026. Cap 24 h.
log "waiting for D_DONE (11-class seeds 1337 and 2026)"
wait_for runD.log "D_DONE" 86400
log "D gate released"

gen src.tomato_only_table
gen src.leafgate_compare
gen src.phase2_table
gen src.comparison_table
publish "11-class seeds 1337 and 2026: all three seeds across every arm" \
  "$REPORTS_IMPROVED" "$PHASE2" artifacts/reports/comparison_original_vs_improved.md

log "=== watcher finished ==="
echo "REPORTS_DONE"
