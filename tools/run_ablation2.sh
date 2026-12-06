#!/usr/bin/env bash
# Run the round-2 ablation matrix sequentially, with a memory guard between runs.
#
# WHY sequential and why this script exists: the WSL2 memory cap is ~8 GB and it is shared
# with the desktop session. Running two trainings at once has already frozen the machine
# once (see docs/progress/task2/2026-12-01-训练崩溃诊断与Colab方案.md). This script runs one
# arm at a time, refuses to start when MemAvailable is below MIN_AVAIL_MB, and relies on the
# per-run watchdog inside tools/train_detached.py as a second line of defence.
#
# Ordering is by value per minute: the 1280 arms first (fast, they answer the augmentation /
# loss / label questions), then the cheaper resolutions, then 1600 last (21 s per epoch).
#
# Usage:
#   bash tools/run_ablation2.sh                 # run everything
#   bash tools/run_ablation2.sh abl2_scale0_s0  # run one arm
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/venvs/deskcheck/bin/python"
MEMBER="${MEMBER:-abl2}"
MIN_AVAIL_MB="${MIN_AVAIL_MB:-2000}"
LOG_DIR="$REPO/analysis/runs/_abl2_driver"
mkdir -p "$LOG_DIR"

ARMS_ALL=(
  # --- 1280: augmentation, loss weights, label provenance ---
  abl2_scale0_s0 abl2_scale0_s1 abl2_scale0_s2
  abl2_hsv0_s0   abl2_hsv0_s1   abl2_hsv0_s2
  abl2_cls1_s0   abl2_cls1_s1   abl2_cls1_s2
  abl2_box15_s0  abl2_box15_s1  abl2_box15_s2
  abl2_rawlabels_s0 abl2_rawlabels_s1 abl2_rawlabels_s2
  # --- cheaper resolutions ---
  abl2_imgsz640_s0 abl2_imgsz640_s1 abl2_imgsz640_s2
  abl2_imgsz960_s0 abl2_imgsz960_s1 abl2_imgsz960_s2
  # --- most expensive last ---
  abl2_imgsz1600_s0 abl2_imgsz1600_s1 abl2_imgsz1600_s2
)

if [ "$#" -gt 0 ]; then
  ARMS=("$@")
else
  ARMS=("${ARMS_ALL[@]}")
fi

avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }

done_count=0
skip_count=0
fail_count=0

for arm in "${ARMS[@]}"; do
  # already finished? a completed run leaves eval_test.csv in its result directory
  if compgen -G "$REPO/analysis/results/${arm}_${MEMBER}/eval_test.csv" > /dev/null; then
    echo "[skip] $arm (already evaluated)"
    skip_count=$((skip_count + 1))
    continue
  fi

  # memory gate
  for _ in $(seq 1 60); do
    a=$(avail_mb)
    if [ "$a" -ge "$MIN_AVAIL_MB" ]; then break; fi
    echo "[wait] $arm: MemAvailable=${a}MB < ${MIN_AVAIL_MB}MB, waiting 10s"
    sleep 10
  done
  a=$(avail_mb)
  if [ "$a" -lt "$MIN_AVAIL_MB" ]; then
    echo "[abort] MemAvailable=${a}MB still below ${MIN_AVAIL_MB}MB before $arm"
    fail_count=$((fail_count + 1))
    break
  fi

  echo "=================================================================="
  echo "[$(date '+%H:%M:%S')] START $arm (MemAvailable=${a}MB)"
  echo "=================================================================="
  ( cd "$REPO" && "$PY" tools/train_detached.py --arm "$arm" --member "$MEMBER" \
      --threshold-mb 1200 --eval ) > "$LOG_DIR/${arm}.log" 2>&1
  rc=$?
  tail -4 "$LOG_DIR/${arm}.log" | sed 's/^/    /'

  run_dir=$(ls -dt "$REPO/analysis/runs/${MEMBER}/${arm}__"*/ 2>/dev/null | grep -v "__host_" | head -1)
  res_dir="$REPO/analysis/results/${arm}_${MEMBER}"
  ok=0
  if [ $rc -eq 0 ] && [ -n "$run_dir" ]; then
    missing=0
    for req in eval_test.csv eval_val.csv states_valtest.csv manifest.json stage2/results.csv; do
      if [ ! -s "$run_dir/$req" ]; then
        echo "[FAIL] $arm missing required artifact: $req"
        missing=1
      fi
    done
    if [ $missing -eq 0 ]; then
      epochs_done=$(( $(wc -l < "$run_dir/stage2/results.csv") - 1 ))
      echo "[info] $arm epochs completed: $epochs_done"
      mkdir -p "$res_dir"
      cp -f "$run_dir/manifest.json" \
            "$run_dir/eval_val.csv" \
            "$run_dir/eval_test.csv" \
            "$run_dir/states_valtest.csv" \
            "$run_dir/states_valtest.json" \
            "$run_dir/state_errors_valtest.csv" \
            "$res_dir/"
      cp -f "$run_dir/stage2/results.csv" "$res_dir/results_stage2.csv"
      if [ -f "$run_dir/lr_by_group.csv" ]; then
        cp -f "$run_dir/lr_by_group.csv" "$res_dir/lr_by_group.csv"
      fi
      ok=1
    fi
  fi

  if [ $ok -eq 1 ]; then
    echo "[ok]   $arm -> analysis/results/${arm}_${MEMBER}"
    done_count=$((done_count + 1))
  else
    echo "[FAIL] $arm rc=$rc  (see $LOG_DIR/${arm}.log)"
    fail_count=$((fail_count + 1))
  fi
done

echo
echo "================ driver summary ================"
echo "  completed: $done_count   skipped: $skip_count   failed: $fail_count"
echo "  MemAvailable now: $(avail_mb) MB"
