#!/usr/bin/env bash
# Experiments A-D (2026-12-04), run after / alongside code/run_rebuild.sh. Two lanes at most (GPU + CPU),
# each one job at a time; every step waits while free memory is low and is skipped if the disk is short.
#
#   HFT_DATA_DIR=~/hft_data nohup caffeinate -i bash code/run_overnight2.sh > ~/hft_data/logs/overnight2.log 2>&1 &
#
#   D data   re-stream Dec 8-11 for 16 extra symbols (pre-training), once the rebuild has finished parsing
#   GPU lane D: pretrain -> finetune (GPU) -> [after rebuild] distill
#   CPU lane [after rebuild]: C-runtime baselines -> A prune mlp, raw_conv -> report/export -> B quant -> C cascade
set -u
cd "$(dirname "$0")/.."
export HFT_DATA_DIR="${HFT_DATA_DIR:-$HOME/hft_data}"
export NUMBA_CACHE_DIR="$HFT_DATA_DIR/.numba_cache"
PY="${PY:-/opt/homebrew/opt/python@3.11/libexec/bin/python}"
L="$HFT_DATA_DIR/logs"; R="$L/rebuild.log"
EXTRA="AMZN AAPL SBUX XEL INTC MDLZ CSCO EXC KDP CSX CMCSA PEP GILD GOOGL AEP MSFT"

free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print int($2)}'; }
disk_gb() { df -g "$HOME" | awk 'NR==2 {print $4}'; }
step() {  # step <log name> <command...>
  local name=$1; shift
  while [ "$(free_pct)" -lt 15 ]; do echo "$(date '+%T') $name waiting: memory free $(free_pct)%"; sleep 60; done
  if [ "$(disk_gb)" -lt 5 ]; then echo "$(date '+%F %T') SKIP  $name: disk $(disk_gb) GB free"; return 1; fi
  echo "$(date '+%F %T') START $name"
  nice -n 10 "$@" > "$L/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') END   $name (exit $rc) $(grep -v -i warn "$L/$name.log" | tail -1 | cut -c1-200)"
  return $rc
}
wait_for() { until grep -q "$1" "$R" 2>/dev/null; do sleep 60; done; }

# ---- D data: extra symbols for pre-training (network + 1-2 cores), after the rebuild's own parsing ----
wait_for "START deeplob_itch"
for d in 2025-12-08 2025-12-09 2025-12-10 2025-12-11; do
  if [ -s "$HFT_DATA_DIR/features_event/$d/MSFT.parquet" ]; then continue; fi
  step "x_parse_$d"    "$PY" code/data/itch_parse.py "$d" --symbols $EXTRA --stream --workers 16 || continue
  step "x_books_$d"    "$PY" code/data/book_events.py "$d" --symbols $EXTRA || continue
  step "x_features_$d" "$PY" code/data/features_event.py "$d" --symbols $EXTRA
  rm -rf "$HFT_DATA_DIR/itch_events/$d"
done

gpu_lane() {
  wait_for "END   deeplob_itch"
  step D_pretrain "$PY" code/models/pretrain_deeplob.py --stage pretrain --threads 2 &&
  step D_finetune "$PY" code/models/pretrain_deeplob.py --stage finetune --threads 2
  wait_for "ALL DONE"
  step D_distill  "$PY" code/models/pretrain_deeplob.py --stage distill --threads 2
}

cpu_lane() {
  wait_for "ALL DONE"
  step B_c_baselines "$PY" code/compress/quant.py --c-baselines --threads 4
  step A_prune_mlp   "$PY" code/compress/prune.py --arch mlp --threads 4
  step A_prune_conv  "$PY" code/compress/prune.py --arch raw_conv --threads 4
  step A_report      "$PY" code/compress/prune.py --report
  step B_quant_mlp   "$PY" code/compress/quant.py --arch mlp --threads 4
  step B_quant_conv  "$PY" code/compress/quant.py --arch raw_conv --threads 4
  step C_cascade     "$PY" code/sim/cascade.py
}

gpu_lane > "$L/lane_gpu.log" 2>&1 &
cpu_lane > "$L/lane_cpu.log" 2>&1 &
wait
echo "$(date '+%F %T') ALL DONE (A-D)"; df -h "$HOME" | tail -1
