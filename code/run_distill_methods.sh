#!/usr/bin/env bash
# Distillation-methods comparison (code/models/distill_methods.py): CPU and GPU lanes, one job at a time each.
#   HFT_DATA_DIR=~/hft_data nohup caffeinate -i bash code/run_distill_methods.sh > ~/hft_data/logs/distill_methods.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export HFT_DATA_DIR="${HFT_DATA_DIR:-$HOME/hft_data}"
PY="${PY:-/opt/homebrew/opt/python@3.11/libexec/bin/python}"
L="$HFT_DATA_DIR/logs"; M="$HFT_DATA_DIR/distill_methods"; mkdir -p "$M"
rm -f "$M"/FEATS_DONE "$M"/PREP_DONE "$M"/TREE_DONE
free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print int($2)}'; }
step() {
  local name=$1; shift
  while [ "$(free_pct)" -lt 15 ]; do sleep 60; done
  echo "$(date '+%F %T') START $name"
  nice -n 10 "$PY" code/models/distill_methods.py "$@" > "$L/dm_$name.log" 2>&1
  echo "$(date '+%F %T') END   $name (exit $?) $(grep -v -i warn "$L/dm_$name.log" | tail -1 | cut -c1-180)"
}
cpu_lane() {
  step extra_feats prep_extra_feats && touch "$M/FEATS_DONE"
  step extra_lgbm prep_extra_lgbm
  step latency prep_latency
  touch "$M/PREP_DONE"
  step tree tree
  touch "$M/TREE_DONE"
}
gpu_lane() {
  step hidden prep_hidden
  until [ -f "$M/FEATS_DONE" ]; do sleep 30; done
  step extra_deeplob prep_extra_deeplob
  until [ -f "$M/PREP_DONE" ]; do sleep 30; done
  step run run
  step deeplob_latency deeplob_latency
  step run_latency_deeplob run_latency_deeplob
  until [ -f "$M/TREE_DONE" ]; do sleep 30; done
  step report report
}
cpu_lane > "$L/dm_lane_cpu.log" 2>&1 &
gpu_lane > "$L/dm_lane_gpu.log" 2>&1 &
wait
echo "$(date '+%F %T') ALL DONE"
