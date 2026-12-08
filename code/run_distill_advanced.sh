#!/usr/bin/env bash
# Distillation x compression + binary vs 3-class (code/models/distill_advanced.py): a CPU lane (3-class LightGBM
# teacher) and a GPU lane (students), one job at a time each, paused while free memory is below 15%.
#   HFT_DATA_DIR=~/hft_data nohup caffeinate -i bash code/run_distill_advanced.sh > ~/hft_data/logs/distill_advanced.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export HFT_DATA_DIR="${HFT_DATA_DIR:-$HOME/hft_data}"
PY="${PY:-/opt/homebrew/opt/python@3.11/libexec/bin/python}"
L="$HFT_DATA_DIR/logs"; M="$HFT_DATA_DIR/distill_advanced"; mkdir -p "$M" "$L"
free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print int($2)}'; }
step() {
  local name=$1; shift
  while [ "$(free_pct)" -lt 15 ]; do sleep 60; done
  echo "$(date '+%F %T') START $name"
  nice -n 10 "$PY" code/models/distill_advanced.py "$@" > "$L/da_$name.log" 2>&1
  echo "$(date '+%F %T') END   $name (exit $?) $(grep -v -i warn "$L/da_$name.log" | tail -1 | cut -c1-180)"
}
cpu_lane() { [ -f "$M/PREP3_DONE" ] || step prep3 prep3; }
gpu_lane() {
  step prune_kd prune_kd
  step qat_kd qat_kd
  until [ -f "$M/PREP3_DONE" ]; do sleep 30; done
  step run3 run3
  step report report
}
cpu_lane > "$L/da_lane_cpu.log" 2>&1 &
gpu_lane > "$L/da_lane_gpu.log" 2>&1 &
wait
echo "$(date '+%F %T') ALL DONE"
