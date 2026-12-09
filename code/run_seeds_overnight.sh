#!/usr/bin/env bash
# Overnight: extra seeds for DeepLOB from scratch and pre-trained + fine-tuned (seeds 1, 2), and the linear probe.
# One GPU job at a time; each step waits while free memory is below 15%.
#   HFT_DATA_DIR=~/hft_data nohup caffeinate -i bash code/run_seeds_overnight.sh > ~/hft_data/logs/seeds_overnight.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export HFT_DATA_DIR="${HFT_DATA_DIR:-$HOME/hft_data}"
PY="${PY:-/opt/homebrew/opt/python@3.11/libexec/bin/python}"
L="$HFT_DATA_DIR/logs"; mkdir -p "$L"
free_pct() { memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print int($2)}'; }
step() {
  local name=$1; shift
  while [ "$(free_pct)" -lt 15 ]; do sleep 60; done
  echo "$(date '+%F %T') START $name"
  nice -n 10 "$PY" "$@" > "$L/seeds_$name.log" 2>&1
  echo "$(date '+%F %T') END   $name (exit $?) $(grep -v -i warn "$L/seeds_$name.log" | tail -1 | cut -c1-200)"
}
step probe        code/models/pretrain_deeplob.py --stage probe
step ft_seed1     code/models/pretrain_deeplob.py --stage finetune --seed 1
step scratch_seed1 code/models/train_deeplob_itch.py --seed 1
step ft_seed2     code/models/pretrain_deeplob.py --stage finetune --seed 2
step scratch_seed2 code/models/train_deeplob_itch.py --seed 2
step summary      code/models/pretrain_deeplob.py --stage summary
echo "$(date '+%F %T') ALL DONE"
