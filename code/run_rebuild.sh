#!/usr/bin/env bash
# Rebuild everything the results and the demo need, without keeping raw ITCH files on disk
# (written 2026-12-04 after the external data drive failed). One job at a time, low priority.
#
#   HFT_DATA_DIR=~/hft_data nohup caffeinate -i bash code/run_rebuild.sh > ~/hft_data/logs/rebuild.log 2>&1 &
#
# Disk: ~0.5 GB per day of parsed events (deleted once the books are built), ~3 GB at the end.
# Days: train Dec 8-10, validate Dec 11, test Dec 12 2025, plus untouched out-of-sample days
# Dec 16-18 2025 and Jun 12 2026 (the free files available on emi.nasdaq.com after the test day).
set -u
cd "$(dirname "$0")/.."
export HFT_DATA_DIR="${HFT_DATA_DIR:-$HOME/hft_data}"
export NUMBA_CACHE_DIR="$HFT_DATA_DIR/.numba_cache"
PY="${PY:-/opt/homebrew/opt/python@3.11/libexec/bin/python}"
L="$HFT_DATA_DIR/logs"; mkdir -p "$L"
SYMS="QQQ PYPL NVDA"
step() {  # step <log name> <command...>
  local name=$1; shift
  echo "$(date '+%F %T') START $name"
  nice -n 15 "$@" > "$L/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') END   $name (exit $rc) $(grep -E 'TEST|done:|rows,' "$L/$name.log" | tail -1)"
  return $rc
}

for d in 2025-12-08 2025-12-09 2025-12-10 2025-12-11 2025-12-12 2025-12-16 2025-12-17 2025-12-18 2026-06-12; do
  if [ -s "$HFT_DATA_DIR/features_event/$d/NVDA.parquet" ]; then echo "skip $d (done)"; continue; fi
  step "parse_$d"    "$PY" code/data/itch_parse.py "$d" --symbols $SYMS --stream --workers 16 || continue
  step "books_$d"    "$PY" code/data/book_events.py "$d" --symbols $SYMS || continue
  step "features_$d" "$PY" code/data/features_event.py "$d" --symbols $SYMS || continue
  rm -rf "$HFT_DATA_DIR/itch_events/$d"   # parsed events no longer needed: keep the disk free
  df -h / | tail -1
done

step deeplob_itch   "$PY" code/models/train_deeplob_itch.py --threads 2
step preds_trees    "$PY" code/models/save_predictions.py --family trees --threads 2
step preds_mlp      "$PY" code/models/save_predictions.py --family mlp --threads 2
step distill_lgbm   "$PY" code/models/distill.py --stage teacher_lgbm --threads 2
step distill        "$PY" code/models/distill.py --stage distill --threads 2
step raw_build      "$PY" code/models/distill_raw.py --stage build
step raw_train      "$PY" code/models/distill_raw.py --stage train --threads 2
step sim            "$PY" code/sim/latency_sim.py
# Out-of-sample scoring and the demo window (added while this runs, if present)
[ -f code/run_after_rebuild.sh ] && step after_rebuild bash code/run_after_rebuild.sh
echo "$(date '+%F %T') ALL DONE"; df -h / | tail -1
