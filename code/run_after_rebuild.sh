#!/usr/bin/env bash
# Called at the end of run_rebuild.sh: score all models on the untouched out-of-sample days and run the
# latency simulator on them.
set -u
cd "$(dirname "$0")/.."
PY="${PY:-/opt/homebrew/opt/python@3.11/libexec/bin/python}"
"$PY" code/models/score_oos.py --family trees --threads 2
"$PY" code/models/score_oos.py --family torch --threads 2
"$PY" code/models/score_oos.py --family report
"$PY" code/sim/latency_sim.py --pred-dir "$HFT_DATA_DIR/predictions_oos" --tag _oos
