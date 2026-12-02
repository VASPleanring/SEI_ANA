#!/usr/bin/env bash
# Full run (per-case analysis is cached; re-runs only redraw).  Usage: bash run_all.sh [extra args]
set -euo pipefail
cd "$(dirname "$0")"
/home03/alywin2/software/conda/cjh01/bin/python -m sei_post -i sei_batch_input.yaml "$@"
# python3 -m sei_post -i sei_batch_input.yaml "$@"
# figures only, e.g.:   bash run_all.sh --only paper,network,species,ensemble,si
