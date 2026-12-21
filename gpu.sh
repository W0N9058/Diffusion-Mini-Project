#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${PYTHON:-python3}"
export AM_POSE=T01 AM_LAMBDA=5
cmd="${1:-help}"
shift || true
case "$cmd" in
  fetch) exec "$py" repro/src/fetch.py ;;
  smoke|baseline) exec "$py" -u repro/src/generate.py "$cmd" "$@" ;;
  train|self|transfer|monitor)
    export AM_POSE="$1" AM_LAMBDA="$2"
    shift 2
    case "$cmd" in
      train|monitor) exec "$py" -u "repro/src/$cmd.py" "$@" ;;
      *) exec "$py" -u repro/src/generate.py "$cmd" "$@" ;;
    esac ;;
  test) "$py" repro/src/test_metrics.py; exec "$py" repro/src/test_am.py ;;
  all)
    bash gpu.sh fetch
    bash gpu.sh baseline
    for t in T01 T02 T03 T04 T05; do
      bash gpu.sh train "$t" 5
      for k in 50 100 200 500; do bash gpu.sh self "$t" 5 --step "$k"; done
      bash gpu.sh transfer "$t" 5
    done
    for t in T02 T03; do
      for l in 25 50; do
        bash gpu.sh train "$t" "$l"
        for k in 50 100; do bash gpu.sh self "$t" "$l" --step "$k"; done
      done
    done
    exec "$py" reproduce.py --fresh --full ;;
  *) echo 'See README.md for fetch, smoke, train, self, transfer, monitor, test and all.'; exit 2 ;;
esac
