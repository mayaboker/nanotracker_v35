#!/usr/bin/env bash
set -euo pipefail

speed=${1:-realtime}
case "$speed" in
    realtime|uncapped) ;;
    *) echo "Usage: $0 [realtime|uncapped]" >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
python_bin=${RADXA_PYTHON:-"$HOME/projects/nanotracker/.venv/bin/python"}
export PYTHONPATH="$PWD/src:/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
exec "$python_bin" scripts/benchmark_nanotrack_rknn.py \
    --video data/car1_30hz.mp4 \
    --annotations data/car1_30hz_annotations.csv \
    --model-dir models/rknn \
    --video-backend mpp-rga \
    --playback-speed "$speed"
