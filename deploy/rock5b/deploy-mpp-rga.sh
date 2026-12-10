#!/usr/bin/env bash
set -euo pipefail

target=${1:-radxa@10.0.0.58}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

tar --exclude='__pycache__' -cf - \
    src/nanotracker \
    scripts/benchmark_nanotrack_rknn.py \
    deploy/rock5b/run-mpp-rga.sh \
    models/rknn/template.rknn models/rknn/search.rknn models/rknn/head.rknn \
    data/car1_30hz.mp4 data/car1_30hz_annotations.csv |
    ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$target" \
        'set -e; project="$HOME/projects/nanotracker_v35_mpp_rga"; mkdir -p "$project"; tar -xf - -C "$project"'

echo "Deployed to $target:~/projects/nanotracker_v35_mpp_rga"
