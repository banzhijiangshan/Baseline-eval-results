#!/usr/bin/env bash
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export NUMBA_ENABLE_CUDASIM=1
export PYTHONPATH="/tmp/baseline-eval-20260720a/site-traincheck:/tmp/baseline-eval-20260720a/TrainCheck"
exec /opt/conda/bin/python "$here/workload.py" \
  --case P1-SW-C --target-rank 0 --intensity loud \
  --warmup-steps 2 --pre-steps 3 --duration-steps 3 --recovery-steps 4 \
  --model resnet18 --base-channels 8 --image-size 32 --batch-size 2 \
  --workers 0 --no-amp --no-cudnn-benchmark \
  --output-dir "$here/native-results" --run-id p1-sw-c --print-every 20
