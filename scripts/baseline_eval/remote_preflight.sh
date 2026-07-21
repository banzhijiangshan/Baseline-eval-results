#!/usr/bin/env bash
set +e

printf 'host='; hostname
printf 'python='; /opt/conda/bin/python --version 2>&1
printf 'accelerator_processes\n'; /opt/mxdriver/bin/mx-smi --show-process 2>&1

for command in docker podman redis-server bazel bazelisk nvcc nvidia-smi; do
  printf '%s=' "$command"
  command -v "$command" || printf 'missing\n'
done

printf 'cuda_headers\n'
find /opt/maca-3.3.0 -name cuda_runtime_api.h -o -name nccl.h 2>/dev/null | head -20
printf 'metax_headers\n'
find /opt/maca-3.3.0 -name mccl.h 2>/dev/null | head -20
printf 'collective_libraries\n'
ldconfig -p 2>/dev/null | grep -E 'lib(nccl|mccl)' || true
printf 'devices\n'
ls /dev/nvidia* /dev/mxcd* 2>/dev/null || true
