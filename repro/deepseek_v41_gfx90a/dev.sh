#!/bin/bash
# Run a command in the container on the held dev GCD (sbatch hold_gpu.sh), plugin on PYTHONPATH.
#   repro/deepseek_v41_gfx90a/dev.sh python repro/deepseek_v41_gfx90a/check_import.py
set -euo pipefail
JOB="$(squeue -u "${USER}" -n dsv41-dev -t R -h -o %i | head -n1)"
[ -n "${JOB}" ] || { echo "no running dsv41-dev hold: sbatch [--partition=dev-g] repro/deepseek_v41_gfx90a/hold_gpu.sh"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
module load Local-LAIF lumi-aif-singularity-bindings >/dev/null 2>&1
# Triton's compile cache off $HOME (100k-file quota; ~/.triton reached 88k files and
# compiles failed with "Disk quota exceeded"), one per image (Triton 3.7.1 here). Multi-node
# runs keep it node-local: a cache shared across nodes on Lustre hangs start-up.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/project_462000131/${USER}/triton-cache-laif20261203}"
srun --jobid="${JOB}" --overlap --ntasks=1 bash -c 'export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}"; exec "$@"' _ \
  singularity exec --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" "${CONTAINER}" "$@"
