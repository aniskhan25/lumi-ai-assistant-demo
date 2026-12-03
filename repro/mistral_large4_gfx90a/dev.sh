#!/bin/bash
# Run a command in the container on the held dev GCD (sbatch hold_gpu.sh), plugin on PYTHONPATH.
#   repro/mistral_large4_gfx90a/dev.sh python repro/mistral_large4_gfx90a/check_import.py
set -euo pipefail
JOB="$(squeue -u "${USER}" -n ml4-dev -t R -h -o %i | head -n1)"
[ -n "${JOB}" ] || { echo "no running ml4-dev hold: sbatch [--partition=dev-g] repro/mistral_large4_gfx90a/hold_gpu.sh"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}"
module load Local-LAIF lumi-aif-singularity-bindings >/dev/null 2>&1
srun --jobid="${JOB}" --overlap --ntasks=1 bash -c 'export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}" TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}"; exec "$@"' _ \
  singularity exec -B "/flash/project_462000131" --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" \
  ${DEV_ENV:-} "${CONTAINER}" "$@"
