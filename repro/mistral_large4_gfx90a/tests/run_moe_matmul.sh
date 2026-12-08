#!/bin/bash
#SBATCH --job-name=ml4-moe-matmul
#SBATCH --account=project_462000131
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem-per-gpu=60G
#SBATCH --time=00:45:00
#SBATCH --output=ml4-moe-matmul-%j.out

# ML4 MXFP4 expert GEMM tile sweep under EP16 (tests/test_moe_matmul.py, one GCD)
#   sbatch repro/mistral_large4_gfx90a/tests/run_moe_matmul.sh    # from the repo root
#   MOE_LAUNCH_SWEEP=1: launch options on the served tiles instead
set -euo pipefail
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}"
HERE="${SLURM_SUBMIT_DIR:-$(pwd)}/repro/mistral_large4_gfx90a"
module load Local-LAIF lumi-aif-singularity-bindings
export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}" TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}"
singularity exec --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" "${CONTAINER}" \
  python "${HERE}/tests/test_moe_matmul.py" 2>&1 | grep -vE 'amdsmi|raw_cnt'
