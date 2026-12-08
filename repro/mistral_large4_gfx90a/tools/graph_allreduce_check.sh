#!/bin/bash
#SBATCH --job-name=ml4-ar-graph
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=ml4-ar-graph-%j.out
# Inter-node RCCL all-reduce inside HIP graphs, sizes as in the TP16 server (see .py).
# The environment is serve_2node.sh's. Extra env (e.g. NCCL_PROTO=Simple) passes through.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR}/repro/mistral_large4_gfx90a/tools"  # sbatch runs a spool copy
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
module load Local-LAIF lumi-aif-singularity-bindings
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="1${SLURM_JOB_ID: -4}"
export FI_MR_CACHE_MONITOR=userfaultfd
srun --cpu-bind=none singularity exec "${CONTAINER}" bash -c \
  'exec python "$0"' "${HERE}/graph_allreduce_check.py"
