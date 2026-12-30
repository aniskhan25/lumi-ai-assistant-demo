#!/bin/bash
#SBATCH --job-name=ml4-serve
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=04:00:00
#SBATCH --output=ml4-serve-%j.out
# Mistral Large 4 (AMD's Quark MXFP4 build) on two LUMI-G nodes (16 GCDs, TP16 + expert
# parallel) with the lumi_ml4 plugin and the best measured settings, from the image
# build.sh makes. Usage (from the repository root):
#
#   MODEL=/path/to/Mistral-Large-4-1T-A52B-Quark-MXFP4 sbatch serve.sh [extra vllm serve arguments]
#
# The OpenAI-compatible API listens on port ${PORT:-8000} of the first node.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
MODEL="${MODEL:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/Mistral-Large-4-1T-A52B-Quark-MXFP4}"
IMAGE="${IMAGE:-${REPO}/lumi-ml4.sif}"
PORT="${PORT:-8000}"
NNODES="${SLURM_JOB_NUM_NODES}"
[ -f "${MODEL}/params.json" ] || { echo "MODEL=${MODEL}: no params.json"; exit 1; }
[ -f "${IMAGE}" ] || { echo "IMAGE=${IMAGE}: not found; build it with: sbatch build.sh"; exit 1; }
[ "${NNODES}" = 2 ] || { echo "needs 2 nodes (got ${NNODES})"; exit 1; }

module load Local-LAIF lumi-aif-singularity-bindings
HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
echo "API: http://${HEAD_NODE}:${PORT}/v1 (ready when the log shows 'Application startup complete')"

export VLLM_USE_BREAKABLE_CUDAGRAPH=1    # CUDA graphs around the plugin's attention breaks
export FI_MR_CACHE_MONITOR=userfaultfd   # multi-node RCCL hang otherwise (laifs-container-recipes#44)
export OMP_NUM_THREADS=1                 # vLLM 0.30's threaded weight copies defeat Lustre read-ahead
export VLLM_ENGINE_READY_TIMEOUT_S=3600  # loading 578 GB and compiling take ~8 min, more on a busy /flash
# Node-local compile caches: a Triton cache on Lustre shared by the two nodes hangs compilation.
export TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}" VLLM_CACHE_ROOT="/tmp/vllm-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${USER}" MIOPEN_USER_DB_PATH="/tmp/miopen-config-${USER}"
# A private /dev/shm per node: on shared nodes another job's epilog can wipe the node-wide
# one, which kills vLLM's shared-memory broadcast.
SHM="/tmp/shm-${SLURM_JOB_ID}"
srun --ntasks="${NNODES}" --ntasks-per-node=1 mkdir -p "${SHM}"

# Rank 0 serves the API; rank 1 runs its 8 workers headless.
exec srun --ntasks="${NNODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 \
  singularity exec -B "${SHM}:/dev/shm" -B "$(dirname "$(realpath "${MODEL}")")" "${IMAGE}" \
  bash -c 'export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}"
           [ "${SLURM_PROCID}" = 0 ] || set -- "$@" --headless
           exec vllm serve "$@" --node-rank "${SLURM_PROCID}"' bash \
    "${MODEL}" --served-model-name mistral-large-4 --host 0.0.0.0 --port "${PORT}" \
    --nnodes "${NNODES}" --master-addr "${HEAD_NODE}" --master-port "1${SLURM_JOB_ID: -4}" \
    --tokenizer-mode mistral --config-format mistral --load-format mistral --dtype bfloat16 \
    --tensor-parallel-size 16 --enable-expert-parallel \
    --max-model-len 131072 --max-num-seqs 64 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 \
    --moe-backend triton_unfused \
    --compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,24,32,40,48,56,64]}' \
    --no-async-scheduling \
    --enable-prompt-tokens-details \
    --enable-auto-tool-choice --tool-call-parser mistral --reasoning-parser mistral \
    --structured-outputs-config '{"backend":"guidance"}' \
    "$@"
