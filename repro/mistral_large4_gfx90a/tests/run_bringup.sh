#!/bin/bash
#SBATCH --job-name=ml4-bringup
#SBATCH --account=project_462000131
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem-per-gpu=60G
#SBATCH --time=01:30:00
#SBATCH --output=ml4-bringup-%j.out
# Phase 1 bring-up on one GCD, for a new container: kernel tests against torch, then the
# tiny 8-layer model (make_tiny_config.py) eager and with graphs, bf16 and FP8 cache.
#   sbatch repro/mistral_large4_gfx90a/tests/run_bringup.sh       # from the repo root
#   TINY=<dir> (default /scratch/.../ml4-tiny), STEPS="kernels tiny" to choose
set -uo pipefail
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
HERE="${SLURM_SUBMIT_DIR:-$(pwd)}/repro/mistral_large4_gfx90a"
TINY="${TINY:-/scratch/${SLURM_JOB_ACCOUNT}/${USER}/ml4-tiny}"
module load Local-LAIF lumi-aif-singularity-bindings
export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}" TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}"
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
run() { singularity exec --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" \
  "${CONTAINER}" python "$@" 2>&1 | grep -vE 'amdsmi|raw_cnt|sysfs nodes|^W20'; return "${PIPESTATUS[0]}"; }
STATUS=0
for s in ${STEPS:-kernels tiny}; do
  case "$s" in
    kernels)
      for t in test_sparse_mla test_fp8_block; do
        echo "=== ${t}"; run "${HERE}/tests/${t}.py" | tail -25 || { echo "FAILED ${t}"; STATUS=1; }
      done ;;
    tiny)
      for m in eager graphs; do for kv in auto fp8; do
        echo "=== tiny ${m} ${kv}"
        run "${HERE}/run_tiny.py" "${TINY}" "${m}" "${kv}" | grep -E "KV sharing|prompt |TINY|Error|error" | tail -12 \
          || { echo "FAILED tiny ${m} ${kv}"; STATUS=1; }
      done; done ;;
  esac
done
echo "BRINGUP STATUS=${STATUS}"
exit "${STATUS}"
