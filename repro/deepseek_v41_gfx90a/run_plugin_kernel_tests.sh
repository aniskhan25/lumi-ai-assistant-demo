#!/bin/bash
#SBATCH --job-name=dsv41-ktests
#SBATCH --account=project_462000131
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem-per-gpu=60G
#SBATCH --time=03:00:00
#SBATCH --output=dsv41-ktests-%j.out
# The plugin's own kernel tests (correctness + timing), one after another on one GCD, as
# served (AMDGCN_USE_BUFFER_OPS=0 unless set). TESTS="test_a test_b" picks some.
#   sbatch repro/deepseek_v41_gfx90a/run_plugin_kernel_tests.sh       # from the repo root
# Each test's output goes to benchmarks/results/dsv41-ktests/job_<id>/<test>.log; the job
# log has one "=== <test> exit=<rc>" line per test.
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
HERE="${REPO}/repro/deepseek_v41_gfx90a"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
RESULTS="${REPO}/benchmarks/results/dsv41-ktests/job_${SLURM_JOB_ID}"; mkdir -p "${RESULTS}"
module load Local-LAIF lumi-aif-singularity-bindings
export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}"
export AMDGCN_USE_BUFFER_OPS="${AMDGCN_USE_BUFFER_OPS-0}"
# Off $HOME (100k-file quota), one cache per image.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/${SLURM_JOB_ACCOUNT}/${USER}/triton-cache-laif20261203}"
echo "container ${CONTAINER} AMDGCN_USE_BUFFER_OPS=${AMDGCN_USE_BUFFER_OPS:-unset}"
for t in ${TESTS:-test_ops test_mhc_triton test_sparse_decode test_sparse_prefill test_paged_logits \
           test_mqa_logits test_router_gemm test_moe_matmul test_mxfp4_gemm test_kv_format test_sparse_split}; do
  echo "=== ${t} $(date +%T)"
  timeout 2400 singularity exec --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" \
    "${CONTAINER}" python "${HERE}/${t}.py" > "${RESULTS}/${t}.log" 2>&1
  rc=$?
  echo "=== ${t} exit=${rc} $(date +%T)"
  [ "${rc}" = 0 ] || grep -avE 'amdsmi|raw_cnt|pynvml|FutureWarning' "${RESULTS}/${t}.log" | tail -8
done
echo ALLDONE
