#!/bin/bash
#SBATCH --job-name=ml4-parsers
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=01:30:00
#SBATCH --output=ml4-parsers-%j.out
# What the Mistral tool / reasoning parsers cost in decode: one server (the prod branch's
# serve.sh, its image), chat (parsers on) against /v1/completions (no parsers) at 1 and 64
# users, then chat at 64 again for drift. A fresh --seed per phase: no prefix-cache hits
# across phases. Then the tool-call check. SRC=<plugin checkout> loads that lumi_ml4 source
# over the image's (a hook change without an image build); the LAIF image takes the
# variable only as SINGULARITYENV_PYTHONPATH (a plain PYTHONPATH does not reach it). From the repository root:
#
#   PROD=/path/to/prod-clone IMAGE=/path/to/image.sif sbatch repro/mistral_large4_gfx90a/bench_parsers.sh
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
HERE="${REPO}/repro/mistral_large4_gfx90a"
PROD="${PROD:-/scratch/${SLURM_JOB_ACCOUNT}/${USER}/lumi-ai-assistant-demo-ml4-prodnext}"
IMAGE="${IMAGE:-${PROD}/lumi-ml4.sif}"
MODEL="${MODEL:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/Mistral-Large-4-1T-A52B-Quark-MXFP4}"
NAME=mistral-large-4
LOG="${REPO}/benchmarks/results/ml4/parsers_${SLURM_JOB_ID}"
mkdir -p "${LOG}"
git -C "${PROD}" log --oneline -1 | tee "${LOG}/prod_commit.txt"
echo "image ${IMAGE}"

[ -n "${SRC:-}" ] && export SINGULARITYENV_PYTHONPATH="${SRC}:/opt/venv/lib/python3.12/site-packages"
(cd "${PROD}" && SLURM_SUBMIT_DIR="${PROD}" IMAGE="${IMAGE}" MODEL="${MODEL}" bash serve.sh) \
  > "${LOG}/server.log" 2>&1 &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null || true' EXIT
unset SINGULARITYENV_PYTHONPATH
URL="http://$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1):8000"
SECONDS=0
until curl -fsS --max-time 5 "${URL}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || grep -qE "EngineDeadError|Engine core initialization failed" "${LOG}/server.log"; then
    echo "SERVER FAILED after ${SECONDS}s"; grep -B2 -A25 -m3 "Traceback" "${LOG}/server.log" | tail -60; exit 1
  fi
  [ "${SECONDS}" -lt 3600 ] || { echo "SERVER TIMEOUT"; exit 1; }
  sleep 10
done
echo "READY after ${SECONDS}s"
echo "plugin source: ${SRC:-image}"

module load Local-LAIF lumi-aif-singularity-bindings
RUN=(singularity exec "${IMAGE}")
bench() {  # name, endpoint, concurrency, prompts, seed
  local backend=openai-chat; [ "$2" = /v1/completions ] && backend=openai
  echo "=== $1: $2 c=$3 n=$4 seed=$5 ==="
  "${RUN[@]}" vllm bench serve --backend "${backend}" --endpoint "$2" \
    --base-url "${URL}" --model "${NAME}" --tokenizer "${MODEL}" --tokenizer-mode mistral \
    --dataset-name random --random-input-len 1024 --random-output-len 512 --ignore-eos \
    --num-prompts "$4" --max-concurrency "$3" --seed "$5" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
    --save-result --result-dir "${LOG}" --result-filename "$1.json" \
    | grep -E "Output token throughput|Total generated tokens|Mean TTFT|Median TPOT|Median E2EL|Successful"
}
bench warmup /v1/chat/completions 4 4 1
bench chat_c1 /v1/chat/completions 1 4 2
bench comp_c1 /v1/completions 1 4 3
bench chat_c64 /v1/chat/completions 64 128 4
bench comp_c64 /v1/completions 64 128 5
bench chat_c64_again /v1/chat/completions 64 128 6
"${RUN[@]}" python "${HERE}/eval/tool_call_check.py" "${URL}" "${NAME}" | tee "${LOG}/tools.txt"
