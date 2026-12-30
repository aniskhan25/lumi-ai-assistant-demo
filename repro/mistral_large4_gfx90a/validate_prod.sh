#!/bin/bash
#SBATCH --job-name=ml4-validate
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --output=ml4-validate-%j.out
# Check the production branch (prod/mistral-large4-gfx90a) as users run it: its serve.sh,
# unchanged, from its image, then this branch's checks against the API. From the
# repository root:
#
#   PROD=/path/to/prod-clone sbatch repro/mistral_large4_gfx90a/validate_prod.sh [extra vllm serve arguments]
#
# Checks: smoke, tool calls and reasoning (eval/tool_call_check.py), GSM8K 200 (4096 tokens, 64 concurrent), needles at LONG_LENGTHS (default
# 16k / 31k / 62k / 114k), decode sweep at 1 / 32 / 64 users (1024:512 random prompts, a
# fresh --seed per phase: phases with one seed reused earlier prompts from the prefix cache,
# 44-75 % hits, which flattered TTFT and throughput up to job 24766360).
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
HERE="${REPO}/repro/mistral_large4_gfx90a"
PROD="${PROD:-/scratch/${SLURM_JOB_ACCOUNT}/${USER}/lumi-ai-assistant-demo-ml4-prod}"
IMAGE="${IMAGE:-${PROD}/lumi-ml4.sif}"
MODEL="${MODEL:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/Mistral-Large-4-1T-A52B-Quark-MXFP4}"
NAME=mistral-large-4
LOG="${REPO}/benchmarks/results/ml4/validate_${SLURM_JOB_ID}"
mkdir -p "${LOG}"
git -C "${PROD}" log --oneline -1 | tee "${LOG}/prod_commit.txt"

(cd "${PROD}" && SLURM_SUBMIT_DIR="${PROD}" IMAGE="${IMAGE}" MODEL="${MODEL}" \
  bash serve.sh "$@") > "${LOG}/server.log" 2>&1 &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null || true' EXIT
HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
URL="http://${HEAD_NODE}:8000"

SECONDS=0
until curl -fsS --max-time 5 "${URL}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || grep -qE "EngineDeadError|Engine core initialization failed|Traceback" "${LOG}/server.log"; then
    echo "SERVER FAILED after ${SECONDS}s"; grep -B2 -A25 -m3 "Traceback\|Error" "${LOG}/server.log" | tail -60; exit 1
  fi
  [ "${SECONDS}" -lt 3600 ] || { echo "SERVER TIMEOUT"; exit 1; }
  sleep 10
done
echo "READY after ${SECONDS}s"
grep -hE "GPU KV cache size|Maximum concurrency|Model loading took|prefix caching" "${LOG}/server.log" | sort -u | tail -6

module load Local-LAIF lumi-aif-singularity-bindings
RUN=(singularity exec "${IMAGE}")
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
STATUS=0
export PROBE_TEMPLATE_KWARGS=0
"${RUN[@]}" python "${HERE}/eval/smoke.py" "${URL}" "${NAME}" | tee "${LOG}/smoke.txt" || STATUS=1
"${RUN[@]}" python "${HERE}/eval/tool_call_check.py" "${URL}" "${NAME}" | tee "${LOG}/tools.txt" || STATUS=1
"${RUN[@]}" python "${HERE}/eval/probe.py" --base-url "${URL}" --model "${NAME}" \
  --gsm8k-parquet "${GSM8K}" --gsm8k-n 200 --gsm8k-max-tokens 4096 --concurrency 64 \
  --timeout 3600 --out "${LOG}/probe.json" || STATUS=1
"${RUN[@]}" python "${HERE}/eval/long_context_check.py" "${URL}" "${NAME}" "${GSM8K}" \
  ${LONG_LENGTHS:-16000 31000 62000 114000} | tee "${LOG}/long.txt" || STATUS=1
bench() {  # concurrency, prompts, result name, seed
  "${RUN[@]}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "${URL}" --model "${NAME}" --tokenizer "${MODEL}" --tokenizer-mode mistral \
    --dataset-name random --random-input-len 1024 --random-output-len 512 --ignore-eos \
    --num-prompts "$2" --max-concurrency "$1" --seed "$4" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
    --save-result --result-dir "${LOG}" --result-filename "$3.json" \
    | grep -E "Output token throughput|Mean TTFT|Median TPOT|P99 TPOT|Successful|Error" || STATUS=1
}
echo "=== warm-up ==="; bench 4 4 warmup 1
for c in ${CONCURRENCIES:-1 32 64}; do
  n=$((c * 2)); [ "${n}" -lt 4 ] && n=4
  echo "=== bench c=${c} n=${n} ==="; bench "${c}" "${n}" "serve_c${c}" "$((c + 100))"
done
echo "VALIDATE STATUS=${STATUS} (results in ${LOG})"
exit "${STATUS}"
