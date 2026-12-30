#!/bin/bash
#SBATCH --job-name=nano-validate
#SBATCH --account=project_462000131
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=nano-validate-%j.out
# Serve Nano with serve.sh and check it through the API (ML4's validate_prod.sh, one card).
# From the repository root:
#
#   sbatch repro/mistral5_nano_gfx90a/validate.sh [extra vllm serve arguments]
#
# Gates: smoke, GSM8K 200 (4096 tokens, 64 concurrent), needles at LONG_LENGTHS (default
# 16k / 31k / 62k / 114k). Reported, not gated yet (phase 3): tool calls and reasoning
# effort, decode sweep at 1 / 32 / 64 users (1024:512 random prompts, a fresh --seed per
# phase so no phase reuses another's prompts).
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
HERE="${REPO}/repro/mistral5_nano_gfx90a"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
MODEL="$(readlink -f "${MODEL:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/NemoChonk-Nano-95B-A7B-Preview}")"
NAME=mistral-5-nano
LOG="${REPO}/benchmarks/results/nano/validate_${SLURM_JOB_ID}"
mkdir -p "${LOG}"
git -C "${REPO}" log --oneline -1 | tee "${LOG}/commit.txt"

MODEL="${MODEL}" bash "${HERE}/serve.sh" "$@" > "${LOG}/server.log" 2>&1 &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null || true' EXIT
URL="http://$(hostname):8000"

SECONDS=0
until curl -fsS --max-time 5 "${URL}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || grep -qE "EngineDeadError|Engine core initialization failed|Traceback" "${LOG}/server.log"; then
    echo "SERVER FAILED after ${SECONDS}s"; grep -B2 -A25 -m3 "Traceback\|Error" "${LOG}/server.log" | tail -60; exit 1
  fi
  [ "${SECONDS}" -lt 3600 ] || { echo "SERVER TIMEOUT"; exit 1; }
  sleep 10
done
echo "READY after ${SECONDS}s"
grep -hE "GPU KV cache size|Maximum concurrency|Model loading took|Available KV cache" "${LOG}/server.log" | sort -u | tail -6

module load Local-LAIF lumi-aif-singularity-bindings >/dev/null 2>&1
# The plugin on PYTHONPATH: vllm bench loads the tokenizer through Nano's config.
RUN=(singularity exec -B /pfs --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" "${CONTAINER}")
echo "=== one chat request (body on error) ==="
curl -sS --max-time 300 "${URL}/v1/chat/completions" -H "Content-Type: application/json" \
  -d '{"model":"'"${NAME}"'","messages":[{"role":"user","content":"What is 2+2? Answer briefly."}],"max_tokens":256,"reasoning_effort":"low"}' \
  | tee "${LOG}/chat_once.json"; echo
[ -z "${CHAT_ONLY:-}" ] || exit 0
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
STATUS=0
export PROBE_TEMPLATE_KWARGS=0
"${RUN[@]}" python "${HERE}/eval/smoke.py" "${URL}" "${NAME}" | tee "${LOG}/smoke.txt" || STATUS=1
"${RUN[@]}" python "${HERE}/eval/probe.py" --base-url "${URL}" --model "${NAME}" \
  --gsm8k-parquet "${GSM8K}" --gsm8k-n 200 --gsm8k-max-tokens 4096 --concurrency 64 \
  --timeout 3600 --out "${LOG}/probe.json" || STATUS=1
"${RUN[@]}" python "${HERE}/eval/long_context_check.py" "${URL}" "${NAME}" "${GSM8K}" \
  ${LONG_LENGTHS:-16000 31000 62000 114000} | tee "${LOG}/long.txt" || STATUS=1
"${RUN[@]}" python "${HERE}/eval/tool_call_check.py" "${URL}" "${NAME}" | tee "${LOG}/tools.txt" \
  || echo "TOOLS FAILED (reported only until phase 3)"
bench() {  # concurrency, prompts, result name, seed
  "${RUN[@]}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "${URL}" --model "${NAME}" --tokenizer "${MODEL}" --tokenizer-mode mistral \
    --dataset-name random --random-input-len 1024 --random-output-len 512 --ignore-eos \
    --num-prompts "$2" --max-concurrency "$1" --seed "$4" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
    --save-result --result-dir "${LOG}" --result-filename "$3.json" \
    | grep -E "Output token throughput|Mean TTFT|Median TPOT|P99 TPOT|Successful|Error" || true
}
echo "=== warm-up ==="; bench 4 4 warmup 1
for c in ${CONCURRENCIES:-1 32 64}; do
  n=$((c * 2)); [ "${n}" -lt 4 ] && n=4
  echo "=== bench c=${c} n=${n} ==="; bench "${c}" "${n}" "serve_c${c}" "$((c + 100 + RANDOM))"
done
echo "VALIDATE STATUS=${STATUS} (results in ${LOG})"
exit "${STATUS}"
