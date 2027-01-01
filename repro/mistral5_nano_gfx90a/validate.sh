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
# 16k / 31k / 62k / 114k), tool calls and reasoning effort. Reported: decode sweep at
# 1 / 32 / 64 users (1024:512 random prompts, a fresh --seed per phase so no phase reuses
# another's prompts).
#
# RELEASE=/path/to/lumi-mistral5-nano: check the release as users run it: its serve.sh,
# unchanged, from its image (lumi-mistral5-nano.sif), with its defaults (MTP=3, prefix
# caching on, so the prefix check runs unless PREFIX_CACHING=0). The checks run from the
# same image.
#
# CHECKS=0: skip the checks (tuning runs: decode sweep only). PROFILE=1: torch profiler
# over 64-token decodes at PROF_CONC users (default "1 32"), traces to ${LOG}/prof/c<N>
# (summarise with tools/prof_summary.py). CONCURRENCIES: the sweep (default "1 32 64").
# BENCH_DATA=gsm8k: natural prompts (GSM8K test questions 500-1011, "solve it step by
# step", output capped at 512 but may end at EOS) instead of random tokens, which make
# speculative decoding look far worse than it is (V4.1: acceptance 1.2-2.4 vs 3.7-4.0).
# VISION=1: serve with the vision encoder and run eval/vision_eval.py after the checks
# (generated-image sanity, gated; CV-Bench and DocVQA on VISION_N items each, default 200,
# reported). VISION_ONLY=1: only that, no other checks or bench.
# PREFIX_CACHING=1: serve with prefix caching and gate on eval/prefix_cache_check.py (V4.1's:
# hits against two cold runs' spread, then agentic turns) before the other checks.
# AGENTIC=1: eval/agentic_bench.py after the bench (AGENTIC_CONVS, default "32"; AGENT_* env).
# Compare PREFIX_CACHING=1 against 0 in separate allocations.
set -euo pipefail
if [ "${VISION_ONLY:-0}" = 1 ]; then export VISION=1 CHECKS=0; fi

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
HERE="${REPO}/repro/mistral5_nano_gfx90a"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
MODEL="$(readlink -f "${MODEL:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/NemoChonk-Nano-95B-A7B-Preview}")"
NAME=mistral-5-nano
LOG="${REPO}/benchmarks/results/nano/validate_${SLURM_JOB_ID}"
mkdir -p "${LOG}"
git -C "${REPO}" log --oneline -1 | tee "${LOG}/commit.txt"
if [ -n "${RELEASE:-}" ]; then
  export PREFIX_CACHING="${PREFIX_CACHING:-1}"
  git -C "${RELEASE}" log --oneline -1 | tee "${LOG}/release_commit.txt"
fi

EXTRA=()
[ "${PROFILE:-0}" = 1 ] && EXTRA+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${LOG}/prof\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"delay_iterations\":4}")
if [ -n "${RELEASE:-}" ]; then
  (cd "${RELEASE}" && SLURM_SUBMIT_DIR="${RELEASE}" MODEL="${MODEL}" \
    bash serve.sh ${EXTRA[@]+"${EXTRA[@]}"} "$@") > "${LOG}/server.log" 2>&1 &
else
  MODEL="${MODEL}" bash "${HERE}/serve.sh" ${EXTRA[@]+"${EXTRA[@]}"} "$@" > "${LOG}/server.log" 2>&1 &
fi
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
[ -n "${RELEASE:-}" ] && RUN=(singularity exec -B /pfs "${RELEASE}/lumi-mistral5-nano.sif")
echo "=== one chat request (body on error) ==="
curl -sS --max-time 300 "${URL}/v1/chat/completions" -H "Content-Type: application/json" \
  -d '{"model":"'"${NAME}"'","messages":[{"role":"user","content":"What is 2+2? Answer briefly."}],"max_tokens":256,"reasoning_effort":"low"}' \
  | tee "${LOG}/chat_once.json"; echo
[ -z "${CHAT_ONLY:-}" ] || exit 0
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
STATUS=0
export PROBE_TEMPLATE_KWARGS=0
if [ "${PREFIX_CACHING:-0}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/prefix_cache_check.py" "${URL}" "${NAME}" "${GSM8K}" \
    ${PREFIX_ARGS:-16000 24 6} | tee "${LOG}/prefix.txt" || STATUS=1
fi
if [ "${CHECKS:-1}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/smoke.py" "${URL}" "${NAME}" | tee "${LOG}/smoke.txt" || STATUS=1
  "${RUN[@]}" python "${HERE}/eval/probe.py" --base-url "${URL}" --model "${NAME}" \
    --gsm8k-parquet "${GSM8K}" --gsm8k-n 200 --gsm8k-max-tokens 4096 --concurrency 64 \
    --timeout 3600 --out "${LOG}/probe.json" || STATUS=1
  "${RUN[@]}" python "${HERE}/eval/long_context_check.py" "${URL}" "${NAME}" "${GSM8K}" \
    ${LONG_LENGTHS:-16000 31000 62000 114000} | tee "${LOG}/long.txt" || STATUS=1
  "${RUN[@]}" python "${HERE}/eval/tool_call_check.py" "${URL}" "${NAME}" | tee "${LOG}/tools.txt" || STATUS=1
fi
if [ "${VISION:-0}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/vision_eval.py" "${URL}" "${NAME}" "${LOG}/vision.json" \
    "${VISION_N:-200}" | tee "${LOG}/vision.txt" || STATUS=1
  grep -q '"sanity_pass": true' "${LOG}/vision.txt" || STATUS=1
  [ "${VISION_ONLY:-0}" = 1 ] && { echo "VALIDATE STATUS=${STATUS} (results in ${LOG})"; exit "${STATUS}"; }
fi
DATA=(--dataset-name random --random-input-len 1024 --random-output-len 512 --ignore-eos)
if [ "${BENCH_DATA:-random}" = gsm8k ]; then
  "${RUN[@]}" python -c "
import json, sys, pandas as pd
q = pd.read_parquet(sys.argv[1])['question'].tolist()[500:1012]
with open(sys.argv[2], 'w') as f:
    for x in q:
        f.write(json.dumps({'prompt': x + ' Solve it step by step.'}) + '\n')
" "${GSM8K}" "${LOG}/bench_gsm8k.jsonl"
  DATA=(--dataset-name custom --dataset-path "${LOG}/bench_gsm8k.jsonl" --custom-output-len 512)
fi
bench() {  # concurrency, prompts, result name, seed
  "${RUN[@]}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "${URL}" --model "${NAME}" --tokenizer "${MODEL}" --tokenizer-mode mistral \
    "${DATA[@]}" \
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
if [ "${PROFILE:-0}" = 1 ]; then
  decode() {  # n concurrent 64-token decodes
    local pids=()
    for _ in $(seq "$1"); do
      curl -s -m 600 "${URL}/v1/chat/completions" -H "Content-Type: application/json" -d \
        '{"model":"'"${NAME}"'","messages":[{"role":"user","content":"Tell a long story about the sea."}],"max_tokens":64,"ignore_eos":true,"reasoning_effort":"low"}' \
        > /dev/null & pids+=($!)
    done; wait "${pids[@]}"
  }
  decode 4
  for c in ${PROF_CONC:-1 32}; do
    curl -s -m 300 -X POST "${URL}/start_profile" || STATUS=1
    decode "${c}"
    curl -s -m 600 -X POST "${URL}/stop_profile" || STATUS=1
    sleep 60
    mkdir -p "${LOG}/prof/c${c}"; find "${LOG}/prof" -maxdepth 1 -type f -exec mv {} "${LOG}/prof/c${c}/" \;
    echo "PROFILE c=${c}: $(ls "${LOG}/prof/c${c}" | wc -l) files"
  done
fi
if [ "${AGENTIC:-0}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/agentic_bench.py" "${URL}" "${NAME}" "${GSM8K}" \
    "${LOG}/agentic.jsonl" ${AGENTIC_CONVS:-32} | tee "${LOG}/agentic.txt" || STATUS=1
fi
echo "VALIDATE STATUS=${STATUS} (results in ${LOG})"
exit "${STATUS}"
