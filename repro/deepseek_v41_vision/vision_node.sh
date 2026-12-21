#!/bin/bash
#SBATCH --job-name=dsv41-vision
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem-per-gpu=60G
#SBATCH --time=02:00:00
#SBATCH --output=dsv41-vision-%j.out
# A production checkout on one node: its serve.sh with VISION=1, on LAIF's base image with the
# plugin from source (this directory on PYTHONPATH); text regression checks (GSM8K, tool
# calls, decode at 32/64 users), then vision_eval.py. See README.md.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR}"  # the dev folder of setup_dev.sh; submit from there
DEV="${REPO:-/scratch/project_462000131/${USER}/lumi-ai-assistant-demo-dsv41-030}"  # a checkout of this branch (probe.py, tool_call_check.py)
MODEL="${MODEL:-/flash/project_462000131/${USER}/DeepSeek-V4.1-Flash}"
BASE=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
OUT="${HERE}/results/${SLURM_JOB_ID}"; mkdir -p "${OUT}"
export PORT="$((20000 + SLURM_JOB_ID % 20000))" MODEL IMAGE="${BASE}" VISION=1 SLURM_SUBMIT_DIR="${HERE}"
export SINGULARITYENV_PYTHONPATH="${HERE}:/opt/venv/lib/python3.12/site-packages"
cd "${HERE}"
echo "plugin from ${HERE} ($(cat COMMIT 2>/dev/null)); node $(hostname)"
bash serve.sh > "${OUT}/server.log" 2>&1 &
SERVER=$!
trap "kill ${SERVER} 2>/dev/null; wait ${SERVER} 2>/dev/null; pkill -u ${USER} -f VLLM:: 2>/dev/null || true" EXIT
SECONDS=0
until curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || [ "${SECONDS}" -gt 3600 ]; then
    echo "SERVER_FAILED after ${SECONDS}s"; grep -avE "amdsmi|^W[0-9]{8}" "${OUT}/server.log" | grep -aE "Error|Traceback|File \"" | tail -40; exit 1
  fi
  sleep 5
done
echo "SERVER_READY after ${SECONDS}s"
grep -aE "lumi_dsv41|ViT model|MMEncoderAttention|Encoder cache|Loading weights took|DSpark draft model loaded|GPU KV cache size|Actual usage is|init engine" "${OUT}/server.log" \
  | grep -v "Worker_TP[1-7]" | sed "s/^([^)]*) //" | cut -c1-220 || true
module load Local-LAIF lumi-aif-singularity-bindings
RUN=(singularity exec --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" "${BASE}")
"${RUN[@]}" python "${DEV}/repro/lexivo_mimo_gfx90a/probe.py" --base-url "http://127.0.0.1:${PORT}" \
  --model deepseek-v4.1-flash --gsm8k-parquet "${GSM8K}" --gsm8k-n 200 --out "${OUT}/probe.json" || true
"${RUN[@]}" python "${DEV}/repro/deepseek_v41_gfx90a/tool_call_check.py" "http://127.0.0.1:${PORT}" deepseek-v4.1-flash | tail -1 || true
"${RUN[@]}" python "${HERE}/vision_eval.py" "http://127.0.0.1:${PORT}" deepseek-v4.1-flash "${MODEL}" "${OUT}/vision.json" 400 || true
"${RUN[@]}" python -c "
import json, sys, pandas as pd
q = pd.read_parquet(sys.argv[1])['question'].tolist()[500:1012]
with open(sys.argv[2], 'w') as f:
    for x in q:
        f.write(json.dumps({'prompt': x + ' Solve it step by step.'}) + '\n')
" "${GSM8K}" "${OUT}/bench_gsm8k.jsonl"
bench() {  # concurrency, prompts, name
  "${RUN[@]}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "http://127.0.0.1:${PORT}" --model deepseek-v4.1-flash --tokenizer "${MODEL}" \
    --dataset-name custom --dataset-path "${OUT}/bench_gsm8k.jsonl" --custom-output-len 512 \
    --num-prompts "$2" --max-concurrency "$1" --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,99 --save-result --result-dir "${OUT}" --result-filename "$3.json" \
    | grep -E "Output token throughput|Mean TTFT|Median TPOT" || true
}
echo "=== warm-up ==="; bench 4 4 warmup
for c in 32 64; do echo "=== bench c=${c} ==="; bench "${c}" "$((c * 4))" "decode_c${c}"; done
grep -aE "SpecDecoding metrics" "${OUT}/server.log" | tail -2 | cut -c1-220 || true
grep -aciE "out of memory|OutOfMemory" "${OUT}/server.log" | sed "s/^/OOM lines in server log: /" || true
