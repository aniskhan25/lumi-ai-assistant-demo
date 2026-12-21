#!/bin/bash
#SBATCH --job-name=dsv41-imgcheck
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem-per-gpu=60G
#SBATCH --time=01:15:00
#SBATCH --output=dsv41-imgcheck-%j.out
# A branch checkout's built image through its own serve.sh (VISION passed through): GSM8K
# probe and tool calls; with VISION=1 also vision_eval.py on 100 + 100 items.
#   BRANCH_DIR=<checkout with lumi-dsv41.sif> [VISION=1] sbatch imgcheck.sh
# See README.md.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR}"  # the dev folder of setup_dev.sh; submit from there
DEV="${REPO:-/scratch/project_462000131/${USER}/lumi-ai-assistant-demo-dsv41-030}"  # a checkout of this branch (probe.py, tool_call_check.py)
MODEL="${MODEL:-/flash/project_462000131/${USER}/DeepSeek-V4.1-Flash}"
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
OUT="${HERE}/results/${SLURM_JOB_ID}"; mkdir -p "${OUT}"
export PORT="$((20000 + SLURM_JOB_ID % 20000))" MODEL SLURM_SUBMIT_DIR="${BRANCH_DIR}" VISION="${VISION:-0}"
cd "${BRANCH_DIR}"
echo "branch dir ${BRANCH_DIR} ($(cat COMMIT)); VISION=${VISION}; node $(hostname)"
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
grep -aE "ViT model|Encoder cache|Loading weights took|Reading [0-9]+ of|GPU KV cache size|limit_mm_per_prompt" "${OUT}/server.log" \
  | grep -v "Worker_TP[1-7]" | sed "s/^([^)]*) //" | cut -c1-200 || true
module load Local-LAIF lumi-aif-singularity-bindings
RUN=(singularity exec "${BRANCH_DIR}/lumi-dsv41.sif")
"${RUN[@]}" python -c "import importlib.metadata as m, lumi_dsv41; print('plugin', m.version('lumi-dsv41'), lumi_dsv41.__file__)"
"${RUN[@]}" python "${DEV}/repro/lexivo_mimo_gfx90a/probe.py" --base-url "http://127.0.0.1:${PORT}" \
  --model deepseek-v4.1-flash --gsm8k-parquet "${GSM8K}" --gsm8k-n 200 --out "${OUT}/probe.json" | tail -2 || true
"${RUN[@]}" python "${DEV}/repro/deepseek_v41_gfx90a/tool_call_check.py" "http://127.0.0.1:${PORT}" deepseek-v4.1-flash | tail -1 || true
if [ "${VISION}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/vision_eval.py" "http://127.0.0.1:${PORT}" deepseek-v4.1-flash "${MODEL}" "${OUT}/vision.json" 100 \
    | grep -E "PASS|FAIL|CV-Bench|DocVQA|VISION_SUMMARY" | cut -c1-200 || true
else
  "${RUN[@]}" python - "${PORT}" <<'PY' || true
import json, sys, urllib.request, urllib.error
body = json.dumps({"model": "deepseek-v4.1-flash", "max_tokens": 8, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="}},
    {"type": "text", "text": "What is this?"}]}]}).encode()
try:
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=120)
    print("IMAGE_WITHOUT_VISION accepted (unexpected)")
except urllib.error.HTTPError as e:
    print(f"IMAGE_WITHOUT_VISION rejected with HTTP {e.code} (expected): {e.read()[:160]!r}")
PY
fi
grep -aciE "out of memory|OutOfMemory" "${OUT}/server.log" | sed "s/^/OOM lines in server log: /" || true
