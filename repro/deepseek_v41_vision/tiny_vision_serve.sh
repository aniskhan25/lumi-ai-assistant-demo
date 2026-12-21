#!/bin/bash
# Inside the container on one GCD (via dev.sh): the tiny V4.1 with a 2-layer vision tower,
# dummy weights, served through the plugin with DSV41_VISION=1; then vision_smoke.py.
# EXTRA="..." appends vllm serve flags.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SNAP="${SNAP:-/flash/project_462000131/${USER}/DeepSeek-V4.1-Flash}"
TINY="/scratch/project_462000131/${USER}/dsv41-tiny-vision"
mkdir -p "${HERE}/logs"; LOG="${HERE}/logs/tiny-$(date +%m%d-%H%M%S).log"
python "${HERE}/tiny_vision_config.py" "${SNAP}" "${TINY}" || exit 1
export VLLM_USE_V2_MODEL_RUNNER=1 AMDGCN_USE_BUFFER_OPS="${AMDGCN_USE_BUFFER_OPS:-0}" DSV41_VISION=1
export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="/scratch/project_462000131/${USER}/vllm-cache"
PORT=$((30000 + RANDOM % 20000))
vllm serve "${TINY}" --served-model-name tiny --port "${PORT}" --load-format dummy \
  --tensor-parallel-size "${TP:-1}" --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching --kv-cache-dtype fp8 \
  --moe-backend triton_unfused --limit-mm-per-prompt '{"image":4}' \
  ${EAGER---enforce-eager} ${EXTRA:-} > "${LOG}" 2>&1 &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null; wait ${SERVER} 2>/dev/null' EXIT
SECONDS=0
until curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || [ "${SECONDS}" -gt 1200 ] \
      || grep -aqE "EngineDeadError|Engine core initialization failed" "${LOG}"; then
    echo "SERVER_FAILED after ${SECONDS}s (${LOG})"
    grep -vE "amdsmi|pynvml|FutureWarning" "${LOG}" | grep -E "Error|error|Traceback|File \"|raise|^\S" | tail -40
    exit 1
  fi
  sleep 3
done
echo "SERVER_READY after ${SECONDS}s (${LOG})"
grep -aE "vit attention|ViT model|Vision|vision|encoder" "${LOG}" | grep -v amdsmi | cut -c1-200 | head -8
${CHECK:-python ${HERE}/vision_smoke.py} "http://127.0.0.1:${PORT}" tiny ${CHECK_ARGS:-}; STATUS=$?
[ "${STATUS}" != 0 ] && grep -vE "amdsmi|pynvml" "${LOG}" | grep -E "Error|Traceback|File \"" | tail -30
exit "${STATUS}"
