#!/bin/bash
# Serve Mistral 5 Nano Preview on 2 GCDs (TP=2, one MI250X card) from the LAIF image with
# the plugin on PYTHONPATH (development form; phase 5 builds an image like ML4's).
# Run inside an allocation with 2 GPUs, e.g. from validate.sh, or:
#   salloc -p small-g -N1 --gpus-per-node=2 --cpus-per-task=14 --mem=120G -t 2:00:00
#   repro/mistral5_nano_gfx90a/serve.sh [extra vllm serve arguments]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
MODEL="${MODEL:-/flash/${SLURM_JOB_ACCOUNT:-project_462000131}/${USER}/NemoChonk-Nano-95B-A7B-Preview}"
MODEL="$(readlink -f "${MODEL}")"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
PORT="${PORT:-8000}"
SPEC=()  # MTP=N: N-token speculation with the checkpoint's MTP head (1 layer, trained depth 3)
# PREFIX_CACHING=1: vLLM's prefix caching; the GDP (recurrent) layers run in its 'align' mode,
# which saves their state at block boundaries during chunked prefill (the fork's own
# checkpoints ride on its cuDNN prefill, NVIDIA only).
PREFIX=(--no-enable-prefix-caching)
[ "${PREFIX_CACHING:-0}" = 1 ] && PREFIX=(--enable-prefix-caching --mamba-cache-mode align)
# VISION=1: the Pixtral vision encoder too (images in chat requests), as VLLM_NANO_VISION=1.
[ "${VISION:-0}" = 1 ] && export VLLM_NANO_VISION=1
SIZES="1,2,4,8,16,24,32,40,48,56,64"  # CUDA graph batch sizes in tokens: 64 sequences
if [ -n "${MTP:-}" ]; then
  SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}")
  # A decode step carries 1 + MTP tokens a sequence: capture up to 64 sequences of those
  # (with sizes up to 64 tokens only, 32 users ran without graphs: job 24796851).
  SIZES="$(for n in 1 2 4 8 16 24 32 40 48 56 64; do printf '%s,' $((n * (MTP + 1))); done)"
  SIZES="${SIZES%,}"
fi
[ -f "${MODEL}/params.json" ] || { echo "MODEL=${MODEL}: no params.json"; exit 1; }
module load Local-LAIF lumi-aif-singularity-bindings >/dev/null 2>&1
echo "API: http://$(hostname):${PORT}/v1 (ready when the log shows 'Application startup complete')"
export VLLM_USE_BREAKABLE_CUDAGRAPH=1    # CUDA graphs around the plugin's ops (wrong tokens without)
export OMP_NUM_THREADS=1                 # vLLM 0.30's threaded weight copies defeat Lustre read-ahead
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}" VLLM_CACHE_ROOT="/tmp/vllm-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${USER}" MIOPEN_USER_DB_PATH="/tmp/miopen-config-${USER}"
SHM="/tmp/shm-${SLURM_JOB_ID}"
mkdir -p "${SHM}"
exec srun --ntasks=1 --overlap --kill-on-bad-exit=1 \
  singularity exec -B /pfs -B "${SHM}:/dev/shm" \
  --env "PYTHONPATH=${HERE}:/opt/venv/lib/python3.12/site-packages" "${CONTAINER}" \
  bash -c 'export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}"; exec vllm serve "$@"' bash \
    "${MODEL}" --served-model-name mistral-5-nano --host 0.0.0.0 --port "${PORT}" \
    --tokenizer-mode mistral --config-format mistral --load-format mistral --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --max-model-len "${MAX_MODEL_LEN:-131072}" --max-num-seqs 64 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 \
    "${PREFIX[@]}" \
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":['"${SIZES}"']}' \
    --enable-prompt-tokens-details \
    --enable-auto-tool-choice --tool-call-parser mistral --reasoning-parser mistral \
    --structured-outputs-config '{"backend":"guidance"}' \
    "${SPEC[@]}" "$@"
