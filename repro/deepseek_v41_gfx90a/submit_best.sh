#!/bin/bash
# Submit best.env's configuration with a fixed workload, for A/B runs between builds:
#   repro/deepseek_v41_gfx90a/submit_best.sh bench   [sbatch args]   # GSM8K 200 + needles + decode sweep 1/16/32/64
#   repro/deepseek_v41_gfx90a/submit_best.sh agentic [sbatch args]   # 32 agentic conversations (agentic_bench.py)
#   repro/deepseek_v41_gfx90a/submit_best.sh prefill [sbatch args]   # cold prefill TTFT at 4k / 16k / 30k
#   repro/deepseek_v41_gfx90a/submit_best.sh long    [sbatch args]   # 128k context: needles, GSM8K, decode
#   repro/deepseek_v41_gfx90a/submit_best.sh stability [sbatch args] # 64 agentic conversations, 2 h 15 min
# CLONE=<another clone> runs that clone's best.env and run_v4_serve.sh (e.g. the vLLM 0.26
# branch, with its own container default). One build per allocation: a run's first requests
# pay one-time compilation, so builds are never compared inside one job.
set -euo pipefail
MODE="${1:?bench|agentic|prefill|long|stability|tools}"; shift
CLONE="${CLONE:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${CLONE}"
set -a
# shellcheck disable=SC1091
. repro/deepseek_v41_gfx90a/best.env
set +a
export MORE_VLLM_ARGS="${VLLM_ARGS}" READY_TIMEOUT="${READY_TIMEOUT:-5400}"
case "${MODE}" in
  # 4 prompts per slot: the steady-state sweep behind best.env (job 23983327); the
  # script default of 2 is ramp- and tail-dominated (-16 % at 16 users, job 24311046).
  bench) export PROBE_GSM8K_N=200 BENCH=1 BENCH_DATA=gsm8k CONCURRENCIES="1 16 32 64" PROMPTS_PER_SLOT=4 ;;
  agentic) export PROBE=0 AGENTIC=1 AGENTIC_CONVS="${AGENTIC_CONVS:-32}" ;;
  # Cold prefill TTFT, one user, no prefix caching: best.env's 4k / 16k / 30k (job 23984875).
  prefill) export PROBE=0 PREFIX_CACHING=0 BENCH=1 WORKLOADS="4096:16 16384:16 30000:16" CONCURRENCIES=1 ;;
  # 128k context: needles at 32k / 64k / 118k, GSM8K, decode at 1 / 32 / 64 (job 24021643).
  long) export PROBE_GSM8K_N=200 LONG_CHECK=1 BENCH=1 BENCH_DATA=gsm8k CONCURRENCIES="1 32 64" \
          PROMPTS_PER_SLOT=4 MORE_VLLM_ARGS="${VLLM_ARGS} --max-model-len 131072" ;;
  # 64 agentic conversations, a 135-min window after a 5-min warm-up, progress every 10 min,
  # memory every 5 (job 23988580).
  stability) export PROBE_GSM8K_N=200 AGENTIC=1 AGENTIC_CONVS=64 AGENT_DURATION=8400 \
               AGENT_WARMUP=300 AGENT_REPORT_EVERY=600 SAMPLE_MEM=300 TIME="${TIME:-03:15:00}" ;;
  # Tool calls and reasoning with vLLM's V4.1 parsers (tool_call_check.py), then GSM8K.
  tools) export PROBE_GSM8K_N=200 TOOL_CHECK=1 MORE_VLLM_ARGS="${VLLM_ARGS} --enable-auto-tool-choice \
          --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41" TIME="${TIME:-01:00:00}" ;;
  *) echo "mode: bench|agentic|prefill|long|stability|tools"; exit 2 ;;
esac
exec sbatch --time="${TIME:-02:30:00}" --job-name="dsv41-${MODE}" "$@" repro/deepseek_v41_gfx90a/run_v4_serve.sh
