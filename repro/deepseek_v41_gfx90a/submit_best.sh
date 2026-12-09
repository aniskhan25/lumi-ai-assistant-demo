#!/bin/bash
# Submit best.env's configuration with a fixed workload, for A/B runs between builds:
#   repro/deepseek_v41_gfx90a/submit_best.sh bench   [sbatch args]   # GSM8K 200 + needles + decode sweep 1/16/32/64
#   repro/deepseek_v41_gfx90a/submit_best.sh agentic [sbatch args]   # 32 agentic conversations (agentic_bench.py)
#   repro/deepseek_v41_gfx90a/submit_best.sh prefill [sbatch args]   # cold prefill TTFT at 4k / 16k / 30k
# CLONE=<another clone> runs that clone's best.env and run_v4_serve.sh (e.g. the vLLM 0.26
# branch, with its own container default). One build per allocation: a run's first requests
# pay one-time compilation, so builds are never compared inside one job.
set -euo pipefail
MODE="${1:?bench|agentic}"; shift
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
  *) echo "mode: bench|agentic|prefill"; exit 2 ;;
esac
exec sbatch --time="${TIME:-02:30:00}" --job-name="dsv41-${MODE}" "$@" repro/deepseek_v41_gfx90a/run_v4_serve.sh
