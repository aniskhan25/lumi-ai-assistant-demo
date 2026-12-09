#!/bin/bash
#SBATCH --job-name=ml4-serve
#SBATCH --account=project_462000131
#SBATCH --partition=standard-g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --output=ml4-serve-%j.out
# Mistral Large 4 (Quark MXFP4) on 2 LUMI-G nodes, TP16 + EP, with the lumi_ml4 plugin from
# this directory, then the correctness checks. From the repository root:
#
#   sbatch repro/mistral_large4_gfx90a/serve_2node.sh
#   EAGER=0 KV=fp8 DIAG=1 LONG=1 sbatch repro/mistral_large4_gfx90a/serve_2node.sh
#
# EAGER=1 (default): no CUDA graphs; EAGER=0 CG_SIZES=1,2,4: graph sizes; CG_MODE=NONE: torch.compile without graphs. EP=0: TP-only MoE. KV=auto|fp8: latent cache dtype. PROBE=1: smoke, GSM8K
# (PROBE_GSM8K_N, default 200; PROBE_GSM8K_TOKENS, default 4096: the model reasons by
# default), needles. DIAG=1: decode vs prefill. LONG=1: needles at
# 16k / 31k. BENCH=1: decode sweep at 1 / 32 / 64 users (see below). STACKS=1: Python stacks of all processes at the first engine stall. HOLD=1: keep serving after the checks until the walltime. PROFILE=1: see below. Extra vllm serve
# arguments: EXTRA="...". UTIL (default 0.90 with graphs, which the profile counts,
# 0.85 eager or with DIAG=1): prompt_logprobs over the 204 800-token vocabulary needs
# ~6 GiB the profile run does not see; eager at 0.90 runs out of memory on them.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
HERE="${REPO}/repro/mistral_large4_gfx90a"
MODEL="${MODEL:-/flash/${SLURM_JOB_ACCOUNT}/${USER}/Mistral-Large-4-1T-A52B-Quark-MXFP4}"
CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
NNODES="${SLURM_JOB_NUM_NODES}"
PORT="${PORT:-8000}"
LOG="${REPO}/benchmarks/results/ml4/job_${SLURM_JOB_ID}"
mkdir -p "${LOG}"
[ -f "${MODEL}/params.json" ] || { echo "MODEL=${MODEL}: no params.json"; exit 1; }

UTIL_DEFAULT=0.85; [ "${EAGER:-1}" = 0 ] && [ "${DIAG:-0}" != 1 ] && UTIL_DEFAULT=0.90
ARGS=(--served-model-name ml4 --host 0.0.0.0 --port "${PORT}"
      --tokenizer-mode mistral --config-format mistral --load-format mistral --dtype bfloat16
      --tensor-parallel-size $((8 * NNODES))
      --moe-backend triton_unfused --kv-cache-dtype "${KV:-auto}"
      --max-model-len "${MAX_LEN:-32768}" --max-num-seqs "${SEQS:-64}"
      --max-num-batched-tokens "${BATCHED:-4096}"
      --gpu-memory-utilization "${UTIL:-${UTIL_DEFAULT}}" --enable-prompt-tokens-details)
[ "${EP:-1}" = 1 ] && ARGS+=(--enable-expert-parallel)
if [ "${EAGER:-1}" = 1 ]; then
  ARGS+=(--enforce-eager)
else
  ARGS+=(--compilation-config "{\"cudagraph_mode\":\"${CG_MODE:-PIECEWISE}\"${CG_SIZES:+,\"cudagraph_capture_sizes\":[${CG_SIZES}]}}")
  # With graphs, async scheduling deadlocks the 2-node server: an inter-node RCCL Tree or
  # Ring all-reduce in a replayed graph never receives node 2's data while the worker's
  # output thread waits on the step's event (rocgdb, job 24286890). ASYNC=1 to retry.
  [ "${ASYNC:-0}" = 1 ] || ARGS+=(--no-async-scheduling)
fi
# PROFILE=1: torch profiler (after the other checks) over 64-token decodes at PROF_CONC
# users (default "1 32"); traces and per-rank kernel tables to ${LOG}/prof/c<N>.
[ "${PROFILE:-0}" = 1 ] && ARGS+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${LOG}/prof\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"delay_iterations\":4}")
# shellcheck disable=SC2206
ARGS+=(${EXTRA:-})

module load Local-LAIF lumi-aif-singularity-bindings
HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
MASTER_PORT="1${SLURM_JOB_ID: -4}"
# A private /dev/shm per node (another job's epilog can wipe the node-wide one) and a
# node-local Triton cache (a cache on Lustre shared across nodes hangs compilation).
srun --ntasks="${NNODES}" --ntasks-per-node=1 mkdir -p "/tmp/shm-${SLURM_JOB_ID}"
[ "${STACKS:-0}" = 1 ] && mkdir -p "${LOG}/stacks"

cat > "${LOG}/rank.sh" <<EOF
#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES="\${ROCR_VISIBLE_DEVICES}"
export PYTHONPATH="${HERE}:/opt/venv/lib/python3.12/site-packages"
export TRITON_CACHE_DIR="/tmp/triton-${SLURM_JOB_ID}"
export VLLM_CACHE_ROOT="/tmp/vllm-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${USER}" MIOPEN_USER_DB_PATH="/tmp/miopen-config-${USER}"
export FI_MR_CACHE_MONITOR=userfaultfd   # multi-node RCCL hang (laifs-container-recipes#44)
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_ENGINE_READY_TIMEOUT_S=6000
# vLLM 0.30 loads with OMP_NUM_THREADS = CPUs / workers (7 here; 0.26 used 1); threaded
# copies from the mmapped checkpoint defeat Lustre read-ahead (DSV4.1: 998 s vs 179 s).
export OMP_NUM_THREADS=1
export LUMI_ML4_STACKS="$([ "${STACKS:-0}" = 1 ] && echo "${LOG}/stacks")"
RANK=\${SLURM_PROCID}
EXTRA_RANK=()
[ "\${RANK}" = 0 ] || EXTRA_RANK=(--headless)
exec vllm serve "${MODEL}" ${ARGS[*]@Q} \\
  --nnodes ${NNODES} --node-rank "\${RANK}" --master-addr ${HEAD_NODE} --master-port ${MASTER_PORT} \\
  "\${EXTRA_RANK[@]}" > "${LOG}/server_rank\${RANK}.log" 2>&1
EOF
chmod +x "${LOG}/rank.sh"
echo "serve: ${ARGS[*]}" | tee "${LOG}/args.txt"

srun --ntasks="${NNODES}" --ntasks-per-node=1 --kill-on-bad-exit=0 \
  singularity exec -B "/tmp/shm-${SLURM_JOB_ID}:/dev/shm" -B "/flash/${SLURM_JOB_ACCOUNT}" \
  "${CONTAINER}" "${LOG}/rank.sh" &
SERVER=$!
cleanup() {
  kill "${SERVER}" 2>/dev/null || true
  srun --overlap --ntasks="${NNODES}" --ntasks-per-node=1 bash -c '
    for p in $(pgrep -u "$USER" -f "vllm serve|VLLM::"); do
      tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qx "SLURM_JOB_ID=$SLURM_JOB_ID" && kill $p
    done; exit 0' 2>/dev/null || true
}
trap cleanup EXIT

SECONDS=0
until curl -fsS --max-time 5 "http://${HEAD_NODE}:${PORT}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || grep -qE "died unexpectedly|EngineDeadError|Engine core initialization failed|Traceback" "${LOG}"/server_rank*.log 2>/dev/null; then
    echo "SERVER FAILED after ${SECONDS}s"; for f in "${LOG}"/server_rank*.log; do echo "--- ${f}"; grep -B2 -A25 -m3 "Traceback\|Error" "${f}" | tail -60; done
    exit 1
  fi
  [ "${SECONDS}" -lt 5400 ] || { echo "SERVER TIMEOUT"; exit 1; }
  sleep 10
done
echo "READY after ${SECONDS}s"
grep -hE "KV cache|Maximum concurrency|Model loading took|weights" "${LOG}/server_rank0.log" | tail -6

if [ "${STACKS:-0}" = 1 ]; then
  # On the first engine stall, SIGUSR1 every vLLM process on both nodes: each prints its
  # threads' Python stacks to ${LOG}/stacks/stacks-<host>-<pid>.txt (sitecustomize.py), and
  # py-spy --native dumps to ${LOG}/spy (PYSPY: path to the py-spy binary), and rocgdb's
  # in-flight GPU dispatches per worker to ${LOG}/gpu (tools/gpu_dump.sh).
  ( until grep -q "No available shared memory broadcast block" "${LOG}/server_rank0.log" 2>/dev/null; do
      sleep 15; done
    srun --overlap --ntasks="${NNODES}" --ntasks-per-node=1 \
      env PYSPY="${PYSPY:-py-spy}" "${HERE}/tools/spy_dump.sh" "${LOG}/spy"
    srun --overlap --ntasks="${NNODES}" --ntasks-per-node=1 bash -c "
      for f in ${LOG}/stacks/stacks-\$(hostname)-*.txt; do p=\${f##*-}; kill -USR1 \${p%.txt}; done; exit 0"
    srun --overlap --gpus-per-node=8 --ntasks="${NNODES}" --ntasks-per-node=1 \
      singularity exec "${CONTAINER}" "${HERE}/tools/gpu_dump.sh" "${LOG}/gpu"
    sleep 5
    echo "STACKS dumped at ${SECONDS}s" ) &
fi
URL="http://${HEAD_NODE}:${PORT}"
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
RUN=(singularity exec "${CONTAINER}")
STATUS=0
export PROBE_TEMPLATE_KWARGS=0
"${RUN[@]}" python "${HERE}/eval/smoke.py" "${URL}" ml4 | tee "${LOG}/smoke.txt" || STATUS=1
if [ "${DIAG:-0}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/decode_vs_prefill.py" --base-url "${URL}" --model ml4 \
    --gsm8k-parquet "${GSM8K}" --out "${LOG}/diag.json" || STATUS=1
fi
if [ "${PROBE:-1}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/probe.py" --base-url "${URL}" --model ml4 \
    --gsm8k-parquet "${GSM8K}" --gsm8k-n "${PROBE_GSM8K_N:-200}" \
    --gsm8k-max-tokens "${PROBE_GSM8K_TOKENS:-4096}" --concurrency "${PROBE_CONC:-64}" --timeout 3600 --out "${LOG}/probe.json" || STATUS=1
fi
if [ "${LONG:-0}" = 1 ]; then
  "${RUN[@]}" python "${HERE}/eval/long_context_check.py" "${URL}" ml4 "${GSM8K}" ${LONG_LENGTHS:-16000 31000} \
    | tee "${LOG}/long.txt" || STATUS=1
fi
# BENCH=1: streaming `vllm bench serve` sweep as on the V4.1 branch (run_v4_serve.sh), random
# WORKLOADS in:out tokens (default 1024:512, --ignore-eos) at CONCURRENCIES (1 32 64),
# PROMPTS_PER_SLOT (2) prompts per slot, after a warm-up.
if [ "${BENCH:-0}" = 1 ]; then
  bench() {  # concurrency, prompts, input len, output len, result name
    # The plugin's config parser (sitecustomize) reads params.json; stock 0.26 cannot.
    "${RUN[@]}" env PYTHONPATH="${HERE}:/opt/venv/lib/python3.12/site-packages" \
      vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
      --base-url "${URL}" --model ml4 --tokenizer "${MODEL}" --tokenizer-mode mistral \
      --dataset-name random --random-input-len "$3" --random-output-len "$4" --ignore-eos \
      --num-prompts "$2" --max-concurrency "$1" \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
      --save-result --result-dir "${LOG}" --result-filename "$5.json" \
      | grep -E "Output token throughput|Mean TTFT|Median TPOT|P99 TPOT|Successful|Error" || STATUS=1
  }
  WORKLOADS="${WORKLOADS:-1024:512}"
  first="${WORKLOADS%% *}"
  echo "=== warm-up ==="; bench 4 4 "${first%%:*}" "${first##*:}" warmup
  for w in ${WORKLOADS}; do
    for c in ${CONCURRENCIES:-1 32 64}; do
      n=$((c * ${PROMPTS_PER_SLOT:-2})); [ "${n}" -lt 4 ] && n=4
      echo "=== bench c=${c} n=${n} in:out=${w} ==="
      bench "${c}" "${n}" "${w%%:*}" "${w##*:}" "serve_c${c}_i${w%%:*}_o${w##*:}"
    done
  done
fi
if [ "${PROFILE:-0}" = 1 ]; then
  decode() {  # n concurrent 64-token decodes; wait on these pids only (not the server)
    local pids=()
    for _ in $(seq "$1"); do
      curl -s -m 600 "${URL}/v1/chat/completions" -H "Content-Type: application/json" -d \
        '{"model":"ml4","messages":[{"role":"user","content":"Tell a long story about the sea."}],"max_tokens":64,"ignore_eos":true}' \
        > /dev/null & pids+=($!)
    done; wait "${pids[@]}"
  }
  decode 4  # warm
  for c in ${PROF_CONC:-1 32}; do
    curl -s -m 300 -X POST "${URL}/start_profile" || STATUS=1
    decode "${c}"
    curl -s -m 600 -X POST "${URL}/stop_profile" || STATUS=1
    sleep 60  # traces are written after stop
    mkdir -p "${LOG}/prof/c${c}"; find "${LOG}/prof" -maxdepth 1 -type f -exec mv {} "${LOG}/prof/c${c}/" \;
    echo "PROFILE c=${c}: $(ls "${LOG}/prof/c${c}" | wc -l) files"
  done
fi
echo "CHECKS STATUS=${STATUS} (results in ${LOG})"
if [ "${HOLD:-0}" = 1 ]; then wait "${SERVER}"; fi
exit "${STATUS}"
