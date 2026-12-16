#!/bin/bash
#SBATCH --job-name=dsv4-serve
#SBATCH --account=project_462000131
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem-per-gpu=60G
#SBATCH --time=02:00:00
#SBATCH --output=dsv4-serve-%j.out

# Phase 0 for DeepSeek-V4.1-Flash, end to end: serve DeepSeek-V4-Flash, which LAIF's
# vLLM 0.26 supports natively and which shares V4.1's sparse-MLA attention, indexer and
# compressor design, on one LUMI-G node with the stock container, no plugin. Then the
# smoke and output-correctness probes. A Lexivo report (Oct 2026) had V4-Flash starting
# on vLLM 0.22.1 and then producing NaN logits.
#
#   sbatch repro/deepseek_v41_gfx90a/run_v4_serve.sh              # from the repo root
#   EXTRA_VLLM_ARGS="..." sbatch ...                               # override/extend flags
#   MORE_VLLM_ARGS="..."                                           # append flags, keep defaults
#   PROBE=0 BENCH=1                                                # speed sweep instead of probe
#   BENCH_DATA=gsm8k                                               # natural prompts, not random tokens
#   COMPILE=1                                                      # CUDA graphs, not eager
#   COMPILE=1 CUDAGRAPH_MODE=FULL_AND_PIECEWISE TRITON_LOGITS=1        # also full decode graphs
#   NO_ASYNC=1                                                     # --no-async-scheduling
#   NUMA_BIND=1                                                    # pin workers to their GCD's CCD
#   BF16_LINEAR=1                                                  # block-FP8 dense linears in bf16
#     (activations still FP8-rounded; BF16_ACT=bf16 skips that and costs accuracy)
#   FP8_ROUND=torch                                                # vLLM quantiser + dequant instead of the fused kernel
#   PROFILE=1 PROBE=0                                              # torch-profile decode at
#     c=1 and c=32 (eager: kernels in graphs can't be attributed); rank-0 component split
#     by repro/dsv4_flash_debug/analyze_trace.py
#     (with COMPILE=1 also graph_trace.py: idle and host-late gaps per step; STEP_MOE=43
#      without MTP)
#     (needed with TRITON_LOGITS=1: with async scheduling the server hangs after a few
#      decode steps, jobs 23518755, 23519175; the torch fallback's per-sequence syncs hid it)
#
# Phase-0 workarounds, both off by default (see README):
#   AMDGCN_USE_BUFFER_OPS=0  Triton 3.6's AMD CanonicalizePointers pass asserts on V4's
#                            fused q/kv RMSNorm kernel (pointer chosen inside an if);
#                            this env var skips that pass (job 23491948)
#   INDEXER_GATE=1           lift 0.26's aiter-only gate on the sparse indexer
#                            (indexer_gate/, job 23492281)
#   TORCH_MHC=1              (branch bug/dsv4-flash-gfx90a-garbage) turn off the TileLang
#                            hyper-connection kernels on gfx90a, as 0.26 does on gfx942.
#                            Uses repro/dsv4_flash_debug/plugin, which also carries the
#                            indexer gate (DSV4_INDEXER_GATE).
#   MHC_FIX=triton|wave64    instead of TORCH_MHC: keep the fused TileLang mHC path and
#                            replace only its wrong pre "big fuse" kernel (plugin mhc_fix.py)
#   MHC_CHECK=1              (eager) log mHC calls that are non-finite or differ from the reference
#   MHC_NATIVE=head,fusedpost,fused,pre   route those mHC ops to reference kernels (bisection)
#   MHC_META=1 / MHC_NANTRACE=1   log mHC argument layouts / where a NaN first appears (graph-safe)
#   ROUTER_GUARD=1|0|count   nan_to_num MoE gate logits before ROCm top-k (default 1; plugin router_guard.py)
#   GRAPH_DIFF=1             rerun each graph step eagerly, log first diverging layer site
#   SPARSE_SPLIT=1           split-K sparse attention decode (vLLM gates it to gfx942/950; plugin sparse_split.py;
#                            V41: =N sets the query cutoff, default 16;
#                            superseded there by SPARSE_DECODE=1)
#   SPARSE_SPLIT_MAX=16      ... (V4) for decode batches of at most this many queries
#   CUSTOM_AR=copy|fence     vLLM custom all-reduce instead of RCCL (vLLM gates it to gfx94x/95x; 1 = copy)
#   CUSTOM_AR_MAX_MB=N       largest message for it (vLLM: 8 MB; V4.1 prefill chunks are ~20 MB)
#   SCORE_GEMM=1             compressor score GEMMs in Triton instead of hipBLASLt's fp32-MFMA kernel (plugin score_gemm.py)
#   MOE_SMALL=1              MoE at decode sizes: pack_bitmatrix row block, expert GEMM tiles (plugin moe_small.py)
#   GATE_GEMM=1              MoE router GEMM in Triton with fp32 logits (plugin moe_small.py)
#   MTP=N                    speculative decoding with V4's MTP layer, N draft tokens (1 is best above 1 user;
#                            needs TRITON_LOGITS=1 for the indexer at next_n = N + 1)
#   NANFILL=1                fill fresh float allocations with NaN (exposes reads of unwritten memory)
#
# DeepSeek-V4.1-Flash (V41=1): the lumi_dsv41 plugin (this directory) on Model Runner V2.
# It carries its own gfx90a fixes (no TileLang mHC, indexer gate, chunked logits), so
# TORCH_MHC/MHC_FIX/INDEXER_GATE/TRITON_LOGITS are refused; BF16_LINEAR and ROUTER_GUARD
# (0.26 modules V4.1 still uses) come from the V4 plugin as before.
#
# Multi-node (V4.1 needs two nodes): `sbatch --nodes=2 ...` serves TP=8 per node with
# pipeline parallelism across nodes (PP defaults to the node count), one vLLM per node via
# srun; rank 0 runs the API server on this node, the others are --headless. Logs of
# ranks > 0 go to server-rank<N>.log.
set -euo pipefail

CONTAINER="${CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif}"
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
MODEL_DIR="models--deepseek-ai--DeepSeek-V4-Flash"; [ "${V41:-0}" = 1 ] && MODEL_DIR="models--deepseek-ai--DeepSeek-V4.1-Flash"
SNAPSHOT="$(ls -d /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/${MODEL_DIR}/snapshots/* | head -n1)"
# V4.1 loads from the LUMI-F copy (stage_flash.sh) when present: from scratch, 8 ranks
# each reading 476 GB took >1 h (the page cache cannot hold it beside the pinned Engram).
FLASH="/flash/${SLURM_JOB_ACCOUNT}/${USER}/DeepSeek-V4.1-Flash"
[ "${V41:-0}" = 1 ] && [ -f "${FLASH}/config.json" ] && SNAPSHOT="${FLASH}"
GSM8K="$(ls /scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache/hub/datasets--openai--gsm8k/snapshots/*/main/test-00000-of-00001.parquet | head -n1)"
PORT="$((20000 + ${SLURM_JOB_ID} % 20000))"   # shared nodes share ports
LOG="${REPO}/benchmarks/results/dsv4$([ "${V41:-0}" = 1 ] && echo 1 || true)-flash/job_${SLURM_JOB_ID}"
mkdir -p "${LOG}"

module load Local-LAIF lumi-aif-singularity-bindings
export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}"
export HF_HOME="/scratch/${SLURM_JOB_ACCOUNT}/${USER}/hf-cache" HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="/scratch/${SLURM_JOB_ACCOUNT}/${USER}/vllm-cache"
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${USER}" MIOPEN_USER_DB_PATH="/tmp/miopen-config-${USER}"
# Triton's compile cache off $HOME (100k-file quota; ~/.triton reached 88k files and
# compiles failed with "Disk quota exceeded"), one per image (Triton 3.7.1 here). Multi-node
# runs keep it node-local: a cache shared across nodes on Lustre hangs start-up.
if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton-${SLURM_JOB_ID}}"
else
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/${SLURM_JOB_ACCOUNT}/${USER}/triton-cache-laif20261203}"
fi
# Shared node: a co-tenant's job end wipes /dev/shm (laifs-container-recipes#46).
SHM="/tmp/shm-${SLURM_JOB_ID}"; mkdir -p "${SHM}"
RUN=(singularity exec -B "${SHM}:/dev/shm")
# The container sets PYTHONPATH itself, overriding the host value; pass ours with --env.
PLUGIN=0; { [ "${TORCH_MHC:-0}" = 1 ] || [ -n "${MHC_FIX:-}" ]; } && PLUGIN=1
if [ "${V41:-0}" = 1 ]; then
  if [ "${TORCH_MHC:-0}" = 1 ] || [ -n "${MHC_FIX:-}" ] || [ "${INDEXER_GATE:-0}" = 1 ]; then
    echo "V41=1: TORCH_MHC/MHC_FIX/INDEXER_GATE target 0.26's V4 modules, which V4.1 replaces"; exit 2
  fi
  # TRITON_LOGITS=1: lumi_dsv41's tiled-cache decode logits kernel (paged_logits.py)
  # instead of upstream's per-sequence torch loop. LOGITS_CHECK=N compares N calls.
  export DSV41_TRITON_LOGITS="${TRITON_LOGITS:-0}" DSV41_LOGITS_CHECK="${LOGITS_CHECK:-0}"
  # MHC_TRITON=1: mHC delayed pre and post in Triton (lumi_dsv41/mhc_triton.py), not torch
  export DSV41_MHC_TRITON="${MHC_TRITON:-0}"
  TRITON_LOGITS=0  # not the V4 plugin's kernel (row-major cache)
  # SPARSE_SPLIT=1: lumi_dsv41's split-K decode gate for V4.1's vendored attention ops; the
  # V4 plugin's would patch 0.26's module and select gfx950-only kernels there.
  export DSV41_SPARSE_SPLIT="${SPARSE_SPLIT:-0}"; SPARSE_SPLIT=0
  # SPARSE_DECODE=1: lumi_dsv41/sparse_decode.py for all decode batch sizes (wraps the
  # SPARSE_SPLIT gate when both are set, so it wins)
  export DSV41_SPARSE_DECODE="${SPARSE_DECODE:-0}"
  # PREFILL_LOGITS=1: the indexer's prefill logits in Triton (lumi_dsv41/mqa_logits.py)
  export DSV41_PREFILL_LOGITS="${PREFILL_LOGITS:-0}"
  # SPARSE_PREFILL=1: the sparse-attention prefill kernel without software pipelining (2.2x)
  export DSV41_SPARSE_PREFILL="${SPARSE_PREFILL:-0}"
  # Prefix caching without replay (lumi_dsv41/circular_buffer.py), on by default for V4.1
  # (PREFIX_CACHING=0 turns it off); PREFIX_CHECK=1 compares hit and cold outputs
  # (prefix_cache_check.py). The plugin sets the sparse sliding-window retention below
  # itself too, for a plain `vllm serve`.
  PREFIX_CACHING="${PREFIX_CACHING:-1}"
  export DSV41_PREFIX_CACHING="${PREFIX_CACHING}"
  # V4.1 has 43 sliding-window layers in 15 groups of 32-token blocks and 4 compressed
  # layers in one: with dense retention every sliding-window block is hashed and queued
  # for reuse, so a cached prefix is evicted after 200-400k tokens of other prefill (job
  # 23910870), not the 2.24M the pool holds. Keep sliding-window tails once per
  # RETENTION tokens and at each prompt's end (the next agentic turn's hit) only. The
  # plugin turns it into vLLM 0.30's cache_config.prefix_cache_retention_interval
  # (RETENTION=dense: dense; =0: 0.30's default, semantic checkpoints only).
  export DSV41_RETENTION="${RETENTION:-4096}"
  # CUSTOM_AR=1 comes from the V4 plugin (custom_ar.py): model-independent.
  # MOE_SMALL=1: only moe_small's pack_bitmatrix row blocks (shape-free); its expert GEMM
  # tiles are for V4's TP shapes (N 512 per rank), V4.1 runs whole experts under EP.
  export DSV41_MOE_PACK="${MOE_SMALL:-0}"; MOE_SMALL=0
  # MOE_TILES=1: V4.1's own expert GEMM tiles (lumi_dsv41/__init__.py, test_moe_matmul.py)
  export DSV41_MOE_TILES="${MOE_TILES:-0}"
  # GATE_GEMM=1: V4's router GEMM via score_mm with V4.1's tiles (lumi_dsv41/__init__.py)
  export DSV41_GATE_GEMM="${GATE_GEMM:-0}"; GATE_GEMM=0
  if [ "${MTP:-0}" != 0 ]; then echo "V41=1: V4.1 has no V4-style MTP; its drafter is DSpark (DSPARK=N)"; exit 2; fi
  # DSPARK=5: speculative decoding with V4.1's DSpark drafter (mtp.* weights), 5 draft
  # tokens per step (its block size; 0.26 refuses fewer, 7 trips its V4 KV page packer)
  [ "${DSPARK:-0}" != 0 ] && SPEC_EXTRA="--speculative-config {\"method\":\"dspark\",\"num_speculative_tokens\":${DSPARK}}"
  # SCORE_GEMM patches V4's attention class; V4.1 runs only 4 fp32 score GEMMs per step
  # (0.3 ms at 32 users, graph profile job 23701511, vs 62 / 4 ms on V4).
  if [ "${SCORE_GEMM:-0}" != 0 ]; then echo "V41=1: SCORE_GEMM targets V4's attention class"; exit 2; fi
  # COMPILE=1: 0.26 auto-enables breakable CUDA graphs (PIECEWISE without torch.compile)
  # only for its own model names; for V4.1 it falls back to eager without saying so
  # (job 23653728: "torch.compile is turned on, but the model ... does not support it").
  [ "${COMPILE:-0}" = 1 ] && export VLLM_USE_BREAKABLE_CUDAGRAPH=1
  PLUGIN=1; export VLLM_USE_V2_MODEL_RUNNER=1
fi
if [ "${PLUGIN}" = 1 ]; then
  export DSV4_TORCH_MHC="${TORCH_MHC:-0}" DSV4_MHC_FIX="${MHC_FIX:-}" DSV4_MHC_CHECK="${MHC_CHECK:-0}" DSV4_MHC_NATIVE="${MHC_NATIVE:-}" DSV4_MHC_META="${MHC_META:-0}" DSV4_MHC_NANTRACE="${MHC_NANTRACE:-0}" DSV4_NANFILL="${NANFILL:-0}" DSV4_STACK_DIR="${LOG}/stacks" DSV4_INDEXER_GATE="${INDEXER_GATE:-0}"
  export DSV4_TRITON_PAGED_LOGITS="${TRITON_LOGITS:-0}" DSV4_PAGED_LOGITS_CHECK="${LOGITS_CHECK:-0}"
  export DSV4_BF16_LINEAR="${BF16_LINEAR:-0}" DSV4_BF16_LINEAR_ACT="${BF16_ACT:-fp8}" DSV4_FP8_ROUND="${FP8_ROUND:-triton}" DSV4_ROUTER_GUARD="${ROUTER_GUARD:-1}" DSV4_GRAPH_DIFF="${GRAPH_DIFF:-0}" DSV4_SPARSE_SPLIT="${SPARSE_SPLIT:-0}" DSV4_SPARSE_SPLIT_MAX="${SPARSE_SPLIT_MAX:-16}" DSV4_CUSTOM_AR="${CUSTOM_AR:-0}" DSV4_CUSTOM_AR_MAX_MB="${CUSTOM_AR_MAX_MB:-}" DSV4_SCORE_GEMM="${SCORE_GEMM:-0}" DSV4_MOE_SMALL="${MOE_SMALL:-0}" DSV4_GATE_GEMM="${GATE_GEMM:-0}"
  PP_DIRS="${REPO}/repro/dsv4_flash_debug/plugin"
  [ "${V41:-0}" = 1 ] && PP_DIRS="${REPO}/repro/deepseek_v41_gfx90a:${PP_DIRS}"
  RUN+=(--env "PYTHONPATH=${PP_DIRS}:/opt/venv/lib/python3.12/site-packages")
elif [ "${INDEXER_GATE:-0}" = 1 ]; then
  RUN+=(--env "PYTHONPATH=${REPO}/repro/deepseek_v41_gfx90a/indexer_gate:/opt/venv/lib/python3.12/site-packages")
fi
RUN+=("${CONTAINER}")
echo "AMDGCN_USE_BUFFER_OPS=${AMDGCN_USE_BUFFER_OPS:-unset} INDEXER_GATE=${INDEXER_GATE:-0} TORCH_MHC=${TORCH_MHC:-0} MHC_FIX=${MHC_FIX:-} MHC_NATIVE=${MHC_NATIVE:-} MHC_CHECK=${MHC_CHECK:-0} TRITON_LOGITS=${TRITON_LOGITS:-0} NO_ASYNC=${NO_ASYNC:-0} BF16_LINEAR=${BF16_LINEAR:-0} BF16_ACT=${BF16_ACT:-fp8} COMPILE=${COMPILE:-0} ROUTER_GUARD=${ROUTER_GUARD:-1} GRAPH_DIFF=${GRAPH_DIFF:-0} SPARSE_SPLIT=${SPARSE_SPLIT:-0}/${SPARSE_SPLIT_MAX:-16} CUSTOM_AR=${CUSTOM_AR:-0} SCORE_GEMM=${SCORE_GEMM:-0} MOE_SMALL=${MOE_SMALL:-0} GATE_GEMM=${GATE_GEMM:-0} MTP=${MTP:-0} NUMA_BIND=${NUMA_BIND:-0} CUDAGRAPH_MODE=${CUDAGRAPH_MODE:-PIECEWISE}"

# MXFP4 experts: on ROCm vLLM's automatic MoE backend choice is aiter only (as for MiMo),
# so ask for the Triton dequantising one. V4's attention stores K/V only as fp8_ds_mla
# (job 23491881: "fp8_ds_mla layout only supports fp8 kv-cache, got auto").
# Eager by default: fewer moving parts. COMPILE=1 drops --enforce-eager (branch
# perf/dsv4-flash-gfx90a-compile, needs TORCH_MHC=1 INDEXER_GATE=1). V4 on 0.26 is not
# torch.compiled; it uses "breakable" graphs. PIECEWISE, because FULL graphs capture the
# indexer, whose torch paged-MQA-logits fallback calls .item() per sequence and cannot be
# captured (job 23512857); in PIECEWISE the indexer and attention run as eager breaks.
# TRITON_LOGITS=1 replaces that fallback with a capturable kernel, so FULL_AND_PIECEWISE
# (vLLM's default: whole decode steps as one graph) can be tried.
# MAX_CAPTURE=N: capture graphs up to N tokens (vLLM's default 512), so prefill chunks up to
# N run their graphable parts as graphs instead of ~1,800 eager launches.
# GC_LOG=1 / GC_FREEZE=1: Python GC timing / gc.freeze after capture (hooks.py:_gc_control).
export DSV41_GC_LOG="${GC_LOG:-0}" DSV41_GC_FREEZE="${GC_FREEZE:-0}"
# EXPERT_COUNTS=1: per-layer router expert counts to ${LOG}/expert_counts.json (hooks.py)
if [ "${EXPERT_COUNTS:-0}" = 1 ]; then export DSV41_EXPERT_COUNTS="${LOG}/expert_counts.json"; fi
# EXPERT_PLACEMENT=<json> (or 1: expert_placement_gsm8k.json): balanced expert placement (hooks.py)
if [ "${EXPERT_PLACEMENT:-0}" = 1 ]; then EXPERT_PLACEMENT="${REPO}/repro/deepseek_v41_gfx90a/expert_placement_gsm8k.json"; fi
if [ "${EXPERT_PLACEMENT:-0}" != 0 ]; then export DSV41_EXPERT_PLACEMENT="${EXPERT_PLACEMENT}"; fi
if [ "${COMPILE:-0}" = 1 ]; then
  DEFAULT_EXTRA="--moe-backend triton_unfused --compilation-config {\"cudagraph_mode\":\"${CUDAGRAPH_MODE:-PIECEWISE}\"$([ -n "${MAX_CAPTURE:-}" ] && echo ",\"max_cudagraph_capture_size\":${MAX_CAPTURE}" || true)}"
else DEFAULT_EXTRA="--moe-backend triton_unfused --enforce-eager"; fi
# V4.1 experts are 2304 wide. Under TP=8 each rank's 288 is rounded up to 512 by 0.26's
# ROCm MXFP4 sizing (multiples of 256): 62 GiB of weights per GCD, OOM. Expert parallel
# keeps whole experts (2304 = 9 x 256), no padding.
[ "${V41:-0}" = 1 ] && DEFAULT_EXTRA="${DEFAULT_EXTRA} --enable-expert-parallel"
[ "${NO_ASYNC:-0}" = 1 ] && DEFAULT_EXTRA="${DEFAULT_EXTRA} --no-async-scheduling"
[ "${MTP:-0}" != 0 ] && DEFAULT_EXTRA="${DEFAULT_EXTRA} --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}"
[ -n "${SPEC_EXTRA:-}" ] && DEFAULT_EXTRA="${DEFAULT_EXTRA} ${SPEC_EXTRA}"
# NUMA_BIND=1: pin each worker to its GCD's CCD (LUMI-G map; core 0 of each CCD is reserved)
# and NUMA node. Graph-mode profiles showed a random rank's host launching late.
[ "${NUMA_BIND:-0}" = 1 ] && DEFAULT_EXTRA="${DEFAULT_EXTRA} --numa-bind --numa-bind-nodes 3 3 1 1 0 0 2 2 --numa-bind-cpus 49-55 57-63 17-23 25-31 1-7 9-15 33-39 41-47"
PROF_DIR="${LOG}/profile"
[ "${PROFILE:-0}" = 1 ] && DEFAULT_EXTRA="${DEFAULT_EXTRA} --profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROF_DIR}\",\"ignore_frontend\":true}"
SERVE=(vllm serve "${SNAPSHOT}" --served-model-name dsv4 --port "${PORT}"
       --tensor-parallel-size 8 --max-model-len 32768 --max-num-seqs 32
       --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92
       $([ "${PREFIX_CACHING:-0}" = 1 ] && echo --enable-prefix-caching --enable-prompt-tokens-details || echo --no-enable-prefix-caching) --kv-cache-dtype fp8
       ${EXTRA_VLLM_ARGS:-${DEFAULT_EXTRA}} ${MORE_VLLM_ARGS:-})
NODES="${SLURM_JOB_NUM_NODES:-1}"
echo "Serving on ${NODES} node(s): ${SERVE[*]}"
echo "CPUs allowed: $(taskset -cp $$ | cut -d: -f2) ($(nproc))"
if [ "${NODES}" -gt 1 ]; then
  # Multi-node RCCL hangs creating communicators with the default MR cache monitor
  # (laifs-container-recipes#44, see launch_vllm_multinode_rank.sh).
  export FI_MR_CACHE_MONITOR="${FI_MR_CACHE_MONITOR:-userfaultfd}"
  SERVE+=(--pipeline-parallel-size "${PP:-${NODES}}" --distributed-executor-backend mp
          --nnodes "${NODES}" --master-port "$((PORT + 1))"
          --master-addr "$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n1)")
  # Per node: its own /dev/shm dir and GPU list; rank 0 logs to server.log. The command
  # goes in as arguments, so the JSON in --compilation-config survives unescaped.
  export SHM LOG
  srun --ntasks="${NODES}" --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    --kill-on-bad-exit=1 --export=ALL bash -c 'mkdir -p "${SHM}"
      export HIP_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES}"; R="${SLURM_PROCID}"
      if [ "${R}" = 0 ]; then exec "$@" --node-rank 0 > "${LOG}/server.log" 2>&1
      else exec "$@" --node-rank "${R}" --headless > "${LOG}/server-rank${R}.log" 2>&1; fi' \
    _ "${RUN[@]}" "${SERVE[@]}" &
else
  "${RUN[@]}" "${SERVE[@]}" > "${LOG}/server.log" 2>&1 &
fi
SERVER=$!
trap 'kill ${WATCH:-} 2>/dev/null || true; kill ${SERVER} 2>/dev/null; wait ${SERVER} 2>/dev/null; pkill -u ${USER} -f "VLLM::" 2>/dev/null || true' EXIT

# Hang watch: when vLLM says the workers stopped answering, dump their Python stacks
# (the plugin registers faulthandler on SIGUSR1).
if [ "${PLUGIN}" = 1 ]; then
  # vLLM also prints the stall message during startup warm-up: count only later ones.
  ( until grep -q "Application startup complete" "${LOG}/server.log" 2>/dev/null; do sleep 10; done
    stalls() { grep -c "No available shared memory broadcast block" "${LOG}/server.log" || true; }
    base=$(stalls)
    while sleep 20; do
      if [ "$(stalls)" -gt "${base}" ]; then
        D="${LOG}/stacks"; mkdir -p "${D}"
        echo "HANG $(date +%T): signalling $(pgrep -u "${USER}" -f "VLLM::" | wc -l) vLLM processes; dumps in ${D}"
        for k in 1 2; do "${RUN[@]}" rocm-smi --showuse --showmemuse > "${D}/gpu-use-${k}.txt" 2>&1; sleep 5; done
        pkill -USR1 -u "${USER}" -f "VLLM::" || true; sleep 10
        # Native stacks: a process stuck in a GPU sync or an RCCL call shows it here.
        for pid in $(pgrep -u "${USER}" -f "VLLM::(Worker_TP0|EngineCore)"); do
          timeout 180 "${RUN[@]}" rocgdb -p "${pid}" -batch -ex "thread apply all bt 25" \
            > "${D}/gdb-${pid}.txt" 2>&1 || true
        done
        echo "HANG: dumps written; stopping the server"; kill "${SERVER}" 2>/dev/null || true; break
      fi
    done ) &
  WATCH=$!
fi
# SAMPLE_MEM=N: every N s, GPU memory in use per GCD and the vLLM processes' host RSS,
# to ${LOG}/mem.txt (long-run stability).
if [ -n "${SAMPLE_MEM:-}" ]; then
  ( while sleep "${SAMPLE_MEM}"; do
      # timeout: one hung rocm-smi call stopped the sampler 75 min into job 24335645
      gpu=$(timeout 120 "${RUN[@]}" rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card/ {printf "%.1f ", $3/2^30}')
      rss=$(ps -u "${USER}" -o rss=,args= | awk '/VLLM::|vllm serve/ {s += $1} END {printf "%.1f", s/2^20}')
      echo "$(date +%T) gpu_used_GiB ${gpu}host_rss_GiB ${rss}" >> "${LOG}/mem.txt"
    done ) &
fi
SECONDS=0
until curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${SERVER}" 2>/dev/null || [ "${SECONDS}" -gt "${READY_TIMEOUT:-3600}" ]; then
    echo "SERVER_FAILED after ${SECONDS}s"; grep -v amdsmi "${LOG}/server.log" | tail -80
    for f in "${LOG}"/server-rank*.log; do [ -f "${f}" ] && { echo "--- ${f}"; grep -v amdsmi "${f}" | tail -40; }; done
    exit 1
  fi
  sleep 5
done
echo "SERVER_READY after ${SECONDS}s"
grep -hE "Loading weights took|Model loading took|backend|KV cache|Maximum concurrency|compil|[Gg]raph|cudagraph_mode|DSV4_BF16_LINEAR" "${LOG}/server.log" \
  | grep -vE "amdsmi|Worker_TP[1-9]" | head -24 || true   # head closes early: SIGPIPE

STATUS=0
# The Qwen3.8 branch's smoke_requests.py is not on this branch; the probe covers the
# same ground for correctness (non-finite logprobs, garbage, 2.3k/18.2k needle, GSM8K).
# DIAG=1: decode vs prefill logprobs on the same tokens, and gold-solution NLL
# (decode_vs_prefill.py), before the probe.
if [ "${DIAG:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/decode_vs_prefill.py" \
    --base-url "http://127.0.0.1:${PORT}" --model dsv4 --gsm8k-parquet "${GSM8K}" \
    --out "${LOG}/diag.json" || STATUS=1
fi
if [ "${PROBE:-1}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/lexivo_mimo_gfx90a/probe.py" \
    --base-url "http://127.0.0.1:${PORT}" --model dsv4 \
    --gsm8k-parquet "${GSM8K}" --gsm8k-n "${PROBE_GSM8K_N:-200}" --out "${LOG}/probe.json" \
    || STATUS=1
fi

# PREFIX_CHECK=1: prefix-cache hits against cold prefills, and agentic turns
if [ "${PREFIX_CHECK:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/prefix_cache_check.py" \
    "http://127.0.0.1:${PORT}" dsv4 "${GSM8K}" ${PREFIX_CHECK_ARGS:-} || STATUS=1
fi

# PREFIX_EVICT=1: how long a cached prefix survives other prefills (prefix_evict_probe.py)
if [ "${PREFIX_EVICT:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/prefix_evict_probe.py" \
    "http://127.0.0.1:${PORT}" dsv4 || STATUS=1
fi

# PREEMPT_CHECK=1: requests that start from a prefix hit, preempted mid-generation on a
# small KV pool (pass --gpu-memory-utilization), against the same requests unpreempted
if [ "${PREEMPT_CHECK:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/preempt_check.py" \
    "http://127.0.0.1:${PORT}" dsv4 "${GSM8K}" ${PREEMPT_ARGS:-} || STATUS=1
fi

# LONG_CHECK=1: needles and cold TTFT at long prompts (long_context_check.py; LONG_LENGTHS,
# default 32k 64k 118k); serve with --max-model-len 131072 in MORE_VLLM_ARGS
if [ "${LONG_CHECK:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/long_context_check.py" \
    "http://127.0.0.1:${PORT}" dsv4 "${GSM8K}" ${LONG_LENGTHS:-} || STATUS=1
fi

# TOOL_CHECK=1: tool calls and reasoning through the API (tool_call_check.py); serve with
# --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
if [ "${TOOL_CHECK:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/tool_call_check.py" \
    "http://127.0.0.1:${PORT}" dsv4 || STATUS=1
fi

# AGENTIC=1: concurrent conversations resending a growing context (agentic_bench.py);
# AGENTIC_CONVS (default "32 64") conversations at once, AGENT_* env for lengths and time
if [ "${AGENTIC:-0}" = 1 ]; then
  "${RUN[@]}" python "${REPO}/repro/deepseek_v41_gfx90a/agentic_bench.py" \
    "http://127.0.0.1:${PORT}" dsv4 "${GSM8K}" "${LOG}/agentic.jsonl" ${AGENTIC_CONVS:-32 64} || STATUS=1
fi

# BENCH=1: streaming `vllm bench serve` sweep, as for Qwen3.8-Flash (repro/qwen38_flash_gfx90a)
# so the numbers compare. Warm-up first: the first requests of an allocation pay one-time
# kernel compilation. PROMPTS_PER_SLOT is small because eager V4 is slow (~37 tok/s at c=16).
# BENCH_DATA=gsm8k: natural prompts instead of random tokens (GSM8K test questions after
# the probe's, "solve step by step"), output capped at the workload's length but allowed to
# end at EOS. Random-token prompts make speculative decoding look far worse than it is
# (DSpark acceptance length 1.2-2.4 there vs 3.7-4.0 on GSM8K text, job 23862125).
if [ "${BENCH_DATA:-random}" = gsm8k ]; then  # also feeds PROFILE=1
  "${RUN[@]}" python -c "
import json, sys, pandas as pd
q = pd.read_parquet(sys.argv[1])['question'].tolist()[500:1012]
with open(sys.argv[2], 'w') as f:
    for x in q:
        f.write(json.dumps({'prompt': x + ' Solve it step by step.'}) + '\n')
" "${GSM8K}" "${LOG}/bench_gsm8k.jsonl"
fi
if [ "${BENCH:-0}" = 1 ]; then
  bench() {  # concurrency, prompts, input len, output len, result name
    if [ "${BENCH_DATA:-random}" = gsm8k ]; then
      DATA=(--dataset-name custom --dataset-path "${LOG}/bench_gsm8k.jsonl" --custom-output-len "$4")
    else
      DATA=(--dataset-name random --random-input-len "$3" --random-output-len "$4" --ignore-eos)
    fi
    "${RUN[@]}" vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
      --base-url "http://127.0.0.1:${PORT}" --model dsv4 --tokenizer "${SNAPSHOT}" \
      $([ "${V41:-0}" = 1 ] || echo --tokenizer-mode deepseek_v4) "${DATA[@]}" \
      --num-prompts "$2" --max-concurrency "$1" \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
      --save-result --result-dir "${LOG}" --result-filename "$5.json" \
      | grep -E "Output token throughput|Mean TTFT|Median TPOT|P99 TPOT|Successful|Error" || true
  }
  WORKLOADS="${WORKLOADS:-1024:512}"
  first="${WORKLOADS%% *}"
  echo "=== warm-up ==="; bench 4 4 "${first%%:*}" "${first##*:}" warmup
  for w in ${WORKLOADS}; do
    for c in ${CONCURRENCIES:-1 4 16 32}; do
      n=$((c * ${PROMPTS_PER_SLOT:-2})); [ "${n}" -lt 4 ] && n=4
      echo "=== bench c=${c} n=${n} in:out=${w} ==="
      bench "${c}" "${n}" "${w%%:*}" "${w##*:}" "serve_c${c}_i${w%%:*}_o${w##*:}"
    done
  done
fi
# PROFILE_PREFILL=N: profile one prefill of an ~N-token prompt instead of decode
# (profile_prefill.py); the trace goes to profile/c1. PROFILE_SUFFIX=M (with
# PREFIX_CACHING=1): an agentic turn instead, a new ~M-token suffix on a cached N-token prefix.
if [ "${PROFILE:-0}" = 1 ]; then
  for c in ${PROFILE_CONCURRENCIES:-1 32}; do
    echo "=== profile c=${c} ==="
    if [ -n "${PROFILE_PREFILL:-}" ]; then
      "${RUN[@]}" python "${REPO}/repro/dsv4_flash_debug/profile_prefill.py" \
        "http://127.0.0.1:${PORT}" dsv4 "${PROFILE_PREFILL}" "${PROFILE_SUFFIX:-}" || STATUS=1
    else
    "${RUN[@]}" python "${REPO}/repro/dsv4_flash_debug/profile_decode.py" \
      "http://127.0.0.1:${PORT}" dsv4 "${c}" "${PROFILE_SECONDS:-5}" \
      "$([ "${BENCH_DATA:-random}" = gsm8k ] && echo "${LOG}/bench_gsm8k.jsonl" || true)" || STATUS=1
    fi
    sleep 20   # traces are written after /stop_profile returns
    mkdir -p "${PROF_DIR}/c${c}"
    find "${PROF_DIR}" -maxdepth 1 -type f -exec mv {} "${PROF_DIR}/c${c}/" \;
    ls -la "${PROF_DIR}/c${c}" | head
    rank0="$(ls "${PROF_DIR}/c${c}"/*rank0* "${PROF_DIR}/c${c}"/*.json.gz 2>/dev/null | head -1)"
    [ -n "${rank0}" ] && "${RUN[@]}" python "${REPO}/repro/dsv4_flash_debug/analyze_trace.py" "${rank0}"
    # Graph mode: idle time and host-late gaps per step (MoE layers per step: 43, +1 with MTP)
    [ -n "${rank0}" ] && [ "${COMPILE:-0}" = 1 ] && "${RUN[@]}" python \
      "${REPO}/repro/dsv4_flash_debug/graph_trace.py" "${rank0}" pack_bitmatrix "${STEP_MOE:-44}"
  done
fi
[ "${STATUS}" != 0 ] && { echo "--- server log tail ---"; grep -v amdsmi "${LOG}/server.log" | tail -60; }
exit "${STATUS}"
