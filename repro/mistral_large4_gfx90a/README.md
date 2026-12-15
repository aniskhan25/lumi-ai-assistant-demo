# Mistral Large 4 on LUMI-G (MI250X, gfx90a)

Goal: serve Mistral Large 4, Mistral's open-weight frontier model (~1T parameters, 52B
active), on LUMI-G through a plugin on LAIF's vLLM 0.26. The plugin follows the
DeepSeek-V4.1 port (`prod/deepseek-v41-gfx90a`, development on `exp/deepseek-v41-gfx90a`).
The checkpoint is AMD's Quark MXFP4 build, run on **2 nodes (16 GCDs)**, language model
only.

> **vLLM 0.30 (LAIF 20261203, this branch), 2026-12-09: phase 1 passes** (job 24335412):
> kernel tests, tiny model eager and graphs, bf16 and FP8 cache, KV sharing bound. Three
> 0.30 fixes: indexer has no `skip_topk_buffer_clear`; triton_kernels refuses split-K for
> MXFP4 weights (moe_small drops it, keeps block_n); model runner v2 KV sharing for
> MLAAttention. **2-node serve passes too** (job 24336644, graphs, util 0.90): smoke
> 12/12, GSM8K 95 % of 200, needles 6/6 at 16k and 31k (TTFT 8.6 / 18 s), ready in 443 s
> with `OMP_NUM_THREADS=1`. **Speed matches 0.26: 18.2 / 218 / 348 tok/s** at 1 / 32 / 64
> users (job 24511909, GSM8K 95 %; 0.26: 18.5 / 222 / 356). Before that, 15.2 / 208 / 330:
> 0.30 also sends GateLinear's fp32 router logits through `torch.mm(out_dtype=fp32)` on
> ROCm, a hipBLASLt kernel of ~155 us at one token, +11 ms a step (profile job 24511494);
> the MoE layer now turns that path off (bf16 linear + cast, as on 0.26). Not split-K: the
> down GEMM's best 0.30 tile is split_k 1 already, and MXFP4 gate/up split-K
> (`VLLM_ML4_MX_SPLIT_K=1`, off) gains only 3-7 % on that kernel (job 24511347).
> Async scheduling with graphs still deadlocks the 2-node server on 0.30 (job 24515527):
> smoke 12/12, then under 64 concurrent GSM8K requests the engine's `sample_tokens` RPC
> timed out after 5 min; `--no-async-scheduling` stays.
>
> **Status on 0.26 (2026-12-08): phase 3 in progress; graphs, util 0.90 and MoE tiles: 18.5 / 222 / 356 tok/s at 1 / 32 / 64 users.** Mistral Large 4
> (Quark MXFP4) serves on 16 GCDs with TP16 + EP and PIECEWISE graphs (async scheduling
> off): GSM8K 94–96 % of 200 (every miss ran out of the 4 096-token budget while reasoning),
> needles 6/6 at 16k and 31k, decode agrees with prefill. 11 / 186 / 312 output tok/s at
> 1 / 32 / 64 users (1k-token prompts); 169k KV tokens per GCD at util 0.85. Next: FP8
> cache, util 0.90, then the per-step overhead (90 ms a token at one user).

## The checkpoint

`amd/Mistral-Large-4-1T-A52B-Quark-MXFP4` (created 2026-10-13, sha 793c850b): 54
`consolidated-*` shards, 577.9 GB, Mistral format (`params.json`, `tekken.json`). AMD
reports 99–100 % of the FP8 model's scores (GPQA, AIME26, MMLU-Pro, AA-LCR …).

- **Routed experts** (`layers.N.experts.E.w{1,2,3}`, 71 × 128): OCP MXFP4 weights (group
  32, e8m0 scales, `pack_method: reorder`) and *dynamic MXFP4 activations* (W4A4).
- **Everything else** keeps the base precision. That is FP8 e4m3 with 128-blocks for
  `wq`, `wo`, `indexer.wq_b`, the shared experts and the dense layer 0. `wkv_a_with_mqa`,
  `wkv_b`, `indexer.wk` / `weights_proj`, `gate`, `output` and DSpark stay bf16.
- The weight index also lists `lerope.alpha` (one tensor shared by all layers, see below)
  and `ssmax_scaling.{s,b}` per attention layer and per indexer.

The original `mistralai/Mistral-Large-4-1T-A52B` is 1.06 TB of block FP8. That needs 4
nodes, and FP8 MoE on gfx90a was ~7× slower than INT4 for DeepSeek-R1 (survey branch).

### Memory (16 GCDs, TP16 + EP)

| | per GCD |
|---|---|
| experts, MXFP4 (~547 GB / 16) | ~34 GB |
| attention, shared experts, dense layer 0, embeddings, head (~19B params as bf16, sharded) | ~3 GB |
| left at `--gpu-memory-utilization 0.92` for KV, activations, graphs | ~20 GB |

MLA's latent KV is replicated across TP ranks. 63 layers own a cache (9 borrow layer 35's),
at 656 B a token in the `fp8_ds_mla` layout, plus the indexer keys of 44 layers: ~46 KB a
token, ~300k tokens per GCD. TP8 × PP2 halves the per-GCD KV.

## The model (upstream vLLM main @ 566de59, `vllm/models/mistral/`)

`MistralLarge4ForConditionalGeneration`, 72 layers, hidden 6144, 128 routed experts (4
active) + 1 shared, moe_intermediate 6144, layer 0 dense, vocab 204 800.

- **Attention:** MLA without q-LoRA (64 heads, `kv_lora_rank` 512, rope 64, v 128). It is
  sparse (DSA) on every layer, top-k 2048, and runs absorbed (MQA over the 576-wide latent)
  for prefill as well as decode. It uses **vLLM's core `MLAAttention(use_sparse=True)`**,
  the same path as DeepSeek-V3.2, not a model-owned attention as V4.1 does.
- **Indexer:** 32 heads × 128, on 44 "full" layers. The other 28 reuse the top-k of the
  previous full layer (`index_sharing`). FP8 keys with ue8m0 scales in the ROCm 16×16
  SHUFFLE layout. LayerNorm (with bias) on its q input and k.
- **Cross-layer KV:** `kv_source_layers` makes layers 39, 43, …, 71 attend to layer 35's
  latent cache and skip their own writes (upstream PR #64095).
- **New compared with V3.2:**
  - NoPE every 4th layer: rope dims are zero, same cache layout.
  - SSMax, a scalable softmax: `q *= s·log(pos+1) + b` per head, in attention and in the indexer.
  - LeRoPE: a learned `exp(alpha)` on the YaRN frequencies.
  - Interleaved rope.
  - `final_logit_softcapping` 30.
- **DSpark draft:** 3 dense MLA layers with a sliding window, non-causal within the block,
  a recurrent Markov head (PRs #63795, #63796).

## Static findings: upstream main against LAIF's vLLM 0.26.0

`tools/import_gap.py main/ v0.26/ <entry modules>` walks the AMD path's imports. It skips
`nvidia/` and `specialized_decode/`, the gfx950-only monokernel.

**Missing modules (~2 000 lines of model code plus core pieces):**

| module | lines | note |
|---|---:|---|
| `models/mistral/{amd,common}/*`, `mistral_large4/amd/{model,dspark,model_state}` | 2 070 | the model; vendored as is |
| `models/deepseek_v32/common/kernels.py` | 1 198 | indexer cache tile constants and helpers |
| `v1/attention/backends/mla/index_group.py` | 387 | indexer-group top-k bookkeeping; pulls in HiSparse (1 500 lines, unused here: stub it) |
| `v1/worker/gpu/spec_decode/dspark/config.py` + `speculator_config`, `eagle/`, `dflash/` configs | 930 | DSpark only (phase 3) |
| `models/common/ops/fused_allreduce_rms_norm.py` | 104 | |
| `transformers_utils/configs/mistral.py` | +217 | the ML4 `params.json` → HF config adapter (graft) |

**Missing symbols in existing 0.26 modules:**
- `kv_cache_interface.{KVCacheLayerConfig, SparseCacheRole}`
- `rocm_aiter_mla_sparse.indexer_k_cache_is_shuffled`
- `deep_gemm.mqa_logits_use_mx_scales`
- `fused_moe.FusedMoEFactory`
- `forward_context.in_piecewise_cudagraph`
- `backend.max_decode_query_len`
- `common.pack_ue8m0_x4`

**Core `MLAAttention` (2 603 → 3 703 lines upstream):** the 0.26 constructor lacks
`index_group_builder`, `kv_sharing_target_layer_name`, `non_causal_multi_token_decode` and
`sliding_window`. Grafting main's whole file would pull in a large dependency chain. Plan:
subclass 0.26's `MLAAttention` in the plugin, add KV sharing (no cache write, the runner
aliases the source layer's cache, as PR #64095 does), and drop the rest. Shared indexers
then only need the shared top-k buffer. The window and non-causal arguments are for
DSpark (phase 3).

**The real blocker is the kernels, which are aiter-only on ROCm:**
- 0.26 `ROCMAiterMLASparseBackend` decodes with `rocm_aiter_ops.mla_decode_fwd` and plans
  with `aiter.get_mla_metadata_v1`.
- `SparseAttnIndexer` on ROCm raises "Please enable aiter".
- aiter is not in the container and supports only gfx942/950 (survey branch). This is why
  V3.2 and GLM-5 were listed as blocked on gfx90a.

V4.1's plugin already has Triton kernels for nearly the same work:

| needed | V4.1 kernel to adapt |
|---|---|
| sparse MQA attention over top-k slots, FP8 latent + bf16 rope, 64/TP heads | `sparse_decode.py` (V4.1: 448 FP8 + 64 rope = 512 key; here 512 FP8 + 64 rope = 576 key, value 512, `fp8_ds_mla` 656 B), `sparse_prefill.py` |
| indexer decode logits, FP8 keys in 16×16 SHUFFLE tiles, fp32 scales | `paged_logits.py` (same layout) |
| indexer prefill logits | `mqa_logits.py` |
| block-FP8 dense layers | `bf16_linear.py` |
| MXFP4 experts | `--moe-backend triton_unfused`, `moe_small.py`, `router_guard.py` |

A gfx90a sparse-MLA backend would also unblock DeepSeek-V3.2 and GLM-5 on LUMI.

**MoE quantization:** 0.26's `QuarkOCP_MX_MoEMethod` reads the experts as
`w_mxfp4_a_mxfp4`. No gfx90a backend takes MXFP4 activations, so it would fall back to
`EMULATION`. The plugin removes `input_tensors` from the MXFP4 layer configs in
`verify_and_update_model_config` (as V4.1 renames its quant method). That makes the
scheme `w_mxfp4` (W4A16), which goes to `select_mxfp4_moe_backend` and
`triton_unfused`, V4.1's working path. W4A16 is no less accurate than AMD's W4A4.

**Container (`lumi-multitorch-…-20261028_090706`):** vLLM 0.26.0+lumi.aif.gfx90a.568afb3,
mistral_common **1.13.0** (≥ 1.13 needed: OK), transformers 5.10.1, torch 2.11.0+rocm7.2,
triton 3.6.0, amd-quark 0.12.post1, no aiter. Flags `--tokenizer-mode mistral
--config-format mistral --load-format mistral` bypass the transformers 5.x tokenizer
regression (`bug/vllm-mistral3-gfx90a`).

**Storage:** `/flash/project_462000131` 534 GB used of 2.2 TB, so the 578 GB checkpoint fits.

## Phase 1 design: keep 0.26's V3.2 path, replace only the aiter calls

A closer reading of 0.26 shows that main's sparse indexer stack (DCP, PCP, CuTe-DSL,
~10k lines) is not needed. 0.26's own DeepSeek-V3.2 path takes Mistral's layers almost
unchanged. The `lumi_ml4` plugin (`lumi_ml4/`) has:

| piece | how |
|---|---|
| model code | vendored from main@566de59 (`vendor/UPSTREAM`, `tools/vendor.py`); `transformers_utils/configs/mistral.py` shadowed for the ML4 `params.json` adapter, with the vision encoder dropped (language model only) |
| `FusedMoEFactory` | an alias of 0.26's `FusedMoE`, which takes the same arguments (`hooks.py`) |
| `MLAAttention` | `compat.MistralMLA`: 0.26's layer plus `kv_sharing_target_layer_name`. Both 0.26 runners already alias a sharing layer's cache. Its write is made a no-op, since its latent inputs are zeros |
| indexer | 0.26's `SparseAttnIndexer` and ROCm op, registered without aiter. Its steps are Triton insert and gather plus compiled top-k, and the logits run on V4.1's Triton kernels (`mqa_logits.py`, `paged_logits.py`). 0.26 writes the same 16×16 SHUFFLE layout |
| sparse MLA | 0.26's `ROCM_AITER_MLA_SPARSE` keeps its slot lists. `sparse_mla.py` provides a builder without aiter's persistent plan and a split-K Triton sparse-MQA kernel in place of `mla_decode_fwd`: bf16 or FP8 (per-tensor) latent cache, heads unpadded |
| quantization | the Quark MXFP4 experts are made W4A16 (`input_tensors` dropped), which goes to `triton_unfused`. The FP8 dense layers (`wq`, `wo`, indexer `wq_b`, shared experts, layer 0's MLP: per-block [128, 128] weights, dynamic per-128 inputs) have no 0.26 Quark scheme: `fp8_block.py` adds one that dequantises to bf16 at load and rounds the inputs through FP8 per 128 columns before a bf16 GEMM, as V4.1's `bf16_linear.py` does (gfx90a has no FP8 units) |
| HiSparse, monokernel | stubbed: never enabled |
| 0.26 API gaps | `ROCMAiterMLASparseMetadata` gets decode/prefill counts (every token goes through `forward_mqa`), the indexer norms use upstream's `LayerNorm` (parameter dtype), the indexer cache's `get_kv_cache_spec` is filled in, the vision tower's tensors are skipped at load |

Upstream asserts `pipeline_parallel_size == 1`, so TP16 + EP is the layout. TP8 × PP2
would need PP support added to the model.

Bring-up tools:
- `check_import.py`: plugin, model class, backend and `params.json` adaptation.
- `tests/test_sparse_mla.py`, `tests/test_fp8_block.py`: kernels against torch.
- `make_tiny_config.py` + `run_tiny.py`: an 8-layer model with every layer kind, run end
  to end.
- `serve_2node.sh`: the full model on 2 nodes, with smoke, GSM8K, needles and
  decode-vs-prefill checks from `eval/`.

## Phase 1 results (one GCD, dev-g job 24231631)

| check | result |
|---|---|
| `tests/test_sparse_mla.py` (T 1–300, H 1–64, top-k ≤ 2048, bf16 and FP8 cache) | all within 7.8e-3 of torch. bf16: 103 µs at T=1 and 207 µs at T=64 (H=4, L=2048); FP8 is 2× slower at T ≥ 64 (software decode) |
| `tests/test_fp8_block.py` | FP8 rounding matches torch's e4m3 cast except exact ties (~0.1 % of bf16 inputs, one step) |
| `run_tiny.py` eager / graphs × KV auto / fp8 | all four: finite logprobs on 7-, 302- and 3 002-token prompts |

Dummy weights do not test numerics end to end: phase 2's GSM8K does.

## Phase 2 results (2 nodes, TP16 + EP, eager, bf16 latent cache, util 0.85)

Final run: job 24235932 (commit 544c81c8). Weights 36.87 GiB per GCD, load 165 s, ready
in about 6 min, KV cache 15.35 GiB = 210 240 tokens per GCD (6.4 × 32k requests).

| check | result |
|---|---|
| smoke (short, 3k, 12k, 256-token decode) | 12/12 |
| GSM8K 200, greedy, chat template default (reasoning on), 4 096 tokens | 184/184 answered correct; 16 empty: client timeout at 900 s (64 concurrent at ~3 tok/s each in eager) |
| needles, 16k and 31k × 10 / 50 / 90 % | 6/6 |
| decode vs prefill, 7 prompts of 28–20 052 tokens, 256 generated | mean \|Δ logprob\| 0.008–0.042, no token over 0.61 |
| gold-answer NLL, 5 GSM8K answers | 1.09–2.05 nats/token |

What it took after phase 1, each found on the full model:

| symptom | cause | fix (lumi_ml4) |
|---|---|---|
| no Quark scheme for the dense layers | 0.26 has no FP8 per-block [128, 128] Quark scheme | `fp8_block.py`: dequantise to bf16, round activations through FP8 per 128 |
| `text_config` errors at start-up | the checkpoint's HF `config.json` came in as defaults and made the config multimodal | `_language_model_only` drops its multimodal keys |
| KV cache 3 GiB per GCD | the indexer's profile run reserved the torch fallback's 16 GiB workspace | `_indexer_reserve`: the Triton paged logits' size |
| engine OOM on prompt logprobs | logits + fp32 log-softmax over the 204 800 vocabulary, 3.1 GiB each per 4 096 tokens, unprofiled | `_prompt_logprobs_slices`: 512 positions at a time (bit-identical) |
| GSM8K 25 %, fluent text with wrong arithmetic | 0.26's runner shares a layer's KV cache only for `Attention`, not `MLAAttention`: layers 39, 43, …, 71 read private caches nothing writes (zeros). Tell-tale: KV bytes per token were 72 latent layers', not 63 | `_mla_kv_sharing`, `_kv_sharing_groups`; `run_tiny.py` now checks the aliasing |

`tools/layer_check.py` located the last one by elimination: it runs the first 4 real layers
(dense, MoE, rope, NoPE) and compares each attention and MLP output with plain torch from
the raw safetensors. All within 0.2–1.8 % at TP1 and at TP8 + EP, so kernels,
quantisation, sharding and routing were right and only the shared-KV layers were left.

## Phase 3 results (2 nodes, TP16 + EP, util 0.85, bf16 latent cache)

### CUDA graphs: async scheduling deadlocks them across nodes

With `cudagraph_mode: PIECEWISE` (breakable graphs, attention and the indexer eager between
segments) the server hung on its first 51-token prefill (graph size 56); with graph sizes
limited to 32 it hung later, on a 17k-token request. Every worker was idle in Python and
rank 0's `WorkerAsyncOutputCopy` thread waited on the step's event (py-spy).

| test | job | result |
|---|---|---|
| torch c10d / vLLM PyNccl all-reduce in one graph, 1–512 tokens × 6144, 2 nodes | 24258053, 24263119 | pass |
| same, 150 separately captured graphs per size, eager work between replays | 24287215 | pass |
| `torch.compile` without graphs (`CG_MODE=NONE`) | 24285313 | pass (GSM8K 94 %, needles 6/6), 198 tok/s: no faster than eager |
| graphs, rocgdb at the stall (`STACKS=1`, `tools/gpu_dump.sh`) | 24286890 | all 16 GCDs in an RCCL bf16 Tree all-reduce: node 2's ranks wait to receive the result, node 1's never get node 2's data |
| graphs, `NCCL_ALGO=Ring` | 24287216 | passes the 51-token prompt, hangs on the 17k request |
| graphs, `--no-async-scheduling` | 24286891 | **pass**: GSM8K 96 %, needles 6/6, diag clean |

So the trigger is async scheduling's output thread waiting on an event while replayed
graphs carry inter-node collectives; the synthetic tests without it never hang. The exact
mechanism inside HIP / RCCL is not pinned down. `serve_2node.sh` now adds
`--no-async-scheduling` whenever `EAGER=0` (`ASYNC=1` to retry).

rocgdb needs `-iex "set sysroot /"` when run inside the container: through `/proc/PID/root`
it cannot read the libraries and, without the HSA runtime's debug symbols, reports no
queues at all.

### Graphs up to 64 tokens (jobs 24287607, 24287790)

`CG_SIZES=1,2,4,8,16,24,32,40,48,56,64` (decode never exceeds `--max-num-seqs 64`): KV cache
168 576 tokens per GCD, against 144 336 with the default sizes up to 512 and 210 240 eager.

| check | result |
|---|---|
| smoke | 12/12 |
| GSM8K 200, 4 096 tokens, 64 concurrent | 94 % in 777 s (eager / compile only: 1 678 s); misses are budget, not arithmetic |
| needles 2k / 17k (probe), 16k / 31k × 10 / 50 / 90 % | 2/2, 6/6 |

`vllm bench serve`, random 1 024-token prompts, 512 output tokens, `--ignore-eos`:

| users | output tok/s | median TPOT | mean TTFT |
|---|---|---|---|
| 1 | 11.0 | 90.6 ms | 0.12 s |
| 32 | 186 | 164 ms | 5.9 s |
| 64 | 312 | 174 ms | 8.8 s |

90 ms a step at one user is overhead, not bandwidth: 52B active parameters at MXFP4 are
under 2 GB read per GCD a step, a millisecond or two of HBM time. Suspects: 144 inter-node
all-reduces a step, and 72 eager attention + indexer breaks between graph segments.

### FP8 latent cache (`KV=fp8`, job 24288056)

Same graphs and settings, `--kv-cache-dtype fp8`:

| | bf16 (24286891, 24287790) | FP8 |
|---|---|---|
| KV cache per GCD | 168 576 tokens (5.1 × 32k) | **313 904** (9.6 × 32k) |
| GSM8K 200 | 94–96 % | 96.5 % |
| needles 2k / 17k, 16k / 31k | 2/2, 6/6 | 2/2, 6/6 |
| decode vs prefill, mean \|Δ logprob\| at 3k–20k | 0.034–0.039 | 0.043–0.046 |
| gold-text perplexity (5 texts) | 2.96–7.76 | 2.93–7.85 |
| TTFT 16k / 31k needle | 9.0 / 19.0 s | 12.4 / 25.5 s |
| tok/s at 1 / 32 / 64 users | 11.0 / 186 / 312 | 10.7 / 177 / 290 |

FP8 nearly doubles the cache at no visible accuracy cost, but the software FP8 decode in
the sparse-MLA kernel (2× slower at T ≥ 64, see phase 1) costs 3–7 % of decode and a third
more prefill time. bf16 stays the default; `KV=fp8` is for many long conversations, where
the bf16 cache (5 full 32k contexts) would limit concurrency first.

### util 0.90 (job 24304469)

With graphs the memory profile counts graph memory (vLLM: 0.85 is equivalent to 0.80
without it), so 0.90 gives back about what eager had: KV cache **212 400** tokens per GCD
(6.5 × 32k, +26 %). GSM8K 96 %, needles 2/2 and 6/6, smoke 12/12; 11.0 / 190 / 315 tok/s
at 1 / 32 / 64 users, the same as 0.85. DIAG (prompt_logprobs, ~6 GiB unseen by the
profile) was not run at 0.90, so `serve_2node.sh` defaults to 0.90 only with `EAGER=0`
and without `DIAG=1`.

### Decode profile (`PROFILE=1`, job 24307783)

vLLM's torch profiler over 64-token decodes, 16 ranks; `tools/prof_summary.py` per rank.

| per step | 1 user | 32 users |
|---|---|---|
| step | 90 ms | 143 ms |
| GPU busy | 94 % | 78 % (~30 ms host gap: async scheduling is off) |
| all-reduce kernels (144) | 48 ms | 39 ms |
| MoE expert GEMMs | 10–13 ms | 30 ms |
| everything else | 25 ms | 43 ms |

At one user the all-reduce after attention takes 40–160 µs, the one after the MoE ~740 µs:
the token's 4 experts sit on at most 4 of 16 GCDs, where the two MXFP4 `matmul_ogs` calls
take 331 + 354 µs (48 and 24 workgroups on 110 CUs, 53–114 GB/s), and the other GCDs wait
for them. Imbalance across ranks over a step is small (10–13 ms of expert GEMM each); the
cost is the per-layer wait. At 32 users every rank reads all 8 of its experts a layer at
~83 % of HBM bandwidth, so the expert GEMMs are already efficient there.

### MoE tiles (`lumi_ml4/moe_small.py`, `tests/test_moe_matmul.py`, job 24308288)

Forced `block_n` / `split_k` per token count, one GCD, every token with one expert on the
rank (µs per call, default → best):

| tokens | gate/up [6144 → 12288] | down [6144 → 6144] |
|---|---|---|
| 1 | 276 → 121 (32 / 1) | 288 → 81 (32 / 2) |
| 8 | 639 → 406 (128 / 2) | 294 → 217 (128 / 2–4) |
| 64 | 736 → 590 (128 / 2) | 377 → 301 (128 / 2) |
| 1 024 | 3 770 → 3 106 (128 / 1) | 2 152 → 1 648 (128 / 1) |
| 4 096 | 10 689 → 7 947 (128 / 1) | 5 524 → 4 438 (128 / 1) |

Same output up to the split-K summation order (≤ 4e-3). `pack_bitmatrix` with 16-row
blocks as on V4.1. On by default; `VLLM_ML4_MOE_TILES=0` restores the stock launches.

Served (job 24308588, graphs to 64, util 0.90, bf16 cache): smoke 12/12, GSM8K 95 % in
660 s (783 s before), needles 2/2 and 6/6, TTFT 8.5 / 17.9 s at 16k / 31k.

| users | output tok/s before → after | median TPOT before → after |
|---|---|---|
| 1 | 11.0 → **18.5** (+68 %) | 90.5 → 53.9 ms |
| 32 | 190 → **222** (+17 %) | 160 → 136 ms |
| 64 | 315 → **356** (+13 %) | 173 → 153 ms |

Profile with the tiles (job 24309128, `tools/prof_allreduce.py`): at one user the
all-reduce after the MoE now waits 228 µs (740 before), but the one after attention
301 µs (95 before), and the host waits on the GPU only 6 ms a step (31 before). The CPU
now takes ~52 ms a step to issue 117 graph pieces and the eager attention and indexer of
72 layers: decode looked launch-bound.

### Full graphs for decode (`CG_MODE=FULL_AND_PIECEWISE`, jobs 24309490, 24310610)

In FULL capture the breakable graph runs the eager-break ops (MLA attention, indexer)
inline, and both capture as they are: the decode path uses device tensors only and our
kernels size their grids from `max_model_len` and top-k. 11 FULL decode graphs, 2.6 GiB,
41 s. Correct: smoke 12/12, decode vs prefill mean |Δ| 0.010–0.046, gold perplexity as
before, GSM8K 95 %, needles 2/2 and 6/6.

| users | PIECEWISE (24308588) | FULL_AND_PIECEWISE |
|---|---|---|
| 1 | 18.5 tok/s, 53.9 ms | 18.7 tok/s, 53.5 ms |
| 32 | 222 | 224 |
| 64 | 356 | 355 |

No faster: one `hipGraphLaunch` a step and 9 ms of host time instead of 52, but the host
now waits 46 ms on the GPU, so the piecewise launch cost was hidden already (the profiler
inflated it). At one user the step is GPU-bound: 146 all-reduces (~80 µs inherent after
attention, ~220 µs after the MoE, where the expert ranks still take ~200 µs against ~45 µs
at HBM speed) and ~27 ms of compute. At 32 users ~21 ms of the 118 ms step is the host
gap between steps (async scheduling off). Kept as an option; frees the host.

### Async scheduling with full graphs (job 24311227): still hangs; parked

`ASYNC=1 CG_MODE=FULL_AND_PIECEWISE` stalled ~10 min into GSM8K (smoke passed). This time
no GCD runs a kernel (rocgdb: no active dispatches): on all 16 the main HSA queue holds
3 896–4 368 packets (about one decode graph) behind its head, and a second queue 3–4.
That fits a barrier waiting on a signal that never fires, e.g. the host-function node
RCCL adds to a captured inter-node collective to post its proxy work; the earlier
PIECEWISE hang (all GCDs inside an all-reduce) would be the same stall seen one step
later. Not confirmed: no thread is blocked on a lock, and the Python stack dumps were
empty.

`tools/graph_allreduce_check.py ASYNC_COPY=1` does not reproduce it on 2 nodes: graphs
of 146 all-reduces at random sizes 1–64, the next step launched before the previous
step's output is copied by a thread that blocks in `Event.synchronize`, inputs copied
non-blocking from pinned memory: 20 000 and 30 000 steps clean (jobs 24312240, 24312345).
It also gives the inherent cost: 146 inter-node all-reduces in a graph take 12.7 ms at one
token (87 µs each). The trigger needs something only the server does. Async scheduling
stays off; its cost is the ~21 ms host gap a step at 32+ users.

## Verdict

Go. The port is about as large as V4.1's, but a different kind of work:

- **Smaller:** the model code is 2 000 vendored lines, not 10 000, and V4.1's kernels
  carry over.
- **Larger:** it is the first multi-node plugin, and it needs a new sparse-MLA backend for
  vLLM's core MLA layer.

## Plan

0. ✅ Static de-risking (this section).
1. ✅ One GCD, tiny model: a `make_tiny_config.py` 8-layer random-weight model covering the
   dense / MoE, rope / NoPE, full / shared indexer, own / borrowed KV layers and Quark
   MXFP4 experts. Build the `lumi_ml4` plugin: loader, vendor, grafts, gfx90a sparse-MLA
   backend and indexer op. Test kernels against torch references, then run end to end
   eager and with breakable CUDA graphs.
2. ✅ Full model on 2 nodes: `stage_flash.sh`, then a 2-node serve with TP16 + EP using the
   `exp/aitta-best-configs` multi-node launcher. Needs `FI_MR_CACHE_MONITOR=userfaultfd`,
   a private `/dev/shm` and a node-local Triton cache. Check GSM8K 200, needles at
   16k / 64k, and decode against prefill.
3. Speed, one variant per allocation: ✅ CUDA graphs (async scheduling off); ✅ FP8 cache
   (opt-in: 1.9× KV, 3–7 % slower); ✅ util 0.90 (+26 % KV); ✅ decode profile; ✅ MoE
   tiles. Next: async scheduling back (the 30 ms host gap at 32 users), DSpark, sparse
   kernel launch options at top-k 2048, prefix caching, max-num-seqs. TP8 × PP2 needs
   pipeline parallelism, which the upstream model does not support.
4. ✅ `prod/mistral-large4-gfx90a` (vLLM 0.30): the `lumi-ml4` wheel, image (27 min,
   6.1 GB) and 2-node `serve.sh` at `--max-model-len 131072`. Checked through the image
   with `validate_prod.sh` (job 24516657): smoke 12/12, GSM8K 94 %, needles 12/12 at
   16k–114k (TTFT 97 s at 114k), 18.0 / 212 / 334 tok/s at 1 / 32 / 64 users, 186k KV
   tokens, ready in 8 min.

## Files

| file | purpose |
|---|---|
| `tools/import_gap.py` | upstream-vs-0.26 import gap of the model package |
| `stage_flash.sh` | download the Quark checkpoint to `/flash` (sbatch, resumable) |
| `hold_gpu.sh`, `dev.sh` | hold one GCD and run commands in the container on it |
| `dev_sync.sh` | ship the branch to the LUMI checkout through a git bundle |
| `tools/vendor.py`, `lumi_ml4/vendor/UPSTREAM` | vendor upstream files from a manifest |
| `lumi_ml4/` | the plugin (`sitecustomize.py` + `lumi_ml4-0.1.dist-info` load it from `PYTHONPATH`) |
| `check_import.py`, `tests/`, `make_tiny_config.py`, `run_tiny.py` | phase 1 bring-up |
| `serve_2node.sh`, `eval/` | phase 2: serve on 2 nodes and check |
