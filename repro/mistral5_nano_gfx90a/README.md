# Mistral 5 Nano Preview on LUMI-G (MI250X, gfx90a)

Goal: serve Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B
parameters, 6.7B active, 1M context) on LUMI-G. It runs through a plugin on LAIF's
`lumi-multitorch` 20261203 (vLLM 0.30), built the way `prod/mistral-large4-gfx90a`
(`lumi_ml4`) is. Language model by default; `VISION=1` adds image input.

> **Released (2027-01-02): `lumi-mistral5-nano` 0.1.0 on CSC GitLab
> (`anisrahm/lumi-mistral5-nano`, internal; wheel in its PyPI registry).** The plugin code
> from this branch (757296d) as a wheel and derived image, with a standalone `serve.sh`:
> prefix caching on, MTP off (with MTP, a draft the request grammar rejects ends the
> request early; job 24850534). Validated from the image with `validate.sh RELEASE=...`
> (jobs 24845181-3, 24850533-5).
>
> **Status (2026-12-31): phase 3 done, vision added. Served on TP=2 (one MI250X card) at
> 51 / 509 / 693 tok/s with 1 / 32 / 64 users (phase 2: 28 / 380 / 544), and 66 tok/s at
> one user with MTP=3. It passes GSM8K 97.5-98.5 %, needles to 484k tokens, smoke 12/12 and
> tools 13/13. With `VISION=1` it also reads images: CV-Bench 88.5 %, DocVQA ANLS 0.939.
> With `PREFIX_CACHING=1`, agentic load (32 conversations, 8–30k-token contexts) runs at
> 156 output tok/s instead of 27.**
> Phase 1 matched the full model to a pure-torch reference token for token, under CUDA
> graphs too.
> - Phase 0 (no GPU) said go: every NVIDIA-only kernel in Mistral's fork has a Triton or
>   torch path next to it.
> - Licence: the plugin is Apache-2.0, as lumi-dsv41 is. The weights keep Mistral's
>   licence, and whoever deploys the model decides whether their service needs Mistral's
>   commercial licence (see the end).

## The checkpoint

Staged at `/flash/project_462000131/anisrahm/NemoChonk-Nano-95B-A7B-Preview`: 4
`consolidated-*` shards, 63.3 GB, Mistral format (`params.json`, `tekken.json`), last
changed 2026-12-21, not gated. (To download into /flash from the container, bind
`/pfs/lustref1`: `-B /flash` alone gives "Read-only file system: '/pfs'".)

| part | size | format |
|---|---|---|
| routed experts, 28 layers × 512 | 47.9 GB | MXFP4 (packed U8, e8m0 scales per 32), "converted: PackMxfp4RoutedExperts" |
| everything else in the language model | 6.9 GB | bf16; 8 attention layers, shared experts and dense FFNs carry FP32 `qscale_weight` (MXFP8, block 32) |
| embeddings + LM head (vocab 262 144, untied) | 3.2 GB | bf16 |
| MTP head (1 layer, MoE, depth 3) | 1.9 GB | as above |
| vision encoder (30-layer Pixtral, 1540 px) | 3.3 GB | bf16 |

The model was trained in MXFP8, so its bf16 weights already sit on the MXFP8 grid. The
fork turns BF16 + `qscale_weight` into MXFP8 for Blackwell. It also has a bf16 path for
layers that it excludes from that (`prepare_ml5_weights`, the `bf16_linears` set), which
skips the scales. gfx90a has no FP8 units, so we use that bf16 path, as ML4 did for its
block-FP8 dense layers. Activations are not quantized: a small change from training.

### Memory

- **One GCD does not work.** The language model without MTP is 58.1 GB, which leaves
  ~3 GB of a 64 GB GCD for activations, KV and graphs.
- **TP=2 (one card) is the target.** It needs ~30 GB a GCD with MTP, which leaves ~27 GB
  at util 0.92.
- **The KV cache is small.** There are only 8 attention layers, each MQA with one 256-wide
  KV head and no RoPE. Their K and V plus the indexer keys come to ~10 KB a token in bf16,
  replicated on both GCDs: ~2.5M tokens fit, so 1M context fits.
- **The GDP state is about 28 MB a sequence:** 32 layers × 24 heads × 128 × 64 in fp32,
  plus the conv state. It is split over the TP ranks.
- The same model on 2 GCDs instead of ML4's 16.

## The model (fork `mistral/Mistral5-NemoChonk-Preview` @ 16916ca)

The fork is one squashed commit on upstream vLLM `5443de9e` (2026-12-15). That is 12 days
after the upstream commit ML4's plugin vendors (566de59, 2026-12-03), and 0.30 is from
2026-09-21. Nano maps to `MistralLarge5ForConditionalGeneration` in
`vllm/models/mistral/mistral_large5/nvidia/` (~13k lines). There is no `amd/` directory
for ML5, though the fork has one for ML4 and DeepSeek-V4.1.

`hybrid_layer_pattern` has 72 sublayers, hidden 3072:

- **32 × `M`, GDP (Gated DeltaProduct):**
  - 24 heads, qk 128, v 64.
  - 3 Householder updates a token.
  - A short conv on q/k/v (kernel 4), softplus decay and a mamba2-style output gate.
- **8 × `*`, sparse MQA attention (DSA):**
  - On layers 5, 12, 21, 30, 39, 48, 57 and 64.
  - 16 q heads × 256 and 1 KV head, no RoPE at all, no output gate (`wo_gate` is on the
    GDP layers only).
  - Top-2048 from an indexer (4 heads × 128, LayerNorm with bias). Each of the 8 layers
    has its own indexer: `sharing` is "full" exactly there.
  - The checkpoint asks for an FP8 indexer and an FP8 KV cache.
- **28 × `E`, shortcut latent MoE:**
  - 512 experts, top-10, plus 1 shared expert. Experts run in a 768-wide latent space
    between `routed_expert_up/down_proj`.
  - Squared-ReLU with no gate, clamped with tanh(·/16).
  - Sigmoid routing with a score-space bias, routed scale 3.16.
  - "Shortcut": the MoE reads the residual in parallel with the mixer before it.
- **4 × `-`, dense FFN:** clamped squared-ReLU, 12288 wide.
- **Wide residual:** 3 residual streams. Each sublayer reads a learned mix of them and
  writes back with retention, and a readout mixes them at the end. The logits are scalars
  per sublayer, not V4's input-dependent mHC matrices.
- **Logits:** computed in fp32. **MTP:** 1 MoE layer used 3 times (3-token speculation).

## Can it run on gfx90a?

| piece | fork's NVIDIA path | path for gfx90a | work |
|---|---|---|---|
| GDP prefill and decode | cuDNN `gdp`, FlashInfer `cake_gdp` | the fork's own fallback: the 3 Householder updates become 3 steps of FLA's Triton gated delta rule (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`), which 0.30 has in `vllm.third_party.flash_linear_attention` | low: Qwen3.8's GDN ran these on gfx90a |
| sparse MQA | FlashMLA SM100, Triton FP8 cache | the fork's Triton bf16 kernel (`triton_sparse_mqa_fwd`) with a bf16 cache. **Runs unchanged** | done |
| indexer | DeepGEMM FP8 MQA logits | FP8 keys as trained, through 0.30's `SparseAttnIndexer` with ML4's hooks (op without aiter, Triton paged logits, no decode workspace) | done |
| MoE (MXFP4) | FlashInfer CuteDSL, cute-dsl W4A8 | `lumi_nano/experts.py`: triton_kernels `matmul_ogs` with MXFP4 weights and bf16 activations (as 0.30's `triton_unfused`), clamped squared-ReLU between the GEMMs, in one custom op. ML4's moe_small tiles not yet | done; tiles later |
| wide residual, clamped ReLU², router top-k | Triton + `tldevice` (libdevice) | the same Triton. Skip their MXFP8 activation casts (`tl.float8e4nv` does not exist on gfx90a) | low |
| fused all-reduce + wide residual | cute-dsl | plain `tensor_model_parallel_all_reduce` | low |
| dense layers | MXFP8 GEMMs | bf16 (the fork's `bf16_linears` path) | low |
| MTP | the same layers | the same; the drafter shard filter from V4.1/ML4 stops it reading the checkpoint again | phase 3 |
| vision | Pixtral | 0.30's `pixtral.py` fails to import with the container's transformers (`PixtralRotaryEmbedding`) | later |

Nothing is CUDA-only with no fallback, so the answer is go.

### Gap to vLLM 0.30 (`tools/import_gap.py`)

97 vllm modules are imported by the ML5 code. Missing from 0.30:

- **NVIDIA-only, to stub or skip:**
  - `kernels.linear.cute_dsl.*`, `third_party.flashmla.flash_mla_interface`;
  - `utils.deep_gemm.mqa_logits_use_mx_scales`;
  - `quantization.utils.humming`, `warmup.flashinfer_autotune_cache`;
  - `deepseek_v41.nvidia.ops.cute_dsl`, `common.ops.moe_tail_fusion`.
- **The new `vllm.models.*` tree,** to vendor: `mistral.common.layer_pattern`,
  `kimi_k3.common.dsa_cache`.
- **Real porting work:**
  - **`v1.kv_cache_interface.KVCacheLayerConfig`:** the fork's new per-layer KV cache
    interface, with a manager per layer and the hybrid packing of the MQA KV, the
    indexer keys and the GDP state. In 0.30 this goes back to `get_kv_cache_spec` and
    the mamba state specs. This is the largest item.
  - **`mamba.checkpoint`, `get_mamba_prefill_checkpoint_alignment`:** prefix caching for
    GDP states. Turn it off at first.
- **Small:**
  - `fused_moe.config.RoutedScaleMode`, `router.base_router.get_moe_padding_mask`;
  - `mla.sparse_utils.align_blocks_to_rows`, `attention.ops.common.pack_ue8m0_x4`;
  - `parallel_state.get_dcp_world_size_and_rank` (no DCP).

## Phase 1: the model on vLLM 0.30, checked against torch

**Method.**
- `ref/nano_ref.py` is a plain-torch Nano written from the fork's code. It recomputes
  the whole sequence for every token, with experts dequantized to bf16.
- On the full checkpoint it answers "The capital of France is" with " Paris. It is the
  largest city in France and one of the most visited cities in the world." Asked for the
  first five primes (effort low), it gives a short `[THINK]` block and "**2, 3, 5, 7,
  and 11**".
- `run_tiny.py` feeds vLLM the same token ids and compares greedy tokens and the
  logprobs of the reference's top 5 at every step.

**Results** (bf16, BF16 sparse-MQA cache, FP8 indexer keys):

| checkpoint | prompt | TP | mode | greedy agrees | worst step-0 \|Δ logprob\| |
|---|---|---|---|---|---|
| first 7 sublayers (`M-M-M*E`) | 6 tokens | 1, 2 | eager | 8/8 | 0.02 |
| first 7 sublayers | 5501 tokens (top-k selects, chunked prefill) | 1 | eager, piecewise graphs | 4/4 | 0.01 |
| first 7 sublayers | 6 tokens | 1 | compile; piecewise; full graphs | 8/8 | 0.02 |
| full | 6 tokens | 2 | eager; full graphs | 16/16 | 0.11 (5th token, at -4.4) |

- On the full model, weights take 27.3 GiB a GCD and the KV cache gets 25 GiB at 0.85
  utilization. The engine is up in about 5 minutes.
- **Rough speed** (full graphs, fresh random 512-token prompts, 256 tokens out, nothing
  tuned): 18.5 tok/s with 1 user, 176 tok/s with 32.

**What it took** (`lumi_nano/hooks.py`; each hook explains itself):
- **Stubs and grafts** for the NVIDIA-only modules and the fork's small new helpers.
- **Config:** text only and no quantization config, so the BF16 trunk loads as BF16. The
  MXFP4 experts load into `experts.py`. The sparse-MQA cache is BF16, since `fp8_ds_mla`
  needs `float8e4nv`, which gfx90a lacks.
- **Indexer cache:** 0.30's `get_kv_cache_spec` (as DeepSeek-V3.2's) in place of the
  fork's `KVCacheLayerConfig`.
- **Sparse-MQA backend:** registered as 0.30's `CUSTOM` backend. 0.30's enum is fixed; the
  fork adds names to it.
- **Block size, multiple of 256 tokens (1024 here):**
  - 0.30 already has the fork's KV layout API. The mixed page shapes (MQA rows, GDP
    state, indexer keys) force the block-compact `BLHNC` layout.
  - There the sparse kernel's block stride spans every layer's page. It must be a whole
    number of 1024-byte `[K | V]` rows, and the indexer page is 132 bytes a token.
  - The fork pads each block instead (`block_stride_alignment`), which 0.30 lacks.
- **torch.compile:**
  - The SP-residual lookup used a `ContextVar`, which torch 2.13's Dynamo can't trace;
    SP residual is SM100-only anyway.
  - The experts run inside one custom op (`vllm::lumi_nano_moe`).
- **CUDA graphs need `VLLM_USE_BREAKABLE_CUDAGRAPH=1`,** as V4.1's plugin does. Without
  it the piecewise graphs give wrong tokens.

**Run it:**
```
sbatch repro/mistral5_nano_gfx90a/hold_gpu.sh            # 2 GCDs on dev-g
R=$(readlink -f repro/mistral5_nano_gfx90a); F=/pfs/lustref1/flash/project_462000131/anisrahm
# the 7-sublayer cut (5.4 GB; deleted after phase 3, recreate it first). On a compute node:
# the login node fails to mmap the shards.
repro/mistral5_nano_gfx90a/dev.sh python $R/make_tiny.py $F/NemoChonk-Nano-95B-A7B-Preview $F/nano-7sub
repro/mistral5_nano_gfx90a/dev.sh python $R/ref/nano_ref.py $F/nano-7sub --tokens 8 --dump $R/out/ref7.json
DEV_ENV="--env VLLM_USE_BREAKABLE_CUDAGRAPH=1" repro/mistral5_nano_gfx90a/dev.sh \
  python $R/run_tiny.py $F/nano-7sub $R/out/ref7.json 2 full
```

## Phase 2: served and validated

`validate.sh` (one small-g job, 2 GCDs) starts `serve.sh` and runs ML4's checks through
the API. Job 24795696, commit 8746a7d:

- **Setup:** TP=2, `FULL_AND_PIECEWISE` graphs, async scheduling, 131k context, 64
  sequences, no prefix caching, Mistral tool and reasoning parsers with guidance.
  - Weights load in 44 s; the engine is up in 5 minutes.
  - The KV cache holds 3.0 M tokens: 23 requests at the full 131k context. Only the 8
    sparse-MQA layers keep a KV cache.
- **Smoke** 12/12.
- **GSM8K** 98 % (200 questions, 4096 tokens, 64 concurrent; 1 garbled answer). No
  non-finite logprobs.
- **Needles** 12/12 at 16k / 31k / 62k / 111k tokens. TTFT is 4 / 7 / 14 / 26 s.
- **Tools and reasoning** 12/13 + 3/3 optional:
  - The one miss was "−7 °C" written with U+2212, which `eval/tool_call_check.py` now
    accepts.
  - Reasoning effort low / high / max gives 72 / 152 / 218 chars of reasoning.
- **Decode** (chat, 1024:512 random prompts, fresh seeds):

  | users | output tok/s | median TPOT | mean TTFT |
  |---|---|---|---|
  | 1 | 28.3 | 33.9 ms | 0.75 s |
  | 32 | 380 | 67.5 ms | 7.2 s |
  | 64 | 544 | 90.4 ms | 11.4 s |

  For scale: prod ML4 gives 17.5 / 195 / 281 tok/s on 2 nodes (16 GCDs).

**What it took:** ML4's `_mistral_grammar` hook, unchanged. Without it every chat request
got a 400: vLLM 0.30's Mistral parser calls mistral_common 1.13.1's grammar factory without
`force_tool_names`. The MoE op also clears NaN router logits from CUDA-graph pad rows (as
V4.1's ROUTER_GUARD does).

## Phase 3: speed, MTP, 512k context

The phase 2 profile at one user (job 24796530, `PROFILE=1`) showed where a 65 ms busy
decode step went. Half of it was all-reduce: ~102 RCCL calls a step at ~335 µs each. Next
came small elementwise ops (10 ms), then the MXFP4 expert GEMMs (6.9 ms) and
`pack_bitmatrix` (3.3 ms). Four changes, all on by default:

| change | where | what it does | off switch |
|---|---|---|---|
| vLLM's custom all-reduce | `custom_ar.py` (V4.1's, unchanged) | lifts 0.30's MI300-only gate; always copies the input into the uncached IPC buffer, so peers never read stale L2 | `VLLM_NANO_CUSTOM_AR=0` |
| fused wide residual | `hooks._nano_wide_residual` | lets the fork's Triton write+read+RMSNorm kernel run on ROCm (was gated to CUDA); the all-reduce runs before it, not in it; `libdevice.div_rn`, missing on HIP, becomes `tl.div_rn` | `VLLM_NANO_WIDE_FUSED=0` |
| `pack_bitmatrix` row blocks | `experts._PackBitmatrix` | 16 rows per program instead of 512 (ML4's and V4.1's fix) | — |
| MoE tile table | `experts.GATE_TILES` / `DOWN_TILES` | block_m × block_n × block_k, warps and stages by token count, from `tests/test_moe_matmul.py` (job 24800090) | `VLLM_NANO_MOE_TILES=0` |

The defaults use 32×256×128 tiles. At one token the down GEMM then gets 10 experts × 3
column tiles, 30 workgroups on a 110-CU GCD:

| GEMM, µs per call | 1 token | 32 | 64 | 4096 |
|---|---|---|---|---|
| gate [768 → 2048], default → table | 55 → 21 | 346 → 278 | 518 → 417 | 2286 → 2108 |
| down [2048 → 768], default → table | 136 → 33 | 431 → 304 | 620 → 449 | 2619 → 2154 |

All outputs are bit-identical to the default tiles. `run_tiny.py` gives the same tokens
and logprobs at TP=2 under `FULL_AND_PIECEWISE` (8/8 on 6 tokens, 4/4 on 5501).

**Results.** Each row is its own allocation, with all checks (smoke, GSM8K, needles,
tools) unless marked. Decode uses 1024:512 random prompts, or natural GSM8K prompts
(`BENCH_DATA=gsm8k`, output up to 512, stops at EOS):

| job | config | GSM8K | 1 user | 32 users | 64 users |
|---|---|---|---|---|---|
| 24795696 | phase 2 | 98 % | 28.3 (33.9 ms) | 380 (67.5 ms) | 544 (90.4 ms) |
| 24799808 | + custom AR, wide residual, pack | 98 % | 38.2 (24.9 ms) | 474 (50.5 ms) | 655 (68.5 ms) |
| 24806085 | + MoE tiles (**default**) | 97.5 % | **51.0** (18.3 ms) | **509** (46.1 ms) | **693** (63.8 ms) |
| 24806087 | default, natural prompts, no checks | — | 51.3 (18.2 ms) | 392 (52.1 ms) | 515 (58.3 ms) |
| 24806086 | default + `MTP=3`, natural prompts | 98 % | **65.6** (13.5 ms) | **476** (32.0 ms) | 525 (33.7 ms) |

Output tok/s, with median TPOT in brackets.

- **MTP=3** accepts 2.5 tokens a step on natural text (per position 0.74 / 0.48 / 0.29).
  - It gains +28 % at 1 user and +21 % at 32. At 64 users it gives nothing, and mean
    TTFT doubles (24 s against 11.5).
  - On random-token prompts acceptance falls to 1.9 (job 24796851). Measure speculative
    decoding on natural prompts.
  - `serve.sh` captures graphs up to 64 × (1 + MTP) tokens. With sizes up to 64 tokens,
    32 users ran without graphs.
- **Profile after (job 24806085, one user):** 21.5 ms busy a step.
  - The expert GEMMs fell from 6.4 to 1.2 ms and all-reduce from 34 to 3.4 ms.
  - What is left: small torch elementwise ops (7.4 ms; GDP gate math, routing glue, each
    ~3.5 µs), dense GEMMs (5.4 ms, wvSplitK) and the LM head. The LM head takes 1.2 ms
    for 805 MB per rank, about 2× its bandwidth floor.
- **512k context** (job 24806094, `MAX_MODEL_LEN=524288`): needles 9/9 at 122k / 243k /
  484k tokens, with TTFT 20 / 44 / 108 s.
  - The KV cache holds 2.8 M tokens: 5.3 requests at 512k.
  - GSM8K 98 % and tools 13/13 there too. Decode is 47.6 / 478 tok/s at 1 / 32 users.

## Prefix caching (`PREFIX_CACHING=1`)

`PREFIX_CACHING=1 serve.sh` turns on vLLM's prefix caching. The GDP layers are recurrent, so
a cache hit also needs their state at the hit's end. vLLM 0.30's `align` mode
(`--mamba-cache-mode align`) saves it at every block boundary (1024 tokens) during chunked
prefill. The fork emits those states from its cuDNN prefill without splitting prefills;
that path is NVIDIA-only, and the fork falls back to align mode elsewhere. No code
changes were needed.

**Correctness** (`eval/prefix_cache_check.py`, V4.1's, gated with `PREFIX_CACHING=1`; jobs
24837697 and 24839672):
- 24 prompts of ~17.5k tokens, each sent cold twice and then as a hit.
  - Hits agree with cold runs as closely as two cold runs agree with each other: 71.8
    against 78.3 tokens shared from the start, and a first-token logprob gap of 0.044
    against 0.048. Both answer 22/24 right.
  - 17,408 tokens come from the cache, and time to first token falls from 3.0 s to 0.21 s.
- Two conversations resending a growing ~9.5k-token context get 8.7–9.2k tokens from the
  cache, with time to first token 0.2–0.4 s instead of 1.7 s. Each last turn gives the
  same tokens when sent cold (164/164, 136/136).
- With caching, GSM8K 98 %, needles 12/12 and tools 13/13 are unchanged.

**Agentic load** (`eval/agentic_bench.py`, `AGENTIC=1`: conversations resending 8–30k-token
contexts, 15-minute windows; one allocation each):

| conversations | no caching (24839673) | caching (24839672) | median TTFT, no caching → caching | from cache |
|---|---|---|---|---|
| 32 | 27 tok/s | **156 tok/s** (5.8×) | 19–70 s → 1.1–1.3 s | 86 % |
| 64 | 36 tok/s | **183 tok/s** (5.1×) | 64–123 s → 1.5–2.1 s | 87 % |

The answers are right 91–92 % of the time either way, with no preemptions.

**Cost when nothing repeats** (the random-prompt bench, same two jobs): 50.1 / 482 / 619
tok/s with caching against 50.6 / 498 / 669 without, at 1 / 32 / 64 users (−1 / −3 /
−7 %). Align mode splits each prefill at block boundaries. It is opt-in here; the release's
`serve.sh` turns it on by default, as V4.1's does, since for multi-turn chat and agents
it pays back many times over.

## Vision (`VISION=1`)

`VISION=1 serve.sh` (or `VLLM_NANO_VISION=1`) serves the checkpoint's 30-layer Pixtral
encoder too, through the fork's `MistralLarge5ForConditionalGeneration`. Chat requests can
then carry images (`image_url`, up to 1540 px a side).

**What it took:** no new kernels. vLLM 0.30's `pixtral.py` has its own vision transformer
for Mistral-format checkpoints and loads the checkpoint's `vision_encoder.*` names as
they are. It did not import at all, though:
- the module imports `PixtralRotaryEmbedding` and `position_ids_in_meshgrid` from
  transformers;
- LAIF's transformers 5.26 renamed the first and dropped the second;
- only the HF-format tower uses them.

So `register()` adds placeholders that raise if the HF path is ever used, and the
`pixtral` stub of phase 1 is gone.

**Checks** (`eval/vision_eval.py`, after DeepSeek-V4.1's; `VISION=1` in `validate.sh`).
Job 24809089, all other checks and the bench in the same allocation:

| check | result |
|---|---|
| generated images: read a 5-digit number, 4 small (600×300) + 4 large (3000×2000, scaled to 1540 px) | 7/8. The model reads "48213" as "482213" every time, on the small image only |
| generated images: colour and shape, two images in order | 2/2 |
| image tokens in the prompt | ceil(h/28) rows × (ceil(w/28) + 1), as mistral_common counts them, for every image |
| CV-Bench (400, 2D + 3D) | 88.5 % (count 76 %, relation 96 %, depth 96 %, distance 86 %) |
| DocVQA validation (400) | ANLS 0.939 |
| text: GSM8K, needles, tools | 98.5 %, 12/12, 13/13 (no change) |
| decode at 1 / 32 / 64 users | 50.5 / 499 / 686 tok/s (51.0 / 509 / 693 without vision, another allocation) |

For scale: DeepSeek-V4.1 scored CV-Bench 86.8 % and DocVQA 0.943 with the same scripts.
Mistral publishes no vision scores for Nano. The vision weights cost 3.3 GB per GCD: the
KV cache holds 2.86 M tokens instead of 3.0 M.

## Chat API (`tools/tok_check.py`, in the container)

- The container's mistral_common 1.13.1 loads Nano's `tekken.json`: v15, 262 144 vocab
  plus 1000 specials, `InstructTokenizerV15`.
- **Reasoning effort:**
  - It takes the allowed values from the tekken file's `model_settings_builder`: `low`,
    `high` and `max`, default `high`. It writes them as
    `[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]`.
  - `medium` and `none` are refused, so reasoning cannot be switched off.
  - vLLM 0.30's request type accepts `max`.
- Tools use the same tokens as ML4 (`[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, `[THINK]`).
  ML4's parser hook (`force_tool_names`, strict required/named, names pinned) and the
  guidance backend should carry over unchanged.
- The fork requires mistral_common ≥ 2.0.0rc1. We stay on 1.13.1 as long as it encodes
  requests correctly; phase 3's tool check decides.
- Recommended sampling: temperature 1.0, top_p 1.0, min_p 0.005.

## Licence

Apache-2.0 (`LICENSE`), as lumi-dsv41. `lumi_nano/vendor` holds files from Mistral's vLLM
fork (Apache-2.0, see `NOTICE`).

The model weights are not part of the plugin. Mistral distributes them under the Mistral 5
Ecosystem Open-Weight License (`LICENSE.md` in the checkpoint), a modified MIT licence.
Whoever deploys the model checks it against their service:

- **Section 3(a)** exempts internal use "on a temporary basis and solely to test, evaluate
  or benchmark", as long as no third party gets access. That covers our work on LUMI.
- **Section 2** requires a separate commercial licence from Mistral before any use by a
  licensee that "operates a Model as a Service business" (third parties get API access
  with meaningful control over inputs and parameters), or that has over $1B revenue.

## Files

- `LICENSE`, `NOTICE`: Apache-2.0 for the plugin; the vendored files' origin.
- `lumi_nano/`: the plugin. `vendor/` holds the fork's files (`vendor/UPSTREAM`);
  `hooks.py` adapts them and 0.30 (each hook says why); `experts.py` the MXFP4 experts;
  `mqa_logits.py`, `paged_logits.py` ML4's indexer kernels.
- `ref/nano_ref.py`: the pure-torch reference (spread over the visible GCDs).
- `make_tiny.py`: cuts the checkpoint to its first n sublayers (real weights).
- `run_tiny.py`: a checkpoint in vLLM against a reference dump; `BENCH=1` adds a rough
  decode timing. `check_import.py`: the plugin loads and the config adapts.
- `hold_gpu.sh`, `dev.sh`: hold two dev-g GCDs and run commands on them in the container.
- `serve.sh`: `vllm serve` on 2 GCDs from the LAIF image, plugin on PYTHONPATH.
- `validate.sh`: serve and check (smoke, GSM8K, needles, tools, decode sweep);
  `CHAT_ONLY=1` stops after one printed chat request. `eval/`: ML4's check scripts.
- `tests/run_ref.sh`: the reference on the full checkpoint (sbatch, 4 GCDs).
- `tests/test_moe_matmul.py` (`run_moe_matmul.sh`): the expert GEMM tile and launch sweep.
- `tools/prof_summary.py`: kernel time by category from a `PROFILE=1` trace.
- `validate.sh` options: `CHECKS=0` (bench only), `PROFILE=1`, `BENCH_DATA=gsm8k`,
  `CONCURRENCIES`, `LONG_LENGTHS`, `VISION=1` / `VISION_ONLY=1` (+ `VISION_N`),
  `PREFIX_CACHING=1` (+ `PREFIX_ARGS`), `AGENTIC=1` (+ `AGENTIC_CONVS`, `AGENT_*`);
  `serve.sh`: `MTP=N`, `MAX_MODEL_LEN`, `VISION=1`, `PREFIX_CACHING=1`.
  `eval/vision_eval.py`: the image checks; `eval/prefix_cache_check.py` (V4.1's) and
  `eval/agentic_bench.py` (ML4's): prefix caching.
- `tools/import_gap.py`: lists the fork's vllm imports and checks them in a container.
- `tools/tok_check.py`: tokenizer and reasoning-effort check against the container's
  mistral_common and vLLM.
- `dev_sync.sh`: ships the branch to its LUMI clone through a git bundle.
