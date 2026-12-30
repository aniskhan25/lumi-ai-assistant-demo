# Mistral 5 Nano Preview on LUMI-G (MI250X, gfx90a): phase 0

Goal: serve Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B
parameters, 6.7B active, 1M context) on LUMI-G. It runs through a plugin on LAIF's
`lumi-multitorch` 20261203 (vLLM 0.30), built the way `prod/mistral-large4-gfx90a`
(`lumi_ml4`) is. Language model first; vision later.

> **Status (2026-12-30): phase 0 (no GPU) says go, on TP=2 (one MI250X card), not one
> GCD.** Every NVIDIA-only kernel in Mistral's fork has a Triton or torch path next to
> it, and the gap to vLLM 0.30 is smaller than ML4's was. The licence allows our testing;
> **production on Aitta needs a decision about the licence first** (see the end).
> Phase 1 (tiny config against torch) is next.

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
  - 16 q heads × 256 and 1 KV head, no RoPE at all.
  - Output gate.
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
| sparse MQA | FlashMLA SM100, Triton FP8 cache | the fork's Triton bf16 kernel (`triton_sparse_mqa_fwd`) with a bf16 cache; or ML4's gfx90a sparse-MLA kernels | medium: head dim 256 against 64 KB of LDS, so check its block sizes |
| indexer | DeepGEMM FP8 MQA logits | `dsa_fp8_indexer=False` (bf16) through upstream's `SparseAttnIndexer`, which on ROCm wants aiter. Use ML4's Triton paged logits and `_indexer_reserve` | low to medium: ML4 already did it |
| MoE (MXFP4) | FlashInfer CuteDSL, cute-dsl W4A8 | 0.30's `triton_unfused` MXFP4 with bf16 activations, ML4's moe_small tiles (no MX split-K in 0.30). Needs squared-ReLU without a gate between the two GEMMs, and the latent projections around them | medium |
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

## Licence (Mistral 5 Ecosystem Open-Weight License, modified MIT)

- **Section 3(a)** exempts internal use "on a temporary basis and solely to test, evaluate
  or benchmark", as long as no third party gets access. That covers phases 1–4 on LUMI.
- **Section 2** requires a separate commercial licence before any use by a licensee that
  "operates a Model as a Service business", or that has over $1B revenue.
  - "Model as a Service" means giving a third party access to the model through an API in
    a way that gives them meaningful control over inputs and parameters.
  - Aitta's OpenAI-compatible API matches that description. Whether CSC operates it as a
    "business" is a question for CSC's legal team or for Mistral (contact form).
  - Production waits for that answer, and the question takes time, so it is worth asking
    now.

## Files

- `tools/import_gap.py`: lists the fork's vllm imports and checks them in a container.
- `tools/tok_check.py`: tokenizer and reasoning-effort check against the container's
  mistral_common and vLLM.
- `dev_sync.sh`: ships the branch to its LUMI clone through a git bundle.
