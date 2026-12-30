"""Functions the loader runs on modules right after they execute.

HOOKS: on the container's own vLLM modules (LAIF 20261203, vLLM 0.30): grafts of upstream
helpers from graft.py, and hand-written additions where upstream's definition depends on
engine features the container lacks. Some docstrings below still name 0.26, the version
they were written for; the hooks themselves run on 0.30. VENDORED_HOOKS: on vendored upstream modules. Does not import vllm at the top.
"""

from . import graft


def _source_patch(module, name, old, new, extra_globals=None) -> None:
    """Re-define module.name (or module.Class.method) from its own source with one
    exact text replacement (from lumi_dsv41)."""
    import inspect
    import textwrap

    owner_name, _, attr = name.rpartition(".")
    owner = getattr(module, owner_name) if owner_name else module
    target = owner.__dict__[attr] if owner_name else getattr(module, attr)
    source = textwrap.dedent(inspect.getsource(target))
    if source.count(old) != 1:
        raise RuntimeError(f"lumi_ml4: cannot patch {module.__name__}.{name}: "
                           f"{old!r} found {source.count(old)} times")
    module.__dict__.update(extra_globals or {})
    scope = {}
    exec(compile(source.replace(old, new), inspect.getsourcefile(module), "exec"),
         module.__dict__, scope)
    setattr(owner, attr, scope[attr])


# ---------------------------------------------------------- container modules


def _quark_fp8_block(module) -> None:
    """Quark FP8 per-block [128, 128] dense linears (no 0.26 scheme): see fp8_block.py."""
    from . import fp8_block

    fp8_block.install(module)


def _indexer_reserve(module) -> None:
    """The indexer's profile run reserves its decode-logits workspace. Off gfx942/950 it
    sizes it for the per-head torch fallback, [heads, rows, max_model_len] fp32: 16 GiB
    at 32 heads x 4096 rows x 32k, which left 3 GiB per GCD for KV. Without aiter nothing
    reads that workspace: the Triton paged logits (_indexer_logits) allocate their own
    [rows, max_model_len] output, which the profile run's transient-logits allocation
    covers. The rows fall back to max_num_batched_tokens in the profile run, so even the
    [rows, max_model_len] reservation is 2 GiB a GCD at 4096 x 131072, resident for the
    whole run. Reserve nothing then (V4.1's 6eab7ea)."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return

    def aiter_logits() -> bool:
        # As rocm_fp8_paged_mqa_logits decides; imported at call time, since
        # vllm._aiter_ops imports this module while it initialises.
        from vllm._aiter_ops import rocm_aiter_ops

        return rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled()

    _source_patch(module, "rocm_aiter_sparse_attn_indexer",
                  "        else:\n            workspace_manager.get_simultaneous(\n"
                  "                (\n                    (q_fp8.shape[1], decode_rows,",
                  "        elif _lumi_ml4_aiter_logits():  # lumi_ml4: else Triton logits\n"
                  "            workspace_manager.get_simultaneous(\n"
                  "                (\n                    (q_fp8.shape[1], decode_rows,",
                  {"_lumi_ml4_aiter_logits": aiter_logits})


def _mistral_grammar(module) -> None:
    """vLLM 0.30's MistralParser (--tool-call-parser / --reasoning-parser mistral) renders a
    lark grammar for every chat request with mistral_common's
    GrammarFactory.get_lark_from_jinja, without the `force_tool_names` argument that the
    container's mistral_common 1.13.1 requires: every chat request failed with 400 (job
    24696275). It also hands that call named tool choices, which the method refuses.
    mistral_common's own resolver (grammar_factory._text_grammar_spec) does this:

    - no tools, tool_choice auto, no JSON format: no grammar at all;
    - a named tool choice: that tool only, mode required, force_tool_names=True;
    - otherwise force_tool_names=False.

    Here the same: the factory method gets the missing argument (and maps a named
    choice), and the parser's grammar is dropped again for plain requests. A named choice
    also gets exactly one call (parallel_tool_calls off): its grammar is
    `think? content? ([TOOL_CALLS] name [ARGS] {json})+`, and with `+` the model repeated
    the same call until max_tokens (hundreds of get_time calls, job 24763714).

    A required or named choice must also call a tool at once (after optional thinking), as
    in OpenAI's API: mistral_common's `fcalls: content? (...)+` lets free text come first,
    and the model wrote text until max_tokens without a call (finish=length, job 24766360).
    Its `content?` is dropped from `fcalls` then, and tool names are pinned to the request's
    tools (mistral_common leaves them free for `required`: /.+/).

    The grammar is lark with token literals (<[9]>), which only the guidance backend reads:
    serve.sh sets --structured-outputs-config '{"backend":"guidance"}' (xgrammar failed to
    compile it: 500)."""
    import inspect

    from mistral_common.guidance.grammar_factory import GrammarFactory
    from mistral_common.protocol.instruct.tool_calls import NamedToolChoice, ToolChoiceEnum

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    stock_lark = GrammarFactory.get_lark_from_jinja
    if "force_tool_names" not in inspect.signature(stock_lark).parameters:
        return  # an older mistral_common that vLLM's call matches

    def get_lark_from_jinja(self, template, mode, tools, json_schema, parallel_tool_calls,
                            json_only, force_tool_names=None):
        if force_tool_names is None:
            force_tool_names = False
            if isinstance(mode, NamedToolChoice):
                name = mode.function.name
                tools = [t for t in tools or [] if t.function.name == name]
                if not tools:
                    raise ValueError(f"Tool choice `{name}` not found in available tools.")
                mode, force_tool_names = ToolChoiceEnum.required, True
                parallel_tool_calls = False
        if mode in (ToolChoiceEnum.required, ToolChoiceEnum.any) and json_schema is None:
            force_tool_names = True
        lark = stock_lark(self, template, mode, tools, json_schema, parallel_tool_calls,
                          json_only, force_tool_names)
        if mode in (ToolChoiceEnum.required, ToolChoiceEnum.any) and json_schema is None:
            strict = lark.replace("\nfcalls: content? ", "\nfcalls: ", 1)
            if strict == lark:
                raise RuntimeError("lumi_ml4: unexpected Mistral tool grammar; cannot make "
                                   "tool_choice required / named strict:\n" + lark[:400])
            lark = strict
        return lark

    GrammarFactory.get_lark_from_jinja = get_lark_from_jinja

    cls = module.MistralParser
    stock_adjust = cls.adjust_request

    def adjust_request(self, request):
        plain = (isinstance(request, ChatCompletionRequest)
                 and not request._grammar_from_parser
                 and not request.tools and request.tool_choice in (None, "auto")
                 and request.structured_outputs is None
                 and (request.response_format is None or request.response_format.type == "text"))
        request = stock_adjust(self, request)
        if plain and request._grammar_from_parser:
            request.structured_outputs = None
        return request

    cls.adjust_request = adjust_request


def _indexer_op(module) -> None:
    """Register the ROCm sparse indexer op without aiter. vLLM 0.30 does that itself only
    on gfx11 / gfx950 (_aiter_ops.register_ops_once), but every step in the op has a
    non-aiter path: Triton cache insert and gather, the compiled top-k, and the MQA logits,
    whose torch fallbacks _indexer_logits replaces with Triton (V4.1's INDEXER_GATE
    finding, lumi_dsv41/hooks.py)."""
    import torch

    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import direct_register_custom_op

    if not current_platform.is_rocm():
        return
    try:
        torch.ops.vllm.rocm_aiter_sparse_attn_indexer
        return
    except (AttributeError, RuntimeError):
        pass
    direct_register_custom_op(
        op_name="rocm_aiter_sparse_attn_indexer",
        op_func=module.rocm_aiter_sparse_attn_indexer,
        mutates_args=["topk_indices_buffer", "candidate_blocks"],
        fake_impl=module.rocm_aiter_sparse_attn_indexer_fake,
        dispatch_key=current_platform.dispatch_key,
    )


def _indexer_logits(module) -> None:
    """The indexer's logits off gfx942/950 without aiter, in Triton (V4.1's kernels):
    prefill in one kernel instead of torch einsum + passes (~10x), decode in one batched,
    graph-capturable launch instead of a per-sequence loop with host syncs. 0.26's writer
    stores K values in 16x16 SHUFFLE tiles iff block_size > 1, as V4.1's does."""
    from .mqa_logits import fp8_mqa_logits_triton
    from .paged_logits import fp8_paged_mqa_logits_triton

    module.fp8_mqa_logits_torch = fp8_mqa_logits_triton
    stock = module.rocm_fp8_paged_mqa_logits

    def rocm_fp8_paged_mqa_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                                  schedule_metadata, max_model_len, *args, **kw):
        from vllm._aiter_ops import rocm_aiter_ops

        if rocm_aiter_ops.is_enabled() or q_fp8.shape[1] != 1:
            return stock(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                         schedule_metadata, max_model_len, *args, **kw)
        return fp8_paged_mqa_logits_triton(q_fp8, kv_cache_fp8, weights, context_lens,
                                           block_tables, max_model_len,
                                           kv_cache_fp8.shape[1] > 1)

    module.rocm_fp8_paged_mqa_logits = rocm_fp8_paged_mqa_logits


def _indexer_gate(module) -> None:
    """vLLM 0.30's SparseAttnIndexer.forward_hip runs the ROCm op with aiter or on
    gfx11 / gfx950 and raises otherwise; on gfx90a make the same call (op registered by
    _indexer_op)."""
    _source_patch(module, "SparseAttnIndexer.forward_hip", "or on_gfx950()",
                  "or on_gfx950()\n            or True  # lumi_ml4: gfx90a, Triton logits")


def _kv_layer_config(module) -> None:
    """Upstream's indexer cache annotates get_kv_cache_config with KVCacheLayerConfig (the
    newer KV manager's per-layer policy); lumi_ml4 replaces that method with
    get_kv_cache_spec (_indexer_cache_spec), so the name only has to exist."""
    if "KVCacheLayerConfig" not in module.__dict__:
        module.KVCacheLayerConfig = type("KVCacheLayerConfig", (), {
            "__module__": module.__name__,
            "__doc__": "lumi_ml4 placeholder: not used by this plugin."})


def _router_guard(module) -> None:
    """Under CUDA graphs a batch is padded to the captured size and the pad rows carry
    whatever the graph pool held, sometimes NaN. ROCm's top-k softmax then gives a pad row
    duplicate expert ids, and triton_unfused builds its dispatch maps from a bitmatrix
    where duplicates collapse (V4.1's ROUTER_GUARD finding, lumi_dsv41/router_guard.py).
    With graphs the 2-node engine hung on a 51-token prefill (job 24248872). nan_to_num in
    place leaves finite rows bit-identical and allocates nothing in the graph pool."""
    import torch

    stock = module.vllm_topk_softmax

    def vllm_topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output,
                          *args, **kwargs):
        torch.nan_to_num_(gating_output, nan=0.0)
        return stock(topk_weights, topk_indices, token_expert_indices, gating_output,
                     *args, **kwargs)

    module.vllm_topk_softmax = vllm_topk_softmax


def _mla_kv_sharing(module) -> None:
    """0.26's runner aliases a sharing layer to its source's KV cache only for Attention
    layers (isinstance check in get_kv_cache_spec); MLAAttention is not one. Without this
    Mistral Large 4's nine sharing layers (39, 43, ..., 71) each got a private cache that
    nothing writes (MistralMLA skips their writes) and attended to zeros: coherent text,
    GSM8K 25 % (job 24233281; 72 latent caches per token instead of 63)."""
    from vllm.model_executor.layers.attention import MLAAttention

    _source_patch(module, "GPUModelRunner.get_kv_cache_spec",
                  "if isinstance(attn_module, Attention) and (",
                  "if isinstance(attn_module, (Attention, MLAAttention)) and (",
                  {"MLAAttention": MLAAttention})


def _mla_kv_sharing_v2(module) -> None:
    """The same gap in 0.30's model runner v2: get_shared_kv_cache_layers collects
    Attention layers only, so a sharing MLAAttention layer gets no spec, no group and no
    cache (KeyError 'model.layers.6.self_attn.attn' in the tiny model, job 24333058)."""
    from vllm.model_executor.layers.attention import MLAAttention

    _source_patch(module, "get_shared_kv_cache_layers",
                  "get_layers_from_vllm_config(vllm_config, Attention)",
                  "get_layers_from_vllm_config(vllm_config, (Attention, MLAAttention))",
                  {"MLAAttention": MLAAttention})


def _kv_sharing_groups(module) -> None:
    """With per-layer specs in one group (UniformTypeKVCacheSpecs: latent + indexer
    caches) 0.26 adds a sharing layer to the group's layer_names only, and the runner's
    spec lookup then fails; give it its source layer's spec. Hook on vllm.v1.worker.utils,
    before gpu_model_runner imports the function."""
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    stock = module.add_kv_sharing_layers_to_kv_cache_groups

    def add_kv_sharing_layers_to_kv_cache_groups(shared_kv_cache_layers, kv_cache_groups,
                                                 *args, **kwargs):
        stock(shared_kv_cache_layers, kv_cache_groups, *args, **kwargs)
        for group in kv_cache_groups:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                for name in group.layer_names:
                    if name in shared_kv_cache_layers and name not in spec.kv_cache_specs:
                        spec.kv_cache_specs[name] = spec.kv_cache_specs[
                            shared_kv_cache_layers[name]]

    module.add_kv_sharing_layers_to_kv_cache_groups = add_kv_sharing_layers_to_kv_cache_groups


PROMPT_LOGPROBS_ROWS = 512  # LUMI_ML4_PROMPT_LOGPROBS_ROWS overrides (tests)
_PROMPT_LOGPROBS_SLICES = """\
for _lo in range(0, num_logits, _LUMI_PROMPT_LOGPROBS_ROWS):
    _hi = min(num_logits, _lo + _LUMI_PROMPT_LOGPROBS_ROWS)
    logits = self.model.compute_logits(hidden_states[offset + _lo : offset + _hi])
    tgt_token_ids = prompt_token_ids[start_tok + _lo : start_tok + _hi]
    if self.model_config.logprobs_mode in ("raw_logits", "processed_logits"):
        scores = logits.to(torch.float32)
    else:
        scores = self.sampler.compute_logprobs(logits)
    del logits
    token_ids, logprobs, ranks, _ = self.sampler.gather_logprobs(
        scores, num_prompt_logprobs, tgt_token_ids
    )
    del scores
    chunk_slice = slice(start_idx + _lo, start_idx + _hi)
    logprobs_tensors.logprob_token_ids[chunk_slice].copy_(token_ids, non_blocking=True)
    logprobs_tensors.logprobs[chunk_slice].copy_(logprobs, non_blocking=True)
    logprobs_tensors.selected_token_ranks[chunk_slice].copy_(ranks, non_blocking=True)
"""


def _prompt_logprobs_slices(module) -> None:
    """Prompt logprobs in slices of PROMPT_LOGPROBS_ROWS prompt positions. 0.26 takes a
    whole prefill chunk at once: logits and their fp32 log-softmax over Mistral Large 4's
    204 800-token vocabulary are 3.1 GiB each at 4 096 tokens, which the profile run does
    not see, and the engine died of it (jobs 24232327 to 24232916)."""
    import inspect
    import textwrap

    cls = module.GPUModelRunner
    if getattr(cls, "_lumi_ml4_prompt_logprobs", False):
        return
    src = textwrap.dedent(inspect.getsource(cls.__dict__["_get_prompt_logprobs_dict"]))
    start = src.index("prompt_hidden_states = hidden_states[")
    start = src.rindex("\n", 0, start) + 1
    end_marker = "logprobs_tensors.selected_token_ranks[chunk_slice].copy_("
    if src.count(end_marker) != 1 or src.count("prompt_hidden_states = hidden_states[") != 1:
        raise RuntimeError("lumi_ml4: cannot patch _get_prompt_logprobs_dict")
    end = src.index(")", src.index(end_marker) + len(end_marker)) + 1
    indent = src[start:len(src) - len(src[start:].lstrip(" "))]
    src = src[:start] + textwrap.indent(_PROMPT_LOGPROBS_SLICES, indent) + src[end:]
    import os

    module.__dict__["_LUMI_PROMPT_LOGPROBS_ROWS"] = int(
        os.environ.get("LUMI_ML4_PROMPT_LOGPROBS_ROWS", PROMPT_LOGPROBS_ROWS))
    scope = {}
    exec(compile(src, inspect.getsourcefile(module), "exec"), module.__dict__, scope)
    cls._get_prompt_logprobs_dict = scope["_get_prompt_logprobs_dict"]
    cls._lumi_ml4_prompt_logprobs = True


HOOKS = {name: [graft.apply] for name in graft.GRAFTS}
HOOKS.setdefault("vllm.v1.kv_cache_interface", []).append(_kv_layer_config)
HOOKS.setdefault("vllm.v1.attention.ops.rocm_aiter_mla_sparse", []).extend(
    [_indexer_reserve, _indexer_op, _indexer_logits])
HOOKS.setdefault("vllm.model_executor.layers.sparse_attn_indexer", []).append(_indexer_gate)
HOOKS.setdefault("vllm.parser.mistral", []).append(_mistral_grammar)
HOOKS.setdefault("vllm.model_executor.layers.quantization.quark.quark", []).append(_quark_fp8_block)
HOOKS.setdefault("vllm.v1.worker.utils", []).append(_kv_sharing_groups)
HOOKS.setdefault("vllm.v1.worker.gpu.attn_utils", []).append(_mla_kv_sharing_v2)
HOOKS.setdefault("vllm.model_executor.layers.fused_moe.router.fused_topk_router",
                 []).append(_router_guard)
HOOKS.setdefault("vllm.v1.worker.gpu_model_runner", []).extend(
    [_prompt_logprobs_slices, _mla_kv_sharing])


# ------------------------------------------------------------- vendored modules


_MM_DEFAULTS = {"text_config", "vision_config", "image_token_index", "vision_feature_layer",
                "spatial_merge_size", "projector_hidden_act", "multimodal_projector_bias",
                "model_type"}


def _language_model_only(module) -> None:
    """Serve the language model only: drop the vision encoder before the Mistral config
    is adapted, so the architecture is MistralLarge4ForCausalLM rather than a multimodal
    wrapper (the Pixtral-style tower is not ported)."""
    stock = module.adapt_config_dict

    def adapt_config_dict(config_dict, defaults, *args, **kwargs):
        if config_dict.get("dsa"):
            config_dict = {k: v for k, v in config_dict.items() if k != "vision_encoder"}
            mm = dict(config_dict.get("multimodal") or {})
            mm.pop("vision_encoder_args", None)
            if "multimodal" in config_dict:
                config_dict["multimodal"] = mm
            # The checkpoint's HF config.json comes in as defaults; its multimodal keys
            # (text_config, vision_config, ...) would make the result a multimodal config.
            defaults = {k: v for k, v in (defaults or {}).items() if k not in _MM_DEFAULTS}
        return stock(config_dict, defaults, *args, **kwargs)

    module.adapt_config_dict = adapt_config_dict


def _mistral_mla(module) -> None:
    """Mistral's attention builds vLLM's MLAAttention with upstream-only arguments; give
    it 0.26's MLAAttention with KV sharing added (compat.MistralMLA)."""
    from .compat import MistralMLA

    module._MistralMLA = MistralMLA


def _indexer_cache_spec(module) -> None:
    """Upstream's indexer K cache describes itself with get_kv_cache_config (a newer KV
    manager API); 0.26 asks layers for get_kv_cache_spec, as DeepSeek-V3.2's cache does.
    The indexer's norms use upstream's LayerNorm (parameter dtype argument)."""
    from .compat import LayerNorm, indexer_cache_spec

    cls = module.MistralIndexerCache
    cls.get_kv_cache_spec = indexer_cache_spec
    cls.__abstractmethods__ = frozenset(cls.__abstractmethods__ - {"get_kv_cache_spec"})
    module.LayerNorm = LayerNorm


def _fusions(module) -> None:
    """Upstream's fused indexer K-cache writer (fusion "indexer_k_cache") writes with
    main's layout helpers and skips 0.26's insert; keep 0.26's writer, which the
    gather and logits readers here are matched to. The other fusions are plain Triton."""
    stock = module.fusion_enabled

    def fusion_enabled(name: str) -> bool:
        return name != "indexer_k_cache" and stock(name)

    module.fusion_enabled = fusion_enabled


_VISION_PREFIXES = ("vision_encoder.", "vision_language_adapter.", "patch_merger.",
                    "pre_mm_projector_norm.")


def _skip_vision_weights(module) -> None:
    """Language model only: the checkpoint's vision tower and adapter tensors have no
    parameters here (upstream's multimodal wrapper takes them)."""
    stock = module._load_weights

    def _load_weights(model, mistral_model, weights):
        return stock(model, mistral_model,
                     ((n, w) for n, w in weights if not n.startswith(_VISION_PREFIXES)))

    module._load_weights = _load_weights


VENDORED_HOOKS = {
    "vllm.models.mistral.mistral_large4.amd.model": [_skip_vision_weights],
    "vllm.models.mistral.amd.ops": [_fusions],
    "vllm.transformers_utils.configs.mistral": [_language_model_only],
    "vllm.models.mistral.amd.attention": [_mistral_mla],
    "vllm.models.mistral.amd.indexer": [_indexer_cache_spec],
}
