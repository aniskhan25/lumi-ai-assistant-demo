"""Functions the loader runs on modules right after they execute.

HOOKS: on the container's own vLLM modules (LAIF 20261203, vLLM 0.30): grafts of the
fork's helpers (graft.py) and hand-written additions where the fork's definition depends
on engine features the container lacks. VENDORED_HOOKS: on vendored fork modules.
Does not import vllm at the top. The indexer hooks are lumi_ml4's
(prod/mistral-large4-gfx90a), unchanged: Nano's DSA indexer is DeepSeek-V3.2's with FP8
keys, as ML4's is.
"""

import os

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
        raise RuntimeError(f"lumi_nano: cannot patch {module.__name__}.{name}: "
                           f"{old!r} found {source.count(old)} times")
    module.__dict__.update(extra_globals or {})
    scope = {}
    exec(compile(source.replace(old, new), inspect.getsourcefile(module), "exec"),
         module.__dict__, scope)
    setattr(owner, attr, scope[attr])


def _placeholder(module, name: str) -> None:
    """A name the fork imports that nothing here calls (loader._placeholder: raises
    if instantiated)."""
    from .loader import _placeholder as make

    if name not in module.__dict__:
        setattr(module, name, make(module.__name__, name))


# ---------------------------------------------------------- container modules


def _kv_cache_interface(module) -> None:
    """The fork's per-layer KV interface (`KVCacheLayerConfig`) has no 0.30 counterpart.
    Its only user, the ML5 indexer cache, gets 0.30's get_kv_cache_spec instead
    (_nano_indexer); the name only has to import."""
    _placeholder(module, "KVCacheLayerConfig")


def _mamba_abstract(module) -> None:
    """GDP prefill checkpoints serve prefix caching of the recurrent state: off."""
    module.get_mamba_prefill_checkpoint_alignment = lambda vllm_config: None


def _flashinfer_autotune(module) -> None:
    _placeholder(module, "flashinfer_autotune_root")


def _sparse_utils(module) -> None:
    """0.30 keeps each layer's blocks contiguous: no stride alignment to add (the fork
    interleaves the pages of different layers)."""
    module.align_blocks_to_rows = lambda spec, rows=1: spec


def _base_router(module) -> None:
    """0.30's forward context has no CUDA-graph padding mask: route every row."""
    module.get_moe_padding_mask = lambda num_tokens: None


def _attention_config(module) -> None:
    """The fork's AttentionConfig.sparse_mla_prefill_workspace_factor sizes the sparse-MQA
    and indexer prefill workspaces in multiples of max_model_len; its VllmConfig sets 5
    up to 256k tokens (else 2). 0.30 has no such field: a class-level default of 5
    (LUMI serves at most 256k)."""
    if not hasattr(module.AttentionConfig, "sparse_mla_prefill_workspace_factor"):
        module.AttentionConfig.sparse_mla_prefill_workspace_factor = 5


def _platform_block_alignment(module) -> None:
    """Nano's attention block size, which 0.30 raises to hold a GDP state page.

    0.30 aligns it to the platform's default attention backend (16-token kernel
    blocks); Nano's sparse-MQA layers need multiples of 64. Their kernels also read
    the cache as flat [K | V] rows of 1024 bytes with a block stride of whole rows
    (sparse_utils.flat_kv_row_view), and the mixed page shapes force a block-compact
    layout (BLHNC), where that stride spans every layer's page in the block: the
    GDP pages are padded to the attention page, but the indexer's are 132 bytes a
    token. The fork pads each block to whole rows (block_stride_alignment), which 0.30
    lacks; a block size of a multiple of 256 makes 132 * block_size a multiple of 1024.
    """
    cls = module.Platform
    stock = cls._get_indexer_block_alignment.__func__

    def _get_indexer_block_alignment(klass, vllm_config):
        text = getattr(vllm_config.model_config, "hf_text_config", None)
        if getattr(text, "hybrid_layer_pattern", None):
            return 256
        return stock(klass, vllm_config)

    cls._get_indexer_block_alignment = classmethod(_get_indexer_block_alignment)


def _mistral_grammar(module) -> None:
    """From lumi_ml4 (prod/mistral-large4-gfx90a), unchanged; Nano's tekken uses the same
    tool and think tokens.

    vLLM 0.30's MistralParser (--tool-call-parser / --reasoning-parser mistral) renders a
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
                raise RuntimeError("lumi_nano: unexpected Mistral tool grammar; cannot make "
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


def _speculative_config(module) -> None:
    """MTP for Nano (--speculative-config '{"method":"mtp",...}'): the draft config comes
    from SpeculativeConfig.hf_config_override, which in the fork maps a Mistral Large 5
    target with an `mtp` block to get_mistral_large_5_mtp_config (the shadowed
    configs/mistral.py has it); 0.30's override does not know the model. The method is then
    re-detected from the draft's model_type, which must be one of MTPModelTypes (read with
    get_args at call time), as the fork lists it."""
    from typing import Literal, get_args

    if "mistral_large5_mtp" not in get_args(module.MTPModelTypes):
        module.MTPModelTypes = Literal[get_args(module.MTPModelTypes) + ("mistral_large5_mtp",)]
    cls = module.SpeculativeConfig
    stock = cls.hf_config_override

    def hf_config_override(hf_config):
        text = getattr(hf_config, "text_config", hf_config)
        if getattr(text, "model_type", None) == "mistral_large5" and getattr(
                text, "mtp_config", None):
            from vllm.transformers_utils.configs.mistral import get_mistral_large_5_mtp_config

            return get_mistral_large_5_mtp_config(text)
        return stock(hf_config)

    cls.hf_config_override = staticmethod(hf_config_override)


def _indexer_reserve(module) -> None:
    """lumi_ml4: without aiter nothing reads the indexer's decode-logits workspace (the
    Triton paged logits allocate their own output); reserve none (2 GiB a GCD at 131k)."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return

    def aiter_logits() -> bool:
        from vllm._aiter_ops import rocm_aiter_ops

        return rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled()

    _source_patch(module, "rocm_aiter_sparse_attn_indexer",
                  "        else:\n            workspace_manager.get_simultaneous(\n"
                  "                (\n                    (q_fp8.shape[1], decode_rows,",
                  "        elif _lumi_nano_aiter_logits():  # lumi_nano: else Triton logits\n"
                  "            workspace_manager.get_simultaneous(\n"
                  "                (\n                    (q_fp8.shape[1], decode_rows,",
                  {"_lumi_nano_aiter_logits": aiter_logits})


def _indexer_op(module) -> None:
    """lumi_ml4: register the ROCm sparse indexer op without aiter (vLLM 0.30 does it only
    on gfx11 / gfx950); every step has a non-aiter path."""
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
    """lumi_ml4: the indexer's logits on gfx90a in Triton (V4.1's kernels), prefill and
    batched graph-capturable decode, instead of the torch fallbacks."""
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
    """lumi_ml4: SparseAttnIndexer.forward_hip runs the ROCm op only with aiter or on
    gfx11 / gfx950; on gfx90a make the same call (op registered by _indexer_op)."""
    _source_patch(module, "SparseAttnIndexer.forward_hip", "or on_gfx950()",
                  "or on_gfx950()\n            or True  # lumi_nano: gfx90a, Triton logits")


HOOKS = {name: [graft.apply] for name in graft.GRAFTS}
HOOKS.setdefault("vllm.v1.kv_cache_interface", []).append(_kv_cache_interface)
HOOKS.setdefault("vllm.model_executor.layers.mamba.abstract", []).append(_mamba_abstract)
HOOKS.setdefault("vllm.model_executor.warmup.flashinfer_autotune_cache", []).append(
    _flashinfer_autotune)
HOOKS.setdefault("vllm.v1.attention.backends.mla.sparse_utils", []).append(_sparse_utils)
HOOKS.setdefault("vllm.model_executor.layers.fused_moe.router.base_router", []).append(
    _base_router)
HOOKS.setdefault("vllm.config.attention", []).append(_attention_config)
HOOKS.setdefault("vllm.platforms.interface", []).append(_platform_block_alignment)
HOOKS.setdefault("vllm.config.speculative", []).append(_speculative_config)
HOOKS.setdefault("vllm.v1.attention.ops.rocm_aiter_mla_sparse", []).extend(
    [_indexer_reserve, _indexer_op, _indexer_logits])
HOOKS.setdefault("vllm.model_executor.layers.sparse_attn_indexer", []).append(_indexer_gate)
HOOKS.setdefault("vllm.parser.mistral", []).append(_mistral_grammar)


# ------------------------------------------------------------- vendored modules

_MM_DEFAULTS = {"text_config", "vision_config", "image_token_index", "vision_feature_layer",
                "spatial_merge_size", "projector_hidden_act", "multimodal_projector_bias",
                "model_type"}


def _nano_config(module) -> None:
    """Adapt Nano's params.json for gfx90a before the fork's remap runs:
    - language model only unless VLLM_NANO_VISION=1: drop the vision encoder (with it,
      the fork's remap builds the Pixtral wrapper, MistralLarge5ForConditionalGeneration);
    - no quantization config: the trunk's BF16 weights load as BF16 (gfx90a has no FP8
      units; their MXFP8 qscale_weight is skipped, the fork's bf16_linears path) and the
      MXFP4 experts load into experts.NanoMxfp4Experts, which needs no config;
    - BF16 sparse-MQA KV cache instead of fp8_ds_mla (its Triton kernels cast to
      float8e4nv, which gfx90a lacks; 8 layers x 1 KV head make the cache small anyway).
    The indexer keeps its FP8 keys (as trained), read by ML4's Triton logits."""
    stock = module.adapt_config_dict

    def adapt_config_dict(config_dict, defaults, *args, **kwargs):
        if config_dict.get("hybrid_layer_pattern") and config_dict.get("gdp"):
            vision = os.environ.get("VLLM_NANO_VISION", "0") == "1"
            drop = ("quantization", "converted") + (() if vision else ("vision_encoder",))
            config_dict = {k: v for k, v in config_dict.items() if k not in drop}
            if not vision:
                mm = dict(config_dict.get("multimodal") or {})
                mm.pop("vision_encoder_args", None)
                if "multimodal" in config_dict:
                    config_dict["multimodal"] = mm
                defaults = {k: v for k, v in (defaults or {}).items() if k not in _MM_DEFAULTS}
            if config_dict.get("dsa"):
                config_dict["dsa"] = {**config_dict["dsa"], "fp8_kv_cache": False}
        return stock(config_dict, defaults, *args, **kwargs)

    module.adapt_config_dict = adapt_config_dict


_VISION_PREFIXES = ("vision_encoder.", "vision_language_adapter.", "patch_merger.",
                    "pre_mm_projector_norm.")


def _nano_model(module) -> None:
    """Language model only: the checkpoint's vision tensors (stored without the fork's
    `mm_embeddings.` prefix) have no parameters here."""
    stock = module.map_ml5_weight_name

    def map_ml5_weight_name(name, sublayer_blocks):
        if name.startswith(_VISION_PREFIXES):
            return None
        return stock(name, sublayer_blocks)

    module.map_ml5_weight_name = map_ml5_weight_name


def _nano_indexer(module) -> None:
    """The indexer K cache on 0.30's KV interface, as DeepSeek-V3.2's: get_kv_cache_spec
    instead of the fork's get_kv_cache_config, slot-mapped by vLLM's
    DeepseekV32IndexerBackend rather than self-addressed. 0.30's SparseAttnIndexer lacks
    the fork's skip_topk_buffer_clear (its fused CUDA writer only)."""
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    cls = module.MistralIndexerCache
    stock_init = cls.__init__

    def __init__(self, *args, self_addressed=True, **kwargs):
        stock_init(self, *args, self_addressed=False, **kwargs)

    def get_kv_cache_spec(self, vllm_config):
        return MLAAttentionSpec(block_size=vllm_config.cache_config.block_size,
                                num_kv_heads=1, head_size=self.head_dim, dtype=self.dtype)

    cls.__init__ = __init__
    cls.get_kv_cache_spec = get_kv_cache_spec
    cls.get_attn_backend = lambda self: DeepseekV32IndexerBackend
    cls.__abstractmethods__ = frozenset(cls.__abstractmethods__ - {"get_kv_cache_spec"})

    stock_op = module.SparseAttnIndexer

    class SparseAttnIndexer(stock_op):
        def __init__(self, *args, skip_topk_buffer_clear=False, **kwargs):
            super().__init__(*args, **kwargs)

    module.SparseAttnIndexer = SparseAttnIndexer


def _nano_sparse_mqa(module) -> None:
    """The fork registers its sparse-MQA backend under a new enum name; 0.30's
    AttentionBackendEnum is fixed and resolves out-of-tree backends through CUSTOM.
    Only one CUSTOM backend can exist per process: Nano has one."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    cls = module.MistralSparseMQABackend
    cls.get_name = staticmethod(lambda: "CUSTOM")
    register_backend(AttentionBackendEnum.CUSTOM)(cls)


def _nano_gdp(module) -> None:
    """The fork pre-compiles o_norm's keys of a newer gated-norm kernel (groups tiled per
    row, vllm#67733); 0.30's kernel has no such keys and compiles on first use."""
    module.MistralGDPAttention._register_jit_warmup = lambda self, vllm_config: None


class _NoSPResidual:
    """sp_residual._active_sp without a ContextVar: torch 2.13's Dynamo cannot trace
    ContextVar.get, which every row-parallel linear calls. SP residual (fused GEMM +
    reduce-scatter) is SM100-only (sp_residual.unsupported_reason), never active here."""

    @staticmethod
    def get():
        return None

    def set(self, value):
        raise RuntimeError("lumi_nano: SP residual is SM100-only")


def _nano_sp_residual(module) -> None:
    module._active_sp = _NoSPResidual()


def _nano_wide_residual(module) -> None:
    """The fork's fused wide-residual kernel (write + reads + RMSNorm in one Triton launch)
    is gated to CUDA; ROCm got the torch fallback: per-stream sigmoids, products and
    copies for every sublayer (~280 sigmoid launches a decode step, 10 ms of 65 at one
    user: job 24796530). The kernel is plain Triton; its MXFP8 output (float8e4nv, not on
    gfx90a) is only used for MXFP8 linears, which Nano's BF16 serving has none of. The
    fused all-reduce variant (cute-dsl) stays off: the all-reduce runs first.
    VLLM_NANO_WIDE_FUSED=0 keeps the torch path."""
    import os

    if os.environ.get("VLLM_NANO_WIDE_FUSED", "1") != "1":
        return
    import types

    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.triton_utils import tl

    # The kernels call libdevice's div_rn (CUDA's correctly rounded division), which HIP's
    # libdevice lacks; Triton's own tl.div_rn is the same IEEE division on both.
    # Built from HIP's libdevice: a copy of the generic triton.language.extra.libdevice
    # with div_rn replaced still failed with the same error (its other entries keep
    # resolving to the backend module, it seems); this one compiles and matches.
    import triton.language.extra.hip.libdevice as hip_libdevice

    shim = types.ModuleType("lumi_nano_tldevice")
    shim.__dict__.update({k: v for k, v in vars(hip_libdevice).items()
                          if not k.startswith("__")})
    shim.div_rn = tl.div_rn
    module.tldevice = shim

    _source_patch(module, "wide_reads", "current_platform.is_cuda()\n",
                  "(current_platform.is_cuda() or current_platform.is_rocm())\n")
    fused = module.wide_reads

    def wide_reads(streams, reads, write=None, *, reduce_update=False):
        if reduce_update and write is not None:
            connection, update, extra_update = write
            write = (connection, tensor_model_parallel_all_reduce(update), extra_update)
        return fused(streams, reads, write, reduce_update=False)

    module.wide_reads = wide_reads


def _nano_moe(module) -> None:
    from .experts import patch_moe_module

    patch_moe_module(module)


_ML5 = "vllm.models.mistral.mistral_large5.nvidia"
VENDORED_HOOKS = {
    "vllm.transformers_utils.configs.mistral": [_nano_config],
    f"{_ML5}.model": [_nano_model],
    f"{_ML5}.indexer": [_nano_indexer],
    f"{_ML5}.moe": [_nano_moe],
    f"{_ML5}.gdp": [_nano_gdp],
    f"{_ML5}.sp_residual": [_nano_sp_residual],
    f"{_ML5}.wide_residual": [_nano_wide_residual],
    f"{_ML5}.sparse_mqa": [_nano_sparse_mqa],
}
