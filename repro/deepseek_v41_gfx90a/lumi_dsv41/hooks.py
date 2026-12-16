"""Functions the loader runs on modules right after they execute.

HOOKS: the container's engine-side modules (LAIF 20261203, vLLM 0.30 = upstream 2026-09-21).
Grafts of upstream helpers come from graft.py; the rest are hand-written where upstream's
(2026-11-10, vendor/) definition depends on engine features 0.30 lacks. 0.30 has the
upstream KV-cache model 0.26 lacked (per-state pages, KVCacheLayout, CircularBufferSpec and
its manager, block_table_width, bind_kv_cache), so the 0.26 shims for those are gone.
VENDORED_HOOKS: gfx90a fixes on vendored modules. Does not import vllm at the top.
"""

from . import graft


# Config fields upstream added after 0.30, as class-level defaults: instances that lack
# the field read these, and pickling to workers is unaffected. Values are upstream's
# defaults, except where an upstream default enables a feature that needs engine support
# 0.30 lacks (marked), or upstream resolves the value per platform (ROCm gfx90a here).
CONFIG_DEFAULTS = {
    "vllm.config.attention:AttentionConfig": {
        "indexer_sparse_logits": False,  # upstream: resolved; True only on SM100 + DeepGEMM
        "indexer_logits_dtype": "float32",  # upstream: resolved; bf16 only with MX scales
        "sparse_mla_prefill_workspace_factor": None,
        "sparse_mla_shard_q": True,
    },
    "vllm.config.cache:CacheConfig": {"swa_bounded_replay": False},  # upstream True: needs scheduler replay
    "vllm.config.compilation:CompilationConfig": {"cudagraph_decoder_replay": False},
    "vllm.config.kernel:KernelConfig": {"monokernel": False},
}


def _config_defaults(module) -> None:
    for target, fields in CONFIG_DEFAULTS.items():
        module_name, cls_name = target.split(":")
        if module_name != module.__name__:
            continue
        cls = getattr(module, cls_name)
        for name, value in fields.items():
            if name not in getattr(cls, "__dataclass_fields__", {}) and not hasattr(cls, name):
                setattr(cls, name, value)
    if module.__name__ == "vllm.config.attention":
        cls = module.AttentionConfig

        def resolve_indexer_kv_dtype(self, default):
            """Upstream: substitute `default` for "auto"."""
            return default if self.indexer_kv_dtype == "auto" else self.indexer_kv_dtype

        def resolve_indexer_logits_dtype(self, default):
            return default if self.indexer_logits_dtype == "auto" else self.indexer_logits_dtype

        for fn in (resolve_indexer_kv_dtype, resolve_indexer_logits_dtype):
            if not hasattr(cls, fn.__name__):  # 0.30 has resolve_indexer_kv_dtype
                setattr(cls, fn.__name__, fn)
    if module.__name__ == "vllm.config.parallel":
        cls = module.ParallelConfig
        if not hasattr(cls, "pcp_shard_decode_requests"):
            cls.pcp_shard_decode_requests = property(
                lambda self: self.prefill_context_parallel_size > 1
                and self.decode_context_parallel_size == 1
            )


def _aiter_ops(module) -> None:
    """rocm_aiter_ops members V4.1's ROCm code calls. LAIF ships no aiter (gfx942/950
    only), where upstream's checks all return False and its kernels never run."""
    cls = module.rocm_aiter_ops

    def disabled(cls) -> bool:
        return False

    for name in ("is_rdna_aiter_enabled", "is_triton_sparse_mla_enabled",
                 "is_indexer_top_k_enabled"):
        if not hasattr(cls, name):
            setattr(cls, name, classmethod(disabled))
    if not hasattr(cls, "is_indexer_top_k_supported"):
        cls.is_indexer_top_k_supported = classmethod(lambda cls, **kwargs: False)
    if not hasattr(cls, "dsv4_indexer_prefers_native_top_k"):
        # Upstream verbatim (a shape heuristic, no aiter call).
        def dsv4_indexer_prefers_native_top_k(*, num_rows, num_columns, topk_tokens) -> bool:
            return topk_tokens == 512 and 0 < num_rows <= 384 and num_columns <= 1024 * 1024

        cls.dsv4_indexer_prefers_native_top_k = staticmethod(dsv4_indexer_prefers_native_top_k)
    for name in ("fused_qk_rmsnorm_group_quant", "gemm_a8w8_blockscale_bpreshuffle",
                 "indexer_top_k_decode", "indexer_top_k_prefill", "triton_sparse_mla_fwd",
                 "mhc_fused_post_pre_delayed_prefers_unfused"):
        if not hasattr(cls, name):
            def unavailable(*args, _name=name, **kwargs):
                raise NotImplementedError(f"rocm_aiter_ops.{_name}: aiter is not available on gfx90a")

            setattr(cls, name, staticmethod(unavailable))


def _rocm_platform(module) -> None:
    cls = module.RocmPlatform
    if not hasattr(cls, "enable_multi_stream_overlap"):
        # Upstream's ROCm gate allows side streams only inside graph capture; keep
        # every overlap off on gfx90a (the interface default).
        cls.enable_multi_stream_overlap = classmethod(lambda cls, aux_stream_list, attn_metadata: False)


def _envs(module) -> None:
    """Upstream environment variables (envs.py), with upstream's defaults."""
    import os

    added = {
        "VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB":
            lambda: int(os.getenv("VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB", "2048")),
        "VLLM_TRITON_JIT_WARMUP_NUM_THREADS":
            lambda: int(os.getenv("VLLM_TRITON_JIT_WARMUP_NUM_THREADS", "4")),
        "VLLM_USE_FUSED_MQA_TOPK": lambda: bool(int(os.getenv("VLLM_USE_FUSED_MQA_TOPK", "1"))),
    }
    for name, fn in added.items():
        module.environment_variables.setdefault(name, fn)


def _mhc_no_tilelang(module) -> None:
    """TileLang mHC is wrong on gfx90a: its HIP codegen drops barriers in the
    warp-specialised pre stage (found on V4-Flash, repro/dsv4_flash_debug). Upstream turns
    it off only on gfx942; do the same on gfx90a, so the torch/Triton fallbacks run
    (V4's DSV4_TORCH_MHC=1)."""
    import os

    from vllm.platforms import current_platform

    if current_platform.is_rocm() and os.environ.get("DSV41_TILELANG_MHC") != "1":
        module.HAS_TILELANG_MHC = False


def _mhc_triton(module) -> None:
    """DSV41_MHC_TRITON=1: the delayed pre and the post in Triton (mhc_triton.py) where
    neither aiter nor TileLang serves them, instead of the torch references."""
    import os

    if (os.environ.get("DSV41_MHC_TRITON") != "1" or module.HAS_AITER_MHC
            or module.HAS_TILELANG_MHC):
        return
    from .mhc_triton import mhc_post_triton, mhc_pre_delayed_triton

    def pre_forward_hip(self, residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                        hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, pre_mix=None,
                        x=None, norm_weight=None, norm_eps=1e-6, sublayer_out=None,
                        post_layer_mix=None, comb_res_mix=None):
        residual = self._maybe_post(residual, sublayer_out, post_layer_mix, comb_res_mix)
        post, comb, layer_input, next_pre = mhc_pre_delayed_triton(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
            hc_post_mult_value, sinkhorn_repeat, pre_mix=pre_mix, x=x)
        return (residual, post, comb, module._apply_mhc_norm(layer_input, norm_weight, norm_eps),
                next_pre)

    def post_forward_hip(self, x, residual, post_layer_mix, comb_res_mix):
        return mhc_post_triton(x, residual, post_layer_mix, comb_res_mix)

    module.MHCPreDelayedOp.forward_hip = pre_forward_hip
    module.MHCPostOp.forward_hip = post_forward_hip


def _mhc_kernels(module) -> None:
    """kernels/mhc/torch.py has upstream's delayed pre (0.30's copy is upstream's code), but
    the package's __init__ does not re-export it as upstream's does."""
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch

    module.mhc_pre_delayed_torch = mhc_pre_delayed_torch


def _multi_stream_utils(module) -> None:
    """Upstream's execute_in_parallel(default_first=...) orders the default stream's
    work only when multi-stream runs; the plugin keeps it off (enable=False), where both
    run sequentially, default first."""
    stock = module.execute_in_parallel

    def execute_in_parallel(*args, default_first: bool = False, **kwargs):
        return stock(*args, **kwargs)

    module.execute_in_parallel = execute_in_parallel


def _source_patch(module, name, old, new, extra_globals=None) -> None:
    """Re-define module.name (or module.Class.method) from its own source with one
    exact text replacement."""
    import inspect
    import textwrap

    owner_name, _, attr = name.rpartition(".")
    owner = getattr(module, owner_name) if owner_name else module
    target = owner.__dict__[attr] if owner_name else getattr(module, attr)
    source = textwrap.dedent(inspect.getsource(target))
    if source.count(old) != 1:
        raise RuntimeError(f"lumi_dsv41: cannot patch {module.__name__}.{name}: "
                           f"{old!r} found {source.count(old)} times")
    module.__dict__.update(extra_globals or {})
    scope = {}
    exec(compile(source.replace(old, new), inspect.getsourcefile(module), "exec"),
         module.__dict__, scope)
    setattr(owner, attr, scope[attr])


def _debug_kv_groups(module) -> None:
    """DSV41_DEBUG_KV=1: log the KV cache groups and any layer left out of them."""
    import os

    if os.environ.get("DSV41_DEBUG_KV") != "1":
        return
    stock = module.get_kv_cache_groups

    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        specs = dict(kv_cache_spec)
        groups = stock(vllm_config, kv_cache_spec)
        grouped = {n for g in groups for n in g.layer_names}
        for i, g in enumerate(groups):
            print(f"[DSV41_DEBUG_KV] group {i}: {type(g.kv_cache_spec).__name__} "
                  f"{len(g.layer_names)} layers {g.layer_names[:4]}...", flush=True)
        for name, spec in specs.items():
            print(f"[DSV41_DEBUG_KV] spec {name}: {type(spec).__name__} block={spec.block_size} "
                  f"page={spec.page_size_bytes} window={getattr(spec, 'sliding_window', None)} "
                  f"ratio={getattr(spec, 'compress_ratio', None)}", flush=True)
            if name not in grouped:
                print(f"[DSV41_DEBUG_KV] UNGROUPED {name}: {spec}", flush=True)
        return groups

    module.get_kv_cache_groups = get_kv_cache_groups


def _config_replace(module) -> None:
    """vllm.config.utils.replace rebuilds a config from its instance __dict__ and raises
    for any key that is not a dataclass field. The plugin stores upstream-only settings as
    plain attributes on the container's AttentionConfig
    (sparse_mla_prefill_workspace_factor; __init__.py verify_and_update_config), so the
    DSpark loader's replace(attention_config, ...) failed (job 23861137). Skip non-fields
    when rebuilding, then carry them over to the new instance."""
    import dataclasses

    def replace(dataclass_instance, /, **kwargs):
        cls = type(dataclass_instance)
        names = {f.name for f in dataclasses.fields(cls)}
        current = dataclass_instance.__dict__
        carry = {k: v for k, v in current.items() if k not in kwargs and k not in names}
        init = {k: v for k, v in current.items()
                if k in names and k not in carry and module.is_init_field(cls, k)}
        init.update(kwargs)
        new = cls(**init)
        for k, v in carry.items():  # upstream-only attributes the plugin set
            object.__setattr__(new, k, v)
        return new

    module.replace = replace


def _gc_control(module) -> None:
    """Python garbage collection in the workers (agentic-turn profile, job 23974033: a
    27.6 ms and a 7.7 ms stall inside Triton launches with no traced work under them).

    DSV41_GC_LOG=1: time every collection; every 60 s print the count and time of those
    over 2 ms per generation. DSV41_GC_FREEZE=1: after CUDA-graph capture, collect once
    and move everything alive to the permanent generation (gc.freeze), so later full
    collections skip the model's and the engine's long-lived objects."""
    import gc
    import os
    import time

    if os.environ.get("DSV41_GC_LOG") == "1" and not getattr(gc, "_lumi_dsv41_log", False):
        gc._lumi_dsv41_log = True
        state = {"t0": 0.0, "last": time.monotonic(), "stats": {}}

        def callback(phase, info):
            now = time.perf_counter()
            if phase == "start":
                state["t0"] = now
                return
            ms = (now - state["t0"]) * 1e3
            if ms >= 2.0:
                n, tot, mx = state["stats"].get(info["generation"], (0, 0.0, 0.0))
                state["stats"][info["generation"]] = (n + 1, tot + ms, max(mx, ms))
            if time.monotonic() - state["last"] >= 60 and state["stats"]:
                text = ", ".join(f"gen{g}: {n} x, {tot:.0f} ms, max {mx:.1f} ms"
                                 for g, (n, tot, mx) in sorted(state["stats"].items()))
                print(f"[DSV41_GC] pid {os.getpid()} collections >= 2 ms in the last "
                      f"{time.monotonic() - state['last']:.0f} s: {text}", flush=True)
                state["stats"] = {}
                state["last"] = time.monotonic()

        gc.callbacks.append(callback)

    if os.environ.get("DSV41_GC_FREEZE") == "1":
        runner = module.GPUModelRunner
        stock = runner.capture_model

        def capture_model(self, *args, **kwargs):
            out = stock(self, *args, **kwargs)
            if kwargs.get("profile_only"):
                return out
            gc.collect()
            gc.freeze()
            print(f"[DSV41_GC] pid {os.getpid()} froze {gc.get_freeze_count()} objects "
                  "after graph capture", flush=True)
            return out

        runner.capture_model = capture_model


def _expert_counts(module) -> None:
    """DSV41_EXPERT_COUNTS=<path>: count, per MoE layer, how often the router picks each
    global expert (forward_modular's top-k ids, before the EP remap), on rank 0 only (every
    rank routes the same tokens), on the GPU and outside graph capture (so: eager steps,
    i.e. every step carrying a prefill chunk). Written to <path> as JSON every 60 s, for a
    balanced expert placement (the linear one leaves rank 0 ~20 % busier than rank 2 in
    every profile, README)."""
    import json
    import os
    import time

    path = os.environ.get("DSV41_EXPERT_COUNTS")
    if not path:
        return
    import torch

    cls = module.RoutedExperts
    stock = cls.forward_modular
    state = {"counts": {}, "last": time.monotonic(), "rank": None}

    def forward_modular(self, x, topk_weights, topk_ids, *args, **kwargs):
        if state["rank"] is None:
            dist = torch.distributed
            state["rank"] = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if state["rank"] == 0 and not torch.cuda.is_current_stream_capturing():
            n = self.global_num_experts if hasattr(self, "global_num_experts") else 384
            c = state["counts"].get(self.layer_name)
            if c is None:
                c = state["counts"][self.layer_name] = torch.zeros(n, dtype=torch.int64,
                                                                    device=topk_ids.device)
            ids = topk_ids.reshape(-1).long()
            c += torch.bincount(ids[ids >= 0], minlength=n)[:n]
            if time.monotonic() - state["last"] > 60:
                state["last"] = time.monotonic()
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({k: v.tolist() for k, v in state["counts"].items()}, f)
                os.replace(tmp, path)
        return stock(self, x, topk_weights, topk_ids, *args, **kwargs)

    cls.forward_modular = forward_modular


def _expert_placement(module) -> None:
    """DSV41_EXPERT_PLACEMENT=<json>: a per-layer expert -> EP rank placement instead of the
    linear one (48 consecutive experts a rank). The JSON maps a MoE layer name to 384 ranks
    (expert_placement.py, from EXPERT_COUNTS router counts); layers not in it stay linear.

    Each layer ends in an all-reduce that waits for its slowest rank, and the router's hot
    experts are concentrated in a different rank per layer: timed on the served kernels, a
    balanced placement cuts the MoE critical path of a 2048-token chunk from 146.6 to
    120.6 ms (test_moe_placement.py, job 23997455). The map is the one ExpertMapManager
    hands both the weight loader (global -> local expert id; others are skipped) and the
    Triton MoE path (remap_topk_to_local), so overriding it before weights load is enough.
    Local ids follow ascending global ids."""
    import json
    import os

    path = os.environ.get("DSV41_EXPERT_PLACEMENT")
    if not path:
        return
    import torch

    import vllm.model_executor.layers.fused_moe.expert_map_manager as emm

    placement = json.load(open(path))
    manager_cls = emm.ExpertMapManager
    if not getattr(manager_cls, "_lumi_placement_hook", False):
        stock_calc = manager_cls._calculate_expert_maps

        def _calculate_expert_maps(self):
            stock_calc(self)
            ranks = getattr(self, "_lumi_placement", None)
            if ranks is None or self._expert_map is None:
                return
            assert len(ranks) == self.global_num_experts and self.num_fused_shared_experts == 0
            mine = [e for e, r in enumerate(ranks) if r == self.ep_rank]
            assert len(mine) == self._local_num_experts, (len(mine), self._local_num_experts)
            emap = torch.full((self.global_num_experts,), -1, dtype=torch.int32)
            emap[mine] = torch.arange(len(mine), dtype=torch.int32)
            self._expert_map = emap.to(self._expert_map.device)
            if self._expert_mask is not None:
                self._expert_mask[: self.global_num_experts] = emap > -1

        manager_cls._calculate_expert_maps = _calculate_expert_maps
        manager_cls._lumi_placement_hook = True

    cls = module.RoutedExperts
    stock_init = cls.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        ranks = placement.get(self.layer_name)
        if ranks is not None and self.expert_map_manager.expert_map is not None:
            self.expert_map_manager._lumi_placement = ranks
            self.expert_map_manager._calculate_expert_maps()
            self.update_expert_map_info()

    cls.__init__ = __init__


def _effort_mapping(module) -> None:
    """vLLM 0.30's copy of the V4.1 prompt encoder maps reasoning_effort low / high / max to a
    budget of 25 / 50 / 100 (and xhigh 75), with high the default; the model card's reference
    (encoding/encoding.py next to the weights) maps them to 50 / 75 / 100, default high = 75.
    Otherwise the two render the same prompts (enc_diff: plain, multi-turn, tools, tool
    results, mid-conversation system; thinking and chat). Use the model card's budgets; the
    tokenizer imports this same dict."""
    module.REASONING_EFFORT_MAPPINGS.update({"low": 50, "high": 75, "max": 100})


HOOKS = {name: [graft.apply] for name in graft.GRAFTS}
HOOKS["vllm.tokenizers.deepseek_v41_encoding"] = [_effort_mapping]
HOOKS.setdefault("vllm.config.utils", []).append(_config_replace)
HOOKS.setdefault("vllm.v1.worker.gpu.model_runner", []).append(_gc_control)
HOOKS.setdefault("vllm.model_executor.layers.fused_moe.routed_experts", []).extend(
    [_expert_counts, _expert_placement])
HOOKS.setdefault("vllm.v1.core.kv_cache_utils", []).append(_debug_kv_groups)
HOOKS["vllm.utils.multi_stream_utils"] = [_multi_stream_utils]
HOOKS["vllm.model_executor.kernels.mhc"] = [_mhc_kernels]
HOOKS["vllm._aiter_ops"] = [_aiter_ops]
HOOKS.setdefault("vllm.platforms.rocm", []).append(_rocm_platform)
HOOKS["vllm.envs"] = [_envs]
for _target in CONFIG_DEFAULTS:
    HOOKS.setdefault(_target.split(":")[0], []).append(_config_defaults)
HOOKS.setdefault("vllm.config.parallel", []).append(_config_defaults)

def _indexer_graph_pad(module) -> None:
    """(0.26; kept on 0.30, a no-op where requests are padded too.) Under PIECEWISE graphs
    0.26's Model Runner V2 pads the token count to the graph
    size but not the request count (upstream pads requests too). The decode indexer then
    unpacks top-k rows for the real requests only (15) and stores them into the padded
    token slice (16): shape error, engine dead (job 23666313). Store the real rows and
    mark the pad tokens' rows invalid (-1). Must run before _indexer_op registers it."""
    _source_patch(
        module, "rocm_aiter_sparse_attn_indexer",
        "            topk_indices_buffer[:num_decode_tokens, : topk_indices.shape[-1]] = (\n"
        "                topk_indices\n"
        "            )\n",
        "            topk_indices_buffer[: topk_indices.shape[0], : topk_indices.shape[-1]] = (\n"
        "                topk_indices\n"
        "            )\n"
        "            topk_indices_buffer[topk_indices.shape[0] : num_decode_tokens] = -1\n",
    )


def _indexer_op(module) -> None:
    """Register the ROCm sparse indexer op without aiter, as upstream does on gfx950:
    every step inside it has a non-aiter path (Triton cache insert and gather, compiled
    top-k, torch/Triton MQA logits); V4's INDEXER_GATE finding."""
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


def _chunked_mqa_logits(module) -> None:
    """The indexer's torch MQA-logits fallback materialises a dense fp32 [heads, rows, kv]
    score in one go (4 GiB for an 8k-row prefill chunk at 12k context: OOM next to the
    KV cache). Rows are independent: compute them in chunks of ~512 MiB of scores, the
    same arithmetic per row (V4 plugin, job 23494641)."""
    import torch

    stock = module.fp8_mqa_logits_torch

    def fp8_mqa_logits_torch(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
        m, h, n = q.shape[0], q.shape[1], kv[0].shape[0]
        rows = max(1, (512 << 20) // max(1, h * n * 4))
        if rows >= m:
            return stock(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)
        out = torch.empty(m, n, dtype=torch.float32, device=q.device)
        for start in range(0, m, rows):
            end = min(m, start + rows)
            out[start:end] = stock(q[start:end], kv, weights[start:end],
                                   cu_seqlen_ks[start:end], cu_seqlen_ke[start:end])
        return out

    module.fp8_mqa_logits_torch = fp8_mqa_logits_torch


def _prefill_stages(module) -> None:
    """DSV41_SPARSE_PREFILL=1: launch the ROCm sparse-attention prefill kernel with
    num_stages=1. Its wrapper leaves Triton's default (2), and software-pipelining the
    gathered KV rows makes it 2.2x slower on gfx90a: 5.98 -> 2.73 ms for a 2048-query chunk
    at 4k context, 5.99 -> 2.87 ms at 16k, same tile otherwise and the same output
    (test_sparse_prefill.py, job 23900392). It was ~29 % of prefill (job 23898197).
    Also 2 warps and AMD's 16-wide matrix instruction (matrix_instr_nonkdim=16,
    waves_per_eu=1): 2.90 -> 1.77 ms at 16k, 2.92 -> 1.79 at 30k, same output
    (launch-option sweep, job 23983859)."""
    import os

    if module._ON_GFX950 or os.environ.get("DSV41_SPARSE_PREFILL") != "1":
        return
    _source_patch(
        module, "_rocm_sparse_attn_prefill_ragged_triton",
        "        num_warps=num_warps,\n",
        "        num_warps=2,\n        num_stages=1,\n        matrix_instr_nonkdim=16,\n"
        "        waves_per_eu=1,\n",
    )


def _prefill_logits_triton(module) -> None:
    """DSV41_PREFILL_LOGITS=1: the indexer's prefill logits (fp8_mqa_logits_torch, the
    no-aiter fallback of rocm_fp8_mqa_logits) in one Triton kernel (mqa_logits.py) instead
    of torch einsum + elementwise passes + a reduction (~85 ms of each 2048-token prefill
    chunk at 16k context, job 23898197). Replaces the row-chunked version above."""
    import os

    if os.environ.get("DSV41_PREFILL_LOGITS") != "1":
        return
    from .mqa_logits import fp8_mqa_logits_triton

    module.fp8_mqa_logits_torch = fp8_mqa_logits_triton


# (max_num_seqs, num_speculative_tokens), set by the model's __init__ (model.py).
SERVING_LIMITS: tuple[int, int] | None = None


def _decode_rows_bound(module) -> None:
    """Upstream bounds the decode-logits workspace rows by max_num_seqs through
    get_current_vllm_config(), which under 0.26 (0.30: unchecked) does not return the serving
    config in the
    profiling forward: the bound falls back to max_num_batched_tokens and gfx90a's
    [heads, rows, max_model_len] fp32 reservation becomes 32 GiB (8192 rows, 32k context)
    instead of 128 MiB. Use the limits captured when the model was built."""
    import os

    stock = module._max_decode_logits_rows
    # The [heads, rows, max_model_len] reservation is for aiter's stage-1 kernel only. With
    # _paged_logits_triton serving decode (no aiter), nothing reads it: the Triton kernel
    # allocates its own [rows, max_model_len] output. vLLM 0.30 keeps the reservation
    # resident from model build on: 6 GiB a GCD at --max-model-len 131072 (32 heads x 384
    # rows), so the KV pool fell to 2.26M tokens (job 24335644). Reserve nothing then.
    triton_logits = (os.environ.get("DSV41_TRITON_LOGITS") == "1"
                     and not (module._ON_GFX942 or module._ON_GFX950 or module._ON_RDNA))

    def _max_decode_logits_rows(num_batched_tokens: int) -> int:
        if triton_logits:
            from vllm._aiter_ops import rocm_aiter_ops

            if not rocm_aiter_ops.is_enabled():
                return 0
        if SERVING_LIMITS is None:
            return stock(num_batched_tokens)
        max_num_seqs, num_spec = SERVING_LIMITS
        return min(num_batched_tokens, max_num_seqs * (1 + num_spec))

    module._max_decode_logits_rows = _max_decode_logits_rows


def _decode_inv_rope(module) -> None:
    """rocm_sparse_attn_decode reports every row as inverse-RoPE'd when given
    inv_rope_positions (it returns output.shape[0]), but only the gfx942/gfx950 split-K
    reduce applies it: the fallback kernel for other GPUs returns before that. On gfx90a
    the caller (DeepseekV41 ROCm attention) then skips its standalone inverse RoPE for the
    decode rows, so every decode token reaches wo_a with a rotated RoPE tail: prefill is
    right, decode drifts (decode and prefill logprobs of the same tokens differed by up to
    23 nats, GSM8K 3 %, job 23641719). Withhold the positions there: the call then
    returns 0 and the caller's rocm_inverse_rope_rows_ covers the decode rows too."""
    if module._ON_GFX942 or module._ON_GFX950:
        return
    stock = module.rocm_sparse_attn_decode

    def rocm_sparse_attn_decode(*args, **kwargs):
        kwargs.pop("inv_rope_positions", None)
        kwargs.pop("inv_rope_cos_sin_cache", None)
        assert kwargs.get("output_mxfp8") is None, "MXFP8 decode output needs gfx950"
        return stock(*args, **kwargs)

    module.rocm_sparse_attn_decode = rocm_sparse_attn_decode


SPARSE_SPLIT_MAX_QUERIES = 16


def _sparse_split(module) -> None:
    """DSV41_SPARSE_SPLIT=1 (or =N): decode sparse attention with the split-K kernels
    (partial + reduce) for batches of at most 16 (or N) queries. Off gfx942/950 upstream takes a one-pass
    fallback with one workgroup per query and head block, which leaves most of a GCD idle
    at low concurrency (V4: 409 -> 61 us per ratio-4 layer at 1 query, 1.3x slower from 64,
    and +3 ms TPOT at 16-32 users in serving with a cutoff of 32;
    ../dsv4_flash_debug/plugin/lumi_dsv4_debug/sparse_split.py). Taken as gfx942: the
    generic partial kernel and the CU-count split heuristic; gfx950 would select its own
    kernels, adaptive splits and MXFP8 epilogue. Inverse RoPE is unaffected: _decode_inv_rope
    withholds its positions, so the split reduce does not apply it either."""
    import os

    mode = os.environ.get("DSV41_SPARSE_SPLIT", "0")
    if module._ON_GFX942 or module._ON_GFX950 or mode == "0":
        return
    # 1 = the default cutoff; a larger integer sets it (V4.1 has 38 top-k layers, V4 21)
    cutoff = SPARSE_SPLIT_MAX_QUERIES if mode == "1" else int(mode)
    stock = module._rocm_sparse_attn_decode_ragged_triton

    def split_decode(*args, **kwargs):
        q = args[0] if args else kwargs["q"]
        if q.shape[0] > cutoff:
            return stock(*args, **kwargs)
        module._ON_GFX942 = True
        try:
            return stock(*args, **kwargs)
        finally:
            module._ON_GFX942 = False

    module._rocm_sparse_attn_decode_ragged_triton = split_decode


def _sparse_decode(module) -> None:
    """DSV41_SPARSE_DECODE=1: decode sparse attention with lumi_dsv41/sparse_decode.py on
    gfx90a, at every batch size (2.1-14x the one-pass fallback, 1.6-6x upstream's split-K
    path at 1-128 queries; job 23707915). Supersedes DSV41_SPARSE_SPLIT. Calls the stock
    function for what it does not cover: FNUZ caches, MXFP8 output, fused inverse RoPE
    (withheld on gfx90a by _decode_inv_rope anyway), more than 16 heads, other dims."""
    import os

    if module._ON_GFX942 or module._ON_GFX950 or os.environ.get("DSV41_SPARSE_DECODE") != "1":
        return
    from .sparse_decode import sparse_decode

    stock = module._rocm_sparse_attn_decode_ragged_triton
    names = ("q", "main_cache", "main_indices", "main_indptr", "scale", "attn_sink",
             "nope_head_dim", "rope_head_dim", "extra_cache", "extra_indices", "extra_indptr",
             "out")

    def decode(*args, **kwargs):
        a = dict(zip(names, args))
        a.update(kwargs)
        q, out = a["q"], a.get("out")
        if (module.current_platform.is_fp8_fnuz() or a.get("out_mxfp8") is not None
                or a.get("inv_rope_positions") is not None or a.get("extra_cache_nan_free")
                or a["nope_head_dim"] != 448 or a["rope_head_dim"] != 64 or q.shape[1] > 16
                or q.stride(-1) != 1 or (out is not None and out.stride(-1) != 1)):
            return stock(*args, **kwargs)
        ei, ep = a.get("extra_indices"), a.get("extra_indptr")
        return sparse_decode(
            q, a["main_cache"], module._as_int32_contiguous_1d(a["main_indices"]),
            module._as_int32_contiguous_1d(a["main_indptr"]), a["scale"], a["attn_sink"],
            extra_cache=a.get("extra_cache"),
            extra_indices=None if ei is None else module._as_int32_contiguous_1d(ei),
            extra_indptr=None if ep is None else module._as_int32_contiguous_1d(ep),
            out=out,
        )

    module._rocm_sparse_attn_decode_ragged_triton = decode


def _paged_logits_unshuffle(module) -> None:
    """V4.1's indexer K writer (indexer_k_store.py) stores values on ROCm in the 16x16-tiled
    ("SHUFFLE") layout, which prefill's gather and aiter's Preshuffle decode kernel read.
    Without aiter, decode falls back to fp8_paged_mqa_logits_torch, which reads the values
    row-major: permuted key bytes, wrong top-k once a context has more compressed
    positions than index_topk (decode diverged from prefill from ~3k tokens on, job
    23643490). Un-tile each gathered page: within a block, byte b of position p is at
    [p // 16, b // 16, p % 16, b % 16]. Scales (fp32, one per position) are not tiled."""
    import torch
    import torch.nn.functional as F

    stock = module.fp8_paged_mqa_logits_torch
    fp8 = module.FP8_DTYPE
    tile = 16

    def fp8_paged_mqa_logits_torch(q, kv_cache, weights, context_lens, block_tables,
                                   max_model_len):
        batch, next_n, _, dim = q.shape
        block = kv_cache.shape[1]
        if next_n != 1 or block <= 1:  # untiled caches (the writer tiles iff block > 1)
            return stock(q, kv_cache, weights, context_lens, block_tables, max_model_len)
        assert block % tile == 0 and dim % tile == 0
        logits = torch.full((batch, max_model_len), float("-inf"), device=q.device,
                            dtype=torch.float32)
        lens = context_lens.reshape(batch, -1)[:, -1].tolist()
        flat = kv_cache.view(kv_cache.shape[0], -1)
        for i, seq_len in enumerate(lens):
            pages = -(-seq_len // block)
            cache = flat[block_tables[i, :pages].long()]
            values = (cache[:, : block * dim]
                      .view(pages, block // tile, dim // tile, tile, tile)
                      .permute(0, 1, 3, 2, 4).reshape(pages * block, dim))
            scales = cache[:, block * dim:].contiguous().view(torch.float32).reshape(-1)
            score = F.relu(F.linear(values.view(fp8).float(), q[i, 0].float()))
            score = (score * weights[i][None, :]).sum(dim=1) * scales
            logits[i, :seq_len] = score[:seq_len]
        return logits

    module.fp8_paged_mqa_logits_torch = fp8_paged_mqa_logits_torch


def _paged_logits_triton(module) -> None:
    """Decode logits off gfx942/950 without aiter: one batched Triton launch with no host
    sync (paged_logits.py) instead of the per-sequence torch loop above, so the indexer can
    sit inside a CUDA graph and does not grow with the batch. On with DSV41_TRITON_LOGITS=1
    (run_v4_serve.sh TRITON_LOGITS=1); DSV41_LOGITS_CHECK=N compares the first N calls with
    the torch loop."""
    import os

    if module._ON_GFX942 or module._ON_GFX950 or os.environ.get("DSV41_TRITON_LOGITS") != "1":
        return
    import torch

    from vllm.logger import init_logger

    from .paged_logits import fp8_paged_mqa_logits_triton

    log = init_logger("vllm.lumi_dsv41.paged_logits")
    stock = module.rocm_fp8_paged_mqa_logits
    checks = {"left": int(os.environ.get("DSV41_LOGITS_CHECK", "0")), "logged": False}

    def rocm_fp8_paged_mqa_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                                  schedule_metadata, max_model_len, **kw):
        from vllm._aiter_ops import rocm_aiter_ops

        if rocm_aiter_ops.is_enabled() or q_fp8.shape[1] != 1:
            return stock(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                         schedule_metadata, max_model_len, **kw)
        # The writer tiles iff block_size > 1 (indexer_k_store.py).
        shuffle = kv_cache_fp8.shape[1] > 1
        if not checks["logged"]:
            checks["logged"] = True
            log.info("Triton decode logits: q %s, kv %s, shuffle=%s, max_model_len %d",
                     tuple(q_fp8.shape), tuple(kv_cache_fp8.shape), shuffle, max_model_len)
        out = fp8_paged_mqa_logits_triton(q_fp8, kv_cache_fp8, weights, context_lens,
                                          block_tables, max_model_len, shuffle)
        if checks["left"] > 0:
            checks["left"] -= 1
            want = module.fp8_paged_mqa_logits_torch(q_fp8, kv_cache_fp8, weights,
                                                     context_lens, block_tables, max_model_len)
            fin = torch.isfinite(want)
            err = (out[fin] - want[fin]).abs().max().item() if fin.any() else 0.0
            log.info("Triton decode logits check: lens %s, -inf mask %s, max abs err %.3g",
                     context_lens.reshape(-1).tolist()[:8],
                     "same" if torch.equal(torch.isinf(out), torch.isinf(want)) else "DIFF", err)
        return out

    module.rocm_fp8_paged_mqa_logits = rocm_fp8_paged_mqa_logits


def _indexer_gate(module) -> None:
    """Upstream's SparseAttnIndexer.forward_hip runs the op only with aiter or on gfx950
    and raises otherwise; on gfx90a make the identical call (op registered above)."""
    import torch

    cls = module.SparseAttnIndexer
    stock = cls.forward_hip

    def forward_hip(self, hidden_states, q_quant, k, weights):
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.platforms.rocm import on_gfx950

        if rocm_aiter_ops.is_enabled() or on_gfx950():
            return stock(self, hidden_states, q_quant, k, weights)
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor)
        import vllm.v1.attention.ops.rocm_aiter_mla_sparse  # noqa: F401 - registers the op

        return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
            hidden_states,
            module._encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_quant,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            skip_k_cache_insert=self.skip_k_cache_insert,
            compress_ratio=self.compress_ratio,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
            use_pcp=self.use_pcp,
            pcp_shard_decode_requests=self.pcp_shard_decode_requests,
            cache_layout=self.cache_layout,
            dcp_rank=self.dcp_rank,
            dcp_world_size=self.dcp_world_size,
            cp_interleave=self._parallel_config.cp_kv_cache_interleave_size,
        )

    cls.forward_hip = forward_hip


def _v41_attention(module) -> None:
    """V4.1's query skips V4's per-head norm. 0.26's fused kernel always applied it; 0.30's
    takes apply_q_norm and kv_mxfp8 (11 arguments) but not upstream's apply_q_rope and
    is_q_interleaved (13). Route the call to ops.py (KV side on the container's kernel;
    query in one Triton launch)."""
    from . import ops

    _source_patch(
        module, "DeepseekV4Attention._fused_qnorm_rope_kv_insert",
        "torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(",
        "_lumi_qnorm_rope_kv_rope_quant_insert(",
        extra_globals={"_lumi_qnorm_rope_kv_rope_quant_insert": ops.qnorm_rope_kv_rope_quant_insert},
    )


def _v41_dspark(module) -> None:
    """The DSpark drafter writes its context KV through the same fused op with upstream's
    13 arguments; 0.26's took 9 (job 23861880), 0.30's takes 11. Route it to ops.py as the
    attention."""
    from . import ops

    _source_patch(
        module, "_insert_context_kv",
        "torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(",
        "_lumi_qnorm_rope_kv_rope_quant_insert(",
        extra_globals={"_lumi_qnorm_rope_kv_rope_quant_insert": ops.qnorm_rope_kv_rope_quant_insert},
    )


# Functions run on vendored (upstream) modules right after they execute.
def _debug_engram(module) -> None:
    """DSV41_DEBUG_ENGRAM=1: log the first real and the first skipped n-gram hash, and the
    lookback ids of the first decode-only batch, to check Engram sees real hashes."""
    import os

    if os.environ.get("DSV41_DEBUG_ENGRAM") != "1":
        return
    from vllm.logger import init_logger

    log = init_logger("vllm.lumi_dsv41.engram")
    cls = module.NgramHashState
    ensure, call = cls.ensure_cache, cls.forward
    seen = set()

    def ensure_cache(self):
        ok = ensure(self)
        if ok not in seen:
            seen.add(ok)
            log.info("DSV41_DEBUG_ENGRAM: ensure_cache=%s (cache numel %d)", ok,
                     self.swa_cache_module.kv_cache.numel())
        return ok

    def forward(self, input_ids, positions, query_start_loc, *args):
        out = call(self, input_ids, positions, query_start_loc, *args)
        n = query_start_loc.numel() - 1
        if "decode" not in seen and n > 0 and input_ids.numel() == n:
            seen.add("decode")
            lookback = args[1]
            log.info("DSV41_DEBUG_ENGRAM: decode ids %s positions %s lookback %s hashes %s",
                     input_ids[:2].tolist(), positions[:2].tolist(),
                     lookback[:2].tolist(), out[:2].flatten()[:8].tolist())
        return out

    cls.ensure_cache, cls.forward = ensure_cache, forward


def _empty_prefill_chunks(module) -> None:
    """Async scheduling with --max-num-batched-tokens 2048 (jobs 23836592/3) crashed in
    V4.1's ROCm _forward_prefill: a chunk of 22 prefills whose CPU query and sequence
    lengths were all 0 gives chunk_M = 0, and view(22, 0, -1) fails. A request with no
    query tokens writes no output rows, so its chunk can be skipped. Logs the first such
    batches (num_decodes, lengths) to find where the empty entries come from."""
    cls = module.DeepseekSparseSWAMetadata
    stock = cls.get_prefill_chunk_plan
    seen = [0]

    def get_prefill_chunk_plan(self, *args, **kwargs):
        plan = stock(self, *args, **kwargs)
        kept = [c for c in plan if c[3] > 0]
        if len(kept) != len(plan) and seen[0] < 5:
            seen[0] += 1
            print(f"[DSV41_EMPTY_PREFILL] skipped {len(plan) - len(kept)} of {len(plan)} chunks; "
                  f"num_decodes={self.num_decodes} num_prefills={self.num_prefills} "
                  f"num_prefill_tokens={self.num_prefill_tokens} "
                  f"query_lens={self.prefill_query_lens_cpu.tolist()} "
                  f"seq_lens={self.prefill_seq_lens_cpu.tolist()} plan={plan}", flush=True)
        return kept

    cls.get_prefill_chunk_plan = get_prefill_chunk_plan


def _engram_config_030(module) -> None:
    """The vendored EngramConfig (upstream 2026-11) where vLLM 0.30's engine expects its own
    (2026-09). 0.30's own class does not fit V4.1's code (it requires CUDA in
    verify_model_config and lacks use_thp / resolve_dp_shared_memory), so vendored config
    stays and gets the two methods 0.30's VllmConfig calls on it (_resolve_and_verify_
    engram_config and compute_hash): tiny-model job 24311585 died in the engine-core
    handshake on verify_load_config. Both are 0.30's definitions."""
    cls = module.EngramConfig

    def verify_load_config(self, load_config) -> None:
        """Shared tables require a loader that invokes parameter weight callbacks."""
        if self.dp_shared_memory and load_config.load_format not in ("auto", "safetensors", "pt"):
            raise ValueError("dp_shared_memory requires load_format 'auto', 'safetensors' or "
                             f"'pt'; got {load_config.load_format!r}.")

    def compute_hash(self) -> str:
        from vllm.config.utils import get_hash_factors, hash_factors

        return hash_factors(get_hash_factors(self, set()))

    for f in (verify_load_config, compute_hash):
        if not hasattr(cls, f.__name__):
            setattr(cls, f.__name__, f)


VENDORED_HOOKS = {
    "vllm.config.engram": [_engram_config_030],
    "vllm.v1.attention.backends.mla.sparse_swa": [_empty_prefill_chunks],
    "vllm.models.deepseek_v41.common.engram": [_debug_engram],
    "vllm.model_executor.layers.mhc": [_mhc_no_tilelang, _mhc_triton],
    "vllm.v1.attention.ops.rocm_aiter_mla_sparse": [
        _indexer_graph_pad, _indexer_op, _chunked_mqa_logits, _prefill_logits_triton,
        _decode_rows_bound, _decode_inv_rope,
        _paged_logits_unshuffle, _paged_logits_triton, _sparse_split, _sparse_decode,
        _prefill_stages],
    "vllm.model_executor.layers.sparse_attn_indexer": [_indexer_gate],
    "vllm.models.deepseek_v41.attention": [_v41_attention],
    "vllm.models.deepseek_v41.amd.dspark": [_v41_dspark],
}
