"""Nano's routed experts on gfx90a: MXFP4 weights through triton_kernels' matmul_ogs with
bf16 activations, the path ML4's experts take (vLLM's triton_unfused).

The fork builds them with a newer FusedMoEFactory (a clamped squared-ReLU activation
without a gate, `routed_scale_mode`, Blackwell/Hopper MXFP4 backends) that vLLM 0.30
lacks. NanoMxfp4Experts stands in for it inside the fork's MistralLatentMoE (install()
swaps the factory in the vendored moe.py):

    routing     the fork's sigmoid_bias_routing (sigmoid scores + score-space bias,
                top-k, renormalised, x routed_scale)
    GEMM 1      latent [T, 768] -> [T * top_k, 4096]   (w1, MXFP4, gathered by expert)
    activation  relu(bf16(16 tanh(x / 16)))^2           (the fork's clamped_relu2)
    GEMM 2      [T * top_k, 4096] -> [T, 768]           (w2, MXFP4, weighted, summed)

Tensor parallelism splits each expert's 4096 hidden units across ranks (w1 rows, w2
columns) and all-reduces the output, as vLLM's FusedMoE does with reduce_results.

Checkpoint tensors: experts.<e>.w1.weight [4096, 384] (two E2M1 values a byte, even
element in the low nibble), w1.weight_scale [4096, 24] (E8M0, per 32); w2.weight
[768, 2048], w2.weight_scale [768, 128].
"""

import os
from types import SimpleNamespace

import torch
from torch import nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase


class _SwizzleAfterLoading(QuantizeMethodBase):
    """vLLM's loader calls quant methods' process_weights_after_loading; this one turns
    the loaded MXFP4 tensors into triton_kernels' layout."""

    def create_weights(self, *args, **kwargs):
        raise NotImplementedError

    def apply(self, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        layer.prepare()


class NanoMxfp4Experts(nn.Module):
    def __init__(self, *, num_experts: int, top_k: int, hidden_size: int,
                 intermediate_size: int, clamp_scale: float, routing_function,
                 prefix: str = "") -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        assert intermediate_size % (64 * self.tp_size) == 0, (intermediate_size, self.tp_size)
        self.num_experts, self.top_k = num_experts, top_k
        self.hidden_size, self.clamp_scale = hidden_size, clamp_scale
        self.local_n = intermediate_size // self.tp_size
        self.routing_function = routing_function
        self.prefix = prefix
        E, N, K = num_experts, self.local_n, hidden_size
        u8 = dict(dtype=torch.uint8)
        self.w1_weight = nn.Parameter(torch.empty(E, N, K // 2, **u8), requires_grad=False)
        self.w1_weight_scale = nn.Parameter(torch.empty(E, N, K // 32, **u8), requires_grad=False)
        self.w2_weight = nn.Parameter(torch.empty(E, K, N // 2, **u8), requires_grad=False)
        self.w2_weight_scale = nn.Parameter(torch.empty(E, K, N // 32, **u8), requires_grad=False)
        self.quant_method = _SwizzleAfterLoading()
        # What MistralLarge5ForCausalLM._init_moe_metadata reads (no EPLB here).
        self.moe_config = SimpleNamespace(num_experts=E, num_local_experts=E)
        self.expert_map_manager = SimpleNamespace(num_redundant_experts=0)
        self._ready = False
        assert prefix not in _LAYERS, f"duplicate MoE layer name {prefix}"
        _LAYERS[prefix] = self
        _register_op()

    # -- loading ------------------------------------------------------------------
    def load_weights(self, weights):
        """Names as AutoWeightsLoader passes them below `...mlp.experts.`:
        `<e>.w1.weight`, `<e>.w1.weight_scale`, `<e>.w2.weight`, `<e>.w2.weight_scale`."""
        loaded = set()
        n0, n1 = self.tp_rank * self.local_n, (self.tp_rank + 1) * self.local_n
        for name, tensor in weights:
            e, which, leaf = name.split(".", 2)
            e = int(e)
            if which == "w1":  # rows are hidden units
                src, dst = tensor[n0:n1], (self.w1_weight if leaf == "weight" else self.w1_weight_scale)
            elif which == "w2":  # columns are hidden units: 2 a byte, 32 a scale
                div = 2 if leaf == "weight" else 32
                src = tensor[:, n0 // div:n1 // div]
                dst = self.w2_weight if leaf == "weight" else self.w2_weight_scale
            else:
                raise KeyError(f"{self.prefix}: unexpected expert tensor {name}")
            dst.data[e].copy_(src.view(torch.uint8))
            attr = {"w1": {"weight": "w1_weight", "weight_scale": "w1_weight_scale"},
                    "w2": {"weight": "w2_weight", "weight_scale": "w2_weight_scale"}}[which][leaf]
            loaded.add(attr)
        return loaded

    def prepare(self) -> None:
        """triton_kernels' layout and precision configs (vLLM's TRITON backends do the
        same in oracle/mxfp4.py; on gfx90a both layouts are strided)."""
        from triton_kernels.matmul_ogs import FlexCtx, PrecisionConfig

        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4

        w1, flex1, s1 = _swizzle_mxfp4(self.w1_weight.data, self.w1_weight_scale.data)
        w2, flex2, s2 = _swizzle_mxfp4(self.w2_weight.data, self.w2_weight_scale.data)
        self.w1, self.w2 = w1, w2
        self.pc1 = PrecisionConfig(weight_scale=s1, flex_ctx=FlexCtx(rhs_data=flex1))
        self.pc2 = PrecisionConfig(weight_scale=s2, flex_ctx=FlexCtx(rhs_data=flex2))
        del self.w1_weight, self.w2_weight, self.w1_weight_scale, self.w2_weight_scale
        self._ready = True

    # -- forward ------------------------------------------------------------------
    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        """Routing and both GEMMs run inside one opaque op (torch.compile cannot trace
        triton_kernels, as vLLM's FusedMoE hides them in moe_forward); the TP
        all-reduce stays outside, where vLLM's compiler sees it."""
        out = torch.ops.vllm.lumi_nano_moe(hidden_states, router_logits, self.prefix)
        if self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    def forward_impl(self, hidden_states: torch.Tensor,
                     router_logits: torch.Tensor) -> torch.Tensor:
        from triton_kernels.matmul_ogs import matmul_ogs

        from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import (
            make_routing_data,
        )

        T = hidden_states.shape[0]
        out = hidden_states.new_zeros(T, self.hidden_size)
        if T == 0:
            return out
        # CUDA-graph pad rows can hold NaN; NaN keys give a row duplicate expert ids, which
        # triton_kernels' bitmatrix routing collapses (V4.1's ROUTER_GUARD, ML4's
        # _router_guard). Out of place: the op declares no mutated inputs.
        router_logits = torch.nan_to_num(router_logits, nan=0.0)
        topk_weights, topk_ids = self.routing_function(
            hidden_states, router_logits, self.top_k, True)
        routing_data, gather, scatter = make_routing_data(topk_ids, topk_weights, self.num_experts)
        # matmul_ogs writes 3-D outputs [1, rows, cols] (as vLLM's fused OAI experts).
        h = hidden_states.new_empty(1, T * self.top_k, self.local_n)
        with _tiles(GATE_TILES, T, matmul_ogs):
            matmul_ogs(hidden_states, self.w1, None, routing_data, gather_indx=gather,
                       precision_config=self.pc1, y=h)
        h = clamped_relu2(h.view(T * self.top_k, self.local_n), self.clamp_scale)
        with _tiles(DOWN_TILES, T, matmul_ogs):
            matmul_ogs(h, self.w2, None, routing_data, scatter_indx=scatter,
                       precision_config=self.pc2, gammas=routing_data.gate_scal,
                       y=out.view(1, T, self.hidden_size))
        return out


# Expert GEMM launches by token count (tests/test_moe_matmul.py, job 24800090, TP=2 shapes):
# (max tokens, (block_m, block_n, block_k, num_warps, num_stages)). triton_kernels' AMD
# defaults (32x256x128) leave a decode batch on a few workgroups: at one token the down GEMM
# is 10 experts x 3 column tiles. Per call, default -> table, us: gate 55 -> 21 (1 token),
# 346 -> 278 (32), 518 -> 417 (64); down 136 -> 33, 431 -> 304, 620 -> 449.
# VLLM_NANO_MOE_TILES=0 keeps the defaults.
GATE_TILES = [(1, (16, 32, 128, 2, 2)), (512, (16, 128, 128, 4, 1)), (1 << 30, (32, 256, 128, 8, 1))]
DOWN_TILES = [(1, (16, 32, 128, 2, 2)), (512, (16, 128, 256, 8, 2)), (1 << 30, (32, 256, 128, 4, 2))]
_LAUNCH: dict = {}  # num_warps / num_stages for the current call, read by the AMD flags hook
_OPT_FLAGS = None


def _opt_flags(matmul_ogs):
    """triton_kernels' opt_flags module, with make_default_opt_flags_amd taking _LAUNCH."""
    global _OPT_FLAGS
    if _OPT_FLAGS is None:
        import dataclasses
        import importlib

        of = importlib.import_module(
            matmul_ogs.__module__.rsplit(".", 1)[0] + ".matmul_ogs_details.opt_flags")
        stock = of.make_default_opt_flags_amd

        def make_default_opt_flags_amd(*args, **kwargs):
            flags = stock(*args, **kwargs)
            return dataclasses.replace(flags, **_LAUNCH) if _LAUNCH else flags

        of.make_default_opt_flags_amd = make_default_opt_flags_amd
        _OPT_FLAGS = of
    return _OPT_FLAGS


class _tiles:
    def __init__(self, table, tokens, matmul_ogs):
        self.cfg = None
        if os.environ.get("VLLM_NANO_MOE_TILES", "1") == "1":
            self.cfg = next(c for m, c in table if tokens <= m)
            self.of = _opt_flags(matmul_ogs)

    def __enter__(self):
        if self.cfg is None:
            return
        bm, bn, bk, nw, ns = self.cfg
        self.saved = self.of._opt_flags_constraints
        self.of._opt_flags_constraints = {**self.saved, "block_m": bm, "block_n": bn, "block_k": bk}
        _LAUNCH.update(num_warps=nw, num_stages=ns)

    def __exit__(self, *exc):
        if self.cfg is None:
            return
        self.of._opt_flags_constraints = self.saved
        _LAUNCH.clear()


_LAYERS: dict[str, "NanoMxfp4Experts"] = {}


def _moe_op(hidden_states: torch.Tensor, router_logits: torch.Tensor,
            layer_name: str) -> torch.Tensor:
    return _LAYERS[layer_name].forward_impl(hidden_states, router_logits)


def _moe_op_fake(hidden_states: torch.Tensor, router_logits: torch.Tensor,
                 layer_name: str) -> torch.Tensor:
    return torch.empty_like(hidden_states)


def _register_op() -> None:
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import direct_register_custom_op

    try:
        torch.ops.vllm.lumi_nano_moe
        return
    except (AttributeError, RuntimeError):
        pass
    direct_register_custom_op(op_name="lumi_nano_moe", op_func=_moe_op, mutates_args=[],
                              fake_impl=_moe_op_fake,
                              dispatch_key=current_platform.dispatch_key)


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    """The fork's clamped_relu2: relu(bf16(scale * tanh(x / scale)))^2."""
    c = (scale * torch.tanh(x.float() / scale)).to(x.dtype)
    return torch.relu(c).square()


def nano_experts_factory(*, num_experts, top_k, hidden_size, intermediate_size,
                         custom_routing_function=None, activation_clamped_relu2_limit=None,
                         prefix="", **_ignored):
    """Signature-compatible with the fork's FusedMoEFactory call in MistralLatentMoE."""
    assert custom_routing_function is not None, "Nano routes with sigmoid_bias_routing"
    return NanoMxfp4Experts(num_experts=num_experts, top_k=top_k, hidden_size=hidden_size,
                            intermediate_size=intermediate_size,
                            clamp_scale=activation_clamped_relu2_limit,
                            routing_function=custom_routing_function, prefix=prefix)


def patch_moe_module(module) -> None:
    """VENDORED_HOOK for vllm.models.mistral.mistral_large5.nvidia.moe."""
    module.FusedMoEFactory = nano_experts_factory
    # 0.30's MoEActivation has no CLAMPED_RELU2_NO_MUL; MistralLatentMoE only passes
    # its .value to the factory, which ignores it.
    act = type("MoEActivationNano", (), {})
    act.CLAMPED_RELU2_NO_MUL = SimpleNamespace(value="clamped_relu2_no_mul")
    module.MoEActivation = act


PACK_BLOCK_M = 16


class _PackBitmatrix:
    """vLLM's make_routing_data launches `pack_bitmatrix` with BLOCK_SIZE_M = 512 whatever
    the token count, so a decode batch runs in one workgroup (120 us a MoE layer at one
    token, 3.3 ms of a 65 ms step: job 24796530). Row blocks of 16 give the same
    bitmatrix (lumi_ml4 / lumi_dsv41 moe_small)."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        import triton

        def launch(bitmatrix, topk_ids, n_rows, bm_cols, n_expts_act, BLOCK_SIZE_M, BLOCK_SIZE_K):
            return self.kernel[(triton.cdiv(n_rows, PACK_BLOCK_M),)](
                bitmatrix, topk_ids, n_rows, bm_cols, n_expts_act,
                BLOCK_SIZE_M=PACK_BLOCK_M, BLOCK_SIZE_K=BLOCK_SIZE_K)
        return launch


def install() -> None:
    """The MoE layers themselves come in through hooks.VENDORED_HOOKS (patch_moe_module)."""
    import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as m

    if not isinstance(m.pack_bitmatrix, _PackBitmatrix):
        m.pack_bitmatrix = _PackBitmatrix(m.pack_bitmatrix)
