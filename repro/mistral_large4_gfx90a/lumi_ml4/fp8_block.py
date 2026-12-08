"""Quark block-FP8 dense linears on gfx90a, as bf16 GEMMs.

Mistral Large 4's Quark checkpoint stores its dense linears (attention wq / wo, indexer
wq_b, shared experts, layer 0's MLP) as FP8 e4m3 with a float32 scale per 128x128 weight
block and dynamic FP8 activations per 128-column group. vLLM 0.30's QuarkW8A8Fp8PerBlock
runs that as FP8 GEMMs, and gfx90a has no FP8 units.

QuarkFp8BlockBf16 loads the FP8 weight and its block scales, dequantises once to bf16
(exact: e4m3 times a scale is rounded to bf16 only once), and at run time rounds the
activations through FP8 per 128-group, as the W8A8 path the checkpoint was calibrated
for does, before a bf16 GEMM. The same approach as lumi_dsv41's bf16_linear, where
leaving the activations in bf16 cost DeepSeek-V4.1 8 GSM8K points.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _fp8_round_block_kernel(x_ptr, out_ptr, stride_xm, stride_om, eps, K,
                            GROUP: tl.constexpr, BLOCK: tl.constexpr):
    """BLOCK // GROUP groups of one row per program: scale each group to the e4m3 range
    (scale = max(amax, eps) / 448, fp32), round to e4m3 precision in registers (3 mantissa
    bits, round-to-nearest-even; subnormal spacing 2^-9 below 2^-6), scale back, write bf16."""
    m = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < K
    x = tl.load(x_ptr + m * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    xg = tl.reshape(x, (BLOCK // GROUP, GROUP))
    s = tl.maximum(tl.max(tl.abs(xg), 1), eps) / 448.0
    v = tl.minimum(tl.maximum(xg / s[:, None], -448.0), 448.0)
    bits = v.to(tl.int32, bitcast=True)
    bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
    normal = bits.to(tl.float32, bitcast=True)
    sub = ((v * 512.0 + 12582912.0) - 12582912.0) / 512.0
    q = tl.where(tl.abs(v) < 0.015625, sub, normal)
    y = tl.reshape(q * s[:, None], (BLOCK,))
    tl.store(out_ptr + m * stride_om + offs, y.to(tl.bfloat16), mask=mask)


def fp8_round(x2d: torch.Tensor, group: int, eps: float = 1e-10) -> torch.Tensor:
    """x2d (M, K) -> bf16 rounded through FP8 e4m3 per `group` columns."""
    m, k = x2d.shape
    assert k % group == 0
    x2d = x2d.contiguous()
    out = torch.empty(m, k, dtype=torch.bfloat16, device=x2d.device)
    if m:
        blk = max(min(2048, triton.next_power_of_2(k)), group)
        _fp8_round_block_kernel[(m, triton.cdiv(k, blk))](
            x2d, out, x2d.stride(0), out.stride(0), eps, k, GROUP=group, BLOCK=blk,
            num_warps=4 if blk >= 512 else 1)
    return out


def fp8_round_ref(x2d: torch.Tensor, group: int, eps: float = 1e-10) -> torch.Tensor:
    m, k = x2d.shape
    xg = x2d.float().view(m, k // group, group)
    s = xg.abs().amax(-1, keepdim=True).clamp_min(eps) / 448.0
    q = (xg / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).view(m, k).to(torch.bfloat16)


def dequant(weight: torch.Tensor, scale: torch.Tensor, block: list[int]) -> torch.Tensor:
    n, k = weight.shape
    s = scale.float().repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)[:n, :k]
    return (weight.float() * s).to(torch.bfloat16)


def is_block_fp8(weight: dict | None, inputs: dict | None) -> bool:
    return (weight is not None and weight.get("dtype") == "fp8_e4m3"
            and not weight.get("is_dynamic") and weight.get("qscheme") == "per_block"
            and list(weight.get("block_size") or []) == [128, 128]
            and (inputs is None or (inputs.get("dtype") == "fp8_e4m3"
                                    and inputs.get("is_dynamic")
                                    and inputs.get("qscheme") == "per_group"
                                    and inputs.get("group_size") == 128)))


def scheme_class():
    from vllm.model_executor.layers.quantization.quark.schemes import QuarkScheme
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        create_fp8_scale_parameter, create_fp8_weight_parameter, validate_fp8_block_shape)
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    from vllm.model_executor.parameter import BlockQuantScaleParameter

    gemm = dispatch_unquantized_gemm()

    class QuarkFp8BlockBf16(QuarkScheme):
        block = [128, 128]

        def __init__(self, round_inputs: bool = True):
            self.round_inputs = round_inputs

        @classmethod
        def get_min_capability(cls) -> int:
            return 0

        def create_weights(self, layer, output_partition_sizes, input_size_per_partition,
                           params_dtype, weight_loader, input_size=None, output_size=None,
                           **kwargs):
            out = sum(output_partition_sizes)
            layer.logical_widths = output_partition_sizes
            layer.weight_block_size = self.block
            validate_fp8_block_shape(layer, input_size, output_size,
                                     input_size_per_partition, output_partition_sizes,
                                     self.block)
            layer.register_parameter("weight", create_fp8_weight_parameter(
                out, input_size_per_partition, weight_loader))
            layer.register_parameter("weight_scale", create_fp8_scale_parameter(
                BlockQuantScaleParameter, output_partition_sizes,
                input_size_per_partition, self.block, weight_loader))

        def process_weights_after_loading(self, layer):
            bf16 = dequant(layer.weight.data, layer.weight_scale.data, self.block)
            layer.weight = torch.nn.Parameter(bf16, requires_grad=False)
            del layer.weight_scale

        def apply_weights(self, layer, x, bias=None):
            x2d = x.reshape(-1, x.shape[-1])
            if self.round_inputs:
                x2d = fp8_round(x2d, self.block[1])
            y = gemm(layer, x2d, layer.weight, bias)
            return y.view(*x.shape[:-1], layer.weight.shape[0])

    return QuarkFp8BlockBf16


def install(quark_module) -> None:
    """Hook on vllm...quark.quark (vLLM 0.30): QuarkConfig picks a scheme class in
    _get_scheme_cls_from_config and builds it in init_scheme, which accepts only its own
    classes. Block-FP8 configs get QuarkFp8BlockBf16 (inputs rounded through FP8) or its
    weight-only variant; init_scheme builds those itself. No quant keys: the layers run
    bf16 GEMMs, so nothing downstream should fuse an FP8 activation quant into them."""
    cls = quark_module.QuarkConfig
    if getattr(cls, "_lumi_ml4_fp8_block", False):
        return
    base = scheme_class()
    weight_only = type("QuarkFp8BlockBf16WeightOnly", (base,),
                       {"__init__": lambda self: base.__init__(self, round_inputs=False)})
    stock_cls, stock_init = cls._get_scheme_cls_from_config, cls.init_scheme

    def _get_scheme_cls_from_config(self, config, *args, **kwargs):
        w, i = config.get("weight"), config.get("input_tensors")
        if not config.get("output_tensors") and not config.get("bias") and is_block_fp8(w, i):
            return None, None, (base if i is not None else weight_only)
        return stock_cls(self, config, *args, **kwargs)

    def init_scheme(self, scheme_cls, *args, **kwargs):
        if isinstance(scheme_cls, type) and issubclass(scheme_cls, base):
            return scheme_cls()
        return stock_init(self, scheme_cls, *args, **kwargs)

    cls._get_scheme_cls_from_config = _get_scheme_cls_from_config
    cls.init_scheme = init_scheme
    cls._lumi_ml4_fp8_block = True
