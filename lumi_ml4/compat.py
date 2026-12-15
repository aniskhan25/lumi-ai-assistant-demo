"""Mistral Large 4's upstream layers on vLLM 0.26's attention and KV-cache APIs.

- MistralMLA: 0.26's MLAAttention plus cross-layer KV sharing (upstream PR #64095).
  Both 0.26 runners already alias the KV cache of a layer that names a
  kv_sharing_target_layer_name (gpu_model_runner, gpu/attn_utils): the layer gets no
  spec of its own and is bound to its source's tensor. What 0.26's MLA layer lacks is
  the attribute and skipping the cache write: a sharing layer's latent inputs are zeros
  (upstream feeds it never-written buffers), and writing them would overwrite the
  source layer's rows at the same slots.
- indexer_cache_spec: the indexer K cache's spec, as DeepSeek-V3.2's on 0.26.
- LayerNorm: upstream's (a parameter dtype; compute in the wider of input and parameter
  dtypes). 0.26's always keeps fp32 parameters and computes in fp32.

Upstream-only MLAAttention arguments: index_group_builder (indexer-group bookkeeping for
HiSparse/DCP; every layer here reads the shared top-k buffer directly) is dropped;
non_causal_multi_token_decode and sliding_window are for DSpark draft layers (phase 3)
and refused if set.
"""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.utils import set_weight_attrs


class MistralMLA(MLAAttention):
    supports_pcp_dcp = False

    def __init__(self, *args, index_group_builder=None,
                 kv_sharing_target_layer_name: str | None = None,
                 non_causal_multi_token_decode: bool = False,
                 sliding_window: int | None = None, **kwargs):
        if non_causal_multi_token_decode or sliding_window is not None:
            raise NotImplementedError(
                "lumi_ml4: non-causal / sliding-window MLA (DSpark drafts) is not ported")
        super().__init__(*args, **kwargs)
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        if kv_sharing_target_layer_name is not None:
            # Instance attribute: both 0.26 write paths call impl.do_kv_cache_update.
            self.impl.do_kv_cache_update = _no_cache_write
        if not hasattr(self.impl, "record_logical_topk_ready"):
            self.impl.record_logical_topk_ready = _nothing


def _no_cache_write(*args, **kwargs) -> None:
    return None


def _nothing() -> None:
    return None


def indexer_cache_spec(self, vllm_config):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    return MLAAttentionSpec(
        block_size=self.cache_config.block_size,
        num_kv_heads=1,
        head_size=self.head_dim,
        dtype=self.dtype,
    )


class LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, elementwise_affine: bool = True,
                 bias: bool = True, dtype: torch.dtype | None = None):
        super().__init__()
        self.normalized_shape = (hidden_size,)
        self.eps = eps
        dtype = dtype or torch.get_default_dtype()
        self.weight = self.bias = None
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
            set_weight_attrs(self.weight, {"dummy_weight_value": 1.0})
            if bias:
                self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
                set_weight_attrs(self.bias, {"dummy_weight_value": 0.0})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype if self.weight is None else torch.promote_types(x.dtype,
                                                                        self.weight.dtype)
        return F.layer_norm(x.to(dtype), self.normalized_shape, self.weight, self.bias,
                            self.eps).type_as(x)


def install() -> None:
    """Nothing to register eagerly: the loader's hooks patch the modules as they load."""
