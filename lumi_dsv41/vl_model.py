"""DeepSeek-V4.1 with its vision tower (DSV41_VISION=1): upstream's AMD vision-language
wrapper around the plugin's language model.

- The wrapper (vendored amd/vl_model.py) builds its language model from the module name
  DeepseekV41LLMForCausalLM; that name is pointed at lumi_dsv41.model's class, so the
  language model keeps the plugin's adaptations (MXFP8 scale names, Engram defaults,
  mHC finalisation, the router GEMM).
- Dense MXFP8 scales load as `weight_scale_inv` (quant.py), as for the language model.
- Model Runner V2 state: the plugin's (Engram lookback window); upstream's is in nvidia/,
  which is not vendored. 0.30's DefaultModelState under it runs the encoder and merges
  the image embeddings.
- The ViT (vendored deepseek_v4/common/vision.py) runs on 0.30's encoder attention,
  which picks flash_attn on gfx90a (LAIF's build of 2.8.3).
"""

from vllm.models.deepseek_v41.amd import vl_model as upstream

from .model import DeepseekV41ForCausalLM as _LanguageModel
from .model import DeepseekV41ModelState

upstream.DeepseekV41LLMForCausalLM = _LanguageModel


class DeepseekV41VLForCausalLM(upstream.DeepseekV41ForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        expert_dtype = getattr(self.config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = upstream._make_deepseek_v4_vl_weights_mapper(
            expert_dtype, "weight_scale_inv"
        )

    @staticmethod
    def get_model_state_cls():
        return DeepseekV41ModelState
