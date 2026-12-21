"""DeepSeek-V4.1's DSpark drafter (`mtp.{0,1,2}.*` in the target checkpoint) on vLLM 0.30.

0.30's Model Runner V2 has the DSpark speculator (v1/worker/gpu/spec_decode/dspark) and,
for `--speculative-config '{"method": "dspark"}'` with a V4.1 target, names the draft
architecture `DSparkV41DraftModel`; __init__.register maps that name here. The class is
upstream's AMD drafter with the target wrapper's adaptations (model.py):

- engine config fields the container's vLLM lacks get their defaults;
- dense MXFP8 linears load through vLLM's Fp8LinearMethod (quant.py), whose scale
  parameter is `weight_scale_inv`, not the `weight_scale` upstream picks for MXFP8;
- text only, also with the vision tower: the image routing bias (`gate.bias_vl`) is
  skipped at load, so image tokens route as text (upstream does not support the drafter
  with images); on page images 3.3-3.6 drafts a step are accepted, 3.6 on text;
- only the checkpoint shards that hold `mtp.*` are read (hooks._draft_shards);
- no confidence head (enable_confidence_head=False): the speculator then skips
  compute_confidence, i.e. no adaptive verification; not ported or measured here.
"""

from vllm.models.deepseek_v41.amd import dspark as upstream

from .model import _set_missing_defaults


class DSparkDeepseekV41ForCausalLM(upstream.DSparkDeepseekV4ForCausalLM):
    # Its weights are the `mtp.*` tensors of the target checkpoint: the loader reads only
    # the shards that hold them (hooks._draft_shards).
    checkpoint_prefixes = ("mtp.",)

    def __init__(self, *, vllm_config, prefix: str = ""):
        _set_missing_defaults(vllm_config)
        draft_hf = vllm_config.speculative_config.draft_model_config.hf_config
        draft_hf.enable_confidence_head = False
        draft_hf.vision_n_layers = 0  # language model only, as for the target
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.linear_scale_name = "weight_scale_inv"

    def load_weights(self, weights):
        # As the target (model.py): language model only, so the image-sentinel routing
        # bias has no parameter (KeyError model.layers.0.ffn.gate.bias_vl).
        return super().load_weights(
            (name, tensor) for name, tensor in weights if not name.endswith(".gate.bias_vl")
        )
