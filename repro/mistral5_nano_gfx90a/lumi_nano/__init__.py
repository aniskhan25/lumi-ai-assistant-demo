"""vLLM 0.30 plugin: Mistral 5 Nano (the fork's Mistral Large 5 model code, language model
only by default; VLLM_NANO_VISION=1 adds the Pixtral vision encoder) on LUMI-G (MI250X,
gfx90a).

lumi_nano.pth (or PYTHONPATH + sitecustomize in development) installs the module loader
(loader.py) at interpreter start, so the vendored fork modules (vendor/) resolve in every
process. vLLM's `vllm.general_plugins` entry point then calls register(), which adds the
model registration and the gfx90a pieces.
"""

ARCH = "MistralLarge5ForCausalLM"
MODEL = "vllm.models.mistral.mistral_large5:MistralLarge5ForCausalLM"
MTP_ARCH = "MistralLarge5MTP"
MTP_MODEL = "vllm.models.mistral.mistral_large5:MistralLarge5MTP"
VL_ARCH = "MistralLarge5ForConditionalGeneration"  # VLLM_NANO_VISION=1: the Pixtral wrapper
VL_MODEL = "vllm.models.mistral.mistral_large5:MistralLarge5ForConditionalGeneration"


def _transformers_pixtral_compat() -> None:
    """vLLM 0.30's pixtral.py imports PixtralRotaryEmbedding and position_ids_in_meshgrid
    from transformers at module level; transformers 5.26 (LAIF 20261203) renamed the first
    and dropped the second, so the whole module fails to import. Both serve only its
    HF-format vision tower (PixtralHFVisionModel); Nano's Mistral-format checkpoint uses
    vLLM's own VisionTransformer. Placeholders that raise if the HF path is ever used."""
    import transformers.models.pixtral.modeling_pixtral as m

    def unsupported(*args, **kwargs):
        raise NotImplementedError("HF-format Pixtral vision tower: not available with "
                                  "transformers 5.26 (lumi_nano supports Mistral format)")

    for name in ("PixtralRotaryEmbedding", "position_ids_in_meshgrid"):
        if not hasattr(m, name):
            setattr(m, name, unsupported)


def register() -> None:
    from . import loader

    loader.install()

    from vllm import ModelRegistry

    _transformers_pixtral_compat()
    for arch, model in ((ARCH, MODEL), (MTP_ARCH, MTP_MODEL), (VL_ARCH, VL_MODEL)):
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(arch, model)

    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        import os

        from . import custom_ar, experts

        experts.install()  # pack_bitmatrix row blocks for the MoE routing
        if os.environ.get("VLLM_NANO_CUSTOM_AR", "1") == "1":
            custom_ar.install()  # vLLM's custom all-reduce, coherent on gfx90a
