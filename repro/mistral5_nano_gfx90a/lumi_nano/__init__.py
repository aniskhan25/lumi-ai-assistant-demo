"""vLLM 0.30 plugin: Mistral 5 Nano (the fork's Mistral Large 5 model code, language model
only) on LUMI-G (MI250X, gfx90a).

lumi_nano.pth (or PYTHONPATH + sitecustomize in development) installs the module loader
(loader.py) at interpreter start, so the vendored fork modules (vendor/) resolve in every
process. vLLM's `vllm.general_plugins` entry point then calls register(), which adds the
model registration and the gfx90a pieces.
"""

ARCH = "MistralLarge5ForCausalLM"
MODEL = "vllm.models.mistral.mistral_large5:MistralLarge5ForCausalLM"
MTP_ARCH = "MistralLarge5MTP"
MTP_MODEL = "vllm.models.mistral.mistral_large5:MistralLarge5MTP"


def register() -> None:
    from . import loader

    loader.install()

    from vllm import ModelRegistry

    for arch, model in ((ARCH, MODEL), (MTP_ARCH, MTP_MODEL)):
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(arch, model)

    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        import os

        from . import custom_ar, experts

        experts.install()  # pack_bitmatrix row blocks for the MoE routing
        if os.environ.get("VLLM_NANO_CUSTOM_AR", "1") == "1":
            custom_ar.install()  # vLLM's custom all-reduce, coherent on gfx90a
