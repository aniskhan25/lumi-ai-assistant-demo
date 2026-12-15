"""vLLM 0.30 plugin (LAIF 20261203): Mistral Large 4 (upstream AMD path, language model
only) on LUMI-G (MI250X, gfx90a).

lumi_ml4.pth (or PYTHONPATH + sitecustomize in development) installs the module loader
(loader.py) at interpreter start, so the vendored upstream modules (vendor/) resolve in
every process. vLLM's `vllm.general_plugins` entry point then calls register(), which
adds the model and config registrations and, on ROCm, the gfx90a pieces (compat.py,
sparse_mla.py).
"""

ARCH = "MistralLarge4ForCausalLM"
MODEL = "vllm.models.mistral.mistral_large4:MistralLarge4ForCausalLM"


def register() -> None:
    from . import loader

    loader.install()

    from vllm import ModelRegistry
    from vllm.model_executor.models import config as model_configs

    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, MODEL)
    model_configs.MODELS_CONFIG_MAP[ARCH] = _config_class(model_configs)

    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from . import compat, moe_small, sparse_mla

        compat.install()
        sparse_mla.install()
        moe_small.install()  # MoE routing blocks and expert GEMM tiles for ML4's shapes


def _w4a16(quant: dict) -> int:
    """Quark's MXFP4 experts are W4A4 (dynamic MXFP4 activations). No gfx90a MoE backend
    takes FP4 activations, so 0.26 would pick EMULATION; without input_tensors the scheme
    is w_mxfp4 (W4A16), which routes to --moe-backend triton_unfused, V4.1's path. Bf16
    activations lose nothing against AMD's W4A4. Returns how many configs changed."""
    changed = 0
    configs = [quant.get("global_quant_config") or {}]
    configs += list((quant.get("layer_quant_config") or {}).values())
    configs += list((quant.get("layer_type_quant_config") or {}).values())
    for cfg in configs:
        inp, w = cfg.get("input_tensors"), cfg.get("weight") or {}
        if inp and inp.get("dtype") == "fp4" and w.get("dtype") == "fp4":
            cfg["input_tensors"] = None
            changed += 1
    return changed


def _config_class(model_configs):
    base = model_configs.VerifyAndUpdateConfig

    class MistralLarge4ForCausalLMConfig(base):
        @staticmethod
        def verify_and_update_model_config(model_config) -> None:
            for hf in {id(c): c for c in (model_config.hf_config,
                                          model_config.hf_text_config)}.values():
                quant = getattr(hf, "quantization_config", None)
                if isinstance(quant, dict) and quant.get("quant_method") == "quark":
                    _w4a16(quant)

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            if vllm_config.parallel_config.pipeline_parallel_size != 1:
                raise NotImplementedError("Mistral Large 4: pipeline parallelism is not "
                                          "supported upstream (use TP + EP)")
            spec = vllm_config.speculative_config
            if spec is not None:
                raise NotImplementedError("Mistral Large 4 on gfx90a (lumi_ml4): "
                                          "speculative decoding (DSpark) is not ported")

    return MistralLarge4ForCausalLMConfig
