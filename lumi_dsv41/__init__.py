"""vLLM plugin: DeepSeek-V4.1-Flash (upstream AMD path; the vision tower with DSV41_VISION=1)
on LUMI-G (MI250X, gfx90a), for LAIF 20261203's vLLM 0.30.

0.30 ships a DeepSeek-V4.1 of its own, upstream's of 2026-09-21; this plugin serves
upstream's of 2026-11-10 (vendor/, 65711a1) with the gfx90a fixes, and register()
overrides 0.30's registrations with it.

Installed with pip: lumi_dsv41.pth installs the module loader (loader.py) at interpreter
start, so the vendored V4.1 modules (vendor/) resolve in every process, and vLLM's
`vllm.general_plugins` entry point calls register(), which adds the model, config and
quantization registrations and the gfx90a kernels.
"""

ARCH = "DeepseekV41ForCausalLM"
MODEL = "lumi_dsv41.model:DeepseekV41ForCausalLM"
VL_MODEL = "lumi_dsv41.vl_model:DeepseekV41VLForCausalLM"
DSPARK_ARCH = "DSparkV41DraftModel"
DSPARK_MODEL = "lumi_dsv41.dspark:DSparkDeepseekV41ForCausalLM"


def vision() -> bool:
    """DSV41_VISION=1 serves the vision tower too (vl_model.py); otherwise the language
    model only, without the image routing bias."""
    import os

    return os.environ.get("DSV41_VISION", "0") == "1"


def register() -> None:
    from . import shims

    shims.install()

    import vllm.transformers_utils.configs as configs
    from vllm import ModelRegistry
    from vllm.model_executor.models import config as model_configs
    from vllm.transformers_utils import config as hf_configs

    # 0.30 registers the same names for its own (older) V4.1: always override them. The
    # config module path is 0.30's too; the loader serves the vendored file there.
    configs._CLASS_TO_MODULE["DeepseekV41Config"] = "vllm.transformers_utils.configs.deepseek_v41"
    hf_configs._CONFIG_REGISTRY["deepseek_v41"] = "DeepseekV41Config"
    ModelRegistry.register_model(ARCH, VL_MODEL if vision() else MODEL)
    # 0.30 names a V4.1 target's in-checkpoint DSpark drafter "DSparkV41DraftModel"
    # (config/speculative.py; V4's stays "DSparkDraftModel").
    ModelRegistry.register_model(DSPARK_ARCH, DSPARK_MODEL)
    model_configs.MODELS_CONFIG_MAP[ARCH] = _config_class(model_configs)
    from . import quant  # noqa: F401 - registers the deepseek_v41_fp8 method

    import os

    # 0.30 starts workers with OMP_NUM_THREADS = CPUs / workers (14 on LUMI-G)
    # and drops to 1 only after loading. 14 threads copying from the memory-mapped
    # checkpoint on Lustre defeat its read-ahead: weights 998 s against 179 s with 1, the
    # two 101 GB Engram shards 6 min each against 33 s. Set here, in the API process, the
    # engine core and workers inherit it; vLLM keeps an external value, and serving runs
    # on 1 thread either way. A value set outside is kept, with a warning.
    threads = os.environ.setdefault("OMP_NUM_THREADS", "1")
    if threads != "1":
        from vllm.logger import init_logger

        init_logger("vllm.lumi_dsv41").warning(
            "OMP_NUM_THREADS=%s: loading weights from Lustre is several times slower than "
            "with 1 (998 s against 179 s from /flash); unset it or set it to 1", threads)

    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from . import bf16_linear, custom_ar, moe_small, router_guard

        bf16_linear.install()  # block-FP8 linears as bf16 GEMMs (no FP8 units on gfx90a)
        custom_ar.install()  # vLLM's custom all-reduce, coherent on gfx90a
        moe_small.install()  # MoE routing blocks and expert GEMM tiles for V4.1's shapes
        router_guard.install()  # NaN pad rows under CUDA graphs must not reach the router


def _config_class(model_configs):
    base = model_configs.VerifyAndUpdateConfig

    class DeepseekV41ForCausalLMConfig(base):
        @staticmethod
        def verify_and_update_model_config(model_config) -> None:
            # Upstream routes "fp8" to deepseek_v41.quant_config for this model type;
            # 0.30 routes it to V4's, so V4.1's gets its own method name (quant.py).
            if not vision():
                for hf in (model_config.hf_config, model_config.hf_text_config):
                    # Language model only: no vision tower, so no image-sentinel routing.
                    hf.vision_n_layers = 0
            # 0.30 resolves the method from model_arch_config.quantization_config, a copy
            # taken before this hook runs (config/model.py _verify_quantization; as
            # 0.30's KimiK3ForConditionalGenerationConfig): rewrite it there too, or the
            # vendored base config is used and passes Mxfp4MoEMethod an activation_key
            # 0.30 lacks (tiny-model job 24310965).
            for cfg in (model_config.hf_config, model_config.hf_text_config,
                        getattr(model_config, "model_arch_config", None)):
                quant = getattr(cfg, "quantization_config", None)
                if isinstance(quant, dict) and quant.get("quant_method") == "fp8":
                    quant["quant_method"] = "deepseek_v41_fp8"

        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            attention = vllm_config.attention_config
            # Upstream resolves this in VllmConfig.__post_init__ (factor * max_model_len
            # sizes the sparse-MLA prefill workspace).
            if getattr(attention, "sparse_mla_prefill_workspace_factor", None) is None:
                factor = 5 if vllm_config.model_config.max_model_len <= 256 * 1024 else 2
                object.__setattr__(attention, "sparse_mla_prefill_workspace_factor", factor)
            spec = vllm_config.speculative_config
            if spec is not None and spec.method != "dspark":
                raise NotImplementedError(
                    f"DeepSeek-V4.1 (lumi_dsv41): speculative method {spec.method!r}; "
                    "only its DSpark drafter (method dspark) is ported")
            if vllm_config.cache_config.enable_prefix_caching:
                # Prefix caching without replay. V4.1's 43 sliding-window layers in 15 groups
                # of 32-token blocks make dense retention hash and queue every sliding-window
                # block, so a cached prefix is evicted after a few hundred thousand tokens of
                # other prefill. Keep sliding-window tails once per 4096 tokens and at each
                # prompt's end. 0.30's --prefix-cache-retention-interval defaults to 0
                # (semantic checkpoints only, not measured here); an explicit non-zero value wins.
                cache = vllm_config.cache_config
                if cache.prefix_cache_retention_interval == 0:
                    cache.prefix_cache_retention_interval = 4096
            # 0.30's runner warms up registered Triton kernels at start-up (upstream default
            # True); the vendored kernels register gfx950/SM100-only ones too, and the
            # validated configuration runs without warm-up.
            vllm_config.kernel_config.enable_jit_warmup = False
            if not vllm_config.use_v2_model_runner:
                # Engram reads each request's previous tokens from the model state,
                # which only Model Runner V2 calls.
                raise ValueError("DeepSeek-V4.1 needs Model Runner V2: VLLM_USE_V2_MODEL_RUNNER=1")

    return DeepseekV41ForCausalLMConfig
