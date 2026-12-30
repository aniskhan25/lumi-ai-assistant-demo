"""Bring-up step 1: the plugin loads, the fork's Mistral Large 5 model imports on vLLM 0.30
and Nano's params.json adapts to a text-only, unquantized config.

    python check_import.py [<checkpoint dir with params.json>]
"""

import importlib
import json
import pathlib
import sys
import traceback


def main() -> int:
    import lumi_nano
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm import ModelRegistry

    assert lumi_nano.ARCH in ModelRegistry.get_supported_archs(), "plugin did not register"
    try:
        for target in (lumi_nano.MODEL, lumi_nano.MTP_MODEL):
            module_name, cls_name = target.split(":")
            cls = getattr(importlib.import_module(module_name), cls_name)
            print(f"OK: {cls.__module__}.{cls.__qualname__}")
        if len(sys.argv) > 1:
            from vllm.transformers_utils.configs.mistral import adapt_config_dict

            params = json.loads((pathlib.Path(sys.argv[1]) / "params.json").read_text())
            cfg = adapt_config_dict(params, {})
            print("OK: config", cfg.architectures, cfg.model_type,
                  "pattern", cfg.hybrid_layer_pattern, "experts", cfg.n_routed_experts,
                  "moe_inter", cfg.moe_intermediate_size,
                  "quant", getattr(cfg, "quantization_config", None),
                  "fp8 kv", getattr(cfg, "dsa_fp8_kv_cache", None))
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
