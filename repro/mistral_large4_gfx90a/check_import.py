"""Bring-up step 1: the plugin loads, the Mistral Large 4 model imports on vLLM 0.26 and
the checkpoint's params.json adapts to its config.

    python check_import.py [<checkpoint dir with params.json>]
Prints the first failure with its traceback; exit code 0 when everything resolves.
"""

import importlib
import json
import pathlib
import sys
import traceback


def main() -> int:
    import lumi_ml4
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm import ModelRegistry

    assert lumi_ml4.ARCH in ModelRegistry.get_supported_archs(), "plugin did not register"
    module_name, cls_name = lumi_ml4.MODEL.split(":")
    try:
        cls = getattr(importlib.import_module(module_name), cls_name)
        print(f"OK: {cls.__module__}.{cls.__qualname__}")
        from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as m

        print("OK: backend", m.ROCMAiterMLASparseBackend.get_impl_cls().__qualname__)
        if len(sys.argv) > 1:
            from vllm.transformers_utils.configs.mistral import adapt_config_dict

            params = json.loads((pathlib.Path(sys.argv[1]) / "params.json").read_text())
            cfg = adapt_config_dict(params, {})
            print("OK: config", cfg.architectures, cfg.model_type,
                  "layers", cfg.num_hidden_layers, "topk", cfg.index_topk,
                  "kv shared", sum(s != i for i, s in enumerate(cfg.kv_source_layers)),
                  "nope", sum(cfg.nope_layer_flags), "full indexers",
                  cfg.index_sharing.count("full"),
                  "quant", (cfg.quantization_config or {}).get("quant_method"))
            n = lumi_ml4._w4a16(cfg.quantization_config)
            print(f"OK: {n} MXFP4 configs made W4A16")
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
