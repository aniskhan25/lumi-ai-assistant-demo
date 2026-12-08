"""Bring-up step 1: the plugin loads and the V4.1 model class imports on the container's vLLM.

    python check_import.py      # inside the container, plugin dir on PYTHONPATH
Prints the first failure with its traceback; exit code 0 when the class resolves. Also
checks that the registry resolves V4.1 and its DSpark drafter to the plugin, not to the
container's own (older) V4.1, and that the deepseek_v41 package is served from vendor/.
"""

import importlib
import pathlib
import sys
import traceback


def main() -> int:
    import lumi_dsv41
    from lumi_dsv41 import loader
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm import ModelRegistry

    assert lumi_dsv41.ARCH in ModelRegistry.get_supported_archs(), "plugin did not register"
    for arch, want in ((lumi_dsv41.ARCH, lumi_dsv41.MODEL),
                       (lumi_dsv41.DSPARK_ARCH, lumi_dsv41.DSPARK_MODEL)):
        got = ModelRegistry.models[arch]
        got = f"{got.module_name}:{got.class_name}"
        assert got == want, f"{arch} resolves to {got}, not the plugin's {want}"
        print(f"OK: {arch} -> {got}")
    module_name, cls_name = lumi_dsv41.MODEL.split(":")
    try:
        cls = getattr(importlib.import_module(module_name), cls_name)
    except Exception:
        traceback.print_exc()
        return 1
    print(f"OK: {cls.__module__}.{cls.__qualname__}")
    for name in ("vllm.models.deepseek_v41", "vllm.models.deepseek_v41.amd.model",
                 "vllm.models.deepseek_v41.amd.mhc", "vllm.transformers_utils.configs.deepseek_v41"):
        path = pathlib.Path(sys.modules[name].__file__ if name in sys.modules
                            else importlib.import_module(name).__file__).resolve()
        assert loader.VENDOR in path.parents or loader.OVERRIDES in path.parents, f"{name}: {path}"
    print("OK: deepseek_v41 served from vendor/")
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    print(f"OK: {DeepseekV41Config.model_type}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
