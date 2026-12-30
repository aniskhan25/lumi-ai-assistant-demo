"""Functions run on modules right after they execute (loader.py).

HOOKS: container (vLLM 0.30) modules. VENDORED_HOOKS: vendored fork modules.
Does not import vllm at module level.
"""

HOOKS: dict[str, list] = {}
VENDORED_HOOKS: dict[str, list] = {}
