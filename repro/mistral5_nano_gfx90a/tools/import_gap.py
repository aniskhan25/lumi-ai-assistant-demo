"""Which vllm imports of the fork's ML5 model code are missing from the container's vLLM.

Step 1 (anywhere, no vLLM needed): list the imports.
    python import_gap.py list <fork>/vllm/models/mistral/mistral_large5/nvidia > ml5_imports.json
Step 2 (in the container): check them.
    python import_gap.py check ml5_imports.json
"""
import ast
import importlib
import json
import pathlib
import sys

OWN = "vllm.models.mistral.mistral_large5"


def list_imports(root):
    need = {}
    for f in pathlib.Path(root).glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("vllm"):
                if not n.module.startswith(OWN):
                    need.setdefault(n.module, set()).update(a.name for a in n.names)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith("vllm"):
                        need.setdefault(a.name, set())
    json.dump({k: sorted(v) for k, v in sorted(need.items())}, sys.stdout, indent=0)


def check(path):
    for m, names in json.load(open(path)).items():
        try:
            mod = importlib.import_module(m)
        except Exception as e:
            print(f"MISSING-MODULE {m} ({type(e).__name__}: {str(e)[:80]})")
            continue
        missing = []
        for n in names:
            if not hasattr(mod, n):
                try:
                    importlib.import_module(f"{m}.{n}")
                except Exception:
                    missing.append(n)
        if missing:
            print(f"missing-attrs {m}: {missing}")


if __name__ == "__main__":
    {"list": list_imports, "check": check}[sys.argv[1]](sys.argv[2])
