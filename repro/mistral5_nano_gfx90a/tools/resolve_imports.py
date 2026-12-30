"""Every `vllm.*` import in the vendored tree resolves to a vendored, overridden, stubbed
or 0.30 module, and every imported name to a definition there (static, no vllm import).

    python tools/resolve_imports.py <vLLM 0.30 source tree>
"""
import ast
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent / "lumi_nano"
OLD = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(HERE.parent))
from lumi_nano import graft, loader  # noqa: E402  (neither imports vllm)

ROOTS = [HERE / "overrides", HERE / "vendor", OLD]


def find(mod):
    rel = pathlib.Path(*mod.split("."))
    for root in ROOTS:
        for c in (root / rel.with_suffix(".py"), root / rel / "__init__.py"):
            if c.is_file():
                return c
    return None


def defines(path, name, mod):
    src = path.read_text()
    if re.search(rf"^\s*(async\s+)?(def|class)\s+{name}\b|^\s*{name}\s*[:=]|\bimport\b.*\b{name}\b"
                 rf"|^\s+{name}\s*,?\s*(#.*)?$|\bas\s+{name}\b|^from .* import \*", src, re.M):
        return True
    return name in graft.GRAFTS.get(mod, ()) or mod in loader.STUBS


bad = 0
for f in sorted((HERE / "vendor" / "vllm").rglob("*.py")) + sorted((HERE / "overrides").rglob("*.py")):
    if "graft" in f.parts:
        continue
    root = HERE / ("overrides" if "overrides" in f.parts else "vendor")
    mod = ".".join(f.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
    pkg = mod if f.name == "__init__.py" else mod.rpartition(".")[0]
    for node in ast.walk(ast.parse(f.read_text())):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            base = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
            target = ".".join(base + ([node.module] if node.module else []))
        elif node.module and node.module.startswith("vllm"):
            target = node.module
        else:
            continue
        if target in loader.STUBS or any(s in target for s in ("nvidia", "specialized_decode.")):
            continue
        path = find(target)
        if path is None:
            print(f"MODULE {target}  <- {mod}:{node.lineno}"); bad += 1
            continue
        for a in node.names:
            if find(f"{target}.{a.name}") or defines(path, a.name, target):
                continue
            print(f"NAME   {target}.{a.name}  <- {mod}:{node.lineno}"); bad += 1
print("unresolved:", bad)
