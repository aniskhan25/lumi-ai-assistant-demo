"""Static import audit: do the plugin's and the vendored upstream code's `vllm` imports
resolve against a container's vLLM, the way lumi_dsv41.loader serves modules?

    python import_audit.py <container's vllm package dir>   # a copy of /opt/venv/.../vllm

No vllm import, no GPU: run it on a copy of the container's tree, e.g. one streamed out
with `singularity exec $SIF tar -C /opt/venv/lib/python3.12/site-packages -cf - vllm`.
Every import statement counts, also those inside functions (marked "lazy"). A name counts
as present if the served module defines it at top level, if it is a submodule, if a
shadowed module's container copy has it (the loader's fallback, not for EXCLUSIVE
packages), or if graft.GRAFTS adds
it. Names in a module that hooks.py patches are marked "hooked": check by hand whether the
hook adds them. Run it against the old and the new container and diff the two reports.
"""

import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lumi_dsv41 import graft, hooks, loader  # noqa: E402 - none of them imports vllm

V4_PLUGIN = HERE.parent / "dsv4_flash_debug" / "plugin" / "lumi_dsv4_debug"
V4_USED = ["moe_small", "score_gemm", "bf16_linear", "router_guard", "custom_ar"]


def provides(body) -> set[str]:
    out = set()
    for node in body:
        if isinstance(node, (ast.If, ast.Try)):
            for part in (node.body, getattr(node, "orelse", []), getattr(node, "finalbody", []),
                         *[h.body for h in getattr(node, "handlers", [])]):
                out |= provides(part)
        else:
            out |= graft._provides(node)
    return out


class Tree:
    def __init__(self, root: pathlib.Path):
        self.root = root
        self._defs: dict[pathlib.Path, tuple[set[str], bool]] = {}

    def container(self, mod: str) -> pathlib.Path | None:
        rel = pathlib.Path(*mod.split(".")[1:])
        if not rel.parts:
            return self.root / "__init__.py"
        for p in (self.root / rel.with_suffix(".py"), self.root / rel / "__init__.py"):
            if p.exists():
                return p
        if (self.root / rel).is_dir():  # namespace package
            return self.root / rel
        return None

    def served(self, mod: str):
        """(kind, path, container path) as the loader resolves it."""
        if mod in loader.STUBS:
            return "stub", None, None
        rel = mod.split(".")[1:]
        exclusive = any(mod == p or mod.startswith(p + ".") for p in loader.EXCLUSIVE)
        for base in [] if not rel else (loader.OVERRIDES / "vllm", loader.VENDOR / "vllm"):
            for p in (base.joinpath(*rel, "__init__.py"), base.joinpath(*rel).with_suffix(".py")):
                if p.exists():
                    return "vendor", p, None if exclusive else self.container(mod)
        if exclusive:
            return None, None, None
        p = self.container(mod)
        return ("container", p, None) if p else (None, None, None)

    def defs(self, path: pathlib.Path) -> tuple[set[str], bool]:
        if path not in self._defs:
            if path.is_dir():
                self._defs[path] = (set(), False)
            else:
                body = ast.parse(path.read_text(), filename=str(path)).body
                names = provides(body)
                self._defs[path] = (names, "__getattr__" in names)
        return self._defs[path]


def module_name(path: pathlib.Path) -> tuple[str, bool]:
    for base, prefix in ((loader.OVERRIDES, ""), (loader.VENDOR, ""), (HERE, ""),
                         (V4_PLUGIN.parent, "")):
        try:
            rel = path.relative_to(base)
        except ValueError:
            continue
        parts = list(rel.with_suffix("").parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        return prefix + ".".join(parts), is_pkg
    raise ValueError(path)


def absolute(node: ast.ImportFrom, mod: str, is_pkg: bool) -> str:
    if not node.level:
        return node.module
    pkg = mod.split(".") if is_pkg else mod.split(".")[:-1]
    pkg = pkg[: len(pkg) - (node.level - 1)]
    return ".".join(pkg + ([node.module] if node.module else []))


def sources() -> list[pathlib.Path]:
    files = sorted((loader.VENDOR / "vllm").rglob("*.py"))
    files += sorted(loader.OVERRIDES.rglob("*.py"))
    files += sorted((HERE / "lumi_dsv41").glob("*.py"))
    files += [V4_PLUGIN / f"{m}.py" for m in V4_USED]
    return files


def main() -> int:
    tree = Tree(pathlib.Path(sys.argv[1]).resolve())
    issues: set[str] = set()
    for path in sources():
        mod, is_pkg = module_name(path)
        top = set(map(id, ast.parse(path.read_text()).body))
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                targets = [(a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                target = absolute(node, mod, is_pkg)
                targets = [(target, [a.name for a in node.names])]
            else:
                continue
            lazy = "" if id(node) in top else " lazy"
            where = f"{path.relative_to(HERE.parent.parent) if HERE.parent.parent in path.parents else path}:{node.lineno}"
            for target, names in targets:
                if not target.startswith("vllm.") and target != "vllm":
                    continue
                kind, served, old = tree.served(target)
                if kind is None:
                    issues.add(f"MISSING-MODULE {target}{lazy}  <- {where}")
                    continue

                if kind == "stub" or not names:
                    continue
                own, dynamic = tree.defs(served)
                fallback = tree.defs(old)[0] if old else set()
                for name in names:
                    if name == "*" or name in own or name in fallback or dynamic:
                        continue
                    if tree.served(f"{target}.{name}")[0] is not None:
                        continue
                    if name in graft.GRAFTS.get(target, ()):
                        continue
                    mark = " hooked" if target in hooks.HOOKS else ""
                    issues.add(f"MISSING-NAME {target}:{name}{lazy}{mark}  <- {where}")
    for line in sorted(issues):
        print(line)
    print(f"{len(issues)} issues", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
