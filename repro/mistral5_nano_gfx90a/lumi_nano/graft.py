"""Execute single upstream definitions inside the container's engine-side vLLM modules
(LAIF 20261203, vLLM 0.30; written for 0.30).

Engine modules (configs, distributed, platforms, KV-cache specs, the attention backend
base, the loader) stay the container's. Where upstream only added self-contained helpers, each
statement is taken from upstream's file (../vendor/graft, byte-for-byte upstream) and run
in the container's module, so it sees its globals. Names it refers to that the module lacks
are grafted first from the same file: its imports and helper definitions.

The loader applies these right after each module executes (post-import hook), so import
order does not matter. Does not import vllm.
"""

import ast
import builtins
import pathlib

GRAFT_ROOT = pathlib.Path(__file__).resolve().parent / "vendor" / "graft" / "vllm"

GRAFTS = {
    "vllm.distributed.parallel_state": ["get_dcp_world_size_and_rank"],
    "vllm.model_executor.layers.fused_moe.config": ["RoutedScaleMode"],
    "vllm.utils.deep_gemm": ["mqa_logits_use_mx_scales"],
    "vllm.v1.attention.ops.common": ["pack_ue8m0_x4"],
    "vllm.v1.kv_cache_interface": ["DS_MLA_STATE_CONTENT_BYTES"],
}

_trees: dict[pathlib.Path, ast.Module] = {}


def _tree(path: pathlib.Path) -> ast.Module:
    if path not in _trees:
        _trees[path] = ast.parse(path.read_text(), filename=str(path))
    return _trees[path]


def _provides(node: ast.stmt) -> set[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    return set()


def _graft_name(module, path, name, seen, required) -> None:
    if name in module.__dict__ or name in seen or hasattr(builtins, name):
        return
    seen.add(name)
    tree = _tree(path)
    nodes = [n for n in tree.body if name in _provides(n)]
    if not nodes:
        if required:
            raise LookupError(f"{name} is not defined at the top of {path}")
        return
    node = nodes[-1]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        aliases = [a for a in node.names if (a.asname or a.name).split(".")[0] == name]
        node = type(node)(**{**{f: getattr(node, f) for f in node._fields}, "names": aliases})
        ast.fix_missing_locations(ast.copy_location(node, nodes[-1]))
    else:
        for dep in {x.id for x in ast.walk(node) if isinstance(x, ast.Name)} - {name}:
            try:
                _graft_name(module, path, dep, seen, required=False)
            except Exception:  # noqa: BLE001 - a local that shadows a top-level name
                pass
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), module.__dict__)


def apply(module) -> None:
    names = GRAFTS.get(module.__name__)
    if not names:
        return
    path = GRAFT_ROOT.joinpath(*module.__name__.split(".")[1:]).with_suffix(".py")
    for name in names:
        _graft_name(module, path, name, set(), required=True)
