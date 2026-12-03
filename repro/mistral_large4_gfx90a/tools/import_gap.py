"""Import gap of upstream vLLM (main) modules against vLLM v0.26.0, from two source trees.
usage: python import_gap.py <main tree> <v0.26 tree> <entry module> [...]"""
import ast, pathlib, re, sys
NEW, OLD = map(pathlib.Path, sys.argv[1:3])
SKIP = ("specialized_decode", ".nvidia")
def resolve(root, mod):
    p = root / mod.replace(".", "/")
    for c in (p.with_suffix(".py"), p / "__init__.py"):
        if c.is_file():
            return c, c.read_text()
    return None, None
def defined(src, name):
    n = re.escape(name)
    return re.search(rf"^\s*(async\s+)?(def|class)\s+{n}\b|^\s*{n}\s*[:=]|\bimport\b.*\b{n}\b|^\s+{n}\s*,?\s*(#.*)?$|\bas\s+{n}\b", src, re.M) is not None
seen, mods, syms = set(), {}, {}
todo = list(sys.argv[3:])
while todo:
    mod = todo.pop()
    if mod in seen or any(s in mod for s in SKIP):
        continue
    seen.add(mod)
    path, src = resolve(NEW, mod)
    if src is None:
        continue
    is_pkg = path.name == "__init__.py"
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            parts = mod.split(".")
            base = parts if is_pkg else parts[:-1]
            base = base[: len(base) - (node.level - 1)]
            target = ".".join(base + ([node.module] if node.module else []))
        elif node.module and node.module.startswith("vllm"):
            target = node.module
        else:
            continue
        if any(s in target for s in SKIP):
            continue
        _, old = resolve(OLD, target)
        if old is None:
            mods.setdefault(target, set()).add(mod)
            todo.append(target)
            for a in node.names:
                todo.append(f"{target}.{a.name}")
            continue
        for a in node.names:
            sub = f"{target}.{a.name}"
            if resolve(NEW, sub)[1] is not None:
                if resolve(OLD, sub)[1] is None:
                    mods.setdefault(sub, set()).add(mod)
                todo.append(sub)
                continue
            if not defined(old, a.name):
                syms.setdefault(f"{target}.{a.name}", set()).add(mod)
print("== modules absent in v0.26.0  [lines]  <- importers")
for t in sorted(mods):
    p, s = resolve(NEW, t)
    n = len(s.splitlines()) if s else 0
    print(f"  {t:72s} {n:5d}  <- {', '.join(sorted(m.rsplit('.',2)[-2]+'.'+m.rsplit('.',1)[-1] for m in mods[t]))}")
print("== symbols absent from an existing v0.26.0 module  <- importers")
for t in sorted(syms):
    print(f"  {t:72s} <- {', '.join(sorted(m.rsplit('.',2)[-2]+'.'+m.rsplit('.',1)[-1] for m in syms[t]))}")
print("== upstream modules walked:", len(seen))
