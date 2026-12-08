"""Where a decode step's time goes, from one rank's torch profiler trace (PROFILE=1).

    python prof_summary.py TRACE.json[.gz] [STEPS]

Prints the GPU busy fraction of the traced span, kernel time by category, the top kernels,
and the host-side annotations and HIP API calls by count and time. STEPS (the number of
engine steps traced) turns totals into per-step milliseconds.
"""
import collections
import gzip
import json
import re
import sys

CATS = [  # first match wins
    ("all-reduce / comm", r"nccl|rccl|all_?reduce|allgather|reduce_scatter|cross_device"),
    ("MoE", r"moe|mxfp4|expert|router|topk_softmax|align"),
    ("attention / indexer", r"mla|sparse|indexer|attn|attention|topk|top_k|logits|paged|rope"),
    ("GEMM", r"gemm|cijk|matmul|_mm_|linear|wvsplit|skinny"),
    ("norm / elementwise", r"norm|elementwise|vectorized|silu|act_and_mul|copy|cat|fill|reduce"),
]


def category(name):
    low = name.lower()
    for cat, pat in CATS:
        if re.search(pat, low):
            return cat
    return "other"


def union(intervals):
    total, end = 0.0, -1e30
    for s, e in sorted(intervals):
        if e > end:
            total += e - max(s, end)
            end = e
    return total


def main():
    path = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        trace = json.load(f)
    events = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X"]
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu:
        print("no GPU events; categories:", collections.Counter(e.get("cat") for e in events))
        return
    t0 = min(e["ts"] for e in gpu)
    t1 = max(e["ts"] + e["dur"] for e in gpu)
    span = (t1 - t0) / 1e3
    busy = union([(e["ts"], e["ts"] + e["dur"]) for e in gpu]) / 1e3
    per = (lambda ms: f"{ms:9.1f} ms" + (f" {ms / steps:7.2f} ms/step" if steps else ""))
    print(f"GPU span {per(span)}, busy (union of kernels) {per(busy)} = {100 * busy / span:.0f} %")
    print(f"GPU events {len(gpu)}" + (f", {len(gpu) / steps:.0f} per step" if steps else ""))
    by_cat = collections.defaultdict(float)
    by_name = collections.defaultdict(lambda: [0, 0.0])
    for e in gpu:
        by_cat[category(e["name"])] += e["dur"] / 1e3
        by_name[e["name"]][0] += 1
        by_name[e["name"]][1] += e["dur"] / 1e3
    print("\nkernel time by category (sum, overlaps counted twice):")
    for cat, ms in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        print(f"  {cat:22s} {per(ms)}")
    print("\ntop kernels:")
    for name, (n, ms) in sorted(by_name.items(), key=lambda kv: -kv[1][1])[:20]:
        print(f"  {per(ms)} {n:7d}x  {name[:110]}")
    host = collections.defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.get("cat") in ("user_annotation", "cuda_runtime", "cuda_driver", "gpu_user_annotation"):
            host[(e["cat"], e["name"])][0] += 1
            host[(e["cat"], e["name"])][1] += e["dur"] / 1e3
    print("\nhost annotations and HIP calls:")
    for (cat, name), (n, ms) in sorted(host.items(), key=lambda kv: -kv[1][1])[:25]:
        print(f"  {per(ms)} {n:7d}x  {cat:20s} {name[:80]}")


if __name__ == "__main__":
    main()
