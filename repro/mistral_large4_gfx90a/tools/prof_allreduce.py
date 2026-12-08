"""All-reduce wait per position in the decode step, from one rank's trace (PROFILE=1).

    python prof_allreduce.py TRACE.json.gz

The all-reduce kernel's duration includes waiting for the slowest rank, so a long
all-reduce at a fixed position points at the work before it on another rank. Prints the
duration percentiles, the median per position (even: after the MoE, odd: after attention,
for ML4's two per layer) and the kernel that precedes each kind.
"""
import collections
import gzip
import json
import statistics as st
import sys

trace = json.load(gzip.open(sys.argv[1], "rt"))["traceEvents"]
steps = sorted((e["ts"], e["ts"] + e["dur"]) for e in trace
               if e.get("cat") == "gpu_user_annotation" and "execute_context" in e.get("name", ""))
kernels = sorted((e for e in trace if e.get("ph") == "X" and e.get("cat") == "kernel"),
                 key=lambda e: e["ts"])
durs = sorted(e["dur"] for e in kernels if "nccl" in e["name"])
q = lambda p: durs[int(p * (len(durs) - 1))]  # noqa: E731
print(f"{len(steps)} steps, {len(durs) / len(steps):.0f} all-reduces a step, "
      f"{sum(durs) / 1e3 / len(steps):.1f} ms a step; us p10 {q(.1):.0f} p50 {q(.5):.0f} p90 {q(.9):.0f}")
pos, prev = collections.defaultdict(list), collections.defaultdict(collections.Counter)
for s0, s1 in steps[2:-1]:
    ks = [e for e in kernels if s0 <= e["ts"] < s1]
    i = 0
    for j, e in enumerate(ks):
        if "nccl" in e["name"]:
            pos[i].append(e["dur"])
            if j:
                prev[i % 2][ks[j - 1]["name"][:60]] += 1
            i += 1
med = {i: st.median(v) for i, v in pos.items()}
for par, what in ((0, "even"), (1, "odd")):
    m = [v for i, v in med.items() if i % 2 == par]
    print(f"{what} positions: median {st.median(m):.0f} us, sum of medians {sum(m) / 1e3:.1f} ms; "
          f"preceded by {prev[par].most_common(2)}")
print("per position:", " ".join(f"{i}:{round(v)}" for i, v in sorted(med.items())))
