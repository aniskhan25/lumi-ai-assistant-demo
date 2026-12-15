"""Mistral Large 4 MXFP4 expert GEMMs (triton_kernels matmul_ogs) at decode and prefill
sizes, on one GCD.

ML4 serves with TP16 + EP: each rank holds 8 of the 128 experts whole, so gate/up is
[6144 -> 12288] (2 x 6144) and down [6144 -> 6144]. A token picks 4 of 128 experts, so most
ranks see none of a single token's experts; the step waits for the rank that does (the
2-node profile, job 24307783: 331 + 354 us on that rank against ~3 us elsewhere, at the
default tiles). The routing below therefore puts each token's first expert on this rank
and draws the other 3 from all 128, mapped through the rank's expert map (-1 elsewhere),
as vLLM's UnfusedOAITritonExperts gets it under EP.

For each batch, the default opt flags vs forced block_n / split_k, GPU us per call from
graph replays cycling 8 routings (the 8 experts' weights, 0.45 GB, never stay in L2), and
the max error against the default flags' output.

    sbatch repro/mistral_large4_gfx90a/tests/run_moe_matmul.sh   # from the repo root
"""

import importlib
import itertools
import os

import torch

import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as g
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4

mo = importlib.import_module(g.matmul_ogs.__module__)
of = importlib.import_module(mo.__name__.rsplit(".", 1)[0] + ".matmul_ogs_details.opt_flags")
if os.environ.get("VLLM_ML4_MX_SPLIT_K") == "1":  # vLLM 0.30: split-K for MXFP4 gate/up
    from lumi_ml4.moe_small import allow_mx_split_k

    allow_mx_split_k(mo)
FlexCtx, PrecisionConfig, matmul_ogs = mo.FlexCtx, mo.PrecisionConfig, mo.matmul_ogs

dev = "cuda"
E_GLOBAL, EP, TOPK, H, I = 128, 16, 4, 6144, 6144
E = E_GLOBAL // EP  # local experts on this rank
N1 = 2 * I
SETS = 8
RANK = 3  # which rank's experts; any
torch.manual_seed(0)


def weights(n, k):
    w = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev)
    s = torch.randint(118, 124, (E, n, k // 32), dtype=torch.uint8, device=dev)
    w, flex, scale = _swizzle_mxfp4(w, s)
    return w, PrecisionConfig(weight_scale=scale, flex_ctx=FlexCtx(rhs_data=flex))


w13, pc13 = weights(N1, H)
w2, pc2 = weights(H, I)
expert_map = torch.full((E_GLOBAL,), -1, dtype=torch.int32, device=dev)
expert_map[RANK * E:(RANK + 1) * E] = torch.arange(E, dtype=torch.int32, device=dev)


def graph_us(fns, reps=6):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns:
            f()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(reps):
            for f in fns:
                f()
    gr.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        gr.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (5 * reps * len(fns))


def with_flags(cons, fn):
    of.reset_opt_flags_constraints()
    if cons:
        of.update_opt_flags_constraints(cons)
    try:
        return fn()
    finally:
        of.reset_opt_flags_constraints()


def routing(M):
    """Global top-4 of 128 per token, the first on this rank."""
    rows = []
    for _ in range(M):
        own = RANK * E + int(torch.randint(E, ()))
        rest = [int(i) for i in torch.randperm(E_GLOBAL) if int(i) != own][:TOPK - 1]
        rows.append([own] + rest)
    ids = torch.tensor(rows, dtype=torch.int32, device=dev)
    wts = torch.rand(M, TOPK, device=dev)
    return ROUTE(ids, wts)


def calls(M, which):
    """One closure per routing set, each running the gate/up or the down GEMM."""
    out = []
    for _ in range(SETS):
        rd, gi, si, rows = routing(M)
        if which == "gate_up":
            x = torch.randn(M, H, device=dev).bfloat16()
            y = torch.empty(1, rows, N1, device=dev, dtype=torch.bfloat16)
            y.zero_()  # under EP only the routed rows are written; vLLM reads y[dst_indx]
            out.append((lambda x=x, y=y, rd=rd, gi=gi:
                        matmul_ogs(x, w13, None, rd, gather_indx=gi, precision_config=pc13, y=y),
                        y, gi.dst_indx))
        else:
            rd.n_expts_act = 1
            x = torch.randn(rows, I, device=dev).bfloat16()[gi.src_indx]
            y = torch.empty(1, rows, H, device=dev, dtype=torch.bfloat16)
            y.zero_()
            out.append((lambda x=x, y=y, rd=rd, si=si:
                        matmul_ogs(x, w2, None, rd, scatter_indx=si, precision_config=pc2,
                                   gammas=rd.gate_scal, y=y), y, None))
    return out


def ROUTE(ids, wts):
    """As UnfusedOAITritonExperts.apply under EP: global ids -> local (-1 elsewhere), routing
    over the local experts; its buffers have M * topk rows."""
    local = g.remap_topk_to_local(ids, expert_map)
    rd, gi, si = g.make_routing_data(local, wts, E)
    return rd, gi, si, ids.shape[0] * TOPK


# Served tiles (lumi_ml4/moe_small.py): tokens <= m_max -> (block_n, split_k).
SERVED = {"gate_up": [(4, (32, 1)), (64, (128, 2)), (8192, (128, 1))],
          "down": [(4, (32, 2)), (512, (128, 2)), (8192, (128, 1))]}
OVR: dict = {}  # launch overrides applied on top of the AMD default flags
_stock_amd = of.make_default_opt_flags_amd


def _amd_with_overrides(*args, **kwargs):
    import dataclasses

    flags = _stock_amd(*args, **kwargs)
    if not OVR:
        return flags
    tk = {**flags.target_kernel_kwargs,
          **{k: v for k, v in OVR.items() if k in ("waves_per_eu", "matrix_instr_nonkdim", "kpack")}}
    rest = {k: v for k, v in OVR.items() if k in ("num_warps", "num_stages", "xcd_swizzle", "group_m")}
    return dataclasses.replace(flags, target_kernel_kwargs=tk, **rest)


of.make_default_opt_flags_amd = _amd_with_overrides


def served_cons(which, M):
    for m_max, (bn, sk) in SERVED[which]:
        if M <= m_max:
            return {"block_n": bn, "split_k": sk}


def launch_sweep():
    """AMD launch options on top of the served tiles: warps, stages, waves_per_eu, kpack and
    the tile-order swizzle (num_xcds 8 is MI300's; one MI250X GCD is a single die)."""
    global OVR
    print("\nlaunch options on the served tiles: us per call (num_warps, num_stages, "
          "waves_per_eu, kpack, xcd_swizzle)")
    for which in ("gate_up", "down"):
        for M in (int(m) for m in os.environ.get("MOE_LAUNCH_M", "1 32 64 4096").split()):
            cs = calls(M, which)
            fns = [c[0] for c in cs]
            cons = served_cons(which, M)

            def read_rows(c, t):
                t = t.view(-1, t.shape[-1]).float()
                return t if c[2] is None else t[c[2].long()]

            OVR = {}
            with_flags(cons, lambda: [f() for f in fns])
            ref = [read_rows(c, c[1]).clone() for c in cs]
            t0 = with_flags(cons, lambda: graph_us(fns))
            rows = []
            for nw, st, we, kp, xs in itertools.product(
                    (2, 4) if M <= 16 else (4, 8), (1, 2), (0, 1, 2), (1, 2), (1, 8)):
                OVR = {"num_warps": nw, "num_stages": st, "waves_per_eu": we, "kpack": kp,
                       "xcd_swizzle": xs}
                try:
                    with_flags(cons, lambda: [f() for f in fns])
                    err = max(((read_rows(c, c[1]) - r).abs().max()
                               / r.abs().max().clamp_min(1e-6)).item() for c, r in zip(cs, ref))
                    if err > 2e-3:
                        rows.append((float("inf"), dict(OVR), f"err {err:.1e}"))
                        continue
                    rows.append((with_flags(cons, lambda: graph_us(fns)), dict(OVR), ""))
                except Exception as e:  # unsupported combination
                    torch.cuda.synchronize()
                    rows.append((float("inf"), dict(OVR), repr(e)[:60]))
            OVR = {}
            rows.sort(key=lambda r: r[0])
            fmt = lambda o: f"{o['num_warps']}/{o['num_stages']}/{o['waves_per_eu']}/{o['kpack']}/{o['xcd_swizzle']}"  # noqa: E731
            bad = [r for r in rows if r[2].startswith("err")]
            print(f"  {which:7} M={M:5d} {cons}: served {t0:8.1f}  best {rows[0][0]:8.1f} "
                  f"{fmt(rows[0][1])} ({t0 / rows[0][0]:.2f}x)  "
                  + "  ".join(f"{fmt(r[1])}:{r[0]:.0f}" for r in rows[1:5])
                  + (f"  [{len(bad)} over tolerance]" if bad else ""), flush=True)


if __name__ == "__main__" and os.environ.get("MOE_LAUNCH_SWEEP") == "1":
    print(torch.cuda.get_device_name(), f"local experts {E}, gate/up [{H} -> {N1}], down [{I} -> {H}]")
    launch_sweep()
elif __name__ == "__main__":
    print(torch.cuda.get_device_name(), f"local experts {E}, gate/up [{H} -> {N1}], down [{I} -> {H}]")
    for which in ("gate_up", "down"):
        print(f"\n{which}: us per call; best forced flags vs default (block_n, split_k)")
        for M in (int(m) for m in os.environ.get("MOE_SWEEP_M", "1 2 4 8 16 32 64 256 1024 4096").split()):
            cs = calls(M, which)
            fns = [c[0] for c in cs]
            with_flags(None, lambda: [f() for f in fns])
            def read_rows(c, t):  # the rows vLLM reads: routed slots for gate/up, all for down
                t = t.view(-1, t.shape[-1]).float()
                return t if c[2] is None else t[c[2].long()]

            ref = [read_rows(c, c[1]).clone() for c in cs]
            assert all(torch.isfinite(r).all() for r in ref), "default output not finite"
            t0 = with_flags(None, lambda: graph_us(fns))
            rows = []
            for bn, sk in itertools.product((32, 64, 128, 256), (1, 2, 4, 8, 16)):
                cons = {"block_n": bn, "split_k": sk}
                try:
                    with_flags(cons, lambda: [f() for f in fns])
                    err = max(((read_rows(c, c[1]) - r).abs().max()
                               / r.abs().max().clamp_min(1e-6)).item()
                              for c, r in zip(cs, ref))
                    rows.append((with_flags(cons, lambda: graph_us(fns)), cons, f"{err:.1e}"))
                except Exception as e:  # unsupported combination
                    torch.cuda.synchronize()
                    rows.append((float("inf"), cons, repr(e)[:60]))
            rows.sort(key=lambda r: r[0])
            best = rows[0]
            print(f"  M={M:3d}  default {t0:7.1f}  best {best[0]:7.1f} {best[1]} err {best[2]}   "
                  + "  ".join(f"{r[1]['block_n']}/{r[1]['split_k']}:{r[0]:.0f}" for r in rows[1:5]),
                  flush=True)
