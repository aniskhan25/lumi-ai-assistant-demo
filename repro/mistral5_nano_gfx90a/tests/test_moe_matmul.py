"""Nano's MXFP4 expert GEMMs (triton_kernels matmul_ogs) at decode and prefill sizes, one GCD.

At TP=2 each rank holds all 512 experts with half of the 4096 expert hidden: gate
[768 -> 2048] and down [2048 -> 768], top-10 routing. The c=1 profile (job 24796530) ran
the default 32x256x128 tiles at ~123 us a call, where the bytes alone would take ~6 us:
at one token the down GEMM is 10 experts x 3 tiles of 256 columns, 30 workgroups on a
110-CU GCD. split_k is refused for MXFP4 weights in vLLM 0.30, so this sweeps tile shapes
(block_m, block_n, block_k) and then AMD launch options on the best tile.

For each token count: the default flags, the best forced flags, and the max relative error
against the default output; GPU us per call from graph replays cycling 8 routings (the
experts' 0.8 GB never stay in L2).

    sbatch repro/mistral5_nano_gfx90a/tests/run_moe_matmul.sh   # from the repo root
"""

import dataclasses
import importlib
import itertools
import os

import torch

import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as g
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import _swizzle_mxfp4

mo = importlib.import_module(g.matmul_ogs.__module__)
of = importlib.import_module(mo.__name__.rsplit(".", 1)[0] + ".matmul_ogs_details.opt_flags")
FlexCtx, PrecisionConfig, matmul_ogs = mo.FlexCtx, mo.PrecisionConfig, mo.matmul_ogs

dev = "cuda"
E, TOPK, K, N = 512, 10, 768, 4096 // int(os.environ.get("TP", "2"))
SETS = 8
torch.manual_seed(0)


def weights(n, k):
    w = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev)
    s = torch.randint(118, 124, (E, n, k // 32), dtype=torch.uint8, device=dev)
    w, flex, scale = _swizzle_mxfp4(w, s)
    return w, PrecisionConfig(weight_scale=scale, flex_ctx=FlexCtx(rhs_data=flex))


w1, pc1 = weights(N, K)
w2, pc2 = weights(K, N)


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


OVR: dict = {}  # AMD launch overrides on top of the default flags
_stock_amd = of.make_default_opt_flags_amd


def _amd_with_overrides(*args, **kwargs):
    flags = _stock_amd(*args, **kwargs)
    if not OVR:
        return flags
    tk = {**flags.target_kernel_kwargs,
          **{k: v for k, v in OVR.items() if k in ("waves_per_eu", "matrix_instr_nonkdim", "kpack")}}
    rest = {k: v for k, v in OVR.items() if k in ("num_warps", "num_stages")}
    return dataclasses.replace(flags, target_kernel_kwargs=tk, **rest)


of.make_default_opt_flags_amd = _amd_with_overrides


def with_flags(cons, fn):
    of.reset_opt_flags_constraints()
    if cons:
        of.update_opt_flags_constraints(cons)
    try:
        return fn()
    finally:
        of.reset_opt_flags_constraints()


def calls(M, which):
    """One (closure, output) per routing set, as NanoMxfp4Experts.forward_impl runs them."""
    out = []
    for _ in range(SETS):
        ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(M)]).int()
        wts = torch.rand(M, TOPK, device=dev)
        rd, gi, si = g.make_routing_data(ids, wts, E)
        if which == "gate":
            x = torch.randn(M, K, device=dev).bfloat16()
            y = torch.empty(1, M * TOPK, N, device=dev, dtype=torch.bfloat16)
            out.append((lambda x=x, y=y, rd=rd, gi=gi:
                        matmul_ogs(x, w1, None, rd, gather_indx=gi, precision_config=pc1, y=y), y))
        else:
            x = torch.randn(M * TOPK, N, device=dev).bfloat16()
            y = torch.empty(1, M, K, device=dev, dtype=torch.bfloat16)
            out.append((lambda x=x, y=y, rd=rd, si=si:
                        matmul_ogs(x, w2, None, rd, scatter_indx=si, precision_config=pc2,
                                   gammas=rd.gate_scal, y=y), y))
    return out


def measure(cs, cons, ref):
    """(us per call, max relative error vs ref) under cons and the current OVR."""
    with_flags(cons, lambda: [c[0]() for c in cs])
    err = max(((c[1].float() - r).abs().max() / r.abs().max().clamp_min(1e-6)).item()
              for c, r in zip(cs, ref))
    return with_flags(cons, lambda: graph_us([c[0] for c in cs])), err


def sweep(which, M):
    global OVR
    OVR = {}
    cs = calls(M, which)
    with_flags(None, lambda: [c[0]() for c in cs])
    ref = [c[1].float().clone() for c in cs]
    assert all(torch.isfinite(r).all() for r in ref), "default output not finite"
    t0 = with_flags(None, lambda: graph_us([c[0] for c in cs]))
    rows = []
    for bm, bn, bk in itertools.product((16, 32, 64, 128), (32, 64, 128, 256), (128, 256)):
        cons = {"block_m": bm, "block_n": bn, "block_k": bk}
        try:
            t, err = measure(cs, cons, ref)
            rows.append((t if err < 2e-2 else float("inf"), cons, f"{err:.0e}"))
        except Exception as e:  # unsupported combination
            torch.cuda.synchronize()
            rows.append((float("inf"), cons, repr(e)[:50]))
    rows.sort(key=lambda r: r[0])
    best_t, best, best_err = rows[0]
    fmt = lambda c: f"{c['block_m']}x{c['block_n']}x{c['block_k']}"  # noqa: E731
    print(f"  {which:4} M={M:5d}  default {t0:7.1f}  best {best_t:7.1f} {fmt(best)} "
          f"err {best_err} ({t0 / best_t:.2f}x)   "
          + "  ".join(f"{fmt(r[1])}:{r[0]:.0f}" for r in rows[1:6]), flush=True)
    if os.environ.get("MOE_LAUNCH", "1") != "1":
        return
    lrows = []
    for nw, st, we, kp in itertools.product((2, 4, 8), (1, 2, 3), (0, 1, 2), (1, 2)):
        OVR = {"num_warps": nw, "num_stages": st, "waves_per_eu": we, "kpack": kp}
        try:
            t, err = measure(cs, best, ref)
            lrows.append((t if err < 2e-2 else float("inf"), dict(OVR)))
        except Exception:
            torch.cuda.synchronize()
    OVR = {}
    lrows.sort(key=lambda r: r[0])
    lf = lambda o: f"w{o['num_warps']}/s{o['num_stages']}/we{o['waves_per_eu']}/kp{o['kpack']}"  # noqa: E731
    print(f"        launch on {fmt(best)}: " + "  ".join(f"{lf(o)}:{t:.1f}" for t, o in lrows[:5]),
          flush=True)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), f"experts {E}, top-{TOPK}, gate [{K} -> {N}], down [{N} -> {K}]")
    for which in ("gate", "down"):
        print(f"\n{which}: us per call; best forced tile (block_m x block_n x block_k) vs default")
        for M in (int(m) for m in os.environ.get("MOE_SWEEP_M", "1 2 4 8 16 32 64 128 512 4096").split()):
            sweep(which, M)
