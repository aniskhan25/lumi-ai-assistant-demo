"""MoE expert routing and GEMM tiles for Mistral Large 4 on gfx90a (triton_unfused experts
under EP16), as lumi_dsv41/moe_small.py does for V4.1.

pack_bitmatrix  vLLM's `make_routing_data` launches it with BLOCK_SIZE_M = 512 whatever
                the token count, so a few tokens run in one workgroup over [512, 32]
                tiles (15-48 us a layer at one token in the 2-node profile). Row blocks of
                16 give the same bitmatrix.
expert GEMMs    triton_kernels' AMD opt flags pick 32x256x128 tiles: at one token the rank
                holding one of its 4 experts runs gate/up [6144 -> 12288] and down
                [6144 -> 6144] on 48 and 24 workgroups (331 + 354 us), and the other 15
                GCDs wait for it in the all-reduce, every MoE layer. Forced block_n /
                split_k per token count (tests/test_moe_matmul.py, job 24308288): gate/up
                276 -> 121 us and down 288 -> 81 us at 1 token, 20-30 % at 8-64, 18-26 % at
                1024-4096. Same output up to the split-K summation order (<= 4e-3).
VLLM_ML4_MOE_TILES=0 keeps vLLM's stock launches.
"""

import os

import triton

# (max tokens, (block_n, split_k))
GATE_UP = [(4, (32, 1)), (64, (128, 2)), (8192, (128, 1))]
DOWN = [(4, (32, 2)), (512, (128, 2)), (8192, (128, 1))]
TOPK = 4  # num_experts_per_tok: the down GEMM's rows are tokens * TOPK
PACK_BLOCK_M = 16


class _PackBitmatrix:
    """Stands in for the `pack_bitmatrix` JIT function: `[grid](...)` ignores vLLM's grid
    and BLOCK_SIZE_M and launches with PACK_BLOCK_M rows per program."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        def launch(bitmatrix, topk_ids, n_rows, bm_cols, n_expts_act, BLOCK_SIZE_M, BLOCK_SIZE_K):
            return self.kernel[(triton.cdiv(n_rows, PACK_BLOCK_M),)](
                bitmatrix, topk_ids, n_rows, bm_cols, n_expts_act,
                BLOCK_SIZE_M=PACK_BLOCK_M, BLOCK_SIZE_K=BLOCK_SIZE_K)
        return launch


def _pick(table, tokens):
    for m_max, cfg in table:
        if tokens <= m_max:
            return {"block_n": cfg[0], "split_k": cfg[1]}
    return None


_MX_GATE = "can_use_split_k = scatter_indx is None and not x_has_mx and not w_has_mx"


def allow_mx_split_k(mo):
    """vLLM 0.30's triton_kernels (mo: its matmul_ogs module) turns split-K off for MX
    weights. Its split-K path reduces fp32 partials after the kernel, whatever the weight
    format, and 0.26 allowed it for MXFP4. Re-define matmul_ogs without the weight half of
    the gate; the scatter (down) GEMM stays without split-K (asserted later in 0.30)."""
    import inspect

    if getattr(mo.matmul_ogs, "_lumi_mx_split_k", False):
        return mo.matmul_ogs
    src = inspect.getsource(mo.matmul_ogs)
    if src.count(_MX_GATE) != 1:
        raise RuntimeError("lumi_ml4: matmul_ogs split-K gate not found")
    scope = {}
    exec(compile(src.replace(_MX_GATE, "can_use_split_k = scatter_indx is None and not x_has_mx"),
                 inspect.getsourcefile(mo), "exec"), mo.__dict__, scope)
    fn = scope["matmul_ogs"]
    fn._lumi_mx_split_k = True
    mo.matmul_ogs = fn
    return fn


def install() -> None:
    if os.environ.get("VLLM_ML4_MOE_TILES", "1") == "0":
        return
    import importlib

    import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as m

    if not isinstance(m.pack_bitmatrix, _PackBitmatrix):
        m.pack_bitmatrix = _PackBitmatrix(m.pack_bitmatrix)
    if getattr(m.matmul_ogs, "_lumi", False):
        return
    if os.environ.get("VLLM_ML4_MX_SPLIT_K", "0") == "1":
        m.matmul_ogs = allow_mx_split_k(importlib.import_module(m.matmul_ogs.__module__))
    stock = m.matmul_ogs
    pkg = stock.__module__.rsplit(".", 1)[0]  # vLLM's (aliased) triton_kernels
    of = importlib.import_module(pkg + ".matmul_ogs_details.opt_flags")

    # vLLM 0.30's triton_kernels refuses split-K for MX weights and for the scatter (down)
    # GEMM (matmul_ogs: can_use_split_k); 0.26 allowed it. The first refusal for a GEMM
    # drops split_k for it and keeps block_n.
    no_split = set()

    def matmul_ogs(x, w, bias, routing_data=None, gather_indx=None, scatter_indx=None, **kw):
        cons = kind = None
        if routing_data is not None and gather_indx is not None:  # gate/up: x is [tokens, K]
            kind, cons = "gate_up", _pick(GATE_UP, x.shape[0])
        elif routing_data is not None and scatter_indx is not None:  # down: x is [tokens*topk, I]
            kind, cons = "down", _pick(DOWN, x.shape[0] // TOPK)
        if cons is None:
            return stock(x, w, bias, routing_data, gather_indx, scatter_indx, **kw)
        if kind in no_split:
            cons = {"block_n": cons["block_n"]}
        saved = of._opt_flags_constraints
        of._opt_flags_constraints = {**saved, **cons}
        try:
            return stock(x, w, bias, routing_data, gather_indx, scatter_indx, **kw)
        except of.InapplicableConstraint:
            if kind in no_split or cons.get("split_k", 1) == 1:
                raise
            no_split.add(kind)
            of._opt_flags_constraints = {**saved, "block_n": cons["block_n"]}
            return stock(x, w, bias, routing_data, gather_indx, scatter_indx, **kw)
        finally:
            of._opt_flags_constraints = saved

    matmul_ogs._lumi = True
    m.matmul_ogs = matmul_ogs
