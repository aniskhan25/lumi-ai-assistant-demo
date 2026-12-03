"""sparse_mla_fwd against the torch reference on one GCD.

    python tests/test_sparse_mla.py      # dev.sh, plugin dir on PYTHONPATH
Covers bf16 and FP8 caches, 1-16 heads, decode (1-64 tokens, split) and prefill-size
batches (one split), lists from 1 to 2048 slots with invalid (-1) entries, and prints
timings at the served shapes.
"""

import sys

import torch

from lumi_ml4.sparse_mla import HEAD, sparse_mla_fwd, sparse_mla_ref


def case(tokens, heads, max_len, fp8, seed=0, rows=40000):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    q = (torch.randn(tokens, heads, HEAD, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    cache = torch.randn(rows, HEAD, generator=g, device=dev) * 0.5
    k_scale = None
    if fp8:
        from vllm.platforms import current_platform

        k_scale = torch.tensor([0.05], device=dev)
        cache = (cache / k_scale).to(current_platform.fp8_dtype())
    else:
        cache = cache.to(torch.bfloat16)
    lens = torch.randint(1, max_len + 1, (tokens,), generator=g, device=dev)
    lens[0] = max_len
    indptr = torch.zeros(tokens + 1, dtype=torch.int32, device=dev)
    indptr[1:] = torch.cumsum(lens, 0)
    idx = torch.randint(0, rows, (int(indptr[-1]),), generator=g, device=dev,
                        dtype=torch.int32)
    idx[torch.rand(idx.shape, generator=g, device=dev) < 0.05] = -1
    scale = 192 ** -0.5
    out = sparse_mla_fwd(q, cache, indptr, idx, scale, k_scale=k_scale, max_len=max_len)
    ref = sparse_mla_ref(q, cache, indptr, idx, scale, k_scale=k_scale)
    err = (out.float() - ref.float()).abs().max().item()
    return err, (q, cache, indptr, idx, scale, k_scale, max_len)


def timeit(args, iters=50):
    q, cache, indptr, idx, scale, k_scale, max_len = args
    for _ in range(3):
        sparse_mla_fwd(q, cache, indptr, idx, scale, k_scale=k_scale, max_len=max_len)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        sparse_mla_fwd(q, cache, indptr, idx, scale, k_scale=k_scale, max_len=max_len)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000


def main() -> int:
    bad = 0
    for fp8 in (False, True):
        for tokens, heads, max_len in [(1, 4, 1), (1, 4, 2048), (7, 8, 300), (64, 4, 2048),
                                       (64, 16, 2048), (300, 4, 2048), (33, 1, 77),
                                       (5, 64, 2048), (40, 20, 500)]:
            err, args = case(tokens, heads, max_len, fp8)
            ok = err < 2e-2
            bad += not ok
            t = timeit(args) if tokens in (1, 64, 300) and max_len == 2048 else float("nan")
            print(f"{'fp8 ' if fp8 else 'bf16'} T={tokens:4d} H={heads:2d} L<={max_len:5d} "
                  f"max|err|={err:.2e} {'OK' if ok else 'FAIL'}  {t:8.1f} us")
    print("ALL OK" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
