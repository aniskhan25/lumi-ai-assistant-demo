"""fp8_block: Triton FP8 rounding vs torch's e4m3 cast, and the dequantised GEMM vs an
FP8 reference on one GCD."""

import torch

from lumi_ml4.fp8_block import dequant, fp8_round, fp8_round_ref


def main() -> None:
    torch.manual_seed(0)
    for m, k in ((1, 6144), (37, 6144), (2048, 8192), (5, 128)):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 3
        x[0, :7] = 0
        got, want = fp8_round(x, 128), fp8_round_ref(x, 128)
        diff = (got.float() - want.float()).abs().max().item()
        print(f"round m={m} k={k}: max abs diff {diff:.3g}")
        assert diff == 0, "rounding differs from torch e4m3fn"
    n, k = 12288, 6144
    w = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    s = torch.rand(n // 128, k // 128, device="cuda") * 0.01
    wd = dequant(w, s, [128, 128])
    ref = (w.float().view(n // 128, 128, k // 128, 128) * s[:, None, :, None]).view(n, k)
    assert (wd.float() - ref).abs().max() <= ref.abs().max() * 2 ** -8
    print("dequant OK")
    print("ALL OK")


if __name__ == "__main__":
    main()
