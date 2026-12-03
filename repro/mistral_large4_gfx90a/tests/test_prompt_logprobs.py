"""Prompt logprobs through lumi_ml4's sliced path on the tiny model (dummy weights):

    LUMI_ML4_PROMPT_LOGPROBS_ROWS=<rows> python tests/test_prompt_logprobs.py <tiny dir> <out.pt>

Run once with 512 and once with 1000000 (0.26's whole-chunk behaviour) and compare."""

import sys

import torch
from vllm import LLM, SamplingParams


def main() -> None:
    llm = LLM(model=sys.argv[1], tokenizer_mode="mistral", config_format="mistral",
              load_format="dummy", max_model_len=8192, max_num_seqs=4,
              max_num_batched_tokens=4096, gpu_memory_utilization=0.85,
              moe_backend="triton_unfused", enforce_eager=True, seed=0)
    out = llm.generate(["Hello " * 3000],
                       SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0))
    plp = out[0].prompt_logprobs[1:]
    ids = out[0].prompt_token_ids[1:]
    vals = torch.tensor([d[t].logprob for d, t in zip(plp, ids)])
    print(f"{len(vals)} prompt logprobs, finite {bool(torch.isfinite(vals).all())}, "
          f"mean {vals.mean():.4f}")
    torch.save(vals, sys.argv[2])
    if len(sys.argv) > 3:
        ref = torch.load(sys.argv[3])
        print(f"max |diff| vs {sys.argv[3]}: {(vals - ref).abs().max():.3g}")


if __name__ == "__main__":
    main()
