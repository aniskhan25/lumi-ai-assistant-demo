"""Bring-up step 2: the tiny random-weight model (make_tiny_config.py) runs end to end on
one GCD. Output text is meaningless (dummy weights); the checks are that every layer kind
builds, the KV caches (latent, shared, indexer) allocate, and prefill + decode run
without errors or NaN.

    python run_tiny.py <tiny dir> [eager|graphs] [auto|fp8]
"""

import sys

import torch


def main() -> int:
    path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "eager"
    kv = sys.argv[3] if len(sys.argv) > 3 else "auto"
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=path, tokenizer_mode="mistral", config_format="mistral",
        load_format="dummy", tensor_parallel_size=1, max_model_len=8192,
        max_num_seqs=8, max_num_batched_tokens=4096, gpu_memory_utilization=0.85,
        kv_cache_dtype=kv, moe_backend="triton_unfused",
        enforce_eager=mode == "eager",
        compilation_config=None if mode == "eager" else {"cudagraph_mode": "PIECEWISE"},
    )
    prompts = ["Hello " * n for n in (5, 300, 3000)]  # 3000 > top-k 2048: sparse path
    outs = llm.generate(prompts, SamplingParams(max_tokens=16, temperature=0.0,
                                                logprobs=1))
    bad = 0
    for o in outs:
        c = o.outputs[0]
        lps = [next(iter(d.values())).logprob for d in (c.logprobs or [])]
        nan = any(lp != lp for lp in lps)
        bad += nan or len(c.token_ids) == 0
        print(f"prompt {len(o.prompt_token_ids):5d} tok -> {len(c.token_ids)} tok, "
              f"logprobs finite: {not nan}, ids {list(c.token_ids)[:8]}")
    print("TINY OK" if not bad else "TINY FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(main())
