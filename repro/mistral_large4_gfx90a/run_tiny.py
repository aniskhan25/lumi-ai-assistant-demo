"""Bring-up step 2: the tiny random-weight model (make_tiny_config.py) runs end to end on
one GCD. Output text is meaningless (dummy weights); the checks are that every layer kind
builds, the KV caches (latent, shared, indexer) allocate, and prefill + decode run
without errors or NaN.

    python run_tiny.py <tiny dir> [eager|graphs] [auto|fp8]
"""

import sys

import os

import torch


def _kv_sharing_bound(model):
    """{sharing layer: bound to its source layer's cache tensor}."""
    def ptr(attn):
        kv = attn.kv_cache
        kv = kv[0] if isinstance(kv, (list, tuple)) else kv
        return kv.data_ptr() if kv is not None and kv.numel() else None

    layers = model.model.layers
    return {i: ptr(l.self_attn.attn) is not None
            and ptr(l.self_attn.attn) == ptr(layers[l.self_attn.spec.kv_source_layer].self_attn.attn)
            for i, l in enumerate(layers) if l.self_attn.spec.shares_kv}


def main() -> int:
    path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "eager"
    kv = sys.argv[3] if len(sys.argv) > 3 else "auto"
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # apply_model
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=path, tokenizer_mode="mistral", config_format="mistral",
        load_format="dummy", tensor_parallel_size=1, max_model_len=8192,
        max_num_seqs=8, max_num_batched_tokens=4096, gpu_memory_utilization=0.85,
        kv_cache_dtype=kv, moe_backend="triton_unfused",
        enforce_eager=mode == "eager",
        compilation_config=None if mode == "eager" else {"cudagraph_mode": "PIECEWISE"},
    )
    shared = llm.apply_model(_kv_sharing_bound)[0]
    print(f"KV sharing: {shared}")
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
    bad += any(not ok for ok in shared.values())
    print("TINY OK" if not bad else "TINY FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(main())
