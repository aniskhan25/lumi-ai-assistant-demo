"""Replay decode_vs_prefill's first requests offline (the 2-node graph runs hung on the
second generation, a fresh 51-token prefill): generate 256 tokens, then prompt logprobs
over prompt + generation, for prompts of 28 and 51 tokens and a few more lengths.

    python tools/replay_diag.py <model dir> [load_format] [tp] [eager|graphs]
"""

import sys
import time


def main():
    path = sys.argv[1]
    load = sys.argv[2] if len(sys.argv) > 2 else "dummy"
    tp = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    mode = sys.argv[4] if len(sys.argv) > 4 else "graphs"
    from vllm import LLM, SamplingParams

    llm = LLM(model=path, tokenizer_mode="mistral", config_format="mistral",
              load_format=load, tensor_parallel_size=tp, enable_expert_parallel=tp > 1,
              max_model_len=8192, max_num_seqs=64, max_num_batched_tokens=4096,
              gpu_memory_utilization=0.85, moe_backend="triton_unfused",
              enforce_eager=mode == "eager",
              compilation_config=None if mode == "eager" else {"cudagraph_mode": "PIECEWISE"})
    for n in (28, 51, 29, 40, 63, 100, 200):
        ids = list(range(1000, 1000 + n))
        t = time.time()
        out = llm.generate([{"prompt_token_ids": ids}],
                           SamplingParams(max_tokens=256, temperature=0, ignore_eos=True))
        gen = list(out[0].outputs[0].token_ids)
        llm.generate([{"prompt_token_ids": ids + gen}],
                     SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0))
        print(f"prompt {n}: ok in {time.time() - t:.1f} s", flush=True)
    print("REPLAY OK")


if __name__ == "__main__":
    main()
