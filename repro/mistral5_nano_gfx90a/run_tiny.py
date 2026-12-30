"""Bring-up step 2: a truncated Nano checkpoint (make_tiny.py, real weights) runs in vLLM
and agrees with the pure-torch reference on the same prompt ids.

    python ref/nano_ref.py <ckpt> --tokens 8 --dump ref.json        # reference
    python run_tiny.py <ckpt> ref.json [tp] [eager|compile|graphs|full]  # this

Compares greedy ids and, per step, the logprobs of the reference's top-5 tokens (vLLM's
top-20 must contain them). bf16 activations with MXFP4 experts in both; the reference
dequantizes the experts and runs bf16 matmuls, vLLM runs triton_kernels' matmul_ogs, so
small differences are expected; a wrong layer shows up as a different top token at step 0.
"""

import json
import os
import sys
import time


def main() -> int:
    ckpt, ref_path = sys.argv[1], sys.argv[2]
    tp = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    mode = sys.argv[4] if len(sys.argv) > 4 else "eager"
    ref = json.load(open(ref_path))
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.time()
    llm = LLM(
        model=ckpt, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
        tensor_parallel_size=tp, max_model_len=8192, max_num_seqs=8,
        max_num_batched_tokens=4096, gpu_memory_utilization=0.85,
        enforce_eager=mode == "eager", enable_prefix_caching=False,
        compilation_config={"eager": None, "compile": {"cudagraph_mode": "NONE"},
                            "graphs": {"cudagraph_mode": "PIECEWISE"},
                            "full": {"cudagraph_mode": "FULL_AND_PIECEWISE"}}[mode],
    )
    print(f"engine up in {time.time() - t0:.0f} s", flush=True)
    n = len(ref["greedy"])
    out = llm.generate([TokensPrompt(prompt_token_ids=ref["prompt"])],
                       SamplingParams(max_tokens=n, temperature=0.0, logprobs=20,
                                      ignore_eos=True))[0].outputs[0]
    got = list(out.token_ids)
    agree = next((i for i, (a, b) in enumerate(zip(got, ref["greedy"])) if a != b), n)
    print(f"prompt {len(ref['prompt'])} tok; greedy agrees for {agree}/{n} steps")
    print(f"  vllm {got}\n  ref  {ref['greedy']}")
    worst = 0.0
    for step, (top, lps) in enumerate(zip(ref["top20"], out.logprobs or [])):
        if step > agree:
            break
        deltas = []
        for tid, lp in top[:5]:
            v = lps.get(tid)
            deltas.append(abs(v.logprob - lp) if v is not None else float("inf"))
        worst = max(worst, max(deltas)) if step == 0 else worst
        print(f"  step {step}: |dlogprob| top-5 " + " ".join(f"{d:.3f}" for d in deltas))
    ok = agree >= 1 and worst < 0.25
    print("TINY OK" if ok else "TINY FAILED", f"(step-0 worst {worst:.3f})")
    if os.environ.get("BENCH"):
        # Rough decode speed: fresh random 512-token prompts (no cache hits), 256 tokens.
        import random

        rng = random.Random(time.time_ns())
        for users in (1, 32):
            prompts = [TokensPrompt(prompt_token_ids=[1] + [rng.randrange(1000, 100000)
                                                            for _ in range(511)])
                       for _ in range(users)]
            t = time.time()
            outs = llm.generate(prompts, SamplingParams(max_tokens=256, temperature=0.0,
                                                        ignore_eos=True), use_tqdm=False)
            dt = time.time() - t
            n_out = sum(len(o.outputs[0].token_ids) for o in outs)
            print(f"BENCH users {users}: {n_out / dt:.1f} tok/s output ({dt:.1f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
