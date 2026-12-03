"""Which allocations make vLLM's profile-run activation peak (one GCD, in-process engine):

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python tools/profile_peak.py <model dir> [batched tokens]

Records the CUDA caching allocator's history across engine start-up, replays the alloc /
free events of the profile run, and prints the live allocations at its peak grouped by the
innermost vLLM / lumi_ml4 frame."""

import collections
import sys

import torch


def main() -> None:
    model = sys.argv[1]
    batched = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    torch.cuda.memory._record_memory_history(max_entries=2_000_000)
    from vllm import LLM

    LLM(model=model, tokenizer_mode="mistral", config_format="mistral", load_format="dummy",
        max_model_len=32768, max_num_seqs=64, max_num_batched_tokens=batched,
        gpu_memory_utilization=0.85, moe_backend="triton_unfused", enforce_eager=True)
    snap = torch.cuda.memory._snapshot()
    events = [e for dev in snap["device_traces"] for e in dev]
    live, cur, peak, at_peak = {}, 0, 0, {}
    for e in events:
        if e["action"] == "alloc":
            live[e["addr"]] = e
            cur += e["size"]
            if cur > peak:
                peak, at_peak = cur, dict(live)
        elif e["action"] in ("free_completed",) and e["addr"] in live:
            cur -= live.pop(e["addr"])["size"]
    groups = collections.Counter()
    for e in at_peak.values():
        where = "?"
        for f in e.get("frames", []):
            fn = f["filename"]
            if ("vllm" in fn or "lumi_ml4" in fn) and "contextlib" not in fn:
                where = f"{fn.split('site-packages/')[-1].split('mistral_large4_gfx90a/')[-1]}:{f['line']} {f['name']}"
                break
        groups[where] += e["size"]
    print(f"peak live {peak / 2**30:.2f} GiB over {len(at_peak)} blocks (batched {batched})")
    for where, size in groups.most_common(25):
        print(f"{size / 2**30:8.3f} GiB  {where}")


if __name__ == "__main__":
    main()
