"""Vision serving costs of a served DeepSeek-V4.1 (OpenAI chat API, thinking off).

    python vision_perf.py <base url> <model name> <out.json>

1. Time to first token for 0 / 1 / 2 / 4 / 8 DocVQA page images in one request, each
   size 3 times with images not sent before (no prefix-cache hits).
2. Prefix cache with images: the same image and question twice; the second must reuse the
   cached prefix and give the same answer (temperature 0). A different image with the same
   question must not hit beyond the text before the image.
3. Drafter acceptance on image prompts: 32 concurrent 256-token descriptions; the server
   log's SpecDecoding lines for this phase are compared with text by the caller.
"""

import base64
import concurrent.futures as cf
import glob
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.request

import pandas as pd

BASE, MODEL, OUT = sys.argv[1:4]
HF = os.environ.get("HF_HUB_CACHE", f"/scratch/project_462000131/{os.environ['USER']}/hf-cache/hub")
df = pd.read_parquet(glob.glob(
    f"{HF}/datasets--lmms-lab--DocVQA/snapshots/*/DocVQA/validation-00000-of-00006.parquet")[0])
pages = [r["image"]["bytes"] for _, r in df.iterrows()]
pages = list(dict.fromkeys(pages))  # distinct pages
cursor = 0


def fresh(n: int) -> list[str]:
    global cursor
    out = pages[cursor:cursor + n]
    cursor += n
    return ["data:image/png;base64," + base64.b64encode(p).decode() for p in out]


def chat_stream(images: list[str], text: str, max_tokens: int) -> dict:
    content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
    content.append({"type": "text", "text": text})
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"thinking": False},
                       "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0, ttft, text_out, usage = time.time(), None, [], {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for c in chunk.get("choices", []):
                delta = c.get("delta", {}).get("content")
                if delta:
                    ttft = ttft or time.time() - t0
                    text_out.append(delta)
    details = usage.get("prompt_tokens_details") or {}
    return {"ttft": round(ttft or 0, 3), "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens", 0), "text": "".join(text_out),
            "completion_tokens": usage.get("completion_tokens", 0)}


report = {}
# 1. TTFT by image count
ttft = {}
for n in (0, 1, 2, 4, 8):
    runs = [chat_stream(fresh(n), f"Summarise the {n} page(s) in one sentence." if n else
                        "Summarise the history of paper in one sentence.", 16) for _ in range(3)]
    ttft[n] = {"median_ttft_s": statistics.median(r["ttft"] for r in runs),
               "prompt_tokens": runs[0]["prompt_tokens"]}
    print(f"TTFT {n} images: {ttft[n]}")
report["ttft"] = ttft

# 2. Prefix cache with an image
img, other = fresh(1), fresh(1)
q = "What is the title of this document? Answer briefly."
first, second, different = chat_stream(img, q, 48), chat_stream(img, q, 48), chat_stream(other, q, 48)
cache = {"first_cached": first["cached_tokens"], "second_cached": second["cached_tokens"],
         "prompt_tokens": second["prompt_tokens"], "same_answer": first["text"] == second["text"],
         "different_image_cached": different["cached_tokens"],
         "first": first["text"][:80], "second": second["text"][:80],
         "second_ttft": second["ttft"], "first_ttft": first["ttft"]}
cache["ok"] = (cache["same_answer"] and cache["second_cached"] > 0.8 * cache["prompt_tokens"]
               and cache["different_image_cached"] < 32)
print(f"[{'PASS' if cache['ok'] else 'FAIL'}] prefix cache with image: {cache}")
report["prefix_cache"] = cache

# 3. Drafter acceptance on image prompts
print(f"IMAGE_DECODE_START {time.strftime('%H:%M:%S')}", flush=True)
batch = [fresh(1) for _ in range(64)]
t = time.time()
with cf.ThreadPoolExecutor(32) as pool:
    outs = list(pool.map(lambda im: chat_stream(
        im, "Describe this document in detail: its type, sections and key figures.", 256), batch))
seconds = time.time() - t
report["image_decode"] = {"requests": len(outs), "seconds": round(seconds, 1),
                          "output_tokens": sum(o["completion_tokens"] for o in outs),
                          "output_tok_s": round(sum(o["completion_tokens"] for o in outs) / seconds, 1)}
print(f"IMAGE_DECODE_END {time.strftime('%H:%M:%S')} {report['image_decode']}", flush=True)
pathlib.Path(OUT).write_text(json.dumps(report, indent=1, ensure_ascii=False))
