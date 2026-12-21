"""Vision checks of a served DeepSeek-V4.1 through the OpenAI chat API.

    python vision_eval.py <base url> <model name> <checkpoint dir> <out.json> [N]

1. Prompt parity: vLLM's prompt for image messages (/tokenize) against the checkpoint's
   reference encoder (encoding/encoding.py), image spans collapsed to the placeholder.
2. Sanity: the model card's example images (carrots, corn).
3. CV-Bench (2D + 3D, N items stratified by task): multiple choice, exact letter.
4. DocVQA validation (N items): ANLS against the reference answers.
Thinking off (chat mode), temperature 0, 32 requests at a time.
"""

import ast
import base64
import collections
import concurrent.futures as cf
import glob
import io
import json
import os
import pathlib
import random
import re
import sys
import time
import urllib.request

import pandas as pd

BASE, MODEL, CKPT, OUT = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 200
HF = os.environ.get("HF_HUB_CACHE", f"/scratch/project_462000131/{os.environ['USER']}/hf-cache/hub")
IMAGE_ID = 129264  # <｜deepseek_image｜>; every image-span position carries it
CONCURRENCY = 32


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"{BASE}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def data_url(raw: bytes) -> str:
    kind = "png" if raw[:4] == b"\x89PNG" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode()


def chat(content: list, max_tokens: int) -> str:
    out = post("/v1/chat/completions", {
        "model": MODEL, "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"thinking": False},
        "messages": [{"role": "user", "content": content}]})
    return out["choices"][0]["message"]["content"] or ""


def img(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def txt(text: str) -> dict:
    return {"type": "text", "text": text}


# 1. Prompt parity --------------------------------------------------------------------
def parity(images: list[bytes]) -> list[dict]:
    sys.path.insert(0, f"{CKPT}/encoding")
    from encoding import encode_messages  # the checkpoint's reference
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CKPT)
    a, b = data_url(images[0]), data_url(images[1])
    shapes = {
        "image then text": [img(a), txt("What is this?")],
        "text, image, text": [txt("First image"), img(a), txt("what is in it?")],
        "two images": [txt("Compare"), img(a), txt("and"), img(b), txt("please.")],
    }
    results = []
    for name, content in shapes.items():
        messages = [{"role": "user", "content": content}]
        ref_prompt = encode_messages(messages, thinking_mode="chat")
        if isinstance(ref_prompt, tuple):
            ref_prompt = ref_prompt[0]
        ref = tok.encode(ref_prompt, add_special_tokens=False)
        got = post("/tokenize", {"model": MODEL, "messages": messages,
                                 "chat_template_kwargs": {"thinking": False},
                                 "add_generation_prompt": True})["tokens"]
        collapsed = [t for i, t in enumerate(got)
                     if not (t == IMAGE_ID and i > 0 and got[i - 1] == IMAGE_ID)]
        same = collapsed == ref
        results.append({"shape": name, "same": same, "ref_tokens": len(ref),
                        "vllm_tokens": len(got),
                        "image_positions": sum(t == IMAGE_ID for t in got)})
        if not same:
            results[-1]["ref"] = tok.decode(ref)
            results[-1]["vllm"] = tok.decode(collapsed)
        print(f"[{'PASS' if same else 'FAIL'}] parity {name}: {results[-1]}")
    return results


# 2. Sanity ---------------------------------------------------------------------------
def sanity() -> list[dict]:
    root = pathlib.Path(CKPT, "inference/examples/images")
    carrots, corn = (root / "carrots.jpeg").read_bytes(), (root / "corn.jpeg").read_bytes()
    cases = [
        ([img(data_url(carrots)), txt("Which vegetable is this? One word.")], [["carrot"]]),
        ([img(data_url(corn)), txt("Which vegetable is this? One word.")], [["corn", "maize"]]),
        ([txt("First image:"), img(data_url(carrots)), txt("Second image:"),
          img(data_url(corn)), txt("Name the food in each image, in order.")],
         [["carrot"], ["corn", "maize"]]),
    ]
    out = []
    for content, want in cases:
        answer = chat(content, 64)
        ok = all(any(w in answer.lower() for w in group) for group in want)
        out.append({"want": want, "answer": answer[:200], "ok": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] sanity {want}: {answer[:120]!r}")
    return out, [carrots, corn]


# 3. CV-Bench --------------------------------------------------------------------------
def cv_bench() -> dict:
    files = sorted(glob.glob(f"{HF}/datasets--nyu-visionx--CV-Bench/snapshots/*/test_*d.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rng = random.Random(0)
    by_task = collections.defaultdict(list)
    for i, task in enumerate(df["task"]):
        by_task[task].append(i)
    per = max(1, N // len(by_task))
    rows = [i for task in sorted(by_task) for i in rng.sample(by_task[task], min(per, len(by_task[task])))]

    def one(i):
        r = df.iloc[i]
        prompt = r["prompt"] + "\nAnswer with the option's letter from the given choices directly."
        answer = chat([img(data_url(r["image"]["bytes"])), txt(prompt)], 16)
        m = re.search(r"\(?([A-F])\)?", answer.strip())
        got = f"({m.group(1)})" if m else ""
        return {"task": r["task"], "type": r["type"], "ok": got == r["answer"],
                "answer": answer[:40], "gold": r["answer"]}

    t = time.time()
    with cf.ThreadPoolExecutor(CONCURRENCY) as pool:
        res = list(pool.map(one, rows))
    tasks = collections.defaultdict(list)
    for r in res:
        tasks[f"{r['type']} {r['task']}"].append(r["ok"])
    summary = {"n": len(res), "accuracy": sum(r["ok"] for r in res) / len(res),
               "by_task": {k: round(sum(v) / len(v), 3) for k, v in sorted(tasks.items())},
               "seconds": round(time.time() - t, 1)}
    print(f"CV-Bench {summary}")
    return {"summary": summary, "items": res}


# 4. DocVQA ----------------------------------------------------------------------------
def anls(pred: str, golds: list[str], tau: float = 0.5) -> float:
    def lev(a: str, b: str) -> int:
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    p = " ".join(pred.lower().strip().rstrip(".").split())
    best = 0.0
    for g in golds:
        g = " ".join(g.lower().strip().split())
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def docvqa() -> dict:
    f = glob.glob(f"{HF}/datasets--lmms-lab--DocVQA/snapshots/*/DocVQA/validation-00000-of-00006.parquet")[0]
    df = pd.read_parquet(f)
    rows = random.Random(0).sample(range(len(df)), min(N, len(df)))

    def one(i):
        r = df.iloc[i]
        golds = r["answers"]
        golds = list(golds) if not isinstance(golds, str) else ast.literal_eval(golds)
        prompt = r["question"] + "\nAnswer the question using a single word or phrase."
        answer = chat([img(data_url(r["image"]["bytes"])), txt(prompt)], 64)
        return {"q": r["question"][:80], "answer": answer[:80], "gold": golds[:3],
                "anls": anls(answer, golds)}

    t = time.time()
    with cf.ThreadPoolExecutor(CONCURRENCY) as pool:
        res = list(pool.map(one, rows))
    summary = {"n": len(res), "anls": round(sum(r["anls"] for r in res) / len(res), 4),
               "seconds": round(time.time() - t, 1)}
    print(f"DocVQA {summary}")
    return {"summary": summary, "items": res}


sanity_res, examples = sanity()
report = {"parity": parity(examples), "sanity": sanity_res}
report["cv_bench"] = cv_bench()
report["docvqa"] = docvqa()
pathlib.Path(OUT).write_text(json.dumps(report, indent=1, ensure_ascii=False))
print("VISION_SUMMARY " + json.dumps({
    "parity_ok": sum(r["same"] for r in report["parity"]), "parity_n": len(report["parity"]),
    "sanity_ok": sum(r["ok"] for r in report["sanity"]), "sanity_n": len(report["sanity"]),
    "cv_bench": round(report["cv_bench"]["summary"]["accuracy"], 4),
    "docvqa_anls": report["docvqa"]["summary"]["anls"]}))
