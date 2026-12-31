"""Vision checks of a served Mistral 5 Nano (VISION=1) through the OpenAI chat API.

    python vision_eval.py <base url> <model name> <out.json> [N]

1. Sanity on generated images: read 8 numbers (4 small, 4 large images; gate 7/8), name a
   colour and a shape, two images in order (gate: both). Each reports its image's prompt tokens against mistral_common's
   count for Pixtral: ceil(h/28) rows x (ceil(w/28) + 1 break/end), after scaling the
   longer side to at most 1540 px.
2. CV-Bench (2D + 3D, N items stratified by task): multiple choice, exact letter.
3. DocVQA validation shard 0 (N items): ANLS against the reference answers.
reasoning_effort low (Nano refuses "none"), temperature 0, 32 requests at a time. Taken from
the DeepSeek-V4.1 vision checks (repro/deepseek_v41_vision/vision_eval.py on the V4.1
branches); its prompt-parity part needs a reference encoder that Nano's checkpoint lacks
(vLLM's Mistral tokenizer mode is mistral_common itself).
"""

import ast
import base64
import collections
import concurrent.futures as cf
import glob
import io
import json
import math
import os
import pathlib
import random
import re
import sys
import time
import urllib.request

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE, MODEL, OUT = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 200
HF = os.environ.get("HF_HUB_CACHE", f"/scratch/project_462000131/{os.environ['USER']}/hf-cache/hub")
CONCURRENCY = 32
MAX_SIDE, TOKEN_PX = 1540, 28  # params.json vision_encoder: image_size, patch 14 x merge 2


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"{BASE}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def data_url(raw: bytes) -> str:
    kind = "png" if raw[:4] == b"\x89PNG" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode()


def chat_full(content: list, max_tokens: int = 2048) -> dict:
    return post("/v1/chat/completions", {
        "model": MODEL, "max_tokens": max_tokens, "temperature": 0,
        "reasoning_effort": "low", "messages": [{"role": "user", "content": content}]})


def chat(content: list, max_tokens: int = 2048) -> str:
    return chat_full(content, max_tokens)["choices"][0]["message"]["content"] or ""


def img(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def txt(text: str) -> dict:
    return {"type": "text", "text": text}


def png(w: int, h: int, draw) -> bytes:
    im = Image.new("RGB", (w, h), "white")
    draw(ImageDraw.Draw(im), w, h)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def number(text: str, size: int):
    def draw(d, w, h):
        d.text((w // 10, h // 4), text, fill="black", font=ImageFont.load_default(size=size))
    return draw


def shape(kind: str, colour: str):
    def draw(d, w, h):
        box = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
        if kind == "circle":
            d.ellipse(box, fill=colour)
        elif kind == "square":
            d.rectangle(box, fill=colour)
        else:
            d.polygon([(w // 2, h // 4), (w // 4, 3 * h // 4), (3 * w // 4, 3 * h // 4)], fill=colour)
    return draw


def expected_tokens(w: int, h: int) -> int:
    scale = min(1.0, MAX_SIDE / max(w, h))
    rows, cols = math.ceil(h * scale / TOKEN_PX), math.ceil(w * scale / TOKEN_PX)
    return rows * (cols + 1)


# 1. Sanity ---------------------------------------------------------------------------
def sanity() -> list[dict]:
    base_tokens = chat_full([txt("Hi.")], 1)["usage"]["prompt_tokens"]
    read = "What number is written in the image? Reply with the number only."
    cases = [  # (images as (w, h, draw), question, groups of accepted words, in order)
        # Reading: 4 numbers small (600 x 300, unscaled) and 4 large (3000 x 2000, scaled
        # down to 1540 px), gated at 7 of 8 (one misread digit is a model slip, not a fault).
        *[([(600, 300, number(n, 120))], read, [[n]]) for n in ("48213", "90376", "15824", "63057")],
        *[([(3000, 2000, number(n, 600))], read, [[n]]) for n in ("70591", "28640", "51937", "84162")],
        # Colour, shape and image order: all must pass.
        ([(400, 400, shape("circle", "red"))], "What colour is the shape, and what shape is "
         "it? Two words.", [["red"], ["circle"]]),
        ([(400, 400, shape("square", "blue")), (400, 400, shape("triangle", "green"))],
         "Name the colour of the shape in each image, in order.", [["blue"], ["green"]]),
    ]
    out = []
    for images, question, want in cases:
        content = [img(data_url(png(w, h, d))) for w, h, d in images] + [txt(question)]
        r = chat_full(content)
        answer = (r["choices"][0]["message"]["content"] or "").lower()
        pos = [min((answer.find(w) for w in group if w in answer), default=-1) for group in want]
        ok = all(p >= 0 for p in pos) and pos == sorted(pos)
        # The text-only request ("Hi.") shares the template; the rest of the difference is
        # the question's own tokens, so compare the image span loosely.
        expect = sum(expected_tokens(w, h) for w, h, _ in images)
        got = r["usage"]["prompt_tokens"] - base_tokens
        out.append({"kind": "read" if question == read else "scene", "want": want,
                    "answer": answer[:200], "ok": ok,
                    "image_tokens_expected": expect, "prompt_tokens_over_text": got})
        print(f"[{'PASS' if ok else 'FAIL'}] sanity {want}: {answer[:100]!r} "
              f"(image tokens ~{expect}, prompt +{got})", flush=True)
    return out


# 2. CV-Bench --------------------------------------------------------------------------
def letter(answer: str) -> str:
    a = answer.strip()
    m = re.search(r"\(([A-F])\)", a) or re.match(r"([A-F])\b", a) or re.search(r"\b([A-F])\b", a)
    return f"({m.group(1)})" if m else ""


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
        answer = chat([img(data_url(r["image"]["bytes"])), txt(prompt)])
        return {"task": r["task"], "type": r["type"], "ok": letter(answer) == r["answer"],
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
    print(f"CV-Bench {summary}", flush=True)
    return {"summary": summary, "items": res}


# 3. DocVQA ----------------------------------------------------------------------------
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
        answer = chat([img(data_url(r["image"]["bytes"])), txt(prompt)])
        return {"q": r["question"][:80], "answer": answer[:80], "gold": golds[:3],
                "anls": anls(answer, golds)}

    t = time.time()
    with cf.ThreadPoolExecutor(CONCURRENCY) as pool:
        res = list(pool.map(one, rows))
    summary = {"n": len(res), "anls": round(sum(r["anls"] for r in res) / len(res), 4),
               "seconds": round(time.time() - t, 1)}
    print(f"DocVQA {summary}", flush=True)
    return {"summary": summary, "items": res}


report = {"sanity": sanity()}
if N > 0:
    report["cv_bench"] = cv_bench()
    report["docvqa"] = docvqa()
pathlib.Path(OUT).write_text(json.dumps(report, indent=1, ensure_ascii=False))
reads = [r["ok"] for r in report["sanity"] if r["kind"] == "read"]
scenes = [r["ok"] for r in report["sanity"] if r["kind"] == "scene"]
print("VISION_SUMMARY " + json.dumps({
    "read_ok": sum(reads), "read_n": len(reads), "scene_ok": sum(scenes), "scene_n": len(scenes),
    "sanity_pass": sum(reads) >= len(reads) - 1 and all(scenes),
    "cv_bench": round(report["cv_bench"]["summary"]["accuracy"], 4) if N > 0 else None,
    "docvqa_anls": report["docvqa"]["summary"]["anls"] if N > 0 else None}))
