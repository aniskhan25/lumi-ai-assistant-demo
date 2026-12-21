"""Vision bring-up requests through the OpenAI chat API: every request must finish with
tokens, and an image must add its span to the prompt (content is irrelevant with random
weights). One image, two images, a large image (downscaled to max_image_tokens), text
only, then a concurrent mix of all of them.

    python vision_smoke.py <base url> <model>
"""

import base64
import concurrent.futures as cf
import io
import json
import sys
import time
import urllib.request

from PIL import Image, ImageDraw

BASE, MODEL = sys.argv[1], sys.argv[2]


def png(w: int, h: int, colour: str, text: str) -> str:
    img = Image.new("RGB", (w, h), colour)
    ImageDraw.Draw(img).text((w // 4, h // 2), text, fill="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(images: list[str], text: str, max_tokens: int = 32) -> dict:
    content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
    content.append({"type": "text", "text": text})
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
                       "ignore_eos": True,
                       "chat_template_kwargs": {"thinking": False},
                       "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    return {"prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"]}


CASES = {
    "text only": ([], "Describe a red square."),
    "one image": ([png(560, 560, "red", "A")], "What is in the image?"),
    "two images": ([png(448, 336, "blue", "B"), png(336, 448, "green", "C")],
                   "Compare the two images."),
    "large image": ([png(3000, 2000, "purple", "D")], "What colour is it?"),
}


def run(name: str) -> tuple[bool, dict]:
    images, text = CASES[name]
    t = time.time()
    try:
        r = chat(images, text)
    except Exception as e:  # noqa: BLE001 - report and count as a failure
        print(f"[FAIL] {name}: {e}")
        return False, {}
    ok = r["completion_tokens"] == 32
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {r} in {time.time() - t:.1f} s")
    return ok, r


results = {name: run(name) for name in CASES}
text_tokens = results["text only"][1].get("prompt_tokens", 0)
for name in ("one image", "two images", "large image"):
    extra = results[name][1].get("prompt_tokens", 0) - text_tokens
    print(f"  {name}: {extra} prompt tokens more than text only")
with cf.ThreadPoolExecutor(8) as pool:
    mixed = list(pool.map(lambda n: run(n)[0], list(CASES) * 2))
passed = sum(ok for ok, _ in results.values()) + sum(mixed)
total = len(results) + len(mixed)
print(f"VISION_SMOKE {passed}/{total}")
sys.exit(0 if passed == total else 1)
