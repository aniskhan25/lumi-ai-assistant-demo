"""Tool calling and reasoning through the OpenAI API of a running server started with
--tokenizer-mode mistral --enable-auto-tool-choice --tool-call-parser mistral
--reasoning-parser mistral (adapted from V4.1's repro/deepseek_v41_gfx90a/tool_call_check.py).

  python tool_call_check.py http://127.0.0.1:8000 mistral-large-4

Checks, each streamed and not: a tool call with valid JSON arguments, parallel calls, the
answer after a tool result, tool_choice required / named, reasoning kept out of content,
and thinking off (reasoning_effort "none"; the Mistral tokenizer refuses
chat_template_kwargs). Then reasoning_effort low / medium / high are accepted and low
thinks no more than high. Prints one line per check and TOOL_SUMMARY {...}; exits 1 if a
required check fails."""
import json
import sys
import urllib.request

BASE, MODEL = sys.argv[1].rstrip("/"), sys.argv[2]
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Current local time in a time zone.",
        "parameters": {"type": "object", "properties": {
            "timezone": {"type": "string", "description": "IANA name, e.g. Europe/Helsinki"}},
            "required": ["timezone"]}}},
]
LEAKS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")
results = []


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.loads(resp.read())
    return resp


def chat(messages, stream=False, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": 4096, "temperature": 0.6,
            "stream": stream, **kw}
    if not stream:
        r = post("/v1/chat/completions", body)
        ch = r["choices"][0]
        m = ch["message"]
        return {"content": m.get("content") or "",
                "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
                "tool_calls": [{"id": t.get("id"), "name": t["function"]["name"],
                                "arguments": t["function"]["arguments"]}
                               for t in (m.get("tool_calls") or [])],
                "finish": ch["finish_reason"]}
    out = {"content": "", "reasoning": "", "calls": {}, "finish": None}
    for raw in post("/v1/chat/completions", body, stream=True):
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        if not ev.get("choices"):
            continue
        ch = ev["choices"][0]
        d = ch.get("delta", {})
        out["content"] += d.get("content") or ""
        out["reasoning"] += d.get("reasoning") or d.get("reasoning_content") or ""
        for t in d.get("tool_calls") or []:
            c = out["calls"].setdefault(t["index"], {"id": None, "name": "", "arguments": ""})
            c["id"] = t.get("id") or c["id"]
            f = t.get("function") or {}
            c["name"] += f.get("name") or ""
            c["arguments"] += f.get("arguments") or ""
        out["finish"] = ch.get("finish_reason") or out["finish"]
    out["tool_calls"] = [out["calls"][i] for i in sorted(out["calls"])]
    return out


def check(name, ok, detail, required=True):
    results.append((name, bool(ok), required))
    print(f"[{'PASS' if ok else ('FAIL' if required else 'warn')}] {name}: {detail}", flush=True)


def args_of(call):
    try:
        return json.loads(call["arguments"])
    except (json.JSONDecodeError, TypeError):
        return None


def clean(r):
    return not any(s in r["content"] for s in LEAKS)


WEATHER = [{"role": "user", "content": "What is the weather in Helsinki right now, in celsius?"}]
for stream in (False, True):
    tag = "stream" if stream else "plain"
    try:
        r = chat(WEATHER, stream, tools=TOOLS)
        calls = r["tool_calls"]
        a = args_of(calls[0]) if calls else None
        check(f"{tag}: tool call", calls and calls[0]["name"] == "get_weather" and a
              and "helsinki" in str(a.get("city", "")).lower() and r["finish"] == "tool_calls"
              and calls[0]["id"] and clean(r),
              f"finish={r['finish']} calls={[(c['name'], c['arguments']) for c in calls]} "
              f"reasoning={len(r['reasoning'])} chars content={r['content'][:80]!r}")

        r = chat([{"role": "user", "content": "Compare the weather in Helsinki and in Tampere "
                   "right now. Look up both cities."}], stream, tools=TOOLS)
        names = [(c["name"], (args_of(c) or {}).get("city")) for c in r["tool_calls"]]
        check(f"{tag}: parallel calls", len(r["tool_calls"]) >= 2
              and all(args_of(c) for c in r["tool_calls"]), f"{names}", required=False)

        r1 = chat(WEATHER, False, tools=TOOLS)
        if r1["tool_calls"]:
            c = r1["tool_calls"][0]
            msgs = WEATHER + [
                {"role": "assistant", "content": r1["content"] or None,
                 "reasoning": r1["reasoning"],
                 "tool_calls": [{"id": c["id"], "type": "function",
                                 "function": {"name": c["name"], "arguments": c["arguments"]}}]},
                {"role": "tool", "tool_call_id": c["id"],
                 "content": json.dumps({"city": "Helsinki", "temperature": -7, "unit": "celsius",
                                        "conditions": "light snow"})}]
            r = chat(msgs, stream, tools=TOOLS)
            check(f"{tag}: answer after tool result", not r["tool_calls"] and "-7" in r["content"]
                  and r["finish"] == "stop" and clean(r),
                  f"finish={r['finish']} content={r['content'][:120]!r}")
        else:
            check(f"{tag}: answer after tool result", False, "no tool call to answer")

        r = chat([{"role": "user", "content": "Say hello."}], stream, tools=TOOLS,
                 tool_choice="required")
        check(f"{tag}: tool_choice required", r["tool_calls"] and all(args_of(c) for c in r["tool_calls"]),
              f"calls={[(c['name'], c['arguments']) for c in r['tool_calls']]} "
              f"content={r['content'][:60]!r}")

        r = chat(WEATHER, stream, tools=TOOLS,
                 tool_choice={"type": "function", "function": {"name": "get_time"}})
        check(f"{tag}: tool_choice named", r["tool_calls"] and r["tool_calls"][0]["name"] == "get_time"
              and args_of(r["tool_calls"][0]) is not None,
              f"calls={[(c['name'], c['arguments']) for c in r['tool_calls']]}")

        r = chat([{"role": "user", "content": "What is 17 * 23? Reply with the number only."}], stream)
        check(f"{tag}: reasoning separated", r["reasoning"] and "391" in r["content"] and clean(r),
              f"reasoning={len(r['reasoning'])} chars content={r['content'][:60]!r}")

        # Optional: whether the checkpoint honours "none" is the model's business; the
        # server must accept it and keep the answer clean.
        r = chat([{"role": "user", "content": "What is 17 * 23? Reply with the number only."}], stream,
                 reasoning_effort="none")
        check(f"{tag}: thinking off", not r["reasoning"] and "391" in r["content"] and clean(r),
              f"reasoning={len(r['reasoning'])} chars content={r['content'][:60]!r}",
              required=False)

        r = chat(WEATHER, stream, tools=TOOLS, reasoning_effort="none")
        check(f"{tag}: tool call, thinking off", r["tool_calls"] and args_of(r["tool_calls"][0])
              and clean(r),
              f"calls={[(c['name'], c['arguments']) for c in r['tool_calls']]} "
              f"reasoning={len(r['reasoning'])} chars content={r['content'][:60]!r}",
              required=False)
    except Exception as e:  # noqa: BLE001
        check(f"{tag}: request", False, f"{type(e).__name__}: {e}")

# reasoning_effort: accepted at each level the checkpoint's template knows (low / medium /
# high, default high); low should not think longer than high on the same question.
QUESTION = [{"role": "user", "content": "A train leaves at 09:40 and arrives at 13:05. "
             "How many minutes is the trip? Reply with the number only."}]
lengths = {}
for effort in ("low", "medium", "high"):
    try:
        r = chat(QUESTION, False, reasoning_effort=effort, temperature=0.0)
        lengths[effort] = len(r["reasoning"])
        check(f"effort {effort}", "205" in r["content"] and clean(r),
              f"reasoning={lengths[effort]} chars content={r['content'][:40]!r}")
    except Exception as e:  # noqa: BLE001
        check(f"effort {effort}", False, f"{type(e).__name__}: {e}")
if {"low", "high"} <= lengths.keys():
    check("effort low <= high", lengths["low"] <= lengths["high"], f"{lengths}", required=False)

req = [r for r in results if r[2]]
print("TOOL_SUMMARY " + json.dumps({"passed": sum(ok for _, ok, _ in req), "required": len(req),
                                     "optional_passed": sum(ok for _, ok, r in results if not r),
                                     "optional": sum(1 for r in results if not r[2])}))
sys.exit(0 if all(ok for _, ok, _ in req) else 1)
