#!/usr/bin/env python3
"""Qualification checks for Qwen3.8-Flash-Next: tool calling and concurrency.

    ./qual-flashnext.py [base_url] [concurrency]

Throughput alone does not qualify a serving config. Tool calling is what agent
work actually depends on, and it is exactly what a mis-resolved parser breaks
quietly -- the model emits a perfectly good call and the server hands back prose.
This model always thinks, so the final turn can put text in reasoning_content
rather than content; print both so a bare None does not read as a failure.
"""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000"
CONC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
MODEL = "qwen3.8-flash-next"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The city name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}]


def post(body, timeout=900):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


print("=== tool calling ===")
d = post({
    "model": MODEL,
    "messages": [{"role": "user", "content": "What's the weather in Beijing? Use the tool."}],
    "tools": TOOLS,
    "max_tokens": 800,
})
msg = d["choices"][0]["message"]
calls = msg.get("tool_calls")
if calls:
    for c in calls:
        fn = c["function"]
        print(f"  PASS  tool_calls -> {fn['name']}({fn['arguments']})")
else:
    print("  FAIL  no tool_calls")
    print("        content:  ", (msg.get("content") or "")[:200])
    print("        reasoning:", (msg.get("reasoning_content") or "")[:200])

print(f"\n=== concurrency: {CONC} streams ===")
PROMPT = ("Write a Python function that parses a Cisco IOS `show ip bgp summary` "
          "output into a list of dicts. Include error handling.")


def one(_):
    t0 = time.time()
    d = post({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 600,
    })
    return d["usage"]["completion_tokens"], time.time() - t0


start = time.time()
with ThreadPoolExecutor(max_workers=CONC) as ex:
    rows = list(ex.map(one, range(CONC)))
wall = time.time() - start
total = sum(t for t, _ in rows)
print(f"  aggregate {total/wall:7.1f} tok/s across {CONC} streams "
      f"({total} tokens in {wall:.1f}s)")
print(f"  per-stream {sum(t/w for t, w in rows)/len(rows):6.1f} tok/s median-ish")
