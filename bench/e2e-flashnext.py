#!/usr/bin/env python3
"""End-to-end throughput, measured the way that cannot flatter a slow engine.

    ./e2e-flashnext.py <base_url> <model> [reps] [concurrency]

The streaming benchmark divides generated tokens by (wall - TTFT). That is the
right measure when TTFT is small, but vLLM in eager mode took 12.7 s to first
token here, which shrank the denominator until it reported 2376 tok/s -- faster
than the hardware can possibly decode. So this measures whole-request wall time
instead: tokens out over seconds elapsed, prefill included. It is the number a
caller actually waits for, and it is directly comparable across engines.

TTFT is reported separately from a streaming probe so a slow prefill shows up as
itself rather than hiding inside a decode figure.
"""
import json, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = sys.argv[1]
MODEL = sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
CONC = int(sys.argv[4]) if len(sys.argv) > 4 else 1

PROMPT = ("Write a Python function that parses a Cisco IOS `show ip bgp summary` "
          "output into a list of dicts. Include error handling.")


def post(body, timeout=1800):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ttft_probe(effort):
    body = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 600, "stream": True, "reasoning_effort": effort}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            ch = (json.loads(p).get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                return time.time() - t0
    return None


def run(effort):
    def one(_):
        t0 = time.time()
        d = post({"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
                  "max_tokens": 600, "reasoning_effort": effort})
        return d["usage"]["completion_tokens"], time.time() - t0

    if CONC == 1:
        rows = [one(0) for _ in range(REPS)]
        rates = [t / w for t, w in rows]
        return statistics.median(rates), sum(t for t, _ in rows) / sum(w for _, w in rows)
    start = time.time()
    with ThreadPoolExecutor(max_workers=CONC) as ex:
        rows = list(ex.map(one, range(CONC)))
    wall = time.time() - start
    return sum(t for t, _ in rows) / wall, sum(t for t, _ in rows) / wall


print(f"{MODEL} at {BASE}  reps={REPS} concurrency={CONC}")
for effort in ["low", "medium", "xhigh"]:
    try:
        run(effort)                                     # warm-up
        med, agg = run(effort)
        t = ttft_probe(effort)
        ts = f"{t*1000:7.0f} ms" if t else "     n/a"
        label = "e2e tok/s" if CONC == 1 else "aggregate tok/s"
        print(f"  effort={effort:7s} {label} {med:7.1f}   TTFT {ts}")
    except Exception as e:
        print(f"  effort={effort:7s} FAILED: {type(e).__name__}: {e}")
