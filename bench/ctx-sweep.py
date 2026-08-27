# Context-length sweep for qwen3.8-flash-next-fp8 on vLLM.
#
# For each prompt size: one streaming request (unique prefix defeats the
# prefix cache), measuring TTFT (= prefill wall) and decode tok/s, while a
# sampler thread records per-GPU power draw, memory clock, and VRAM at 1 Hz
# so each phase can be attributed.
import json
import threading
import subprocess
import time
import urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "qwen3.8-flash-next-fp8"
SENT = "The quick brown fox jumps over the lazy dog. "
SIZES = [(200, "2k"), (1600, "16k"), (4800, "48k"), (9600, "96k"),
         (19100, "192k"), (24900, "250k")]
OUT_TOKENS = 400

samples = []
stop = threading.Event()


def sampler():
    while not stop.is_set():
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,power.draw,clocks.mem,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        now = time.time()
        for line in r.stdout.strip().splitlines():
            idx, pw, mc, mu = [x.strip() for x in line.split(",")]
            if int(idx) < 2:
                samples.append((now, int(idx), float(pw), int(mc), int(mu)))
        stop.wait(1.0)


def phase_stats(t0, t1):
    out = {}
    for gpu in (0, 1):
        rows = [(p, m, u) for (t, g, p, m, u) in samples
                if g == gpu and t0 <= t <= t1]
        if rows:
            out[gpu] = {
                "power_mean": round(sum(r[0] for r in rows) / len(rows), 1),
                "power_max": max(r[0] for r in rows),
                "mem_clock": max(r[1] for r in rows),
                "vram_mib": max(r[2] for r in rows),
            }
    return out


def run_one(i, sentences, label):
    prompt = (f"RUN-{i}-{label} " + SENT * sentences
              + " Summarize the text above in a few sentences.")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": OUT_TOKENS, "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": "low"}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    t_first = None
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            payload = json.loads(line[5:])
            if payload.get("usage"):
                usage = payload["usage"]
            ch = (payload.get("choices") or [{}])
            d = ch[0].get("delta", {}) if ch else {}
            if t_first is None and (d.get("content") or d.get("reasoning")
                                    or d.get("reasoning_content")):
                t_first = time.time()
    t_end = time.time()
    ptok = usage["prompt_tokens"]
    ctok = usage["completion_tokens"]
    ttft = t_first - t0
    decode = (ctok - 1) / (t_end - t_first)
    prefill_rate = ptok / ttft
    return {
        "label": label, "prompt_tokens": ptok, "completion_tokens": ctok,
        "ttft_s": round(ttft, 2), "prefill_tok_s": round(prefill_rate),
        "decode_tok_s": round(decode, 1),
        "prefill_gpu": phase_stats(t0, t_first),
        "decode_gpu": phase_stats(t_first, t_end),
    }


th = threading.Thread(target=sampler, daemon=True)
th.start()
results = []
for i, (sentences, label) in enumerate(SIZES):
    res = run_one(i, sentences, label)
    results.append(res)
    print(json.dumps(res), flush=True)
stop.set()
th.join(timeout=3)
with open("/tmp/ctx_sweep_results.json", "w") as f:
    json.dump(results, f, indent=1)
print("SWEEP DONE")
