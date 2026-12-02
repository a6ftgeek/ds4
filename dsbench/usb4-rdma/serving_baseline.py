#!/usr/bin/env python3
"""Serving baseline: cold prefill TTFT and warm decode t/s over the HTTP API.

Stdlib only, so it runs anywhere Python 3 does. Designed to match the rows
recorded in docs/PERFORMANCE.md: three fixed prompts, temperature 0,
max_tokens 160, rate = completion_tokens / wall.

    DS4_API=http://192.168.1.101:8000/v1/chat/completions \
    DS4_MODEL=deepseek-v4.1-flash \
        python3 serving_baseline.py

Two numbers to read carefully:

* cold-4K TTFT is measured on a prompt whose prefix cannot be cached (a unique
  probe id is appended), so it pays a real prefill.
* warm decode uses the same three prompts as the historical rows. The engine
  keeps one live KV checkpoint per session, so a warm run must be the
  immediately next request, not an interleaved one.

A 1M-context slot costs about 6 GiB of KV plus per-session workspace, so do not
point this at a serving instance that is busy with something you care about.
"""
import json
import os
import time
import urllib.request
import uuid

API = os.environ.get("DS4_API", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("DS4_MODEL", "deepseek-v4.1-flash")
MAX_TOKENS = int(os.environ.get("DS4_MAX_TOKENS", "160"))

CODE = """def normalise_rows(rows, width):
    out = []
    for r in rows:
        acc = 0.0
        for i in range(width):
            acc += r[i]
        out.append(acc / width)
    return out

"""

PROMPTS = {
    "free-form": "Name three prime numbers above 100, then stop.",
    "code-repeat": ("Here is a function:\n\n" + CODE +
                    "Rewrite it exactly as given, twice, in one code block. Do not comment."),
    "quote-repeat": ("Copy this sentence back to me verbatim, then repeat it once more: "
                     "\"The ring all-reduce pairs the peer's kth send with our kth posted receive.\""),
}

# Unique filler so the prefix cache cannot help.
WORDS = ("kernel register vector matrix tensor scalar buffer stream shard replica segment "
         "latency fabric barrier reduction partial quantised expert attention layer").split()
FILLER = " ".join(WORDS * 120)
PROMPT_4K = FILLER + "\n\n" + "Unique probe id %s. Reply with exactly one word." % uuid.uuid4().hex


def ask(content, max_tokens, stream=False):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0, "stream": stream}
    data = json.dumps(body).encode()
    req = urllib.request.Request(API, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as res:
        if not stream:
            payload = json.loads(res.read().decode())
            wall = time.time() - t0
            usage = payload.get("usage", {})
            return usage.get("completion_tokens") or 0, wall, wall
        ttft = None
        final = None
        for raw in res:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except ValueError:
                continue
            if ttft is None and obj.get("choices"):
                ttft = time.time() - t0
            final = obj
        wall = time.time() - t0
        usage = (final or {}).get("usage", {})
        return usage.get("completion_tokens") or 0, wall, ttft or wall


def main():
    print("api:   %s" % API)
    print("model: %s" % MODEL)
    print()

    # warm-up: not measured
    ask("Reply with the single word: ready.", 8)

    toks, wall, ttft = ask(PROMPT_4K, 4, stream=True)
    print("cold-4K    ttft=%.1fs  prompt_chars=%d" % (ttft, len(PROMPT_4K)))
    print()
    print("%-12s %5s %8s %8s" % ("prompt", "tok", "wall_s", "t/s"))
    rows = []
    for name, prompt in PROMPTS.items():
        t, w, _ = ask(prompt, MAX_TOKENS)
        rows.append((name, t, w, t / w if w else 0))
        print("%-12s %5d %8.2f %8.2f" % (name, t, w, t / w if w else 0))
    if rows:
        print("mean decode t/s: %.2f" % (sum(r[3] for r in rows) / len(rows)))


if __name__ == "__main__":
    main()
