"""Capture or compare greedy outputs for the packed-KV A/B.

usage: python kv_ab.py capture|compare <path>
Same prompts, temperature 0, same max_tokens: the packed build must reproduce the
FP32 text exactly or the packing is not lossless end to end.
"""
import json
import sys
import time
import urllib.request

API = "http://192.168.1.101:8000/v1/chat/completions"
MODEL = "deepseek-v4.1-flash"

FILLER = " ".join(
    "kernel register vector matrix tensor scalar buffer stream shard replica segment".split()
) * 6

PROMPTS = {
    "short": "Reply with exactly one sentence about the number seven.",
    "ctx4k": FILLER + "\n\nNow reply with exactly one sentence naming the first word of the text above.",
    "toolish": "Return only a JSON object {\"op\":\"edit\",\"path\":\"a.py\",\"old\":\"x\",\"new\":\"y\"} and nothing else.",
}


def ask(prompt, max_tokens=128):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(API, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as res:
        payload = json.loads(res.read().decode())
    msg = payload["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish": payload["choices"][0].get("finish_reason"),
        "usage": payload.get("usage", {}),
    }


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "capture":
        out = {}
        for name, prompt in PROMPTS.items():
            t0 = time.time()
            out[name] = ask(prompt)
            print("%-8s %6.1fs  content=%d chars" % (name, time.time() - t0, len(out[name]["content"])))
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print("captured ->", path)
        return 0
    ref = json.load(open(path, encoding="utf-8"))
    # The first request after a restart can differ by a token from the warm
    # steady state; burn one request so the gate measures the model, not warm-up.
    ask("Reply with the single word: ready.", max_tokens=8)
    now = {}
    for name, prompt in PROMPTS.items():
        now[name] = ask(prompt)
        print("%-8s computed" % name)
    bad = 0
    for name in PROMPTS:
        same = ref[name]["content"] == now[name]["content"]
        badge = "MATCH" if same else "DIFF "
        print("%s %-8s ref=%r now=%r" % (badge, name,
                                         ref[name]["content"][:60], now[name]["content"][:60]))
        if not same:
            bad += 1
    print("VERDICT:", "IDENTICAL" if bad == 0 else "%d/%d differ" % (bad, len(PROMPTS)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
