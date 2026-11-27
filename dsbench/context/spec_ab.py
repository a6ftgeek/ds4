"""Speculative-decode A/B driver for the ds4 cluster (run on node1).

Each run: set the engine env through the launcher's ENVV passthrough, restart the
unit, verify the engine really received it, warm up, then measure decode and
acceptance on a fixed prompt set. Results land in a JSON per label so runs are
directly comparable.

  python3 dsbench/context/spec_ab.py run --label off        --env ""
  python3 dsbench/context/spec_ab.py run --label ffn-gate   --env "DS4_NGRAM_DRAFT=1 DS4_VERIFY_BATCH_FFN_GATE=1"
  python3 dsbench/context/spec_ab.py run --label both-gates --env "DS4_NGRAM_DRAFT=1 DS4_VERIFY_BATCH_FFN_GATE=1 DS4_VERIFY_BATCH_ATTN_GATE=1"
  python3 dsbench/context/spec_ab.py compare off ffn-gate both-gates

Notes that cost time to learn:
  * engine env MUST go through ENVV and the whole value MUST be quoted, or systemd
    splits it and only the first VAR=value reaches the container;
  * the first request after a restart can differ from the warm state, so every run
    burns one request before measuring;
  * the server only speculates when draft_tokens > 1, which the launcher's
    --mtp-draft now supplies unconditionally.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

API = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "deepseek-v4.1-fast".replace("fast", "flash")
OUT = "/home/node_one/dev/ds4-v41-pp/src/dsbench/context/spec-ab"
DROPIN = "/etc/systemd/system/ds4-tp4.service.d/95-spec-ab.conf"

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


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def engine_env():
    pid = sh("pgrep -x ds4-server | head -1").stdout.strip()
    if not pid:
        return ""
    with open("/proc/%s/environ" % pid, "rb") as fh:
        raw = fh.read().split(b"\0")
    return " ".join(p.decode(errors="replace") for p in raw if p.startswith(b"DS4_"))


def wait_ready(timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if sh("curl -sf -o /dev/null -m 2 http://127.0.0.1:8000/v1/models").returncode == 0:
            return True
        time.sleep(5)
    return False


def ask(content, max_tokens):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    out = json.loads(urllib.request.urlopen(req, timeout=1800).read().decode())
    wall = time.time() - t0
    usage = out.get("usage", {})
    toks = usage.get("completion_tokens") or 0
    return toks, wall


def accept_stats(since_s):
    cmd = ("journalctl -u ds4-tp4 --since '-%ds' --no-pager | grep 'V4.1 DSpark proposed'" % since_s)
    lines = sh(cmd).stdout.strip().splitlines()
    props, accepts, verifies = [], [], []
    for ln in lines:
        m = re.search(r"proposed=(\d+) accepted=(\d+).*verify=([0-9.]+) ms", ln)
        if m:
            props.append(int(m.group(1)))
            accepts.append(int(m.group(2)))
            verifies.append(float(m.group(3)))
    return {
        "cycles": len(props),
        "proposed": sum(props),
        "accepted": sum(accepts),
        "accept_rate": round(sum(accepts) / sum(props), 3) if props else 0.0,
        "verify_ms_mean": round(sum(verifies) / len(verifies), 1) if verifies else 0.0,
    }


def do_run(label, env_value):
    print("== %s ==" % label, flush=True)
    os.makedirs(OUT, exist_ok=True)
    if env_value:
        conf = '[Service]\nEnvironment="ENVV=%s"\n' % env_value
    else:
        conf = ""
    if conf:
        sh("sudo mkdir -p /etc/systemd/system/ds4-tp4.service.d")
        with open("/tmp/95-spec-ab.conf", "w") as fh:
            fh.write(conf)
        sh("sudo install -D -m 0644 /tmp/95-spec-ab.conf %s" % DROPIN)
    else:
        sh("sudo rm -f %s" % DROPIN)
    sh("sudo systemctl daemon-reload")
    sh("sudo systemctl reset-failed ds4-tp4")
    sh("sudo systemctl restart ds4-tp4")
    if not wait_ready():
        sys.exit("service did not become ready")

    got = engine_env()
    print("engine env: [%s]" % got, flush=True)
    if env_value and sorted(got.split()) != sorted(env_value.split()):
        sys.exit("engine env mismatch: wanted [%s] got [%s]" % (env_value, got))

    ask("Reply with the single word: ready.", 8)   # warm-up, not measured
    t_start = int(time.time())
    results = {}
    for name, prompt in PROMPTS.items():
        toks, wall = ask(prompt, 160)
        rate = toks / wall if wall > 0 else 0.0
        results[name] = {"tokens": toks, "seconds": round(wall, 2), "decode_tps": round(rate, 2)}
        print("  %-12s %3d tok %6.2fs %5.2f t/s" % (name, toks, wall, rate), flush=True)
    stats = accept_stats(120)
    results["_accept"] = stats
    results["_env"] = got
    results["_label"] = label
    print("  accept %.1f%% of %d drafts over %d cycles, verify %.0f ms mean"
          % (100.0 * stats["accept_rate"], stats["proposed"], stats["cycles"], stats["verify_ms_mean"]),
          flush=True)
    results["_nrestarts"] = sh("systemctl show -p NRestarts --value ds4-tp4").stdout.strip()
    print("  NRestarts=%s" % results["_nrestarts"], flush=True)
    path = os.path.join(OUT, label + ".json")
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2)
    print("saved", path, flush=True)
    return results


def do_compare(labels):
    rows = []
    for label in labels:
        path = os.path.join(OUT, label + ".json")
        if not os.path.exists(path):
            print("missing", path)
            continue
        rows.append(json.load(open(path)))
    if not rows:
        return
    names = list(PROMPTS)
    head = "%-14s" % "config" + "".join("%14s" % n for n in names) + "%12s%10s" % ("accept", "verify ms")
    print(head)
    print("-" * len(head))
    for r in rows:
        line = "%-14s" % r["_label"]
        for n in names:
            line += "%13.2f " % r[n]["decode_tps"]
        line += "%11.1f%%%10.0f" % (100.0 * r["_accept"]["accept_rate"], r["_accept"]["verify_ms_mean"])
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "compare"])
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--label", default=None)
    ap.add_argument("--env", default="")
    args = ap.parse_args()
    if args.mode == "run":
        label = args.label or (args.labels[0] if args.labels else None)
        if not label:
            sys.exit("run needs --label NAME")
        do_run(label, args.env.strip())
    else:
        if not args.labels:
            sys.exit("compare needs at least one label")
        do_compare(args.labels)


if __name__ == "__main__":
    main()
