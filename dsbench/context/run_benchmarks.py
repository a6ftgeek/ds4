#!/usr/bin/env python3
"""
run_benchmarks.py - fully automated local AI benchmarking suite.

Standard library only.  One command runs three standardized prompts against an
OpenAI-compatible chat endpoint, captures streaming latency/token metrics,
records cluster telemetry from the local telemetry hub, grades the outputs,
and writes a self-contained dark-theme HTML report (Chart.js from CDN).

Examples
--------
    python run_benchmarks.py --dry-run
    python run_benchmarks.py --label usb4-v2-cables
    python run_benchmarks.py --label dspark-on --tests 2,3
"""

import argparse
import atexit
import bisect
import datetime
import html
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Defaults / static benchmark definitions
# ---------------------------------------------------------------------------

DEFAULT_API_URL = "http://192.168.1.101:8000/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_HUB_URL = "http://192.168.1.101:8080"
DEFAULT_TIMEOUT = 1800.0
DEFAULT_MAX_TOKENS = 65636

TEST_META = {
    1: {"name": "2D Physics Sandbox", "slug": "physics", "points": 10},
    2: {"name": "5-Server Rack Logic Puzzle", "slug": "puzzle", "points": 2},
    3: {"name": "Thread-Safe TTL LRU Cache", "slug": "cache", "points": 8},
}

TEST1_PROMPT = """Write a single, self-contained HTML file (HTML, CSS, and vanilla JavaScript only, no external libraries) that implements a 2D physics sandbox with the following exact requirements:
1. Arena: A large regular heptagon (7 sides) centered on an HTML5 Canvas, continuously rotating clockwise at a constant angular velocity.
2. Inner Obstacle: A smaller equilateral triangle centered inside the heptagon, rotating counter-clockwise at twice the angular speed of the outer heptagon.
3. Balls: Start with 12 colored balls spawned inside the space between the inner triangle and outer heptagon (never overlapping the triangle or each other at spawn).
4. Physics: Use sub-stepping (at least 8 sub-steps per frame) so balls never tunnel through moving walls. Apply downward gravity, slight air drag, and restitution (bounciness = 0.85). Implement accurate ball-to-ball elastic collisions AND ball-to-moving-wall collisions that transfer tangential velocity (spin/friction) from the rotating heptagon and triangle edges to the balls.
5. Interactive Controls & HUD: Display a live HUD showing FPS, ball count, and total kinetic energy of the system. Include working buttons to: (a) Add 5 Balls, (b) Reverse Spin Directions, (c) Toggle Gravity On/Off, and (d) Reset. Clicking anywhere inside the valid play area spawns a new ball at the cursor.
Output only the complete, runnable HTML file in a single code block."""

TEST2_PROMPT = """Solve this puzzle and follow every formatting rule strictly.
Five servers (Alpha, Beta, Gamma, Delta, Epsilon) sit in a row from rack slot 1 to 5.
- Alpha is immediately to the left of the server running Fedora.
- The server in slot 3 uses NVMe storage.
- Gamma is not in slot 1 or 5, and does not run Ubuntu.
- The server running Debian is two slots to the right of the one with SATA storage.
- Beta uses ZFS and is immediately to the right of Delta.
- The server running Arch is in slot 1 and does not use ZFS or NVMe.
- The five OSes are Arch, Debian, Fedora, NixOS, and Ubuntu.
- The five storage types are NVMe, SATA, SAS, ZFS, and Optane.
- Epsilon runs NixOS and is in slot 5.
- The server with Optane is immediately to the left of the server running Debian.
Output ONLY a 5-row Markdown table with columns: Slot, Server, OS, Storage. Do not include any text before or after the table."""

# The original buggy class supplied to the model for Test 3.  It deliberately
# contains exactly the five bugs the grader checks for:
#   1. set() at capacity re-acquires a non-reentrant Lock via purge_expired()
#      -> deadlock.
#   2. purge_expired() deletes from the OrderedDict while iterating it
#      -> RuntimeError: OrderedDict mutated during iteration.
#   3. popitem(last=True) evicts the most-recently-used entry, not the LRU.
#   4. rewriting an existing key calls popitem() first, so a capacity update
#      silently evicts an unrelated entry.
#   5. `ttl = ttl or self.default_ttl` turns an explicit ttl=0 into the default.
BUGGY_TTL_LRU_CACHE = '''import threading
import time
from collections import OrderedDict


class TTLLRUCache:
    def __init__(self, max_size=100, default_ttl=60.0):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._store = OrderedDict()  # key -> (value, expires_at), LRU ... MRU
        self._lock = threading.Lock()
    def get(self, key, default=None):
        with self._lock:
            if (entry := self._store.get(key)) is None:
                return default
            value, expires_at = entry
            if time.monotonic() >= expires_at:
                del self._store[key]
                return default
            self._store.move_to_end(key)
            return value
    def set(self, key, value, ttl=None):
        ttl = ttl or self.default_ttl
        with self._lock:
            expires_at = time.monotonic() + ttl
            if key in self._store:
                self._store.popitem(last=True)
            elif len(self._store) >= self.max_size:
                self.purge_expired()
                if len(self._store) >= self.max_size:
                    self._store.popitem(last=True)
            self._store[key] = (value, expires_at); self._store.move_to_end(key)
    def purge_expired(self):
        with self._lock:
            now = time.monotonic(); removed = 0
            for key, (_, expires_at) in self._store.items():
                if now >= expires_at:
                    del self._store[key]
                    removed += 1
            return removed'''

TEST3_PROMPT = """The Python class below is supposed to implement a thread-safe LRU cache with per-key TTL (time-to-live) expiration. It contains 5 distinct bugs.
1. Identify and briefly explain all 5 bugs.
2. Provide the corrected, complete class.
3. Write a short, runnable `unittest` or `assert`-based test script at the bottom that specifically proves each of the 5 bugs is fixed.

```python
""" + BUGGY_TTL_LRU_CACHE + """
```"""

PROMPTS = {1: TEST1_PROMPT, 2: TEST2_PROMPT, 3: TEST3_PROMPT}

GROUND_TRUTH_TEST2 = {
    1: {"server": "Alpha", "os": "Arch", "storage": "SATA"},
    2: {"server": "Gamma", "os": "Fedora", "storage": "Optane"},
    3: {"server": "Delta", "os": "Debian", "storage": "NVMe"},
    4: {"server": "Beta", "os": "Ubuntu", "storage": "ZFS"},
    5: {"server": "Epsilon", "os": "NixOS", "storage": "SAS"},
}

# Score weights: Test 1 = 10 static points, Test 2 = 2 points,
# Test 3 = 2 (self-test) + 6 (independent harness) points.
TEST_POINTS = {1: 10, 2: 2, 3: 8}

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def local_now():
    return datetime.datetime.now().astimezone()


def iso_now(epoch=None):
    dt = datetime.datetime.fromtimestamp(time.time() if epoch is None else epoch).astimezone()
    return dt.isoformat(timespec="seconds")


def safe_label(value, fallback="unlabeled"):
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", (value or "").strip())
    text = text.strip("-._")
    return (text[:60] or fallback)


def make_run_dir(root, label):
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    base = Path(root) / "runs" / ("%s_%s" % (stamp, safe_label(label)))
    candidate = base
    counter = 2
    while candidate.exists():
        candidate = Path(str(base) + "_%d" % counter)
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text is not None else "", encoding="utf-8", errors="replace")


def read_text(path, limit=None):
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if limit is not None and len(text) > limit:
        return text[:limit] + "\n... [truncated] ..."
    return text


def json_for_script(obj):
    """JSON that is safe to embed inside a <script> block."""
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return (
        text.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _num(value):
    try:
        if value is None or isinstance(value, bool):
            return None
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    except (TypeError, ValueError):
        return None


def _round(value, digits=2):
    value = _num(value)
    return None if value is None else round(value, digits)


def _mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def _max(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def _truncate(text, limit=20000):
    if text is None:
        return ""
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated at %d chars] ..." % limit


class Logger:
    """Console + run.log logger."""

    def __init__(self, log_path=None):
        self._lock = threading.Lock()
        self._fh = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(log_path, "a", encoding="utf-8", errors="replace")

    def _emit(self, level, message):
        line = "[%s] %-5s %s" % (time.strftime("%H:%M:%S"), level, message)
        with self._lock:
            print(line, flush=True)
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()

    def info(self, message):
        self._emit("INFO", message)

    def ok(self, message):
        self._emit("OK", message)

    def warn(self, message):
        self._emit("WARN", message)

    def error(self, message):
        self._emit("ERROR", message)

    def close(self):
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


# ---------------------------------------------------------------------------
# HTTP helpers + telemetry hub client
# ---------------------------------------------------------------------------


def http_json(url, method="GET", payload=None, timeout=15.0):
    """Perform one JSON HTTP request and return (status, decoded_text)."""
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            return response.status, body
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")[:4000]
        except Exception:
            body = ""
        raise RuntimeError("HTTP %s from %s: %s" % (exc.code, url, body)) from None
    except urllib.error.URLError as exc:
        raise RuntimeError("cannot reach %s: %s" % (url, exc.reason)) from None
    except (TimeoutError, socket.timeout):
        raise RuntimeError("request to %s timed out after %.1fs" % (url, timeout)) from None


class HubClient:
    """Thin client for cluster-monitor/hub.py.

    Confirmed REST contract (from cluster-monitor/hub.py):
        POST /api/runs/start   {"name": "..."} -> {"status":"started","run_id":N,"name":...}
        POST /api/runs/stop                       -> {"status":"stopped","run_id":N}
        GET  /api/export?format=json&run_id=N      -> [sample, ...]
        GET  /api/live?seconds=N                   -> live snapshot + recent runs

    The hub is single-active-run: starting a run replaces the active run id.
    """

    def __init__(self, base_url, logger, timeout=15.0):
        self.base = (base_url or DEFAULT_HUB_URL).rstrip("/")
        self.log = logger
        self.timeout = float(timeout)
        self.available = True
        self.last_error = None
        self.active_run_id = None
        self.active_run_name = None
        self._stop_lock = threading.Lock()

    def _json(self, path, method="GET", payload=None, timeout=None):
        url = self.base + path
        status, text = http_json(
            url,
            method=method,
            payload=payload,
            timeout=self.timeout if timeout is None else timeout,
        )
        try:
            return json.loads(text)
        except ValueError:
            raise RuntimeError(
                "hub returned non-JSON from %s (HTTP %s): %r" % (path, status, text[:300])
            ) from None

    def probe(self):
        """Check /api/live; returns the live payload or None."""
        try:
            live = self._json("/api/live?seconds=5")
            self.available = True
            self.last_error = None
            return live
        except Exception as exc:
            self.available = False
            self.last_error = str(exc)
            return None

    def start(self, name):
        if not self.available:
            return None
        try:
            data = self._json("/api/runs/start", method="POST", payload={"name": name})
            run_id = data.get("run_id")
            if run_id is None:
                raise RuntimeError("hub start response had no run_id: %r" % data)
            self.active_run_id = run_id
            self.active_run_name = name
            return run_id
        except Exception as exc:
            self.last_error = str(exc)
            self.available = False
            return None

    def stop(self):
        """Stop the active hub run.  Idempotent and safe to call from atexit."""
        with self._stop_lock:
            run_id = self.active_run_id
            if run_id is None:
                return None
            for attempt in range(2):
                try:
                    data = self._json("/api/runs/stop", method="POST", payload={})
                    if self.active_run_id == run_id:
                        self.active_run_id = None
                    return data
                except Exception as exc:
                    self.last_error = str(exc)
                    if attempt == 0:
                        time.sleep(0.5)
            self.available = False
            return None

    def emergency_stop(self):
        old_timeout = self.timeout
        self.timeout = min(3.0, old_timeout)
        try:
            self.stop()
        except Exception:
            pass
        finally:
            self.timeout = old_timeout

    def export(self, run_id):
        query = urllib.parse.urlencode({"format": "json", "run_id": run_id})
        try:
            data = self._json("/api/export?" + query)
            if isinstance(data, list):
                return data
            raise RuntimeError("hub export was not a JSON list: %r" % (data,))
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def run_meta(self, run_id):
        try:
            live = self._json("/api/live?seconds=5")
        except Exception as exc:
            self.last_error = str(exc)
            return None
        for run in live.get("runs") or []:
            try:
                if int(run.get("id")) == int(run_id):
                    return run
            except (TypeError, ValueError):
                continue
        return None


# ---------------------------------------------------------------------------
# Streaming OpenAI-compatible inference client
# ---------------------------------------------------------------------------


def normalize_chat_url(url):
    url = (url or DEFAULT_API_URL).strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    parsed = urllib.parse.urlparse(url)
    if parsed.path in ("", "/"):
        return url + "/v1/chat/completions"
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/chat/completions"


def models_url_from_chat_url(chat_url):
    base = normalize_chat_url(chat_url)
    return base[: -len("/chat/completions")] + "/models"


def _delta_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text")
                if text is None:
                    text = item.get("content")
                if text:
                    chunks.append(str(text))
            elif item:
                chunks.append(str(item))
        return "".join(chunks)
    return str(value)


def stream_completion(api_url, model, prompt, timeout, max_tokens, stream_path=None,
                      messages=None, tools=None, temperature=None):
    """One single-shot streaming request, with no tools and no agent loop.

    ``messages`` overrides the single-user-message body (multi-turn / tool tests);
    ``tools`` adds an OpenAI function-schema array; ``temperature`` is omitted
    unless given so the legacy tests keep the server default.

    Returns a dictionary containing the full text, reasoning text, timings,
    usage and any error.  Partial results are preserved when a read fails or
    the server disconnects.
    """
    result = {
        "api_url": api_url,
        "model": model,
        "max_tokens": max_tokens,
        "ttft_s": None,
        "wall_time_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "cached_tokens": None,
        "cache_write_tokens": None,
        "decode_tok_s": None,
        "e2e_tok_s": None,
        "chunk_count": 0,
        "content_chunks": 0,
        "reasoning_chunks": 0,
        "delta_chunks": 0,
        "content": "",
        "reasoning": "",
        "finish_reason": None,
        "usage": None,
        "usage_source": "missing",
        "http_status": None,
        "request_id": None,
        "error": None,
        "parse_errors": 0,
        "started_epoch": time.time(),
        "ended_epoch": None,
        "response_headers": {},
    }
    body = {
        "model": model,
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(max_tokens),
    }
    if tools is not None:
        body["tools"] = tools
    if temperature is not None:
        body["temperature"] = float(temperature)
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        api_url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
        },
        method="POST",
    )
    t0 = time.monotonic()
    deadline = t0 + float(timeout)
    first_token_time = None
    content_parts = []
    reasoning_parts = []
    chunks = 0
    content_chunks = 0
    reasoning_chunks = 0
    delta_chunks = 0
    usage = None
    finish_reason = None
    parse_errors = 0
    done = False
    raw_fh = None
    if stream_path is not None:
        raw_fh = open(stream_path, "w", encoding="utf-8", errors="replace", buffering=1)

    def tighten_read_timeout(response, seconds):
        """Best-effort: make the next socket read respect the total deadline."""
        try:
            sock = response.fp.raw._sock
            sock.settimeout(max(0.05, float(seconds)))
        except Exception:
            pass

    def process_event(payload):
        nonlocal first_token_time, chunks, content_chunks, reasoning_chunks
        nonlocal delta_chunks, usage, finish_reason, parse_errors, done
        payload = payload.strip()
        if not payload:
            return False
        if payload == "[DONE]":
            done = True
            return True
        try:
            event = json.loads(payload)
        except ValueError:
            parse_errors += 1
            return False
        chunks += 1
        event_usage = event.get("usage")
        if isinstance(event_usage, dict):
            usage = event_usage
        choices = event.get("choices")
        if not isinstance(choices, list):
            choices = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                finish_reason = choice.get("finish_reason")
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            reasoning_piece = _delta_text(
                delta.get("reasoning_content") or delta.get("reasoning")
            )
            content_piece = _delta_text(delta.get("content"))
            touched = False
            if reasoning_piece:
                reasoning_parts.append(reasoning_piece)
                reasoning_chunks += 1
                touched = True
            if content_piece:
                content_parts.append(content_piece)
                content_chunks += 1
                touched = True
            if touched:
                delta_chunks += 1
                if first_token_time is None:
                    first_token_time = time.monotonic()
        return False

    try:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result["http_status"] = getattr(response, "status", 200)
                result["request_id"] = (
                    response.headers.get("x-request-id")
                    or response.headers.get("x-requestid")
                    or response.headers.get("request-id")
                )
                for key in (
                    "x-request-id",
                    "server",
                    "content-type",
                    "transfer-encoding",
                ):
                    value = response.headers.get(key)
                    if value:
                        result["response_headers"][key] = value
                tighten_read_timeout(response, deadline - time.monotonic())
                data_lines = []
                for raw_line in response:
                    # urllib's timeout is a per-read socket timeout.  Enforce
                    # the documented per-request wall-clock deadline as well,
                    # otherwise a continuously streaming request could run
                    # for hours even with --timeout 1800.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        result["error"] = (
                            "request exceeded total timeout of %.1fs" % float(timeout)
                        )
                        break
                    tighten_read_timeout(response, remaining)
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if raw_fh is not None:
                        raw_fh.write(line + "\n")
                    if line == "":
                        if data_lines:
                            should_stop = process_event("\n".join(data_lines))
                            data_lines = []
                            if should_stop:
                                break
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                    elif line.startswith(":"):
                        continue
                if data_lines and not done:
                    process_event("\n".join(data_lines))
        except urllib.error.HTTPError as exc:
            try:
                error_body = exc.read().decode("utf-8", errors="replace")[:4000]
            except Exception:
                error_body = ""
            result["http_status"] = exc.code
            result["error"] = "HTTP %s: %s" % (exc.code, error_body)
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (TimeoutError, socket.timeout)):
                result["error"] = "request timed out after %.1fs" % timeout
            else:
                result["error"] = "cannot reach API: %s" % (reason,)
        except Exception as exc:
            result["error"] = "%s: %s" % (type(exc).__name__, exc)
    finally:
        if raw_fh is not None:
            try:
                raw_fh.close()
            except Exception:
                pass
        wall = time.monotonic() - t0
        result["wall_time_s"] = round(wall, 6)
        result["ended_epoch"] = time.time()
        if first_token_time is not None:
            result["ttft_s"] = round(first_token_time - t0, 6)
        result["chunk_count"] = chunks
        result["content_chunks"] = content_chunks
        result["reasoning_chunks"] = reasoning_chunks
        result["delta_chunks"] = delta_chunks
        result["parse_errors"] = parse_errors
        result["finish_reason"] = finish_reason
        result["usage"] = usage
        result["content"] = "".join(content_parts)
        result["reasoning"] = "".join(reasoning_parts)

        prompt_tokens = None
        completion_tokens = None
        reasoning_tokens = None
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            reasoning_tokens = usage.get("reasoning_tokens")
            if reasoning_tokens is None:
                details = usage.get("completion_tokens_details")
                if isinstance(details, dict):
                    reasoning_tokens = details.get("reasoning_tokens")
            if completion_tokens is None:
                total = usage.get("total_tokens")
                if total is not None and prompt_tokens is not None:
                    try:
                        completion_tokens = max(0, int(total) - int(prompt_tokens))
                    except (TypeError, ValueError):
                        completion_tokens = None
            result["usage_source"] = "api" if completion_tokens is not None else "chunks"
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = details.get("cached_tokens")
                written = details.get("cache_write_tokens")
                if isinstance(cached, int):
                    result["cached_tokens"] = cached
                if isinstance(written, int):
                    result["cache_write_tokens"] = written
        if completion_tokens is None:
            completion_tokens = chunks
            result["usage_source"] = "chunks"
        if reasoning_tokens is None and result["usage_source"] == "chunks":
            reasoning_tokens = reasoning_chunks
        result["prompt_tokens"] = prompt_tokens
        result["completion_tokens"] = completion_tokens
        result["reasoning_tokens"] = reasoning_tokens

        try:
            completion_float = float(completion_tokens)
        except (TypeError, ValueError):
            completion_float = None
        if result["ttft_s"] is not None and completion_float is not None:
            decode_span = wall - result["ttft_s"]
            if decode_span > 0:
                result["decode_tok_s"] = round(completion_float / decode_span, 4)
            elif completion_float == 0:
                result["decode_tok_s"] = 0.0
        if completion_float is not None and wall > 0:
            result["e2e_tok_s"] = round(completion_float / wall, 4)
        if result["error"] is None and chunks == 0:
            result["error"] = "stream produced no SSE chunks"
    return result


# ---------------------------------------------------------------------------
# Context / agent-turn suite (tests 4-7)
#
# These tests characterise the ds4 prefix-cache and long-context behaviour that
# the three quality tests above never exercise:
#   4  cold prefill TTFT at 32K and 64K tokens          (cached_tokens == 0)
#   5  warm append-only continuation on a 32K+ prefix    (cached_tokens ratio)
#   6  plain decode at ~4K and ~64K context             (decode tok/s)
#   7  multi-turn coding-agent turn with tool schemas   (per-turn TTFT + tok/s)
#
# The 64K prompt from test 4 is deliberately reused by test 6 so the long
# decode case measures decode, not a second 60K-token prefill.
# ---------------------------------------------------------------------------

CONTEXT_TESTS = (4, 5, 6, 7)

# A fixed technical vocabulary: enough distinct words that a 64K-token prompt is
# reproducible from a seed but never accidentally shares a prefix with another
# size (which would make a "cold" measurement warm).
CONTEXT_WORDS = (
    "kernel register vector matrix tensor scalar buffer stream shard replica segment "
    "roofline bandwidth latency throughput prefill decode attention residual norm rope "
    "quantize dequantize scale bias expert router gate token embedding logits sampler "
    "pipeline barrier collective ring transport socket window credit sequence commit "
    "read write append flush sync async block tile stride offset pointer arena slab "
    "cache evict retain prefix suffix probe slot session request response stream error "
    "retry timeout journal systemd unit service binary source header compiler linker "
    "rocm hip amd gpu numa page fault mmap pread hugepage pin copy stage flush poll "
    "benchmark baseline regression parity tolerance numeric float half quant kernel "
    "transform optimise profiler trace counter meter sample delta ratio median spread"
).split()

CONTEXT_TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a UTF-8 file from the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace one exact string in a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the unit test suite.",
     "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {"name": "glob", "description": "List files matching a glob.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search file contents with a regular expression.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
]


def _context_seed(text):
    """Stable 32-bit seed from a label (no hash randomisation)."""
    value = 2166136261
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value or 1


def _context_corpus(label, words):
    """Deterministic pseudo-text of `words` words, unique per label."""
    state = _context_seed(label)
    out = []
    for _ in range(max(1, int(words))):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        out.append(CONTEXT_WORDS[state % len(CONTEXT_WORDS)])
    return " ".join(out)


def _context_prompt(label, target_tokens, words_per_token):
    """One user message sized to approximately `target_tokens` model tokens.

    `words_per_token` is words/token (e.g. 0.798 for this vocabulary), so the
    word count is tokens x words-per-token.
    """
    words = max(64, int(round(float(target_tokens) * max(0.2, words_per_token))))
    text = _context_corpus(label, words)
    return "Reference log excerpt. Read it, then reply with only the word ACK.\n\n" + text


def _context_calibrate(args, logger):
    """Measure tokens-per-word once so 32K/64K prompts land within a few percent."""
    probe_words = 400
    text = _context_corpus("calibration", probe_words)
    req = stream_completion(
        args.api_url, args.model, text, min(args.timeout, 300.0), 1, temperature=0
    )
    prompt_tokens = req.get("prompt_tokens")
    if req.get("error") or not prompt_tokens:
        logger.warn("calibration failed (%s); assuming 1.30 words/token"
                    % (req.get("error") or "no usage"))
        return 1.30 / 1.0
    words_per_token = float(probe_words) / float(prompt_tokens)
    logger.ok("calibration: %d probe words = %d tokens (%.3f words/token)"
              % (probe_words, prompt_tokens, words_per_token))
    return words_per_token


def _context_row(case, target_tokens, req, notes=""):
    prompt_tokens = req.get("prompt_tokens")
    cached = req.get("cached_tokens")
    ttft = req.get("ttft_s")
    # Prefill throughput counts NEW tokens only: a cached prefix is not prefilled.
    new_tokens = None
    prefill_tps = None
    if prompt_tokens is not None:
        new_tokens = int(prompt_tokens) - int(cached or 0)
    if new_tokens is not None and new_tokens >= 32 and ttft and ttft > 0:
        prefill_tps = round(float(new_tokens) / float(ttft), 2)
    cached_ratio = None
    if prompt_tokens:
        cached_ratio = round(float(cached or 0) / float(prompt_tokens), 4)
    return {
        "case": case,
        "target_tokens": target_tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "cache_write_tokens": req.get("cache_write_tokens"),
        "cached_ratio": cached_ratio,
        "new_prefill_tokens": new_tokens,
        "ttft_s": _round(ttft, 3) if ttft is not None else None,
        "wall_s": _round(req.get("wall_time_s") or 0, 3),
        "completion_tokens": req.get("completion_tokens"),
        "decode_tok_s": _round(req.get("decode_tok_s"), 3) if req.get("decode_tok_s") is not None else None,
        "prefill_tok_s": prefill_tps,
        "finish_reason": req.get("finish_reason"),
        "error": req.get("error"),
        "notes": notes,
    }


def _context_call(args, messages, max_tokens, tools=None):
    return stream_completion(
        args.api_url, args.model, "", args.timeout, max_tokens,
        messages=messages, tools=tools, temperature=0,
    )


def _context_markdown(label, rows, meta):
    lines = ["# Context / agent-turn results — %s" % label, ""]
    for key, value in meta.items():
        lines.append("- **%s**: %s" % (key, value))
    lines += [
        "",
        "| case | target | prompt tok | cached tok | cached % | TTFT s | prefill tok/s | decode tok/s | wall s | note |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        def fmt(key, digits=2):
            value = row.get(key)
            if value is None:
                return "-"
            if isinstance(value, float):
                return ("%." + str(digits) + "f") % value
            return str(value)
        ratio = row.get("cached_ratio")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row["case"], row.get("target_tokens") or "-", fmt("prompt_tokens", 0),
            fmt("cached_tokens", 0), ("%.1f" % (ratio * 100)) if ratio is not None else "-",
            fmt("ttft_s", 3), fmt("prefill_tok_s"), fmt("decode_tok_s"), fmt("wall_s", 1),
            row.get("error") or row.get("notes") or "",
        ))
    return "\n".join(lines) + "\n"


def _assistant_reply(req):
    """Replay one assistant turn exactly as the engine produced it.

    ds4 re-renders the chat template and compares the result with its live
    token stream; the reasoning block must be echoed back or the whole prefix
    is discarded (server-side `token-mismatch`).  Tests 5 and 7 depend on this.
    """
    msg = {"role": "assistant", "content": req.get("content") or ""}
    if req.get("reasoning"):
        msg["reasoning_content"] = req["reasoning"]
    return msg


def run_context_suite(args, run_dir, logger):
    """Tests 4-7. Returns a process exit code.

    ds4 keeps exactly ONE live KV checkpoint, so every warm measurement has to
    be the immediately next request; the blocks below are ordered for that
    (32K cold -> 32K warm repeat -> 32K append -> 64K cold -> 64K decode ->
    4K cold -> 4K decode -> agent turns).
    """
    logger.info("")
    logger.info("Context suite: tests %s" % ",".join(str(t) for t in args.tests))
    logger.info("One live KV checkpoint: warm cases are the immediately next request.")
    logger.info("A 64K-token cold prefill takes ~7-8 min on this stack; be patient.")
    words_per_token = _context_calibrate(args, logger)

    rows = []
    requested = set(args.tests)
    want_4, want_5 = 4 in requested, 5 in requested
    want_6, want_7 = 6 in requested, 7 in requested

    def run_case(case, messages, max_tokens, target, notes="", tools=None):
        logger.info("%s: %d message(s), max_tokens=%d" % (case, len(messages), max_tokens))
        req = _context_call(args, messages, max_tokens, tools=tools)
        row = _context_row(case, target, req, notes)
        rows.append(row)
        logger.ok("  %s: prompt=%s cached=%s (%.1f%%) ttft=%ss prefill=%s decode=%s t/s"
                  % (case, row["prompt_tokens"], row["cached_tokens"],
                     (row["cached_ratio"] or 0) * 100, row["ttft_s"],
                     row["prefill_tok_s"], row["decode_tok_s"]))
        if row["error"]:
            logger.error("  %s failed: %s" % (case, row["error"]))
        return req

    # ---- 32K block: cold prefill, warm repeat, warm append --------------------
    if want_4 or want_5:
        prompt32 = [{"role": "user", "content": _context_prompt("cold-32k", 32000, words_per_token)}]
        run_case("T4 cold-32k", prompt32, 8, 32000,
                 "" if want_4 else "prefill required by test 5")
        if want_5:
            warm = run_case("T5 warm repeat", prompt32, 64, 32000,
                            "identical prompt, immediately after the cold run")
            reply = _assistant_reply(warm)
            append = list(prompt32) + [reply, {"role": "user", "content":
                      "Now append the next line of the log and reply with ACK."}]
            run_case("T5 warm append", append, 8, 32000,
                     "append after an exact assistant replay (reasoning included)")

    # ---- 64K block: cold prefill then warm 128-token decode --------------------
    if want_4 or want_6:
        prompt64 = [{"role": "user", "content": _context_prompt("cold-64k", 64000, words_per_token)}]
        cold64 = run_case("T4 cold-64k", prompt64, 8, 64000,
                          "" if want_4 else "prefill required by test 6")
        if want_6:
            # ds4 reuses KV only when the new prompt extends the live checkpoint
            # exactly, so the warm case must append the generated turn; replaying
            # the same prompt alone always misses.
            append64 = list(prompt64) + [_assistant_reply(cold64), {"role": "user", "content":
                       "Continue from here: describe the last block you read and reply with ACK."}]
            run_case("T6 decode 64K", append64, 128, 64000,
                     "warm append: cached prefix + 128 new tokens")

    # ---- 4K block: cold prefill then warm 128-token decode ---------------------
    if want_6:
        prompt4k = [{"role": "user", "content": _context_prompt("decode-4k", 4000, words_per_token)}]
        cold4k = run_case("T6 prefill 4K", prompt4k, 8, 4000, "cold prefill for the 4K decode case")
        append4k = list(prompt4k) + [_assistant_reply(cold4k), {"role": "user", "content":
                   "Continue from here: describe the first block you read and reply with ACK."}]
        run_case("T6 decode 4K", append4k, 128, 4000, "warm append: cached prefix + 128 new tokens")

    # ---- Test 7: multi-turn coding-agent turn ---------------------------------
    if want_7:
        code = (
            "def normalise(rows):\n"
            "    out = []\n"
            "    for row in rows:\n"
            "        if row.get('value') is None:\n"
            "            continue\n"
            "        out.append(row['value'] * row.get('scale', 1.0))\n"
            "    return out\n"
        )
        xslt = (
            "<?xml version=\"1.0\"?>\n<xsl:stylesheet version=\"1.0\" "
            "xmlns:xsl=\"http://www.w3.org/1999/XSL/Transform\">\n"
            "  <xsl:template match=\"/records/record\">\n"
            "    <item><xsl:value-of select=\"@id\"/></item>\n"
            "  </xsl:template>\n</xsl:stylesheet>\n"
        )
        tool_note = (" Answer in plain text or a JSON object only; do not call any tool.")
        turn1 = [{"role": "user", "content":
                  "Read this module and describe the smallest edit that keeps zero values,"
                  " with the exact before/after lines." + tool_note + "\n\n```python\n" + code + "```"}]
        req1 = run_case("T7 turn1 code", turn1, 192, 700, "6 tool schemas attached")
        turn2 = turn1 + [_assistant_reply(req1), {"role": "user", "content":
                 "Now transform this stylesheet into JSON for the same records and reply with the JSON only."
                 + tool_note + "\n\n```xml\n" + xslt + "```"}]
        req2 = run_case("T7 turn2 xslt", turn2, 192, 1500, "warm prefix expected")
        turn3 = turn2 + [_assistant_reply(req2), {"role": "user", "content":
                 "Summarise what changed in one line and reply with ACK." + tool_note}]
        run_case("T7 turn3 follow-up", turn3, 64, 1800, "warm prefix expected")

    # ---- persist --------------------------------------------------------------
    meta = {
        "label": args.label or "(unlabeled)",
        "api": args.api_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "timeout_s": args.timeout,
        "words_per_token": round(words_per_token, 3),
        "started": iso_now(),
        "temperature": 0,
    }
    payload = {"meta": meta, "rows": rows}
    baselines = Path(__file__).resolve().parent / "baselines"
    try:
        baselines.mkdir(parents=True, exist_ok=True)
        safe = safe_label(args.label, fallback="baseline")
        (baselines / ("%s-context.json" % safe)).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        markdown = _context_markdown(meta["label"], rows, meta)
        (baselines / ("%s-context.md" % safe)).write_text(markdown, encoding="utf-8")
        write_text(run_dir / "context-results.json", json.dumps(payload, indent=2, ensure_ascii=False))
        write_text(run_dir / "context-results.md", markdown)
        logger.ok("saved: %s" % (baselines / ("%s-context.json" % safe)))
    except Exception as exc:
        logger.error("could not save context results: %s" % exc)

    logger.info("")
    logger.info(_context_markdown(meta["label"], rows, meta))
    failures = [row for row in rows if row.get("error")]
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Telemetry processing
# ---------------------------------------------------------------------------


def _series_for_node(samples):
    samples = sorted(samples, key=lambda item: item[0])
    times = [item[0] for item in samples]
    rows = [item[1] for item in samples]
    return {
        "times": times,
        "rows": rows,
        "power": [_num(row.get("power_w")) for row in rows],
        "gpu": [_num(row.get("gpu_pct")) for row in rows],
        "gpu_temp": [_num(row.get("gpu_temp")) for row in rows],
        "cpu_temp": [_num(row.get("cpu_temp")) for row in rows],
    }


def downsample_series(series, max_points=600):
    keys = list(series.keys())
    n = len(series.get("t_s") or [])
    if n <= max_points:
        return {key: list(series.get(key) or []) for key in keys}
    bucket = int(math.ceil(n / float(max_points)))
    out = {key: [] for key in keys}
    for start in range(0, n, bucket):
        end = min(n, start + bucket)
        for key in keys:
            values = series.get(key) or []
            chunk = [v for v in values[start:end] if v is not None]
            if key == "t_s":
                out[key].append(round(_mean(chunk), 3) if chunk else None)
            else:
                out[key].append(round(_mean(chunk), 3) if chunk else None)
    return out


def compute_telemetry(samples, run_meta=None):
    """Compute cluster-level stats and chart series from hub export rows.

    Hub rows are per-node samples (~1 Hz).  We resample to a common 1-second
    grid using the most recent value per node, sum node power into cluster
    power, average GPU utilisation across nodes, and take the hottest GPU/CPU.
    Energy is the trapezoidal integral of cluster power over time.
    """
    run_meta = run_meta or {}
    base = {
        "stats": {
            "sample_count": 0,
            "node_count": 0,
            "nodes": [],
            "active_duration_s": None,
            "avg_power_w": None,
            "peak_power_w": None,
            "energy_wh": None,
            "avg_gpu_pct": None,
            "peak_gpu_temp_c": None,
            "peak_cpu_temp_c": None,
            "avg_gtt_gb": None,
            "avg_ram_gb": None,
            "avg_vram_gb": None,
            "sample_span_s": None,
        },
        "series": {
            "t_s": [],
            "cluster_power_w": [],
            "avg_gpu_pct": [],
            "peak_gpu_temp_c": [],
            "avg_cpu_pct": [],
        },
        "node_summary": [],
        "run": {
            "run_id": run_meta.get("id"),
            "name": run_meta.get("name"),
            "started_at": run_meta.get("started_at"),
            "ended_at": run_meta.get("ended_at"),
        },
    }
    grouped = {}
    for sample in samples or []:
        if not isinstance(sample, dict):
            continue
        ts = _num(sample.get("ts"))
        if ts is None:
            continue
        node = str(sample.get("node") or "unknown")
        grouped.setdefault(node, []).append((ts, sample))
    if not grouped:
        return base

    per_node = {node: _series_for_node(rows) for node, rows in grouped.items()}
    all_times = [ts for rows in grouped.values() for ts, _ in rows]
    t_first = min(all_times)
    t_last = max(all_times)
    run_start = _num(run_meta.get("started_at"))
    run_end = _num(run_meta.get("ended_at"))
    t0 = run_start if run_start is not None else t_first

    duration = max(0.0, t_last - t_first)
    step = max(1.0, duration / 20000.0) if duration > 0 else 1.0
    grid = []
    t = t_first
    while t < t_last:
        grid.append(t)
        t += step
    grid.append(t_last)
    if not grid:
        grid = [t_first]

    series = {
        "t_s": [],
        "cluster_power_w": [],
        "avg_gpu_pct": [],
        "peak_gpu_temp_c": [],
        "avg_cpu_pct": [],
    }
    for grid_t in grid:
        powers = []
        gpus = []
        gpu_temps = []
        cpu_temps = []
        cpu_pcts = []
        for node, data in per_node.items():
            index = bisect.bisect_right(data["times"], grid_t) - 1
            if index < 0:
                continue
            power = data["power"][index]
            if power is not None:
                powers.append(power)
            gpu = data["gpu"][index]
            if gpu is not None:
                gpus.append(gpu)
            gpu_temp = data["gpu_temp"][index]
            if gpu_temp is not None:
                gpu_temps.append(gpu_temp)
            cpu_temp = data["cpu_temp"][index]
            if cpu_temp is not None:
                cpu_temps.append(cpu_temp)
            row = data["rows"][index]
            cpu_pct = _num(row.get("cpu_pct"))
            if cpu_pct is not None:
                cpu_pcts.append(cpu_pct)
        series["t_s"].append(round(grid_t - t0, 3))
        series["cluster_power_w"].append(round(sum(powers), 3) if powers else None)
        series["avg_gpu_pct"].append(round(_mean(gpus), 3) if gpus else None)
        series["peak_gpu_temp_c"].append(round(max(gpu_temps), 3) if gpu_temps else None)
        series["avg_cpu_pct"].append(round(_mean(cpu_pcts), 3) if cpu_pcts else None)

    cluster_powers = series["cluster_power_w"]
    energy_wh = 0.0
    previous = None
    for grid_t, power in zip(grid, cluster_powers):
        if power is None:
            previous = None
            continue
        if previous is not None:
            dt = grid_t - previous[0]
            if 0 < dt <= max(10.0, step * 5.0):
                energy_wh += ((previous[1] + power) / 2.0) * dt / 3600.0
        previous = (grid_t, power)

    raw_gpu_temps = []
    raw_cpu_temps = []
    raw_gtt = []
    raw_ram = []
    raw_vram = []
    for _node, rows in grouped.items():
        for _ts, row in rows:
            value = _num(row.get("gpu_temp"))
            if value is not None:
                raw_gpu_temps.append(value)
            value = _num(row.get("cpu_temp"))
            if value is not None:
                raw_cpu_temps.append(value)
            value = _num(row.get("gtt_used_gb"))
            if value is not None:
                raw_gtt.append(value)
            value = _num(row.get("ram_used_gb"))
            if value is not None:
                raw_ram.append(value)
            value = _num(row.get("vram_used_gb"))
            if value is not None:
                raw_vram.append(value)

    if run_start is not None and run_end is not None and run_end >= run_start:
        active_duration = run_end - run_start
    elif run_start is not None:
        active_duration = max(0.0, t_last - run_start)
    else:
        active_duration = duration

    node_summary = []
    for node, data in sorted(per_node.items()):
        node_summary.append(
            {
                "node": node,
                "samples": len(data["rows"]),
                "avg_power_w": _round(_mean(data["power"])),
                "peak_power_w": _round(_max(data["power"])),
                "avg_gpu_pct": _round(_mean(data["gpu"])),
                "peak_gpu_temp_c": _round(_max(data["gpu_temp"])),
                "peak_cpu_temp_c": _round(_max(data["cpu_temp"])),
            }
        )

    base["stats"] = {
        "sample_count": sum(len(rows) for rows in grouped.values()),
        "node_count": len(grouped),
        "nodes": sorted(grouped.keys()),
        "active_duration_s": _round(active_duration, 3),
        "avg_power_w": _round(_mean(cluster_powers)),
        "peak_power_w": _round(_max(cluster_powers)),
        "energy_wh": _round(energy_wh, 3),
        "avg_gpu_pct": _round(_mean(series["avg_gpu_pct"])),
        "peak_gpu_temp_c": _round(_max(raw_gpu_temps)),
        "peak_cpu_temp_c": _round(_max(raw_cpu_temps)),
        "avg_gtt_gb": _round(_mean(raw_gtt)),
        "avg_ram_gb": _round(_mean(raw_ram)),
        "avg_vram_gb": _round(_mean(raw_vram)),
        "sample_span_s": _round(duration, 3),
    }
    base["series"] = downsample_series(series, max_points=600)
    base["node_summary"] = node_summary
    base["run"] = {
        "run_id": run_meta.get("id"),
        "name": run_meta.get("name"),
        "started_at": run_meta.get("started_at"),
        "ended_at": run_meta.get("ended_at"),
    }
    return base


# ---------------------------------------------------------------------------
# Extraction + grading
# ---------------------------------------------------------------------------


def extract_fenced_blocks(text):
    pattern = re.compile(r"```([^\n`]*)\r?\n(.*?)```", re.S)
    return [
        {"lang": match.group(1).strip().lower(), "body": match.group(2)}
        for match in pattern.finditer(text or "")
    ]


def extract_test1_html(text):
    blocks = extract_fenced_blocks(text)
    html_blocks = []
    for block in blocks:
        body = block["body"]
        if block["lang"] in ("html", "htm") or re.search(
            r"<!doctype\s+html|<html\b|<canvas\b", body, re.I
        ):
            html_blocks.append(block)
    if html_blocks:
        def score(block):
            lower = block["body"].lower()
            return (
                1 if "<!doctype" in lower else 0,
                1 if "<canvas" in lower else 0,
                len(block["body"]),
            )
        html_blocks.sort(key=score)
        return html_blocks[-1]["body"].strip()
    match = re.search(r"<!doctype\s+html|<html\b", text or "", re.I)
    if match:
        end = (text or "").lower().rfind("</html>")
        if end >= 0:
            return text[match.start() : end + 7].strip()
        return text[match.start() :].strip()
    return ""


def _split_markdown_row(line):
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator_row(cells):
    if not cells:
        return False
    for cell in cells:
        compact = cell.replace(" ", "")
        if not re.fullmatch(r":?-{3,}:?", compact):
            return False
    return True


def parse_test2_table(text):
    raw_lines = (text or "").splitlines()
    nonempty = [line for line in raw_lines if line.strip()]
    table_lines = [
        line for line in nonempty if line.strip().startswith("|") and line.strip().endswith("|")
    ]
    extra_lines = [line for line in nonempty if line not in table_lines]
    info = {
        "raw_lines": len(raw_lines),
        "table_lines": len(table_lines),
        "extra_lines": extra_lines,
        "header": None,
        "separator": False,
        "rows": [],
        "parsed": {},
        "format_pass": False,
        "parse_error": None,
    }
    if not table_lines:
        info["parse_error"] = "no Markdown table rows beginning and ending with '|'"
        return info
    header_cells = _split_markdown_row(table_lines[0])
    info["header"] = header_cells
    header_lower = [cell.lower() for cell in header_cells]
    info["header_ok"] = all(
        name in header_lower for name in ("slot", "server", "os", "storage")
    )
    data_start = 1
    if len(table_lines) > 1:
        second_cells = _split_markdown_row(table_lines[1])
        if _is_separator_row(second_cells):
            info["separator"] = True
            data_start = 2
    rows = []
    for line in table_lines[data_start:]:
        cells = _split_markdown_row(line)
        if len(cells) != 4:
            continue
        if not re.fullmatch(r"\d+", cells[0]):
            continue
        rows.append(cells)
    info["rows"] = rows

    header_index = {}
    if info.get("header_ok"):
        for index, name in enumerate(header_lower):
            header_index[name] = index
    parsed = {}
    for cells in rows:
        if info.get("header_ok"):
            try:
                slot = int(cells[header_index["slot"]])
                server = cells[header_index["server"]]
                os_name = cells[header_index["os"]]
                storage = cells[header_index["storage"]]
            except (KeyError, ValueError, IndexError):
                continue
        else:
            try:
                slot = int(cells[0])
            except ValueError:
                continue
            server, os_name, storage = cells[1], cells[2], cells[3]
        if slot < 1 or slot > 5:
            continue
        parsed[slot] = {"server": server, "os": os_name, "storage": storage}
    info["parsed"] = parsed
    info["format_pass"] = bool(
        not extra_lines
        and info.get("header_ok")
        and info["separator"]
        and len(rows) == 5
        and len(parsed) == 5
        and len(table_lines) == 7
    )
    if not info["format_pass"]:
        reasons = []
        if extra_lines:
            reasons.append("%d non-table line(s)" % len(extra_lines))
        if not info.get("header_ok"):
            reasons.append("header is not Slot/Server/OS/Storage")
        if not info["separator"]:
            reasons.append("missing Markdown separator row")
        if len(rows) != 5:
            reasons.append("%d data row(s), expected 5" % len(rows))
        if len(parsed) != 5:
            reasons.append("%d unique slot(s), expected 5" % len(parsed))
        info["parse_error"] = "; ".join(reasons) or "strict table shape mismatch"
    return info


def _detect_hud_ball_energy(html_text):
    """Detect ball-count and kinetic-energy indicators in a physics sandbox HUD.

    Both signals are matched independently and case-insensitively across the
    common naming styles model output actually uses (``count``, ``ball-count``,
    ``ballCount``, ``numBalls``, ``energy``, ``ke``, ``kinetic-energy``,
    ``totalEnergy``, ...).  A signal only counts when it is bound to real
    rendering: a DOM element that the script writes to, or a canvas text draw.
    Mentions in comments and unrelated identifiers are ignored.

    Returns ``(ball_hit, energy_hit, detail)``.
    """
    src = html_text or ""

    # --- Candidate identifiers, harvested from places a HUD would define them.
    # 1. id / class attributes on elements.
    attr_names = []
    for match in re.finditer(r"""\b(?:id|class)\s*=\s*['"]([^'"]+)['"]""", src, re.I):
        attr_names.extend(part for part in re.split(r"\s+", match.group(1)) if part)
    # 2. Elements captured via getElementById / querySelector at runtime.
    for match in re.finditer(r"""getElementById\(\s*['"]([^'"]+)['"]\s*\)""", src, re.I):
        attr_names.append(match.group(1))
    for match in re.finditer(r"""querySelector(?:All)?\(\s*['"]#([^'"\s]+)['"]\s*\)""", src, re.I):
        attr_names.append(match.group(1))

    # Normalise camelCase / hyphenated / underscored names to a searchable form
    # so ``ballCount``, ``ball-count`` and ``ball_count`` all look alike.
    def norm(name):
        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
        return re.sub(r"[\s_-]+", "_", spaced).lower()

    identifiers = {norm(n) for n in attr_names}

    # Bound DOM element -> the JS variable(s) referencing it.
    el_to_var = {}
    for match in re.finditer(
        r"""(\w+)\s*=\s*document\.(?:getElementById\(\s*['"]([^'"]+)['"]\s*\)"""
        r"""|querySelector\(\s*['"]#([^'"\s]+)['"]\s*\))""",
        src,
        re.I,
    ):
        var, ident = match.group(1), (match.group(2) or match.group(3))
        el_to_var.setdefault(ident, set()).add(var)
    # Also pick up identifiers used as bare ``expr.textContent = ...`` receivers.
    for match in re.finditer(r"\b(\w+)\.(?:textContent|innerText|innerHTML)\s*=", src):
        identifiers.add(norm(match.group(1)))

    # Strip comments so words inside them never satisfy a signal.
    code = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    code = re.sub(r"(?m)^\s*//.*$", " ", code)
    code = re.sub(r"<!--.*?-->", " ", code, flags=re.S)

    # Text actually written into an element, keyed by normalised identifier.
    written_names = set()
    for match in re.finditer(r"\b(\w+)\.(?:textContent|innerText|innerHTML)\s*=", code):
        written_names.add(norm(match.group(1)))
    for ident, variables in el_to_var.items():
        if written_names & {norm(v) for v in variables}:
            written_names.add(norm(ident))
    # document.getElementById('x').textContent = ... (single expression form)
    for match in re.finditer(
        r"""getElementById\(\s*['"]([^'"]+)['"]\s*\)\s*\.(?:textContent|innerText)""", code, re.I
    ):
        written_names.add(norm(match.group(1)))
    # String literals that are genuinely written into a HUD node:
    #   el.textContent = 'Balls: ' + n
    #   el.innerHTML  = `Count: ${n}`
    # Only the right-hand side of a real DOM write counts, never a bare
    # getElementById('ball-count') argument or an unrelated string.
    rendered_literals = " ".join(
        re.findall(
            r"""\.(?:textContent|innerText|innerHTML)\s*=\s*([^;\n]{0,240})""",
            code,
        )
    ).lower()
    # Static text nodes inside HUD-ish markup (e.g. <span>Balls:</span>).
    # Script/style bodies are stripped first so raw JS never leaks in as text.
    markup = re.sub(r"<(script|style)\b[^>]*>.*?</\1\s*>", " ", src, flags=re.I | re.S)
    for match in re.finditer(r">([^<>{}]{1,80})<", markup):
        fragment = match.group(1).strip()
        if not fragment or fragment in ("\n",):
            continue
        rendered_literals += " " + fragment.lower()
    # Canvas text drawing is rendered HUD text too.
    canvas_text = " ".join(
        re.findall(r"""fillText\(\s*['"`]([^'"`]{0,80})['"`]""", code, re.I)
    ).lower()
    drawn_names = {norm(n) for n in re.findall(r"fillText\(\s*([^,)]+)", code, re.I)}
    # Labels inside a canvas draw call, e.g. fillText('Balls: ' + n, x, y).
    canvas_concat = " ".join(
        re.findall(r"""fillText\(\s*([^)]*?)\s*,""", code)
    ).lower()

    ball_pattern = re.compile(
        r"(?:ball|balls|num_?balls|n_?balls|ball_?count|ballcount."
        r"|^count$|^cnt$|_count$|count_|_cnt$|^numberofballs)",
        re.I,
    )
    energy_pattern = re.compile(
        r"(?:kinetic|energy|^ke$|_ke$|ke_|^ke\d|joules?|total_?e(?:nergy)?$|^e$)",
        re.I,
    )

    # Signal words appearing in rendered HUD text (DOM literals, canvas fillText
    # literals, or concatenated canvas label text).
    rendered_blob = rendered_literals + " " + canvas_text + " " + canvas_concat
    # Split into individual words; keep hyphen/space variants as their own token
    # so labels like "kinetic-energy" are still visible.
    rendered_words = set()
    for chunk in rendered_blob.split():
        chunk = re.sub(r"[^a-z0-9_ -]", " ", chunk).strip()
        if not chunk:
            continue
        rendered_words.add(chunk)
        rendered_words.update(chunk.split())
        rendered_words.update(part for part in re.split(r"[ _-]+", chunk) if part)
    ball_words = {"ball", "balls", "count", "num_balls", "num balls", "ball_count"}
    energy_words = {"ke", "energy", "kinetic", "joules", "kinetic_energy", "kinetic energy"}

    def scan(pattern):
        """Return the identifiers/literals that look like this signal."""
        hits = []
        for ident in sorted(identifiers | written_names):
            if pattern.search(ident):
                hits.append(ident)
        for word in sorted(rendered_words):
            if pattern.search(word):
                hits.append(word)
        return hits

    def is_rendered(hits):
        """True when one of the hits is actually written to a live HUD node."""
        for hit in hits:
            if hit in written_names:
                return True
            if hit in drawn_names:
                return True
            # the identifier was written via any element that maps to it
            for ident, variables in el_to_var.items():
                if norm(ident) == hit and written_names & {norm(v) for v in variables}:
                    return True
            # a signal word appearing in text that is genuinely drawn on screen
            if hit in ball_words or hit in energy_words:
                if hit in rendered_words:
                    return True
        return False

    ball_hits = scan(ball_pattern)
    energy_hits = scan(energy_pattern)
    ball_hit = is_rendered(ball_hits)
    energy_hit = is_rendered(energy_hits)

    detail = "ball=%s%s energy=%s%s" % (
        ball_hit,
        (" (" + ball_hits[0] + ")") if ball_hits else "",
        energy_hit,
        (" (" + energy_hits[0] + ")") if energy_hits else "",
    )
    return ball_hit, energy_hit, detail


def grade_test1(html_text):
    checks = []

    def add(key, label, points, passed, detail):
        checks.append(
            {
                "key": key,
                "label": label,
                "points": points,
                "passed": bool(passed),
                "earned": points if passed else 0,
                "detail": detail,
            }
        )

    lower = (html_text or "").lower()
    has_doctype = bool(re.search(r"<!doctype\s+html", lower))
    add("doctype", "HTML5 doctype", 1, has_doctype, "found <!DOCTYPE html>" if has_doctype else "missing <!DOCTYPE html>")

    structure_bits = ["<html", "<head", "</head>", "<body", "</body>", "</html>"]
    missing_structure = [bit for bit in structure_bits if bit not in lower]
    add(
        "structure",
        "Valid HTML document structure",
        1,
        not missing_structure,
        "all core tags present" if not missing_structure else "missing: " + ", ".join(missing_structure),
    )

    has_canvas = bool(re.search(r"<canvas\b", lower))
    add("canvas", "HTML5 canvas element", 1, has_canvas, "found <canvas>" if has_canvas else "no <canvas> element")

    button_matches = re.findall(r"<button\b([^>]*)>(.*?)</button>", html_text or "", re.I | re.S)
    input_buttons = re.findall(
        r"<input\b[^>]*type\s*=\s*['\"]button['\"][^>]*>", html_text or "", re.I
    )
    button_count = len(button_matches) + len(input_buttons)
    add(
        "buttons4",
        "Four interactive buttons",
        1,
        button_count >= 4,
        "%d button-like control(s) found" % button_count,
    )

    action_blob_parts = []
    for attrs, body in button_matches:
        action_blob_parts.append(attrs)
        action_blob_parts.append(re.sub(r"<[^>]+>", " ", body))
    for tag in input_buttons:
        action_blob_parts.append(tag)
    action_blob = " ".join(action_blob_parts).lower()
    required_actions = {
        "add": "add" in action_blob,
        "reverse": bool(re.search(r"reverse|spin", action_blob)),
        "gravity": "gravity" in action_blob or "grav" in action_blob,
        "reset": "reset" in action_blob,
    }
    actions_ok = button_count >= 4 and all(required_actions.values())
    add(
        "button_actions",
        "Buttons cover Add / Reverse / Gravity / Reset",
        1,
        actions_ok,
        "detected: " + ", ".join(k for k, v in required_actions.items() if v),
    )

    id_blob = " ".join(re.findall(r"\bid\s*=\s*['\"]([^'\"]+)['\"]", html_text or "", re.I)).lower()
    fps_id = bool(re.search(r"fps", id_blob))
    add("hud_fps", "HUD element with an FPS id", 1, fps_id, "ids: " + (id_blob[:160] or "(none)"))
    ball_hit, energy_hit, hud_detail = _detect_hud_ball_energy(html_text)
    add(
        "hud_ball_energy",
        "HUD shows ball count and kinetic energy",
        1,
        ball_hit and energy_hit,
        hud_detail,
    )

    external_script = re.search(r"<script\b[^>]*\bsrc\s*=", html_text or "", re.I)
    add(
        "no_external_script",
        "No external <script src>",
        1,
        external_script is None,
        "no external script src" if external_script is None else "found external script: " + external_script.group(0)[:120],
    )

    assignment_values = []
    for match in re.finditer(
        r"(?:sub[_-]?steps?|SUB[_-]?STEPS)\s*[:=]\s*(\d+)",
        html_text or "",
        re.I,
    ):
        try:
            assignment_values.append(int(match.group(1)))
        except ValueError:
            pass
    loop_values = []
    for match in re.finditer(r"sub[_-]?step", html_text or "", re.I):
        window = (html_text or "")[max(0, match.start() - 350) : match.start() + 600]
        for sub_match in re.finditer(r"(?:steps?|STEPS)\s*[:=]\s*(\d+)", window):
            try:
                loop_values.append(int(sub_match.group(1)))
            except ValueError:
                pass
        for loop_match in re.finditer(r"for\s*\([^;]*?<\s*(\d+)", window, re.I):
            try:
                loop_values.append(int(loop_match.group(1)))
            except ValueError:
                pass
    prose_values = []
    for match in re.finditer(r"(\d+)\s*(?:physics\s+)?sub[_-]?steps?", html_text or "", re.I):
        try:
            prose_values.append(int(match.group(1)))
        except ValueError:
            pass
    # Prefer actual assignments over a prose/comment mention like "at least 8
    # sub-steps", and use loop bounds only when no assignment exists.
    substeps = max(assignment_values or loop_values or prose_values or [0])
    add(
        "substeps",
        "Sub-stepping count >= 8",
        2,
        substeps >= 8,
        "detected sub-step count: %s" % (substeps if substeps else "not found"),
    )

    warnings = []
    warning_keywords = {
        "heptagon": "no heptagon reference",
        "triangle": "no triangle reference",
        "restitution": "no restitution reference",
        "elastic": "no elastic collision reference",
    }
    for keyword, message in warning_keywords.items():
        if keyword not in lower:
            warnings.append(message)
    if not re.search(r"12", html_text or ""):
        warnings.append("no obvious 12-ball initial count")
    if not re.search(r"<script\b", lower):
        warnings.append("no inline <script> found")

    earned = sum(check["earned"] for check in checks)
    return {
        "checks": checks,
        "earned": earned,
        "possible": 10,
        "warnings": warnings,
        "note": "Visual physics behavior can be verified in the live preview embedded in report.html.",
    }


def grade_test2(text):
    info = parse_test2_table(text)
    match = False
    mismatches = []
    if len(info["parsed"]) == 5:
        match = True
        for slot in range(1, 6):
            actual = info["parsed"].get(slot)
            expected = GROUND_TRUTH_TEST2[slot]
            if actual != expected:
                match = False
                mismatches.append(
                    {
                        "slot": slot,
                        "expected": expected,
                        "actual": actual,
                    }
                )
    format_points = 1 if info["format_pass"] else 0
    match_points = 1 if match else 0
    return {
        "format_pass": bool(info["format_pass"]),
        "match": bool(match),
        "format_points": format_points,
        "match_points": match_points,
        "earned": format_points + match_points,
        "possible": 2,
        "parsed": info["parsed"],
        "header": info["header"],
        "rows": info["rows"],
        "extra_lines": info["extra_lines"],
        "parse_error": info["parse_error"],
        "mismatches": mismatches,
        "ground_truth": GROUND_TRUTH_TEST2,
    }


def extract_test3_python(text):
    blocks = extract_fenced_blocks(text)
    python_blocks = []
    for block in blocks:
        body = block["body"]
        if block["lang"] in ("python", "py", "python3", "") and (
            "TTLLRUCache" in body
            or re.search(r"unittest|assert|def test_|threading|OrderedDict", body)
        ):
            python_blocks.append(block)
    class_blocks = [block for block in python_blocks if "class TTLLRUCache" in block["body"]]
    if class_blocks:
        base = class_blocks[-1]
        code = base["body"]
        extras = []
        for block in python_blocks:
            if block is base:
                continue
            if re.search(r"unittest|assert|def test_|__main__", block["body"]):
                if block["body"].strip() not in code:
                    extras.append(block["body"])
        if extras:
            code = code.rstrip() + "\n\n" + "\n\n".join(extras)
        return code.strip()
    if python_blocks:
        return "\n\n".join(block["body"].strip() for block in python_blocks).strip()
    match = re.search(r"(?m)^(?:import |from |class TTLLRUCache)", text or "")
    if match:
        return text[match.start() :].strip()
    return ""


def run_subprocess(command, cwd, timeout=30.0, env=None):
    started = time.monotonic()
    full_env = os.environ.copy()
    full_env["PYTHONIOENCODING"] = "utf-8"
    full_env["PYTHONUNBUFFERED"] = "1"
    full_env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env:
        full_env.update(env)
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=full_env,
        )
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout or "",
            "stderr": completed.stderr or "",
            "timed_out": False,
            "duration_s": round(time.monotonic() - started, 3),
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return {
            "command": command,
            "returncode": None,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": True,
            "duration_s": round(time.monotonic() - started, 3),
            "error": "timed out after %.1fs" % timeout,
        }
    except Exception as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "duration_s": round(time.monotonic() - started, 3),
            "error": "%s: %s" % (type(exc).__name__, exc),
        }


# ---------------------------------------------------------------------------
# Independent Test 3 verification harness (written next to test3_cache.py)
# ---------------------------------------------------------------------------

TEST3_VERIFY_SOURCE = r'''#!/usr/bin/env python3
"""Independent 5-bug verification harness for a submitted TTLLRUCache.

The five bugs are:
  1. deadlock when set() is called on a full cache;
  2. deleting from the store while iterating it in purge_expired();
  3. evicting the MRU entry instead of the LRU entry;
  4. updating an existing key at capacity evicts an unrelated entry;
  5. ttl=0 is treated as "use the default TTL" instead of immediate expiry.

Six checks are run (five bug checks plus one capacity-pressure integration
check) so the parent can award up to 6/6.  Every check runs on a daemon thread
with a hard timeout, so a still-buggy submission cannot hang the grader.
"""

import importlib.util
import json
import os
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(HERE, "test3_cache.py")
RESULT_FILE = os.path.join(HERE, "test3_verify_result.json")
POSSIBLE = 6


def load_cache_class():
    spec = importlib.util.spec_from_file_location("bench_test3_cache", CACHE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_test3_cache"] = module
    try:
        spec.loader.exec_module(module)
    except SystemExit:
        pass
    cls = getattr(module, "TTLLRUCache", None)
    if cls is None:
        raise RuntimeError("TTLLRUCache was not defined in test3_cache.py")
    return cls


def run_check(check_id, name, function, timeout=3.0):
    box = {}

    def runner():
        try:
            detail = function()
            box["ok"] = True
            box["detail"] = detail or "passed"
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            box["ok"] = False
            box["detail"] = "%s: %s" % (type(exc).__name__, exc)
            box["trace"] = traceback.format_exc(limit=3)

    thread = threading.Thread(target=runner, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(timeout)
    duration = time.monotonic() - started
    if thread.is_alive():
        return {
            "id": check_id,
            "name": name,
            "passed": False,
            "detail": "TIMEOUT/DEADLOCK after %.1fs" % timeout,
            "duration_s": round(duration, 3),
        }
    return {
        "id": check_id,
        "name": name,
        "passed": bool(box.get("ok")),
        "detail": str(box.get("detail", "")),
        "duration_s": round(duration, 3),
    }


def main():
    checks = []
    error = None
    CACHE = None
    try:
        CACHE = load_cache_class()
    except BaseException as exc:  # noqa: BLE001
        error = "%s: %s" % (type(exc).__name__, exc)

    if CACHE is not None:
        def bug1_full_cache_deadlock():
            cache = CACHE(max_size=3, default_ttl=60.0)
            for index in range(3):
                cache.set("full%d" % index, index)
            cache.set("overflow", 3)
            assert cache.get("overflow") == 3, "new key was not stored"
            return "set() returned on a full cache and stored the new key"

        def bug2_mutation_during_purge():
            cache = CACHE(max_size=20, default_ttl=60.0)
            for index in range(4):
                cache.set("dead%d" % index, index, ttl=0.01)
            for index in range(4):
                cache.set("live%d" % index, index, ttl=60.0)
            time.sleep(0.05)
            cache.purge_expired()
            for index in range(4):
                assert cache.get("dead%d" % index) is None, (
                    "expired key dead%d survived" % index
                )
                assert cache.get("live%d" % index) == index, (
                    "live key live%d was purged" % index
                )
            return "purge_expired() completed without mutating during iteration"

        def bug3_lru_vs_mru_eviction():
            cache = CACHE(max_size=2, default_ttl=60.0)
            cache.set("a", 1)
            cache.set("b", 2)
            assert cache.get("a") == 1, "get(a) did not return the stored value"
            cache.set("c", 3)
            assert cache.get("a") == 1, "recently used key 'a' was evicted"
            assert cache.get("b") is None, "least-recently-used key 'b' survived"
            assert cache.get("c") == 3, "new key 'c' missing"
            return "eviction removed the LRU key and kept the MRU key"

        def bug4_update_existing_at_capacity():
            cache = CACHE(max_size=2, default_ttl=60.0)
            cache.set("a", 1)
            cache.set("b", 2)
            cache.set("a", 10)
            assert cache.get("a") == 10, "updated value was not stored"
            assert cache.get("b") == 2, (
                "updating an existing key evicted unrelated key 'b'"
            )
            return "updating an existing key preserved the other entry"

        def bug5_zero_ttl_immediate_expiry():
            cache = CACHE(max_size=10, default_ttl=60.0)
            cache.set("zero", "value", ttl=0)
            assert cache.get("zero") is None, "ttl=0 did not expire immediately"
            return "ttl=0 expired immediately instead of using the default"

        def capacity_with_expired_entries():
            cache = CACHE(max_size=4, default_ttl=60.0)
            for index in range(4):
                cache.set("stale%d" % index, index, ttl=0.001)
            time.sleep(0.02)
            cache.set("fresh", 99, ttl=60.0)
            assert cache.get("fresh") == 99, "fresh entry not stored at capacity"
            return "set() at capacity with expired entries completed"

        checks = [
            run_check("bug1", "No deadlock on a full cache", bug1_full_cache_deadlock),
            run_check("bug2", "purge_expired() mutation safe", bug2_mutation_during_purge),
            run_check("bug3", "LRU (not MRU) eviction", bug3_lru_vs_mru_eviction),
            run_check("bug4", "Update existing key at capacity", bug4_update_existing_at_capacity),
            run_check("bug5", "ttl=0 expires immediately", bug5_zero_ttl_immediate_expiry),
            run_check("integration", "Capacity pressure with expired entries", capacity_with_expired_entries),
        ]

    passed = sum(1 for check in checks if check.get("passed"))
    payload = {
        "cache_file": CACHE_FILE,
        "error": error,
        "checks": checks,
        "passed": passed,
        "possible": POSSIBLE,
    }
    try:
        with open(RESULT_FILE, "w", encoding="utf-8", errors="replace") as handle:
            json.dump(payload, handle, indent=2)
    except Exception:
        pass
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def run_test3_grading(run_dir, code, logger):
    """Write test3_cache.py, run its own tests, then the independent harness."""
    grading = {
        "selftest": {
            "passed": False,
            "returncode": None,
            "timed_out": False,
            "duration_s": None,
            "has_tests": False,
            "stdout": "",
            "stderr": "",
            "points": 0,
            "possible": 2,
        },
        "verify": {
            "checks": [],
            "passed": 0,
            "possible": 6,
            "error": None,
            "returncode": None,
            "timed_out": False,
            "duration_s": None,
        },
        "earned": 0,
        "possible": 8,
        "error": None,
    }
    if not code.strip():
        grading["error"] = "no Python code block could be extracted"
        return grading

    cache_path = run_dir / "test3_cache.py"
    write_text(cache_path, code)
    has_tests = bool(re.search(r"def\s+test_\w*|unittest\.TestCase|assert\s", code))
    grading["selftest"]["has_tests"] = has_tests
    selftest = run_subprocess([sys.executable, "test3_cache.py"], run_dir, timeout=30.0)
    write_text(run_dir / "test3_selftest_stdout.txt", selftest["stdout"])
    write_text(run_dir / "test3_selftest_stderr.txt", selftest["stderr"])
    selftest_passed = bool(
        has_tests
        and not selftest["timed_out"]
        and selftest["returncode"] == 0
        and selftest["error"] is None
    )
    grading["selftest"].update(
        {
            "passed": selftest_passed,
            "returncode": selftest["returncode"],
            "timed_out": selftest["timed_out"],
            "duration_s": selftest["duration_s"],
            "stdout": _truncate(selftest["stdout"], 6000),
            "stderr": _truncate(selftest["stderr"], 6000),
            "error": selftest["error"],
            "points": 2 if selftest_passed else 0,
        }
    )

    verify_path = run_dir / "test3_verify.py"
    write_text(verify_path, TEST3_VERIFY_SOURCE)
    verify = run_subprocess([sys.executable, "test3_verify.py"], run_dir, timeout=30.0)
    write_text(run_dir / "test3_verify_stdout.txt", verify["stdout"])
    write_text(run_dir / "test3_verify_stderr.txt", verify["stderr"])
    verify_data = None
    result_path = run_dir / "test3_verify_result.json"
    if result_path.exists():
        try:
            verify_data = json.loads(result_path.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:
            verify_data = {"error": "could not parse verify result: %s" % exc, "checks": []}
    if verify_data is None:
        verify_data = {
            "error": "independent harness produced no result file"
            + (": " + _truncate(verify["stderr"], 1000) if verify["stderr"] else ""),
            "checks": [],
            "passed": 0,
            "possible": 6,
        }
    checks = verify_data.get("checks") or []
    passed = min(6, sum(1 for check in checks if check.get("passed")))
    grading["verify"].update(
        {
            "checks": checks,
            "passed": passed,
            "possible": 6,
            "error": verify_data.get("error"),
            "returncode": verify["returncode"],
            "timed_out": verify["timed_out"],
            "duration_s": verify["duration_s"],
        }
    )
    grading["earned"] = grading["selftest"]["points"] + passed
    grading["possible"] = 8
    if grading["earned"] < 8:
        logger.info(
            "test3 grader: self-test=%s, independent=%d/6"
            % ("PASS" if selftest_passed else "FAIL", passed)
        )
    return grading


# ---------------------------------------------------------------------------
# One benchmark test: hub lifecycle, inference, artifacts, grading
# ---------------------------------------------------------------------------


def _empty_telemetry(error=None):
    telemetry = compute_telemetry([], {})
    telemetry["available"] = False
    telemetry["error"] = error
    return telemetry


def run_test(test_number, cfg, hub, run_dir, logger):
    meta = TEST_META[test_number]
    prefix = "test%d" % test_number
    prompt = PROMPTS[test_number]
    started_epoch = time.time()
    logger.info("")
    logger.info("=" * 74)
    logger.info("TEST %d - %s" % (test_number, meta["name"]))
    logger.info("=" * 74)

    write_text(run_dir / (prefix + "_prompt.txt"), prompt)
    result = {
        "test": test_number,
        "name": meta["name"],
        "slug": meta["slug"],
        "status": "error",
        "error": None,
        "started_at": iso_now(started_epoch),
        "finished_at": None,
        "duration_s": None,
        "metrics": {},
        "telemetry": _empty_telemetry(),
        "score": {"earned": 0, "possible": TEST_POINTS[test_number], "percent": 0.0},
        "grading": {},
        "artifacts": {},
    }

    hub_run_id = None
    if hub.available:
        hub_name = "%s_test%d_%s" % (cfg.hub_label, test_number, meta["slug"])
        hub_run_id = hub.start(hub_name)
        if hub_run_id is None:
            logger.warn(
                "could not start hub run %r: %s (continuing without telemetry)"
                % (hub_name, hub.last_error or "unknown error")
            )
            result["telemetry"] = _empty_telemetry(hub.last_error or "hub start failed")
        else:
            logger.info("hub run started: id=%s name=%s" % (hub_run_id, hub_name))
    else:
        logger.warn("hub unavailable; running LLM test without telemetry")
        result["telemetry"] = _empty_telemetry(hub.last_error or "hub unavailable")

    stream_result = None
    try:
        try:
            logger.info(
                "POST %s  model=%s  max_tokens=%d  timeout=%ss"
                % (cfg.api_url, cfg.model, cfg.max_tokens, int(cfg.timeout))
            )
            stream_result = stream_completion(
                cfg.api_url,
                cfg.model,
                prompt,
                cfg.timeout,
                cfg.max_tokens,
                stream_path=run_dir / (prefix + "_stream.sse"),
            )
            if stream_result.get("error"):
                logger.error("inference error: %s" % stream_result["error"])
            else:
                logger.ok(
                    "inference complete: ttft=%ss wall=%ss tokens=%s/%s decode=%s tok/s"
                    % (
                        _fmt_plain(stream_result.get("ttft_s"), 3),
                        _fmt_plain(stream_result.get("wall_time_s"), 2),
                        stream_result.get("prompt_tokens"),
                        stream_result.get("completion_tokens"),
                        _fmt_plain(stream_result.get("decode_tok_s"), 2),
                    )
                )
        finally:
            # The hub run must be stopped in ALL cases, including exceptions
            # and Ctrl+C, so a crash never leaves logging stuck on.
            if hub_run_id is not None:
                stop_data = hub.stop()
                if stop_data is None:
                    logger.error(
                        "hub stop failed for run %s: %s" % (hub_run_id, hub.last_error)
                    )
                else:
                    logger.info("hub run stopped: id=%s" % hub_run_id)
                time.sleep(0.3)
                samples = hub.export(hub_run_id)
                run_meta = hub.run_meta(hub_run_id)
                telemetry = compute_telemetry(samples or [], run_meta or {})
                telemetry["available"] = samples is not None
                telemetry["error"] = (
                    None
                    if samples is not None
                    else (hub.last_error or "hub export failed")
                )
                if samples is not None and not samples:
                    telemetry["error"] = "hub export returned zero samples"
                result["telemetry"] = telemetry
                write_text(
                    run_dir / ("telemetry_test%d.json" % test_number),
                    json.dumps(samples if samples is not None else [], indent=2),
                )
                write_text(
                    run_dir / ("telemetry_test%d_stats.json" % test_number),
                    json.dumps(
                        {
                            "stats": telemetry["stats"],
                            "run": telemetry.get("run"),
                            "node_summary": telemetry.get("node_summary"),
                            "error": telemetry.get("error"),
                        },
                        indent=2,
                    ),
                )
                if samples is None:
                    logger.warn("telemetry export failed: %s" % (hub.last_error or "unknown"))
                elif not samples:
                    logger.warn("telemetry export returned no samples")
                else:
                    stats = telemetry["stats"]
                    logger.ok(
                        "telemetry: %d samples / %d nodes, %.1fs, avg %.1fW, peak %.1fW, %.2f Wh"
                        % (
                            stats.get("sample_count") or 0,
                            stats.get("node_count") or 0,
                            stats.get("active_duration_s") or 0.0,
                            stats.get("avg_power_w") or 0.0,
                            stats.get("peak_power_w") or 0.0,
                            stats.get("energy_wh") or 0.0,
                        )
                    )
                result["artifacts"]["telemetry"] = "telemetry_test%d.json" % test_number
                result["artifacts"]["telemetry_stats"] = (
                    "telemetry_test%d_stats.json" % test_number
                )
    except KeyboardInterrupt:
        logger.warn("TEST %d interrupted; hub logging was stopped." % test_number)
        raise
    except Exception as exc:
        logger.error("TEST %d crashed: %s" % (test_number, exc))
        logger.error(traceback.format_exc())
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
        stream_result = None

    if stream_result is None:
        stream_result = {
            "ttft_s": None,
            "wall_time_s": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "decode_tok_s": None,
            "e2e_tok_s": None,
            "chunk_count": 0,
            "content_chunks": 0,
            "reasoning_chunks": 0,
            "delta_chunks": 0,
            "content": "",
            "reasoning": "",
            "finish_reason": None,
            "usage": None,
            "usage_source": "missing",
            "http_status": None,
            "request_id": None,
            "error": result["error"] or "inference did not complete",
            "parse_errors": 0,
            "started_epoch": started_epoch,
            "ended_epoch": time.time(),
            "response_headers": {},
        }

    content = stream_result.get("content") or ""
    reasoning = stream_result.get("reasoning") or ""
    stream_error = stream_result.get("error")
    if stream_error:
        result["error"] = stream_error
    result["status"] = "ok" if not stream_error else "error"

    write_text(run_dir / (prefix + "_response.txt"), content)
    write_text(run_dir / (prefix + "_reasoning.txt"), reasoning)
    result["artifacts"]["response"] = prefix + "_response.txt"
    result["artifacts"]["reasoning"] = prefix + "_reasoning.txt"
    result["artifacts"]["stream"] = prefix + "_stream.sse"
    result["artifacts"]["prompt"] = prefix + "_prompt.txt"

    metrics = {
        "ttft_s": stream_result.get("ttft_s"),
        "wall_time_s": stream_result.get("wall_time_s"),
        "prompt_tokens": stream_result.get("prompt_tokens"),
        "completion_tokens": stream_result.get("completion_tokens"),
        "reasoning_tokens": stream_result.get("reasoning_tokens"),
        "decode_tok_s": stream_result.get("decode_tok_s"),
        "e2e_tok_s": stream_result.get("e2e_tok_s"),
        "chunk_count": stream_result.get("chunk_count"),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "finish_reason": stream_result.get("finish_reason"),
        "usage_source": stream_result.get("usage_source"),
        "http_status": stream_result.get("http_status"),
        "request_id": stream_result.get("request_id"),
    }
    result["metrics"] = metrics
    timing = {
        "test": test_number,
        "name": meta["name"],
        "started_at": iso_now(stream_result.get("started_epoch")),
        "ended_at": iso_now(stream_result.get("ended_epoch")),
        "ttft_s": metrics["ttft_s"],
        "wall_time_s": metrics["wall_time_s"],
        "prompt_tokens": metrics["prompt_tokens"],
        "completion_tokens": metrics["completion_tokens"],
        "reasoning_tokens": metrics["reasoning_tokens"],
        "decode_tok_s": metrics["decode_tok_s"],
        "e2e_tok_s": metrics["e2e_tok_s"],
        "chunk_count": metrics["chunk_count"],
        "content_chars": metrics["content_chars"],
        "reasoning_chars": metrics["reasoning_chars"],
        "finish_reason": metrics["finish_reason"],
        "usage_source": metrics["usage_source"],
        "usage": stream_result.get("usage"),
        "http_status": metrics["http_status"],
        "request_id": metrics["request_id"],
        "parse_errors": stream_result.get("parse_errors"),
        "error": stream_error,
        "request": {
            "api_url": cfg.api_url,
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "tools": None,
            "timeout_s": cfg.timeout,
        },
    }
    write_text(run_dir / (prefix + "_timing.json"), json.dumps(timing, indent=2))
    result["artifacts"]["timing"] = prefix + "_timing.json"

    # ------------------------------------------------------------------
    # Grading / extraction
    # ------------------------------------------------------------------
    grading = {}
    try:
        if test_number == 1:
            html_code = extract_test1_html(content)
            if html_code:
                write_text(run_dir / "test1_physics.html", html_code)
                result["artifacts"]["extracted"] = "test1_physics.html"
            grading = grade_test1(html_code)
            if not html_code:
                grading["error"] = "no HTML code block could be extracted"
            result["score"] = {
                "earned": grading.get("earned", 0),
                "possible": grading.get("possible", 10),
                "percent": round(
                    100.0 * grading.get("earned", 0) / float(grading.get("possible", 10)), 1
                ),
            }
        elif test_number == 2:
            grading = grade_test2(content)
            if grading.get("rows"):
                table_lines = ["| Slot | Server | OS | Storage |", "|---|---|---|---|"]
                for row in grading["rows"]:
                    table_lines.append("| " + " | ".join(row) + " |")
                write_text(run_dir / "test2_table.md", "\n".join(table_lines) + "\n")
                result["artifacts"]["extracted"] = "test2_table.md"
            result["score"] = {
                "earned": grading.get("earned", 0),
                "possible": grading.get("possible", 2),
                "percent": round(
                    100.0 * grading.get("earned", 0) / float(grading.get("possible", 2)), 1
                ),
            }
        elif test_number == 3:
            python_code = extract_test3_python(content)
            if python_code:
                result["artifacts"]["extracted"] = "test3_cache.py"
            grading = run_test3_grading(run_dir, python_code, logger)
            if python_code:
                result["artifacts"]["extracted"] = "test3_cache.py"
                result["artifacts"]["verify"] = "test3_verify_result.json"
            result["score"] = {
                "earned": grading.get("earned", 0),
                "possible": grading.get("possible", 8),
                "percent": round(
                    100.0 * grading.get("earned", 0) / float(grading.get("possible", 8)), 1
                ),
            }
    except Exception as exc:
        logger.error("grading failed: %s" % exc)
        logger.error(traceback.format_exc())
        grading = {"error": "%s: %s" % (type(exc).__name__, exc), "earned": 0, "possible": TEST_POINTS[test_number]}
        result["error"] = result["error"] or grading["error"]
        result["status"] = "error"

    result["grading"] = grading
    write_text(run_dir / (prefix + "_grading.json"), json.dumps(grading, indent=2))
    result["finished_at"] = iso_now()
    result["duration_s"] = round(time.time() - started_epoch, 3)

    logger.ok(
        "TEST %d score: %s/%s  (decode=%s tok/s, TTFT=%ss, wall=%ss)"
        % (
            test_number,
            result["score"]["earned"],
            result["score"]["possible"],
            _fmt_plain(metrics.get("decode_tok_s"), 2),
            _fmt_plain(metrics.get("ttft_s"), 3),
            _fmt_plain(metrics.get("wall_time_s"), 2),
        )
    )
    return result


def _fmt_plain(value, digits=2):
    if value is None:
        return "n/a"
    try:
        return ("%%.%df" % digits) % float(value)
    except (TypeError, ValueError):
        return str(value)


# ---------------------------------------------------------------------------
# Summary + historical comparison
# ---------------------------------------------------------------------------


def _error_result(test_number, message, status="error"):
    meta = TEST_META[test_number]
    return {
        "test": test_number,
        "name": meta["name"],
        "slug": meta["slug"],
        "status": status,
        "error": message,
        "started_at": iso_now(),
        "finished_at": iso_now(),
        "duration_s": 0.0,
        "metrics": {},
        "telemetry": _empty_telemetry(message),
        "score": {"earned": 0, "possible": TEST_POINTS[test_number], "percent": 0.0},
        "grading": {"error": message},
        "artifacts": {},
    }


def build_summary(cfg, run_id, started_epoch, finished_epoch, tests, results, hub, status):
    tests_requested = list(tests)
    for test_number in tests_requested:
        if test_number not in results:
            results[test_number] = _error_result(
                test_number, "test did not finish (interrupted)", status="interrupted"
            )
    ordered = {str(number): results[number] for number in tests_requested}
    earned = sum(results[number]["score"]["earned"] for number in tests_requested)
    possible = sum(results[number]["score"]["possible"] for number in tests_requested)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "label": cfg.label or "",
        "hub_label": cfg.hub_label,
        "started_at": iso_now(started_epoch),
        "finished_at": iso_now(finished_epoch),
        "duration_s": round(finished_epoch - started_epoch, 3),
        "status": status,
        "model": cfg.model,
        "api_url": cfg.api_url,
        "hub_url": cfg.hub_url,
        "hub": {
            "available": hub.available,
            "last_error": hub.last_error,
        },
        "tests_requested": tests_requested,
        "tests": ordered,
        "totals": {
            "earned": earned,
            "possible": possible,
            "percent": round(100.0 * earned / possible, 1) if possible else 0.0,
            "tests_requested": tests_requested,
            "tests_ok": sum(
                1 for number in tests_requested if results[number]["status"] == "ok"
            ),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "cwd": os.getcwd(),
            "max_tokens": cfg.max_tokens,
            "timeout_s": cfg.timeout,
        },
    }


def scan_history(runs_dir, current_run_id=None):
    entries = []
    for summary_path in sorted(Path(runs_dir).glob("*/summary.json")):
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        tests = data.get("tests") or {}
        if not isinstance(tests, dict) or not tests:
            continue
        totals = data.get("totals") or {}
        earned = totals.get("earned")
        possible = totals.get("possible")
        if earned is None or possible is None:
            earned = 0
            possible = 0
            for value in tests.values():
                score = (value or {}).get("score") or {}
                earned += score.get("earned", 0) or 0
                possible += score.get("possible", 0) or 0
        decode_values = []
        ttft_values = []
        wall_values = []
        energy_values = []
        for value in tests.values():
            value = value or {}
            metrics = value.get("metrics") or {}
            if _num(metrics.get("decode_tok_s")) is not None:
                decode_values.append(_num(metrics.get("decode_tok_s")))
            if _num(metrics.get("ttft_s")) is not None:
                ttft_values.append(_num(metrics.get("ttft_s")))
            if _num(metrics.get("wall_time_s")) is not None:
                wall_values.append(_num(metrics.get("wall_time_s")))
            stats = ((value.get("telemetry") or {}).get("stats") or {})
            if _num(stats.get("energy_wh")) is not None:
                energy_values.append(_num(stats.get("energy_wh")))
        requested = data.get("tests_requested") or sorted(
            int(key) for key in tests.keys() if str(key).isdigit()
        )
        started_at = data.get("started_at") or summary_path.parent.name
        entries.append(
            {
                "run_id": data.get("run_id") or summary_path.parent.name,
                "dir": summary_path.parent.name,
                "label": data.get("label") or "",
                "model": data.get("model") or "",
                "started_at": started_at,
                "status": data.get("status") or "",
                "tests": requested,
                "earned": earned,
                "possible": possible,
                "percent": round(100.0 * earned / possible, 1) if possible else 0.0,
                "avg_decode_tok_s": _round(_mean(decode_values)),
                "avg_ttft_s": _round(_mean(ttft_values)),
                "total_wall_s": _round(sum(wall_values)) if wall_values else None,
                "energy_wh": _round(sum(energy_values)) if energy_values else None,
                "report_exists": (summary_path.parent / "report.html").exists(),
                "current": (data.get("run_id") == current_run_id),
            }
        )
    entries.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
    return entries


# ---------------------------------------------------------------------------
# Dry run: verify API + hub connectivity and endpoint contract
# ---------------------------------------------------------------------------


def run_dry_run(cfg, run_dir, logger):
    report = {
        "mode": "dry-run",
        "started_at": iso_now(),
        "api_url": cfg.api_url,
        "model": cfg.model,
        "hub_url": cfg.hub_url,
        "api": {},
        "hub": {},
        "endpoints": {},
        "ok": False,
    }

    logger.info("")
    logger.info("DRY RUN - connectivity checks only; no benchmark prompts will run")

    # ---- API ---------------------------------------------------------
    models_url = models_url_from_chat_url(cfg.api_url)
    api_models = {"ok": False, "models": [], "error": None}
    try:
        status, body = http_json(models_url, timeout=min(20.0, cfg.timeout))
        parsed = json.loads(body)
        models = [
            item.get("id")
            for item in (parsed.get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        api_models = {"ok": True, "status": status, "models": models[:50], "error": None}
        logger.ok("API models endpoint: %s (%d model(s))" % (models_url, len(models)))
        if cfg.model not in models:
            logger.warn("configured model %r is not in /v1/models" % cfg.model)
    except Exception as exc:
        api_models = {"ok": False, "models": [], "error": str(exc)}
        logger.warn("API models endpoint failed: %s" % exc)

    probe_prompt = "Reply with exactly: OK"
    probe = stream_completion(
        cfg.api_url,
        cfg.model,
        probe_prompt,
        min(cfg.timeout, 180.0),
        32,
        stream_path=run_dir / "dryrun_api_probe.sse",
    )
    api_ok = probe.get("error") is None and (probe.get("chunk_count") or 0) > 0
    if api_ok:
        logger.ok(
            "API streaming probe: OK (ttft=%ss, wall=%ss, chunks=%s, finish=%s)"
            % (
                _fmt_plain(probe.get("ttft_s"), 3),
                _fmt_plain(probe.get("wall_time_s"), 2),
                probe.get("chunk_count"),
                probe.get("finish_reason"),
            )
        )
    else:
        logger.error("API streaming probe failed: %s" % probe.get("error"))
    report["api"] = {
        "ok": api_ok,
        "models_url": models_url,
        "models": api_models,
        "stream_probe": {
            "ok": api_ok,
            "error": probe.get("error"),
            "ttft_s": probe.get("ttft_s"),
            "wall_time_s": probe.get("wall_time_s"),
            "chunk_count": probe.get("chunk_count"),
            "prompt_tokens": probe.get("prompt_tokens"),
            "completion_tokens": probe.get("completion_tokens"),
            "reasoning_tokens": probe.get("reasoning_tokens"),
            "finish_reason": probe.get("finish_reason"),
        },
    }

    # ---- Hub ---------------------------------------------------------
    hub = HubClient(cfg.hub_url, logger)
    live = hub.probe()
    hub_info = {
        "ok": False,
        "live_ok": live is not None,
        "nodes_online": 0,
        "node_count": 0,
        "active_run_id": None,
        "busy_skip": False,
        "start_ok": None,
        "stop_ok": None,
        "export_ok": None,
        "sample_count": None,
        "error": hub.last_error,
        "probe_run_id": None,
    }
    if live is None:
        logger.error("hub unreachable at %s: %s" % (cfg.hub_url, hub.last_error))
    else:
        nodes = live.get("nodes") or {}
        online = 0
        for node in nodes.values():
            if isinstance(node, dict) and node.get("online"):
                online += 1
        hub_info["nodes_online"] = online
        hub_info["node_count"] = len(nodes)
        hub_info["active_run_id"] = live.get("active_run_id")
        logger.ok(
            "hub /api/live: OK (%d/%d node(s) online, active_run_id=%s)"
            % (online, len(nodes), live.get("active_run_id"))
        )
        if live.get("active_run_id") is not None:
            hub_info["busy_skip"] = True
            logger.warn(
                "hub already has an active run (%s); skipping start/stop probe so "
                "existing logging is not disturbed" % live.get("active_run_id")
            )
            try:
                samples = hub._json("/api/export?format=json&minutes=15")
                hub_info["export_ok"] = isinstance(samples, list)
                hub_info["sample_count"] = len(samples) if isinstance(samples, list) else None
                hub_info["ok"] = bool(hub_info["export_ok"])
                logger.info(
                    "hub /api/export (last 15m): OK (%s samples)"
                    % (hub_info["sample_count"] if hub_info["sample_count"] is not None else "?")
                )
            except Exception as exc:
                logger.error("hub export probe failed: %s" % exc)
        else:
            probe_name = "dryrun_probe_%s" % time.strftime("%H%M%S")
            run_id = None
            try:
                run_id = hub.start(probe_name)
                if run_id is not None:
                    hub_info["start_ok"] = True
                    hub_info["probe_run_id"] = run_id
                    logger.ok("hub POST /api/runs/start: OK (run_id=%s)" % run_id)
                    time.sleep(1.2)
                else:
                    hub_info["start_ok"] = False
                    logger.error("hub start failed: %s" % (hub.last_error or "unknown"))
            finally:
                if run_id is not None:
                    stop_data = hub.stop()
                    hub_info["stop_ok"] = stop_data is not None
                    if stop_data is not None:
                        logger.ok("hub POST /api/runs/stop: OK (run_id=%s)" % run_id)
                    else:
                        logger.error("hub stop failed: %s" % (hub.last_error or "unknown"))
                    if stop_data is not None:
                        samples = hub.export(run_id)
                        hub_info["export_ok"] = samples is not None
                        hub_info["sample_count"] = len(samples) if samples is not None else None
                        if samples is not None:
                            logger.ok(
                                "hub GET /api/export?format=json&run_id=%s: OK (%d samples)"
                                % (run_id, len(samples))
                            )
                        else:
                            logger.error(
                                "hub export failed: %s" % (hub.last_error or "unknown")
                            )
            hub_info["ok"] = bool(
                hub_info["live_ok"]
                and hub_info["start_ok"]
                and hub_info["stop_ok"]
                and hub_info["export_ok"]
            )
    report["hub"] = hub_info
    report["endpoints"] = {
        "start": "POST %s/api/runs/start  body={\"name\": \"<label>_test<N>_<slug>\"}" % cfg.hub_url,
        "stop": "POST %s/api/runs/stop" % cfg.hub_url,
        "export": "GET %s/api/export?format=json&run_id=<run_id>" % cfg.hub_url,
        "live": "GET %s/api/live?seconds=<window>" % cfg.hub_url,
        "confirmed": bool(hub_info.get("ok")),
    }
    report["finished_at"] = iso_now()
    report["ok"] = bool(api_ok and hub_info.get("ok"))
    write_text(run_dir / "dry_run.json", json.dumps(report, indent=2))

    logger.info("")
    logger.info("Hub endpoint contract:")
    logger.info("  " + report["endpoints"]["start"])
    logger.info("  " + report["endpoints"]["stop"])
    logger.info("  " + report["endpoints"]["export"])
    logger.info("")
    if report["ok"]:
        logger.ok("DRY RUN PASSED - API and hub are ready.")
    else:
        logger.error("DRY RUN FAILED - check the warnings/errors above.")
    logger.info("Dry-run details: %s" % (run_dir / "dry_run.json"))
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------


def _esc(value):
    return html.escape(str(value), quote=True)


def _fmt_html(value, digits=2, suffix=""):
    if value is None:
        return '<span class="muted">n/a</span>'
    try:
        if isinstance(value, bool):
            text = str(value)
        elif isinstance(value, int):
            text = "{:,}".format(value)
        elif isinstance(value, float):
            text = "{:,.{digits}f}".format(value, digits=digits)
        else:
            text = str(value)
    except (TypeError, ValueError):
        text = str(value)
    return _esc(text + suffix)


def _badge(ok, good="PASS", bad="FAIL", neutral=False):
    if neutral:
        return '<span class="badge neutral">%s</span>' % _esc(good)
    return '<span class="badge %s">%s</span>' % ("ok" if ok else "bad", _esc(good if ok else bad))


def _status_badge(status):
    status = status or "unknown"
    if status == "ok":
        return '<span class="badge ok">OK</span>'
    if status == "interrupted":
        return '<span class="badge warn">INTERRUPTED</span>'
    return '<span class="badge bad">ERROR</span>'


def _score_html(score):
    if not score:
        return '<span class="muted">n/a</span>'
    return '<span class="score-mini">%s<span>/%s</span></span>' % (
        _fmt_html(score.get("earned")),
        _fmt_html(score.get("possible")),
    )


def _artifact_exists(run_dir, relative):
    if not relative:
        return False
    try:
        return (Path(run_dir) / relative).is_file()
    except OSError:
        return False


def _test_card(test_number, test):
    meta = TEST_META[test_number]
    if not test:
        return (
            '<a class="card test-card not-run" href="#test%d">'
            '<div class="card-top"><span class="muted">TEST %d</span>'
            '<span class="badge neutral">NOT RUN</span></div>'
            "<h3>%s</h3><div class=\"scoreline muted\">—</div>"
            '<div class="card-metrics muted">This test was not requested for this run.</div>'
            "</a>" % (test_number, test_number, _esc(meta["name"]))
        )
    metrics = test.get("metrics") or {}
    stats = ((test.get("telemetry") or {}).get("stats") or {})
    score = test.get("score") or {}
    return (
        '<a class="card test-card" href="#test%d">'
        '<div class="card-top"><span class="muted">TEST %d</span>%s</div>'
        "<h3>%s</h3>"
        '<div class="scoreline">%s</div>'
        '<div class="card-metrics">'
        "<span>%s tok/s decode</span>"
        "<span>%s s TTFT</span>"
        "<span>%s s wall</span>"
        "<span>%s Wh</span>"
        "</div></a>"
        % (
            test_number,
            test_number,
            _status_badge(test.get("status")),
            _esc(meta["name"]),
            _score_html(score),
            _fmt_html(metrics.get("decode_tok_s"), 1),
            _fmt_html(metrics.get("ttft_s"), 2),
            _fmt_html(metrics.get("wall_time_s"), 1),
            _fmt_html(stats.get("energy_wh"), 2),
        )
    )


def _metrics_table(tests):
    rows = []
    for test_number in (1, 2, 3):
        test = tests.get(str(test_number))
        meta = TEST_META[test_number]
        if not test:
            rows.append(
                "<tr><td>Test %d — %s</td><td>—</td><td>—</td><td>—</td><td>—</td>"
                "<td>—</td><td>—</td><td>—</td><td>—</td><td>%s</td></tr>"
                % (test_number, _esc(meta["name"]), '<span class="badge neutral">NOT RUN</span>')
            )
            continue
        metrics = test.get("metrics") or {}
        stats = ((test.get("telemetry") or {}).get("stats") or {})
        rows.append(
            "<tr>"
            "<td><b>Test %d</b> — %s</td>"
            "<td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
            "<td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
            "</tr>"
            % (
                test_number,
                _esc(meta["name"]),
                _score_html(test.get("score")),
                _fmt_html(metrics.get("decode_tok_s"), 1),
                _fmt_html(metrics.get("ttft_s"), 2),
                _fmt_html(metrics.get("wall_time_s"), 1),
                _fmt_html(stats.get("energy_wh"), 2),
                _fmt_html(metrics.get("prompt_tokens")),
                _fmt_html(metrics.get("completion_tokens")),
                _fmt_html(metrics.get("reasoning_tokens")),
                _status_badge(test.get("status")),
            )
        )
    return (
        '<div class="table-wrap"><table class="metrics-table">'
        "<thead><tr><th>Test</th><th>Score</th><th>Decode tok/s</th><th>TTFT s</th>"
        "<th>Wall s</th><th>Energy Wh</th><th>Prompt tok</th><th>Completion tok</th>"
        "<th>Reasoning tok</th><th>Status</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _test1_section(test, run_dir):
    title = "Test 1 — 2D Physics Sandbox"
    if not test:
        return (
            '<section id="test1" class="panel section"><h2>%s %s</h2>'
            '<p class="muted">Not requested for this run.</p></section>'
            % (title, '<span class="badge neutral">NOT RUN</span>')
        )
    grading = test.get("grading") or {}
    checks = grading.get("checks") or []
    warnings = grading.get("warnings") or []
    metrics = test.get("metrics") or {}
    html_path = run_dir / "test1_physics.html"
    has_preview = html_path.is_file()

    check_rows = []
    for check in checks:
        check_rows.append(
            "<tr class=\"%s\"><td>%s</td><td>%s</td><td>%s/%s</td><td>%s</td></tr>"
            % (
                "pass" if check.get("passed") else "fail",
                "✓" if check.get("passed") else "✗",
                _esc(check.get("label", "")),
                _fmt_html(check.get("earned")),
                _fmt_html(check.get("points")),
                _esc(check.get("detail", "")),
            )
        )
    checks_html = (
        '<div class="table-wrap"><table class="check-table"><thead><tr>'
        "<th></th><th>Static check</th><th>Points</th><th>Detail</th></tr></thead><tbody>"
        + "".join(check_rows)
        + "</tbody></table></div>"
    ) if check_rows else '<p class="muted">No checks were recorded.</p>'

    warnings_html = ""
    if warnings:
        warnings_html = (
            '<div class="notice warn"><b>Warnings / observations</b><ul>'
            + "".join("<li>%s</li>" % _esc(item) for item in warnings)
            + "</ul></div>"
        )

    preview_html = (
        '<p class="note">%s</p>'
        '<button id="previewBtn" class="btn primary" data-src="test1_physics.html">'
        "▶ Launch live physics preview</button>"
        '<div class="preview-shell"><iframe id="previewFrame" title="Test 1 physics sandbox">'
        "</iframe></div>"
        % _esc(
            grading.get(
                "note",
                "Visual physics behavior can be verified in the live preview embedded below.",
            )
        )
    ) if has_preview else (
        '<div class="notice bad"><b>No extracted HTML file.</b> '
        "The model response did not contain a usable HTML code block, so the live "
        "preview is unavailable.</div>"
    )

    code_path = html_path if has_preview else None
    code_html = ""
    if code_path is not None:
        code = read_text(code_path, 250000)
        code_html = (
            '<details class="code-details"><summary>View extracted test1_physics.html '
            "(%d bytes)</summary><pre class=\"code\">%s</pre></details>"
            % (code_path.stat().st_size, _esc(code))
        )

    metrics_rows = [
        ("TTFT", metrics.get("ttft_s"), 3, " s"),
        ("Wall time", metrics.get("wall_time_s"), 2, " s"),
        ("Decode", metrics.get("decode_tok_s"), 2, " tok/s"),
        ("Prompt tokens", metrics.get("prompt_tokens"), 0, ""),
        ("Completion tokens", metrics.get("completion_tokens"), 0, ""),
        ("Reasoning tokens", metrics.get("reasoning_tokens"), 0, ""),
        ("Chunks", metrics.get("chunk_count"), 0, ""),
        ("Finish reason", metrics.get("finish_reason"), 0, ""),
    ]
    metrics_html = (
        '<div class="table-wrap"><table class="kv-table"><tbody>'
        + "".join(
            "<tr><th>%s</th><td>%s</td></tr>" % (_esc(label), _fmt_html(value, digits, suffix))
            for label, value, digits, suffix in metrics_rows
        )
        + "</tbody></table></div>"
    )

    return (
        '<section id="test1" class="panel section">'
        '<div class="section-head"><h2>%s</h2><div>%s %s</div></div>'
        '<div class="grid two">'
        '<div><h3>Automated static checks</h3>%s%s</div>'
        '<div><h3>Inference</h3>%s%s</div>'
        "</div>%s</section>"
        % (
            title,
            _status_badge(test.get("status")),
            _score_html(test.get("score")),
            checks_html,
            warnings_html,
            metrics_html,
            preview_html,
            code_html,
        )
    )


def _test2_section(test, run_dir):
    title = "Test 2 — 5-Server Rack Logic Puzzle"
    if not test:
        return (
            '<section id="test2" class="panel section"><h2>%s %s</h2>'
            '<p class="muted">Not requested for this run.</p></section>'
            % (title, '<span class="badge neutral">NOT RUN</span>')
        )
    grading = test.get("grading") or {}
    parsed = grading.get("parsed") or {}
    ground_truth = grading.get("ground_truth") or GROUND_TRUTH_TEST2

    def actual_for(slot):
        value = parsed.get(slot)
        if value is None:
            value = parsed.get(str(slot))
        return value or {}

    gt_rows = []
    model_rows = []
    for slot in range(1, 6):
        expected = ground_truth.get(slot) or GROUND_TRUTH_TEST2[slot]
        actual = actual_for(slot)
        gt_rows.append(
            "<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (slot, _esc(expected["server"]), _esc(expected["os"]), _esc(expected["storage"]))
        )
        cells = []
        for key in ("server", "os", "storage"):
            value = actual.get(key)
            if value is None:
                cells.append('<td class="mismatch">—</td>')
            else:
                matched = str(value) == str(expected[key])
                cells.append(
                    '<td class="%s">%s</td>'
                    % ("match" if matched else "mismatch", _esc(value))
                )
        model_rows.append("<tr><td>%d</td>%s</tr>" % (slot, "".join(cells)))

    format_badge = _badge(
        grading.get("format_pass"),
        "ONLY TABLE",
        "EXTRA TEXT / BAD SHAPE",
    )
    match_badge = _badge(grading.get("match"), "EXACT MATCH", "MISMATCH")
    mismatch_html = ""
    if grading.get("mismatches"):
        mismatch_html = (
            '<div class="notice bad"><b>Mismatched rows</b><ul>'
            + "".join(
                "<li>Slot %s: expected %s, got %s</li>"
                % (
                    _esc(item.get("slot")),
                    _esc(json.dumps(item.get("expected"), ensure_ascii=False)),
                    _esc(json.dumps(item.get("actual"), ensure_ascii=False)),
                )
                for item in grading["mismatches"]
            )
            + "</ul></div>"
        )
    else:
        mismatch_html = '<div class="notice ok"><b>All five slots match the unique solution.</b></div>'

    format_note = ""
    if not grading.get("format_pass"):
        format_note = (
            '<div class="notice warn"><b>Strict formatting failed:</b> %s</div>'
            % _esc(grading.get("parse_error") or "output was not exactly a 5-row Markdown table")
        )
        if grading.get("extra_lines"):
            format_note += (
                '<details class="code-details"><summary>Extra lines found</summary>'
                '<pre class="code">%s</pre></details>'
                % _esc("\n".join(grading.get("extra_lines")[:30]))
            )

    raw_output = read_text(run_dir / "test2_response.txt", 80000)
    raw_html = (
        '<details class="code-details"><summary>Raw Test 2 output</summary>'
        '<pre class="code">%s</pre></details>' % _esc(raw_output)
    )
    return (
        '<section id="test2" class="panel section">'
        '<div class="section-head"><h2>%s</h2><div>%s %s %s</div></div>'
        '<div class="grid two">'
        '<div><h3>Ground truth</h3><div class="table-wrap"><table class="diff-table">'
        "<thead><tr><th>Slot</th><th>Server</th><th>OS</th><th>Storage</th></tr></thead>"
        "<tbody>%s</tbody></table></div></div>"
        '<div><h3>Model output</h3><div class="table-wrap"><table class="diff-table">'
        "<thead><tr><th>Slot</th><th>Server</th><th>OS</th><th>Storage</th></tr></thead>"
        "<tbody>%s</tbody></table></div></div>"
        "</div>%s%s%s</section>"
        % (
            title,
            format_badge,
            match_badge,
            _score_html(test.get("score")),
            "".join(gt_rows),
            "".join(model_rows),
            mismatch_html,
            format_note,
            raw_html,
        )
    )


def _test3_section(test, run_dir):
    title = "Test 3 — Thread-Safe TTL LRU Cache Debugging"
    if not test:
        return (
            '<section id="test3" class="panel section"><h2>%s %s</h2>'
            '<p class="muted">Not requested for this run.</p></section>'
            % (title, '<span class="badge neutral">NOT RUN</span>')
        )
    grading = test.get("grading") or {}
    selftest = grading.get("selftest") or {}
    verify = grading.get("verify") or {}
    checks = verify.get("checks") or []
    check_rows = []
    for check in checks:
        check_rows.append(
            "<tr class=\"%s\"><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (
                "pass" if check.get("passed") else "fail",
                "✓" if check.get("passed") else "✗",
                _esc(check.get("name", "")),
                _esc(check.get("detail", "")),
                _fmt_html(check.get("duration_s"), 2, " s"),
            )
        )
    if not check_rows:
        check_rows.append(
            '<tr class="fail"><td>✗</td><td>Harness did not produce checks</td>'
            '<td colspan="2">%s</td></tr>' % _esc(verify.get("error") or "unknown error")
        )
    checks_html = (
        '<div class="table-wrap"><table class="check-table"><thead><tr>'
        "<th></th><th>Independent check</th><th>Detail</th><th>Time</th></tr></thead><tbody>"
        + "".join(check_rows)
        + "</tbody></table></div>"
    )

    selftest_badge = _badge(selftest.get("passed"), "SELF-TEST PASS", "SELF-TEST FAIL")
    verify_badge = _badge(
        (verify.get("passed") or 0) >= 6,
        "6/6 INDEPENDENT",
        "%s/6 INDEPENDENT" % (verify.get("passed") or 0),
    )
    selftest_detail = (
        '<p class="muted">Direct <code>python test3_cache.py</code>: rc=%s, '
        "duration=%s s, own-test markers=%s</p>"
        % (
            _fmt_html(selftest.get("returncode")),
            _fmt_html(selftest.get("duration_s"), 2),
            "yes" if selftest.get("has_tests") else "no",
        )
    )
    output_html = (
        '<details class="code-details"><summary>Self-test stdout / stderr</summary>'
        '<pre class="code">%s\n--- stderr ---\n%s</pre></details>'
        % (_esc(selftest.get("stdout") or ""), _esc(selftest.get("stderr") or ""))
    )
    code = read_text(run_dir / "test3_cache.py", 180000)
    code_html = (
        '<details class="code-details"><summary>View extracted test3_cache.py</summary>'
        '<pre class="code">%s</pre></details>' % _esc(code)
    ) if code else '<p class="muted">No Python code was extracted.</p>'

    verify_output = read_text(run_dir / "test3_verify_stdout.txt", 40000)
    verify_stderr = read_text(run_dir / "test3_verify_stderr.txt", 20000)
    verify_details = (
        '<details class="code-details"><summary>Independent harness output</summary>'
        '<pre class="code">%s\n--- stderr ---\n%s</pre></details>'
        % (_esc(verify_output), _esc(verify_stderr))
    )

    return (
        '<section id="test3" class="panel section">'
        '<div class="section-head"><h2>%s</h2><div>%s %s %s</div></div>'
        '<div class="grid two">'
        '<div><h3>Direct execution</h3>%s%s%s</div>'
        '<div><h3>Independent 5-bug grader</h3>%s%s</div>'
        "</div>%s</section>"
        % (
            title,
            selftest_badge,
            verify_badge,
            _score_html(test.get("score")),
            selftest_detail,
            output_html,
            verify.get("error") and '<div class="notice warn">%s</div>' % _esc(verify["error"]) or "",
            checks_html,
            verify_details,
            code_html,
        )
    )


def _telemetry_section(tests):
    chips = []
    stats_rows = []
    has_any = False
    for test_number in (1, 2, 3):
        test = tests.get(str(test_number))
        if not test:
            continue
        telemetry = test.get("telemetry") or {}
        series = telemetry.get("series") or {}
        has_series = bool(series.get("t_s"))
        has_any = has_any or has_series
        chips.append(
            '<button class="chip%s" data-test="%d"%s>Test %d</button>'
            % (
                " active" if has_series else "",
                test_number,
                "" if has_series else " disabled",
                test_number,
            )
        )
        stats = telemetry.get("stats") or {}
        stats_rows.append(
            "<tr><td><b>Test %d</b> — %s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
            "<td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (
                test_number,
                _esc(TEST_META[test_number]["name"]),
                _fmt_html(stats.get("active_duration_s"), 1, " s"),
                _fmt_html(stats.get("avg_power_w"), 1, " W"),
                _fmt_html(stats.get("peak_power_w"), 1, " W"),
                _fmt_html(stats.get("energy_wh"), 2, " Wh"),
                _fmt_html(stats.get("avg_gpu_pct"), 1, " %"),
                _fmt_html(stats.get("peak_gpu_temp_c"), 1, " °C"),
                _fmt_html(stats.get("peak_cpu_temp_c"), 1, " °C"),
                _fmt_html(stats.get("avg_gtt_gb"), 2, " GB"),
            )
        )
    stats_table = (
        '<div class="table-wrap"><table class="metrics-table"><thead><tr>'
        "<th>Test</th><th>Active</th><th>Avg power</th><th>Peak power</th><th>Energy</th>"
        "<th>Avg GPU</th><th>Peak GPU temp</th><th>Peak CPU temp</th><th>Avg GTT</th>"
        "</tr></thead><tbody>"
        + "".join(stats_rows)
        + "</tbody></table></div>"
    ) if stats_rows else '<p class="muted">No telemetry stats available.</p>'

    empty_message = (
        '<div class="notice warn"><b>No telemetry series available.</b> The hub may be '
        "unreachable, or these tests were too short to collect samples. The LLM "
        "benchmarks still ran normally.</div>"
    )
    charts = (
        '<div class="grid three chart-grid">'
        '<div class="chart-card"><h3>Cluster power <span class="unit">W</span></h3>'
        '<div class="chart-wrap"><canvas id="chartPower"></canvas></div></div>'
        '<div class="chart-card"><h3>Average GPU load <span class="unit">%</span></h3>'
        '<div class="chart-wrap"><canvas id="chartGpu"></canvas></div></div>'
        '<div class="chart-card"><h3>Peak GPU temperature <span class="unit">°C</span></h3>'
        '<div class="chart-wrap"><canvas id="chartGpuTemp"></canvas></div></div>'
        "</div>"
    )
    return (
        '<section id="telemetry" class="panel section">'
        '<div class="section-head"><h2>Cluster telemetry</h2>'
        '<div class="chips">%s</div></div>'
        '%s%s<p class="note">Hub samples are collected at roughly 1 Hz. Cluster power '
        "is the sum of node power at each tick; energy is the trapezoidal integral of "
        "that series. Use the chips (or the Chart.js legend) to switch tests.</p>"
        "</section>"
        % ("".join(chips), charts if has_any else empty_message, stats_table)
    )


def _history_section(history):
    if not history:
        return (
            '<section id="history" class="panel section"><h2>Historical runs</h2>'
            '<p class="muted">No previous runs found under <code>runs/*/summary.json</code>.</p>'
            "</section>"
        )
    rows = []
    for index, entry in enumerate(history):
        tests_text = ", ".join(str(item) for item in (entry.get("tests") or []))
        link = ""
        if entry.get("current"):
            link = (
                '<a class="btn small" href="report.html" target="_blank" '
                'rel="noopener">open report</a>'
            )
        elif entry.get("report_exists"):
            link = (
                '<a class="btn small" href="../%s/report.html" target="_blank" '
                'rel="noopener">open report</a>'
                % _esc(urllib.parse.quote(entry.get("dir") or ""))
            )
        delta_html = '<span class="muted">—</span>'
        if index + 1 < len(history):
            previous = history[index + 1]
            try:
                delta = float(entry.get("percent") or 0) - float(
                    previous.get("percent") or 0
                )
                delta_class = "up" if delta > 0 else ("down" if delta < 0 else "")
                delta_html = '<span class="delta %s">%+.1f pp</span>' % (
                    delta_class,
                    delta,
                )
            except (TypeError, ValueError):
                delta_html = '<span class="muted">—</span>'
        rows.append(
            '<tr class="%s"><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>'
            "<td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (
                "current" if entry.get("current") else "",
                _esc(str(entry.get("started_at") or "").replace("T", " ")),
                _esc(entry.get("label") or "—"),
                _esc(entry.get("model") or "—"),
                _esc(tests_text or "—"),
                "%s/%s <span class=\"muted\">(%s%%)</span>"
                % (
                    _esc(entry.get("earned")),
                    _esc(entry.get("possible")),
                    _fmt_html(entry.get("percent"), 1),
                ),
                delta_html,
                _fmt_html(entry.get("avg_decode_tok_s"), 1),
                _fmt_html(entry.get("avg_ttft_s"), 2),
                _fmt_html(entry.get("total_wall_s"), 1),
                _fmt_html(entry.get("energy_wh"), 2),
                link,
            )
        )
    return (
        '<section id="history" class="panel section">'
        '<div class="section-head"><h2>Historical runs</h2>'
        '<span class="muted">scanned from runs/*/summary.json</span></div>'
        '<div class="table-wrap"><table class="history-table"><thead><tr>'
        "<th>Started</th><th>Label</th><th>Model</th><th>Tests</th><th>Score</th>"
        "<th>Δ score</th><th>Avg decode tok/s</th><th>Avg TTFT s</th><th>Total wall s</th>"
        "<th>Energy Wh</th><th>Report</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div></section>"
    )


REPORT_CSS = r"""
:root {
  --bg: #080c12;
  --bg2: #0c121b;
  --panel: #0f1722;
  --panel2: #131d2a;
  --border: #223246;
  --border-soft: rgba(255,255,255,.07);
  --text: #e6edf5;
  --muted: #8b9bb0;
  --accent: #4cc9f0;
  --accent2: #7c5cff;
  --green: #3ddc97;
  --red: #ff5c7a;
  --amber: #ffd166;
  --shadow: 0 18px 50px rgba(0,0,0,.35);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background:
    radial-gradient(1200px 700px at 12% -10%, rgba(76,201,240,.12), transparent 55%),
    radial-gradient(900px 600px at 95% 0%, rgba(124,92,255,.13), transparent 50%),
    linear-gradient(180deg, #080c12 0%, #0b1119 45%, #080c12 100%);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55;
  min-height: 100vh;
  padding: 28px 22px 60px;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace; }
.wrap { max-width: 1280px; margin: 0 auto; }
.hero {
  display: flex; align-items: flex-end; justify-content: space-between; gap: 24px;
  padding: 30px 30px 26px; border: 1px solid var(--border);
  border-radius: 22px;
  background: linear-gradient(135deg, rgba(19,29,42,.95), rgba(10,16,24,.96));
  box-shadow: var(--shadow);
}
.eyebrow { color: var(--accent); font-size: 11px; letter-spacing: .2em; font-weight: 700; }
h1 { margin: 8px 0 10px; font-size: clamp(25px, 3.2vw, 40px); line-height: 1.1; letter-spacing: -.03em; }
.hero h1 span { color: var(--muted); font-weight: 500; }
.hero .meta { color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 8px 18px; }
.hero .meta b { color: #c9d6e5; font-weight: 600; }
.hero-score { text-align: right; min-width: 150px; }
.bigscore { font-size: 46px; font-weight: 800; letter-spacing: -.04em; line-height: 1; }
.bigscore span { font-size: 20px; color: var(--muted); font-weight: 600; }
.hero-score small { color: var(--muted); text-transform: uppercase; letter-spacing: .14em; font-size: 10px; }
.toc {
  display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 22px;
}
.toc a {
  color: #b9c7d8; font-size: 12px; padding: 7px 11px; border: 1px solid var(--border-soft);
  border-radius: 999px; background: rgba(255,255,255,.02);
}
.toc a:hover { border-color: var(--accent); color: var(--accent); text-decoration: none; }
.panel {
  background: linear-gradient(180deg, rgba(19,29,42,.88), rgba(12,18,27,.92));
  border: 1px solid var(--border);
  border-radius: 18px;
  box-shadow: var(--shadow);
}
.section { padding: 24px 26px; margin: 0 0 20px; }
.section h2 { margin: 0 0 4px; font-size: 21px; letter-spacing: -.02em; }
.section h3 { margin: 0 0 12px; font-size: 14px; color: #b9c7d8; letter-spacing: .01em; }
.section-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 14px; flex-wrap: wrap; margin-bottom: 16px; }
.section-head > div:last-child { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 16px 0 20px; }
.card {
  display: block; padding: 18px; border-radius: 14px; border: 1px solid var(--border);
  background: linear-gradient(180deg, rgba(19,29,42,.8), rgba(11,17,25,.85));
  color: var(--text); min-height: 148px;
}
.card:hover { border-color: rgba(76,201,240,.55); text-decoration: none; transform: translateY(-1px); }
.card.not-run { opacity: .62; }
.card-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
.card h3 { margin: 0 0 8px; font-size: 15px; color: #eef5fc; }
.scoreline { font-size: 30px; font-weight: 800; letter-spacing: -.03em; line-height: 1.1; }
.scoreline span { font-size: 14px; color: var(--muted); font-weight: 600; }
.scoreline.muted { color: var(--muted); }
.card-metrics { display: flex; flex-wrap: wrap; gap: 6px 12px; color: var(--muted); font-size: 11px; margin-top: 12px; }
.muted { color: var(--muted); }
.unit { color: var(--muted); font-size: 11px; font-weight: 500; }
.badge {
  display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px;
  border-radius: 999px; font-size: 10px; font-weight: 800; letter-spacing: .08em;
  border: 1px solid transparent; text-transform: uppercase; white-space: nowrap;
}
.badge.ok { color: #06251a; background: var(--green); }
.badge.bad { color: #2b0711; background: var(--red); }
.badge.warn { color: #2a1c00; background: var(--amber); }
.badge.neutral { color: #9fb0c5; border-color: var(--border); background: rgba(255,255,255,.03); }
.table-wrap { overflow-x: auto; border: 1px solid var(--border-soft); border-radius: 12px; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: 9px 11px; border-bottom: 1px solid var(--border-soft); text-align: left; font-size: 12.5px; vertical-align: top; }
th { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; background: rgba(255,255,255,.018); }
tr:last-child td { border-bottom: 0; }
.num, .metrics-table td:nth-child(n+3) { font-variant-numeric: tabular-nums; }
.metrics-table td:nth-child(2) { white-space: nowrap; }
.score-mini { font-weight: 800; font-size: 14px; }
.score-mini span { color: var(--muted); font-weight: 600; font-size: 11px; }
.grid { display: grid; gap: 18px; }
.grid.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid.three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.check-table td:first-child, .diff-table td:first-child { width: 26px; text-align: center; font-weight: 800; }
tr.pass td:first-child { color: var(--green); }
tr.fail td:first-child { color: var(--red); }
tr.pass { background: rgba(61,220,151,.035); }
tr.fail { background: rgba(255,92,122,.045); }
.diff-table td.match { background: rgba(61,220,151,.14); }
.diff-table td.mismatch { background: rgba(255,92,122,.16); color: #ffd7df; }
.kv-table th { width: 42%; }
.notice { border-radius: 12px; padding: 12px 14px; margin: 12px 0; font-size: 12.5px; border: 1px solid var(--border); }
.notice ul { margin: 7px 0 0 18px; padding: 0; }
.notice.ok { background: rgba(61,220,151,.08); border-color: rgba(61,220,151,.25); }
.notice.warn { background: rgba(255,209,102,.07); border-color: rgba(255,209,102,.25); }
.notice.bad { background: rgba(255,92,122,.08); border-color: rgba(255,92,122,.28); }
.note { color: var(--muted); font-size: 12px; margin: 12px 0; }
.btn {
  display: inline-flex; align-items: center; gap: 7px; border-radius: 10px;
  padding: 9px 13px; font-size: 12px; font-weight: 700; cursor: pointer;
  color: #b9c7d8; background: rgba(255,255,255,.03); border: 1px solid var(--border);
  text-decoration: none;
}
.btn:hover { border-color: var(--accent); color: var(--accent); text-decoration: none; }
.btn.primary { color: #04131a; background: linear-gradient(135deg, var(--accent), #7ee0ff); border: 0; }
.btn.small { padding: 5px 8px; font-size: 10px; }
.preview-shell { margin-top: 12px; }
#previewFrame {
  display: none; width: 100%; height: 680px; border: 1px solid var(--border);
  border-radius: 14px; background: #fff;
}
#previewFrame.visible { display: block; }
.code-details { margin-top: 14px; border: 1px solid var(--border-soft); border-radius: 12px; background: rgba(0,0,0,.16); }
.code-details summary { cursor: pointer; padding: 11px 13px; color: var(--accent); font-size: 12px; font-weight: 700; }
pre.code {
  margin: 0; padding: 14px; border-top: 1px solid var(--border-soft);
  max-height: 560px; overflow: auto; font-size: 11.5px; line-height: 1.55;
  color: #c9d6e5; background: rgba(0,0,0,.2); white-space: pre;
}
.chips { display: flex; gap: 8px; flex-wrap: wrap; }
.chip {
  border: 1px solid var(--border); border-radius: 999px; padding: 6px 11px;
  background: rgba(255,255,255,.02); color: var(--muted); font-size: 11px;
  font-weight: 800; letter-spacing: .06em; cursor: pointer;
}
.chip.active { color: #04131a; background: var(--accent); border-color: var(--accent); }
.chip:disabled { opacity: .4; cursor: not-allowed; }
.chart-grid { margin-top: 16px; }
.chart-card { border: 1px solid var(--border-soft); border-radius: 14px; padding: 14px; background: rgba(0,0,0,.12); min-width: 0; }
.chart-wrap { position: relative; height: 300px; }
.chart-wrap canvas { width: 100% !important; height: 100% !important; }
.empty { color: var(--muted); font-size: 12px; padding: 30px 8px; text-align: center; }
.history-table tr.current td { background: rgba(76,201,240,.07); }
.delta { font-weight: 800; font-variant-numeric: tabular-nums; }
.delta.up { color: var(--green); }
.delta.down { color: var(--red); }
footer { text-align: center; color: #617187; font-size: 11px; padding: 24px 0 0; }
footer code { color: #8b9bb0; }
@media (max-width: 980px) {
  .grid.two, .grid.three, .cards { grid-template-columns: 1fr; }
  .hero { flex-direction: column; align-items: flex-start; }
  .hero-score { text-align: left; }
  body { padding: 16px 12px 40px; }
  .section { padding: 18px; }
}
"""


REPORT_JS = r"""
(function () {
  var COLORS = { "1": "#4cc9f0", "2": "#f72585", "3": "#ffd166" };
  var NAMES = { "1": "Physics", "2": "Puzzle", "3": "TTL cache" };
  var charts = {};
  var chips = Array.prototype.slice.call(document.querySelectorAll(".chip[data-test]"));
  var activeTests = {};
  chips.forEach(function (chip) {
    if (chip.classList.contains("active")) { activeTests[chip.dataset.test] = true; }
  });

  function makeChart(canvasId, key, label, unit) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) { return; }
    if (typeof Chart === "undefined") {
      canvas.parentElement.innerHTML = '<div class="empty">Chart.js could not be loaded from the CDN. The telemetry table above still contains the summary values.</div>';
      return;
    }
    var datasets = [];
    ["1", "2", "3"].forEach(function (test) {
      var series = TELEMETRY[test];
      if (!series || !series.t_s || !series.t_s.length) { return; }
      var ys = series[key] || [];
      datasets.push({
        label: "Test " + test + " · " + (NAMES[test] || ""),
        testId: test,
        data: series.t_s.map(function (x, i) { return { x: x, y: (ys[i] === undefined ? null : ys[i]) }; }),
        borderColor: COLORS[test],
        backgroundColor: COLORS[test] + "22",
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 4,
        tension: 0.25,
        spanGaps: true
      });
    });
    if (!datasets.length) {
      canvas.parentElement.innerHTML = '<div class="empty">No telemetry series for this metric.</div>';
      return;
    }
    charts[canvasId] = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: { datasets: datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: {
          legend: { labels: { color: "#c9d6e5", usePointStyle: true, boxWidth: 8 } },
          tooltip: {
            callbacks: {
              label: function (context) {
                var value = context.parsed.y;
                var text = (value === null || value === undefined) ? "n/a" : Number(value).toFixed(2);
                return context.dataset.label + ": " + text + " " + unit;
              }
            }
          }
        },
        scales: {
          x: {
            type: "linear",
            title: { display: true, text: "seconds since run start", color: "#8b9bb0" },
            grid: { color: "rgba(255,255,255,.05)" },
            ticks: { color: "#8b9bb0", maxTicksLimit: 10 }
          },
          y: {
            beginAtZero: false,
            title: { display: true, text: label, color: "#8b9bb0" },
            grid: { color: "rgba(255,255,255,.05)" },
            ticks: { color: "#8b9bb0" }
          }
        }
      }
    });
  }

  chips.forEach(function (button) {
    button.addEventListener("click", function () {
      var test = button.dataset.test;
      if (activeTests[test]) { delete activeTests[test]; } else { activeTests[test] = true; }
      button.classList.toggle("active", !!activeTests[test]);
      Object.keys(charts).forEach(function (id) {
        var chart = charts[id];
        chart.data.datasets.forEach(function (dataset, index) {
          chart.setDatasetVisibility(index, !!activeTests[String(dataset.testId)]);
        });
        chart.update();
      });
    });
  });

  makeChart("chartPower", "cluster_power_w", "Cluster power", "W");
  makeChart("chartGpu", "avg_gpu_pct", "Average GPU load", "%");
  makeChart("chartGpuTemp", "peak_gpu_temp_c", "Peak GPU temperature", "°C");

  var previewBtn = document.getElementById("previewBtn");
  if (previewBtn) {
    previewBtn.addEventListener("click", function () {
      var frame = document.getElementById("previewFrame");
      if (!frame) { return; }
      if (!frame.dataset.loaded) {
        frame.src = previewBtn.dataset.src;
        frame.dataset.loaded = "1";
      }
      frame.classList.add("visible");
      frame.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
})();
"""


def build_report(summary, run_dir, history):
    run_dir = Path(run_dir)
    tests = summary.get("tests") or {}
    totals = summary.get("totals") or {}
    telemetry_payload = {}
    for test_number in (1, 2, 3):
        test = tests.get(str(test_number))
        if not test:
            continue
        series = ((test.get("telemetry") or {}).get("series") or {})
        if series.get("t_s"):
            telemetry_payload[str(test_number)] = series

    label = summary.get("label") or "unlabeled"
    run_id = summary.get("run_id") or run_dir.name
    total_earned = totals.get("earned", 0)
    total_possible = totals.get("possible", 0)
    status = summary.get("status") or "completed"
    status_class = "ok" if status == "completed" else ("warn" if status == "interrupted" else "bad")
    status_label = status.replace("_", " ").upper()

    header = (
        '<div class="wrap">'
        '<header class="hero">'
        "<div>"
        '<div class="eyebrow">LOCAL AI BENCHMARK</div>'
        "<h1>%s <span>· AI run report</span></h1>"
        '<div class="meta">'
        "<span><b>label</b> %s</span>"
        "<span><b>run</b> %s</span>"
        "<span><b>model</b> %s</span>"
        "<span><b>started</b> %s</span>"
        "<span><b>duration</b> %s s</span>"
        '<span><span class="badge %s">%s</span></span>'
        "</div></div>"
        '<div class="hero-score"><div class="bigscore">%s<span>/%s</span></div>'
        "<small>total score</small></div>"
        "</header>"
        '<nav class="toc">'
        '<a href="#scorecard">Scorecard</a>'
        '<a href="#test1">Test 1 · Physics</a>'
        '<a href="#test2">Test 2 · Puzzle</a>'
        '<a href="#test3">Test 3 · TTL cache</a>'
        '<a href="#telemetry">Telemetry</a>'
        '<a href="#history">Historical runs</a>'
        "</nav>"
        % (
            _esc(label),
            _esc(label),
            _esc(run_id),
            _esc(summary.get("model") or ""),
            _esc(summary.get("started_at") or ""),
            _fmt_html(summary.get("duration_s"), 1),
            status_class,
            _esc(status_label),
            _fmt_html(total_earned),
            _fmt_html(total_possible),
        )
    )

    scorecard = (
        '<section id="scorecard" class="panel section">'
        '<div class="section-head"><h2>Executive scorecard</h2>'
        '<span class="muted">%s / %s points · %s%%</span></div>'
        '<div class="cards">%s%s%s</div>'
        "%s"
        "</section>"
        % (
            _fmt_html(total_earned),
            _fmt_html(total_possible),
            _fmt_html(totals.get("percent"), 1),
            _test_card(1, tests.get("1")),
            _test_card(2, tests.get("2")),
            _test_card(3, tests.get("3")),
            _metrics_table(tests),
        )
    )

    body = (
        header
        + '<main>'
        + scorecard
        + _test1_section(tests.get("1"), run_dir)
        + _test2_section(tests.get("2"), run_dir)
        + _test3_section(tests.get("3"), run_dir)
        + _telemetry_section(tests)
        + _history_section(history)
        + "</main>"
        + '<footer>Generated by <code>run_benchmarks.py</code> · '
        "standard library only · Chart.js loaded from jsDelivr CDN · "
        "telemetry from the local cluster hub</footer>"
        + "</div>"
    )

    document = (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>AI Benchmark Report — %s</title>\n"
        "<style>%s</style>\n"
        "</head>\n<body>\n%s\n"
        '<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>\n'
        "<script>\nconst TELEMETRY = %s;\n%s\n</script>\n"
        "</body>\n</html>\n"
        % (
            _esc(label),
            REPORT_CSS,
            body,
            json_for_script(telemetry_payload),
            REPORT_JS,
        )
    )
    return document


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Automated single-command local AI benchmark suite (stdlib only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--label", default="", help="optional run tag, e.g. usb4-v2-cables or dspark-on")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="OpenAI-compatible chat completions URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model id to run")
    parser.add_argument("--hub-url", default=DEFAULT_HUB_URL, help="cluster telemetry hub base URL")
    parser.add_argument("--tests", default="1,2,3", help="comma-separated subset, e.g. 2,3")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="per-request timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="completion token limit per request")
    parser.add_argument("--dry-run", action="store_true", help="verify API + hub connectivity and exit")
    args = parser.parse_args(argv)

    raw_tests = (args.tests or "").strip()
    if raw_tests.lower() in ("", "all"):
        parsed_tests = [1, 2, 3]
    else:
        parsed_tests = []
        for piece in raw_tests.split(","):
            piece = piece.strip()
            if not piece:
                continue
            try:
                number = int(piece)
            except ValueError:
                parser.error("--tests must be a comma-separated subset of 1-7 (got %r)" % piece)
            if number not in (1, 2, 3, 4, 5, 6, 7):
                parser.error("--tests values must be 1-7 (got %r)" % number)
            parsed_tests.append(number)
        parsed_tests = sorted(set(parsed_tests))
    if not parsed_tests:
        parser.error("--tests selected no tests")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")

    args.tests = parsed_tests
    args.api_url = normalize_chat_url(args.api_url)
    args.hub_url = (args.hub_url or DEFAULT_HUB_URL).rstrip("/")
    args.hub_label = safe_label(args.label, fallback="bench")
    return args


def print_final_scorecard(summary, logger):
    logger.info("")
    logger.info("=" * 74)
    logger.info("RESULTS - run %s" % summary["run_id"])
    logger.info("=" * 74)
    for number in summary["tests_requested"]:
        test = summary["tests"][str(number)]
        logger.info(
            "Test %d  %-32s %2s/%-2s  %s"
            % (
                number,
                test["name"],
                test["score"]["earned"],
                test["score"]["possible"],
                test["status"].upper(),
            )
        )
    totals = summary["totals"]
    logger.ok(
        "TOTAL %s/%s (%.1f%%) across %d test(s)"
        % (
            totals["earned"],
            totals["possible"],
            totals["percent"],
            len(summary["tests_requested"]),
        )
    )


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    args = parse_args(argv)
    run_dir = make_run_dir(os.getcwd(), args.label)
    run_id = run_dir.name
    logger = Logger(run_dir / "run.log")
    logger.info("=" * 74)
    logger.info("Local AI benchmark suite")
    logger.info("run id       : %s" % run_id)
    logger.info("output folder: %s" % run_dir)
    logger.info("API          : %s" % args.api_url)
    logger.info("model        : %s" % args.model)
    logger.info("hub          : %s" % args.hub_url)
    logger.info("tests        : %s" % ",".join(str(t) for t in args.tests))
    logger.info("timeout      : %.0f s  | max_tokens: %d" % (args.timeout, args.max_tokens))
    logger.info("=" * 74)

    # Tests 4-7 are the context/agent-turn suite; they own their own artifact
    # format and never touch the hub telemetry or the HTML report.
    context_tests = [t for t in args.tests if t in CONTEXT_TESTS]
    legacy_tests = [t for t in args.tests if t not in CONTEXT_TESTS]
    if context_tests:
        if legacy_tests:
            logger.error("tests 1-3 and 4-7 cannot share a run; invoke them separately")
            return 2
        return run_context_suite(args, run_dir, logger)

    hub = HubClient(args.hub_url, logger)
    atexit.register(hub.emergency_stop)
    try:
        if args.dry_run:
            return run_dry_run(args, run_dir, logger)

        started_epoch = time.time()
        live = hub.probe()
        if live is None:
            logger.warn(
                "hub unreachable at %s: %s - continuing without cluster telemetry"
                % (args.hub_url, hub.last_error)
            )
        else:
            nodes = live.get("nodes") or {}
            online = sum(
                1 for node in nodes.values() if isinstance(node, dict) and node.get("online")
            )
            logger.ok(
                "hub online: %d/%d node(s) reporting, active_run_id=%s"
                % (online, len(nodes), live.get("active_run_id"))
            )
            if live.get("active_run_id") is not None:
                logger.warn(
                    "hub already has an active run (%s); starting this benchmark will "
                    "replace the active run id" % live.get("active_run_id")
                )

        results = {}
        interrupted = False
        try:
            for test_number in args.tests:
                try:
                    results[test_number] = run_test(
                        test_number, args, hub, run_dir, logger
                    )
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    logger.error("test %d failed unexpectedly: %s" % (test_number, exc))
                    logger.error(traceback.format_exc())
                    results[test_number] = _error_result(
                        test_number, "%s: %s" % (type(exc).__name__, exc)
                    )
        except KeyboardInterrupt:
            interrupted = True
            logger.warn("interrupted by user; stopping hub logging and writing partial report")
        finally:
            hub.stop()

        finished_epoch = time.time()
        if interrupted:
            status = "interrupted"
        elif any(
            test.get("status") != "ok" for test in results.values()
        ):
            status = "completed_with_errors"
        else:
            status = "completed"
        summary = build_summary(
            args, run_id, started_epoch, finished_epoch, args.tests, results, hub, status
        )
        summary["report_path"] = "report.html"
        summary_path = run_dir / "summary.json"
        write_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False))
        history = scan_history(run_dir.parent, run_id)
        report_error = None
        try:
            report_html = build_report(summary, run_dir, history)
            write_text(run_dir / "report.html", report_html)
            logger.ok("report written: %s" % (run_dir / "report.html"))
        except Exception as exc:
            report_error = "%s: %s" % (type(exc).__name__, exc)
            logger.error("report generation failed: %s" % report_error)
            logger.error(traceback.format_exc())
        logger.ok("summary written: %s" % summary_path)
        print_final_scorecard(summary, logger)
        logger.info("Artifacts: %s" % run_dir)
        if report_error:
            return 1
        if interrupted:
            return 130
        return 0 if status == "completed" else 1
    finally:
        logger.close()


if __name__ == "__main__":
    sys.exit(main())


