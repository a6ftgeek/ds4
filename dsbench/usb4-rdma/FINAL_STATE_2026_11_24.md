# FINAL STATE — `ds41f-q4` 4-node TP=4 over the USB4 RDMA ring

Verified 2026-11-24 on `feat/rocm-tp-full-stack`, HEAD `d6c3f84`, tree clean, nothing
pushed. Nodes 192.168.1.101-104 (node1-4), ranks 0-3, switchless USB4 ring, RoCE v2.
**This section supersedes the earlier per-phase results above where they differ:** vision
now works, and text prefill at TP=4 is 7.34x faster.

## Config

| item | value |
|---|---|
| model | DS4 `ds41f-q4`, 518,596,067,328 B, V4.1 Flash |
| topology | 4-node TP=4, `--transport usb4-rdma`, ring 192.168.1.101-104 |
| context | `CTX=1048576` |
| vision | `--vision gguf/DeepSeek-V4.1-Flash-Vision.gguf`, enabled |
| binary | `ds4` md5 `edacd28798141a279293024641e61800`, identical on all four nodes |

## Vision — VERIFIED

Request: `POST /v1/chat/completions` with a 3308-byte PNG (4412 b64) as an `image_url`
data URI. The 560x560 image contains a red circle (top-left), a blue square (top-right),
"CAT" in black, "347" in green.

Response (HTTP 200, 49.45 s, 254 prompt / 185 completion): *"A red circle, a blue
square, and the text "CAT 347" in black and green."* -- all four elements correct.

Encoder on rank 0:
`rows=196 dim=5120 elems=1003520 min=-0.785 max=0.305 mean=1.03e-4 nonfinite=0 zeros=0`,
14x14 grid; 196 x 5120 x 4 = 4,014,080 B exact. 212/212 image positions substituted,
`token_start=43`. Rank 1 and rank 2 logged identical row values to rank 0, proving the
world=4 broadcast.

Text-only control: *"No image was provided, so I can't identify any shapes or text."*

Root cause of the earlier failure: the shared encoder hardcoded the V4-Flash aligner
width **4096** while V4.1's aligner is **5120** wide (`aligner.w1 (5120,9216)`,
`aligner.w2 (5120,5120)`), leaving 1024 of every 5120 lanes uninitialised. Fixed to use
`weights->projection_dim` (`087bb3f`).

## Prefill at TP=4 — 7.34x

Root cause, two independent defects:

1. `ds41_tp_batch_enabled` (`ds4.c:43694`) admitted only `tp_world` 1 or 2, so world=4
   ran the token-major scalar path with **80 ring exchanges per token**.
2. `ds4_gpu_attention_output_low_q8_rows_exact_tensor` was a `ROCM_UNAVAILABLE_INT` stub
   (`ds4_rocm_unavailable.cu:13`).

Both fixed in `d6c3f84`. Same binary, same 282-token prompt, ctx 1048576:

| path | prefill | prompt time | decode |
|---|---:|---:|---:|
| token-major scalar | 9.80 t/s | 28.763 s | 5.20 t/s |
| chunked (new) | **71.96 t/s** | **3.919 s** | **5.32 t/s** |

7.34x on the same prompt; against the inherited 10.74 t/s baseline that is 6.7x.

Caveat: prompts **<256 tokens use the 8-row short path (~13 t/s)**, and **image prompts
stay token-major by design (~11.7 t/s)** -- the win is text prompts >=256 tokens.

## Memory

- GTT peak **98.74 GiB of 124** with vision loaded; resident **80.56 GiB/rank**.
- **node1 memory resolved:** it was not coordinator overhead. `/tmp` (63 GB tmpfs) held
  **1,981 stale debug tensor dumps totalling 18 GB**, plus 10.5 GB shmem; deleting them
  took MemAvailable **4.95 -> 23.29 GiB**. The remaining node1 delta is the 0.90 GiB
  vision encoder, expected.

## Decode breakdown

Derived from two A/B points: **~84% USB4 ring latency, ~16% compute/Engram/head**.
R ~= 89 ms/token across 80 exchanges => **~1.11 ms per gate exchange**; C ~= 12.9 ms/row.
Engram I/O is tiny (~12.7 KB/token) and hidden by async prefetch.

Larger unbuilt opportunities to log: fuse the two gates per layer to halve the exchange
count, Engram row caching, a faster link.

## Logging and DSpark

- **No `v41 trace:` logging exists at this HEAD** -- nothing to strip.
- **DSpark: not applicable.** There is no V4.1 drafter artifact (only the 0731 drafter),
  so speculative decode was not measured on Q4. For the record, the TP=4 DSpark
  measurement on 0731 was 7.65/7.99 t/s against 9.45/9.35 non-speculative (i.e. a loss),
  and `--dspark` is off by default.

## Q2 reference

The Q2 reference is **no longer reproducible**: the `DeepSeek-V4-Flash-IQ2XXS-...-0731`
GGUF was deleted on all four nodes during the 2026-11-24 cleanup. Numbers recorded
earlier in this document are historical only.

## Operations

Inter-node SSH **works** as of 2026-11-24: node1 (`node_one`) has a passwordless
ed25519 key in `authorized_keys` on node2/3/4, and `~/.ssh/config` maps
`node2 -> node_two@192.168.1.102`, `node3 -> node_three@192.168.1.103`,
`node4 -> node_four@192.168.1.104`. Verified from node1:
`for h in node2 node3 node4; do ssh -o BatchMode=yes $h 'id -un; hostname'; done`
returns rc=0 with the right username on each. `sudo` is passwordless on node1.

### API endpoint

- Local (on node1): **`http://127.0.0.1:8000/v1`** -- OpenAI-compatible
  (`/v1/models`, `/v1/chat/completions`), served model id `deepseek-v4.1-flash`,
  `context_length: 1048576`, `max_completion_tokens: 256`, `--vision` on.
- LAN: **`http://192.168.1.101:8000/v1`** -- `ds4-server` now binds `0.0.0.0:8000`
  and `8000/tcp` is open permanently in the `FedoraServer` firewalld zone.
  Verified with `curl` from the Windows host (HTTP 200).

### LAN exposure and services (updated 2026-11-24)

- `ds4-server` binds **`0.0.0.0:8000`** (`--host 0.0.0.0 --port 8000`); `ss -ltnp`
  shows `0.0.0.0:8000` on node1. The LAN URL is **http://192.168.1.101:8000/v1**.
- `firewalld` is running; default zone `FedoraServer` (interfaces `tbv0`, `enp191s0`).
  **Port `8000/tcp` is open permanently** (`firewall-cmd --permanent --add-port=8000/tcp
  && firewall-cmd --reload`; `firewall-cmd --query-port=8000/tcp` -> `yes`).
- Cockpit is installed (`cockpit-368-1.fc45`); `cockpit.socket` is enabled and active on
  `*:9090`, and the `cockpit` service is allowed through the firewall, so
  **https://192.168.1.101:9090** is reachable from the LAN.
- The service is **`ds4-tp4.service`** (see the update section), visible in Cockpit
  **Services** at <https://192.168.1.101:9090>; the unit's journal carries the engine
  output through `systemd-cat`.

### Start / stop / status (systemd; manual fallback below)

```bash
# start all four ranks; the API answers when the engine is loaded (~40-90 s)
ssh -o BatchMode=yes node1 'sudo systemctl start ds4-tp4.service'

# stop coordinator then workers (exact process names)
ssh -o BatchMode=yes node1 'sudo systemctl stop ds4-tp4.service'

# restart; verified to leave 0 orphaned processes
ssh -o BatchMode=yes node1 'sudo systemctl restart ds4-tp4.service'

# unit health + journal
ssh -o BatchMode=yes node1 'systemctl status ds4-tp4.service --no-pager'
ssh -o BatchMode=yes node1 'journalctl -u ds4-tp4.service -n 50 --no-pager'
```

The launcher is `dsbench/usb4-rdma/launch_tp4_best.sh` (`start|stop|status|restart`);
it fans out to node2-4 over the passwordless ssh above. The unit runs as `node_one`
because rootless `toolbox`/podman live in that user's storage; `loginctl enable-linger
node_one` keeps `/run/user/1000` available without a login. The manual wrappers
`/tmp/start_coord.sh` and `/tmp/start_worker.sh` are preserved as a fallback, and the
old CLI benchmark launcher is kept as `launch_tp4_cli_bench.sh`.

### Stop (manual fallback)

```bash
# coordinator first, then the three workers; exact names only
ssh -o BatchMode=yes node1 'pkill -TERM -x ds4-server'
for h in node2 node3 node4; do ssh -o BatchMode=yes $h 'pkill -TERM -x ds4'; done
```

Under systemd use `systemctl stop ds4-tp4.service` instead.

### Status

```bash
# HTTP health (expect 200)
ssh -o BatchMode=yes node1 'curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/models'

# model card
ssh -o BatchMode=yes node1 'curl -s http://127.0.0.1:8000/v1/models'

# rank processes (1 coordinator + 3 workers)
ssh -o BatchMode=yes node1 'pgrep -af "role coordinator"'
ssh -o BatchMode=yes node2 'pgrep -af "role worker"'
ssh -o BatchMode=yes node3 'pgrep -af "role worker"'
ssh -o BatchMode=yes node4 'pgrep -af "role worker"'

# listener / bind address
ssh -o BatchMode=yes node1 'ss -ltnp | grep 8000'
```

Smoke request (returns `51`, HTTP 200, ~4.6 s):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is 17*3? Answer with the number only."}],"max_tokens":400,"temperature":0}'
```

### git log (all three branches, `--oneline`)

```
feat/rocm-tp-full-stack (HEAD d6c3f84, 26 commits)
d6c3f84 rocm: run the V4.1 chunk prefill at TP=4 instead of per token
087bb3f rocm: project the V4.1 vision aligner at the bound width, not 4096
fbb11e5 chore: drop the stray grep output accidentally added with the vision commit
507908a rocm: allow the V4.1 vision encoder on ROCm (gate opened, image path unverified)
68a44a2 rocm: 1M context + HTTP API for V4.1 Q4 at TP=4; launcher + gate stats
6d75052 rocm: run V4.1 Flash Q4 at TP=4 over the USB4 RDMA ring
02f98a5 tp: run the verify-block batch gate at N ranks (DSpark still a loss)
42809c2 tp: port DSpark speculative decode to N ranks; off by default (no TP=4 win)
49d6ce9 tp: generalize the prefill shared-expert row split to N ranks
318f399 tp: document the vision and DSpark gaps at world=4
fefb7ae tp: document the world=4 ring and 1M context verification
8bcfbca tp: add the verified four-node TP=4 launch script
79a9247 tp: run the ROCm expert split at N ranks over the USB4 ring
a8021ff tp: restore sorted IQ2 prefill on expert-owning ranks
123bf97 tp: keep the USB4 ring warm across the prefill cold start
402cb48 docs: drop the unsupported TCP payload-only row from the world=2 table
fe839d6 tp: run the USB4 RDMA ring at world=2 as the TP=2 payload plane
fdf2222 tp: implement routed-MoE expert ownership on ROCm so TP=2 produces tokens
792508c tp: open the ROCm collective seam and refuse at the expert-split wall
e26ee49 tp: do not treat an unset --tp-cpu-core as a request
10141e2 docs: describe the USB4 RDMA ring transport and what it does not cover
0cafa0d vendor: sync usb4_rdma_ring and bound the QP ACK timeout
79b0482 gitignore: ignore the ring collective test binary
61b8475 tp: add opt-in N-rank ring collective transport
7a46b01 rocm: fix host-side rsqrtf call in the vision attention site
b3f5018 Read half-aligned Qwen Q2 weight rows correctly on Metal

feat/rocm-tp-ring (49d6ce9, 18 commits, untouched)
49d6ce9 tp: generalize the prefill shared-expert row split to N ranks
318f399 tp: document the vision and DSpark gaps at world=4
fefb7ae tp: document the world=4 ring and 1M context verification
8bcfbca tp: add the verified four-node TP=4 launch script
79a9247 tp: run the ROCm expert split at N ranks over the USB4 ring
a8021ff tp: restore sorted IQ2 prefill on expert-owning ranks
123bf97 tp: keep the USB4 ring warm across the prefill cold start
402cb48 docs: drop the unsupported TCP payload-only row from the world=2 table
fe839d6 tp: run the USB4 RDMA ring at world=2 as the TP=2 payload plane
fdf2222 tp: implement routed-MoE expert ownership on ROCm so TP=2 produces tokens
792508c tp: open the ROCm collective seam and refuse at the expert-split wall
e26ee49 tp: do not treat an unset --tp-cpu-core as a request
10141e2 docs: describe the USB4 RDMA ring transport and what it does not cover
0cafa0d vendor: sync usb4_rdma_ring and bound the QP ACK timeout
79b0482 gitignore: ignore the ring collective test binary
61b8475 tp: add opt-in N-rank ring collective transport
7a46b01 rocm: fix host-side rsqrtf call in the vision attention site
b3f5018 Read half-aligned Qwen Q2 weight rows correctly on Metal

feat/usb4-rdma-ring (e26ee49, 7 commits, untouched)
e26ee49 tp: do not treat an unset --tp-cpu-core as a request
10141e2 docs: describe the USB4 RDMA ring transport and what it does not cover
0cafa0d vendor: sync usb4_rdma_ring and bound the QP ACK timeout
79b0482 gitignore: ignore the ring collective test binary
61b8475 tp: add opt-in N-rank ring collective transport
7a46b01 rocm: fix host-side rsqrtf call in the vision attention site
b3f5018 Read half-aligned Qwen Q2 weight rows correctly on Metal
```

## State at handoff (2026-11-24)

- 4-node server **up and serving**: `/v1/models` -> HTTP 200; smoke completion ->
  HTTP 200, 43 prompt / 20 completion, 4.58 s, answer `51`.
- `ds4` md5 `edacd28798141a279293024641e61800` on node1/2/3/4.
- `feat/rocm-tp-full-stack` @ `d6c3f84` + this docs commit, `git status --porcelain`
  empty; `feat/rocm-tp-ring` `49d6ce9` and `feat/usb4-rdma-ring` `e26ee49` unchanged.
- Launchers `/tmp/start_coord.sh` and `/tmp/start_worker.sh` preserved on all nodes.
- Q2 GGUF deleted on node2/3/4 (~81 GiB freed each); Q4 + vision + 0731 drafter remain.


# UPDATE — gate audit, LAN API and `ds4-tp4.service` (2026-11-24)

## Step 1 — the two per-layer ring gates

### What the two exchanges are

V4.1 has `DS4_N_LAYER = 40` and two gates per layer (`DS4_TP_GATES_PER_LAYER = 2`,
`ds4_tp.h:30-32`: `DS4_TP_GATE_ATTN = 0`, `DS4_TP_GATE_FFN = 1`). Both fire from the
decode graph and reach the same seam, `ds4_tp_gate_exchange()` (`ds4_tp.c:3321`). At
world=4 over `--transport usb4-rdma` each gate moves **5120 x f32 = 20,480 B** per rank
(`tp_ring_exchange`, `ds4_tp.c:556` -> `ds4_tp_ring_all_reduce` ->
`usb4_rdma_ring_all_reduce`, `misc/usb4/usb4_rdma_ring.c:1312`).

| gate | id | fired at | reduces | dtype / rows |
|---|---|---|---|---|
| attention output | `DS4_TP_GATE_ATTN` (0) | `ds4.c:42115` in `ds41_attention_expand()`, reached from `ds41_attention()` (`ds4.c:42365`) | this rank's `attn_output_b` group slice: a partial sum of the layer's attention output | F32, 1 row x 5120 |
| MoE / FFN output | `DS4_TP_GATE_FFN` (1) | `ds4.c:42699` in `ds41_moe_finish()`, reached from `ds41_moe()` (`ds4.c:42706`) -> `ds41_graph_layer()` (`ds4.c:43332`) | this rank's routed/shared expert partial | F32, 1 row x 5120 |

(The two `ds41_sum_partial(..., DS4_TP_GATE_ATTN)` sites at `ds4.c:42378` and
`ds4.c:43374` are the world=2 decode-island path; at world=4 the
`ds41_attention_expand` site above is the one that runs.)

### Data dependency: strictly serial

`ds41_attention_expand` (`ds4.c:42103-42118`) reduces the ATTN partials into `g->block`
and then `ds41_hc_expand`s it. `ds41_graph_before_moe` (`ds4.c:42953`) calls that before
`ds41_moe`. `ds41_hc_mix` (`ds4.c:42032`) computes
`g->x = ds41_hc_sum(residual, pre, ffn)` and `g->norm = ds41_norm(g->x)`, and
`ds41_moe_partial` (`ds4.c:42690`) computes the router row with
`ds41_matmul(g->route_logits, ffn_gate_inp, g->norm)`. The MoE gate/router therefore
consumes the **reduced** attention output: the FFN all-reduce cannot start until the
attention all-reduce has finished. All 80 exchanges per token form one serial chain
(layer L+1's attention also depends on layer L's FFN residual), so there is no
independent pair to fuse or overlap either. Fusing the two collectives would require
routing on an unreduced hidden state or sending an incomplete attention partial — both
change model math. **Not fuseable; not attempted.**

### Cheaper wins that do not touch model math

1. **Per-gate TCP header (implemented, `f2a3863`).** At world>2 the ring path still sent
   a 16-byte layer/gate/seq header to every peer over TCP and waited for the replies
   (`tp_tcp_exchange_multi`, `ds4_tp.c:860`) before the ring all-reduce. The ring already
   barriers at every step and its payload carries an absolute seq marker, so the header
   was diagnostic, not a correctness requirement. Measured on the live stack: **199 us of
   a 491.7 us whole gate through the API (40.5%)**, 291 us of 461 us on the CLI.
   `f2a3863` skips it on the ring decode path (`DS4_TP_RING_HEADER=1` restores the
   cross-check); the TCP gate path and the prefill big-gate arrival barrier are
   unchanged. An ordering bug still fails safe: `wait_marker` accepts only the expected
   seq and times out after 5 s.
2. **Overlap instead of fuse (rejected).** There is no consumer that can run between the
   ATTN reduce and the FFN reduce: the router is that consumer, and the 80 gates are a
   serial chain.
3. **Software-HCA wake-up / polling.** The ring busy-polls its completion marker with
   `cpu_pause()` and a 5 s deadline (`misc/usb4/usb4_rdma_ring.c:775`). The QP ACK
   timeout is tunable with `USB4_RING_QP_TIMEOUT` (`misc/usb4/usb4_rdma_ring.c:73`): the
   library default is 8 (1.05 ms), the launcher pins 14 (67 ms) to survive the one cold
   prefill gap. In the 5040-gate CLI sample only 4 steps exceeded 1 ms (max 41 ms, i.e.
   one wake-up); decode gates are back-to-back, so the ms-scale idle gap that causes the
   stall is absent. A full 8-vs-14 A/B was not run in this session; lowering the timeout
   trades the cold-gate retry margin for a shorter worst-case stall and is the first knob
   to try if the stall returns.

### Measured result (same prompts, ctx 1048576, greedy)

| metric | before | after |
|---|---:|---:|
| gate whole / payload (API) | 491.7 / 292.7 us | 360.6 / 360.6 us |
| gate whole / payload (CLI) | 461.2 / 170.2 us | -- |
| 99-token decode | 8.88 t/s | 10.35-11.60 t/s (avg 10.98, +23.6%) |
| 99-token TTFT | 8.74 s | 6.87-7.43 s |
| 36-token TTFT | 3.38 s | 2.63 s (1 run) |
| 390-token decode | 4.29/4.49 t/s | 4.27/4.55 t/s (unchanged) |
| 390-token prefill | 78.5 t/s | 77.6-79.8 t/s (unchanged) |

The 390-token decode is attention/indexer-compute-bound, so the ~16 ms/token removed
from 80 gates is inside run-to-run noise there; the short/mid path (<256-token prompts
run the token-major gates) is where it shows. Prefill >=256 tokens keeps the big-gate
arrival header and is unchanged.

Gate count: `DS4_TP_GATE_STATS=1` (now an alias of `DS4_TP_XCHG_STATS`) prints
`n=118240` = 80 x 1478 token positions (740 decoded + 738 prefilled on the token-major
short path) = **80 exchanges per position exactly** — the count is unchanged, as
expected: this is a latency cut, not a fusion.

Vision re-verified on the same 560x560 PNG (md5 `c18f122eb25273583aa5f197f6532439`):
*"A red circle and a blue square above the text "CAT 347" (with "CAT" in black and "347"
in green)."* HTTP 200, 29.7 s, `finish=stop`.

## Step 2 — LAN API and `ds4-tp4.service`

### Bind and firewall

`ds4-server` now starts with `--host 0.0.0.0 --port 8000` (launcher default;
`CTX=1048576`, `--vision` on). `ss -ltnp` on node1:

```
LISTEN 0 128 0.0.0.0:8000 0.0.0.0:* users:(("ds4-server",pid=...,fd=28))
```

`firewall-cmd --permanent --add-port=8000/tcp && firewall-cmd --reload`;
`firewall-cmd --query-port=8000/tcp` -> **yes** (zone `FedoraServer`, interfaces
`tbv0 enp191s0`).

### Inter-node SSH (the constraint that decided the unit design)

The unit can only restart all four ranks if node1 can reach node2-4. That is **working**:
node1 (`node_one`) has an ed25519 key trusted in `authorized_keys` on each worker, and
`~/.ssh/config` maps the per-node usernames. Evidence from node1:

```
$ for h in node2 node3 node4; do ssh -o BatchMode=yes $h 'id -un; hostname'; done
node_two
node2
node_three
node3
node_four
node4
```

rc=0 on all three, no password prompt, no `enp191s0` change, no new install. The unit
therefore manages the **full four-rank cluster**, not just the coordinator.

### Unit

`dsbench/usb4-rdma/ds4-tp4.service` (installed at `/etc/systemd/system/ds4-tp4.service`)
runs as `node_one` (rootless `toolbox`/podman live in that user's storage;
`loginctl enable-linger node_one` keeps `/run/user/1000` present), with
`Restart=on-failure`, `KillMode=mixed` and journald output:

```
[Service]
User=node_one
Environment=HOME=/home/node_one
Environment=XDG_RUNTIME_DIR=/run/user/1000
Environment=CTX=1048576
Environment=BIND=0.0.0.0
Environment=PORT=8000
Environment=VISION=1
ExecStart=/usr/bin/bash /home/node_one/dev/ds4-v41-pp/src/dsbench/usb4-rdma/launch_tp4_best.sh start
ExecStop=/usr/bin/bash /home/node_one/dev/ds4-v41-pp/src/dsbench/usb4-rdma/launch_tp4_best.sh stop
Restart=on-failure
```

The engine runs inside the container, so the launcher pipes the coordinator through
`systemd-cat -t ds4-tp4`; without that, journald attributes the engine to the container
scope and Cockpit's unit log only shows the launcher. `ExecStart` fans out to node2-4
and then waits for `/v1/models`; `ExecStop` SIGTERMs `ds4-server` on node1 then `ds4` on
node2-4 (exact process names only).

Cockpit: <https://192.168.1.101:9090> -> **Services** -> `ds4-tp4.service`
(Logs tab = `journalctl -u ds4-tp4.service`).

### Verified

- `systemctl status ds4-tp4.service` -> `active (running)`, `NRestarts=0`.
- LAN: `curl -s -o /dev/null -w '%{http_code}' http://192.168.1.101:8000/v1/models`
  from the Windows host -> **200**; `/v1/models` returns `deepseek-v4.1-flash`,
  `context_length: 1048576`, modalities text+image.
- A LAN chat completion from the Windows host returned `51` for `17*3` in 4.40 s
  (HTTP 200).
- `systemctl restart ds4-tp4.service`: **PASS**. Before: node1 `ds4-server` pid
  345430, node2-4 `ds4` pids 587527/313409/312359. After 42 s:
  345973/588063/313909/312818 — **0 orphaned processes**, exact counts node1
  `1 ds4-server + 0 ds4`, node2-4 `1 ds4 + 0 ds4-server`.
- A second restart after the journald routing fix also came back with
  `rank 0/4 connected` in `journalctl -u ds4-tp4.service`.

## Audit (2026-11-24)

- Branch `feat/rocm-tp-full-stack`, HEAD `75eb65e` plus this docs commit (code
  `f2a3863`), clean working tree.
- `feat/rocm-tp-ring` = `49d6ce9`, `feat/usb4-rdma-ring` = `e26ee49` (untouched).
- `ds4` md5 **6f3c1fe471ddced353807a65bab5c5d9** and `ds4-server` md5
  **7db66c88681a710475a75077a82d9a6c** on node1-node4.

## Final read-only verification (2026-11-24)

Live 4-node TP=4 stack, model `deepseek-v4.1-flash`, `ds4-tp4.service`
`active (running)` with `NRestarts=0` before and after the run. Every
request went to `http://127.0.0.1:8000/v1` on node1 with `max_tokens: 256`
and `temperature: 0`. Prompts were synthetic numbered-paragraph filler with
a unique vault-code needle (`QX-4417`) near the start and a relay-identifier
needle (`BR-9032`) near the middle; the closing question asked for both.

### Context-depth sweep

| depth | prompt tokens | prefill t/s | prefill s | TTFT s | decode t/s | gen | needle recall |
|---|---|---|---|---|---|---|---|
| 4K | 4005 | 99.86 | 40.11 | 40.34 | 13.05 | 57 | vault PASS, relay PASS |
| 16K | 15882 | 133.21 | 119.24 | 119.48 | 12.39 | 62 | vault PASS, relay PASS |
| 64K | 63538 | 150.46 | 422.30 | 422.56 | 12.62 | 69 | vault PASS, relay PASS |

Targets were 4096/16384/65536 tokens; the paragraphs tokenize at ~37.0
tokens each at scale (measured from `usage.prompt_tokens`), so the actual
counts above are 4005 / 15882 / 63538. Each depth answered exactly
`VAULT=QX-4417` and `RELAY=BR-9032`.

How each column was obtained:

- prompt tokens: response `usage.prompt_tokens`, identical to the coordinator
  journal `chat ctx=0..N:N`.
- prefill t/s and prefill s: coordinator journal, last
  `prefill chunk ... avg=X t/s` and `prompt done Xs` (engine-measured);
  prompt_tokens / prompt_done_s reproduces the same rate.
- TTFT: client wall clock on node1, POST send to first streamed delta
  (reasoning or content). It sits 0.23-0.27 s above the engine's
  `prompt done`, i.e. network + first-token dispatch.
- decode t/s: coordinator journal `decoding ... avg=X t/s`, engine-measured
  over all generated tokens (reasoning + content); `gen` matches
  `usage.completion_tokens`.

Peak GTT and minimum MemAvailable per node, sampled every 8 s on all four
nodes for the whole request (GTT from
`/sys/class/drm/card1/device/mem_info_gtt_used`, MemAvailable from
`/proc/meminfo`; the 8 s interval can in principle miss a sub-interval spike):

| depth | node1 GTT / MemAvail | node2 | node3 | node4 |
|---|---|---|---|---|
| 4K | 98.80 GiB / 21.92 GiB | 97.91 GiB / 22.66 GiB | 97.91 GiB / 22.65 GiB | 97.90 GiB / 22.69 GiB |
| 16K | 98.88 GiB / 21.71 GiB | 97.99 GiB / 22.46 GiB | 97.99 GiB / 22.45 GiB | 97.98 GiB / 22.48 GiB |
| 64K | 99.06 GiB / 21.29 GiB | 98.16 GiB / 22.02 GiB | 98.17 GiB / 22.00 GiB | 98.15 GiB / 22.04 GiB |

GTT rises only ~0.3 GiB from 4K to 64K; the 63.5K KV is compressed.

### KV-cache prefix reuse

- Turn 1: 4005 prompt tokens, TTFT **40.61 s**, prefill 99.45 t/s,
  `cached_tokens: 0`.
- Turn 2: the identical message list plus the turn-1 assistant reply and one
  short follow-up user message, 4078 prompt tokens, TTFT **1.56 s**,
  engine `prompt done 1.33 s`, `cached_tokens: 4062` of 4078 (only 16 new
  tokens written).

TTFT fell 40.61 -> 1.56 s (-96%). Verdict: prefix KV reuse is active.
The timing drop alone is an inference; the `cached_tokens` accounting is
direct evidence that 99.6% of the turn-2 prompt reused cached KV rather
than being re-prefilled.

### Tool calling

A request with the `get_weather` function schema and the prompt
"What's the weather in Paris?" returned HTTP 200 with one structured call
and `finish_reason: tool_calls`:

```json
"tool_calls": [
  {
    "id": "call_9220a7a442cabb3b2d7ce8a34e09e17f",
    "type": "function",
    "function": {
      "name": "get_weather",
      "arguments": "{\"location\":\"Paris\"}"
    }
  }
]
```

`function.name` is `get_weather`; `arguments` is a string that parses as
JSON to the object `{"location": "Paris"}` (valid JSON, `location`
present); `content` is empty and `reasoning_content` is 62 chars, as
expected for a tool call.

### RNR / timeout / restart evidence

`journalctl -u ds4-tp4.service` over the full run window (11.44 min, 360
journal lines): `grep -aiE 'RNR|TIMEOUT|retry|flushed|bad|desync'` -> **0
matches**. `systemctl show -p NRestarts ds4-tp4.service` ->
`NRestarts=0`; `systemctl is-active` -> `active`.

Raw driver: `/tmp/fb/results.json` on node1 (not committed).

