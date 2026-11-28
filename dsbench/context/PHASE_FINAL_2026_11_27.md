# ds4 4-phase upgrade — final summary (2026-11-27)

Branch `feat/rocm-tp-perf`, base `15be8a3` (never amended, `upstream` untouched).
Cluster: 4× Strix Halo, TP=4, `deepseek-v4.1-flash`, 1M context, single-session.
Final state: `ds4-tp4` active, `NRestarts=0`, greedy parity IDENTICAL, no engine
env set. All three experimental features default **off**.

## Outcome by phase

| phase | outcome | what was measured |
|---|---|---|
| 0 | **delivered** | tests 4-7 + `15be8a3` baseline (`ab3211d`) |
| 1 | **verified, parked** | GPU codec PASS, −4.3 GiB/slot, prefill neutral, decode −5–9 % (`49ce246`, `d861595`) |
| 2 | **regression, stopped** | gate batching works (65 % accept, no desync) but verify 2753 ms; `rdma_active` requires world==2 (`deea2fe`) |
| 3 | **implemented, net loss** | n-gram drafter runs, 0.000 ms propose, rows aligned; verify costs one decode per row (`725a7be`, `1f15fc5`) |

## The decisive finding for Phase 2

```
ds4-tp: BATCHGATE rdma_active=0 block_active=0 qp=0 mr=0
        stage=1048576 region=6553600 capable=0 rows=6
```

`ds4_tp.c:2935`:

```c
tp->rdma_active = want_rdma && rdma_ok && theirs.rdma_ok && tp->world == 2;
```

The verbs RDMA path — and therefore the fast verify block window, which requires
`rdma_active` — exists **only for two-rank runs**. At TP=4 every gate, row and
batched, rides the custom USB4 ring (`usb4_rdma_ring`), which has no multi-row
window. That is why a batched exchange costs ~34 ms against 0.93 ms for a row
gate, and why cutting 480 exchanges to 80 still costs 2.7 s per block.

**Not a wiring seam — a transport that does not exist at TP=4.** Making Phase 2
pay requires building a multi-row window into the USB4 ring transport.

## Measurements worth keeping

Plain decode on this cluster, 1M single-session, three fixed prompts:
free-form ~10.6–11.1 t/s, code-repeat ~9.2–9.3, quote-repeat ~9.9–10.6.
(Earlier 14.3 t/s readings were variance; a full health sweep during the final
session showed USB4 at 10 Gb/s both ports on all nodes, `performance` profile and
governor, CPU/GPU 36–49 °C.)

Speculative configurations, same binary and prompts:

| config | free-form | code-repeat | quote-repeat | verify |
|---|---:|---:|---:|---:|
| off (plain) | 10.59 | 9.32 | 10.60 | — |
| FFN gate batched (280 exch) | 4.02 | 5.80 | 6.61 | ~1.5 s |
| + ATTN gate (80 exch) | 2.54 | 3.42 | 3.82 | 2753 ms |

## Operational lessons (all in the vault)

- Engine env must go through a **quoted `ENVV`**; systemd `Environment=` reaches
  only the launcher. Verify with `/proc/<pid>/environ`.
- The switch swap left **MTU 9000** on a 1500 path; SSH hung at
  `SSH2_MSG_KEX_ECDH_REPLY` and the launcher could not start workers. Diagnose
  with `ping -M do -s 1472` vs `-s 1500`; fix with `ip link set mtu 1500` +
  `nmcli connection modify … 802-3-ethernet.mtu 1500`.
- Speculation is refused while native session batching is active; single-session
  is also faster for one stream.
- The server's speculative branch needs `--mtp-draft > 1` and
  `ds4_engine_mtp_draft_tokens() > 1`, which returns 0 for every distributed run.

## What would change the outcome

Only one thing: a multi-row gate window on the USB4 ring transport. With 6-row
verify blocks near 150 ms instead of 2753 ms, the measured machinery predicts
~37–40 t/s at the observed 65 % acceptance — a ~3.5× single-stream win. Until
then, Phases 1–3 stay behind their flags and the cluster runs the plain path.
