# ds4 4-phase upgrade — status and measured results

Branch `feat/rocm-tp-perf` from `15be8a3`. Live cluster: 4× Strix Halo,
TP=4 over USB4 RDMA, `deepseek-v4.1-flash`, 1M context.
Written 2026-11-27. Every number below was measured on that cluster.

## Phase 0 — benchmark suite (DONE, `ab3211d`)

`run_benchmarks.py` gained context tests 4-7 plus cached-token accounting and an
assistant-replay helper (a warm case must be the immediately next request with
the assistant turn, reasoning included, replayed verbatim or the KV is not
reused).

Baseline at `15be8a3`, temperature 0, one slot:

| case | tokens | TTFT | prefill | decode |
|---|---:|---:|---:|---:|
| cold 32K | 29,843 | 223.5 s | 133.5 t/s | — |
| cold 64K | 59,550 | 427.8 s | 139.2 t/s | — |
| same prompt repeated | — | 223.6 s | 0 % cached | — |
| warm append | — | 1.078 s | — | — |
| decode 4K | — | — | — | 13.04 t/s |
| decode 64K | — | — | — | 12.88 t/s |

## Phase 1 — packed KV rows (VERIFIED, closed; `49ce246`)

Format: FP4 rows (1 E4M3 scale + 16 E2M1 nibbles per 16 values = 288 B for a
512-wide row, 7.11×), bit-exact codec, writer, decode gather, prefill staging,
all behind `DS4_ROCM_PACKED_KV`.

Codec parity, both run for real with the engine stopped (the GPU had never been
free before):

```
host   PASS: every block round-trips bit-exactly (fp4 + fp8, 10 cases)
       fp4 288 B / fp8 528 B per 512-wide row (7.11x / 3.88x)
device device vs host packed bytes+floats: PASS (0 diffs)     [gfx1151]
```

Measured with the flag genuinely active (see the ENVV note below):

| metric | F32 | packed | delta |
|---|---:|---:|---:|
| static context buffers @1M | 19,054 MiB | **14,654 MiB** | **−4.3 GiB** |
| cold 32K TTFT | 223.5 s | 222.8 s | neutral |
| prefill | 133.5 t/s | 133.9 t/s | neutral |
| decode 4K | ~13.0 t/s | ~12.5 t/s | neutral |
| greedy A/B (3 prompts) | — | **IDENTICAL** | bit-exact |

**Decode A/B, two samples each (the decision that mattered):**

| prompt | plain | packed | delta |
|---|---:|---:|---:|
| free-form | 10.93 | 10.08 | −7.8 % |
| code-repeat | 9.21 | 8.41 | −8.7 % |
| quote-repeat | 9.94 | 9.74 | −2.0 % |

Packed decode is consistently 5–9 % slower (the per-token gather unpacks up to
512 rows × 40 layers), outside the 2 % bar, so **the flag stays off**. Prefill is
neutral (222.8 vs 223.5 s) and the memory saving is real (−4.3 GiB), so it
remains a good lever if the stack ever becomes memory-bound rather than
latency-bound. `spec_ab.py` now records all of this reproducibly.

**Premise unreachable:** the per-session *fixed* workspace is ~12.8 GiB, so two
1M sessions need ~29 GiB against a 25.2 GiB graph budget, and even two 512K
sessions need ~27 GiB. No row format can buy a concurrent slot on this model;
packing only shrinks a session that already fits. Left available, off by default.

## Phase 2 — cheap batched verify gate (CORRECTED: promising, not dead)

### Re-analysis from the measured points (2026-11-27, while the cluster was down)

Two measured block costs — 2 rows = 210 ms, 6 rows = 460 ms — give a straight
line: **slope 62.5 ms/row, intercept 85 ms**. A row does 40 layers × 2 gates =
80 exchanges, so 62.5/80 = **0.78 ms per exchange**, matching the single-row
gate cost. The verify block is therefore **ring-exchange-bound, not
compute-bound**.

The earlier "6 sequential decode layers of compute, so break-even at best"
conclusion was wrong, and so was the claim that batching is a dead end — for a
specific reason: **every measurement so far ran with the FFN batching flag OFF**
(`DS4_VERIFY_BATCH_FFN_GATE` was never set), so each row paid all 80 exchanges.

Expected gains, from the same linear model:

| configuration | exchanges per 6-row block | block | per token | t/s |
|---|---:|---:|---:|---:|
| today (both gates per row) | 480 | 460 ms | 77 ms | 13 |
| FFN gate batched (flag exists today) | 280 | ~271 ms | 45 ms | 22 |
| both gates batched (Phase 2 work) | 80 | ~150 ms | 25 ms | **~37-40** |

So the two levers are (1) set `DS4_VERIFY_BATCH_FFN_GATE=1` — zero new code —
and (2) batch the attention-output gate too, the deferred-gate change designed in
`PHASE2_VERIFY_GATE_PLAN.md`.

### What was investigated before

- The "16-deep sliding window" already exists and is on by default
  (`ds4_tp_batch_block_begin_slots` → `tp_rdma_block_post_layer` →
  `tp_rdma_block_gate_exchange`, off only via `DS4_TP_DISABLE_VERIFY_WINDOW`).
- The real cost is per-row: only the FFN all-reduce is batched over the block, so
  a 6-row verify block still runs **6 sequential decode layers** plus 280 ring
  exchanges. Measured block cost: **460–790 ms** for 2–6 rows.
- The alternative — batching the *layer compute* (`DS4_VERIFY_BATCHED_LAYER=1`)
  — measured **4.73 t/s** against 9.80 t/s for the sequential path on the same
  prompt: **twice as slow**, so compute batching is a dead end on ROCm.
- Arithmetic: a 6-token block at 458 ms is ~76 ms/token versus 74 ms for plain
  decode — even at 5/5 acceptance, the current block is only break-even.

**Conclusion (superseded by the re-analysis above):** compute batching is still a
dead end (`DS4_VERIFY_BATCHED_LAYER=1` measured 4.73 t/s), but the gate batching
is not — it was simply never switched on.

## Phase 3 — zero-weight n-gram drafter (implemented; net loss)

Implemented and working (`725a7be`, `1f15fc5`): a weights-free verify session
(`ds41_dspark_alloc(NULL)`, buffers only instead of the 8.1 GiB DSpark set) plus
`ds41_ngram_propose`, which matches the last 1–4 tokens against the previous 4096
and continues the latest occurrence. Verify/acceptance/rewind are the engine's
existing, TP-aware machinery.

Measured on the live service (`DS4_NGRAM_DRAFT=1` through `ENVV`):

| prompt | drafter OFF | drafter ON |
|---|---:|---:|
| free-form | **14.31 t/s** | 9.38 t/s |
| code-repeat | 9.90 t/s | 9.24 t/s |
| quote-repeat | 11.01 t/s | 9.99 t/s |

- Propose cost **0.000 ms**; accept rates 0–5 of 5 (5/5 on echo-heavy text,
  0–1 on free-form), verified rows correctly aligned (`v0` follows `t0`).
- It loses because the verify block costs one full decode per row: a 6-token
  block is only break-even at perfect acceptance and worse otherwise.
- **Greedy parity is impossible with a batched verify**: the engine documents
  "output may differ from one-token decode due to batched floating-point
  operation order", and `--dspark-strict` simply disables drafting. Token-level
  parity and a fast verify are mutually exclusive here.

## Operational findings worth keeping

- **Engine env must go through `ENVV`, quoted.** `Environment=` in the unit
  reaches only the launcher; the engine runs inside toolbx where host env is not
  passed. `Environment="ENVV=A=1 B=1"` and verify with
  `/proc/<ds4-server pid>/environ`. This invalidated the first packed-KV A/B
  (it compared F32 with F32).
- The server's speculative branch needs `!batched_mode` **and**
  `ds4_engine_mtp_draft_tokens() > 1`; the latter returns 0 for every distributed
  run, so the n-gram path bypasses it when its flag is set.
- `--batched-session 0` is invalid; `BATCHED=0` omits the flag.
- Single-session is faster than batched for one stream: **14.36 vs 13.2 t/s**.
- The first request after a restart can differ by a token from the warm state;
  the parity harness now burns one request before comparing.

## What would change the picture

The only route to a win is a verify that costs materially less than decoding the
same tokens: either batched compute that is actually faster on ROCm (today it is
2× slower), or a drafter good enough to make 5–6 token blocks the norm *and* a
block cost near 150 ms. Neither exists in this branch today.
