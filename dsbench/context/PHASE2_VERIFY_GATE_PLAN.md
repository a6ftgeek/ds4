# Phase 2 — one ring all-reduce per layer for a K-row verify block

Status: inspection complete, implementation not started. Written 2026-11-27.

## What already exists (read, not assumed)

The fast multi-row path is built, and it is **on by default** whenever a
speculative block runs:

| piece | where | what it does |
|---|---|---|
| block open | `ds4_tp_batch_block_begin_slots` (`ds4_tp.c:3407`) | agrees (rows, layers, gate) with the peer, then pre-posts the receive window for layer 0 |
| pre-post | `tp_rdma_block_post_layer` (`ds4_tp.c:2241`) | posts `rows * chunks` receives for one layer into `win_sge/win_rwr`, `block_posted = layer+1` |
| gate | `tp_rdma_block_gate_exchange` (`ds4_tp.c:2282`) | posts layer+1's receives, builds one send chain for `rows * vec_bytes`, waits until `block_recv_done >= (layer+1)*rows` |
| close | `ds4_tp_batch_block_end_gates` | drains, clears `block_active`, marks TP failed on any desync |

So "replace the per-call barrier with a sliding window" is **already done**: the
window is pre-posted per layer, not per call, and `DS4_TP_DISABLE_VERIFY_WINDOW`
turns it off. Phase 2 is not that change.

## Why a 6-row block still costs ~19 ms/layer-gate

`ds4.c:44696` documents the actual blocker:

> The batched verify pipeline is numerically different from single-token decode:
> a bisect of one 2-row block against two decode steps showed the first
> divergence at layer-0 post-attention (dsum 2.9e-3 on a sum of 18.7), and the
> MoE then amplified it ~50x per layer from layer 3 on

Because of that, every verify row runs the **exact per-row decode layer** and
only the FFN all-reduce is batched over the block
(`DS4_VERIFY_BATCH_FFN_GATE=1` → `verify_fast_window`, `gates == 1`,
`DS4_TP_GATE_FFN`). Measured per 6-row block:

```
40 layers x (1 batched FFN gate + 6 attention row gates) = 280 exchanges
40 layers x (1 batched FFN gate)                          =  40 batched
```

The FFN gate is batched; the **attention-output gate still runs once per row**,
which is where the remaining exchanges are.

## The change: batch the attention gate too, keep per-row compute

The attention gate is also a per-row all-reduce, so bundling K rows into one
payload does not change any row's arithmetic — the same argument that made the
FFN gate safe. What blocks it is **order**: rows currently run row-major through
all 40 layers, so row 0's layer-0 attention is long done before row 1 reaches it,
and the block exchange needs all K payloads for a layer at the same time.

1. **Layer-major verify loop.** In `ds41_graph_step_batch` (the `verify_prefix`
   branch at `ds4.c:44696`), restructure to `for il: for r in rows:` running the
   *exact* per-row decode kernels for row `r`, so each row's FP order is
   unchanged. Per-row state already lives in `rows_view[r]` / `batch.*`.
2. **Deferred attention gate.** Give `ds41_sum_partial` a deferred mode: write
   the row's partial into `batch_out + r * vec_bytes` instead of exchanging, and
   record that all rows for this gate are ready.
3. **Two gates per layer.** Open with `gates_per_layer = 2` and slot step
   `DS4_TP_GATES_PER_LAYER` (`block_slot_step` already supports covering every
   second slot — the DSpark drafter uses `gates = 2` at `ds4.c:36163`). Then one
   block gate exchanges all K rows for the FFN slot and one for the attention
   slot.
4. **Combine stays as-is.** `ds4_gpu_tp_batch_gate_encode` already combines a
   `rows`-payload gate for the FFN case; the attention gate reuses it verbatim.

Result: `40 layers x 2 gates = 80 exchanges` per block instead of 280, and at
the row path's ~1 ms/gate plus 120 KB of payload (~0.3 ms) a block of 6 should
land near **~100 ms** instead of 446 ms.

## Guardrails

- New env `DS4_VERIFY_BATCH_ATTN_GATE=1`, default off; the existing
  `DS4_VERIFY_BATCHED_LAYER` (batched kernels, known to diverge) stays off.
- The block exchange already fails safe: any order mismatch, peer close or
  timeout calls `ds4_tp_mark_failed`, and the launcher restarts the ring.
- Parity gate: the three greedy reference prompts (`projects/benchmarks/kv_ab.py`)
  must match token for token against the same binary with the flag off.
- Bit-exactness argument to verify first: a 2-row block with the new attention
  gate must match two consecutive plain-decode steps exactly (`DS4_DSPARK_STATS`
  acceptance aside — compare logits via the block's declared rows).

## Call chain, as measured

```
ds41_graph_step_batch (ds4.c:44578)
  layer loop il
    if (g->verify_prefix)  { ... ds4.c:44696 ... continue; }   <-- verify rows
        for i in count:  ds41_graph_before_moe(&row, model, layer, il)
            = ds41_graph_before_attention
            + ds41_attention(&row, il, false)      <-- its ATTENTION GATE runs here
                 ROCm tp_world==4 -> ds41_attention_expand(...)
                    -> ds41_sum_partial(g, g->block, il, DS4_TP_GATE_ATTN)   [per row]
            + ds41_graph_after_attention
        if (batch_ffn) for i: ds41_moe_partial(..., true) + stage row.block -> g->tp_out[FFN slot]
        if (batch_ffn) ds41_sum_partial_batch(g, active.block, il, FFN, rows)   [one gate]
        for i: ds41_graph_after_moe(...)
```

So the split is at `ds41_graph_before_moe`: the attention *compute* must stay
per row, but the `ds41_sum_partial(... DS4_TP_GATE_ATTN)` call inside
`ds41_attention_expand` has to be deferred, exactly the way the FFN gate already
defers through `ds41_moe_partial(..., shared_down=true)` + the `g->tp_out[FFN]`
staging copy.

### Open question before editing (ring-safety)

How does the single-row `g->tp_out[slot]` the producers write relate to the
`g->tp_batch_out[slot]` that `ds4_gpu_tp_batch_gate_encode(slot, count)` and
`ds41_sum_partial_batch` operate on? The FFN path stages `g->rows_view[i].block
-> g->tp_out[FFN slot]` once per row and then calls the batch exchange, so the
aliasing is implicit somewhere between `tp_out` and `tp_batch_out` (slab
offsets `ds4_tp_slab_batch_out_offset` vs `tp->out_off`). Read
`ds4_gpu_tp_batch_gate_encode` in `ds4_tp.c` and `ds4_tp_slab_batch_out_offset`
first; a wrong assumption there is a ring desync, not a wrong number.

## Order of work

1. Batching the attention gate needs a drafter to exercise it. DSpark at 1M
   fails admission (110.18 GiB vs 109.44) — the Tier-1 config is
   `CTX=917504` + `DSPARK=1`, which is what the branch measured.
2. Land the layer-major loop + deferred attention gate behind the env flag.
3. Verify 2-row bit-exactness, then the 3-prompt parity, then measure the
   6-row block latency and decode t/s with the flag off vs on.
