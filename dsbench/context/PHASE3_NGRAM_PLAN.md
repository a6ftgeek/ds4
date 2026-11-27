# Phase 3 — weights-free n-gram drafter (plan, inspected 2026-11-27)

Goal: a 3-4 token prompt-lookup drafter behind `DS4_NGRAM_DRAFT=1` that keeps
full 1M context, adds no resident weights, and reuses the *existing, proven*
verify/commit machinery so greedy output stays bit-identical.

## Why this shape

The whole speculative pipeline already exists and is exercised by
`ds41_session_speculate` (`ds4.c:88843`):

```
propose loop (currently DSpark)            -> tokens[0..count-1]
ds41_session_verify(s, tokens, count)      -> d->host_verified rows
acceptance loop  (argmax(host_verified) == tokens[keep])
ds41_session_commit(s, tokens, count, keep)-> rewinds KV to `keep`, pushes tokens
```

Only the **propose loop** is DSpark-specific. Verify and commit run the *target*
model over the block and rewind the target's KV; they do not need the drafter's
weights. DSpark's 8.1 GiB cost is all in the weights and the drafter tensors
(`target/window/markov_*` etc.), not in the verify buffers.

## Blocker and the fix

`ds41_dspark_alloc` (`ds4_deepseek41_dspark.h:71`) returns NULL unless real
weights are present, and `ds41_session_speculate` requires `d` non-NULL:

```c
bool ready = d && !e->quality && ... && ds41_tp_batch_enabled(g);
```

So the change is to make a **weights-free d** possible:

1. `ds41_ngram_alloc()` next to `ds41_dspark_alloc`, allocating only the verify
   side: `verify_residual`, `verify_pre`, `verify_logits`, `verify_pool`,
   `old_raw`, `old_features`, `host_verified`, `host_logits` (proposal buffer can
   be small or NULL), with `d->weights = NULL` and `d->ngram = true`.
2. Guard every drafter-only use with `if (d->weights)`: the propose loop,
   `ds41_dspark_markov`, the stage-profile paths, `ds41_dspark_stage*`.
3. In `ds41_session_speculate`, when `DS4_NGRAM_DRAFT=1` let `ready` skip the
   warm-window requirement (that window exists only to prime DSpark's stages)
   and use the n-gram propose instead of `ds41_session_draft`.

## n-gram propose

Session-local, no weights, O(4) hashing:

- keep the last 4096 tokens in a session ring (already available: the token
  checkpoint plus the graph's recent tokens; add a small ring if needed);
- find the longest suffix (up to 4 tokens) of the history ending at
  `first_token` that occurred earlier;
- propose up to `cap-1` (default 3) tokens following that earlier occurrence;
- stop the proposal at an EOS/stop token; return count=1 when no match exists,
  which the existing code already handles by falling back to plain eval.

Greedy losslessness is structural: an unaccepted draft is never committed, and
`ds41_session_commit` rewinds to `keep`, so the committed token stream is exactly
what plain decode would have produced. The parity test is the 3-prompt A/B.

## Order of work

1. `ds41_ngram_alloc` + `d->weights` guards; build clean with the flag off.
2. n-gram propose + wiring; build.
3. Parity: `DS4_NGRAM_DRAFT=1` must reproduce the 3 reference prompts exactly.
4. Measure decode OFF vs ON at 1M, single-session (14.36 t/s reference), plus
   accept-rate counters (reuse `s->dspark_stats`).
5. Only then the deferred attention gate (`DS4_VERIFY_BATCH_ATTN_GATE=1`), which
   needs a real verify block to be worth measuring.

## Risk notes

- `ds41_session_verify` also writes `d->verify_logits` and, at TP>2 with vocab
  split, does nothing extra (vocab_split is world==2 only), so TP=4 should be
  unaffected — verify with the ring logs (no desync, no timeout).
- `ds41_dspark_commit(g, keep, logits)` is the rewind; it must not require
  weights, but that has to be confirmed by reading it before the first run.
- Keep `DS4_NGRAM_DRAFT` default off; the unit's current default stays
  `BATCHED=0` at 1M with no drafter loaded.

## Confirmed by reading the header (2026-11-27)

- `ds41_dspark_verify` (`ds4_deepseek41_dspark.h:393`) touches only
  `d->positions`, `d->target[]`, `d->window[]`, `d->old_raw`, `d->old_features`,
  `d->verified[]`, `d->host_verified` — **no weights**. It runs the target model
  over the block.
- `ds41_dspark_commit` (`:476`) is also weights-free: it rewinds the target's
  window/target/previous_kv/score/residual/pre/logits from `d->old_*` and
  `d->verified[]`.
- Every `d->weights` use is inside the drafter-only helpers (`ds41_dspark_stage*`,
  the markov path, the propose tensor sizing), i.e. exactly the code an n-gram
  proposer skips.

So `ds41_ngram_alloc` can reuse the same allocation body with `dw == NULL`,
skipping `markov_*`/`confidence*` (the only tensors sized from `dw`), and the
guards are confined to the propose path. Verify + acceptance + rewind are
untouched, which is why greedy losslessness is structural rather than argued.
