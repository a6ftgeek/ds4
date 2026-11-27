# Packed `comp_kv` — feasibility and implementation plan (2026-11-27)

Status: **codec landed and proven bit-exact** (`ds4_kv_pack.h`,
`tests/test_v41_packed_kv.c`, `make test-v41-packed-kv`). The engine still stores
FP32 rows; the write/read wiring is the next slice. Read section 1 before
expecting packing to reach 3 slots at 1M - the measured per-session allocation
says it cannot.

## 1. What the engine actually allocates (measured)

`ds4: V4.1 static context buffers` is `ds41_graph_bytes(ctx)` per session:

| ctx | graph bytes per session |
|---:|---:|
| 1,048,576 | 18.61 GiB (19,054.40 MiB) |
| 917,504 | 17.22 GiB (17,628.33 MiB) |

Fit: **fixed part ≈ 7.5 GiB per session**, marginal **≈ 11.1 KiB/token**.
KV rows (`2.5·ctx` rows × 640 floats × 4 B) account for ≈ 6.25 KiB/token of that
marginal cost; the rest is index scores, sort scratch and block masks.

Admission budget, from the failed 3-slot runs and the passing 1-slot run:
`ds41_memory_budget` = **109.44 GiB**, of which weights + host maps take
**≈ 84.2 GiB**, leaving **≈ 25.2 GiB for every session graph combined**.

| slots | ctx | graphs needed | fits 25.2 GiB? |
|---:|---:|---:|---|
| 1 | 1M | 18.6 | yes (7 GiB spare) |
| 2 | 1M | 37.2 | no |
| 3 | 256K | 30.8 | no (measured: 114.22 GiB requested) |
| 3 | 128K | 26.6 | no |
| 3 | 64K | 24.5 | yes, ~0.7 GiB spare |

## 2. What packing KV does and does not buy

Packing the compressed rows to FP4 codes + per-block scale moves a row from
2048 B to ≈ 288 B (**7.1×**), or to ≈ 272 B for the FP8 raw ring (**7.5×**).
That removes ≈ 5.4 KiB/token of the 11.1 KiB/token marginal cost.

- Graph at 1M: 18.6 → **≈ 13.5 GiB**.
- Graphs for 3 slots at 1M: 40.5 GiB — **still 15 GiB over the 25.2 GiB budget.**
- Best case becomes 3 slots at ≈128K (24.8 GiB) instead of 64K.

**Conclusion: packing is necessary but not sufficient for 3 warm slots at 1M.**
The blocker is the ≈7.5 GiB *fixed* workspace per session (prefill/carry scratch),
which three slots multiply to 22.5 GiB — the entire graph budget on its own.

## 3. What packing is genuinely worth

- **Memory:** KV 6.0 GiB → 0.9 GiB per 1M slot; ~5 GiB returned to the page cache.
- **Bandwidth:** attention reads 7× fewer KV bytes. Decode is ~84% ring-bound, so
  expect only a few percent of decode; prefill attention benefits more.
- **Disk/session payload:** the KV save/load body shrinks by the same factor.
- **Capacity:** 1M context becomes cheap enough that 2 slots at 768K–1M or 3 at
  ~128K fit without a code change to the workspace.

It is a memory/bandwidth feature. It is **not** the decode lever — that is the
ring exchange (Phase 2).

## 4. Implementation plan (if we proceed)

Scope: ROCm + CPU reference + disk payload. Metal/CUDA only need to keep
compiling behind the existing stubs.

**Format** (`ds4_kv_pack.h`, shared by engine and test):

```
FP4 ring (compressed rows, width 512):
  block = 16 values -> 1 byte of scale (E4M3) + 8 bytes of nibbles  = 9 B
  512 values -> 32 blocks -> 288 B
FP8 ring (raw K rows, width 512):
  block = 32 values -> 1 byte of scale (E8M0) + 16 bytes of codes  = 17 B
  512 values -> 16 blocks -> 272 B
```

Writer stores the same (scale, code) the current kernel computes, so the reader's
`bf16(code * scale)` reproduces today's stored float **bit-for-bit**.

**Call sites to change (ROCm only):**

| purpose | site |
|---|---|
| write | `ds41_rope_store` `ds4.c:41929`, `ds41_rope` + `ds4_gpu_dsv41_quantize` fallback |
| decode attention | `ds4.c:42370` (`ds4_gpu_dsv41_attention_decode`) |
| decode gather | `ds4.c:42373` (`ds4_gpu_dsv41_gather_kv`) |
| prefill attention | `ds4.c:43345`, `43350` |
| KV migration between slots | `ds4.c:43171`, `43165` |
| disk payload | `ds41_state_spans` `ds4.c:65658`, `ds41_save_payload` `65684`, `ds41_load_payload` `65711` |
| index ring | `41971` `index_keys_bf16`, `42260`–`42283` score/topk |
| CPU reference | `kv_cache_push_comp` `ds4.c:14674`, `dsv4_fp8_kv_quantize_row_inplace_cpu` `3843` |

**Toggle:** `DS4_ROCM_PACKED_KV` (0 = today's FP32 rows, 1 = packed). Default 0
until parity + a serving sweep pass, then default 1 with the env able to force 0.

**Test first** (`tests/test_v41_packed_kv.c`, no GPU needed) - implemented:
1. **done** - codec: `unpack(pack(row))` equals the current in-place rounding,
   bitwise, over 10 adversarial cases (zeros, -0.0, denormals, ±max, one huge
   value). Row sizes: FP4 288 B (7.11x), FP8 528 B (3.88x);
2. row size: `ds41_kv_row_bytes` matches the table above;
3. then, on GPU, the kernel parity matrix: decode, mixed raw+compressed, prefill,
   indexed attention — packed vs unpacked logits, bit-exact.

## 5. Recommendation

1. **Phase 2 first** (fast multi-row verify gate): it is the only change that
   moves decode, which is what "max performance" means here.
2. Pack the KV afterwards as a **memory/bandwidth** feature, expecting
   2 slots at ~1M or 3 at ~128K — not 3 at 1M.
3. If 3 warm slots at 1M is a hard requirement, the change is **sharing or
   lazily allocating the 7.5 GiB per-session workspace**, not the KV format.

## 6. Measured insertion points (2026-11-27, after the first wiring)

The fan-out is much smaller than the 370 `comp_kv` references suggested, because
every consumer either stages or gathers first:

| path | how the compressed ring is read | work to pack |
|---|---|---|
| decode | `ds4_gpu_dsv41_gather_kv` copies <=512 selected rows into `g->selected_kv` | **done** (`gather_kv_packed`) |
| decode, staged | `ds4_gpu_dsv41_attention_decode` reads the ring itself | skipped when packed |
| prefill batch, `n_comp < 512` | `ds4_gpu_attention_decode_mixed_batch_heads_tensor` (`launch:470`) | its staging copy |
| prefill batch, `n_comp >= 512` | `ds4_gpu_attention_indexed_mixed_batch_heads_tensor` (`launch:498`) | its staging copy |
| prefill, raw only | `ds4_gpu_attention_decode_raw_batch_heads_tensor` (`launch:449`) | none |

Both mixed paths already copy raw+comp into a scratch buffer through
`attention_prefill_pack_mixed_kv_kernel` (`rocm/ds4_rocm_attention.cuh:451`,
launched at `attention_launch.cuh:750` and `:944`). So packing those two paths
means **one dequantizing variant of that pack kernel** plus a `packed` flag on
the two wrappers - not porting the 8 attention kernels.

`ds4.c` itself touches the ring in only 8 places (all now row-size aware):
write at `42222`/`43217`, decode at `42412`-`42418`, prefill at `43392`/`43397`,
payload span at `65713`, allocation at `41546`.
