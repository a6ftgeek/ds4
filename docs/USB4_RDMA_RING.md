# USB4/Thunderbolt RDMA ring collectives for DS4 tensor parallelism

> **Status 2026-12-02 — this is production.** Four Framework Desktop nodes run
> `DeepSeek-V4.1-Flash-Q4` at TP=4 over this ring, `-c 1048576`, vision on,
> behind one OpenAI-compatible endpoint at ~10–13 t/s decode, of which ~84 % is
> ring latency. The per-branch measurements below are kept as history; read
> [Final state](#final-state-2026-12-02) at the end for the configuration that
> shipped, the 7.34× prefill fix, and three published negative results (two
> QP pairs, batched verify gates, packed KV).


## Problem

DS4's tensor parallelism is two ranks, `leader` + one `worker`, and every
collective is a single pairwise exchange of half the routed experts. That is a
fine fit for two Macs. It is not a fit for a four-node switchless Thunderbolt
ring, for two independent reasons:

1. **No switch.** Each node has exactly two USB4 RDMA HCAs, one per physical
   neighbour, and node *r* can only reach `(r+1) % world` and
   `(r-1+world) % world`. There is no fabric, so no transport that assumes
   any-to-any reachability can work.
2. **NCCL/RCCL cannot drive this topology.** Both build their topology from
   PCI paths and merge ranks that share one, which is exactly wrong here: two
   HCAs in one host look like one device, and the ring order
   `0->1->2->3->0` is not an ordering over the paths they infer. The result is
   a communicator that either refuses to initialise or routes over a link that
   does not exist.

## Architecture

`ds4_tp_ring.c` adds the collective seam: rank *r* only exchanges with its two
neighbours, and an all-reduce is a ring all-gather followed by a local
reduction, so the number of ring steps is `world-1` regardless of message size.

Two backends implement one contract:

* **USB4** (`misc/usb4/usb4_rdma_ring`, vendored): one-sided
  `IBV_WR_RDMA_WRITE` only. The payload is followed by a trailing 64-bit
  sequence marker inside the same logical message, and the receiver busy-polls
  that marker in its own memory. **No receive WQEs are ever posted.**
* **TCP**: the same ring algorithm over the management network, so the contract
  is testable on a cluster with no verbs device and a missing device degrades
  instead of failing.

### Why one-sided writes and not SEND/RECV

Upstream `thunderbolt-ibverbs` has an open driver bug on RNR-NAKed sends
(PR #90). Any design that consumes receive WQEs hits sporadic
`min_rnr_timer x retry` stalls, 10.24 ms each at the usual setting. A plain
`RDMA_WRITE` consumes no receive WQE, so RNR is **structurally impossible**
rather than merely unlikely. The responder still needs a queue pair, because RC
requires a peer QPN, but it never posts a receive.

### Backend selection and fallback

Each rank probes locally for an active device exposing a non-zero IPv4-mapped
GID. The probes are exchanged over the ring **before any verbs resource is
opened**, and unless every rank is ready all of them take the TCP ring, with a
one-line warning. A probe that succeeds everywhere but then fails to open is a
hard error rather than a silent split, because asymmetric backends would
deadlock. Devices are discovered at runtime; control addresses come from
`--tp-ring-ip`. Nothing about the cluster is compiled in.

### Size generality

The collectives take an arbitrary runtime element count (0 and 1 included, no
world-size multiple, no 4096-byte alignment requirement) and an explicit dtype,
and they reduce in the dtype they were handed. Prefill batches, variable-length
speculative verification and vision embeddings pass their real counts straight
through; the USB4 backend chunks internally. F16/BF16 sums round through
float32 per ring step rather than a float64 accumulator, so they can differ in
the last bit from a sequential sum.

## Collective microbenchmark, 4 nodes

All-reduce latency, identical on all four ranks, 20 iterations per size after
one unmeasured round. Real hardware, real ring.

| Size | USB4 RDMA | TCP ring (5GbE) |
|---|---|---|
| 4 KB | 0.104 ms / 0.32 Gbps | 0.165 ms / 0.20 Gbps |
| 16 KB | 0.135 ms / 0.97 Gbps | 0.330 ms / 0.40 Gbps |
| 64 KB | 0.226 ms / 2.32 Gbps | 0.570 ms / 0.93 Gbps |
| 256 KB | 0.551 ms / 3.81 Gbps | 1.63 ms / 1.29 Gbps |
| 1 MB | 1.898 ms / 4.42 Gbps | 5.72 ms / 1.47 Gbps |

The USB4 column agrees with the earlier standalone ring probe (64 KB
0.227 ms/2.31 Gbps, 256 KB 0.552 ms/3.80 Gbps, 1 MB 2.088 ms/4.02 Gbps), which
independently validates the adapter.

### The 67 ms idle-wake stall is our own ACK timeout

The local ACK timeout is `4.096 us * 2^timeout`, so the IB default `timeout=14`
is **67 ms**. A cold path pays it as a single stall whenever two collectives are
separated by real work. 256 KB all-reduce with 500 ms between calls, ten rounds:

| `USB4_RING_QP_TIMEOUT` | Runs passing | Idle-separated max |
|---|---|---|
| 14 (IB default) | 3/3 | 74.2 / 74.2 / 74.8 ms |
| 10 | 1/3 | 5.2 ms (two init failures) |
| 8 (default here) | 3/3 | 3.7 / 2.3 / 2.9 ms |

Back-to-back collectives are unaffected at every setting (~0.63 ms max), and
with a 5 ms gap — the scale a layer actually exhibits — **no setting stalls**.
So the 67 ms hit requires a genuinely cold path, i.e. init or a long idle, not
the between-layer spacing of decode.

At init the short timeout is occasionally too short: one isolated run at
`timeout=8` failed its init warmup (`TIMEOUT waiting for marker`). The module's
init warmup still wants a retry. This is reported rather than hidden. No
keepalive machinery was added, because measurement did not show it is needed at
layer-scale gaps.

## DS4 inference was NOT MEASURED at this point, and why

> **Update 2026-11-23:** the backend gate described in this section was lifted
> (`fdf2222`, `792508c`) and 2-node TP now runs on this cluster. The transport
> comparison and its numbers are in **World=2: the degenerate ring as the TP=2
> payload plane** at the end of this document. The history below is kept because
> it explains why the first, transport-only change stopped where it did.

A 2-node TCP-vs-RDMA inference comparison was attempted and **could not run**:
`ds4_tp_validate_engine_options` rejects network tensor parallelism on any
backend that is not Metal or CUDA (`ds4_tp.c:778-785`):

```c
bool supported_backend = opt->backend == DS4_BACKEND_METAL;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
supported_backend |= opt->backend == DS4_BACKEND_CUDA;
#endif
if (!supported_backend) {
    tp_set_err(err, errlen, "network tensor parallelism requires Metal or supported CUDA models");
```

This cluster builds `make strix-halo` (`DS4_ROCM_BUILD`), so the CUDA branch is
compiled out and the only accepted backend is Metal, which is not present. The
run exits before loading weights:

```
ds4-bench: network tensor parallelism requires Metal or supported CUDA models
```

So **there are no DS4 tok/s or TTFT numbers in this document**, for TP or
otherwise. The weights themselves are fine (V4-Flash Q2, 86.7 GB, present on
both nodes); the *backend* does not participate in TP. Adding a non-Metal,
non-CUDA TP backend is a prerequisite for measuring tensor parallelism on this
hardware at all, and it is a larger change than the transport.

Note also that a 4–8 GB model does not exist for DS4: the loaders validate
exact shapes against compile-time `DS4_N_EXPERT`/`DS4_N_LAYER`, so only the
project's own checkpoints can load, and the smallest full one is ~81 GB.

## N-rank sharding was still 2-rank (2026-11-23)

> Historical: superseded by `79a9247` (world=4 sharding) and the
> [Final state](#final-state-2026-12-02) section.


The transport is general. The sharding around it is not, which is why
`--tp-world-size` above 2 is refused with a reason instead of running a wrong
split:

* `ds4.h:104-108` — `ds4_tp_role` has `NONE/LEADER/WORKER`, no rank; `ds4_tp.c:2437`
  derives `rank = role == LEADER ? 0 : 1`.
* `ds4_tp.c:2458-2466` — the leader `accept()`s exactly one worker.
* `ds4_cuda.cu:4854` — `if ((world != 1u && world != 2u) || rank >= world) return 0;`
* `ds4_cuda.cu:5019-5021` — `cuda_build_derived_artifacts(..., rank, 2)`,
  a literal 2.
* `ds4_cuda.cu:474-477`, `5023-5028` — routed experts are split as **halves
  along the intermediate dimension** (`mid/2`, `K/64`), not per-expert
  ownership, so "each rank keeps half of every expert".
* `ds4.c:24253`, `33382`, `26809`, `42294` — attention, FFN and shared-expert
  splits all gated on `g->tp_world == 2`.
* `ds4.c:42343`, `43250`, `43285` — `g->tp_rank == (il & 1u)`: shared-expert
  ownership alternates on layer parity, which has no N-rank meaning.
* `ds4_tp.h:126-138` — the slab holds one peer slot per gate; there is no
  per-peer dimension.
* `ds4_tp.c:3724` — the logits split is a fixed two-way halving.

318 `tp_world`/`tp_rank` references exist; roughly 40 are explicit
`tp_world == 2` graph-shape decisions. That is why this PR lands the transport
and stops.

## Reproduction

Host-side prerequisites (source-aware kernel module, verbs provider, GID
index) are in [USB4_RDMA_SETUP.md](USB4_RDMA_SETUP.md); this section only
covers building and running the engine.

```sh
# Build both ways; only the second needs libibverbs.
make strix-halo -j32
make strix-halo -j32 USE_USB4_RDMA=1

# Ring collective tests, no weights needed.
make test-tp-ring                                   # four ranks on loopback
./tests/test_tp_ring <rank> 4 <ip0,ip1,ip2,ip3> <port>
# A/B the ACK timeout:
USB4_RING_QP_TIMEOUT=14 TEST_RING_GAP_MS=500 ./tests/test_tp_ring 0 4 ... <port>

# Existing 2-rank transport tests.
make tests/test_tp_rdma tests/test_tp_tcp tests/test_tp_link
```

Options: `--transport usb4-rdma`, `--tp-world-size N`, `--tp-ring-ip ADDR`
(repeat per rank, in rank order), `--tp-cpu-core N`. Defaults are unchanged;
`world_size` defaults to 2 and every new field is inert unless set.

## NOT verified when this was written (2026-11-23)

> Historical. On the production branch the N-rank and world=4 items below are
> verified — see [Final state](#final-state-2026-12-02). What is still
> unverified is a mixed `USE_USB4_RDMA` build across ranks and any long soak.

* **Any DS4 inference metric** — this document's original numbers predate the
  ROCm TP backend; the 2-node numbers are in the world=2 section below.
* **N-rank TP end to end** — the sharding is still 2-rank.
* **`--transport usb4-rdma` above world=2** — allowed and measured at world=2
  only; larger worlds remain refused by the sharding gate.
* **Full `make strix-halo` on the other nodes** — the ring seam builds on all
  four nodes (0 warnings, both modes); the full tree build was done on one host
  only, because that is where the checkout lives.
* **Mixed `USE_USB4_RDMA` settings across ranks** — unsupported; every rank
  must use the same build setting.
* **Long-run stability** — the microbenchmarks are 20 iterations per size and
  10 rounds per gap setting, not a soak test, and the TP=2 run is 16 generated
  tokens.

## World=2: the degenerate ring as the TP=2 payload plane

`--transport usb4-rdma` also runs at world=2, where both ring directions
collapse onto a single peer. (This section describes the state before
`79a9247` generalised the sharding to N ranks; see
[Final state](#final-state-2026-12-02).) Rank
0's right and left neighbour are both rank 1, so both ring directions resolve
to the same HCA. `usb4_rdma_ring.c` opens that device once and shares the
`ibv_context` and PD, then creates two QPs — `out` for the writes to the peer
and `in` for the peer's writes — each with its own CQ. The discovery path
already accepts one XDomain playing both roles. The TCP control ring, the gate
headers and the command mailbox stay on the 5GbE sockets; only the bulk gate
payload moves over the ring, which is the split the driver supports.

Isolated two-node (`node1`+`node2`) test, 512 KiB chunk; `correct=YES` on both
ranks at every size, including the unaligned 1,000,003-element F32 case:

| Size | all_reduce |
|---|---|
| 4 KB | 0.042 ms / 0.79 Gbps |
| 16 KB | 0.059 ms / 2.21 Gbps |
| 64 KB | 0.119 ms / 4.42 Gbps |
| 256 KB | 0.332 ms / 6.32 Gbps |
| 1 MB | 1.125 ms / 7.46 Gbps |

DS4 TP=2, `ctx 2048`, greedy, 16 tokens, `--tp-cpu-core 8`:

| | TP=1 | TP=2 TCP | TP=2 USB4 RDMA |
|---|---|---|---|
| prefill t/s | 89.62 | 88.59 | 93.84 |
| decode t/s | 16.92 | 10.17 | 10.23 |
| ms/token | 59.1 | 98.3 | 97.8 |
| whole gate exchange | — | 129.8 us | 104.3 us |
| resident model/rank | 80.76 GiB | 44.48 GiB | 44.48 GiB |
| GTT peak/rank | 87.88 GiB | 55.97 GiB | 55.97 GiB |

The ring all-gather itself is 60.1 us per decode gate; the rest of the 104.3 us
is the TCP header rendezvous. TCP has no separately measured payload because
production sends header and payload in one call; a variant that split them
measured 107 us of payload and a 150.7 us whole exchange, i.e. the split costs
about 20 us, which is why the production API was left coalesced.

The greedy 16-token text is byte-identical across all three configurations.
Prefill varies by a few percent between runs (clocks); decode is stable.

The ~900 us/layer implied by the 10.17 t/s vs 16.92 t/s delta is **not** the
exchange: the measured whole gate exchange is 130 us/layer over TCP and 104
us/layer over USB4, so ~780 us/layer sits outside the exchange (per-rank
compute / MoE efficiency at the 50/50 expert split, not the link). USB4 RDMA
removes ~25 us/layer, about 1 ms/token — real, but far too small to close the
gap. Three practical requirements came out of this: the RDMA busy-poll thread
must be pinned (`--tp-cpu-core`), because otherwise scheduling gaps stretch the
tail to ~10 ms and decode falls to 6.43 t/s; 512 KiB is the largest chunk that
fits the container's 8 MiB `RLIMIT_MEMLOCK` (4 MiB fails `ibv_reg_mr` with
`ENOMEM`); and the engine raises `USB4_RING_QP_TIMEOUT` to 14 (67 ms) unless
the caller set it, because the first prefill gate follows seconds of setup and
the library's 1.05 ms default flushed the write with retry exhaustion.

## Two cluster-facing caveats

* `unique_id` in sysfs is per-port/router, **not** a per-node identity;
  `device_name` is the stable identity.
* `misc/usb4/usb4_rdma_ring.c` is original code written against the standard
  `libibverbs` API and refactored from this project's own `ring_allreduce.c`
  bench prototype. No third-party source or header is vendored. It differs
  from that prototype in exactly two places — the `#ifndef _GNU_SOURCE`
  guard and the QP ACK timeout default — both documented at their call
  sites.

## World=4 verified end to end (2026-11-24)

Four nodes, one 81 GiB Q2 checkpoint per host
(`DeepSeek-V4-Flash-...-0731.gguf`), greedy, `--temp 0 -n 16`, rank 0 on node1
and ranks 1-3 on node2-4, `--transport usb4-rdma --tp-world-size 4
--tp-cpu-core 2`. Launch script: `dsbench/usb4-rdma/launch_tp4_best.sh`.

| config | resident/rank | GTT peak/rank | prefill t/s | decode t/s |
|---|---:|---:|---:|---:|
| TP=4 USB4, ctx 2048 | 26.34 GiB | 37.82 GiB | 64.25 | 9.65 |
| TP=4 USB4, ctx 1048576 | 26.34 GiB | 47.88 GiB | 234.42 (30k-token prompt) | 8.43 |

The ctx-2048 text is md5 `a13ba035b8347fa92e602fd8f751ca91`, byte-identical to
the TP=1 reference for the same prompt. Prefill varies by a few percent between
runs (clocks and prompt length); decode is stable. The 43-layer expert-owning
split holds resident model/rank at 26.34 GiB, the same as the TP=2 USB4 split.

### 1M context with compressed KV

`-c 1048576` is the checkpoint's trained context and the largest value tested.
The graph backend allocates:

```
memory: KV 13.79 GiB (raw 0.36 + compressed 13.44) + buffers 8.00 GiB
        + resident model 26.34 GiB = 48.13 GiB planned
memory detail: ctx=1048576 prefill_cap=4096 raw_kv_rows=4352
               compressed_kv_rows=262146 backend=rocm
```

Every rank printed the same plan. GTT peak was 47.88 GiB/rank and node1
`MemAvailable` never fell below 42.85 GiB, so 1M is reachable with wide headroom
on a 124 GiB UMA host. A 30,474-token story prompt, with "was assigned the
number ..." facts deep in the text and the output task at the end, produced

```
Bob=34
Alice=52
Clara=71
```

which are the exact written-out assignments in the prompt (Bob=34 is also the
given example), and prefill ran at 234.42 t/s in 4096-token chunks. Filling the
full 1M tokens was not attempted: at the measured chunk rate it is a multi-hour
prefill, and context capacity is already proven by the allocation above.

### Features not enabled at world=4

> **Superseded the same day.** Vision was fixed at world=4 in `087bb3f` — see
> [Final state](#final-state-2026-12-02). DSpark/MTP remains off; the
> speculative work is in the perf branch and is a measured net loss.

* **Vision** stays off. The downloadable `ds41f-vision` file is the V4.1
  sidecar; the 0731 checkpoint is rejected at `ds4.c:74106`, V4.1 vision is
  Metal-only at `ds4.c:74034`, and the 0731 weights contain no vision
  projection (the Vision-Exp checkpoint is a different download). All four
  ranks exit with:
  `ds4: --vision requires GLM-5.3, Qwen3.8-Flash-Next or the pinned DeepSeek V4
  Flash Vision-Exp or V4.1 Flash model`.
* **DSpark / MTP** stays off. The matching 0731 drafter runs on ROCm
  single-host, but the mirrored speculative-verify worker path is rank-1-only
  (`ds4.c:85410`) and the lockstep drafter split is compiled out on ROCm
  (`ds4.c:75261`, `ds4.c:80511`). At world=4, ranks 2 and 3 abort with
  `tp: spec cycle outside worker mode` at the first spec cycle. Details and the
  single-host measurement are in `dsbench/usb4-rdma/FEATURE_STATUS.md`.

## Final state (2026-12-02)

What actually runs, and what superseded the sections above.

### The deployment

| item | value |
|---|---|
| nodes | 4× Framework Desktop, Ryzen AI Max+ 395 (`gfx1151`), 128 GB, Fedora + toolbox |
| model | DeepSeek V4.1 Flash Q4 (`DeepSeek-V4.1-Flash-Q4.gguf`, 518,596,067,328 B) |
| resident | 80.56 GiB/rank, weights sharded by per-rank expert ownership |
| context | `-c 1048576` with compressed KV, plus the V4.1 vision encoder |
| GTT peak | 98.74 GiB of 124, with the encoder loaded |
| launch | `--rocm --tensor-parallel --transport usb4-rdma --tp-world-size 4 --tp-cpu-core 2`, `USB4_RING_QP_TIMEOUT=14` |
| API | `http://192.168.1.101:8000/v1`, model id `deepseek-v4.1-flash` |

`--tp-world-size` above 2 is **ROCm only** (`ds4_tp.c:1141`). The CUDA and
Metal derived-artifact builders, the attention head split and the two-way
logits halving are still 2-rank, so those backends refuse a larger world with
an explanatory error rather than running a wrong split.

### What changed after the sections above

- **Vision works at world=4** (`087bb3f`). The "V4.1 vision requires Metal"
  gate in `ds4.c` is compiled out for ROCm builds, and the encoder now
  projects at the bound `projection_dim` (5120 for V4.1) instead of the
  V4-Flash 4096, which had left 1024 of every 5120 lanes uninitialised.
  Verified with a 560×560 image through `/v1/chat/completions`: all four
  elements described correctly, and ranks 1–3 logged the same encoder rows as
  rank 0 — that is the world=4 broadcast working.
- **Text prefill is 7.34× faster** (`d6c3f84`). `ds41_tp_batch_enabled`
  admitted only world 1 or 2, so world=4 fell back to the token-major scalar
  path at 80 exchanges per token; and
  `ds4_gpu_attention_output_low_q8_rows_exact_tensor` was a
  `ROCM_UNAVAILABLE_INT` stub. Same binary, same 282-token prompt, ctx
  1048576: **9.80 → 71.96 t/s**. Two caveats from the same run: prompts under
  256 tokens take the 8-row short path (~13 t/s), and image prompts stay
  token-major by design.
- **1M context fits with headroom.** Every rank printed the same plan, and
  `MemAvailable` on rank 0 never fell below 42.85 GiB. A 30,474-token prompt
  with facts buried deep in it was answered exactly, at 234.42 t/s in
  4096-token chunks.

### The ring is the cost of a token

Decode does **80 exchanges per token** — two gates on each of 40 layers,
issued strictly in sequence. Measured across two A/B points, ~84 % of the
token is ring latency and ~16 % is compute, Engram reads and the output head;
a gate costs **~0.93–1.11 ms** end to end against a **0.529 ms** standalone
256 KB all-reduce. The difference is ds4-side staging: a device sync, a
256 KB memcpy into the registered slab, and the subtract pass.

That is why decode sits at ~10–13 t/s and why the reason to run TP=4 is
**capacity, not speed**: 518 GB of weights and a 1M context on machines that
each hold 128 GB.

### The 80 Gbps cable upgrade changed the link, not the ring

The new cables negotiate **40 Gbps per direction** (20.0 Gb/s × 2 lanes, up
from 20). The ring did not move, for two separate reasons:

| attempt | result |
|---|---|
| one QP, `ib_write_bw` 64 KB / 1 MB | 8.06 / 8.65 Gb/s — unchanged; the datapath caps at ~1.08 GB/s per QP |
| 256 KB ring all-reduce, one QP | 0.529 ms (84.7 µs/step) — unchanged |
| two QP pairs per direction (`feat/usb4-2qp-ring`) | **6–9× slower**: 5.3 ms per 256 KB all-reduce, with `data_tx_credit_stalls` at 124k and retransmits on both pairs |
| `native_tx_max_inflight` 32 → 256 | noise (8.31 → 9.08 Gb/s); restored to 32 |

The two-QP branch is *correct* — `test_ring_sizes` reports failures=0 at both
one and two lanes — and is kept as a published negative result, not for
production. Production is one QP at `QP_TIMEOUT=14`; a lower timeout starts
faster inside the library but fails the cold-path warmup with retry
exhaustion. The 40 Gbps is unreachable from userspace with this driver, so
the next lever is driver-side rail alignment, not ds4.

### Three negative results, kept

Speculative decode is the obvious fix for a ring-bound token, and it does not
pay on this transport:

- **Batched verify gates.** A 6-row verify block costs 460 ms because every
  row pays all 80 gates — slope 62.5 ms/row, intercept 85 ms. Batching the
  exchange cuts 480 → 80 exchanges, but a batched exchange costs **~34 ms**
  against ~0.93 ms for a row gate, so the block still costs 2.7 s, worse than
  decoding the six rows outright. The cause is structural: the fast multi-row
  verbs window is gated on `world == 2` (`ds4_tp.c:2935`), and at TP=4 every
  gate rides the USB4 ring, which has no multi-row window.
- **N-gram drafter.** The weights-free propose path works (`0.000 ms`) and the
  verify rows are correctly aligned, but the verify block costs one decode per
  row, so it is a net loss: 9.38 vs 14.31 t/s free-form. Speculation cannot
  pay until the verify block is cheaper than plain decode.
- **Packed KV.** Bit-exact on hardware and **−4.3 GiB per 1M slot** (19,054 →
  14,654 MiB), but ~12.8 GiB of fixed per-session workspace dominates, so it
  cannot buy a concurrent 1M slot, and it costs 5–9 % decode. Parked behind
  `DS4_ROCM_PACKED_KV`.

All three are env-gated and default off. The audit trail with every
`file:line` is in `dsbench/context/PHASE_FINAL_2026_11_27.md`.

### Reproducing it

```sh
# all four nodes: same binary and the same build flags
make strix-halo -j32 USE_USB4_RDMA=1

# transport only, no weights
make test-tp-ring
./tests/test_tp_ring <rank> 4 <ip0,ip1,ip2,ip3> <port>
```

`dsbench/usb4-rdma/launch_tp4_best.sh` is the launcher the systemd unit calls;
`dsbench/usb4-rdma/ROCM_TP_REPORT.md` and `FEATURE_STATUS.md` are the working
logs. The ring needs `hellas-ai/thunderbolt-ibverbs` with RoCE v2 on **GID
index 1** — index 0 is link-local and silently useless — and an 8 MiB
`RLIMIT_MEMLOCK`, because a 512 KiB chunk is the largest `ibv_reg_mr` that
fits. Pin the busy-poll thread with `--tp-cpu-core`: unpinned, scheduling gaps
stretch the tail to ~10 ms and decode falls from ~10.2 to 6.43 t/s.
