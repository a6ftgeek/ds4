# `dsbench/usb4-rdma` — the four-node ring workbench

Working artifacts for the switchless USB4 RDMA ring. Design and measured
numbers are in [`docs/USB4_RDMA_RING.md`](../../docs/USB4_RDMA_RING.md); host
prerequisites are in [`docs/USB4_RDMA_SETUP.md`](../../docs/USB4_RDMA_SETUP.md).

| File | What it is |
| --- | --- |
| `launch_tp4_best.sh` | the launcher the cluster runs: rank 0 here, ranks 1-3 on node2-4 over SSH. The header documents every env var. |
| `launch_tp4_cli_bench.sh` | earlier CLI benchmark launcher, kept for comparison |
| `ds4-tp4.service` | the systemd unit that supervises the launcher |
| `serving_baseline.py` | HTTP baseline: cold-4K TTFT and warm decode t/s over three fixed prompts |
| `FINAL_STATE_2026_11_24.md` | the shared 2026-11-24 record: Q4 final state, vision, 7.34× prefill, operations, gate audit |
| `ROCM_TP_REPORT.md` | the prefill row split from 2 to N ranks, and the Tier 1-4 history |
| `FEATURE_STATUS.md` | feature-by-feature status log |

These are **recorded measurements, not a maintained benchmark suite.** Every
report carries dates and commit hashes so a row can be traced to the code that
produced it. Numbers from different branches are not comparable; check which
one a row came from before quoting it.

Reproduce the serving rows:

```sh
DS4_API=http://127.0.0.1:8000/v1/chat/completions python3 serving_baseline.py
```

Reproduce the transport rows with the model-free ring tests:

```sh
make test-tp-ring
./tests/test_tp_ring <rank> 4 <ip0,ip1,ip2,ip3> <port>
```

Both are documented in [`docs/TESTING.md`](../../docs/TESTING.md).
