# USB4/Thunderbolt RDMA ring: host setup

[README](../README.md) | [Ring design and measurements](USB4_RDMA_RING.md)

The ring is a **host-level** dependency: DS4 cannot build it, fix it, or work
around it. Before `--transport usb4-rdma` can carry a byte, four things have to
be true on every node: a source-aware `thunderbolt.ko`, a
`thunderbolt-ibverbs` module built against the running kernel, an rdma-core
provider matching every libibverbs ABI in use, and a RoCE v2 address on the
USB4 link with the right GID index.

This page is the checklist that took the longest to get right on the reference
cluster (4× Framework Desktop, Ryzen AI Max+ 395, Fedora). Read
[USB4_RDMA_RING.md](USB4_RDMA_RING.md) for the transport design and the
measured numbers, and [DISTRIBUTED.md](DISTRIBUTED.md) for how tensor
parallelism uses it.

## Before you build

Four prerequisites that the build system cannot supply. Each one stops a first
run later, in a way that is hard to attribute.

**1. Weights, on every node.**

```sh
./download_model.sh ds41f-q4      # ~483 GiB, the language model
./download_model.sh ds41f-vision  # ~19 GiB, the vision encoder
```

Both land under `gguf/`, which the launcher passes to every rank. Budget
**~500 GB of fast local NVMe per node**: the Engram tables are read from disk
during inference, so a network mount shows up as decode stalls rather than as
an error.

**2. GPU-visible memory.** A four-node Q4 rank holds ~80 GiB of weights plus a
1M-token KV cache and peaks near 99 GiB of GTT. If `rocminfo` reports a much
smaller pool, raise it with the boot parameters in
[STRIX_HALO.md](STRIX_HALO.md#gpu-visible-memory) and reboot:

```text
amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856
```

These are a starting point for 128 GB machines, not an allocation budget. Do
not disable the IOMMU to copy someone else's numbers.

**3. Key-only SSH from rank 0.** The launcher starts ranks 1-3 remotely over
`ssh node2`, `node3`, `node4`. On node1, `~/.ssh/config` with your own
addresses and account:

```
Host node1
    HostName 192.0.2.11
    User YOUR_USER
Host node2
    HostName 192.0.2.12
    User YOUR_USER
Host node3
    HostName 192.0.2.13
    User YOUR_USER
Host node4
    HostName 192.0.2.14
    User YOUR_USER
```

Then `ssh -o BatchMode=yes node2 true` must succeed without a prompt. Only
node1 needs outbound access; the ring itself is symmetric.

**4. The same checkout path everywhere, and the container.** Rank 0 runs the
checkout at `$REPO`, and by default each worker is told to `cd
$HOME/dev/ds4-v41-pp/src` and resolves its own home, so a different account
per node works as long as the tree sits at the same place under each home. For
one absolute path instead, set `REPO=/opt/ds4` and clone there on all four.
Each node also
needs the toolbox container named by `TOOLBOX` (default `vllm-gfx1151`). The
image is
[`kyuz0/amd-strix-halo-vllm-toolboxes`](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes),
also linked from [STRIX_HALO.md](STRIX_HALO.md#prerequisites). Set `TOOLBOX=""`
to run `./ds4` directly when ROCm is installed on the host.

## 1. The topology decides everything

A four-node daisy chain is a **ring**, not a switch:

```
node1 --- node2 --- node3 --- node4
  |                               |
  +-------------------------------+
```

Every node has exactly two USB4 RDMA HCAs, one facing each neighbour. Only
adjacent nodes can exchange packets; node1 cannot reach node3 directly.

NCCL and RCCL cannot drive this topology, for two independent reasons:

1. Both HCAs on a node usually report the same `pciPath`, so NCCL merges them
   into one device (`ndevs=2`) — two rails to one peer, not two peers.
2. Its ring construction picks non-adjacent rank pairs (observed order
   `0 2 1 3`), which is unroutable here, and it exits with
   `ncclInternalError: Internal check failed`.

The working model is the physical ring: every rank talks only to its two
neighbours, and data walks the ring in `N-1` steps per phase — the classic ring
reduce-scatter plus all-gather, mapped onto the real wiring.

## 2. Kernel: the source-aware thunderbolt module

The RDMA driver has to know which peer a packet came from. Stock
`thunderbolt.ko` hands its protocol handlers a *source-blind* control plane, so
a multi-peer ring cannot form.

- Target Linux 7.2.x/7.3.x (developed on `7.3.4-300.fc45`).
- The build must define `TB_PROTOCOL_HANDLER_HAS_XDOMAIN`, which selects the
  source-aware `tbv_native_control_xdomain_start()` over the legacy
  `tbv_native_control_legacy_start()`. **That macro is the whole point.**
- Install the patched module so it outranks the in-tree path, then rebuild the
  initramfs. Compress with **CRC32**, not the xz default:

```sh
xz -f --check=crc32 -k thunderbolt.ko
sudo install -m644 thunderbolt.ko.xz /lib/modules/$(uname -r)/extra/thunderbolt.ko.xz
sudo depmod -a
sudo dracut --force
```

`/lib/modules/$(uname -r)/extra/` outranks the in-tree module, which matters: a
stock `thunderbolt.ko` rejects a `callback_xd`-only handler, and `modprobe` then
fails with `Invalid argument`. That error is **proof the patched verbs module is
active**, not a regression.

After a reboot:

```sh
dmesg | grep -i 'native_control\|source_aware'   # want source_aware
```

## 3. The thunderbolt-ibverbs module

The module is
[`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs).
Build it against the **running** kernel:

```sh
sudo dnf install -y kernel-modules-$(uname -r)   # otherwise ib_core.ko is missing
sudo depmod -a
```

Without that package you get `Unknown symbol ib_register_device` after reboot.

Keep module options in `/etc/modprobe.d/`, not on a one-off `modprobe`: if
`/etc/modules-load.d/` already loaded the module at boot with defaults, a later
`modprobe profile=...` is a no-op.

```
options thunderbolt-ibverbs profile=linux_perf
```

Verify:

```sh
modinfo thunderbolt | head -3
ibv_devices            # usb4_rdma0..N
```

## 4. rdma-core provider, without overwriting system libibverbs

The userspace provider is versioned by the libibverbs **ABI** it was built
against (`rdmavNN`). A host and a container commonly need *different* builds of
the same provider, so ship it as a standalone object plus a driver stanza
instead of replacing the system library.

```sh
./configure --prefix=/usr --libdir=/usr/lib64
make -j$(nproc) -C build
sudo install -m755 build/lib/libusb4_rdma-rdmavNN.so /usr/lib64/
```

Register it by **driver name**, not by path:

```
# /etc/libibverbs.d/usb4_rdma.driver
driver usb4_rdma
```

Getting this wrong produces a doubled filename
(`libusb4_rdma-rdmav64.so-rdmav64.so`) and `couldn't load driver`. A container
needs its own ABI build beside its own libibverbs; host `rdmav64` objects will
not load into an Ubuntu 24.04 container (`rdmav59`).

## 5. Addresses, GID index and the control plane

RoCE v2 here rides an **IPv4-mapped GID** on the USB4 link, usually
`192.168.240.N`.

- **GID index 0 is link-local and silently returns nothing.** Use the
  IPv4-mapped entry, commonly index 1.
- Leave the management NIC alone. It is the out-of-band control plane — SSH,
  bootstrap and QP metadata exchange — while all payload moves over USB4.
- Never hardcode device indices: Thunderbolt renegotiation shifts
  `usb4_rdmaN`.

```sh
ibv_devinfo -v -d usb4_rdma1 | grep -A2 GID   # want ::ffff:192.168.240.x
```

The ring library discovers the left and right HCA at runtime from sysfs:

```
/sys/class/infiniband/<ibdev>/device          -> PCI fn -> domainN/ -> XDomain
/sys/bus/thunderbolt/devices/<X>/device_name  # peer hostname
/sys/bus/thunderbolt/devices/<X>/unique_id
```

## 6. Verify each link before trusting a collective

```sh
# node2, on the device facing node1
ib_write_bw -d usb4_rdma5 -x 1 -s 65536
# node1
ib_write_bw -d usb4_rdma1 -x 1 -s 65536 192.168.1.102
```

Reference cluster, 2026-11-30: **7.77 µs** 64-byte one-way write latency, and
**8.06 Gb/s at 64 KB / 8.65 Gb/s at 1 MB** per link. 40 Gbps-rated cables do
negotiate 40 Gbps per direction but do **not** raise this: one QP is capped near
1.08 GB/s by the driver, and a second QP pair is far slower rather than faster —
see [the cable section](USB4_RDMA_RING.md#the-80-gbps-cable-upgrade-changed-the-link-not-the-ring).

If perftest works, the collectives are a software problem, not a fabric one.

## 7. Build and run DS4 over the ring

```sh
make strix-halo                        # default: no RDMA, unaffected
make strix-halo -j32 USE_USB4_RDMA=1   # verbs backend
```

Every rank must be built the same way and run the same `USE_USB4_RDMA` setting;
a mixed build is unsupported.

Model-free transport check, no weights needed:

```sh
make test-tp-ring
./tests/test_tp_ring <rank> 4 <ip0,ip1,ip2,ip3> <port>
```

The four-node launch used on the reference cluster is
[`dsbench/usb4-rdma/launch_tp4_best.sh`](../dsbench/usb4-rdma/launch_tp4_best.sh):
it starts ranks 1-3 on node2-4 over passwordless SSH, then rank 0 as
`ds4-server` here, and waits for `/v1/models`. Its header documents every
environment variable (`CTX`, `VISION`, `TP_CORE`, `QP_TIMEOUT`, ...). The
systemd unit that supervises it is
[`ds4-tp4.service`](../dsbench/usb4-rdma/ds4-tp4.service).

## 8. Credits

- [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs)
  provides the kernel module and the rdma-core provider that expose USB4 as a
  verbs device. The ring calls the standard `libibverbs` API; no source from
  it is included here.
- [`kyuz0/amd-strix-halo-vllm-toolboxes`](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes)
  provides the `gfx1151` ROCm toolbox image.

## 9. Failure modes worth knowing

| Symptom | Cause |
|---|---|
| `decompression failed with status 6` | module compressed with CRC64; use `xz --check=crc32` |
| `modprobe: Invalid argument` on thunderbolt_ibverbs | stock `thunderbolt.ko` in effect; the source-aware module is not |
| `Unknown symbol ib_register_device` | `kernel-modules-$(uname -r)` not installed |
| `modprobe profile=` seems ignored | module already auto-loaded at boot; put options in `modprobe.d` |
| `ibv_devices` empty | provider ABI mismatch; `/etc/libibverbs.d/*.driver` must say `driver <name>` |
| perftest connects, no bandwidth | wrong GID index; it must be the IPv4-mapped one |
| sporadic ~70 ms stalls | RNR-NAKed sends (upstream PR #90); the one-sided write path avoids it |
| occasional ~4 ms outlier | an unpinned busy-poll thread; set `--tp-cpu-core` |
