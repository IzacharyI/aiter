# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Muse Spark MoE unpool tail: all-gather of per-rank column slabs over xGMI (TP4, gfx950).

Each of the 4 ranks computes split-K FP32 partials of its own column slab of an [M, 8192] output. One launch
(``csrc/kernels/muse_moe_tail_gather.hip``) sums the partials in split order, rounds once to BF16, writes the slab
and pushes it to the peers' IPC inboxes, then fills the peers' slabs from this rank's inbox. The data is its own
flag (BF16 -0.0 sentinel; senders write +0.0 for -0.0), so no fence and no separate flag are needed, and the call
is CUDA-graph replayable. Every rank must issue the calls of one instance in the same order. See
``MuseMoETailGather`` for the calling contract.

``SentinelInbox`` gives a peer-mapped inbox filled with the same sentinel, for producers that push BF16 rows
with the same protocol from another kernel.

The code object is compiled with ``hipcc --genco -O3`` into the aiter JIT directory.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import os
import subprocess
import tempfile

import torch
import torch.distributed as dist

from aiter.jit.core import AITER_CSRC_DIR, get_user_jit_dir

_SRC = os.path.join(AITER_CSRC_DIR, "kernels", "muse_moe_tail_gather.hip")

NR = 4  # TP ranks
OUT_COLS = 8192
NTHR = 256
SPLIT_K = (1, 2, 4, 8)
BLOCKS_PER_ROW = (1, 2, 4)
_ROW_BYTES = OUT_COLS * 2
_SLOTS = 3  # ring slots per (sender, row) in an inbox

_P = ctypes.c_void_p


class _TArgs(ctypes.Structure):
    _fields_ = [
        ("part", _P),
        ("out", _P),
        ("bounds", _P),
        ("inbox", _P * NR),
        ("row_state", _P),
        ("err", _P),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("sw", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
    ]


if ctypes.sizeof(_TArgs) != 88:  # must match struct TArgs in the kernel source
    raise ImportError(
        f"muse_moe_tail_gather: _TArgs is {ctypes.sizeof(_TArgs)} bytes, the kernel expects 88"
    )


class _FillArgs(ctypes.Structure):
    _fields_ = [("p", _P), ("n16", ctypes.c_uint64)]


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


_hip = None


def _hip_lib():
    global _hip
    if _hip is None:
        h = ctypes.CDLL("libamdhip64.so")
        h.hipModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        h.hipModuleGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        h.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        )
        h.hipMalloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        h.hipIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipIpcOpenMemHandle.argtypes = [ctypes.c_void_p, _IpcHandle, ctypes.c_uint]
        h.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        h.hipFree.argtypes = [ctypes.c_void_p]
        h.hipModuleUnload.argtypes = [ctypes.c_void_p]
        h.hipGetErrorString.restype = ctypes.c_char_p
        _hip = h
    return _hip


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(
            f"muse_moe_tail_gather: {what} failed: {rc} "
            f"({_hip_lib().hipGetErrorString(rc).decode()})"
        )


def _require(ok: bool, msg: str) -> None:
    # An explicit raise, not assert: the checks must also run under python -O.
    if not ok:
        raise ValueError(f"muse_moe_tail_gather: {msg}")


def _all_ok(problems: list, what: str, cpu_group, exc=RuntimeError) -> None:
    """Gather every rank's problems and raise ``exc`` on every rank if any rank has one, so no rank is left
    waiting in a later collective or in the kernel. Every rank must reach this call."""
    gathered = [None] * NR
    dist.all_gather_object(gathered, list(problems), group=cpu_group)
    bad = {r: p for r, p in enumerate(gathered) if p}
    if bad:
        raise exc(f"muse_moe_tail_gather: {what} failed: {bad}")


def _try(problems: list, what: str, fn):
    """Run ``fn``; on an exception record it in ``problems`` instead of raising (callers sync with _all_ok)."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - reported on every rank by _all_ok
        problems.append(f"{what}: {e!r}")
        return None


def _build(device: torch.device, flags: tuple):
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    with open(_SRC, "rb") as f:
        src = f.read()
    key = hashlib.sha256(src + repr((arch, flags)).encode()).hexdigest()[:20]
    cdir = os.path.join(get_user_jit_dir(), "build", "muse_moe_tail_gather")
    os.makedirs(cdir, exist_ok=True)
    co = os.path.join(cdir, f"muse_moe_tail_gather_{key}.co")
    if not os.path.exists(co):
        hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
        fd, tmp = tempfile.mkstemp(dir=cdir, suffix=".co")
        os.close(fd)
        cmd = [hipcc, "--genco", f"--offload-arch={arch}", "-O3", *flags]
        r = subprocess.run(
            cmd + ["-o", tmp, _SRC], capture_output=True, text=True, check=False
        )
        if r.returncode != 0:
            raise RuntimeError(f"hipcc failed for {_SRC}:\n{r.stderr[-4000:]}")
        os.replace(tmp, co)  # atomic: concurrent ranks may build the same key
    module = ctypes.c_void_p()
    _check(_hip_lib().hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad")
    return module


def _fn(module, name: str) -> ctypes.c_void_p:
    f = ctypes.c_void_p()
    _check(
        _hip_lib().hipModuleGetFunction(ctypes.byref(f), module, name.encode()), name
    )
    return f


def _launch(fn, grid: int, args, stream: int) -> None:
    size = ctypes.c_size_t(ctypes.sizeof(args))
    extra = (ctypes.c_void_p * 5)(
        1, ctypes.addressof(args), 2, ctypes.addressof(size), 3
    )
    _check(
        _hip_lib().hipModuleLaunchKernel(
            fn, grid, 1, 1, NTHR, 1, 1, 0, ctypes.c_void_p(stream), None,
            ctypes.cast(extra, ctypes.c_void_p),
        ),
        "hipModuleLaunchKernel",
    )  # fmt: skip


def _check_device(device: torch.device, cpu_group, min_cus: int = 0) -> None:
    """The bound device on every rank is a gfx950 with enough CUs (raised on all ranks otherwise)."""
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    problems = []
    if arch != "gfx950":
        problems.append(f"device {device} is {arch}, not gfx950")
    if props.multi_processor_count < min_cus:
        problems.append(
            f"{min_cus} co-resident blocks needed, device has {props.multi_processor_count} CUs"
        )
    _all_ok(problems, "device check", cpu_group, exc=NotImplementedError)


def _same_on_all_ranks(value, what: str, cpu_group) -> None:
    """``value`` must be identical on every rank of the group (ValueError on all ranks otherwise)."""
    gathered = [None] * NR
    dist.all_gather_object(gathered, value, group=cpu_group)
    if any(v != gathered[0] for v in gathered):
        raise ValueError(
            f"muse_moe_tail_gather: {what} differs across ranks: {gathered}"
        )


class _Inbox:
    """This rank's sentinel-filled inbox and the peers' inboxes mapped through IPC (collective)."""

    def __init__(self, cpu_group, device: torch.device, nbytes: int, fill_fn):
        h = _hip_lib()
        self.rank = dist.get_rank(group=cpu_group)
        problems = []
        ptr = ctypes.c_void_p()
        raw = b""
        if h.hipMalloc(ctypes.byref(ptr), nbytes) != 0:
            problems.append("hipMalloc")
            ptr = ctypes.c_void_p()
        else:
            handle = _IpcHandle()
            if h.hipIpcGetMemHandle(ctypes.byref(handle), ptr) != 0:
                problems.append("hipIpcGetMemHandle")
            else:
                raw = ctypes.string_at(ctypes.addressof(handle), 64)
        handles = [None] * NR
        dist.all_gather_object(handles, raw, group=cpu_group)
        opened = {}
        if all(handles):
            for i, peer_raw in enumerate(handles):
                if i == self.rank:
                    continue
                peer, ph = ctypes.c_void_p(), _IpcHandle()
                ctypes.memmove(ctypes.addressof(ph), peer_raw, 64)
                if h.hipIpcOpenMemHandle(ctypes.byref(peer), ph, 0x1) != 0:
                    problems.append(f"hipIpcOpenMemHandle(rank {i})")
                    break
                opened[i] = peer.value
        elif not problems:
            problems.append("a peer has no IPC handle")
        if not problems:
            stream = torch.cuda.current_stream(device).cuda_stream
            _try(
                problems,
                "inbox fill",
                lambda: _launch(
                    fill_fn, 1024, _FillArgs(ptr.value, nbytes // 16), stream
                ),
            )
            _try(problems, "inbox fill sync", lambda: torch.cuda.synchronize(device))
        try:
            _all_ok(problems, "IPC inbox setup", cpu_group)
        except RuntimeError:
            for addr in opened.values():
                h.hipIpcCloseMemHandle(ctypes.c_void_p(addr))
            dist.barrier(group=cpu_group)  # no peer maps this rank's inbox any more
            if ptr.value:
                h.hipFree(ptr)
            raise
        self.addresses = tuple(
            ptr.value if i == self.rank else opened[i] for i in range(NR)
        )

    def release(self, cpu_group, errors: list) -> None:
        """Unmap the peers, then free this rank's inbox once no peer maps it (collective)."""
        h = _hip_lib()
        for i, addr in enumerate(self.addresses):
            if i != self.rank and h.hipIpcCloseMemHandle(ctypes.c_void_p(addr)) != 0:
                errors.append(f"hipIpcCloseMemHandle(rank {i})")
        dist.barrier(group=cpu_group)  # no peer maps this rank's inbox any more
        if h.hipFree(ctypes.c_void_p(self.addresses[self.rank])) != 0:
            errors.append("hipFree")


def _setup(cpu_group, device, flags: tuple, kernel: str | None, inbox_bytes: int):
    """Build the code object, look up the kernels and map the inbox, collectively; on a failure on any rank,
    every rank releases what it set up and raises."""
    problems = []
    module = _try(problems, "kernel build", lambda: _build(device, flags))
    fns = None
    if module is not None:
        names = ("muse_tail_fill",) + ((kernel,) if kernel else ())
        fns = _try(problems, "kernel lookup", lambda: [_fn(module, n) for n in names])
    try:
        _all_ok(problems, "kernel build", cpu_group)
        inbox = _Inbox(cpu_group, device, inbox_bytes, fns[0])
    except Exception:
        if module is not None:
            _hip_lib().hipModuleUnload(module)
        raise
    return module, fns, inbox


def _close(cpu_group, device, module, inbox: _Inbox, what: str) -> None:
    """Release ``inbox`` and ``module`` (collective). Every rank reaches both barriers even if a local step
    fails; failures are raised afterwards."""
    errors = []
    with torch.cuda.device(device):
        _try(errors, "synchronize", lambda: torch.cuda.synchronize(device))
        dist.barrier(group=cpu_group)
        inbox.release(cpu_group, errors)
        if _hip_lib().hipModuleUnload(module) != 0:
            errors.append("hipModuleUnload")
    if errors:
        raise RuntimeError(f"muse_moe_tail_gather: {what}.close: {errors}")


def _bind(cpu_group, device) -> torch.device:
    device = torch.device(device)
    _require(device.type == "cuda" and device.index is not None, f"device {device}")
    _require(
        dist.get_world_size(group=cpu_group) == NR,
        "TP4 only (cpu_group must have 4 ranks)",
    )
    return device


class SentinelInbox:
    """A peer-mapped inbox of ``nbytes`` per rank, filled with the BF16 -0.0 sentinel, for a producer kernel that
    pushes BF16 rows with the protocol of this module (the data is its own flag; the reader restores the
    sentinel of a slot before it is reused).

    Construction and ``close()`` are collective over the 4-rank ``cpu_group``: a failure on any rank is raised
    on every rank after the partial setup is released. Iterating gives the 4 device addresses, indexed by rank
    (this rank's own allocation at its index). Call ``close()`` on every rank after the last kernel that uses
    the addresses has finished; the addresses are invalid afterwards.
    """

    def __init__(self, cpu_group, device: torch.device, nbytes: int):
        self.device = _bind(cpu_group, device)
        _require(
            nbytes > 0 and nbytes % 16 == 0,
            f"nbytes {nbytes} must be a positive multiple of 16",
        )
        self._cpu_group = cpu_group
        self._closed = True
        _check_device(self.device, cpu_group)
        with torch.cuda.device(self.device):
            self._module, _, self._inbox = _setup(
                cpu_group, self.device, (), None, nbytes
            )
        self.nbytes = nbytes
        self._closed = False

    def __iter__(self):
        _require(not self._closed, "inbox is closed")
        return iter(self._inbox.addresses)

    def __len__(self):
        return NR

    def __getitem__(self, rank: int) -> int:
        _require(not self._closed, "inbox is closed")
        return self._inbox.addresses[rank]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self._cpu_group, self.device, self._module, self._inbox, "SentinelInbox")


def sentinel_inbox(cpu_group, device: torch.device, nbytes: int) -> SentinelInbox:
    """``SentinelInbox(cpu_group, device, nbytes)``."""
    return SentinelInbox(cpu_group, device, nbytes)


class MuseMoETailGather:
    """Column-slab all-gather of an [M, 8192] BF16 output for one call site on one rank.

    Calling contract:
        * Construction and ``close()`` are collective over the 4-rank ``cpu_group`` and must be issued in the
          same order on every rank; a failure on any rank (device check, build, IPC setup, or arguments that
          differ across ranks) is raised on every rank after the partial setup is released.
        * The instance is bound to ``device``: calls launch there, on that device's current stream, whatever
          device is current. Calls on one instance must be ordered on the GPU (one stream, or synchronized
          streams), and all ranks must issue the same calls in the same order: the per-row ring advances one
          slot per call. Use one instance per call site.
        * The per-call checks (shape, dtype, device, layout) see only values that are identical on every rank,
          so a bad call fails on all ranks before any launch.
        * The kernel waits for the peers' slabs with a 600 s bound (NCCL's default timeout); on a timeout it
          records {0x100 + peer, row, call} in ``err`` and traps, and the launch fails. As with an NCCL
          collective, a rank that fails after the checks (out of memory for the output, a launch error) leaves
          the peers waiting until that bound.
        * Every launch needs ``rows x blocks_per_row`` co-resident blocks per GPU (the blocks wait on the peers'
          blocks): construction requires ``max_rows x blocks_per_row`` <= CUs.

    Args:
        cpu_group: gloo group of the 4 TP ranks (setup and close only).
        device: this rank's device (gfx950).
        bounds: the column split of the 8192 output columns, 5 ints from 0 to 8192, multiples of 8, strictly
            increasing; rank r owns columns [bounds[r], bounds[r + 1]). Identical on every rank.
        max_rows: largest M of a call.
        split_k: number of FP32 partials per slab element (1, 2, 4 or 8).
        blocks_per_row: thread blocks per output row (1, 2 or 4).
        extra_flags: extra hipcc flags (diagnostics macros of the kernel source: ``-DFAIL_TRAP=0`` records a
            timeout without trapping, ``-DSPIN_TICKS=<n>`` sets the wait bound in 100 MHz ticks).
    """

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        bounds,
        max_rows: int = 64,
        split_k: int = 4,
        blocks_per_row: int = 4,
        extra_flags: tuple = (),
    ):
        self.device = _bind(cpu_group, device)
        self._cpu_group = cpu_group
        self._closed = True  # until every resource exists
        bounds = tuple(int(b) for b in bounds)
        _require(
            len(bounds) == NR + 1 and bounds[0] == 0 and bounds[-1] == OUT_COLS,
            f"bounds {bounds} must be {NR + 1} ints from 0 to {OUT_COLS}",
        )
        _require(
            all(b % 8 == 0 for b in bounds)
            and all(a < b for a, b in itertools.pairwise(bounds)),
            f"bounds {bounds} must be strictly increasing multiples of 8",
        )
        _require(split_k in SPLIT_K, f"split_k {split_k} not in {SPLIT_K}")
        _require(
            blocks_per_row in BLOCKS_PER_ROW,
            f"blocks_per_row {blocks_per_row} not in {BLOCKS_PER_ROW}",
        )
        _require(max_rows >= 1, f"max_rows {max_rows} must be positive")
        self.rank = dist.get_rank(group=cpu_group)
        self.bounds = bounds
        self.max_rows, self.split_k, self.nb = (
            int(max_rows),
            int(split_k),
            int(blocks_per_row),
        )
        # the slab of every rank is read as [split_k, M, slab_width] with the widest slab's row stride
        self.slab_width = max(b - a for a, b in itertools.pairwise(bounds))
        _same_on_all_ranks(
            (bounds, self.max_rows, self.split_k, self.nb),
            "(bounds, max_rows, split_k, blocks_per_row)",
            cpu_group,
        )
        _check_device(self.device, cpu_group, min_cus=self.max_rows * self.nb)
        flags = (f"-DSK={self.split_k}", f"-DNB={self.nb}", *extra_flags)
        nbytes = _SLOTS * NR * self.max_rows * _ROW_BYTES
        with torch.cuda.device(self.device):
            self._module, fns, self._inbox = _setup(
                cpu_group, self.device, flags, "muse_tail_gather_tp4", nbytes
            )
            self._fn = fns[1]
            self._peers = (_P * NR)(*self._inbox.addresses)
            self._bounds_dev = torch.tensor(
                bounds, dtype=torch.int32, device=self.device
            )
            self.row_state = torch.zeros(
                self.max_rows * self.nb, dtype=torch.int32, device=self.device
            )
            # first failure recorded by the kernel: {code, row, call}, code 0x100 + the peer that did not arrive
            self.err = torch.zeros(4, dtype=torch.int32, device=self.device)
        self._closed = False

    def close(self) -> None:
        """Release the IPC mappings, the inbox and the code object (collective; after the last call)."""
        if self._closed:
            return
        self._closed = True
        _close(
            self._cpu_group, self.device, self._module, self._inbox, "MuseMoETailGather"
        )

    def __call__(self, part: torch.Tensor) -> torch.Tensor:
        """Gather the slabs.

        Args:
            part: fp32 [split_k, M, slab_width] split-K partials of this rank's slab: column j of the slab is
                output column ``bounds[rank] + j`` (columns past the slab's own width are not read);
                ``slab_width`` is the widest slab, 0 < M <= max_rows.

        Returns:
            bf16 [M, 8192]: every rank's slab, each summed over the splits in order and rounded once (-0.0 is
            written as +0.0).
        """
        _require(not self._closed, "instance is closed")
        _require(part.dim() == 3, f"part must be 3-D, got shape {tuple(part.shape)}")
        sk, m, sw = part.shape
        _require(0 < m <= self.max_rows, f"rows {m} not in 1..{self.max_rows}")
        _require(
            (sk, sw) == (self.split_k, self.slab_width),
            f"part shape {tuple(part.shape)}, expected ({self.split_k}, M, {self.slab_width})",
        )
        _require(
            part.dtype == torch.float32, f"part dtype {part.dtype}, expected float32"
        )
        _require(
            part.device == self.device,
            f"part on {part.device}, instance on {self.device}",
        )
        _require(part.is_contiguous(), "part must be contiguous")
        with torch.cuda.device(self.device):
            out = torch.empty((m, OUT_COLS), dtype=torch.bfloat16, device=self.device)
            args = _TArgs(
                part.data_ptr(), out.data_ptr(), self._bounds_dev.data_ptr(), self._peers,
                self.row_state.data_ptr(), self.err.data_ptr(), self.rank, m, sw, self.max_rows,
            )  # fmt: skip
            _launch(
                self._fn,
                m * self.nb,
                args,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        return out
