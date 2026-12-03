# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Correctness and performance of aiter.ops.muse_moe_tail_gather (Muse Spark MoE unpool tail, TP4, gfx950).

Every rank holds random FP32 split-K partials of its own column slab. The gathered BF16 output must equal, bit for
bit, each rank's slab summed over the splits in order and rounded once to BF16 (-0.0 written as +0.0). A CUDA
graph is replayed with alternating inputs to check the per-row ring across calls. Latency comes from run_perftest
with 8 rotating copies of the partials. Bad arguments must be rejected on every rank before any launch.

    python op_tests/multigpu_tests/test_muse_moe_tail_gather.py
    python op_tests/multigpu_tests/test_muse_moe_tail_gather.py -c 4x4 -m 16 64
"""

import argparse
import itertools
import os

import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

NR, COLS = 4, 8192
SUPPORTED_GFX = ["gfx950"]
ROTATE = 8  # rotating input copies for run_perftest; the same count on every rank
MAX_ROWS = 64
# Muse Spark verify rows (8 x requests) plus 1 and 24 (not multiples of the 8-row group)
ROWS = (1, 8, 16, 24, 32, 48, 64)
BOUNDS = {
    "even": (0, 2048, 4096, 6144, 8192),
    "uneven": (0, 1536, 4096, 5632, 8192),
}
# (split_k, blocks_per_row); serving uses 4x4
CONFIGS = {"4x4": (4, 4), "4x1": (4, 1), "1x2": (1, 2), "8x4": (8, 4)}


def _expected(part, bounds, rank):
    acc = part[0].clone()
    for s in range(1, part.shape[0]):
        acc += part[s]
    width = bounds[rank + 1] - bounds[rank]
    slab = acc[:, :width].to(torch.bfloat16)
    bits = slab.view(torch.int16)
    slab = torch.where(bits == -32768, torch.zeros_like(bits), bits).view(
        torch.bfloat16
    )
    slabs = [None] * NR
    dist.all_gather_object(slabs, slab.cpu())
    return torch.cat(slabs, dim=1).to(part.device)


def _inputs(sk, m, sw, salt, rank, dev):
    g = torch.Generator(device=dev).manual_seed(1234 + 97 * salt + 13 * m + rank)
    part = torch.randn(sk, m, sw, device=dev, generator=g)
    part[:, :, :8] = 0.0  # exact zeros (and -0.0 below) must arrive as +0.0
    part[:, :, :4] = -0.0  # sums to -0.0
    return part.contiguous()


def _same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@benchmark()
def test_muse_moe_tail_gather(bounds, config, m, op=None, rank=0, dev=None):
    b = BOUNDS[bounds]
    ins = [_inputs(op.split_k, m, op.slab_width, salt, rank, dev) for salt in (0, 1)]
    refs = [_expected(p, b, rank) for p in ins]
    ok = True
    for p, r in zip(ins, refs):
        # Serving runs the ranks in step; start every direct call together (the kernel traps after a 600 s wait).
        torch.cuda.synchronize()
        dist.barrier()
        ok &= _same_bits(op(p), r)
    torch.cuda.synchronize()
    dist.barrier()

    # graph replay with alternating inputs: the per-row ring must not return a previous call's data
    static = ins[0].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = op(static)
    for i in range(16):
        static.copy_(ins[i % 2])
        graph.replay()
        torch.cuda.synchronize()
        ok &= _same_bits(gout, refs[i % 2])
    del graph

    torch.cuda.synchronize()
    dist.barrier()
    _, us = run_perftest(op, ins[0], num_rotate_args=ROTATE)
    stat = torch.tensor([us, 0.0 if ok else 1.0], device=dev)
    dist.all_reduce(stat, op=dist.ReduceOp.MAX)
    us, bad = stat.tolist()
    # read: every rank's partials of its slab; written: the full output, and 3 copies of the own slab to peers
    width = b[rank + 1] - b[rank]
    nbytes = op.split_k * m * width * 4 + m * COLS * 2 + 3 * m * width * 2
    return {
        "gfx": get_gfx_runtime(),
        "us": us,
        "TB/s": nbytes / us / 1e6,
        "bit-exact": int(bad == 0.0),
        "pass": int(bad == 0.0),
    }


def _rejects(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def _check_construction_guards(cpu, dev, rank):
    """Bad construction arguments are refused on every rank before any collective resource exists."""
    from aiter.ops.muse_moe_tail_gather import MuseMoETailGather

    even = BOUNDS["even"]
    bad = {
        "bounds not ending at 8192": {"bounds": (0, 2048, 4096, 6144, 8000)},
        "bounds not multiples of 8": {"bounds": (0, 2044, 4096, 6144, 8192)},
        "bounds not increasing": {"bounds": (0, 4096, 4096, 6144, 8192)},
        "split_k": {"bounds": even, "split_k": 3},
        "blocks_per_row": {"bounds": even, "blocks_per_row": 8},
        "max_rows": {"bounds": even, "max_rows": 0},
        # only rank 0 differs: the arguments are compared across ranks, so every rank must refuse
        "bounds differ on rank 0": {"bounds": BOUNDS["uneven"] if rank == 0 else even},
    }
    missed = [
        n
        for n, kw in bad.items()
        if not _rejects(lambda kw=kw: MuseMoETailGather(cpu, dev, **kw))
    ]
    assert (
        not missed
    ), f"muse_moe_tail_gather accepted bad construction arguments: {missed}"


def _check_call_guards(op, dev):
    """Bad call arguments are refused on the host, before the launch (no rank reaches the kernel)."""
    other = torch.device("cuda", (dev.index + 1) % torch.cuda.device_count())
    good = torch.zeros(op.split_k, 8, op.slab_width, device=dev)
    bad = {
        "rows 0": torch.zeros(op.split_k, 0, op.slab_width, device=dev),
        "rows above max_rows": torch.zeros(
            op.split_k, op.max_rows + 1, op.slab_width, device=dev
        ),
        "split_k": torch.zeros(op.split_k + 1, 8, op.slab_width, device=dev),
        "slab width": torch.zeros(op.split_k, 8, op.slab_width - 8, device=dev),
        "dtype": good.to(torch.bfloat16),
        "device": good.to(other),
        "strided": torch.zeros(op.split_k, 8, 2 * op.slab_width, device=dev)[..., ::2],
        "2-D": good[0],
    }
    missed = [n for n, p in bad.items() if not _rejects(lambda p=p: op(p))]
    assert not missed, f"muse_moe_tail_gather accepted bad input: {missed}"
    # a call made while another device is current must run on the instance's device, with the same result
    part = torch.randn(op.split_k, 8, op.slab_width, device=dev)
    torch.cuda.synchronize()
    dist.barrier()
    ref = op(part)
    torch.cuda.synchronize()
    dist.barrier()
    with torch.cuda.device(other):
        got = op(part)
    torch.cuda.synchronize(dev)
    assert _same_bits(
        ref, got
    ), "muse_moe_tail_gather: result differs when another device is current"


def _check_sentinel_inbox(cpu, dev):
    """The producer-side inbox maps the 4 ranks' buffers and releases them collectively."""
    from aiter.ops.muse_moe_tail_gather import SentinelInbox

    assert _rejects(
        lambda: SentinelInbox(cpu, dev, 100)
    ), "nbytes not a multiple of 16 accepted"
    inbox = SentinelInbox(cpu, dev, 1 << 20)
    addrs = list(inbox)
    assert len(addrs) == NR and all(addrs) and len(set(addrs)) == NR, addrs
    inbox.close()
    assert _rejects(lambda: list(inbox)), "a closed inbox still hands out addresses"


def _check_peer_timeout(cpu, dev, rank):
    """A peer that never calls makes the others' wait time out and record {0x100 + peer, row, call}
    (record-only build with a 2 s bound; the default build traps after 600 s)."""
    from aiter.ops.muse_moe_tail_gather import MuseMoETailGather

    diag = ("-DFAIL_TRAP=0", "-DSPIN_TICKS=200000000ull")
    op = MuseMoETailGather(
        cpu,
        dev,
        BOUNDS["even"],
        max_rows=8,
        split_k=4,
        blocks_per_row=1,
        extra_flags=diag,
    )
    absent = NR - 1
    torch.cuda.synchronize()
    dist.barrier()
    if rank != absent:
        op(torch.randn(4, 8, op.slab_width, device=dev))
    torch.cuda.synchronize()
    err = op.err.tolist()
    dist.barrier()
    op.close()
    expected = [0, 0, 0, 0] if rank == absent else [0x100 + absent, 0, 0, 0]
    assert (
        err[0] == expected[0] and err[2] == 0
    ), f"rank {rank}: err {err}, expected code {expected[0]:#x}"


def _worker(rank, port, cases, results):
    from aiter.ops.muse_moe_tail_gather import MuseMoETailGather

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=NR,
        device_id=dev,
    )
    cpu = dist.new_group(backend="gloo")
    _check_construction_guards(cpu, dev, rank)
    _check_sentinel_inbox(cpu, dev)
    _check_peer_timeout(cpu, dev, rank)
    built, rows = {}, []
    for bounds, config, m in cases:
        if (bounds, config) not in built:
            sk, nb = CONFIGS[config]
            op = MuseMoETailGather(
                cpu,
                dev,
                BOUNDS[bounds],
                max_rows=MAX_ROWS,
                split_k=sk,
                blocks_per_row=nb,
            )
            if not built:
                _check_call_guards(op, dev)
            built[(bounds, config)] = op
        row = test_muse_moe_tail_gather(
            bounds, config, m, op=built[(bounds, config)], rank=rank, dev=dev
        )
        for k in ("op", "rank", "dev"):
            row.pop(k, None)
        rows.append(row)
    for op in built.values():
        op.close()
    if rank == 0:
        results.extend(rows)
    dist.barrier()
    dist.destroy_process_group()


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX or torch.cuda.device_count() < NR:
        aiter.logger.warning(
            "muse_moe_tail_gather needs %d %s GPUs; skipping on %s",
            NR,
            SUPPORTED_GFX,
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument("-b", "--bounds", nargs="*", default=sorted(BOUNDS), choices=sorted(BOUNDS),
                        help="column split of the 8192 output columns over the 4 ranks")  # fmt: skip
    parser.add_argument("-c", "--config", nargs="*", default=list(CONFIGS), choices=list(CONFIGS),
                        help="split_k x blocks_per_row (serving: 4x4)")  # fmt: skip
    parser.add_argument("-m", "--rows", type=int, nargs="*", default=list(ROWS),
                        help=f"rows per call, 1..{MAX_ROWS}")  # fmt: skip
    args = parser.parse_args()
    assert all(1 <= m <= MAX_ROWS for m in args.rows)
    cases = list(itertools.product(args.bounds, args.config, args.rows))
    port = 29500 + os.getpid() % 1000
    with mp.Manager() as mgr:
        results = mgr.list()
        mp.spawn(_worker, args=(port, cases, results), nprocs=NR, join=True)
        rows = list(results)
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "muse_moe_tail_gather summary (markdown):\n%s", df.to_markdown(index=False)
    )
    failed = df[df["pass"] == 0]
    assert (
        len(rows) == len(cases) and failed.empty
    ), f"muse_moe_tail_gather failed:\n{failed}"


if __name__ == "__main__":
    main()
