"""One rank of a collective that exactly one rank refuses on its own arguments (a non-contiguous tensor) while every other rank submits it validly.
Without the adapter aborting the group, the other ranks' copies of the call would wait for, and then pair with, the refusing rank's NEXT collective
(wrong operation, wrong buffers: silent corruption or a hang). With it, the call fails on every rank, the refusing rank keeps its own reason, and every
later submission fails promptly. OP=allreduce|broadcast|allgather|gather (gather: two ranks, root 0; the root refuses an output list of the wrong size, a non-root a non-contiguous input), REFUSER=<rank>."""
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

import torch_boltccl  # noqa: F401

op, refuser = os.environ["OP"], int(os.environ["REFUSER"])
dist.init_process_group("boltccl", timeout=timedelta(seconds=60))
rank, world = dist.get_rank(), dist.get_world_size()

# healthy before the refusal, so the failure below is the refusal's doing
x = torch.full((64,), float(rank + 1))
dist.all_reduce(x)
assert torch.equal(x, torch.full((64,), float(world * (world + 1) // 2)))
from _sync import store_barrier  # noqa: E402

store_barrier("before-refusal")


def call(bad):
    t = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    t = t.t() if bad else t.flatten()  # a transposed view is not contiguous
    if op == "allreduce":
        return dist.all_reduce(t, async_op=True)
    if op == "broadcast":
        return dist.broadcast(t, src=0, async_op=True)
    if op == "gather":
        if rank == 0:
            outs = [torch.zeros(32), torch.zeros(31 if bad else 32)]  # the root's list must match its input
            return dist.gather(t, gather_list=outs, dst=0, async_op=True)
        return dist.gather(t, dst=0, async_op=True)
    outs = [torch.zeros(32) for _ in range(world)]
    return dist.all_gather(outs, t, async_op=True)


t0 = time.monotonic()
if rank == refuser:
    try:
        call(True)
    except ValueError as e:
        assert "contiguous" in str(e) or "must match" in str(e), e  # this rank keeps its own reason
    else:
        raise AssertionError("the refusing rank was not refused")
else:
    work = call(False)
    # A broadcast root, or the sender of a gather whose root refused, has finished its part once its payload is on the wire, which needs nobody's
    # cooperation, so for it completion is not an error; the abort then reaches it as a pending or a later operation. Every other rank's part needs
    # the refusing rank, so it must fail.
    root_done_alone = (op == "broadcast" and rank == 0) or (op == "gather" and rank == 1)
    try:
        work.wait()
    except RuntimeError as e:
        assert "abort" in str(e) or "failed state" in str(e) or "peer" in str(e), e
    else:
        assert root_done_alone, "the peer's collective completed although a rank refused it"
assert time.monotonic() - t0 < 20, "the failure was not prompt"

# nothing may pair with the refused call: the next submission fails on every rank, including the refuser, and does not hang
for _ in range(2):
    t1 = time.monotonic()
    try:
        dist.all_reduce(torch.ones(8))
    except RuntimeError as e:
        assert "abort" in str(e) or "failed state" in str(e) or "peer" in str(e), e
    else:
        raise AssertionError("a collective after a refused collective completed")
    assert time.monotonic() - t1 < 10

dist.destroy_process_group()
print(f"rank {rank} ok")
sys.exit(0)
