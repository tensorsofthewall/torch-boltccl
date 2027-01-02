"""One rank: collectives and point-to-point on page-locked (pinned) CPU tensors. They are ordinary host memory to BoltCCL (MemoryKind::Host), so the CUDA
provider's pointer check, which refuses page-locked memory presented as device memory, must not be involved. Every payload is compared."""
import sys
from datetime import timedelta

import torch
import torch.distributed as dist

import torch_boltccl  # noqa: F401

dist.init_process_group("boltccl", timeout=timedelta(seconds=60))
rank, world = dist.get_rank(), dist.get_world_size()


def pinned(t):
    p = t.pin_memory()
    assert p.is_pinned()
    return p


x = pinned(torch.full((1 << 16,), float(rank + 1)))
dist.all_reduce(x)
assert torch.equal(x, torch.full((1 << 16,), float(world * (world + 1) // 2)))

b = pinned(torch.full((4096,), 7.0) if rank == 0 else torch.zeros(4096))
dist.broadcast(b, src=0)
assert torch.equal(b, torch.full((4096,), 7.0))

outs = [pinned(torch.zeros(64)) for _ in range(world)]
dist.all_gather(outs, pinned(torch.full((64,), float(rank))))
assert all(torch.equal(outs[r], torch.full((64,), float(r))) for r in range(world))

if world == 2:
    if rank == 0:
        dist.send(pinned(torch.arange(1000, dtype=torch.float32)), dst=1)
    else:
        r = pinned(torch.zeros(1000))
        dist.recv(r, src=0)
        assert torch.equal(r, torch.arange(1000, dtype=torch.float32))

dist.barrier()
dist.destroy_process_group()
print(f"rank {rank} ok")
sys.exit(0)
