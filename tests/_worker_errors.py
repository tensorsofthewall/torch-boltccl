"""One rank: every invalid call must raise promptly (no hang). Operations the backend does not implement are refused by every rank alike and leave the
group usable; a collective refused on this rank's own arguments aborts the group, so no peer can pair its copy of the call with a later one."""
import time
from datetime import timedelta

import torch
import torch.distributed as dist

import torch_boltccl  # noqa: F401

dist.init_process_group("boltccl", timeout=timedelta(seconds=60))
rank = dist.get_rank()
pg = dist.distributed_c10d._get_default_group()


def expect(exc, match, fn):
    t0 = time.monotonic()
    try:
        fn()
    except exc as e:
        assert match in str(e), f"wrong message: {e}"
    else:
        raise AssertionError(f"no error for {match!r}")
    assert time.monotonic() - t0 < 5, "error was not prompt"


f = lambda: torch.ones(8)  # noqa: E731
expect(NotImplementedError, "unsupported operation: reduce is not implemented", lambda: dist.reduce(f(), dst=0))
expect(NotImplementedError, "unsupported operation: reduce_scatter_tensor is not implemented", lambda: dist.reduce_scatter_tensor(torch.ones(8), torch.ones(16)))
x = torch.full((16,), float(rank + 1))
dist.all_reduce(x)  # nothing was refused rank-locally: the group is usable
assert torch.equal(x, torch.full((16,), 3.0)), x
from _sync import store_barrier  # noqa: E402

store_barrier("before-rejection")  # no rank may still be inside that all_reduce when a peer aborts the group
# float16/bfloat16/int8/uint8 are reducible since low-precision datatype; dtypes with no reduction arithmetic still fail promptly and name the
# supported set.
expect(NotImplementedError, "has no reduction", lambda: dist.all_reduce(torch.ones(8, dtype=torch.int16)))
expect(NotImplementedError, "has no reduction", lambda: dist.all_reduce(torch.ones(8, dtype=torch.bool)))
if hasattr(torch, "float8_e4m3fn"):
    expect(NotImplementedError, "has no reduction", lambda: dist.all_reduce(torch.zeros(8, dtype=torch.uint8).view(torch.float8_e4m3fn)))
# only SUM is mapped; the message names the dtype and the op
expect(NotImplementedError, "supported ops: SUM", lambda: dist.all_reduce(f(), op=dist.ReduceOp.MAX))
expect(NotImplementedError, "dtype=float32 op=MAX", lambda: dist.all_reduce(f(), op=dist.ReduceOp.MAX))
expect(NotImplementedError, "dtype=float16 op=PRODUCT", lambda: dist.all_reduce(torch.ones(8, dtype=torch.float16), op=dist.ReduceOp.PRODUCT))
expect(NotImplementedError, "supported ops: SUM", lambda: dist.all_reduce(f(), op=dist.ReduceOp.AVG))
expect(ValueError, "contiguous", lambda: dist.all_reduce(torch.ones(16)[::2]))
expect(ValueError, "contiguous", lambda: dist.all_reduce(torch.ones(4, 4).t()))
expect(ValueError, "exactly one tensor", lambda: pg.allreduce([f(), f()]))
expect(Exception, "", lambda: dist.all_reduce(torch.ones(4).to_sparse()))
# meta tensors never reach the backend: c10d dispatches them to a no-op meta kernel.

# every refusal above was made on this rank's own arguments: the group is aborted, and a later collective fails promptly on every rank
t0 = time.monotonic()
try:
    dist.all_reduce(torch.full((16,), float(rank + 1)))
except RuntimeError as e:
    assert "abort" in str(e) or "failed state" in str(e), e
else:
    raise AssertionError("a collective after a rejected collective must fail: the group is aborted")
assert time.monotonic() - t0 < 5, "failure was not prompt"

dist.destroy_process_group()
print(f"rank {rank} ok")
