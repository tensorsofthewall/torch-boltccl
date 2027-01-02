"""The selected backend is really ProcessGroupBOLTCCL: nothing may substitute gloo or nccl behind backend="boltccl"."""
import sys
from datetime import timedelta

import torch
import torch.distributed as dist

import torch_boltccl  # noqa: F401

spec = sys.argv[1] if len(sys.argv) > 1 else "boltccl"
dist.init_process_group(spec, timeout=timedelta(seconds=60))
rank = dist.get_rank()
assert dist.get_backend() in ("boltccl", "cpu:boltccl"), dist.get_backend()
pg = dist.distributed_c10d._get_default_group()
backend = pg._get_backend(torch.device("cpu"))
assert backend.name() == "boltccl", backend.name()
assert "gloo" not in str(type(backend)).lower() and "nccl" not in str(type(backend)).lower(), type(backend)
# an operation only the boltccl backend rejects proves which implementation answered: gloo and nccl implement reduce
try:
    dist.reduce(torch.ones(2), dst=0)
except NotImplementedError as e:
    assert "torch-boltccl: unsupported operation: reduce" in str(e), e
else:
    raise AssertionError("reduce succeeded: a different backend answered")
dist.destroy_process_group()
print(f"rank {rank} ok")
