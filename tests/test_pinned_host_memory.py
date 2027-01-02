"""Page-locked CPU tensors are host memory to BoltCCL: collectives and point-to-point work on them for two and three ranks (the CUDA provider's pointer check
refuses page-locked memory only when it is presented as device memory)."""
import pytest
import torch
from _results import assert_ranks_ok

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory needs CUDA")


@pytest.mark.parametrize("world", [2, 3])
def test_pinned_cpu_tensors(run_ranks, world):
    assert_ranks_ok(run_ranks("_worker_pinned.py", world, timeout=120, extra_env={"OMP_NUM_THREADS": "2"}))
