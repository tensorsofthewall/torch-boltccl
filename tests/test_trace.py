import pytest
from _results import assert_ranks_ok


@pytest.mark.parametrize("trace", ["1", "0"])
def test_trace(run_two_ranks, trace):
    results = run_two_ranks("_worker_trace.py", extra_env={"TORCH_BOLTCCL_TRACE": trace})
    assert_ranks_ok(results)
    assert [out.strip().splitlines()[-1] for _, out in results] == ["rank 0 ok", "rank 1 ok"]
