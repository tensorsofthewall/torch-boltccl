import pytest
import torch

import torch_boltccl
from _results import assert_ranks_ok

HAS_CUDA = torch.cuda.is_available() and torch_boltccl.compiled_features()["cuda"]
LAYOUTS = [
    "",
    pytest.param("0", marks=pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")),
    pytest.param("1", marks=pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")),
    pytest.param("0,1", marks=pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")),
]


def run(run_two_ranks, mode, cuda_ranks=""):
    results = run_two_ranks(
        "_worker_collectives.py", timeout=180, extra_env={"TEST_MODE": mode, "CUDA_RANKS": cuda_ranks}
    )
    assert_ranks_ok(results)
    assert [out.strip().splitlines()[-1] for _, out in results] == ["rank 0 ok", "rank 1 ok"]


@pytest.mark.parametrize("cuda_ranks", LAYOUTS)
@pytest.mark.parametrize("mode", ["broadcast", "all_gather", "all_gather_into_tensor", "mixed_order"])
def test_collectives(run_two_ranks, mode, cuda_ranks):
    run(run_two_ranks, mode, cuda_ranks)


@pytest.mark.parametrize("case", ["numel", "dtype", "noncontig_output", "noncontig_input"])
def test_all_gather_into_tensor_invalid_input(run_two_ranks, case):
    run(run_two_ranks, f"into_tensor_bad_{case}")


@pytest.mark.parametrize("cuda_ranks", LAYOUTS[1:2])
def test_all_gather_into_tensor_invalid_input_cuda(run_two_ranks, cuda_ranks):
    run(run_two_ranks, "into_tensor_bad_dtype", cuda_ranks)


def test_argument_errors(run_two_ranks):
    run(run_two_ranks, "errors")
