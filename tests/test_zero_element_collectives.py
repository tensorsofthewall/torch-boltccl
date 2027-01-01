"""Zero-element collectives: valid when every rank agrees (any group size), a count disagreement fails every rank where libtbccl can see it (three ranks
and more). In a group of two, libtbccl carries no descriptor, so a disagreement of any size (zero against eight, or eight against sixteen) is not detected:
the call completes or hangs and a later collective can pair with its leftovers. That is a core limit (docs/concepts/collectives.md), not an adapter one."""
import pytest


@pytest.mark.parametrize("op", ["allreduce", "broadcast", "allgather"])
@pytest.mark.parametrize("world", [2, 3, 4])
def test_all_ranks_zero_elements_is_valid(run_ranks, op, world):
    for rank, (rc, out) in enumerate(run_ranks("_worker_zero.py", world, timeout=90, extra_env={"OP": op, "MODE": "all"})):
        assert rc == 0, f"rank {rank}: {out}"


@pytest.mark.parametrize("op", ["allreduce", "broadcast", "allgather"])
@pytest.mark.parametrize("world,empty", [(3, 0), (3, 2), (4, 1)])
def test_zero_elements_on_one_rank_fails_every_rank(run_ranks, op, world, empty):
    for rank, (rc, out) in enumerate(run_ranks("_worker_zero.py", world, timeout=120, extra_env={"OP": op, "MODE": "one", "EMPTY": str(empty)})):
        assert rc == 0, f"rank {rank}: {out}"
