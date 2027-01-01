"""A collective refused by one rank on its own arguments aborts the group on every rank (libtbccl's contract for a rejected collective, kept by this adapter
for refusals it makes itself), for two, three and four ranks, whichever rank refuses."""
import pytest


@pytest.mark.parametrize("op", ["allreduce", "broadcast", "allgather"])
@pytest.mark.parametrize("world,refuser", [(2, 0), (2, 1), (3, 0), (3, 1), (4, 2)])
def test_rank_local_refusal_fails_every_rank(run_ranks, op, world, refuser):
    results = run_ranks("_worker_reject.py", world, timeout=120, extra_env={"OP": op, "REFUSER": str(refuser), "OMP_NUM_THREADS": "2"})
    for rank, (rc, out) in enumerate(results):
        assert rc == 0, f"rank {rank}: {out}"


@pytest.mark.parametrize("refuser", [0, 1])
def test_gather_refusal_fails_both_ranks(run_ranks, refuser):
    """gather is two ranks only (its other group sizes are refused by every rank alike, which aborts nothing). A refusal on either rank fails the other."""
    results = run_ranks("_worker_reject.py", 2, timeout=120, extra_env={"OP": "gather", "REFUSER": str(refuser), "OMP_NUM_THREADS": "2"})
    for rank, (rc, out) in enumerate(results):
        assert rc == 0, f"rank {rank}: {out}"
