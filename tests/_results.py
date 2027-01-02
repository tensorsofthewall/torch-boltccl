"""Shared assertion for the multi-rank tests: every rank process must have exited 0 (and, optionally, printed its ``rank N ok`` line last)."""
import os


def assert_ranks_ok(results, final_line=False):
    """``results`` is the list of ``(returncode, output)`` pairs the ``run_two_ranks`` / ``run_ranks`` fixtures return, in rank order."""
    for rank, (rc, out) in enumerate(results):
        if final_line and os.environ.get("TORCH_BOLTCCL_TEST_ECHO"):
            print(f"--- rank {rank} rc={rc}\n{out}")
        assert rc == 0, f"rank {rank}:\n{out}"
        if final_line:
            assert out.strip().splitlines()[-1] == f"rank {rank} ok", out
