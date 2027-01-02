from _results import assert_ranks_ok


def test_two_rank_cpu_allreduce(run_two_ranks):
    results = run_two_ranks("_worker_allreduce.py", timeout=120)
    assert_ranks_ok(results)
    assert [out.strip().splitlines()[-1] for _, out in results] == ["rank 0 ok", "rank 1 ok"]


def test_invalid_calls_fail_promptly_and_abort_the_group(run_two_ranks):
    results = run_two_ranks("_worker_errors.py", timeout=60)
    assert_ranks_ok(results)
