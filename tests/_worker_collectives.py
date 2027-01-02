"""One rank: broadcast / all_gather through torch.distributed. CUDA_RANKS (default none) lists the
ranks whose tensors live on the GPU; the others use CPU."""
import os
from datetime import timedelta

import torch
import torch.distributed as dist

import torch_boltccl  # noqa: F401

mode = os.environ["TEST_MODE"]
cuda_ranks = {int(r) for r in os.environ.get("CUDA_RANKS", "").split(",") if r}
dist.init_process_group("boltccl", timeout=timedelta(seconds=60))
rank = dist.get_rank()
dev = torch.device("cuda", 0) if rank in cuda_ranks else torch.device("cpu")


def pattern(dtype, n, seed):
    base = (torch.arange(n, dtype=torch.int64) * 7 + seed) % 100
    return base.to(dtype)


def to_dev(t):
    return t.to(dev, copy=True)


if mode == "broadcast":
    for dtype in (torch.float32, torch.int64, torch.float16, torch.uint8, torch.bool):
        for root in (0, 1):
            for n in (1, 5, 1000, 262144 + 3):
                src = pattern(dtype, n, 11 + root)
                x = to_dev(src if rank == root else torch.ones(n, dtype=dtype))
                dist.broadcast(x, src=root)
                assert torch.equal(x.cpu(), src), (dtype, root, n)
    # async + Future
    src = pattern(torch.float32, 4096, 3)
    x = to_dev(src if rank == 1 else torch.zeros(4096))
    w = dist.broadcast(x, src=1, async_op=True)
    fut = w.get_future()
    w.wait()
    fut.wait()
    assert torch.equal(x.cpu(), src)
    z = torch.empty(0)
    dist.broadcast(z.to(dev), src=0)

elif mode == "all_gather":
    for dtype, n in ((torch.int64, 1), (torch.float32, 300000), (torch.uint8, 7), (torch.float64, 33)):
        mine = pattern(dtype, n, 5 + rank)
        outs = [torch.zeros(n, dtype=dtype, device=dev) for _ in range(2)]
        dist.all_gather(outs, to_dev(mine))
        assert torch.equal(outs[0].cpu(), pattern(dtype, n, 5)), (dtype, n)
        assert torch.equal(outs[1].cpu(), pattern(dtype, n, 6)), (dtype, n)
    # the DDP parameter-count shape: int64 [N_rank] -> [N0, N1]
    counts = torch.tensor([1000 + rank * 17], dtype=torch.int64, device=dev)
    gathered = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(2)]
    dist.all_gather(gathered, counts)
    assert [int(g.item()) for g in gathered] == [1000, 1017]
    # async
    outs = [torch.zeros(4096, device=dev) for _ in range(2)]
    w = dist.all_gather(outs, to_dev(pattern(torch.float32, 4096, rank)), async_op=True)
    w.wait()
    assert torch.equal(outs[1].cpu(), pattern(torch.float32, 4096, 1))

elif mode == "all_gather_into_tensor":
    # the contiguous form of all_gather: one flat or 2-D output of world_size blocks in rank order, every dtype family, several sizes
    for dtype, n in ((torch.int64, 1), (torch.float32, 300000), (torch.uint8, 7), (torch.float64, 33), (torch.bfloat16, 5), (torch.bool, 9)):
        mine = pattern(dtype, n, 5 + rank)
        out = torch.zeros(2 * n, dtype=dtype, device=dev)
        dist.all_gather_into_tensor(out, to_dev(mine))
        assert torch.equal(out.cpu(), torch.cat([pattern(dtype, n, 5), pattern(dtype, n, 6)])), (dtype, n)
    # a 2-D input gathers along dim 0 (the shape PyTorch's own check requires)
    mine2 = to_dev(pattern(torch.float32, 12, 20 + rank).reshape(3, 4))
    out2 = torch.zeros(6, 4, device=dev)
    dist.all_gather_into_tensor(out2, mine2)
    assert torch.equal(out2.cpu(), torch.cat([pattern(torch.float32, 12, 20).reshape(3, 4), pattern(torch.float32, 12, 21).reshape(3, 4)]))
    # the output may itself be a contiguous view of a larger buffer (a storage offset), and nothing outside it is written
    big = torch.full((4 * 64 + 16,), -1.0, device=dev)
    view = big[8 : 8 + 2 * 64]
    dist.all_gather_into_tensor(view, to_dev(pattern(torch.float32, 64, 40 + rank)))
    cpu = big.cpu()
    assert torch.equal(cpu[8:72], pattern(torch.float32, 64, 40)) and torch.equal(cpu[72:136], pattern(torch.float32, 64, 41))
    assert bool((cpu[:8] == -1).all()) and bool((cpu[136:] == -1).all())
    # asynchronous: a Work and a Future, result visible after wait; the input may be dropped right after the call (the Work keeps it alive)
    out3 = torch.zeros(2 * 4096, device=dev)
    w = dist.all_gather_into_tensor(out3, to_dev(pattern(torch.float32, 4096, rank)), async_op=True)
    fut = w.get_future()
    import gc

    gc.collect()
    w.wait()
    fut.wait()
    assert torch.equal(out3.cpu(), torch.cat([pattern(torch.float32, 4096, 0), pattern(torch.float32, 4096, 1)]))
    # the Work's result and the Future's value are the output tensor itself (not its per-rank blocks)
    res = w.result()
    assert len(res) == 1 and res[0].shape == out3.shape and res[0].data_ptr() == out3.data_ptr(), [tuple(r.shape) for r in res]
    val = fut.value()
    assert len(val) == 1 and val[0].data_ptr() == out3.data_ptr()
    # the list form keeps its list: one tensor per rank
    outl = [torch.zeros(64, device=dev) for _ in range(2)]
    wl = dist.all_gather(outl, to_dev(pattern(torch.float32, 64, rank)), async_op=True)
    wl.wait()
    assert len(wl.result()) == 2 and wl.result()[1].data_ptr() == outl[1].data_ptr()
    # two in flight at once complete in submission order
    o_a, o_b = torch.zeros(2 * 1000, device=dev), torch.zeros(2 * 1000, device=dev)
    wa = dist.all_gather_into_tensor(o_a, to_dev(pattern(torch.float32, 1000, rank)), async_op=True)
    wb = dist.all_gather_into_tensor(o_b, to_dev(pattern(torch.float32, 1000, 50 + rank)), async_op=True)
    wb.wait()
    wa.wait()
    assert torch.equal(o_a.cpu(), torch.cat([pattern(torch.float32, 1000, 0), pattern(torch.float32, 1000, 1)]))
    assert torch.equal(o_b.cpu(), torch.cat([pattern(torch.float32, 1000, 50), pattern(torch.float32, 1000, 51)]))
    # a producer that is still running on the current CUDA stream is ordered before the collective (no explicit synchronize here)
    # (every rank takes part, whatever its device, so the call is collective)
    a = torch.ones(1 << 22, device=dev)
    for _ in range(20):
        a = a * 1.0000001 + rank
    ref = [torch.ones(1 << 22) for _ in range(2)]
    for r in range(2):
        for _ in range(20):
            ref[r] = ref[r] * 1.0000001 + r
    out4 = torch.zeros(2 << 22, device=dev)
    dist.all_gather_into_tensor(out4, a)
    got = out4.cpu()
    for r in range(2):
        assert torch.allclose(got[(r << 22) : ((r + 1) << 22)], ref[r], rtol=1e-6), r
    # all_gather_object (PyTorch 2.16 implements it with all_gather_into_tensor)
    objs = [None, None]
    dist.all_gather_object(objs, {"rank": rank, "pad": "x" * (100 + 5000 * rank)})
    assert [o["rank"] for o in objs] == [0, 1] and len(objs[1]["pad"]) == 5100

elif mode.startswith("into_tensor_bad_"):
    # Each invalid call is refused on this rank's own arguments: a ValueError, the group is aborted (no peer pairs its copy with a later call), nothing is
    # sent, and the result tensors are untouched.
    from _sync import store_barrier

    store_barrier("before-rejection")
    case = mode[len("into_tensor_bad_") :]
    s = to_dev(torch.ones(4))
    if case == "numel":
        out, exc = torch.full((7,), 5.0, device=dev), ValueError
        call = lambda: dist._all_gather_base(out, s)  # noqa: E731  (PyTorch's own size check is bypassed on this path)
    elif case == "dtype":
        out, exc = torch.full((8,), 5, dtype=torch.int64, device=dev), ValueError
        call = lambda: dist.all_gather_into_tensor(out, s)  # noqa: E731
    elif case == "noncontig_output":
        out, exc = torch.full((4, 2), 5.0, device=dev).t(), ValueError
        call = lambda: dist.all_gather_into_tensor(out, s)  # noqa: E731
    elif case == "noncontig_input":
        out, exc = torch.full((8,), 5.0, device=dev), ValueError
        call = lambda: dist.all_gather_into_tensor(out, torch.ones(4, 2, device=dev).t()[0])  # noqa: E731
    else:
        raise SystemExit("unknown case " + case)
    before = out.clone()
    try:
        call()
    except (ValueError, RuntimeError) as e:
        assert isinstance(e, exc) or "contiguous" in str(e) or "invalid argument" in str(e), e
    else:
        raise AssertionError("an invalid all_gather_into_tensor must raise")
    assert torch.equal(out.cpu(), before.cpu()), "the output was modified by a refused call"
    try:
        dist.all_reduce(torch.ones(3))
    except RuntimeError as e:
        assert "abort" in str(e) or "failed state" in str(e), e
    else:
        raise AssertionError("a collective after a rejected collective must fail: the group is aborted")

elif mode == "mixed_order":
    # broadcast, all_gather and all_reduce interleaved, async, must stay in issue order on both ranks
    works, checks = [], []
    for k in range(6):
        a = to_dev(torch.full((50000,), float(rank + 1 + k)))
        works.append(dist.all_reduce(a, async_op=True))
        checks.append(lambda a=a, k=k: torch.equal(a.cpu(), torch.full((50000,), float(3 + 2 * k))))
        b = to_dev(torch.full((1000,), 5.0 + k) if rank == 0 else torch.zeros(1000))
        works.append(dist.broadcast(b, src=0, async_op=True))
        checks.append(lambda b=b, k=k: torch.equal(b.cpu(), torch.full((1000,), 5.0 + k)))
        outs = [torch.zeros(10, dtype=torch.int64, device=dev) for _ in range(2)]
        works.append(dist.all_gather(outs, to_dev(torch.full((10,), rank + k, dtype=torch.int64)), async_op=True))
        checks.append(lambda o=outs, k=k: torch.equal(o[0].cpu(), torch.full((10,), k)) and torch.equal(o[1].cpu(), torch.full((10,), 1 + k)))
    for w in works:
        w.wait()
    assert all(c() for c in checks)

elif mode == "errors":
    # Argument errors must be raised promptly on BOTH ranks consistently (no collective is issued).
    def raises(exc, f):
        try:
            f()
        except exc:
            return
        raise AssertionError(f"expected {exc}")

    x = torch.zeros(4)
    # Operations the backend does not implement are refused by every rank alike: nothing is sent and the group stays usable.
    raises((NotImplementedError, RuntimeError), lambda: dist.reduce(x, dst=0))
    raises((NotImplementedError, RuntimeError), lambda: dist.reduce_scatter_tensor(torch.zeros(2), torch.zeros(4)))
    y = torch.ones(3)
    dist.all_reduce(y)
    assert y.tolist() == [2.0, 2.0, 2.0]
    # A collective refused on this rank's own arguments aborts the group, so no peer pairs its copy of the call with a later one.
    from _sync import store_barrier

    store_barrier("before-rejection")  # no rank may still be inside the all_reduce above when a peer aborts
    raises(ValueError, lambda: dist.broadcast(torch.zeros(4, 2).t(), src=0))  # non-contiguous
    for call in (lambda: dist.all_gather([torch.zeros(3), torch.zeros(4)], torch.zeros(4)),  # numel mismatch
                 lambda: dist.all_gather([torch.zeros(4, dtype=torch.int64), torch.zeros(4)], torch.zeros(4))):  # dtype
        raises(ValueError, call)
    try:
        dist.all_reduce(torch.ones(3))
    except RuntimeError as e:
        assert "abort" in str(e) or "failed state" in str(e), e
    else:
        raise AssertionError("a collective after a rejected collective must fail: the group is aborted")

print(f"rank {rank} ok")
dist.destroy_process_group()
