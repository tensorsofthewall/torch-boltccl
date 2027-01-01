"""Rank synchronisation through the c10d store, for the point in a worker where one rank is about to abort the group on purpose: a collective that has
completed on one rank can still be in flight on its peer, and an abort fails it there. Every rank reaches the store barrier first, so none is left
mid-collective when another aborts."""
import torch.distributed as dist


def store_barrier(tag):
    store = dist.distributed_c10d._get_default_store()
    world = dist.get_world_size()
    key = f"sync/{tag}"
    store.add(key, 1)
    while int(store.add(key, 0)) < world:
        pass
