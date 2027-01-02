# Architecture

```
PyTorch (torch.distributed, c10d)
   |
torch-boltccl            adapter only
   |
installed libboltccl     transport, collectives, device providers
```

Dependencies flow one way: libboltccl never depends on PyTorch. torch-boltccl is an adapter and nothing more; no communication algorithm, TCP code, chunk scheduling, CUDA staging or local reduction lives here. If one seems necessary, the missing generic API belongs in BoltCCL ({doc}`../adr/0001-adapter-only`).

## What is translated

| PyTorch | BoltCCL |
|---|---|
| `c10d::Store` | the endpoint exchange that builds `boltccl::CommunicatorOptions` ({doc}`rendezvous`) |
| rank and world size | `boltccl::Communicator` |
| `at::Tensor` | `boltccl::BufferView` |
| torch dtype | `boltccl::DataType` |
| c10d `ReduceOp` | `boltccl::ReduceOp` |
| current CUDA stream | `boltccl::ExecutionContext` |
| `boltccl::Work` | `c10d::Work` |

## Build rule

The extension links only against an **installed** BoltCCL (`BOLTCCL_ROOT`): the installed headers and static libraries. It never includes BoltCCL source-tree paths or compiles BoltCCL sources, and it is never patched around: a generic BoltCCL defect is fixed in BoltCCL.

## Collectives and the DDP path

DDP needs `allgather`, `broadcast` and `allreduce`; all three share one ordered executor in libboltccl, so cross-collective ordering is the issue order on each rank. The adapter's `Work` and `Future` layer (`WorkBOLTCCL` plus one completion worker per group) is identical for all operations and retains tensors until the BoltCCL operation completes. Broadcast and all_gather are byte-generic: only layout and device are validated.

## Diagnostics

`TORCH_BOLTCCL_TRACE=1` records, per collective and in memory, the sequence, operation, bytes, device and the entry, submit, BoltCCL-return, completion and wait timestamps of this process (its monotonic clock; never compare across machines); read them with `torch_boltccl.trace_events()`. `TORCH_BOLTCCL_FORCE_SYNC_ALLREDUCE=1` makes all_reduce wait for completion before returning and is a diagnostic baseline only.

## Not provided

Reductions other than `SUM`, `reduce`, `scatter`, `reduce_scatter`, `all_gather_into_tensor`, `all_to_all`, FSDP, and recovery after an abort. See the [supported operations](../reference/supported-operations.md).

## Where this sits

The runtime below this adapter is described in BoltCCL's [architecture](https://boltccl.tensorsofthewall.com/en/latest/concepts/architecture.html) and [transports](https://boltccl.tensorsofthewall.com/en/latest/concepts/transports.html) pages: this adapter adds no transport, algorithm or protocol of its own.
