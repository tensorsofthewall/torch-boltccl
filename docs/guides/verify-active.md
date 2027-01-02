# How do I know BoltCCL is being used?

A silent fallback to another backend would invalidate a benchmark or a debugging session. Use this page when the backend does not seem to be active (`"boltccl"` is unknown, or you are not sure which backend a job used), and to confirm that your process group runs on BoltCCL.

## 1. The backend name

```python
import torch.distributed as dist
dist.init_process_group("boltccl")
print(dist.get_backend())          # boltccl
```

If you pass another backend (`"gloo"`, `"nccl"`) or a device-to-backend map, `get_backend()` reports it. Requesting `"boltccl"` explicitly is the only way to get BoltCCL; torch-boltccl never replaces another backend.

## 2. The installation

```sh
python -m torch_boltccl.info          # registered True, backend boltccl, the BoltCCL versions
```

or, in Python, `torch_boltccl.info()` returns the same fields as a dict (`registered`, `libboltccl`, `c_abi`, `wire_protocol`, `devices`, ...). `registered False` or an `ImportError` on `import torch_boltccl` means the backend is not available in that process.

## 3. Evidence that operations went through BoltCCL

Set `TORCH_BOLTCCL_TRACE=1` and read the in-memory timeline after some collectives:

```python
import torch_boltccl
events = torch_boltccl.trace_events()
print(events[0])
# {'seq': 0, 'op': 'allreduce', 'bytes': 4, 'device': 'cpu', ..., 'complete_ns': ..., 'error': False}
```

One record per collective: sequence number, operation, bytes, device and the entry, submit, BoltCCL-return, completion and wait timestamps of this process. Records appearing for your operations prove they ran through the BoltCCL process group. Timestamps are from this process's monotonic clock; never compare them across machines. `torch_boltccl.trace_events()` returns an empty list when tracing is off.

## 4. Errors name the backend

Failures raised by the backend start with `torch-boltccl:` (for example `torch-boltccl: unsupported operation: reduce is not implemented by the boltccl backend`). An operation that the backend does not support is rejected with that message; it does not fall back to another backend.

## For benchmarking

Record the output of `python -m torch_boltccl.info` on every host together with your results, and keep `TORCH_BOLTCCL_FORCE_SYNC_ALLREDUCE` unset (it is a diagnostic baseline, never a production mode).
