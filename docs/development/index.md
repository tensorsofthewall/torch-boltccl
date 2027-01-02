# Development

This repository, **torch-boltccl**, is the PyTorch adapter. It maps `torch.distributed` onto an installed libboltccl and nothing more.

| Belongs here | Does not belong here |
|---|---|
| the c10d `ProcessGroup` / `Work` / `Future` mapping | communication algorithms, TCP code, chunk scheduling, CUDA staging, local reduction (these are BoltCCL) |
| `c10d::Store` to BoltCCL endpoint exchange | anything that requires another adapter (vllm-boltccl, exo-boltccl) |
| torch dtype, `ReduceOp` and CUDA-stream mapping | patches to PyTorch |
| the out-of-tree MPS dispatch registration | exposing BoltCCL classes as a second Python API |

Start with [contributing](contributing.md) and [where should this change go?](where-should-this-change-go.md) and the [code map](code-map.md). The rules for the code base are in `AGENTS.md`.

```{toctree}
:maxdepth: 1

contributing
where-should-this-change-go
code-map
testing
building-docs
release-process
documentation-versions
```
