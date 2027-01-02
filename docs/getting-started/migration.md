# Migrating from torch-tbccl

**torch-tbccl was renamed torch-boltccl**, and the rename is complete: the distribution, the Python import package and the `torch.distributed` backend name now use the BoltCCL names, with no aliases.

| Was | Is |
|---|---|
| distribution `torch-tbccl` | `torch-boltccl` |
| `import torch_tbccl` | `import torch_boltccl` |
| `init_process_group(backend="tbccl")` | `init_process_group(backend="boltccl")` |
| `TBCCL_*` environment variables | `BOLTCCL_*` |

Uninstall the old distribution before installing the new one (`python -m pip uninstall torch-tbccl`). Old environment variables are **refused**, not translated and not ignored: importing the package (and creating a BoltCCL communicator) fails with a message naming the `BOLTCCL_*` replacement, because a silently ignored `TBCCL_TRANSPORT=tcp` could let a host with RDMA activated select native. Unset the old variable or set the new one. The core's table of renamed identifiers is [Formerly TBCCL](https://boltccl.tensorsofthewall.com/en/latest/project/formerly-tbccl.html).
