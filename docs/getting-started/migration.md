# Migrating from torch-tbccl

**torch-tbccl was renamed torch-boltccl** with release 0.4.0 (BoltCCL was formerly TBCCL). The Python package you import (`torch_tbccl`), the c10d backend name (`"tbccl"`) and every environment variable are unchanged, so your code does not change. Only the distribution name changed, and that is what pip tracks.

## Why the order matters

Both distributions install the same package directory, `torch_tbccl/`. pip does not know that they overlap: installing one over the other leaves a mixture, and uninstalling `torch-tbccl` afterwards deletes files that now belong to `torch-boltccl`. **Uninstall the old distribution first, then install the new one.** There is no transitional `torch-tbccl` release that pulls in the new name, because that would run the same clash automatically.

## Procedure

```sh
python -m pip uninstall torch-tbccl
# install the torch-boltccl wheel for your platform, exactly as the installation page describes
```

Then check it:

```sh
python -m torch_tbccl.info
```

`torch_tbccl` should print `0.4.0` and `libtbccl` should print `0.8.0`.

## What happens if both are installed

`import torch_tbccl` stops with an error that names both distributions and the two commands above, whichever order they were installed in. Nothing is imported from the mixed directory. Repair: `python -m pip uninstall torch-tbccl torch-boltccl`, then install the `torch-boltccl` wheel again. If you uninstalled only the old distribution after installing the new one over it, files of the new one were removed with it and `import torch_tbccl` may succeed as an empty package: the same repair applies.

## What else changed in 0.4.0

- The wheels bundle BoltCCL 0.8.0 (0.3.x bundled 0.7.1; the C ABI 1 and the wire protocol 4 are unchanged; BoltCCL itself was checked for TCP interoperability between 0.7.1 and 0.8.0 on loopback, but a mixed pair of adapter releases was not tested: upgrade both hosts together).
- Linux and (when the wheel was built on a Mac) macOS wheels carry a second, native-capable core next to the TCP-only one; see [native transport](../guides/native-transport.md). On a host without the RDMA library or without an activated Thunderbolt-RDMA driver, behaviour is that of 0.3.x: TCP.
- Gather refusals and zero-element collectives are handled as described in the changelog (these changes were made after 0.3.1).
