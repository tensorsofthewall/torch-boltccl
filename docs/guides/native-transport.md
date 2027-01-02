# Native transport (experimental)

Torch-BoltCCL uses TCP everywhere unless the **experimental native RDMA transport** of BoltCCL 0.9.0 can run on both hosts. That transport needs the separately installed Thunderbolt-RDMA driver, deliberately installed **and activated** on both hosts (installing the driver never activates it), and a direct Thunderbolt cable. It is validated on one hardware pair with open issues; read the [BoltCCL native guide](https://boltccl.tensorsofthewall.com/en/latest/guides/native-verbs.html) and the [0.9.0 validation page](https://boltccl.tensorsofthewall.com/en/latest/validation/0.9.0.html) first.

## What the wheel contains

| Module | Linked against | Needs at load time |
|---|---|---|
| `torch_boltccl._C` | BoltCCL 0.9.0 without the native transport | nothing beyond PyTorch and the C++ runtime |
| `torch_boltccl._C_native` | BoltCCL 0.9.0 with the native Verbs transport | `libibverbs.so.1` (Linux) or `/usr/lib/librdma.dylib` (macOS) |

## Which one is used

1. `TORCH_BOLTCCL_CORE=tcp` selects the TCP-only module; `TORCH_BOLTCCL_CORE=native` requires the native one and fails at import if it or its library is missing.
2. Otherwise the native module is used when it is in the wheel **and** the system RDMA library can be loaded, and the TCP-only module in every other case. So a host without rdma-core (or a Mac without `librdma`) imports and runs exactly as the TCP-only wheel does.
3. If the native module was selected, a failure to import it is an error. It is never replaced silently.

`python -m torch_boltccl.info` prints `core` (`native` or `tcp`), `core_module` and why.

Selecting the native module does not by itself use native transport. BoltCCL's default profile uses it per communicator only when a `tbrdma*` device is published on the host, both ranks are able to, and the world has exactly two ranks; otherwise the communicator uses TCP, silently on hosts without an activated device. `BOLTCCL_TRANSPORT=tcp` forces TCP for every communicator.

## Scope

The native transport of BoltCCL 0.9.0 is experimental. It was exercised on one hardware pair (a Linux CUDA host with a Mac, default process group of a two-rank job) through the library and through source builds of this adapter; the 0.4.0 wheels themselves have not been run on hardware, and TCP is the validated path. Not validated: several process groups (`new_group`) over the native link at once, more than two ranks (these use TCP), other hardware. While the driver is activated, `thunderbolt0` carries no TCP: use another network for the rendezvous and for TCP fallback, or deactivate the driver.
