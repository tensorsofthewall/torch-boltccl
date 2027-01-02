# Framework compatibility (PyTorch)

What torch-boltccl has been checked against, what that does and does not establish, and why a compiled wheel is tied to one PyTorch minor series. The status of each series lives in `torch_boltccl/_version.py` and `compatibility.json` (checked against each other by `tools/check_compatibility_manifest.py`).

## Status by PyTorch series

| Status | PyTorch | Evidence |
|---|---|---|
| **Validated** | 2.13.0 | extension built and the test suite run (Linux CUDA 13 and macOS) |
| **Source-compatible, build and test run pending** | 2.14, 2.16 | every extension source file passes `-fsyntax-only` against the headers of that release (table below). Nothing was linked or run |
| **PyPI wheel target** | 2.16 | the one binary the PyPI release carries (`torch>=2.16,<2.17`); it is published only once the 2.16 build has been built and tested |
| **GitHub release wheels** | 2.14 (for vLLM 0.36.0, which requires `torch==2.14.0`), 2.13 | version `0.4.0+torch2.14`, `0.4.0+torch2.13` |
| **Best effort** | any other series (2.15, 2.17, ...) | not examined; untested is not incompatible. A source build may work or fail at compile time |
| **Known incompatible** | none identified by series; a binary on a series other than the one it was built for | refused at import before the extension is loaded (`setup.py` records the build's torch in `torch_boltccl/_built_with.py`, which is checked first; an installation without that file is checked right after loading) |

Validated means built and tested. The two source-compatible rows move to validated only after their build and test run; no such run is claimed here.

## Stable ABI

The question: can the extension be built once against PyTorch's stable C++/C ABI and then run on several minor series? Not in this release, because the interfaces it needs are not in the stable interface.

What the extension uses (`grep -rh '#include <' csrc`): `torch/csrc/distributed/c10d/{Work,Types,Store,Backend,ProcessGroup}.hpp` (it subclasses `c10d::Backend` and `c10d::Work`, and fills `c10d::*Options` structs), `ATen/ATen.h` and `torch/extension.h` (the C++ `at::Tensor` API), `torch/library.h` and `ATen/core/dispatch/Dispatcher.h` (out-of-tree kernel registration for MPS), `ATen/detail/MPSHooksInterface.h` and `c10/cuda/CUDAStream.h`.

What the stable interface contains. `torch/csrc/stable/` of 2.13.0, 2.14.0 and 2.16.0 (headers read directly):

| Release | Headers in `torch/csrc/stable/` | Mentions of c10d, ProcessGroup or `distributed` |
|---|---|---|
| 2.13.0 | accelerator, device, generator, library, macros, ops, stableivalue_conversions, tensor, version (+ `_inl`/`_struct` parts, `c/shim.h`) | 0 |
| 2.14.0 | the same, plus `pyobject.h` | 0 |
| 2.16.0 | the same, plus `cpublas.h`, `cpu.h`, `dispatcher.h`, `inference_mode.h`, `symint.h` | 0 |

The C shim (`c/shim.h`, the `aoti_torch_*` functions) has no c10d entry point either. The stable interface covers tensors, devices, generators and operator registration; it has no process-group, backend, work, store or options type, and a c10d backend cannot be registered without them. **Conclusion: a stable-ABI port is not possible for this release, and none was attempted.** A port would first need c10d in the stable interface upstream.

**Consequence.** The extension is built against the user's installed PyTorch and is bound to that minor series. The built-with-series check at import stays (`torch_boltccl/__init__.py`). The binary difference between series is real and visible in the headers (2.13.0 against 2.14.0):

- `c10d::Backend` gained virtual functions in the middle of its declaration order (`clone`, `addEphemeralTimeout`, `supportsReconfigure`, `get_reconfigure_handle`, `reconfigure`, `supportsWindow`, `new_window`, `registerAbortHook`, `unregisterAbortHook`, `all_gather_single`, `gather_single`, `gather_into_tensor`, `reduce_scatter_single`, `all_to_all_single`, `getBoundDeviceId`, ...). A subclass compiled against 2.13.0 has a different vtable layout from the one 2.14.0 expects.
- In 2.16.0 every collective options struct in `c10d/Types.hpp` gained a `config` member, and `DistributedBackendOptions` gained `process_group`, `split_from` and `enable_reconfigure`. Struct layouts therefore differ.

The changes are additive at source level (new virtuals with defaults, feature macros `C10D_BACKEND_HAS_HOOKS`, `C10D_BACKEND_HAS_RECONFIGURE`, `C10D_BACKEND_HAS_WINDOW`, new fields). That is why the sources compile across the series, and also why the compiled binary does not carry over. Hence: one wheel per series, named by a local version, and a source build against the installed PyTorch for every other series.

## Source compatibility: per-file results

Method: `g++ -fsyntax-only -std=c++20` on every `csrc/*.cpp`, with the include path of the extension build, against the extracted headers of each release: 2.13.0 from the Linux CUDA wheel, 2.14.0 and 2.16.0 from the macOS arm64 wheels. The language level is C++20 because PyTorch's `BuildExtension` passes `-std=c++20` (2.13 as well) and the 2.14 and 2.16 headers refuse C++17 (`#error C++20 or later compatible compiler is required`). Each file is checked as built without CUDA and MPS, and the three files that differ with MPS (`bindings.cpp`, `tensor_adapter.cpp`, `c10d_mps_dispatch.cpp`) again with `TORCH_BOLTCCL_WITH_MPS`.

| File (without MPS / with MPS where they differ) | 2.13.0 | 2.14.0 | 2.16.0 |
|---|---|---|---|
| `bindings.cpp` | ok / ok | ok / ok | ok / ok |
| `bootstrap.cpp` | ok | ok | ok |
| `completion_worker.cpp` | ok | ok | ok |
| `process_group_boltccl.cpp` | ok | ok | ok |
| `tensor_adapter.cpp` | ok / ok | ok / ok | ok / ok |
| `trace.cpp` | ok | ok | ok |
| `work_boltccl.cpp` | ok | ok | ok |
| `c10d_mps_dispatch.cpp (empty without MPS)` | ok / ok | ok / ok | ok / ok (shim: `config` argument and schema text) |

`ok` = `-fsyntax-only` exited 0 (compiler warnings were suppressed with `-w`). No file failed on any series. The one shim is needed for correctness, not for compilation: the 2.13 kernel signatures would compile against 2.16 but would not match its registered schemas, and the registration would be refused at import.

A first pass at C++17 on 2.13.0 also passed; the same pass on 2.14.0 failed at once with the C++20 `#error` above, which is why the table is C++20 throughout.

What this does not cover: the CUDA paths (`TORCH_BOLTCCL_WITH_CUDA`: `c10/cuda/CUDAStream.h`, the CUDA code in `process_group_boltccl.cpp` and `tensor_adapter.cpp`) cannot be checked against the 2.14 and 2.16 headers because the macOS wheels ship no CUDA headers, and the Objective-C++ file `mps_tensor_adapter.mm` needs Apple's compiler. Neither was checked for 2.14 and 2.16. A syntax check also says nothing about link errors, behaviour, or the changed semantics below. It is evidence of source compatibility, not validation.

The only source shim is `csrc/torch_compat.hpp`. Only the MPS dispatch needed it (next section); every other file compiled unchanged on all three series.

## MPS dispatch

PyTorch registers no c10d kernels for the MPS dispatch key (`Ops.cpp` has no MPS registration; in v2.13.0, v2.14.0 and v2.16.0), so `csrc/c10d_mps_dispatch.cpp` registers the eight supported operators (the seven of the earlier releases and `_allgather_base_`, behind `all_gather_into_tensor`) out of tree, after comparing each operator's schema with the expected text. The schema text was previously the 2.13.0 text and any other minor series was refused outright. It is now taken from the source of each release (blob hashes of the three `Ops.cpp` files were verified against the GitHub API):

| Series | Schema of `send`, `recv_`, `barrier` | Schema of `broadcast_`, `allreduce_`, `allgather_`, `gather_` |
|---|---|---|
| 2.13.0 | baseline | baseline |
| 2.14.0 | identical to 2.13.0 | identical to 2.13.0 |
| 2.16.0 | identical | each ends with `, Dict(str, Any)? config=None` |

For 2.16 the four kernels take and forward the optional `config` argument (`torch_compat.hpp`: `TORCH_BOLTCCL_C10D_COLLECTIVE_CONFIG`). The schema comparison is kept as the negative control. A series that is not in the table (`kVerifiedSeries`), including 2.15, is refused by `register_mps_dispatch()` with a message naming the series: the import still succeeds with a warning, MPS tensors are not served (`supported_devices()` drops `mps`, `info()["mps_unavailable_reason"]` says why) and CPU and CUDA are not affected.

Limits: the table says which schemas were read from source. **MPS has only been run on 2.13**; it is not claimed to work on 2.14 or 2.16. In 2.14 and later PyTorch's own CPU and CUDA c10d kernels fire `ProcessGroup` pre and post hooks; the MPS kernels do not (they never did, because 2.13 has no hooks). That matters only to code that registers such hooks.

## How wheels are distributed

CUDA runtime of the PyTorch builds (from PyPI metadata and the PyTorch index, read 2027-01-02): torch 2.13.0 and 2.14.0 on Linux use CUDA 13.0 (`+cu130`); torch 2.16.0 on PyPI depends on CUDA 13.2 packages (`cuda-toolkit==13.2.2`) and the PyTorch index offers it as `+cu132`, with no `cu130` build. The release build (`tools/ci/linux_wheel.sh`) installs the CUDA toolkit that matches the series it builds against: 13.0 for 2.13 and 2.14 (unchanged from the validated builds), 13.2 for 2.16, and it refuses a series with no defined toolkit. The Linux wheel is linked against the CUDA 13 runtime library (`libcudart.so.13`). A 2.16 wheel built this way has not been built or run yet.

- **PyPI: one binary target, PyTorch 2.16.** The wheel requires `torch>=2.16,<2.17`. PyPI cannot choose between two wheels for the same version by the PyTorch already installed, so publishing several ABI-incompatible wheels under one version would leave the choice to chance. `tools/check_pypi_release.py` refuses to publish while the target series is not validated, and refuses a wheel whose torch requirement is not exactly the target series.
- **GitHub release assets for other series.** `release-artifacts` takes a `torch_version` input; a build against a series other than the PyPI target is stamped `0.4.0+torchX.Y` (PEP 440 local version). GitHub normalises release-asset names, so each series' wheels are attached as one ZIP per platform with a neutral name (`torch-boltccl-0.4.0-torch2.14-linux-x86_64-wheels.zip`, `...-macos-arm64-wheels.zip`) that keeps the wheel names inside; the loose wheels are not attached and the ZIPs are never uploaded to PyPI. PyPI rejects local versions and pip never prefers them from an index, so they cannot be picked by accident; a user downloads the ZIP, verifies it against `SHA256SUMS`, unzips it and installs the wheel with `--no-deps`. Today the manifest lists `2.14` and `2.13`.
- **Source build against the installed PyTorch.** `BOLTCCL_ROOT=<installed BoltCCL prefix> pip install --no-build-isolation --no-deps .` from a checkout compiles against whatever torch is installed and leaves it unchanged ([installing](../getting-started/install.md#build-from-source)). `setup.py` derives the wheel's version and its `torch>=X.Y,<X.(Y+1)` requirement from that torch, prints whether the series is validated, source-compatible or untested, and refuses a series listed as known incompatible. It needs a BoltCCL prefix with C ABI 2 (`BOLTCCL_ROOT`); `BOLTCCL_NATIVE_ROOT` (a prefix built with the native Verbs transport) is optional and adds the native core.

## Troubleshooting

`ImportError: torch-boltccl was compiled against torch X but torch Y is installed`: the binary and the PyTorch are different minor series. Install the wheel for your series (`0.4.0+torchY` on the GitHub release) or rebuild against the installed torch with the command above; do not set `TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH=1` except to investigate, because the vtable and struct layouts differ between series and a load can crash.
