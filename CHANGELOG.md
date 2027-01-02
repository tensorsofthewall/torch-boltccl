# Changelog

All notable user-facing changes are recorded here. The format follows Keep a Changelog, and the project follows Semantic Versioning once it has releases. 0.2.0 is the first release; it is experimental.

## 0.4.0

**Renamed: torch-tbccl is now torch-boltccl (Torch-BoltCCL), and BoltCCL was formerly TBCCL.** The distribution is `torch-boltccl`, the Python package is `torch_boltccl`, the c10d backend is `"boltccl"` and every variable is `BOLTCCL_*` / `TORCH_BOLTCCL_*`. There are no aliases: a variable of the old names (`TBCCL_*`, `TORCH_TBCCL_*`) is **refused** at import, not ignored (an ignored `TBCCL_TRANSPORT=tcp` could let a host with RDMA active select native). The wheels bundle BoltCCL 0.9.0 (C ABI 2; wire protocol 4 unchanged). Uninstall `torch-tbccl` before installing `torch-boltccl`. See `docs/getting-started/migration.md`.

### Added

- PyPI preparation (nothing is published): the wheel's long description uses absolute URLs of the tagged release, the project metadata has OS classifiers and the canonical documentation URL, and the manual `publish-pypi` workflow can upload the verified release wheels through Trusted Publishing (see `RELEASE.md`). There is no source distribution. `torch_boltccl` keeps its ownership of the `"boltccl"` backend name across `importlib.reload`.
- **The wheel carries the experimental native RDMA transport of BoltCCL next to the TCP-only core**: two compiled modules, `torch_boltccl._C` (no RDMA dependency) and `torch_boltccl._C_native` (linked against a BoltCCL built with the native Verbs transport; `libibverbs.so.1` on Linux, `librdma.dylib` on macOS). `torch_boltccl/_loader.py` imports the native module only where the system RDMA library loads, and the TCP-only module everywhere else, so hosts without rdma-core behave exactly as before. A failing native import is an error, never a silent fallback. `TORCH_BOLTCCL_CORE=tcp|native` overrides the choice; `python -m torch_tbccl.info` reports `core`, `core_module` and `core_selection`. Whether a communicator then runs natively is BoltCCL's decision (a published Thunderbolt-RDMA device, two ranks, both ranks able to); see `docs/guides/native-transport.md`.
- `tools/package_inspect.py` checks the two-module layout: the TCP-only module must not depend on an RDMA library, the native one must, and no RDMA library may be vendored.
- `setup.py` refuses to build the two cores against prefixes that differ in anything but the native transport (BoltCCL version, C ABI, wire protocol, CUDA support); `tests/test_core_consistency.py` covers it with synthetic prefixes.

### Fixed

- **`all_gather_into_tensor` (and with it `all_gather_object` on PyTorch 2.16) is supported.** PyTorch 2.16 implements `all_gather_object` with `all_gather_into_tensor`, which the backend used to reject, so `all_gather_object` failed there with `NotImplementedError` although it was documented as supported (2.13 and 2.14 implement it with `all_gather`). The operation now runs through the same code as `all_gather` on views of the output tensor (no copy, no new transport path) on CPU, CUDA and MPS; invalid arguments are refused like those of `all_gather`. The MPS shim registers an eighth operator, `_allgather_base_`.

### Changed

- The wheels bundle BoltCCL 0.9.0 (C ABI 2, wire protocol 4 unchanged; 0.3.x bundled 0.7.1). The minimum BoltCCL for a source build is 0.9.0. The release workflow builds against the `v0.9.0` tag by default.
- **PyTorch compatibility policy.** The compiled extension includes torch's c10d and ATen C++ headers, which have no stable ABI, so a binary is bound to one torch minor series and `import torch_boltccl` still refuses another series with a rebuild hint (now listing the validated series). What changed is how series are treated: `TESTED_TORCH_SERIES` (validated: 2.13) is separate from `SOURCE_COMPATIBLE_TORCH_SERIES` (2.14 and 2.16: the sources compile against their headers; a build and test run is pending), the PyPI wheel targets PyTorch 2.16 (`torch>=2.16,<2.17`), and wheels for other series carry a local version (`0.4.0+torch2.14`) and are GitHub release assets inside neutrally named ZIP archives (release-asset names are normalised, so the loose wheels are not attached). `setup.py` writes the version and the torch requirement from the torch it builds against, so a source build against the installed torch never asks pip to replace it. `pyproject.toml` no longer states a static torch requirement. No stable-ABI port: the LibTorch stable headers of 2.13, 2.14 and 2.16 contain no c10d interface. Details and evidence: `docs/reference/framework-compatibility.md`.
- The MPS dispatch shim knows the c10d schemas of 2.13, 2.14 and 2.16 (read from each release's `Ops.cpp`) and for any other series warns at import and leaves only MPS unserved (CPU and CUDA are unaffected; `supported_devices()` drops `mps`). MPS has only been run on 2.13. A mismatched binary is now refused before it is loaded (the build records its torch in `torch_boltccl/_built_with.py`).
- The headers of PyTorch 2.14 and later refuse C++17 (`#error C++20 or later compatible compiler is required`). PyTorch's `BuildExtension` already passes `-std=c++20` (2.13 as well), so a source build needs a C++20-capable compiler and nothing else changes.

### Changed (carried from the development line)

- A collective (`all_reduce`, `broadcast`, `all_gather`) that this rank refuses on its own arguments (a tensor that cannot be mapped, such as a
  non-contiguous one or a dtype without a reduction; an operation outside the supported set; a root out of range) now **aborts the process group on every
  rank**, then raises the same error as before on the refusing rank. The call never reaches BoltCCL, so without the abort the peers would pair their copy of
  it with this rank's next collective. Operations the backend does not implement at all (`reduce`, `scatter`, ...) and one-rank groups are refused alike by
  every rank and abort nothing. This keeps the contract of BoltCCL, which aborts the communicator when it rejects a collective at any group size
  (float16/bfloat16 at three or more ranks, for example, now fails the group where it used to leave it usable). Point-to-point refusals are unchanged.
  The reason a peer receives is best effort; the failure itself is not. Code that caught such an error and went on must recreate the process group.
- `gather` (two ranks) joins the refusal rule: a rank that refuses its own `gather` arguments (an output list that does not match the input, a root out of
  range, a tensor that cannot be mapped) now aborts the group instead of leaving the peer's half of the gather waiting. A group that is not two ranks is
  still refused alike by every rank and aborts nothing.
- A collective with **zero elements** is handed to BoltCCL like any other, except in a one-rank group. It used to be completed locally, which hid a count
  disagreement (one rank passing zero elements while its peers pass some). From three ranks up BoltCCL now judges it and fails every rank with
  `protocol_mismatch`. **With two ranks BoltCCL carries no descriptor and cannot see any count disagreement** (zero against eight, or eight against sixteen):
  the call may complete on both ranks, or hang, and the leftover bytes can corrupt the next collective (a broadcast root with eight elements against an empty
  peer was observed to hand the next `all_reduce` a wrong result without an error). Pass the same element count on every rank.

### Fixed

- Building against a BoltCCL prefix with the native Verbs transport: the extension now links what the static libraries need, as
  the prefix's `boltccl.pc` exports it (`Libs.private`: `libibverbs` on Linux, `librdma` on macOS). Such a build previously
  succeeded and then failed to import with an undefined symbol. TCP-only prefixes are linked as before. A native-enabled
  build needs that library present to import.

## 0.3.1

Security-maintenance patch release. There is no change to the adapter source (`csrc/`, `torch_tbccl/`), the supported PyTorch 2.13.x line, the TBCCL C ABI (1) or the wire protocol (4); the version string is the only source difference. It is experimental.

This is **not** a fix for a vulnerability in torch-tbccl or in 0.3.0. In October 2026 the emSign root affected by the eMudhra intermediate-key compromise was removed from the CA bundles of Python tooling (certifi 2026.10.19, pip 26.2.2, uv 0.13.4). None of the published 0.3.0 wheels contains a CA bundle or TLS code (all of them were searched). What this release changes is the environment the wheels are built in and the TBCCL they bundle: they are rebuilt in a patched manylinux image, with pip 26.2.2 and uv 0.13.5 and with the revoked root blocked in the build container's system bundle, against TBCCL 0.7.1. The 0.3.0 wheels stay as published and are not unsafe to use.

### Installation

- Two CI-built wheels per platform set, named `torch_tbccl-0.3.1-...`, attached to the GitHub release with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. They are not published on PyPI or TestPyPI. The wheels statically link TBCCL 0.7.1.

### Security

- The documentation build pins certifi 2026.10.19; the release and documentation jobs install pip 26.2.2 from its hash-pinned wheel before their first pip use; the manylinux_2_28 image moves to a digest with pip 26.2.2, certifi 2026.10.19 and uv 0.13.4 (compilers unchanged) and the clean-install test image to Python 3.13.17; `tools/check_trust_dependencies.py` rejects affected pins and TLS-verification bypasses.
- Use pip 26.2.2 or later, uv 0.13.4 or later and certifi 2026.10.19 or later in the environments where you install the adapter; upgrading the `certifi` package does not patch an older pip. See `SECURITY.md`.

## 0.3.0

The first minor release after 0.2, promoted from release candidate 0.3.0rc1 with no code change. There is no change to the backend source (`csrc/`, `torch_tbccl/`), the `ProcessGroup` behaviour, PyTorch support (2.13.x, CPython 3.13), the TBCCL C ABI (1) or the wire protocol (4).

### Installation

- Two CI-built wheels, named `torch_tbccl-0.3.0-...`, attached to the GitHub release with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. They are not published on PyPI or TestPyPI.
- The wheels are built against TBCCL 0.7.0 and statically link it. A 0.2.x wheel keeps the TBCCL it was built with; to use the changes below, install a 0.3.x wheel.

### Changed

- **Two-rank `all_gather` is faster by default.** The bundled TBCCL 0.7.0 runs both directions of a two-rank AllGather at once. The adapter needs no setting. Measured on a direct Thunderbolt 4 link between a Linux/NVIDIA host and an Apple-silicon Mac, completed latency fell by roughly 25% to 66% in the sampled sizes.

### Added

- **Opt-in AllReduce pipeline for DDP.** `TBCCL_ALLREDUCE_PIPELINE_BYTES=131072` on both ranks, set before `init_process_group`, pipelines two-rank all-reduce in chunks. In a DistributedDataParallel step with 25 MB buckets over Thunderbolt 4 the step time fell by roughly a third to a half; with the setting unset the step time matched the published 0.2.1 wheel within about 1%. The setting is not negotiated, so set it on both ranks; see the DDP guide for when not to enable it.
- Documentation of the setting in the DDP guide and the configuration reference.

### Compatibility

- PyTorch 2.13.x, CPython 3.13, TBCCL C ABI 1, wire protocol 4, TBCCL 0.6.0 or newer as a build-time minimum. Platforms unchanged.

### Known limitations

- The measurements above come from one Linux CUDA / Apple Metal machine pair. PCIe AER reporting was unavailable on the Linux host, so no statement about AER errors is made.

## 0.2.1

Patch release. It adds the public PyTorch benchmark provider and its documentation. There is no change to the backend, the `ProcessGroup` behaviour, PyTorch support (2.13.x, CPython 3.13), the TBCCL C ABI (1) or the wire protocol (4), and nothing in this release is a performance improvement. The wheels are built against TBCCL 0.6.1 (a patch release of 0.6.0 without runtime change); the minimum TBCCL package stays 0.6.0.

### Installation

- The same two CI-built wheels as 0.2.0, named `torch_tbccl-0.2.1-...`, attached to the GitHub release with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation.
- The benchmark provider is **not** in the wheel. It is the `benchmarks/provider` directory of the source of this release (the source archive of the tag `v0.2.1`); the shared runner from the `tbccl` repository runs it with your PyTorch environment's interpreter.

### Added

- A benchmark provider (provider protocol 1) for the shared `tbccl` benchmark suite: point-to-point, collectives, asynchronous workloads and `DistributedDataParallel` steps over the `tbccl` backend, with `describe` and `validate` steps and a standalone entry point.
- Benchmark documentation: the workloads, how they are timed, the measured reference results with their hardware, software and limits, and a quickstart.

### Compatibility

- PyTorch 2.13.x, CPython 3.13, TBCCL C ABI 1, wire protocol 4, TBCCL 0.6.0 or newer. Platforms unchanged.

### Known limitations

- The reference benchmark results were measured with a development build of 0.2.0 on one Linux CUDA / Apple Metal machine pair and are labelled as such.

## 0.2.0

First release. Promoted from release candidate 0.2.0rc1 with no change to the backend; it is built against TBCCL 0.6.0 (C ABI 1, wire protocol 4). The MPS peer-failure test was made robust to the failure surfacing at submission or at wait (test only).

### Installation

- CI-built wheels (Linux x86-64 manylinux_2_28 for the CUDA-13 PyTorch; macOS arm64 14.0+) attached to the GitHub release (not published on PyPI or TestPyPI), with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. The wheel links TBCCL 0.6.0 statically.

### Added

- A `torch.distributed` backend named `"tbccl"` over an installed TBCCL runtime: `send`/`recv`, `broadcast`, `all_gather`, `barrier` and `SUM` `all_reduce` on CPU, CUDA and (macOS) MPS tensors, at world sizes 1 to 4.
- Real `DistributedDataParallel` training at world sizes 2 to 4.
- Heterogeneous groups, such as CUDA on Linux with MPS on a Mac.
- MPS support registers the needed c10d kernels out of tree.

### Changed

- Point-to-point and collective calls may be in flight together on one process group (requires TBCCL wire protocol 4).

### Fixed

- None.

### Compatibility

- PyTorch 2.13.x, CPython 3.13, TBCCL C ABI 1 and wire protocol 4.
- Linux x86-64 (CPU, CUDA 13) and macOS arm64 (CPU, MPS).
- The compiled extension is tied to the PyTorch minor series it was built with.

### Known limitations

- Operations outside the documented list raise a clear error; it does not aim for NCCL feature parity.
- Float16 and BFloat16 `all_reduce` only at world size 2; `gather` at world size 2 only.
- No recovery after a failure: the communicator is aborted.
- Inherits TBCCL's security model: no authentication or encryption.

## 0.2.0rc1 (release candidate)

First release candidate of the first planned release, 0.2.0. Expect an rc2 if a blocker is found.

### Installation

- CI-built wheels (Linux x86-64 manylinux_2_28 for the CUDA-13 PyTorch; macOS arm64 14.0+) attached to the GitHub pre-release (not published on PyPI or TestPyPI), with an SPDX SBOM, `SHA256SUMS` and a build-provenance attestation. The wheel links TBCCL 0.6.0rc1 statically; no TBCCL install is needed. Requires CPython 3.13 and `torch>=2.13,<2.14`.

### Added

- A `torch.distributed` backend named `"tbccl"` over an installed TBCCL runtime: `send`/`recv`, `broadcast`, `all_gather`, `barrier` and `SUM` `all_reduce` on CPU, CUDA and (macOS) MPS tensors, at world sizes 1 to 4.
- Real `DistributedDataParallel` training at world sizes 2 to 4.
- Heterogeneous groups, such as CUDA on Linux with MPS on a Mac.
- MPS support registers the needed c10d kernels out of tree.

### Changed

- Point-to-point and collective calls may be in flight together on one process group (requires TBCCL wire protocol 4).

### Fixed

- None.

### Compatibility

- PyTorch 2.13.x, CPython 3.13, TBCCL C ABI 1 and wire protocol 4.
- Linux x86-64 (CPU, CUDA 13) and macOS arm64 (CPU, MPS).
- The compiled extension is tied to the PyTorch minor series it was built with.

### Known limitations

- Operations outside the documented list raise a clear error; it does not aim for NCCL feature parity.
- Float16 and BFloat16 `all_reduce` only at world size 2; `gather` at world size 2 only.
- No recovery after a failure: the communicator is aborted.
- Inherits TBCCL's security model: no authentication or encryption.
