<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="branding/lockups/torch-boltccl-horizontal-dark.svg">
    <img src="branding/lockups/torch-boltccl-horizontal-light.svg" alt="torch-boltccl" height="72">
  </picture>
</h1>

[![docs](https://github.com/tensorsofthewall/torch-boltccl/actions/workflows/docs.yml/badge.svg)](https://github.com/tensorsofthewall/torch-boltccl/actions/workflows/docs.yml) [![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) [![release](https://img.shields.io/github/v/release/tensorsofthewall/torch-boltccl?label=release)](https://github.com/tensorsofthewall/torch-boltccl/releases)

torch-boltccl is a PyTorch `torch.distributed` backend named `"boltccl"` that lets PyTorch programs communicate between heterogeneous machines, for example a Linux host with an NVIDIA GPU and a Mac, over TCP, including a direct Thunderbolt 4 link. Where the Thunderbolt-RDMA driver has been deliberately installed and activated on both hosts, the wheel's native core prefers the experimental native RDMA transport for two ranks and falls back to TCP otherwise. PyTorch itself is not modified: you `import torch_boltccl` and use the normal `torch.distributed` API.

> **Torch-BoltCCL was formerly torch-tbccl.** The rename is complete: the distribution, the Python package (`torch_boltccl`), the backend name (`"boltccl"`) and the `BOLTCCL_*` variables all use the BoltCCL names, with no aliases. See [migrating](docs/getting-started/migration.md).

> **Status:** **0.4.0** (experimental). Validated tuple: **PyTorch 2.13.0** (2.14 and 2.16 are source-compatible, validation pending; see [framework compatibility](#framework-compatibility)), **CPython 3.13**, BoltCCL **C ABI 2 / wire protocol 4**, on Linux x86-64 (CPU and CUDA 13) and macOS arm64 (CPU and MPS). Anything else is untested.

It is one of three independent adapters over the [BoltCCL](https://github.com/tensorsofthewall/boltccl) runtime (the others are [vllm-boltccl](https://github.com/tensorsofthewall/vllm-boltccl) and [exo-boltccl](https://github.com/tensorsofthewall/exo-boltccl)). It is an adapter only: transport, collectives and staging live in BoltCCL. It does not aim for NCCL feature parity. You do not need to install BoltCCL first: the wheel contains it.

## Supported configurations

| | Validated |
|---|---|
| PyTorch | 2.13.0 (CUDA 13 build on Linux, the macOS wheel on a Mac); other series: [framework compatibility](#framework-compatibility) |
| Python | 3.13 (the wheels are `cp313`) |
| BoltCCL | C ABI 2, wire protocol 4 (bundled in the wheel) |
| Platforms | Linux x86-64 (CPU, CUDA 13), macOS arm64 (CPU, MPS) |

What it covers, by use:

- **One machine:** several ranks of one group on CPU, CUDA or MPS tensors (the quickstart below).
- **Several hosts:** the same calls between machines over TCP, including a direct Thunderbolt 4 link ([quickstart](docs/getting-started/quickstart.md)).
- **CUDA with MPS:** a group may mix a CUDA rank on Linux with an MPS rank on a Mac ([MPS guide](docs/guides/mps.md)).
- **DDP training:** real `DistributedDataParallel` at world sizes 2 to 4, with the validated example `examples/ddp_mlp.py` ([DDP guide](docs/guides/ddp.md)).
- **Benchmarks:** run PyTorch communication and DDP benchmarks on your own hardware, standalone or through the BoltCCL benchmark runner ([benchmarks](docs/benchmarks/index.md), [reference results](docs/benchmarks/results.md)).
- **Operations:** `send`/`recv`, `isend`/`irecv`, `broadcast`, `all_gather`, `barrier` and `SUM` `all_reduce` at world sizes 1 to 4, with point-to-point and collective calls in flight together. FSDP and everything not listed in [supported operations](docs/reference/supported-operations.md) are not validated.

## Installation

Prebuilt wheels: no compiler, no BoltCCL install. Commands name the environment explicitly, so nothing needs to be activated. The commands below install the primary wheel, built for PyTorch 2.16 (its build and test run are pending; PyTorch 2.13.0 is the validated series). PyTorch 2.14 and 2.13 wheels are ZIP archives on the release ([installing](docs/getting-started/install.md#other-pytorch-series)); other series build from source ([framework compatibility](#framework-compatibility)).

**Linux x86-64** (needs a CUDA build of PyTorch even on a machine without a GPU; a CPU-only PyTorch does not work with the Linux wheel):

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "torch==2.16.0"
uv pip install --python .venv/bin/python --no-deps https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/torch_boltccl-0.4.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

**macOS arm64** (Apple silicon, macOS 14 or newer):

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "torch==2.16.0"
uv pip install --python .venv/bin/python --no-deps https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/torch_boltccl-0.4.0-cp313-cp313-macosx_14_0_arm64.whl
```

`--no-deps` keeps the installer from replacing the PyTorch you just installed. For the PyTorch 2.13 ZIP route on Linux, `uv pip install "torch==2.13.0" --torch-backend cu130` takes the CUDA 13 build; `--torch-backend` is a preview feature of `uv pip`, and if your uv lacks it, [installing](docs/getting-started/install.md) shows the equivalent explicit PyTorch index. Install the same version on every machine of a job. Details, other platforms, troubleshooting and building from source (developers only): [installing](docs/getting-started/install.md).

**PyPI.** A PyPI listing of the same wheels is planned; a version is available there only once it is listed on pypi.org. When it is, `uv pip install --python .venv/bin/python torch-boltccl` installs the wheel for the platforms above; the PyPI wheel is the one binary target, built for PyTorch 2.16 (`torch>=2.16,<2.17`). The release-wheel commands above do not depend on it. There is no source distribution: other platforms [build from source](docs/getting-started/install.md#build-from-source).

**Optional helper.** [`install_adapter.py`](https://boltccl.tensorsofthewall.com/en/latest/getting-started/install-adapters.html) picks the one wheel that matches the environment you name, checks the PyTorch pin and the CUDA/CPU/MPS pairing, verifies the wheel's SHA-256 against the release, installs it with `--no-deps` and runs the check below. It never installs, upgrades or removes PyTorch, and `--dry-run` prints the manual commands. After creating the environment and installing PyTorch as above: `python3 install_adapter.py install --adapter torch --python .venv/bin/python --device cuda` (`cpu`, or `mps` on a Mac). The commands above keep working without it.

## Framework compatibility

A compiled extension is bound to one PyTorch minor series, because PyTorch's C++ headers (c10d, ATen) have no stable ABI. torch-boltccl therefore ships wheels that name their series and builds from source against the PyTorch you already have; it never asks you to replace it. Evidence and per-version results: [framework compatibility reference](docs/reference/framework-compatibility.md).

| Status | PyTorch | Notes |
|---|---|---|
| Tested | 2.13.0 | built and tested |
| Prebuilt wheel, PyPI (planned) | 2.16 | `torch>=2.16,<2.17`; build and test run pending |
| Prebuilt wheel, GitHub release only (planned) | 2.14 (for vLLM), 2.13 | versions `0.4.0+torch2.14`, `0.4.0+torch2.13`, as ZIP archives of wheels; never on PyPI |
| Source-build compatible | 2.14, 2.16 | sources compile against these headers; build and test run pending |
| Best effort | other series | untested is not incompatible; the build may fail |
| Known incompatible | a wheel on another minor series than it was built for | refused at import |

- **Existing environment:** pick the wheel (or the ZIP archive of wheels) for your series and install it with `--no-deps`, or build from source against the installed torch (`rm -rf build` first if the checkout was built against another PyTorch): `BOLTCCL_ROOT=<boltccl prefix> uv pip install --python .venv/bin/python --no-build-isolation --no-deps .` ([details](docs/getting-started/install.md#build-from-source)).
- **New environment:** create it, install the PyTorch series you want, then the matching wheel (the commands above).
- **`compiled against torch X but Y is installed`:** the wheel and your PyTorch are different minor series; install the wheel for your series or rebuild as above.

## Verify the installation

```sh
.venv/bin/python -m torch_boltccl.info
```

It prints the package, torch, libboltccl, C ABI and wire protocol versions and the supported devices (`torch_boltccl 0.4.0`, `torch_running 2.13.0+cu130` on Linux, `libboltccl 0.9.0`, `c_abi 2`, `wire_protocol 4`).

## Minimal example

```python
import torch
import torch.distributed as dist
import torch_boltccl                      # registers the "boltccl" backend

dist.init_process_group("boltccl")
x = torch.tensor([dist.get_rank() + 1.0])
dist.all_reduce(x)                      # SUM
print(x)                                # tensor([3.]) on both ranks of a 2-rank group
dist.destroy_process_group()
```

Each rank needs `BOLTCCL_LOCAL_ENDPOINT=<host>:<port>` (use `<host>:0` for free ports), separate from PyTorch's rendezvous:

```sh
BOLTCCL_LOCAL_ENDPOINT=127.0.0.1:0 .venv/bin/torchrun --standalone --nproc-per-node 2 your_script.py
```

Run it with `.venv/bin/torchrun` (no activation needed). Two hosts, the PyTorch/BoltCCL relationship and DDP: [quickstart](docs/getting-started/quickstart.md). To confirm your job really runs on BoltCCL, see [how do I know BoltCCL is being used?](docs/guides/verify-active.md).

The authoritative version table is the [current ecosystem status](https://boltccl.tensorsofthewall.com/en/latest/project/ecosystem.html) (a living page) and the ecosystem [compatibility matrix](https://boltccl.tensorsofthewall.com/en/latest/reference/compatibility-matrix.html); this repository's [compatibility page](docs/reference/compatibility.md) and [validated configurations](docs/project/validated-configurations.md) record what was run for this release.

## Documentation

Hosted documentation: https://boltccl.tensorsofthewall.com/projects/torch/ (`stable` is the latest final release, numbered versions are earlier releases, and `latest` is development documentation built from `main`). Build it locally with `make docs`. Pages to start with: [installing](docs/getting-started/install.md), [quickstart](docs/getting-started/quickstart.md), [troubleshooting](docs/guides/troubleshooting.md).

Questions, feedback and what to include in a report: [getting help](https://boltccl.tensorsofthewall.com/en/latest/project/getting-help.html). The projects collect [no telemetry](https://boltccl.tensorsofthewall.com/en/latest/project/privacy.html).

## Benchmarks

Run the PyTorch communication and DDP benchmarks on your own hardware, standalone or through the BoltCCL benchmark runner: [benchmarks](docs/benchmarks/index.md). Reference measurements from one machine pair, with their limits, are in the [results](docs/benchmarks/results.md); [methodology](docs/benchmarks/methodology.md) says what each number means.

## Limitations

Reductions are `SUM` only; float16/bfloat16 reductions only at world size 2; `gather` only for two-rank groups; no `reduce`, `scatter`, `reduce_scatter`, `all_to_all`; no FSDP validation; no recovery after an abort; one submitting thread per MPS rank. See [known limitations](docs/project/limitations.md).

## Development

[MAINTENANCE.md](MAINTENANCE.md) records the maintenance policy and what needs physical requalification. `CONTRIBUTING.md` explains the workflow and `AGENTS.md` the rules for the code base; the [development documentation](docs/development/index.md) covers building, testing and where a change belongs. The [code map](docs/development/code-map.md) points to the first files for each topic, and [testing](docs/development/testing.md) says which checks need a GPU, a Mac or a Thunderbolt link (most do not). Security: `SECURITY.md`. Changes for users: `CHANGELOG.md`. Releasing: `RELEASE.md`.

## License

torch-boltccl is licensed under the Apache License, Version 2.0 (see `LICENSE`). Copyright 2026 Sandesh Bharadwaj.

## Independence

torch-boltccl is an independent project. It is not affiliated with, sponsored by or endorsed by PyTorch, the PyTorch Foundation or the Linux Foundation. PyTorch, CUDA, Metal and other product and company names mentioned here are trademarks of their respective owners. See [Branding and independence](docs/project/branding.md).
