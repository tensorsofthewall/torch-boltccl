# Installing torch-boltccl

torch-boltccl is distributed as a platform wheel that contains its own statically linked BoltCCL runtime. Install the matching PyTorch first, then the wheel. You do not build or install BoltCCL yourself to use the wheel; [building from source](#build-from-source) is for developers.

## Which commands do I run?

| Your machine | Use | Do not |
|---|---|---|
| Linux x86-64, with or without a GPU | the **Linux** commands: Python 3.13, the CUDA 13 build of PyTorch (for example `torch==2.13.0` from the CUDA 13 index, `--torch-backend cu130`), then the `manylinux` wheel for your PyTorch series | install a CPU-only PyTorch: the extension needs `libtorch_cuda.so` to import, even with no GPU |
| Apple-silicon Mac | the **macOS** commands: Python 3.13, PyTorch from PyPI (for example `torch==2.13.0`), then the `macosx_14_0_arm64` wheel for your PyTorch series | use an Intel Mac or an older macOS |
| two machines (Linux and Mac) | each machine's own commands, **the same torch-boltccl version on both** | mix wheel versions: ranks with different wire protocols cannot connect |
| any other platform, or a PyTorch series without a wheel | [build from source](#build-from-source) against the PyTorch you already have (it is never replaced; not validated by the release) | |

The wheel already contains BoltCCL. You never install a BoltCCL release archive to use it.

## Requirements

| | Linux x86-64 | macOS arm64 (Apple silicon) |
|---|---|---|
| Python | **3.13** (the wheel is `cp313`; other versions are not supported) | **3.13** |
| PyTorch | the **CUDA 13 build** of the series the wheel was built for (validated: 2.13.0, `+cu130`) | the macOS build of that series from PyPI (built with MPS) |
| Devices | CPU and CUDA | CPU and MPS |
| OS | glibc 2.27 or newer (`manylinux_2_27`/`manylinux_2_28` wheel) | macOS 14 or newer (`macosx_14_0_arm64` wheel) |

```{warning}
**On Linux the wheel needs the CUDA build of PyTorch**, because the extension is linked against `libtorch_cuda.so` and `libc10_cuda.so`. A CPU-only PyTorch for Linux does not provide them and `import torch_boltccl` fails with an `ImportError`. You do not need a GPU in the machine to import it, but the PyTorch build must be the CUDA 13 one. Validated: PyTorch 2.13.0 (`+cu130`). Mixing in another CUDA series of PyTorch is not validated.
```

The compiled extension is tied to the torch minor series it was built with (see [framework compatibility](#framework-compatibility) below): `import torch_boltccl` refuses another series with a rebuild hint (`TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH=1` overrides the check at your own risk).

## Framework compatibility

PyTorch's C++ headers (the c10d process-group classes and ATen) have no stable ABI, and the [stable LibTorch interface](../reference/framework-compatibility.md#stable-abi) has no c10d. A compiled wheel therefore runs only on the PyTorch **minor series** it was built against, and torch-boltccl does not try to hide that: it installs wheels that name their series, and it builds from source against the PyTorch you already have. A version is called *required* below only where that binary constraint makes it so; *validated* means we built and tested it.

| Status | PyTorch | What it means |
|---|---|---|
| **Tested** | 2.13.0 | built and the test suite run (Linux CUDA 13, macOS) |
| **Prebuilt wheel, PyPI (planned)** | 2.16.x | the one binary target of the PyPI release: `torch-boltccl 0.4.0`, requirement `torch>=2.16,<2.17`. Build and test run pending |
| **Prebuilt wheel, GitHub release only (planned)** | 2.14.x (for vLLM), 2.13.x | version `0.4.0+torch2.14` and `0.4.0+torch2.13`, shipped inside neutrally named ZIP archives ([below](#other-pytorch-series)): the local version names the series, so they are never mistaken for the PyPI wheel and pip never selects one from an index |
| **Source-build compatible** | 2.14, 2.16 | the extension's sources compile against these headers (checked; build and test run pending). [Build from source](#build-from-source) against your installed PyTorch |
| **Best effort** | any other 2.x series | untested is not incompatible: the build may work or may fail with a compiler error; the result is unvalidated |
| **Known incompatible** | a wheel on a different minor series than it was built for (for example the 2.16 wheel on 2.14) | `import torch_boltccl` refuses it; nothing is loaded. No PyTorch series is otherwise known to fail |

**Into an environment that already has PyTorch.** Check the series (`.venv/bin/python -c "import torch; print(torch.__version__)"`). If a wheel exists for it (the primary wheel for 2.16, a ZIP archive for 2.14 or 2.13), install that wheel with `--no-deps` (as below), which leaves your PyTorch alone. If none exists, [build from source](#build-from-source): that compiles against the installed PyTorch and does not replace it. Do not run a plain `pip install torch-boltccl` into an environment with a different series: the wheel's requirement (`torch>=2.16,<2.17` for the PyPI wheel) would make pip replace your PyTorch.

**Into a new, clean environment.** Create it, install the PyTorch series you want, then the wheel for that series (the commands below). Choose 2.16 for the PyPI wheel (on Linux, PyPI's `torch==2.16.0` brings CUDA 13.2 runtime packages and the `cu130` index has no 2.16; the 2.16 wheel has not been built or run against it yet), 2.14 if the environment will also run vLLM (vLLM 0.36.0 requires `torch==2.14.0`), or 2.13, the validated series.

**Troubleshooting `compiled against torch X but Y is installed`.** The wheel and the PyTorch in the environment are different minor series. Either install the wheel built for your series, or rebuild against the PyTorch you have (no PyTorch change; needs a BoltCCL prefix, see [build from source](#build-from-source)). `python -m torch_boltccl.info` shows `torch_running` against `torch_built_with`. `TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH=1` skips the check and can crash: only use it to investigate.

## Before you start: uv and Python

The commands below use [uv](https://docs.astral.sh/uv/) to create the environment. If `uv --version` fails, install it (macOS and Linux): `curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new terminal. Use uv 0.13.4 or later, pip 26.2.2 or later and certifi 2026.10.19 or later (the October 2026 emSign CA removal; see the [security policy](https://boltccl.tensorsofthewall.com/en/latest/project/security-policy.html)). The wheel contains no CA bundle. You do not need to install Python 3.13 yourself: `uv venv --python 3.13` downloads a suitable interpreter if the machine has none. Run the commands in the directory where you want the environment (`.venv` is created there); use the same layout on both machines of a two-machine job.

## Install the wheel

The 0.4.0 wheels are attached to the GitHub release [`v0.4.0`](https://github.com/tensorsofthewall/torch-boltccl/releases/tag/v0.4.0) (planned). They are not published on PyPI or TestPyPI yet. Every command names the environment (`.venv/bin/python`), so nothing needs to be activated, and several environments can coexist on one machine without ambiguity.

**The primary wheel is built for PyTorch 2.16** (the series the PyPI release targets; its build and test run are pending, see [framework compatibility](#framework-compatibility)). Wheels for PyTorch 2.14 and 2.13 are a separate download, [below](#other-pytorch-series).

**Linux x86-64:**

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "torch==2.16.0"
uv pip install --python .venv/bin/python --no-deps https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/torch_boltccl-0.4.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

On Linux PyPI's `torch==2.16.0` is the CUDA 13.2 build (PyTorch's `cu130` index has no 2.16); the Linux wheel needs a CUDA build of PyTorch whichever you choose.

**macOS arm64:**

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "torch==2.16.0"
uv pip install --python .venv/bin/python --no-deps https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/torch_boltccl-0.4.0-cp313-cp313-macosx_14_0_arm64.whl
```

`--no-deps` keeps the package manager from replacing the PyTorch you just chose, so install PyTorch first. Plain `pip` works the same way (`.venv/bin/python -m pip install --no-deps <wheel URL>`). Never use `--reinstall` on an environment that holds torch: it rewrites torch.

### Other PyTorch series

GitHub normalises the names of release assets, and a wheel for a series other than the PyPI target carries a local version (`0.4.0+torch2.13`), so these wheels are attached as **ZIP archives with neutral names** that keep the original wheel file names inside, one per series and platform: `torch-boltccl-0.4.0-torch2.14-linux-x86_64-wheels.zip` and `torch-boltccl-0.4.0-torch2.14-macos-arm64-wheels.zip` (PyTorch 2.14, the series vLLM 0.36.0 requires), and the same two for `torch2.13` (the validated series). Download the archive for your series and platform, verify it against `SHA256SUMS`, unzip it and install the wheel without touching PyTorch (PyTorch 2.13.0 shown; on Linux use the CUDA 13 build):

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "torch==2.13.0" --torch-backend cu130        # macOS: without --torch-backend
curl -fsSLO https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/torch-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip
curl -fsSLO https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS      # macOS: shasum -a 256 -c --ignore-missing SHA256SUMS
unzip torch-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip -d wheels-torch2.13
uv pip install --python .venv/bin/python --no-deps wheels-torch2.13/torch_boltccl-0.4.0+torch2.13-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

(On macOS download `torch-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip` instead and install `torch_boltccl-0.4.0+torch2.13-cp313-cp313-macosx_14_0_arm64.whl` from it.) `--torch-backend cu130` makes `uv pip` take PyTorch from the CUDA 13 index (it resolves `torch==2.13.0+cu130`). It is a preview feature of uv; if your uv rejects it, use the explicit index, which is equivalent:

```sh
uv pip install --python .venv/bin/python "torch==2.13.0" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

The ZIPs are never uploaded to PyPI. The actual asset names and checksums are confirmed when the release is published.

## Verify the download (optional)

`SHA256SUMS` in the release lists the checksum of each wheel. To check a wheel before installing it, download both files into one directory and compare:

```sh
curl -fsSLO https://github.com/tensorsofthewall/torch-boltccl/releases/download/v0.4.0/SHA256SUMS
curl -fsSLO <the wheel or ZIP URL for your machine from above>
sha256sum -c --ignore-missing SHA256SUMS      # Linux; on macOS: shasum -a 256 -c --ignore-missing SHA256SUMS
uv pip install --python .venv/bin/python --no-deps ./<the wheel file name>     # a ZIP: unzip it first
```

`<wheel>: OK` means the file matches the release. (The `--ignore-missing` flag skips the entries for the other platform's wheel.)

## Installing from PyPI (planned)

The same wheels are to be published on PyPI from the verified release assets, without a rebuild (`.github/workflows/publish-pypi.yml`, run by a maintainer). Until a version is listed on pypi.org, use the release wheel commands above; do not expect `uv pip install torch-boltccl` to find it. Once a version is listed, the command is `uv pip install --python .venv/bin/python torch-boltccl` in an environment created as above, and it installs the wheel that matches the platform:

- The PyPI wheel is **one binary target**: PyTorch 2.16, so the dependency is `torch>=2.16,<2.17`. PyPI cannot pick a wheel by the PyTorch series already installed, so wheels for other series (2.14, 2.13) are not uploaded there: they are GitHub release assets with a local version (`0.4.0+torch2.14`). In an environment that holds a different series, a plain `uv pip install torch-boltccl` would replace your PyTorch with 2.16: use the matching GitHub wheel with `--no-deps`, or build from source. The PyPI wheel is published only after the 2.16 build has been built and tested.
- There is no source distribution. On a platform without a wheel (another Python version, Linux on arm64, Windows, an Intel Mac) the installer reports that no matching distribution exists; it does not try to compile. [Build from source](#build-from-source) is the developer path.
- The wheel carries a TCP-only core and, on the platforms that build it, a native-capable core. With no Thunderbolt-RDMA driver and RDMA library on the host the TCP-only core is used and nothing is reported. Requiring the native core with `TORCH_BOLTCCL_CORE=native` on a host that cannot load it fails at import instead of falling back. See [native transport](../guides/native-transport.md).

## Check the installation

```sh
.venv/bin/python -m torch_boltccl.info
```

prints the package, torch, libboltccl, C ABI and wire protocol versions and the devices this build supports, for example:

```text
torch_boltccl        0.4.0
torch_running      2.13.0+cu130
libboltccl           0.9.0
c_abi              2
wire_protocol      4
devices            ['cpu', 'cuda']
backend            boltccl
registered         True
```

`registered True` means `"boltccl"` is a known `torch.distributed` backend in this process. Every machine of a job must report the same wire protocol.

**Next:** the [quickstart](quickstart.md) runs a two-rank `all_reduce` on this machine in about a minute; it needs nothing else and is all you need to confirm the backend works. DDP and MPS are separate guides ([DDP](../guides/ddp.md), [MPS](../guides/mps.md)).

## Build from source

Building is for a PyTorch series without a wheel, a platform without one, or changing the code. It compiles against the PyTorch that is installed **and does not replace it**. libboltccl is a build-time input, an **installed** [BoltCCL](https://boltccl.tensorsofthewall.com/en/latest/getting-started/install.html) prefix (0.9.0 or newer, C ABI 2), linked statically into the extension.

Into your existing environment (torch already installed; `setuptools>=77` and `wheel` must be there because the build runs without build isolation):

```sh
cd torch-boltccl                      # a checkout of this repository at the release tag
BOLTCCL_ROOT=/path/to/boltccl-install uv pip install --python .venv/bin/python --no-build-isolation --no-deps .
```

`setup.py` reads the series of the installed torch, says whether it is validated, source-compatible or untested, and stamps the wheel: the plain version for the PyPI series (2.16) and a local version otherwise (`0.4.0+torch2.14`), with the requirement `torch>=2.14,<2.15` that the installed torch already satisfies. A different PyTorch later makes `import torch_boltccl` refuse and tell you to rebuild. **Delete `build/` in the checkout before rebuilding against a different PyTorch** (`rm -rf build`): the compiler step reuses up-to-date object files from an earlier build in the same checkout, and they would still be the old series'.

To produce a wheel instead (for a second environment with the same PyTorch series):

```sh
uv pip install --python .venv/bin/python setuptools wheel build        # torch stays as it is
BOLTCCL_ROOT=/path/to/boltccl-install .venv/bin/python -m build --wheel --no-isolation -o dist .
uv pip install --python .venv/bin/python --no-deps dist/torch_boltccl-*.whl
```

| Build | Needs |
|---|---|
| all | a C++20-capable compiler (PyTorch's `BuildExtension` passes `-std=c++20`; the headers of PyTorch 2.14 and later refuse C++17) and a BoltCCL prefix with C ABI 2 |
| Linux x86-64 with CUDA | a BoltCCL prefix that includes `libboltccl_cuda.a` (the CUDA archive) and a CUDA-enabled torch (its pip `nvidia/` runtime is used) |
| Linux host-only | a prefix without the CUDA component, or a CPU-only torch: CPU tensors only |
| macOS arm64 | BoltCCL's macOS prefix and the PyTorch macOS wheel (built with MPS); the Xcode command-line tools |
| native RDMA core (optional) | additionally `BOLTCCL_NATIVE_ROOT=<a prefix built with the native Verbs transport>`; without it the wheel has the TCP-only core |

The BoltCCL static libraries must be position-independent (BoltCCL's default). The build refuses a prefix with an unsupported C ABI. For development install editable with `BOLTCCL_ROOT=... uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .`.

## After upgrading BoltCCL

BoltCCL's wire protocol must match across ranks. Because the wheel bundles BoltCCL, upgrading means installing a newer torch-boltccl wheel on **every** machine of the job. Ranks built against different wire protocols cannot connect ([BoltCCL versioning](https://boltccl.tensorsofthewall.com/en/latest/reference/versioning.html)).
