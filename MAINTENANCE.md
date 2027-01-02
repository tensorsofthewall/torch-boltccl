# Maintenance

The shared maintenance policy of the BoltCCL ecosystem (branches, tag immutability, pinning, release cadence, security and correctness fixes, upstream updates, what needs physical requalification, automation and its failure categories) is [MAINTENANCE.md in boltccl](https://github.com/tensorsofthewall/boltccl/blob/main/MAINTENANCE.md); the versioning rules are in [VERSIONING.md](https://github.com/tensorsofthewall/boltccl/blob/main/VERSIONING.md). This file records only what is specific to torch-boltccl.

## Supported release

torch-boltccl 0.4.0: PyTorch 2.13.0 validated (PyPI wheel target 2.16), CPython 3.13, BoltCCL 0.9.0 bundled (minimum 0.9.0; C ABI 2, wire protocol 4), Linux x86-64 (CUDA 13) and macOS arm64. The current ecosystem status (all four projects and their pins) is in the [ecosystem page](https://boltccl.tensorsofthewall.com/en/latest/project/ecosystem.html), built from [`release/ecosystem.json`](https://github.com/tensorsofthewall/boltccl/blob/main/release/ecosystem.json). Documentation built from a release tag describes that release only and is not updated when other projects release.

## Pins

This adapter has no framework fork pin. It follows PyTorch by series (`torch_boltccl/_version.py`: validated `TESTED_TORCH_SERIES`, `SOURCE_COMPATIBLE_TORCH_SERIES`, PyPI target `BINARY_TARGET_TORCH_SERIES`); the extension refuses to import under a series other than the one it was built against.

## What needs physical requalification here

Runtime sources of this repository: `csrc/` and `torch_boltccl/` (everything that is not documentation, tests, tools or CI). A change to them, to the framework pin or to the supported BoltCCL line needs physical requalification: `tools/physical_ops.py` (CUDA, CPU and MPS operations) and `tools/hetero_ops.py` (CUDA to MPS) over the Thunderbolt link, run from the public wheels. Documentation, tests, CI, workflows, release metadata and GitHub Release edits do not. The full matrix is in the shared policy.

## Automation in this repository

`docs` workflow (every pull request, offline): release state, release documentation (README, homepage and installation commands against the package version), tooling tests, internal links. `maintenance` workflow (weekly and by hand): release state, stable release surface, links, documentation hosts and the documentation build. `release-preflight` workflow (by hand, with the intended tag; it checks the release documentation against that tag before anything is tagged). The `guard` job of `release-artifacts` refuses a build whose tag, version, manifest, pin or BoltCCL line disagree. `tools/check_trust_dependencies.py` (in the `docs`, `maintenance` and `release-preflight` workflows) rejects an affected certifi, uv or container pin, pip used without the hash-pinned bootstrap and any TLS-verification bypass; the build environment policy is in the shared maintenance policy. `tools/verify_public_release.py` verifies a published release from the outside, and `tools/collect_diagnostics.py` prints the environment report requested by the issue template.
