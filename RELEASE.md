# Release checklist

This is the maintainer checklist for releasing torch-boltccl. It contains no credentials and no machine-specific paths. The automation does the repetitive checks; the physical qualification is still a person's job. GitHub CI does not replace physical qualification.

First decide what kind of change this is: the table in [the maintenance policy](https://boltccl.tensorsofthewall.com/en/latest/development/maintenance.html#what-needs-physical-requalification) says which changes need none, a targeted run, or the full physical qualification. A documentation, test, CI or release-metadata change needs no physical run and normally needs no release at all.

## Before tagging

1. The CHANGELOG describes what changed for users in the version, with no development chronology.
2. Set the version fields in `compatibility.json` (keep `released` false until the release is published) and run `python3 tools/check_release_state.py --tag vX.Y.Z`. It checks the version against the manifest, the sources, the CHANGELOG, the ABI and wire protocol, the BoltCCL line (`--boltccl-root`) and refuses a stable tag on a release-candidate version.
3. Run the `maintenance` workflow by hand on `main`: no INTEGRITY FAILURE or RELEASE SURFACE FAILURE.
4. Run the full test matrix on every platform the manifest lists, and the documented validation for the release; record the results in the validation page for the version.
5. Physical qualification: the physical Linux/Mac runs of `tools/physical_ops.py` and `tools/hetero_ops.py` over the Thunderbolt link, run from the public wheels (a change to the adapter runtime or to the supported BoltCCL line needs them). Record the commands, the commit and the artifact checksums in the validation page.
6. Run the secret scan (gitleaks, pinned version) over the working tree and the history; check the security policy, license and third-party documentation.

### Release documentation

Before the tag exists, the release text is checked against the intended version. A version bump that leaves the README, the homepage or the installation commands describing the previous release must not pass.

a. Run `python3 tools/check_release_docs.py --boltccl-root <BoltCCL checkout> --tag vX.Y.Z`. It derives the version from the source and `compatibility.json` (not from the live ecosystem manifest, which is only updated after publishing) and checks the README status line, the documentation homepage, the download and tag URLs, every artifact name against `release_assets`, and the expected output of the version commands. The `release-preflight` workflow runs it too. The bundled BoltCCL version (`versions.bundled_boltccl` in `tools/release_docs.json`) must be the BoltCCL the wheel is built against; `--boltccl-root` cross-checks it.
b. Read the installation commands of the README and the installation page once as a user would: current-version URLs, artifact names that exist in `release_assets`, and the version that the verification command should print.
c. Check that benchmark tools are described as what they are: the benchmark runner and the framework providers are part of the source of a release, not of the binary archives or wheels.
d. Review the release statements of the homepage and the README by eye. The checker confirms version numbers, not meaning.
e. Confirm that historical references stay as measured: benchmark and validation records, changelog sections and warnings about superseded releases keep the versions they describe. If a scanned page must name an older version, declare it under `allow` in `tools/release_docs.json` with the reason.
f. Updating the live ecosystem manifest after publishing (the follow-up change) does not replace this check; it runs before the tag.
g. A change that touches only documentation or release tooling needs no physical requalification of the runtime or of performance; the manual physical-qualification policy in step 5 is unchanged and applies to runtime, transport and collective changes.
h. The `stable` documentation is built from the release tag, so it carries the documentation of that release only; the current homepages, charts, troubleshooting guides and code maps appear on `stable` when the next release is tagged. Until then the README links `latest` (development documentation) for them, and says so. Do not rewrite a published release's documentation to catch up.
i. **README as a PyPI long description.** `pyproject.toml` declares `readme` as dynamic and `setup.py` supplies `README.md` with every relative link, image and `srcset` rewritten to the tagged raw and blob URLs of this repository (`tools/pypi_readme.py`; the version in `torch_boltccl/_version.py` names the tag, so the tag must be `vX.Y.Z` for that version). The GitHub README itself stays unchanged. The wheel that is published on PyPI is the wheel built here, so the PyPI page is fixed when `release-artifacts` builds it; `python3 tools/pypi_readme.py --check` and the publication gate below fail on a relative reference. The README sentence about PyPI is conditional ("only once it is listed") so that it is true both on GitHub and on the PyPI page.

## Build, inspect and preflight

7. Run the `release-artifacts` workflow on the release commit, passing the intended tag as `release_tag` where the workflow has that input. The guard job refuses to build when the tag, the package version, the manifest, the framework pin or the BoltCCL line disagree. Only this workflow builds artifacts.
8. Run the `release-preflight` workflow with the intended tag. It must end with `READY`: version and manifest consistency, the pins, the tooling tests, the links, the documentation build, a free tag name, and a successful `release-artifacts` run for exactly this commit whose artifacts have the expected names, SBOMs and checksums. It publishes nothing.
9. Public-artifact smoke: install the built artifacts in a clean environment (never an editable install, never a path inside a working tree) and run the smoke check from the installation documentation.

## Tag and publish

10. Create a signed, annotated tag `vX.Y.Z` on the commit that `release-artifacts` built (see below). Release tags are immutable.
11. Create the GitHub release from the tag (a pre-release for a release candidate) with the changelog section, the artifacts, `SHA256SUMS` and the SBOMs. The release body links the installation guide, the compatibility page, the known limitations, the validation page and the current ecosystem page.
12. Publish to PyPI only after the GitHub release exists and the artifacts have been inspected, with the `publish-pypi` workflow (see "Publishing to PyPI" below), TestPyPI first. Nothing else publishes to a package registry.
13. In a follow-up change on `main`, set `released` to true.
14. In the boltccl repository, update `release/ecosystem.json` (version, tag, commit, pins) in the same release cycle and run `python3 tools/check_ecosystem_manifest.py --online`; nothing else duplicates the current ecosystem status.

## After publishing

15. `python3 tools/verify_public_release.py --download` verifies the release from the outside: the release and tag exist, the artifacts match the manifest's `release_assets`, every file matches `SHA256SUMS`, the SBOMs are attached and the attestations verify. The scheduled `maintenance` workflow repeats the metadata part every week.
16. Run the physical smoke from the public artifacts again where the checklist above required physical qualification.
17. Confirm the published documentation matches the tag. Documentation built from a tag is historical by design; the current ecosystem status lives in the BoltCCL documentation (`docs/project/ecosystem.md`, from `release/ecosystem.json`).

## Release artifacts

torch-boltccl releases a platform wheel per supported platform tuple (the names are `release_assets` in `compatibility.json`). It publishes **no source distribution**: a source build needs an installed BoltCCL prefix, the matching torch and CUDA headers, and no build isolation, none of which an installer can provide, so on a platform without a wheel an installer reports that no matching distribution exists instead of starting a build (`setup.py` also names the missing pieces when a source build is attempted without them). Every artifact is built by CI from the tagged commit, never from a maintainer's machine, and is accompanied by a SHA-256 checksum file and a software bill of materials.

## Software bill of materials

- Format: SPDX 2.3 JSON for each artifact.
- Tool: a CI step run on the tagged commit generates it (the Syft command line is the intended tool); the exact version is pinned in the workflow.
- Attached to: the GitHub release next to the artifact it describes, and verified after publishing.
- Scope: the contents of the artifact and its declared dependencies. For artifacts that statically link BoltCCL, the SBOM lists the linked BoltCCL version.

## Provenance

- Build provenance: GitHub artifact attestations created by the release workflow with the repository's built-in OIDC identity. No long-lived credential is required.
- Verification: `gh attestation verify <artifact> --repo <owner>/torch-boltccl`.
- Checksums: a `SHA256SUMS` file is attached to each release. Signing the checksum file is optional until a maintainer signing key is set up.
- The `release-artifacts` workflow builds the artifacts, writes the SBOMs and `SHA256SUMS`, and attests them; it is the only place artifacts are built.

## Release tag policy

- Tags that match `v*` are immutable. A released tag, for example `v0.2.0`, is never moved, deleted or re-pointed; the repository ruleset blocks it.
- A broken release is fixed by a later patch release, never by changing the existing tag or its artifacts.
- Release tags are signed annotated tags (`git tag -s`) created by a maintainer whose signing key is registered with GitHub. Commit signing is a separate matter and is not required to release.
- Pre-release tags use the same `v*` form with a SemVer pre-release suffix and follow the same immutability rule.

## Wheels per PyTorch series

The extension is bound to one PyTorch minor series (no stable ABI for c10d; see `docs/reference/framework-compatibility.md`). Run `release-artifacts` once per series with the `torch_version` input. The series in `BINARY_TARGET_TORCH_SERIES` (2.16) yields the plain version (`0.4.0`), the only wheels PyPI receives; any other series yields `0.4.0+torchX.Y`. GitHub normalises release-asset names, so those wheels are attached only inside neutrally named ZIP archives (one per series and platform, `torch-boltccl-X.Y.Z-torchS-<platform>-wheels.zip`, listed in `secondary_wheel_archives` of `compatibility.json`) that keep the wheel names inside; the finalize job builds them with `tools/make_wheel_archive.py collect` (the tool shared with vllm-boltccl, narrowed to the run's series) and the loose wheels are not attached. `check_pypi_release.py` tolerates a listed ZIP, never stages it, and refuses a loose local-version wheel. **At publication, read the asset names GitHub actually shows and the checksums in `SHA256SUMS`, confirm with `tools/verify_public_release.py --assets-json ... --sums-file SHA256SUMS` (it reports an asset GitHub renamed), and confirm the install page's commands against them.** Each run writes its own `SHA256SUMS`, so before attaching the wheels of several runs to one release, regenerate a single `SHA256SUMS` over all of them (`tools/release_metadata.py sums <dir>` on the combined directory) and attach SBOMs for each. Move a series from `SOURCE_COMPATIBLE_TORCH_SERIES` to `TESTED_TORCH_SERIES` (and `compatibility.json`) only after its build and test suite have run; `check_pypi_release.py` refuses to publish while the binary target series is not validated.

## Publishing to PyPI

The `publish-pypi` workflow (`.github/workflows/publish-pypi.yml`) uploads the exact wheels of an existing GitHub release to TestPyPI or PyPI using Trusted Publishing (OpenID Connect). It is started by hand (`workflow_dispatch`) with the release tag and a target (`testpypi` is the default); it never runs on a pull request, a push or a schedule, and it contains no token, password or secret. The repository has no PyPI credentials at all.

What it does: it refuses anything that is not a `vX.Y.Z[aN|bN|rcN]` tag, checks out that tag, checks that the GitHub release exists and is not a draft, downloads every asset of the release, runs `tools/check_pypi_release.py` and verifies the GitHub build-provenance attestation of each wheel (made by `release-artifacts.yml`, for the commit the tag points to). The gate requires the wheels to be exactly the `release_assets` of `compatibility.json` for that version, refuses any source distribution and any bare `linux_*` platform tag, requires each wheel in `SHA256SUMS` with a matching digest (there is no `--ignore-missing`), requires the wheel metadata to name `torch-boltccl` at that version and the long description to contain no relative link. Only then do the publish jobs, which are the only ones with `id-token: write`, upload the wheels, and only after the checksums are verified again. The wheels are never rebuilt.

What it does not check: that the wheels work (that is `release-artifacts` and the physical qualification), that the release is approved (the `pypi` environment's required reviewers are the approval), or whether the files on the index match what was uploaded after the fact (use the verification below).

### One-time setup (maintainer)

Create a pending publisher on each index before the first upload; a pending publisher does not reserve the name, so upload promptly after creating it. Private values are entered in the web forms only.

| Field | PyPI (https://pypi.org/manage/account/publishing/) | TestPyPI (https://test.pypi.org/manage/account/publishing/) |
|---|---|---|
| PyPI project name | `torch-boltccl` | `torch-boltccl` |
| Owner | `tensorsofthewall` | `tensorsofthewall` |
| Repository name | `torch-boltccl` | `torch-boltccl` |
| Workflow name | `publish-pypi.yml` | `publish-pypi.yml` |
| Environment name | `pypi` | `testpypi` |

Then create the GitHub environments `pypi` and `testpypi` in the repository settings, with required reviewers on `pypi` (and a deployment branch or tag rule if wanted). The names must match the table exactly: the index matches the workflow file name and environment name in the identity token.

### Publish and verify

1. Tag, GitHub release and artifacts exist as in the checklist above; run `publish-pypi` with the tag and `testpypi`.
2. Verify the TestPyPI upload with a controlled resolution that cannot pick another project: it requests exactly one package name, pinned and hash-pinned, with no dependencies, so nothing else is looked up on TestPyPI. Put the digest of your platform's wheel from `SHA256SUMS` into `requirements-testpypi.txt`:

   ```
   torch-boltccl==X.Y.Z --hash=sha256:<digest of the wheel for this platform from the release SHA256SUMS>
   ```

   ```sh
   uv venv --python 3.13 .venv-testpypi
   uv pip install --python .venv-testpypi/bin/python "torch==2.16.0"   # the PyPI wheel series; its Linux wheel brings CUDA 13.2 runtime packages (the cu130 index has no 2.16); PyPI only; on macOS without --torch-backend
   uv pip install --python .venv-testpypi/bin/python --default-index https://test.pypi.org/simple/ --no-deps --require-hashes -r requirements-testpypi.txt
   ```

   Never use `--extra-index-url` or `--index-strategy unsafe-best-match` here: with two indexes, one of them wins for every package name, and a same-named project on the other index is the attack this recipe avoids. The recipe was checked offline (hash accepted, wrong hash refused, against a local wheel); it has not been run against the live TestPyPI.
3. When TestPyPI is right, run `publish-pypi` with `pypi` (the reviewer approves the `pypi` environment), and repeat the verification with the default index.
4. Only then change the README and the installation page from "planned" to the install command, and extend `tests/test_pypi_distribution.py` (`PromisesNoAvailabilityYet`) to match.

### Rollback

PyPI files cannot be replaced or re-uploaded under the same name. If a published version is wrong, yank it on the project's release page (it stays installable when pinned exactly and stops being selected otherwise), publish a corrected version with a new version number and tag, and record the reason in the CHANGELOG. Do not delete a release unless it contains something that must not be public.
