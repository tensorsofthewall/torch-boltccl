"""PyPI preparation: the long description, the metadata, the publication gate and the publish workflow. Static and offline; nothing is uploaded or contacted."""
import copy
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_pypi_release as cpr  # noqa: E402
import pypi_readme  # noqa: E402

COMPAT = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))
VERSION = COMPAT["package"]["target_release"]
WORKFLOW = (ROOT / ".github/workflows/publish-pypi.yml").read_text(encoding="utf-8")


TARGET = COMPAT["frameworks"]["torch"]["binary_target_series"]
TARGET_REQUIRES = "torch>={0},<{1}.{2}".format(TARGET, TARGET.split(".")[0], int(TARGET.split(".")[1]) + 1)
# the manifest as it will read once the binary-target series has been built and tested: the gate refuses to publish for a series that is not validated
VALIDATED_COMPAT = copy.deepcopy(COMPAT)
VALIDATED_COMPAT["frameworks"]["torch"]["validated_series"] = sorted({*COMPAT["frameworks"]["torch"]["validated_series"], TARGET})


def make_wheel(directory: Path, name: str, version: str = VERSION, project: str = "torch-boltccl", description=None, requires=TARGET_REQUIRES) -> Path:
    body = pypi_readme.long_description(version=version) if description is None else description
    meta = f"Metadata-Version: 2.4\nName: {project}\nVersion: {version}\nRequires-Dist: {requires}\nDescription-Content-Type: text/markdown\n\n{body}"
    path = directory / name
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"torch_boltccl-{version}.dist-info/METADATA", meta)
    return path


def release_dir(tmp: str, names=None, sums=True) -> Path:
    d = Path(tmp)
    names = names if names is not None else [t.format(version=VERSION) for t in COMPAT["release_assets"]]
    lines = []
    for n in names:
        w = make_wheel(d, n)
        lines.append(f"{hashlib.sha256(w.read_bytes()).hexdigest()}  {n}")
    if sums:
        (d / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


class LongDescription(unittest.TestCase):
    def test_the_generated_description_has_no_relative_reference(self):
        text = pypi_readme.long_description()
        self.assertEqual(pypi_readme.leftovers(text), [])
        self.assertIn(f"https://raw.githubusercontent.com/tensorsofthewall/torch-boltccl/v{VERSION}/branding/lockups/", text)
        self.assertIn(f"https://github.com/tensorsofthewall/torch-boltccl/blob/v{VERSION}/docs/getting-started/install.md", text)

    def test_the_readme_on_github_is_the_source_and_keeps_its_relative_links(self):
        self.assertTrue(pypi_readme.leftovers((ROOT / "README.md").read_text(encoding="utf-8")))

    def test_rewrite_is_deterministic_and_leaves_code_blocks_and_absolute_urls_alone(self):
        src = "![x](a/b.svg) [d](docs/x.md#s) [u](https://e.org/a) [a](#anchor)\n```sh\nsee [t](tools/x.py)\n```\n<img src=\"p/q.png\">\n"
        once = pypi_readme.rewrite(src, "1.2.3")
        self.assertEqual(once, pypi_readme.rewrite(src, "1.2.3"))
        self.assertIn("(https://raw.githubusercontent.com/tensorsofthewall/torch-boltccl/v1.2.3/a/b.svg)", once)
        self.assertIn("(https://github.com/tensorsofthewall/torch-boltccl/blob/v1.2.3/docs/x.md#s)", once)
        self.assertIn("[u](https://e.org/a) [a](#anchor)", once)
        self.assertIn("see [t](tools/x.py)", once)
        self.assertIn('src="https://raw.githubusercontent.com/tensorsofthewall/torch-boltccl/v1.2.3/p/q.png"', once)

    def test_the_cli_check_passes(self):
        p = subprocess.run([sys.executable, str(ROOT / "tools/pypi_readme.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)


class Metadata(unittest.TestCase):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    def test_names_and_urls(self):
        self.assertEqual(self.project["name"], "torch-boltccl")
        self.assertIn("readme", self.project["dynamic"])  # setup.py supplies the absolute-URL description
        self.assertNotIn("readme", self.project)
        self.assertEqual(self.project["urls"]["Documentation"], "https://boltccl.tensorsofthewall.com/projects/torch/en/latest/")
        self.assertEqual(self.project["urls"]["Repository"], "https://github.com/tensorsofthewall/torch-boltccl")
        self.assertEqual(self.project["license"], "Apache-2.0")  # an SPDX expression: no License:: classifier beside it
        self.assertFalse([c for c in self.project["classifiers"] if c.startswith("License ::")])
        for tier in ("Operating System :: POSIX :: Linux", "Operating System :: MacOS :: MacOS X"):
            self.assertIn(tier, self.project["classifiers"])

    def test_python_and_torch_bounds_match_the_manifest_and_the_sources(self):
        self.assertEqual(self.project["requires-python"].split("#")[0].strip(), COMPAT["python"]["requires"])
        # the torch requirement is not static: setup.py derives it from the series it compiles against (see TestTorchSeriesPolicy)
        self.assertNotIn("dependencies", self.project)
        self.assertIn("dependencies", self.project["dynamic"])
        self.assertIn("version", self.project["dynamic"])

    def test_no_old_documentation_host_remains_outside_history(self):
        files = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True).stdout.split()
        bad = [f for f in files if not f.startswith("docs/validation/") and (ROOT / f).is_file() and f != "tests/test_pypi_distribution.py"
               and "torch-boltccl.tensorsofthewall.com" in (ROOT / f).read_text(encoding="utf-8", errors="ignore")]
        self.assertEqual(bad, [])


class SourceBuild(unittest.TestCase):
    def test_a_source_build_without_torch_says_what_to_do_and_that_there_is_no_sdist(self):
        code = "import sys, runpy\nsys.modules['torch'] = None\ntry:\n    runpy.run_path('setup.py', run_name='not_main')\nexcept SystemExit as e:\n    print('EXIT', e)\n"
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertIn("EXIT torch-boltccl: PyTorch cannot be imported", p.stdout, p.stdout + p.stderr)
        self.assertIn("--no-build-isolation", p.stdout)
        self.assertIn("there is no source distribution", p.stdout)


def write_manifest(directory: str) -> Path:
    path = Path(directory) / "validated-compatibility.json"
    path.write_text(json.dumps(VALIDATED_COMPAT), encoding="utf-8")
    return path


class PublicationGate(unittest.TestCase):
    def run_check(self, d, tag=None, manifest=None):
        return cpr.check(tag or f"v{VERSION}", d, manifest or VALIDATED_COMPAT)[0]

    def test_an_unvalidated_binary_target_series_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = self.run_check(release_dir(tmp), manifest=COMPAT)
            if TARGET in COMPAT["frameworks"]["torch"]["validated_series"]:
                self.assertEqual(problems, [])
            else:
                self.assertTrue([p for p in problems if "not a validated series" in p], problems)

    def test_the_wheel_must_require_exactly_the_binary_target_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = release_dir(tmp)
            make_wheel(d, COMPAT["release_assets"][0].format(version=VERSION), requires="torch>=2.13,<2.14")
            problems = self.run_check(d)
            self.assertTrue([p for p in problems if "Requires-Dist torch" in p], problems)

    def test_other_series_archives_are_tolerated_but_loose_local_wheels_and_unlisted_zips_are_refused_and_nothing_is_staged(self):
        # the archives themselves are built and verified by tools/make_wheel_archive.py (tests/test_release_matrix.py); here only what the PyPI gate does with them
        names = [a["name"].format(version=VERSION) for a in COMPAT["secondary_wheel_archives"]]
        self.assertEqual(len(names), 4)
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as mdir:
            d = release_dir(tmp)
            lines = (d / "SHA256SUMS").read_text().splitlines()
            for name in names:
                (d / name).write_bytes(b"zip bytes")
                lines.append(f"{hashlib.sha256((d / name).read_bytes()).hexdigest()}  {name}")
            (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
            self.assertEqual(self.run_check(d), [])
            loose = make_wheel(d, COMPAT["release_assets"][0].format(version=f"{VERSION}+torch2.14"), version=f"{VERSION}+torch2.14")
            self.assertTrue([p for p in self.run_check(d) if "not one of the release assets" in p])
            loose.unlink()
            (d / f"torch-boltccl-{VERSION}-torch2.99-linux-x86_64-wheels.zip").write_bytes(b"x")
            self.assertTrue([p for p in self.run_check(d) if "source distribution" in p])
            (d / f"torch-boltccl-{VERSION}-torch2.99-linux-x86_64-wheels.zip").unlink()
            self.assertEqual(cpr.main(["--tag", f"v{VERSION}", "--assets", str(d), "--stage", out, "--manifest", str(write_manifest(mdir))]), 0)
            self.assertEqual(sorted(p.name for p in (Path(out) / "dist").iterdir()), sorted(t.format(version=VERSION) for t in COMPAT["release_assets"]))

    def test_the_release_wheels_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.run_check(release_dir(tmp)), [])

    def test_a_bare_linux_tag_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = release_dir(tmp, names=[f"torch_boltccl-{VERSION}-cp313-cp313-linux_x86_64.whl", COMPAT["release_assets"][1].format(version=VERSION)])
            problems = self.run_check(d)
            self.assertTrue([p for p in problems if "cannot be published" in p], problems)

    def test_an_sdist_and_a_stray_wheel_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = release_dir(tmp)
            (d / f"torch_boltccl-{VERSION}.tar.gz").write_bytes(b"x")
            make_wheel(d, f"torch_boltccl-{VERSION}-cp312-cp312-manylinux_2_28_x86_64.whl")
            problems = self.run_check(d)
            self.assertTrue([p for p in problems if "source distribution" in p], problems)
            self.assertTrue([p for p in problems if "not one of the release assets" in p], problems)

    def test_checksum_problems_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = release_dir(tmp, sums=False)
            self.assertTrue([p for p in self.run_check(d) if "SHA256SUMS is missing" in p])
            first = COMPAT["release_assets"][0].format(version=VERSION)
            (d / "SHA256SUMS").write_text(f"{'0' * 64}  {first}\n", encoding="utf-8")
            problems = self.run_check(d)
            self.assertTrue([p for p in problems if "does not match SHA256SUMS" in p], problems)
            self.assertTrue([p for p in problems if "not listed in SHA256SUMS" in p], problems)  # the other wheel: no --ignore-missing

    def test_a_missing_wheel_a_wrong_version_and_a_wrong_tag_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = release_dir(tmp, names=[COMPAT["release_assets"][0].format(version=VERSION)])
            self.assertTrue([p for p in self.run_check(d) if "is missing" in p])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(self.run_check(release_dir(tmp), tag="v9.9.9"))
            self.assertTrue(self.run_check(release_dir(tmp), tag="release-1"))

    def test_metadata_must_match_and_the_description_must_be_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = release_dir(tmp)
            name = COMPAT["release_assets"][1].format(version=VERSION)
            make_wheel(d, name, project="other-name")
            make_wheel(d, COMPAT["release_assets"][0].format(version=VERSION), description="See [docs](docs/x.md) and ![i](a.svg)\n")
            problems = self.run_check(d)
            self.assertTrue([p for p in problems if "METADATA names other-name" in p], problems)
            self.assertTrue([p for p in problems if "relative references" in p], problems)

    def test_stage_copies_only_wheels(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as mdir:
            d = release_dir(tmp)
            (d / "x.spdx.json").write_text("{}")
            rc = cpr.main(["--tag", f"v{VERSION}", "--assets", str(d), "--stage", out, "--manifest", str(write_manifest(mdir))])
            self.assertEqual(rc, 0)
            names = sorted(t.format(version=VERSION) for t in COMPAT["release_assets"])
            self.assertEqual(sorted(p.name for p in (Path(out) / "dist").iterdir()), names)
            self.assertEqual(sorted(cpr.parse_sums((Path(out) / "SHA256SUMS").read_text())), names)


class PublishWorkflow(unittest.TestCase):
    def test_it_is_manual_only_and_never_a_pull_request(self):
        self.assertRegex(WORKFLOW, r"(?m)^on:\n  workflow_dispatch:")
        on_block = WORKFLOW.split("\npermissions:")[0]
        for trigger in ("pull_request", "push:", "schedule:", "release:", "workflow_run"):
            self.assertNotIn(trigger, on_block)
        self.assertRegex(WORKFLOW, r"options: \[testpypi, pypi\]\n\s+default: testpypi")  # the safe side is the default

    def test_every_third_party_action_is_pinned_to_a_full_commit(self):
        uses = re.findall(r"(?m)^\s*-?\s*uses:\s*(\S+)", WORKFLOW)
        self.assertTrue(uses)
        for u in uses:
            self.assertRegex(u, r"^[\w./-]+@[0-9a-f]{40}$", u)
        self.assertIn("pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086", WORKFLOW)

    def test_only_the_publish_jobs_can_mint_a_token_and_they_use_environments(self):
        jobs = re.split(r"(?m)^  (?=[a-z-]+:\n    name:)", WORKFLOW.split("\njobs:\n", 1)[1])
        jobs = [j for j in jobs if j.strip()]
        ids = {j.split(":", 1)[0]: j for j in jobs}
        self.assertEqual(set(ids), {"verify", "publish-testpypi", "publish-pypi"})
        self.assertNotIn("id-token", ids["verify"])
        self.assertIn("environment: testpypi", ids["publish-testpypi"])
        self.assertIn("environment: pypi", ids["publish-pypi"])
        for job in ("publish-testpypi", "publish-pypi"):
            self.assertIn("id-token: write", ids[job])
            self.assertNotIn("contents: write", ids[job])
        self.assertIn("https://test.pypi.org/legacy/", ids["publish-testpypi"])
        self.assertNotIn("repository-url", ids["publish-pypi"])

    def test_nothing_is_rebuilt_or_installed_and_the_gate_runs(self):
        for forbidden in ("python -m build", "setup.py", "uv build", "pip install", "auditwheel", "twine upload", "sdist"):
            self.assertNotIn(forbidden, WORKFLOW.replace("no sdist", ""), forbidden)
        self.assertIn("gh release download", WORKFLOW)
        self.assertIn("tools/check_pypi_release.py", WORKFLOW)
        self.assertIn("gh attestation verify", WORKFLOW)
        self.assertIn("release-artifacts.yml", WORKFLOW)
        self.assertNotIn("ignore-missing", WORKFLOW)

    def test_concurrency_does_not_cancel_and_the_tag_comes_through_the_environment(self):
        self.assertRegex(WORKFLOW, r"concurrency:\n  group: publish-pypi\n  cancel-in-progress: false")
        self.assertNotIn("${{ inputs.tag }}", "\n".join(l for l in WORKFLOW.splitlines() if l.strip().startswith(("run:", "gh ", "python", "git "))))
        self.assertRegex(WORKFLOW, r"RELEASE_TAG: \$\{\{ inputs\.tag \}\}")


class PromisesNoAvailabilityYet(unittest.TestCase):
    """Until a version is listed on PyPI no document may tell the reader to run the bare-name install command as an instruction."""

    def pages(self):
        files = [ROOT / "README.md"] + sorted((ROOT / "docs").rglob("*.md"))
        return [p for p in files if "validation" not in p.parts and "_build" not in p.parts]

    def test_no_fenced_block_installs_the_bare_package_name(self):
        bare = re.compile(r"(?:pip|uv pip) install\b(?![^\n]*(?:https?://|\.whl|\s-e\s|\s\.(?:\s|$)|install_adapter))[^\n]*\btorch-boltccl\b(?!\.|/)")
        for page in self.pages():
            inside, block = False, []
            for line in page.read_text(encoding="utf-8").split("\n"):
                if re.match(r"\s*(```|~~~|:::)", line):
                    inside = not inside
                elif inside:
                    block.append(line)
            for line in block:
                self.assertIsNone(bare.search(line), f"{page.relative_to(ROOT)} tells the reader to install torch-boltccl from an index: {line}")

    def test_the_inline_statement_is_conditional_and_the_release_wheel_remains(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertRegex(readme, r"only once it is listed on pypi\.org")
        self.assertIn("releases/download/v", readme)
        install = (ROOT / "docs/getting-started/install.md").read_text(encoding="utf-8")
        self.assertIn("Until a version is listed on pypi.org", install)
        self.assertIn("not published on PyPI or TestPyPI yet", install)


if __name__ == "__main__":
    unittest.main()
