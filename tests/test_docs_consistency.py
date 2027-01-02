"""Documentation contract checks: the documented environment variables, versions and quick-start example match the code and the manifest."""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")


def _read(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return f.read()


def _source_env_vars():
    if not os.path.isdir(os.path.join(ROOT, "csrc")):
        pytest.skip("the package sources are not in this copy (the release jobs strip them so the installed wheel is imported)")
    names = set()
    for base in ("csrc", "torch_boltccl"):
        for dirpath, _, files in os.walk(os.path.join(ROOT, base)):
            for name in files:
                if name.endswith((".py", ".cpp", ".hpp", ".mm")):
                    with open(os.path.join(dirpath, name), errors="ignore") as f:
                        names.update(re.findall(r'"((?:TORCH_BOLTCCL|BoltCCL)_[A-Z0-9_]+)"', f.read()))
    return names


def test_runtime_environment_variables_are_documented_and_exist():
    page = _read("docs", "reference", "configuration.md")
    documented = set(re.findall(r"`((?:TORCH_BOLTCCL|BoltCCL)_[A-Z0-9_]+)`", page))
    in_source = _source_env_vars()
    undocumented = {v for v in in_source if v not in documented}
    assert not undocumented, f"environment variables read by the code but not documented: {sorted(undocumented)}"
    build_only = {"BOLTCCL_ROOT", "TORCH_BOLTCCL_SANITIZE", "TORCH_BOLTCCL_TEST_CLEAN_INSTALL", "TORCH_BOLTCCL_TEST_SCRATCH"}
    stale = {v for v in documented if v not in in_source and v not in build_only}
    assert not stale, f"documented environment variables that the code does not read: {sorted(stale)}"


def test_documented_versions_match_the_manifest():
    manifest = json.loads(_read("compatibility.json"))
    version = manifest["package"]["development_version"]
    compat = _read("docs", "reference", "compatibility.md")
    install = _read("docs", "getting-started", "install.md")
    assert version in compat and version in install
    torch = manifest["frameworks"]["torch"]
    for series in [*torch["validated_series"], *torch["source_compatible_series"], torch["binary_target_series"], *[a["torch_series"] for a in manifest["secondary_wheel_archives"]]]:
        assert series in compat, series
    for abi in manifest["requires_boltccl"]["c_abi"]:
        assert f"| {abi} " in compat or "`SUPPORTED_C_ABI`" in compat
    for wire in manifest["requires_boltccl"]["wire_protocol"]:
        assert str(wire) in compat


def test_docs_do_not_claim_registry_publication():
    text = _read("docs", "getting-started", "install.md") + _read("docs", "reference", "compatibility.md")
    assert "not published on PyPI or TestPyPI" in text
    assert "pip install --pre" not in text and "test.pypi.org" not in text


def _text(x):
    return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")


@pytest.mark.multiprocess
@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(sys.executable), "torchrun")), reason="torchrun not installed next to the interpreter")
def test_quickstart_example_runs_under_torchrun(tmp_path):
    text = _read("docs", "getting-started", "quickstart.md")
    code = re.search(r"`allreduce.py`:\n\n```python\n(.*?)```", text, re.S).group(1)
    script = tmp_path / "allreduce.py"
    script.write_text(code)
    env = dict(os.environ, BOLTCCL_LOCAL_ENDPOINT="127.0.0.1:0", OMP_NUM_THREADS="2")
    torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
    # No port is chosen here: --standalone runs torchrun's own rendezvous store on an OS-assigned port (endpoint localhost:0), and BOLTCCL_LOCAL_ENDPOINT=host:0 does the same
    # for BoltCCL's data connections. What torchrun does choose itself is rank 0's MASTER_PORT (torch.distributed.elastic.utils.distributed.get_free_port: bind port 0, close, hand
    # the number over), which torch documents as not reserved: another process can take it before rank 0 binds it. A failure is therefore reported with its cause class, so that an
    # address collision, a timeout under load and a real defect can be told apart from the report alone.
    cmd = [torchrun, "--standalone", "--local-addr", "127.0.0.1", "--nproc-per-node", "2", str(script)]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, cwd=tmp_path)
    except subprocess.TimeoutExpired as e:
        pytest.fail("torchrun TIMED OUT after 120 s (load average %s)\nstdout: %s\nstderr: %s" % (os.getloadavg(), _text(e.stdout), _text(e.stderr)[-2000:]))
    if p.returncode != 0:
        out = p.stdout + p.stderr
        kind = "ADDRESS IN USE (a port collision)" if re.search(r"address already in use|EADDRINUSE|already in use", out, re.I) else "OTHER FAILURE"
        pytest.fail("torchrun exited %d: %s (load average %s)\n%s" % (p.returncode, kind, os.getloadavg(), out[-3000:]))
    assert p.stdout.count("tensor([3.])") == 2 and p.stdout.count("boltccl") == 2, p.stdout


def test_documented_wheel_urls_name_the_current_release():
    manifest = json.loads(_read("compatibility.json"))
    version = manifest["package"]["development_version"]
    for name in (("README.md",), ("docs", "getting-started", "install.md")):
        text = _read(*name)
        urls = re.findall(r"https://github\.com/tensorsofthewall/torch-boltccl/releases/download/\S+?\.whl", text)
        assert len(urls) >= 2, f"{name}: expected the Linux and macOS wheel URLs"
        for url in urls:
            # the wheel for a torch series other than the PyPI target carries a local version (0.4.0+torch2.13)
            assert re.search(rf"/download/v{re.escape(version)}/torch_boltccl-{re.escape(version)}(\+torch\d+\.\d+)?-cp313-cp313-", url), url
        assert any("manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl" in u for u in urls)
        assert any("macosx_14_0_arm64.whl" in u for u in urls)


def test_install_commands_name_the_environment_and_keep_torch():
    for name in (("README.md",), ("docs", "getting-started", "install.md")):
        text = _read(*name)
        wheel_lines = [ln for ln in text.splitlines() if "uv pip install" in ln and ".whl" in ln and "dist/" not in ln]
        assert wheel_lines
        for ln in wheel_lines:
            assert "--no-deps" in ln and "--python .venv/bin/python" in ln, ln
        assert "--torch-backend cu130" in text
        assert "source .venv/bin/activate" not in text and ". .venv/bin/activate" not in text


def test_install_page_wheel_urls_name_the_released_version_and_tested_torch():
    if not os.path.isfile(os.path.join(ROOT, "torch_boltccl", "_version.py")):
        pytest.skip("the package sources are not in this copy (the release jobs strip them so the installed wheel is imported)")
    text = _read("docs", "getting-started", "install.md")
    version = re.search(r'__version__ = "([^"]+)"', _read("torch_boltccl", "_version.py")).group(1)
    torch_version = re.search(r'TESTED_TORCH_VERSION = "([^"]+)"', _read("torch_boltccl", "_version.py")).group(1)
    urls = re.findall(r"https://github\.com/tensorsofthewall/torch-boltccl/releases/download/(v[^/\s)`]+)/(\S+?\.whl)", text)
    assert urls, "no wheel URLs found"
    for tag, name in urls:
        assert tag == "v" + version, (tag, version)
        assert re.match(r"torch_boltccl-%s(\+torch\d+\.\d+)?-cp313-cp313-" % re.escape(version), name), name
    assert 'torch=={}"'.format(torch_version) in text


def test_two_host_commands_use_one_consistent_example_addressing():
    text = _read("docs", "getting-started", "quickstart.md")
    section = text.split("## Across two hosts")[1].split("## Devices")[0]
    addresses = set(re.findall(r"\b192\.168\.\d+\.\d+\b", section))
    assert addresses == {"192.168.77.1", "192.168.77.2"}, addresses
    assert "192.168.3." not in text
    assert section.count("--rdzv-conf timeout=60 two_host_allreduce.py") == 2


def test_onboarding_links_point_to_the_setup_and_troubleshooting_pages():
    text = _read("docs", "getting-started", "quickstart.md")
    assert "getting-started/two-machine-thunderbolt.html" in text
    assert "guides/thunderbolt-troubleshooting.html" in text
