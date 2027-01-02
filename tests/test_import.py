import sys

import torch

import torch_boltccl


def test_versions_are_distinct_strings():
    assert torch_boltccl.__version__
    assert torch_boltccl.runtime_version() not in ("", "unknown")
    assert torch_boltccl.TESTED_TORCH_VERSION


def test_compiled_features():
    f = torch_boltccl.compiled_features()
    assert f["cpu"] is True
    assert f["mps"] is (sys.platform == "darwin" and torch.backends.mps.is_built())  # MPS only in the macOS build, never on Linux
    assert isinstance(f["cuda"], bool)
    assert not (f["cuda"] and f["mps"])
    assert torch_boltccl.supported_devices() == [d for d in ("cpu", "cuda", "mps") if f[d]]


def test_extension_matches_the_running_torch_series():
    import torch

    built = torch_boltccl.built_with_torch()
    assert torch_boltccl._series(built) == torch_boltccl._series(torch.__version__)
    # a validated or a source-compatible series (the suite that validates a series has to be able to run on it); any other series is an untested, best-effort build
    known = torch_boltccl.TESTED_TORCH_SERIES + torch_boltccl.SOURCE_COMPATIBLE_TORCH_SERIES
    assert torch_boltccl._series(torch.__version__) in known, f"torch {torch.__version__} is not a series this release lists; the build is best effort"


def test_torch_abi_mismatch_is_a_clear_import_error(monkeypatch):
    import pytest

    monkeypatch.setattr(torch_boltccl._C, "built_with_torch", lambda: "2.12.3", raising=False)
    with pytest.raises(ImportError, match=r"compiled against torch 2\.12\.3 .* rebuild in this environment"):
        torch_boltccl._check_torch_abi()
    monkeypatch.setenv("TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH", "1")
    torch_boltccl._check_torch_abi()  # explicit opt-out


def test_info_describes_every_layer():
    info = torch_boltccl.info()
    assert info["torch_boltccl"] == torch_boltccl.__version__ and info["libboltccl"] == torch_boltccl.runtime_version()
    assert info["c_abi"] == torch_boltccl.c_abi_version() and info["wire_protocol"] == torch_boltccl.wire_protocol_version()
    assert info["registered"] is True and "cpu" in info["devices"]


def test_compiled_against_a_supported_libboltccl_abi():
    assert torch_boltccl.c_abi_version() in torch_boltccl.SUPPORTED_C_ABI
    assert torch_boltccl.wire_protocol_version() in torch_boltccl.TESTED_WIRE_PROTOCOL


def test_libboltccl_c_abi_mismatch_is_a_clear_import_error(monkeypatch):
    import pytest

    monkeypatch.setattr(torch_boltccl._C, "c_abi_version", lambda: 3, raising=False)
    with pytest.raises(ImportError, match=r"supports libboltccl C ABI \[2\] but this build was compiled against C ABI 3 .*Rebuild torch-boltccl"):
        torch_boltccl._check_boltccl_abi()


def test_untested_wire_protocol_warns(monkeypatch):
    import pytest

    monkeypatch.setattr(torch_boltccl._C, "wire_protocol_version", lambda: 3, raising=False)
    with pytest.warns(UserWarning, match="wire protocol 3"):
        torch_boltccl._check_boltccl_abi()


def test_info_module_runs():
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "torch_boltccl.info", "--json"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    import json

    assert json.loads(out.stdout)["c_abi"] == torch_boltccl.c_abi_version()


def test_a_foreign_boltccl_backend_is_refused_not_kept():
    """A "boltccl" c10d name registered by another provider first must not be silently used as this package's backend."""
    import subprocess
    import sys

    code = (
        "import torch.distributed as d\n"
        "d.Backend.register_backend('boltccl', lambda *a, **k: None, devices=['cpu'])\n"
        "try:\n"
        "    import torch_boltccl\n"
        "except RuntimeError as e:\n"
        "    assert 'already registered' in str(e), e\n"
        "    print('refused')\n"
        "else:\n"
        "    raise SystemExit('torch_boltccl kept a foreign backend')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 and "refused" in result.stdout, result.stdout + result.stderr
