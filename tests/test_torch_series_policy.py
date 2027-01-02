"""The torch-series policy: which PyTorch series are validated, source-compatible, the PyPI binary target or known incompatible, and what setup.py stamps on a build.
Pure Python: no extension is compiled or imported (setup.py is loaded as a module against the installed torch)."""
import importlib.util
import os
import re
import sys
import types

import pytest

from conftest import HERE

ROOT = os.path.dirname(HERE)
if not os.path.isfile(os.path.join(ROOT, "torch_boltccl", "_version.py")) or not os.path.isdir(os.path.join(ROOT, "csrc")):
    pytest.skip("the package sources are not in this copy (the release jobs strip them so the installed wheel is imported)", allow_module_level=True)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def setup_module():
    pytest.importorskip("torch")  # setup.py compiles against the installed torch and imports it
    return _load(os.path.join(ROOT, "setup.py"), "boltccl_setup_policy")


@pytest.fixture(scope="module")
def ns():
    out = {}
    exec(open(os.path.join(ROOT, "torch_boltccl", "_version.py")).read(), out)
    return out


def test_every_series_has_exactly_one_status(ns):
    lists = [set(ns["TESTED_TORCH_SERIES"]), set(ns["SOURCE_COMPATIBLE_TORCH_SERIES"]), set(ns["KNOWN_INCOMPATIBLE_TORCH_SERIES"])]
    assert sum(len(x) for x in lists) == len(set().union(*lists))
    assert ns["BINARY_TARGET_TORCH_SERIES"] not in lists[2]
    assert ns["TESTED_TORCH_VERSION"].startswith(ns["TESTED_TORCH_SERIES"][0] + ".")


def test_validated_means_run_and_the_binary_target_is_not_claimed_validated_early(ns):
    # Until a 2.14 / 2.16 build and test run is recorded, neither is validated: only 2.13.0 has been run.
    assert ns["TESTED_TORCH_SERIES"] == ("2.13",)
    assert {"2.14", "2.16"} <= set(ns["SOURCE_COMPATIBLE_TORCH_SERIES"])


def test_the_plain_version_is_the_pypi_series_and_other_series_get_a_local_version(setup_module, ns, monkeypatch):
    for series, expect in (("2.16", ns["__version__"]), ("2.14", ns["__version__"] + "+torch2.14"), ("2.13", ns["__version__"] + "+torch2.13")):
        monkeypatch.setattr(setup_module, "torch_series", lambda s=series: tuple(int(x) for x in s.split(".")))
        assert setup_module.distribution_version(ns) == expect
        major, minor = (int(x) for x in series.split("."))
        assert setup_module.torch_requirement() == f"torch>={major}.{minor},<{major}.{minor + 1}"


def test_a_known_incompatible_series_is_refused_and_an_untested_one_is_only_reported(setup_module, ns, monkeypatch, capsys):
    monkeypatch.setattr(setup_module, "torch_series", lambda: (2, 99))
    setup_module.check_torch_series(ns)  # untested: a best-effort build, reported, not refused
    assert "not tested" in capsys.readouterr().out
    monkeypatch.setattr(setup_module, "torch_series", lambda: (2, 14))
    assert "source-compatible" in (setup_module.check_torch_series(ns) and capsys.readouterr().out)
    monkeypatch.setitem(ns, "KNOWN_INCOMPATIBLE_TORCH_SERIES", ("2.14",))
    with pytest.raises(SystemExit, match="known to be incompatible"):
        setup_module.check_torch_series(ns)


def test_the_mps_schema_table_lists_only_series_read_from_torch_source():
    text = open(os.path.join(ROOT, "csrc", "c10d_mps_dispatch.cpp")).read()
    listed = re.search(r"kVerifiedSeries\[\] = \{([^}]*)\}", text).group(1)
    assert sorted(int(x) for x in listed.split(",")) == [213, 214, 216]
    assert "PyTorch 2.13 c10d schemas; running torch" not in text  # the hard-coded single-minor refusal is gone


def _import_package_with_stubs(monkeypatch, built_with, loader):
    """Execute torch_boltccl/__init__.py from the source tree with a stub loader and a stub _built_with, so no extension is touched."""
    torch = pytest.importorskip("torch")
    for name in [m for m in sys.modules if m == "torch_boltccl" or m.startswith("torch_boltccl.")]:
        monkeypatch.delitem(sys.modules, name)
    pkg_dir = os.path.join(ROOT, "torch_boltccl")
    spec = importlib.util.spec_from_file_location("torch_boltccl", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "torch_boltccl", module)
    stub_loader = types.ModuleType("torch_boltccl._loader")
    stub_loader.load = loader
    monkeypatch.setitem(sys.modules, "torch_boltccl._loader", stub_loader)
    if built_with is not None:
        stub = types.ModuleType("torch_boltccl._built_with")
        stub.TORCH_VERSION = built_with
        monkeypatch.setitem(sys.modules, "torch_boltccl._built_with", stub)
    else:
        monkeypatch.setitem(sys.modules, "torch_boltccl._built_with", None)  # an import of it raises ImportError: an installation without the file
    monkeypatch.delenv("TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH", raising=False)
    spec.loader.exec_module(module)
    return module, torch


def test_a_mismatched_binary_is_refused_before_it_is_loaded(monkeypatch):
    def loader_must_not_run():
        raise AssertionError("the extension was loaded although it was built for another torch series")

    torch = pytest.importorskip("torch")
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    other = f"{major}.{minor + 1}.0"
    with pytest.raises(ImportError, match=r"compiled against torch %s .* rebuild in this environment" % re.escape(other)):
        _import_package_with_stubs(monkeypatch, other, loader_must_not_run)


def test_without_the_recorded_version_the_check_falls_back_to_the_loaded_module(monkeypatch):
    calls = []

    class FakeC:
        @staticmethod
        def built_with_torch():
            return "2.99.0"

    def loader():
        calls.append(1)
        return FakeC, "tcp", "test"

    with pytest.raises(ImportError, match=r"compiled against torch 2\.99\.0"):
        _import_package_with_stubs(monkeypatch, None, loader)
    assert calls == [1]  # it had to be loaded to be asked


def test_an_unknown_series_disables_only_mps(monkeypatch, recwarn):
    torch = pytest.importorskip("torch")

    class FakeC:
        @staticmethod
        def built_with_torch():
            return torch.__version__

        @staticmethod
        def c_abi_version():
            return 2

        @staticmethod
        def wire_protocol_version():
            return 4

        @staticmethod
        def runtime_version():
            return "0.9.0"

        @staticmethod
        def compiled_features():
            return {"cpu": True, "cuda": False, "mps": True}

        create_backend = None

        @staticmethod
        def register_mps_dispatch():
            raise RuntimeError("torch-boltccl MPS support knows the c10d schemas of PyTorch 2.13, 2.14 and 2.16 only")

    # the real package may already own the "boltccl" backend name in this process: hide it and make registration a no-op for this second execution
    import torch.distributed as dist

    monkeypatch.setattr(dist.Backend, "backend_list", [b for b in dist.Backend.backend_list if b != "boltccl"])
    monkeypatch.setattr(dist.Backend, "register_backend", staticmethod(lambda *a, **k: None))
    module, _ = _import_package_with_stubs(monkeypatch, None, lambda: (FakeC, "tcp", "test"))
    assert module.supported_devices() == ["cpu"]
    assert module.info()["mps_unavailable_reason"]
    assert [w for w in recwarn if "MPS tensors are not served" in str(w.message)]


def test_the_linux_wheel_build_pins_the_cuda_toolkit_of_each_torch_series():
    """The toolkit the wheel is compiled with follows the CUDA runtime of the torch series (13.0 for 2.13 and 2.14, 13.2 for 2.16); an undefined series is refused, not guessed."""
    text = open(os.path.join(ROOT, "tools", "ci", "linux_wheel.sh")).read()
    case = text[text.index('case "${TORCH_VERSION'):text.index("esac")]
    assert re.search(r"2\.13\.\*\|2\.14\.\*\)[^\n]*cuda-nvcc-13-0-13\.0\.\d+-1", case)
    assert re.search(r"2\.16\.\*\)[^\n]*cuda-nvcc-13-2-13\.2\.\d+-1[^\n]*cuda-cudart-devel-13-2-13\.2\.\d+-1[^\n]*cuda-driver-devel-13-2-13\.2\.\d+-1", case)
    assert "exit 1" in case and "no CUDA toolkit is defined" in case
    assert "/usr/local/cuda-$CUDA_DIR/bin" in text and "/usr/local/cuda-13.0/bin" not in text
