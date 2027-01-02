"""Core selection (torch_boltccl/_loader.py). No hardware and no RDMA library is needed."""
from importlib import metadata

import pytest

import torch_boltccl
from torch_boltccl import _loader


def _host(monkeypatch, *, native_module, library):
    monkeypatch.setattr(_loader, "_has_module", lambda name: native_module if name == "_C_native" else True)
    monkeypatch.setattr(_loader, "_rdma_library_loadable", lambda: library)
    monkeypatch.delenv("TORCH_BOLTCCL_CORE", raising=False)


def test_native_core_is_used_when_present_and_the_library_loads(monkeypatch):
    _host(monkeypatch, native_module=True, library=True)
    assert _loader._choose()[0] == "native"


def test_tcp_core_without_the_rdma_library(monkeypatch):
    _host(monkeypatch, native_module=True, library=False)
    flavour, reason = _loader._choose()
    assert flavour == "tcp" and "cannot be loaded" in reason


def test_tcp_core_when_the_wheel_has_no_native_module(monkeypatch):
    _host(monkeypatch, native_module=False, library=True)
    assert _loader._choose()[0] == "tcp"


def test_forced_choices(monkeypatch):
    _host(monkeypatch, native_module=True, library=False)
    monkeypatch.setenv("TORCH_BOLTCCL_CORE", "tcp")
    assert _loader._choose() == ("tcp", "forced")
    monkeypatch.setenv("TORCH_BOLTCCL_CORE", "native")
    assert _loader._choose() == ("native", "forced")  # the import, not the choice, then fails when the library is missing
    _host(monkeypatch, native_module=False, library=True)
    monkeypatch.setenv("TORCH_BOLTCCL_CORE", "native")
    with pytest.raises(ImportError, match="no native core"):
        _loader._choose()
    monkeypatch.setenv("TORCH_BOLTCCL_CORE", "maybe")
    with pytest.raises(ImportError, match="must be unset"):
        _loader._choose()


def test_a_selected_native_core_that_fails_to_import_is_an_error_not_a_fallback(monkeypatch):
    monkeypatch.setattr(_loader, "_choose", lambda: ("native", "automatic"))

    def boom(name):
        raise ImportError("libibverbs.so.1: cannot open shared object file")

    monkeypatch.setattr(_loader.importlib, "import_module", boom)
    with pytest.raises(ImportError, match="TORCH_BOLTCCL_CORE=tcp"):
        _loader.load()


def test_the_loaded_core_is_reported():
    info = torch_boltccl.info()
    assert info["core"] in ("tcp", "native")
    assert info["core_module"] in ("torch_boltccl._C", "torch_boltccl._C_native")
    assert (info["core"] == "native") == (info["core_module"] == "torch_boltccl._C_native") or info["core_module"] == "torch_boltccl._C"
