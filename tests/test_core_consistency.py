"""The TCP-only core (torch_boltccl._C) and the native core (_C_native) of one wheel are built by setup.py against two BoltCCL prefixes. torch_boltccl/_loader.py picks one
of them at import time depending on the host's RDMA library, so the two prefixes must differ only in the native transport: same BoltCCL release, C ABI, wire protocol and
CUDA support. setup.py refuses anything else at build time; the prefixes here are synthetic (headers and empty archives), so nothing is compiled."""
import importlib.util
import os

import pytest

from conftest import HERE

SETUP = os.path.join(os.path.dirname(HERE), "setup.py")


@pytest.fixture(scope="module")
def setup_module():
    spec = importlib.util.spec_from_file_location("boltccl_setup_under_test", SETUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # importing it must not build or configure anything
    return module


def make_prefix(path, *, version="0.9.0", abi=2, wire=4, native=False, cuda=False):
    (path / "include" / "boltccl").mkdir(parents=True)
    (path / "include" / "boltccl" / "communicator.hpp").write_text("")
    (path / "include" / "boltccl" / "boltccl.h").write_text(f"#define BOLTCCL_C_ABI_VERSION {abi}u\n")
    (path / "include" / "boltccl" / "rank_directory.hpp").write_text(f"constexpr int kWireProtocolVersion = {wire};\n")
    (path / "lib" / "cmake" / "BoltCCL").mkdir(parents=True)
    (path / "lib" / "cmake" / "BoltCCL" / "BoltCCLConfigVersion.cmake").write_text(f'set(PACKAGE_VERSION "{version}")\n')
    (path / "lib" / "pkgconfig").mkdir()
    (path / "lib" / "pkgconfig" / "boltccl.pc").write_text(f"Libs.private: -lpthread{' -libverbs' if native else ''}\n")
    (path / "lib" / "libboltccl.a").write_text("")
    if cuda:
        (path / "lib" / "libboltccl_cuda.a").write_text("")
    return str(path)


def build(setup_module, monkeypatch, tcp, native):
    monkeypatch.setenv("BOLTCCL_ROOT", tcp)
    monkeypatch.setenv("BOLTCCL_NATIVE_ROOT", native)
    return setup_module.build_extensions()


def test_setup_py_builds_nothing_when_imported(setup_module):
    assert callable(setup_module.build_extensions)


def test_a_consistent_pair_builds_both_cores(setup_module, monkeypatch, tmp_path):
    exts = build(setup_module, monkeypatch, make_prefix(tmp_path / "tcp"), make_prefix(tmp_path / "native", native=True))
    assert [e.name for e in exts] == ["torch_boltccl._C", "torch_boltccl._C_native"]
    assert ("TORCH_BOLTCCL_CORE_NATIVE", "1") in exts[1].define_macros and ("TORCH_BOLTCCL_CORE_NATIVE", "1") not in exts[0].define_macros


@pytest.mark.parametrize("field, label", [({"version": "0.9.1"}, "BoltCCL version"), ({"wire": 5}, "wire protocol")])
def test_prefixes_of_different_releases_are_refused(setup_module, monkeypatch, tmp_path, field, label):  # an unsupported C ABI is refused earlier, per prefix (test_clean_install)
    with pytest.raises(SystemExit) as e:
        build(setup_module, monkeypatch, make_prefix(tmp_path / "tcp"), make_prefix(tmp_path / "native", native=True, **field))
    assert label in str(e.value) and "different" in str(e.value)


def test_a_cuda_core_next_to_a_cpu_only_core_is_refused(setup_module, monkeypatch, tmp_path):
    facts = {"version": "0.9.0", "c_abi": 2, "wire_protocol": 4, "cuda": True}
    with pytest.raises(SystemExit) as e:
        setup_module.check_core_consistency(facts, dict(facts, cuda=False))
    assert "CUDA support" in str(e.value)


def test_the_native_prefix_must_really_be_native(setup_module, monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as e:
        build(setup_module, monkeypatch, make_prefix(tmp_path / "tcp"), make_prefix(tmp_path / "other"))
    assert "lacks the native Verbs transport" in str(e.value)
