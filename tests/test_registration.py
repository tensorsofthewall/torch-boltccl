import importlib

import torch.distributed as dist

import torch_boltccl


def test_backend_recognized():
    assert "boltccl" in dist.Backend.backend_list
    assert dist.Backend.backend_capability["boltccl"] == torch_boltccl.supported_devices()
    assert dist.Backend("boltccl") == "boltccl"


def test_registration_idempotent():
    importlib.reload(torch_boltccl)
    torch_boltccl.register_backend()
    torch_boltccl.register_backend()
    assert dist.Backend.backend_list.count("boltccl") == 1


# Backend selection through the normal torch.distributed API, never a silent substitute.
import subprocess
import sys

import pytest
from _results import assert_ranks_ok


def python(code, **env):
    import os

    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=dict(os.environ, **env))


def test_backend_is_unknown_until_the_package_is_imported():
    # Documented: one explicit `import torch_boltccl` registers the backend (there is no autoload entry point).
    p = python("import torch.distributed as dist\ntry:\n    dist.init_process_group('boltccl', rank=0, world_size=1, store=dist.HashStore())\nexcept Exception as e:\n    print('REFUSED', type(e).__name__, e)\n")
    assert "REFUSED" in p.stdout and "boltccl" in p.stdout.lower(), p.stdout + p.stderr  # PyTorch itself: AssertionError "Unknown backend type boltccl"


def test_missing_endpoint_fails_loudly_instead_of_falling_back():
    p = python(
        "import torch.distributed as dist, torch_boltccl, datetime\n"
        "try:\n    dist.init_process_group('boltccl', rank=0, world_size=2, store=dist.HashStore(), timeout=datetime.timedelta(seconds=5))\n"
        "except ValueError as e:\n    print('REFUSED', e)\n",
        BOLTCCL_LOCAL_ENDPOINT="",
    )
    assert "REFUSED" in p.stdout and "BOLTCCL_LOCAL_ENDPOINT" in p.stdout, p.stdout + p.stderr


@pytest.mark.parametrize("spec", ["boltccl", "cpu:boltccl"])
def test_selected_backend_is_the_boltccl_process_group(run_two_ranks, spec):
    assert_ranks_ok(run_two_ranks("_worker_registration.py", args=(spec,), extra_env={"AUTO_PORT": "1"}))
