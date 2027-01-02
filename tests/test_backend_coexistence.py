"""Who owns the c10d backend name "boltccl" when two providers could register it (torch-boltccl, vllm-boltccl's own native module).

Every case runs in a fresh interpreter, because the registry is per process and cannot be unregistered. vllm-boltccl itself is not imported here: its side of
the contract (VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl imports torch_boltccl first and then accepts the registered name; the native mode refuses a name that
torch_boltccl registered) is tested in that repository. These tests pin what this package promises a consumer.
"""
import subprocess
import sys

PRELUDE = "import torch.distributed as dist\n"
FOREIGN = "dist.Backend.register_backend('boltccl', lambda store, rank, size, timeout: None, devices=['cpu'])\n"


def run(code):
    return subprocess.run([sys.executable, "-c", PRELUDE + code], capture_output=True, text=True, timeout=120)


def test_torch_boltccl_first_then_a_consumer_recalling_register_backend_is_idempotent():
    # what vllm-boltccl does in its torch-boltccl mode: import this package (it registers itself), then call its own register_backend, which returns at once
    p = run("import torch_boltccl\n"
            "assert dist.Backend.backend_list.count('boltccl') == 1\n"
            "torch_boltccl.register_backend(); torch_boltccl.register_backend()\n"
            "import torch_boltccl as again; again.register_backend()\n"
            "assert dist.Backend.backend_list.count('boltccl') == 1\n"
            "print('OK')\n")
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr


def test_reload_of_the_package_keeps_its_ownership():
    p = run("import importlib, torch_boltccl\n"
            "importlib.reload(torch_boltccl)\n"
            "torch_boltccl.register_backend()\n"
            "assert dist.Backend.backend_list.count('boltccl') == 1\n"
            "print('OK')\n")
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr


def test_a_foreign_provider_first_makes_the_import_refuse_instead_of_keeping_the_foreign_backend():
    p = run(FOREIGN + "try:\n    import torch_boltccl\nexcept RuntimeError as e:\n    print('REFUSED', e)\n"
            "else:\n    print('ACCEPTED')\n")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "REFUSED" in p.stdout and "ACCEPTED" not in p.stdout, p.stdout
    assert 'a c10d backend named "boltccl" was already registered' in p.stdout
    assert "VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl" in p.stdout  # the message names the supported way out


def test_the_refusal_leaves_the_foreign_registration_untouched():
    p = run(FOREIGN + "before = dict(dist.Backend._plugins)\n"
            "try:\n    import torch_boltccl\nexcept RuntimeError:\n    pass\n"
            "assert dict(dist.Backend._plugins) == before\nassert dist.Backend.backend_list.count('boltccl') == 1\nprint('OK')\n")
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr


def test_register_backend_called_explicitly_after_a_foreign_provider_is_refused_too():
    # the only ownership record is this package's own flag: without it, a registered name is somebody else's
    p = run("import torch_boltccl\nimport torch_boltccl as m\nm._registered_here = False  # what a process would look like if it had not registered here\n"
            "try:\n    m.register_backend()\nexcept RuntimeError as e:\n    print('REFUSED')\nelse:\n    print('ACCEPTED')\n")
    assert "REFUSED" in p.stdout, p.stdout + p.stderr
