"""Torch-BoltCCL (formerly torch-tbccl): out-of-tree PyTorch distributed backend over the BoltCCL runtime."""
import torch  # noqa: F401  (must load libtorch before the native module)
import torch.distributed as _dist

import os as _os
import re as _re

from . import _legacy_env

_legacy_env.reject_legacy_environment()  # before anything reads the environment: old names are refused, never ignored

from . import _loader


def _series(version: str) -> str:
    m = _re.match(r"(\d+)\.(\d+)", version)
    return f"{m.group(1)}.{m.group(2)}" if m else version


def _refuse_torch_mismatch(built_version: str) -> None:
    built, running = _series(built_version), _series(torch.__version__)
    if built != running and _os.environ.get("TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH") != "1":
        from ._version import BINARY_TARGET_TORCH_SERIES, SOURCE_COMPATIBLE_TORCH_SERIES, TESTED_TORCH_SERIES, __version__

        raise ImportError(
            f"torch-boltccl was compiled against torch {built_version} but torch {torch.__version__} is installed. The extension uses torch's C++ "
            f"headers (c10d, ATen), which have no stable ABI across minor series ({built} != {running}), so a binary only runs on the series it was built for. "
            f"Use a wheel built for torch {running} (a GitHub release asset, version {__version__}+torch{running}, if one is published) or rebuild in this environment against the "
            "installed torch, which leaves torch as it is: BOLTCCL_ROOT=<installed boltccl prefix> pip install --no-build-isolation --no-deps --force-reinstall . "
            f"(from a torch-boltccl checkout). Validated torch series: {', '.join(TESTED_TORCH_SERIES)}; source-compatible, not yet validated: "
            f"{', '.join(SOURCE_COMPATIBLE_TORCH_SERIES) or 'none'}; the PyPI wheel is built for {BINARY_TARGET_TORCH_SERIES}. "
            "(TORCH_BOLTCCL_ALLOW_TORCH_MISMATCH=1 skips this check at your own risk and can crash.)"
        )


# setup.py records the torch it compiled against in _built_with.py, so a mismatched binary is refused BEFORE it is loaded (loading it could fail with a raw
# undefined-symbol error, or worse). The check after loading, below, covers an installation without that file.
try:
    from ._built_with import TORCH_VERSION as _BUILT_WITH
except ImportError:
    _BUILT_WITH = None
if _BUILT_WITH is not None:
    _refuse_torch_mismatch(_BUILT_WITH)

_C, _CORE_FLAVOUR, _CORE_REASON = _loader.load()  # the compiled core: see _loader.py (native-capable or TCP-only module)
from ._version import (
    BINARY_TARGET_TORCH_SERIES,
    KNOWN_INCOMPATIBLE_TORCH_SERIES,
    SOURCE_COMPATIBLE_TORCH_SERIES,
    SUPPORTED_C_ABI,
    TESTED_TORCH_SERIES,
    TESTED_TORCH_VERSION,
    TESTED_WIRE_PROTOCOL,
    __version__,
)


def built_with_torch() -> str:
    """The torch version (from its headers) this extension was compiled against."""
    return _C.built_with_torch()


def _check_torch_abi() -> None:
    _refuse_torch_mismatch(_C.built_with_torch())


def _check_boltccl_abi() -> None:
    abi, wire = _C.c_abi_version(), _C.wire_protocol_version()
    if abi not in SUPPORTED_C_ABI:
        raise ImportError(
            f"torch-boltccl {__version__} supports libboltccl C ABI {list(SUPPORTED_C_ABI)} but this build was compiled against C ABI {abi} "
            f"(libboltccl {_C.runtime_version()}). Rebuild torch-boltccl against a compatible BoltCCL prefix: BOLTCCL_ROOT=<prefix> pip install --no-build-isolation ."
        )
    if wire not in TESTED_WIRE_PROTOCOL:
        import warnings

        warnings.warn(
            f"torch-boltccl was built against libboltccl wire protocol {wire}; only {list(TESTED_WIRE_PROTOCOL)} has been tested. Ranks must all use the same wire protocol.",
            stacklevel=2,
        )


_check_torch_abi()
_check_boltccl_abi()
_MPS_UNAVAILABLE = None  # the reason MPS tensors are not served by this installation, or None
if hasattr(_C, "register_mps_dispatch"):
    try:
        _C.register_mps_dispatch()  # refuses when this torch's c10d schemas are not ones the MPS shim knows; only MPS is affected, CPU and CUDA are not
    except Exception as _e:  # noqa: BLE001  (a c10::Error surfaces as RuntimeError)
        import warnings as _warnings

        _MPS_UNAVAILABLE = str(_e)
        _warnings.warn(f"torch-boltccl: MPS tensors are not served by this installation (CPU and CUDA are unaffected): {_e}", RuntimeWarning, stacklevel=2)

BACKEND_NAME = "boltccl"


def runtime_version() -> str:
    """Version of the BoltCCL runtime linked into this build."""
    return _C.runtime_version()


def c_abi_version() -> int:
    """libboltccl C ABI version this build was compiled against."""
    return _C.c_abi_version()


def wire_protocol_version() -> int:
    """libboltccl Communicator wire-protocol version this build speaks (all ranks of a group must agree)."""
    return _C.wire_protocol_version()


def info() -> dict:
    """One dict describing this installation (versions of every layer, devices, where it was loaded from); `python -m torch_boltccl.info` prints it."""
    import platform

    return {
        "torch_boltccl": __version__,
        "location": _os.path.dirname(_os.path.abspath(__file__)),
        "torch_running": torch.__version__,
        "torch_built_with": built_with_torch(),
        "torch_tested": list(TESTED_TORCH_SERIES),
        "torch_source_compatible": list(SOURCE_COMPATIBLE_TORCH_SERIES),
        "torch_binary_target": BINARY_TARGET_TORCH_SERIES,
        "libboltccl": runtime_version(),
        "core": _CORE_FLAVOUR,
        "core_module": _C.__name__,
        "core_selection": _CORE_REASON,
        "c_abi": c_abi_version(),
        "wire_protocol": wire_protocol_version(),
        "devices": supported_devices(),
        "cuda_runtime_torch": torch.version.cuda,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "backend": BACKEND_NAME,
        "registered": BACKEND_NAME in _dist.Backend.backend_list,
        "mps_unavailable_reason": _MPS_UNAVAILABLE,
    }


def compiled_features() -> dict:
    """Devices this build can serve, e.g. {"cpu": True, "cuda": False, "mps": False}."""
    features = dict(_C.compiled_features())
    if _MPS_UNAVAILABLE is not None:
        features["mps"] = False
    return features


def supported_devices() -> list:
    return [d for d in ("cpu", "cuda", "mps") if compiled_features().get(d)]


def trace_enabled() -> bool:
    """True when per-collective timeline recording is on (TORCH_BOLTCCL_TRACE=1 or trace_set_enabled)."""
    return _C.trace_enabled()


def trace_set_enabled(on: bool) -> None:
    _C.trace_set_enabled(bool(on))


def trace_reset() -> None:
    """Drop recorded events. Call only with no collectives in flight."""
    _C.trace_reset()


def trace_now_ns() -> int:
    """The clock trace events are stamped with, for correlating application-side events."""
    return _C.trace_now_ns()


def trace_events() -> list:
    """Per-collective events (dicts) with this process's monotonic nanosecond stamps; never compare
    stamps across machines. complete_ns/wait_* are 0 until they happen."""
    return list(_C.trace_events())


_registered_here = globals().get("_registered_here", False)  # True once this module registered the backend in this process; survives importlib.reload


def register_backend() -> None:
    """Register "boltccl" with torch.distributed. Idempotent. A "boltccl" registered by another provider (vllm-boltccl in its native mode, imported first) is refused, never silently kept."""
    global _registered_here
    if BACKEND_NAME in _dist.Backend.backend_list:
        if _registered_here:
            return
        raise RuntimeError(
            'torch-boltccl: a c10d backend named "boltccl" was already registered in this process by another provider (vllm-boltccl imported first?). '
            "Only one provider can own the name; use one package per process, or set VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl so that vllm-boltccl imports this package first."
        )
    _dist.Backend.register_backend(BACKEND_NAME, _C.create_backend, devices=supported_devices())
    _registered_here = True


register_backend()

__all__ = [
    "__version__",
    "SUPPORTED_C_ABI",
    "TESTED_WIRE_PROTOCOL",
    "TESTED_TORCH_VERSION",
    "TESTED_TORCH_SERIES",
    "SOURCE_COMPATIBLE_TORCH_SERIES",
    "BINARY_TARGET_TORCH_SERIES",
    "KNOWN_INCOMPATIBLE_TORCH_SERIES",
    "built_with_torch",
    "BACKEND_NAME",
    "runtime_version",
    "c_abi_version",
    "wire_protocol_version",
    "info",
    "compiled_features",
    "supported_devices",
    "register_backend",
    "trace_enabled",
    "trace_set_enabled",
    "trace_reset",
    "trace_events",
    "trace_now_ns",
]
