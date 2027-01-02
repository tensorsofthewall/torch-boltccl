"""Choose the compiled core of this installation: the build with the experimental native RDMA transport, or the TCP-only build.

A wheel can carry two extension modules, ``_C`` (statically linked against a TCP-only BoltCCL, no dependency beyond the system C++ runtime) and
``_C_native`` (statically linked against a BoltCCL built with the native Verbs transport). The native one needs the system RDMA library at load time
(``libibverbs.so.1`` on Linux, ``/usr/lib/librdma.dylib`` on macOS), so it can only be loaded where that library exists. Nothing in BoltCCL is changed
by this: the native module has exactly the behaviour of the BoltCCL native-preferred default profile (native only when a Thunderbolt-RDMA device is
published and the peer agrees, otherwise TCP), and the TCP-only module has exactly the behaviour of an ordinary TCP build.

Rules, in order:

1. ``TORCH_BOLTCCL_CORE=tcp`` selects the TCP-only module, ``TORCH_BOLTCCL_CORE=native`` requires the native one (a missing module or library is an ImportError).
2. Otherwise the native module is used when it is present in the wheel **and** the system RDMA library can be loaded.
3. Otherwise the TCP-only module is used.

Once the native module has been selected, any failure to import it is raised: it is never replaced silently by the TCP-only module.
"""
import ctypes
import importlib
import importlib.util
import os
import sys

_FORCE = "TORCH_BOLTCCL_CORE"


def _rdma_library_name() -> str:
    return "/usr/lib/librdma.dylib" if sys.platform == "darwin" else "libibverbs.so.1"


def _rdma_library_loadable() -> bool:
    try:
        ctypes.CDLL(_rdma_library_name())
    except OSError:
        return False
    return True


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(f"{__package__}.{name}") is not None


def _choose():
    force = os.environ.get(_FORCE, "").strip().lower()
    if force not in ("", "tcp", "native"):
        raise ImportError(f"{_FORCE} must be unset, 'tcp' or 'native', not {force!r}")
    have_native = _has_module("_C_native")
    if force == "native":
        if not have_native:
            raise ImportError("this torch-boltccl installation has no native core (_C_native): it was built without a native BoltCCL")
        return "native", "forced"
    if force == "tcp":
        return "tcp", "forced"
    if have_native and _rdma_library_loadable():
        return "native", "automatic"
    if have_native:
        return "tcp", f"automatic: {_rdma_library_name()} cannot be loaded on this host"
    return "tcp", "automatic: this installation has no native core"


def load():
    """Import and return ``(module, flavour, reason)``; ``flavour`` is ``"native"`` when the linked BoltCCL has the native transport, else ``"tcp"``."""
    flavour, reason = _choose()
    name = "_C_native" if flavour == "native" else "_C"
    try:
        module = importlib.import_module(f"{__package__}.{name}")
    except ImportError as exc:
        if flavour == "native":
            raise ImportError(f"the native core of torch-boltccl could not be imported ({exc}); set {_FORCE}=tcp to use the TCP-only core") from exc
        raise
    has_native = bool(getattr(module, "core_has_native", lambda: False)())
    if flavour == "native" and not has_native:
        raise ImportError("torch_boltccl._C_native was not built against a BoltCCL with the native transport; the installation is inconsistent")
    return module, ("native" if has_native else "tcp"), reason
