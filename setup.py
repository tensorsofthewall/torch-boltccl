"""Build torch_boltccl._C against an INSTALLED BoltCCL prefix (BOLTCCL_ROOT).

Never reaches into the BoltCCL source tree: only <BOLTCCL_ROOT>/include/boltccl
and the installed library are used.
"""
import glob
import os
import re
import shlex
import sys

from setuptools import setup

HERE = os.path.dirname(os.path.abspath(__file__))


def fail(msg):
    sys.exit(f"torch-boltccl: {msg}")


try:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CppExtension
except ImportError as e:  # an isolated build (pip/uv without --no-build-isolation) has no torch: say what to do instead of a bare traceback
    fail(f"PyTorch cannot be imported ({e}). torch-boltccl compiles against the torch that is installed, so it is built without build isolation "
         "(uv pip install --no-build-isolation) from a checkout, with BOLTCCL_ROOT pointing at an installed BoltCCL prefix; see docs/getting-started/install.md. "
         "Published releases are prebuilt wheels: there is no source distribution.")


def long_description():
    """README.md with its relative references made absolute (tools/pypi_readme.py): this text becomes the PyPI page of the prebuilt wheel."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("pypi_readme", os.path.join(HERE, "tools", "pypi_readme.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.long_description(__import__("pathlib").Path(HERE))


def version_info():
    ns = {}
    exec(open(os.path.join(HERE, "torch_boltccl", "_version.py")).read(), ns)  # plain constants; importing the package would need the extension
    return ns


def torch_series():
    """(major, minor) of the torch this extension is compiled against."""
    m = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return (int(m.group(1)), int(m.group(2))) if m else fail(f"cannot read the torch version {torch.__version__!r}")


def check_torch_series(ns):
    """Policy for the torch this build compiles against (torch_boltccl/_version.py): refuse a known-incompatible series, say so for one that is validated, source-compatible or
    untested. Nothing here replaces or changes the installed torch."""
    series = "%d.%d" % torch_series()
    if series in ns["KNOWN_INCOMPATIBLE_TORCH_SERIES"]:
        fail(f"torch {torch.__version__} (series {series}) is known to be incompatible with torch-boltccl {ns['__version__']}; see docs/reference/framework-compatibility.md")
    if series in ns["TESTED_TORCH_SERIES"]:
        status = "validated"
    elif series in ns["SOURCE_COMPATIBLE_TORCH_SERIES"]:
        status = "source-compatible (the sources compile against its headers; a build and test run is not recorded)"
    else:
        status = "not tested (best effort: the build may fail, and the result is not validated)"
    print(f"torch-boltccl: building against torch {torch.__version__}: series {series} is {status}")
    return series


def distribution_version(ns):
    """The PyPI wheel targets one torch series (BINARY_TARGET_TORCH_SERIES) and carries the plain version. A build against any other series gets a PEP 440 local version
    (0.4.0+torch2.14), so it cannot be mistaken for the PyPI wheel, cannot be uploaded to PyPI (which rejects local versions), and cannot be picked by pip from an index."""
    series = "%d.%d" % torch_series()
    return ns["__version__"] if series == ns["BINARY_TARGET_TORCH_SERIES"] else f"{ns['__version__']}+torch{series}"


def torch_requirement():
    major, minor = torch_series()
    return f"torch>={major}.{minor},<{major}.{minor + 1}"


def check_compatibility(root, inc):
    """Refuse a BoltCCL prefix whose C ABI this package does not support (the extension is linked statically, so the headers decide what runs)."""
    ns = version_info()
    hdr = os.path.join(inc, "boltccl", "boltccl.h")
    m = os.path.isfile(hdr) and re.search(r"#\s*define\s+BOLTCCL_C_ABI_VERSION\s+(\d+)", open(hdr).read())
    if not m:
        fail(f"{hdr} does not define BOLTCCL_C_ABI_VERSION; {root} is not a BoltCCL prefix this package can build against (needs BoltCCL >= 0.6.0)")
    abi = int(m.group(1))
    if abi not in ns["SUPPORTED_C_ABI"]:
        fail(f"the BoltCCL prefix {root} has C ABI {abi}; torch-boltccl {ns['__version__']} supports C ABI {list(ns['SUPPORTED_C_ABI'])}. "
             "Point BOLTCCL_ROOT at a compatible prefix (or use a torch-boltccl release that supports this ABI).")
    w = re.search(r"kWireProtocolVersion\s*=\s*(\d+)", open(os.path.join(inc, "boltccl", "rank_directory.hpp")).read())
    if w and int(w.group(1)) not in ns["TESTED_WIRE_PROTOCOL"]:
        print(f"torch-boltccl: warning: wire protocol {w.group(1)} of this prefix has not been tested (tested: {list(ns['TESTED_WIRE_PROTOCOL'])})")
    return abi, int(w.group(1)) if w else None


def find_boltccl(env="BOLTCCL_ROOT"):
    root = os.environ.get(env)
    if not root:
        fail(f"{env} is not set. Point it at an installed BoltCCL prefix, e.g.\n"
             "  BOLTCCL_ROOT=/path/to/boltccl-install uv pip install -e . --no-build-isolation")
    root = os.path.abspath(root)
    inc = os.path.join(root, "include")
    if not os.path.isfile(os.path.join(inc, "boltccl", "communicator.hpp")):
        fail(f"{inc}/boltccl/communicator.hpp not found; BOLTCCL_ROOT is not an installed BoltCCL prefix")

    abi, wire = check_compatibility(root, inc)

    libs = []
    for libdir in ("lib", "lib64"):
        for name in ("libboltccl.so", "libboltccl.dylib", "libboltccl.a"):
            p = os.path.join(root, libdir, name)
            if os.path.isfile(p):
                libs.append(p)
        if libs:
            break
    if not libs:
        fail(f"no libboltccl.(so|dylib|a) under {root}/lib or lib64")

    version = "unknown"
    for f in glob.glob(os.path.join(root, "lib*", "cmake", "BoltCCL", "BoltCCLConfigVersion.cmake")):
        m = re.search(r'set\(PACKAGE_VERSION "([^"]+)"\)', open(f).read())
        if m:
            version = m.group(1)
    cuda_lib = None
    for libdir in ("lib", "lib64"):
        p = os.path.join(root, libdir, "libboltccl_cuda.a")
        if os.path.isfile(p):
            cuda_lib = p
    return root, inc, libs[0], version, cuda_lib, {"version": version, "c_abi": abi, "wire_protocol": wire}


def exported_link_args(root, lib):
    """What a static BoltCCL needs from the system, as its pkg-config file exports it (``Libs.private``): a build with the native Verbs transport
    adds libibverbs (Linux) or librdma (macOS), a TCP-only build adds neither. A shared libboltccl records its own dependencies, so nothing is
    added for one. ``Requires.private`` is not followed. Returns (library names, library directories, other linker arguments)."""
    libraries, library_dirs, other = [], [], []
    if not lib.endswith(".a"):
        return libraries, library_dirs, other
    for pc in sorted(glob.glob(os.path.join(root, "lib*", "pkgconfig", "boltccl.pc"))):
        m = re.search(r"^Libs\.private:(.*)$", open(pc).read(), re.M)
        for arg in shlex.split(m.group(1)) if m else []:
            if "${" in arg:
                fail(f"{pc}: Libs.private uses a pkg-config variable ({arg}), which this setup.py does not expand")
            if arg.startswith("-l"):
                libraries.append(arg[2:])
            elif arg.startswith("-L"):
                library_dirs.append(arg[2:])
            else:
                other.append(arg)
        break
    return libraries, library_dirs, other


def find_cudart():
    """Headers from a CUDA toolkit (CUDA_HOME); the runtime library from the copy torch
    itself ships/loads when present, so there is exactly one cudart in the process."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    if torch.version.cuda is None:
        return None
    site = os.path.dirname(os.path.dirname(torch.__file__))
    pip_inc = pip_lib = None
    for inc in sorted(glob.glob(os.path.join(site, "nvidia", "cu*", "include"))):
        libdir = os.path.join(os.path.dirname(inc), "lib")
        if glob.glob(os.path.join(libdir, "libcudart.so*")):
            pip_inc, pip_lib = inc, libdir
    inc = None
    for cand in (os.path.join(CUDA_HOME, "include") if CUDA_HOME else None, pip_inc):
        if cand and os.path.isfile(os.path.join(cand, "crt", "host_defines.h")):
            inc = cand
            break
    libdir = pip_lib or (os.path.join(CUDA_HOME, "lib64") if CUDA_HOME else None)
    return (inc, libdir) if inc and libdir else None


def make_extension(ext_name, env, require_native):
    root, inc, lib, boltccl_version, cuda_lib, facts = find_boltccl(env)
    print(f"torch-boltccl: {ext_name}: using BoltCCL {boltccl_version} from {root} ({os.path.basename(lib)})")

    include_dirs = [inc]
    library_dirs = []
    libraries = []
    objects = [lib]
    macros = [("TORCH_BOLTCCL_LINKED_BOLTCCL_VERSION", f'"{boltccl_version}"')]
    link_args = ["-pthread"]

    cudart = find_cudart() if cuda_lib else None
    if cuda_lib and cudart:
        cuda_inc, cuda_libdir = cudart
        print(f"torch-boltccl: CUDA enabled (boltccl_cuda + cudart from {cuda_libdir})")
        include_dirs.append(cuda_inc)
        library_dirs.append(cuda_libdir)
        cudart_so = sorted(glob.glob(os.path.join(cuda_libdir, "libcudart.so.*")))[0]
        objects = [cuda_lib, lib]  # boltccl_cuda depends on boltccl
        libraries += ["c10_cuda", "torch_cuda"]
        # The runtime path must not name the build directory: relative to the installed package when cudart comes from the pip nvidia/ tree next to it
        # (the layout every torch wheel uses), else the absolute system CUDA directory. The extension is linked by distutils with an argument list, no shell, so `$ORIGIN` is literal.
        site = os.path.dirname(os.path.dirname(__import__("torch").__file__))
        if os.path.commonpath([cuda_libdir, site]) == site:
            rpath = "$ORIGIN/" + os.path.relpath(cuda_libdir, os.path.join(site, "torch_boltccl"))
        else:
            rpath = cuda_libdir
        link_args += [f"-Wl,-rpath,{rpath}", cudart_so]
        macros.append(("TORCH_BOLTCCL_WITH_CUDA", "1"))
        facts["cuda"] = True
    else:
        facts["cuda"] = False
        print("torch-boltccl: CUDA disabled (needs BoltCCL's boltccl_cuda component and a CUDA-enabled torch)")

    # After the static BoltCCL libraries on the link line, which is where distutils puts `libraries`.
    extra_libraries, extra_library_dirs, extra_args = exported_link_args(root, lib)
    libraries += extra_libraries
    native_core = any(l in ("ibverbs", "rdma") for l in extra_libraries)
    if require_native is not None and native_core != require_native:
        fail(f"{env} ({root}) {'includes' if native_core else 'lacks'} the native Verbs transport, but it is the prefix for the {'native' if require_native else 'TCP-only'} core")
    facts["native"] = native_core
    if native_core:
        macros.append(("TORCH_BOLTCCL_CORE_NATIVE", "1"))
    library_dirs += extra_library_dirs
    link_args += extra_args

    sanitize = os.environ.get("TORCH_BOLTCCL_SANITIZE")  # e.g. "address,undefined" or "thread"
    compile_args = ["-O1", "-g", "-fno-omit-frame-pointer", f"-fsanitize={sanitize}"] if sanitize else ["-O2"]
    # Keep the build machine's directory layout out of the binary (assert/__FILE__ strings): sources, the torch headers and the BoltCCL prefix get neutral prefixes.
    _torch_dir = os.path.dirname(os.path.abspath(__import__("torch").__file__))
    compile_args += [f"-ffile-prefix-map={HERE}=torch-boltccl", f"-ffile-prefix-map={_torch_dir}=torch", f"-ffile-prefix-map={root}=boltccl-prefix",
                     f"-ffile-prefix-map={__import__('sysconfig').get_paths()['include']}=python"]
    if sanitize:
        link_args.append(f"-fsanitize={sanitize}")
        print(f"torch-boltccl: sanitizer build ({sanitize})")

    sources = sorted(glob.glob(os.path.join("csrc", "*.cpp")))
    if sys.platform == "darwin":
        link_args.append("-Wl,-S")  # no debug map: ld would record the absolute path of every object file in the build directory
        if torch.backends.mps.is_built():
            # PyTorch MPS tensors: the c10d MPS dispatch shim and the Objective-C++ tensor adapter (macOS only; Linux never compiles an .mm). The Metal framework is a system library.
            sources += sorted(glob.glob(os.path.join("csrc", "*.mm")))
            link_args += ["-framework", "Metal", "-framework", "Foundation"]
            macros.append(("TORCH_BOLTCCL_WITH_MPS", "1"))
            print("torch-boltccl: MPS enabled (Objective-C++ adapter + c10d MPS dispatch)")
        else:
            print("torch-boltccl: MPS disabled (this torch was not built with MPS)")

    ext = CppExtension(
        name=f"torch_boltccl.{ext_name}",
        sources=sources,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_objects=objects,
        define_macros=macros,
        extra_compile_args=compile_args + ["-Wall"],
        extra_link_args=link_args,
    )

    return ext, facts


def check_core_consistency(tcp, native):
    """The two cores of one wheel (torch_boltccl._C and _C_native) must come from the same BoltCCL release and build configuration, apart from the native transport:
    torch_boltccl/_loader.py swaps one for the other at import time, so any other difference would change behaviour with the host's RDMA library.
    ``tcp`` and ``native`` are the facts dicts of make_extension."""
    for key, label in ("version", "BoltCCL version"), ("c_abi", "C ABI"), ("wire_protocol", "wire protocol"), ("cuda", "CUDA support"):
        if tcp[key] != native[key]:
            fail(f"the TCP-only core and the native core were built against different BoltCCL {label}s ({tcp[key]!r} in BOLTCCL_ROOT, {native[key]!r} in BOLTCCL_NATIVE_ROOT); "
                 "build both prefixes from the same BoltCCL commit with the same options (only --native differs)")


def build_extensions():
    # With BOLTCCL_NATIVE_ROOT unset, _C is built against whatever BOLTCCL_ROOT holds (a TCP-only or a native prefix).
    native_root = os.environ.get("BOLTCCL_NATIVE_ROOT")
    ext, facts = make_extension("_C", "BOLTCCL_ROOT", require_native=False if native_root else None)
    extensions = [ext]
    if native_root:
        # A second extension linked against a BoltCCL with the native Verbs transport; torch_boltccl/_loader.py chooses between the two at import time.
        native_ext, native_facts = make_extension("_C_native", "BOLTCCL_NATIVE_ROOT", require_native=True)
        check_core_consistency(facts, native_facts)
        extensions.append(native_ext)
    return extensions


if __name__ == "__main__":  # setuptools runs setup.py under this name; importing it (the tests do) builds nothing
    _ns = version_info()
    check_torch_series(_ns)
    with open(os.path.join(HERE, "torch_boltccl", "_built_with.py"), "w") as _f:  # read by torch_boltccl/__init__.py before the extension is loaded
        _f.write(f"# Generated by setup.py: the torch this build compiled against.\nTORCH_VERSION = {torch.__version__!r}\n")
    setup(
        version=distribution_version(_ns),
        install_requires=[torch_requirement()],
        ext_modules=build_extensions(),
        cmdclass={"build_ext": BuildExtension},
        long_description=long_description(),
        long_description_content_type="text/markdown",
    )
