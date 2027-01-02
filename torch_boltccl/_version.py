__version__ = "0.4.0"

# How torch-boltccl relates to PyTorch. The compiled extension includes torch's C++ headers (c10d, ATen), which carry no stable ABI, so one binary belongs to exactly one torch
# minor series: torch_boltccl refuses to import when the running torch's major.minor differs from the one recorded at build time (the message says how to rebuild), and setup.py
# writes the torch requirement of the wheel from the series it compiles against. The four lists below are the whole policy; docs/reference/framework-compatibility.md explains them.
#
# Validated: built and the test suite run on this series.
TESTED_TORCH_SERIES = ("2.13",)

# Source-compatible, not yet validated: the extension sources compile (-fsyntax-only) against this series' headers; a build and a test run are pending. Move a series into
# TESTED_TORCH_SERIES only after they ran.
SOURCE_COMPATIBLE_TORCH_SERIES = ("2.14", "2.16")

# The one series the PyPI wheel is built against (requirement torch>=2.16,<2.17). Wheels for other series are GitHub release assets with a local version (0.4.0+torch2.14) or a source
# build against the installed torch.
BINARY_TARGET_TORCH_SERIES = "2.16"

# Series known not to work (none identified so far). A build against one is refused.
KNOWN_INCOMPATIBLE_TORCH_SERIES = ()

# The exact release the validated series was run with.
TESTED_TORCH_VERSION = "2.13.0"

# libboltccl compatibility, checked when the extension is BUILT (setup.py reads the installed headers) and again at import. libboltccl is linked statically, so the
# runtime that executes is always the one the wheel was built against; these ranges say which installed prefixes a build accepts. C ABI: the numbered, frozen
# C interface; wire protocol: what two ranks (possibly built against different prefixes) must agree on at connection time.
SUPPORTED_C_ABI = (2,)
TESTED_WIRE_PROTOCOL = (4,)
