#!/usr/bin/env python3
"""Check that compatibility.json agrees with torch_boltccl/_version.py and pyproject.toml.

The sources stay the single definition of the compatibility ranges; this check fails when the manifest drifts from them.
The BoltCCL C ABI and wire protocol values themselves are defined by BoltCCL; this project only records which of them it supports.
The file is read statically: the package is never imported.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
manifest = json.loads((ROOT / "compatibility.json").read_text())

consts = {}
for node in ast.parse((ROOT / "torch_boltccl" / "_version.py").read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        consts[node.targets[0].id] = ast.literal_eval(node.value)

pyproject = (ROOT / "pyproject.toml").read_text()
requires_python = re.search(r'requires-python\s*=\s*"([^"]+)"', pyproject).group(1)

torch = manifest["frameworks"]["torch"]
# pyproject.toml does not state the torch requirement (setup.py writes it from the series being built against), so the source of truth checked here is _version.py;
# the manifest must also be internally consistent with the policy (a series has exactly one status; the wheel series are named; the PyPI target is a single series).
statuses = {}
for key in ("validated_series", "source_compatible_series", "known_incompatible_series"):
    for series in torch[key]:
        statuses.setdefault(series, []).append(key)
overlap = {s: k for s, k in statuses.items() if len(k) > 1}
if overlap:
    print(f"MISMATCH frameworks.torch: a series has more than one status: {overlap}")
    sys.exit(1)
if torch["binary_target_series"] in torch["known_incompatible_series"]:
    print("MISMATCH frameworks.torch.binary_target_series is listed as known incompatible")
    sys.exit(1)
archives = manifest.get("secondary_wheel_archives", [])  # names and members are validated by tools/make_wheel_archive.py; here only that each archive's series is a known, non-target, compatible one
bad = sorted({a["torch_series"] for a in archives if a["torch_series"] == torch["binary_target_series"] or a["torch_series"] in torch["known_incompatible_series"]
              or a["torch_series"] not in statuses})
if bad:
    print(f"MISMATCH secondary_wheel_archives: series {bad} is the PyPI target, known incompatible or not listed in frameworks.torch (the PyPI series has no local-version wheel)")
    sys.exit(1)

checks = {
    "package.development_version": (manifest["package"]["development_version"], consts["__version__"]),
    "frameworks.torch.validated_series": (tuple(torch["validated_series"]), consts["TESTED_TORCH_SERIES"]),
    "frameworks.torch.validated_version": (torch["validated_version"], consts["TESTED_TORCH_VERSION"]),
    "frameworks.torch.source_compatible_series": (tuple(torch["source_compatible_series"]), consts["SOURCE_COMPATIBLE_TORCH_SERIES"]),
    "frameworks.torch.binary_target_series": (torch["binary_target_series"], consts["BINARY_TARGET_TORCH_SERIES"]),
    "frameworks.torch.known_incompatible_series": (tuple(torch["known_incompatible_series"]), consts["KNOWN_INCOMPATIBLE_TORCH_SERIES"]),
    "requires_boltccl.c_abi": (tuple(manifest["requires_boltccl"]["c_abi"]), consts["SUPPORTED_C_ABI"]),
    "requires_boltccl.wire_protocol": (tuple(manifest["requires_boltccl"]["wire_protocol"]), consts["TESTED_WIRE_PROTOCOL"]),
    "python.requires": (manifest["python"]["requires"], requires_python),
}
requires = re.search(r"^dependencies\s*=", pyproject, re.M)
if requires:
    print("MISMATCH pyproject.toml declares static dependencies; setup.py must derive the torch requirement from the series being built against")
    sys.exit(1)
bad = [k for k, (declared, actual) in checks.items() if declared != actual]
for k in bad:
    print(f"MISMATCH {k}: manifest {checks[k][0]!r}, sources {checks[k][1]!r}")
if bad:
    sys.exit(1)
print("compatibility.json agrees with the sources")
