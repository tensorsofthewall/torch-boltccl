#!/usr/bin/env python3
"""Gate between a verified GitHub release and PyPI: what may be uploaded, and nothing else. Offline and read-only except for ``--stage``.

    check_pypi_release.py --tag v0.4.0 --assets DIR [--stage OUT]

DIR holds the release assets of the tag as downloaded (wheels, SHA256SUMS, SBOMs). The publish workflow uploads the wheels byte for byte; nothing is rebuilt. Refuses,
with exit status 1 and one line per problem, when

* the tag is not ``vMAJOR.MINOR.PATCH`` (optionally with an ``aN``/``bN``/``rcN`` suffix);
* the wheels present are not exactly the ``release_assets`` of compatibility.json for that version (so a stray or missing wheel, and any sdist or other artifact type, is
  refused; only ``*.whl`` is ever staged);
* a wheel has a platform tag PyPI would reject or that the release does not support (a bare ``linux_*`` tag; only ``manylinux_*`` and ``macosx_*_arm64`` pass);
* ``SHA256SUMS`` is missing, omits a wheel, or disagrees with a wheel's digest (no ``--ignore-missing`` anywhere);
* the torch series the PyPI wheel targets (``frameworks.torch.binary_target_series``) is not among the validated series of compatibility.json (a wheel is not published for
  a torch series nobody has built and tested), or a wheel's ``Requires-Dist: torch`` is not exactly ``torch>=X.Y,<X.(Y+1)`` for that series;
* a wheel's METADATA does not name ``torch-boltccl`` at the tag's version, or its long description still contains a relative link or image (PyPI cannot resolve one).

Wheels for other torch series carry a PEP 440 local version (``torch_boltccl-0.4.0+torch2.14-...``). GitHub normalises release-asset file names, so they are attached only inside
neutrally named ZIP archives (``secondary_wheel_archives`` in compatibility.json) that keep the original wheel names inside. A listed ZIP is tolerated in DIR (tools/make_wheel_archive.py builds and verifies
them) and is never staged or uploaded (PyPI takes plain wheels only). A loose local-version wheel is refused.

``--stage OUT`` copies the checked wheels, and only them, into OUT/dist and writes OUT/SHA256SUMS for exactly those wheels, for the upload step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pypi_readme  # noqa: E402

PROJECT = "torch-boltccl"
TAG = re.compile(r"^v(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)$")
MACOS_TAG = re.compile(r"^macosx_\d+_\d+_arm64$")


def wheel_tags(name: str):
    m = re.fullmatch(r"(?P<dist>[^-]+)-(?P<ver>[^-]+)(?:-\d[^-]*)?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl", name)
    return None if not m else (m["dist"], m["ver"], m["py"], m["abi"], m["plat"].split("."))


def parse_sums(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *]?(\S.*)", line.strip())
        if m:
            out[m.group(2)] = m.group(1)
    return out


def check(tag: str, assets: Path, manifest: dict) -> tuple[list[str], list[Path]]:
    problems: list[str] = []
    m = TAG.match(tag)
    if not m:
        return [f"{tag!r} is not a release tag of the form vMAJOR.MINOR.PATCH[aN|bN|rcN]"], []
    version = m.group(1)
    expected = {t.format(version=version) for t in manifest["release_assets"]}
    present = {p.name for p in assets.iterdir() if p.is_file()}
    torch = manifest["frameworks"]["torch"]
    target = torch["binary_target_series"]
    if target not in torch["validated_series"]:
        problems.append(f"the PyPI wheel targets torch {target}, which is not a validated series ({torch['validated_series']}); validate it (build and test run) before publishing")
    archives = {a["name"].format(version=version) for a in manifest.get("secondary_wheel_archives", [])}  # GitHub-release-only ZIPs of the other torch series: tolerated here, never published (tools/make_wheel_archive.py builds and verifies them)
    wheels = sorted(n for n in present if n.endswith(".whl"))
    for n in sorted(present):
        if n in archives:
            continue
        if n.endswith((".tar.gz", ".zip", ".egg")) or re.search(r"\bsdist\b", n):
            problems.append(f"{n}: a source distribution is never published (torch-boltccl releases prebuilt wheels only)")
    for n in sorted(set(wheels) - expected):
        problems.append(f"{n}: not one of the release assets of compatibility.json for {version}")
    for n in sorted(expected - set(wheels)):
        problems.append(f"{n}: expected release wheel is missing")
    for n in wheels:
        parts = wheel_tags(n)
        if not parts:
            problems.append(f"{n}: not a wheel file name")
            continue
        dist, ver, _py, _abi, plats = parts
        if dist != "torch_boltccl" or ver != version:
            problems.append(f"{n}: is not torch_boltccl {version}")
        if not plats or not all(p.startswith("manylinux_") or MACOS_TAG.match(p) for p in plats):
            problems.append(f"{n}: platform tag {plats} cannot be published (Linux needs manylinux_*, macOS macosx_<major>_<minor>_arm64; a bare linux_* is rejected by PyPI)")
    sums_path = assets / "SHA256SUMS"
    sums = parse_sums(sums_path.read_text(encoding="utf-8")) if sums_path.is_file() else None
    if sums is None:
        problems.append("SHA256SUMS is missing from the assets")
    for n in wheels:
        digest = hashlib.sha256((assets / n).read_bytes()).hexdigest()
        if sums is not None:
            if n not in sums:
                problems.append(f"{n}: not listed in SHA256SUMS")
            elif sums[n] != digest:
                problems.append(f"{n}: SHA-256 {digest} does not match SHA256SUMS ({sums[n]})")
        try:
            with zipfile.ZipFile(assets / n) as z:
                meta = [i for i in z.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", i)]
                if len(meta) != 1:
                    problems.append(f"{n}: expected exactly one dist-info/METADATA")
                    continue
                msg = Parser().parsestr(z.read(meta[0]).decode("utf-8"))
        except zipfile.BadZipFile:
            problems.append(f"{n}: not a valid zip file")
            continue
        if msg["Name"] != PROJECT or msg["Version"] != version:
            problems.append(f"{n}: METADATA names {msg['Name']} {msg['Version']}, expected {PROJECT} {version}")
        major, minor = (int(x) for x in target.split("."))
        torch_reqs = [r for r in (msg.get_all("Requires-Dist") or []) if r.startswith("torch") and "extra" not in r]
        if len(torch_reqs) != 1 or {x.strip() for x in torch_reqs[0].replace("torch", "", 1).split(",")} != {f">={major}.{minor}", f"<{major}.{minor + 1}"}:
            problems.append(f"{n}: Requires-Dist torch is {torch_reqs}, expected torch>={major}.{minor},<{major}.{minor + 1} (the binary target series)")
        if msg.get("Description-Content-Type", "").split(";")[0].strip() != "text/markdown":
            problems.append(f"{n}: the long description is not text/markdown")
        body = msg.get_payload()
        left = pypi_readme.leftovers(body)
        if not body.strip():
            problems.append(f"{n}: METADATA has no long description")
        if left:
            problems.append(f"{n}: the long description has relative references PyPI cannot resolve: {sorted(set(left))[:3]}")
    return problems, [assets / n for n in wheels if not problems]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=ROOT / "compatibility.json")
    ap.add_argument("--stage", type=Path, help="copy the checked wheels (only) to <dir>/dist and write <dir>/SHA256SUMS for them")
    a = ap.parse_args(argv)
    problems, wheels = check(a.tag, a.assets, json.loads(a.manifest.read_text(encoding="utf-8")))
    for p in problems:
        print(f"REFUSED: {p}", file=sys.stderr)
    if problems:
        return 1
    if a.stage:
        (a.stage / "dist").mkdir(parents=True, exist_ok=True)
        for w in wheels:
            shutil.copy2(w, a.stage / "dist" / w.name)
        (a.stage / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(w.read_bytes()).hexdigest()}  {w.name}\n" for w in wheels), encoding="utf-8")
    print(f"OK: {len(wheels)} wheel(s) of {a.tag} pass the publication checks: " + ", ".join(w.name for w in wheels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
