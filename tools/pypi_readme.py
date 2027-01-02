#!/usr/bin/env python3
"""The PyPI long description of torch-boltccl: README.md with every relative reference rewritten to an absolute URL of the tagged release.

The wheel that is uploaded to PyPI is the exact wheel the release workflow built and verified, so the page PyPI shows is whatever was baked into the wheel
metadata at build time. setup.py calls ``long_description()`` for that. The rewrite is a pure function of the README text and the package version, so two builds of
one commit produce the same metadata. The README on GitHub is unchanged.

    python3 tools/pypi_readme.py [--version X.Y.Z]     # print the long description
    python3 tools/pypi_readme.py --check               # exit 1 when anything relative is left
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "tensorsofthewall/torch-boltccl"
SCHEME = re.compile(r"[a-z][a-z0-9+.-]*:", re.I)
IMAGE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")


def _is_relative(target: str) -> bool:
    return bool(target) and not SCHEME.match(target) and not target.startswith(("#", "//", "/"))


def _absolute(target: str, version: str, image: bool) -> str:
    path, sep, fragment = target.partition("#")
    path = path[2:] if path.startswith("./") else path
    if image or path.lower().endswith(IMAGE_SUFFIXES):
        return f"https://raw.githubusercontent.com/{REPO}/v{version}/{path}{sep}{fragment}"
    return f"https://github.com/{REPO}/blob/v{version}/{path}{sep}{fragment}"


def rewrite(text: str, version: str) -> str:
    """Rewrite Markdown link and image targets and the src/srcset/href attributes of embedded HTML. Code blocks are left alone."""

    def md(m):
        target = m.group("t")
        return m.group(0) if not _is_relative(target) else f"]({_absolute(target, version, False)}"

    def attr(m):
        target = m.group("t")
        if not _is_relative(target):
            return m.group(0)
        return f'{m.group("a")}="{_absolute(target, version, m.group("a") in ("src", "srcset"))}"'

    out, fenced = [], False
    for line in text.split("\n"):
        if re.match(r"\s*(```|~~~)", line):
            fenced = not fenced
        if not fenced:
            line = re.sub(r"\]\((?P<t>[^)\s]+)", md, line)
            line = re.sub(r'(?P<a>\b(?:src|srcset|href))="(?P<t>[^"]+)"', attr, line)
        out.append(line)
    return "\n".join(out)


def leftovers(text: str) -> list[str]:
    """Relative references that are still present outside fenced code blocks."""
    found, fenced = [], False
    for line in text.split("\n"):
        if re.match(r"\s*(```|~~~)", line):
            fenced = not fenced
            continue
        if fenced:
            continue
        found += [t for t in re.findall(r"\]\(([^)\s]+)", line) if _is_relative(t)]
        found += [t for t in re.findall(r'\b(?:src|srcset|href)="([^"]+)"', line) if _is_relative(t)]
    return found


def package_version() -> str:
    ns: dict = {}
    exec((ROOT / "torch_boltccl" / "_version.py").read_text(encoding="utf-8"), ns)  # plain constants; importing the package would need the extension
    return ns["__version__"]


def long_description(root: Path = ROOT, version: str | None = None) -> str:
    return rewrite((root / "README.md").read_text(encoding="utf-8"), version or package_version())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = long_description(version=a.version)
    if a.check:
        left = leftovers(text)
        for t in left:
            print(f"relative reference left in the long description: {t}", file=sys.stderr)
        return 1 if left else 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
