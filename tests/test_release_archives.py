"""The ZIP archives of the secondary torch series: the manifest, the shared tools/make_wheel_archive.py and the finalize job of the release workflow agree (no build needed)."""
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
MANIFEST = json.load(open(os.path.join(ROOT, "compatibility.json")))
WORKFLOW = open(os.path.join(ROOT, ".github", "workflows", "release-artifacts.yml")).read()
NEUTRAL = re.compile(r"[A-Za-z0-9._-]+")
VERSION = "0.4.0"


def test_one_archive_per_secondary_series_and_platform():
    archives = MANIFEST["secondary_wheel_archives"]
    assert {(a["torch_series"], a["platform"]) for a in archives} == {(s, p) for s in ("2.14", "2.13") for p in ("linux-x86_64", "macos-arm64")}
    assert "github_release_archives" not in MANIFEST and "github_release_wheel_series" not in MANIFEST["frameworks"]["torch"]
    assert {a["torch_series"] for a in archives}.isdisjoint({MANIFEST["frameworks"]["torch"]["binary_target_series"]})
    for a in archives:
        name = a["name"].format(version=VERSION)
        assert name == f"torch-boltccl-{VERSION}-torch{a['torch_series']}-{a['platform']}-wheels.zip" and NEUTRAL.fullmatch(name) and "+" not in name


def test_inner_wheels_keep_their_valid_local_version_names():
    import make_wheel_archive as mw
    for a in MANIFEST["secondary_wheel_archives"]:
        for w in a["wheels"]:
            assert mw.LOCAL_WHEEL.fullmatch(w.format(version=VERSION)), w
            assert f"+torch{a['torch_series']}-" in w
    assert not any("+" in r for r in MANIFEST["release_assets"])


def test_collect_builds_and_verifies_the_archives_and_fails_on_a_missing_or_unlisted_wheel(tmp_path):
    import make_wheel_archive as mw
    parts = tmp_path / "parts"
    for a in MANIFEST["secondary_wheel_archives"]:
        if a["torch_series"] != "2.14":
            continue
        d = parts / ("wheel-" + a["platform"])
        d.mkdir(parents=True, exist_ok=True)
        for w in a["wheels"]:
            with zipfile.ZipFile(d / w.format(version=VERSION), "w") as z:
                z.writestr("x.dist-info/METADATA", "Name: torch-boltccl\n")
    narrowed = dict(MANIFEST, secondary_wheel_archives=[a for a in MANIFEST["secondary_wheel_archives"] if a["torch_series"] == "2.14"])
    mf = tmp_path / "m.json"
    mf.write_text(json.dumps(narrowed))
    written = mw.collect(str(mf), VERSION, str(parts), str(tmp_path / "out"))
    assert sorted(os.path.basename(w) for w in written) == sorted(a["name"].format(version=VERSION) for a in narrowed["secondary_wheel_archives"])
    for z in written:
        assert all("+" in n for n in zipfile.ZipFile(z).namelist())
    # the unnarrowed manifest needs the other series too: a missing wheel is an error
    mf.write_text(json.dumps(MANIFEST))
    try:
        mw.collect(str(mf), VERSION, str(parts), str(tmp_path / "out2"))
    except SystemExit as e:
        assert "did not produce" in str(e)
    else:
        raise AssertionError("a missing secondary wheel was accepted")


def test_the_finalize_job_uses_the_shared_tool_and_never_attaches_a_plus_sign():
    job = WORKFLOW[WORKFLOW.index("  finalize:"):]
    assert "tools/make_wheel_archive.py collect" in job and "! ls release | grep '+'" in job
    assert "zip -q" not in job
