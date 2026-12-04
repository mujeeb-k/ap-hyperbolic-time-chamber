"""Compare the walkthrough's data file built from the private inputs with the one built from the public release.

    .venv/bin/python demo/compare_builds.py PRIVATE.js PUBLIC.js
    .venv/bin/python demo/compare_builds.py --run --episodes DIR [--install]   (author only: needs the data archive)

The two files must be byte-identical except for these explicitly allowed differences, each checked for its exact form:
  1. provenance: exhibit.walkthrough.notes.sources names, per run, the stored record the build read. Private: the full
     episodes.jsonl under runs/ and the record's line. Public: data/episodes/<the run's released file>, no line;
  2. verification status: in exhibit.verification.checks, the checks that read the stored SFT demonstrations
     (exhibit_data.ARCHIVE_ONLY_CHECKS) are rerun in the private build; the public build carries the author's results
     over, at the same position and with the same result, its text marked with exhibit_data.RECORDED_SUFFIX and the entry
     with "status": "recorded".
Everything else, compared after putting the private values back into those two places and serializing as build_data
does, must be identical byte for byte. Any other difference stops with a non-zero exit.

--run builds both into a temporary folder (private first: it writes the public verification file the public build
reads), compares them, and with --install copies the public build to demo/site/data/test-V5-12.js, the file the release
ships, so that a reader's public rebuild reproduces it.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "demo")]


def load(path: pathlib.Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    text = raw.decode()
    return raw, json.loads(text[text.index("{"):text.rindex("}") + 1])


def serialize(data: dict) -> bytes:   # = build_data.main
    return ("window.DEMO_DATA = " + json.dumps(data, sort_keys=True, ensure_ascii=False) + ";\n").encode()


def compare(private: pathlib.Path, public: pathlib.Path) -> list[str]:
    """The allowed differences found, in order; raises SystemExit on any other difference."""
    import exhibit_data
    from build_data import RUNS
    raw_a, a = load(private)
    raw_b, b = load(public)
    if serialize(a) != raw_a or serialize(b) != raw_b:
        raise SystemExit("a file is not in build_data's serialization")
    allowed, norm = [], copy.deepcopy(b)
    # 1. provenance of the stored records
    src_a, src_b = a["exhibit"]["walkthrough"]["notes"]["sources"], b["exhibit"]["walkthrough"]["notes"]["sources"]
    for run, _, cell, released in RUNS:
        want_a = {"path": str(cell.relative_to(ROOT)), "line": src_a[run].get("line")}
        if src_a[run] != want_a or not isinstance(want_a["line"], int):
            raise SystemExit(f"private sources[{run}] is {src_a[run]}, not the full stored record with its line")
        if src_b[run] != {"path": f"data/episodes/{released}"}:
            raise SystemExit(f"public sources[{run}] is {src_b[run]}, not data/episodes/{released}")
        allowed.append(f"provenance: {run}: {src_a[run]['path']} line {src_a[run]['line']} -> {src_b[run]['path']}")
    norm["exhibit"]["walkthrough"]["notes"]["sources"] = src_a
    # 2. checks that need the data archive: rerun privately, carried over publicly
    ca, cb = a["exhibit"]["verification"]["checks"], norm["exhibit"]["verification"]["checks"]
    if len(ca) != len(cb):
        raise SystemExit(f"the check lists differ in length ({len(ca)} vs {len(cb)})")
    for i, (x, y) in enumerate(zip(ca, cb)):
        if x == y:
            continue
        if (x["check"] in exhibit_data.ARCHIVE_ONLY_CHECKS and set(x) == {"check", "ok"}
                and y == {"check": x["check"] + exhibit_data.RECORDED_SUFFIX, "ok": x["ok"], "status": "recorded"}):
            allowed.append(f"verification status: check {i}: rerun privately, carried over publicly: {x['check']}")
            cb[i] = x
            continue
        raise SystemExit(f"check {i} differs beyond the allowed status change:\n  {x}\n  {y}")
    if len([s for s in allowed if s.startswith("verification status")]) != len(exhibit_data.ARCHIVE_ONLY_CHECKS):
        raise SystemExit("not every archive-only check was found in both builds")
    if serialize(norm) != raw_a:
        da, db = serialize(norm), raw_a
        k = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), min(len(da), len(db)))
        raise SystemExit(f"the builds differ beyond the allowed differences, first at byte {k}:\n  public:  {da[k - 80:k + 80]!r}\n  private: {db[k - 80:k + 80]!r}")
    return allowed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", type=pathlib.Path)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--episodes", type=pathlib.Path)
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    if a.run:
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="walkthrough-builds-"))
        py, build = sys.executable, str(ROOT / "demo" / "build_data.py")
        subprocess.run([py, build, "--inputs", "private", "--out", str(tmp / "private.js")], check=True)
        cmd = [py, build, "--inputs", "public", "--out", str(tmp / "public.js"), "--report", str(tmp / "public-report.json")]
        subprocess.run(cmd + (["--episodes", str(a.episodes)] if a.episodes else []), check=True)
        private, public = tmp / "private.js", tmp / "public.js"
    elif len(a.files) == 2:
        private, public = a.files
    else:
        raise SystemExit("give PRIVATE.js PUBLIC.js, or --run")
    for line in compare(private, public):
        print("allowed difference:", line)
    print(f"ok: identical apart from the allowed differences ({private.stat().st_size} and {public.stat().st_size} bytes)")
    if a.install:
        if not a.run:
            raise SystemExit("--install needs --run")
        shutil.copyfile(public, ROOT / "demo" / "site" / "data" / "test-V5-12.js")
        print("installed the public build as demo/site/data/test-V5-12.js")


if __name__ == "__main__":
    main()
