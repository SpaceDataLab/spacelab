#!/usr/bin/env python3
"""The SDTM-1 baseline is frozen: a change to its field, its form or its data does not pass silently.

`plans/17` D-30 and Ф30.A. Every number SDTM-1 quotes so far was read on the folds that chose it
(`docs/sdtm-selection-ledger.md`), so a test can only be run against a field that has stopped moving.
`docs/sdtm1-baseline.json` names that field: the code of the coefficient tables and the evaluator, with
comment lines ignored so that a sentence can still be corrected, and the corpus and driver files it was
fitted on, which are git-ignored and are checked where they exist. Since R1 (`plans/18` Ф30.Q) it also
names the frozen baseline of `e06f607` as its two field files, which the blind runner scores it from
(`docs/sdtm1-blind-protocol.md` A9): they are tracked, and held by their bytes.

    python3 tools/check-sdtm-freeze.py          # the code, and any data file present
    python3 tools/check-sdtm-freeze.py --data   # and every data file must be present
    python3 tools/check-sdtm-freeze.py --write  # a new baseline: a decision, entered in the ledger
    python3 tools/check-sdtm-freeze.py --rebuild DIR   # and a corpus rebuilt into DIR, by its arrays

A rebuilt corpus is held to the frozen one by its arrays, not its bytes: `np.savez_compressed` deflates
through the interpreter's zlib, and zlib-ng (Fedora's system CPython) writes other bytes than zlib (the
CPython uv installs) for the same arrays. The manifest is text and is held by its bytes.

Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import subprocess
import sys
import zipfile

BASELINE = "docs/sdtm1-baseline.json"
CORPUS = "data/validation/tudelft-v02/corpus/"
CODE = (
    "crates/spacelab-propagation/src/sdtm/coefficients.rs",
    "crates/spacelab-propagation/src/sdtm/solar_wind_coefficients.rs",
    "crates/spacelab-propagation/src/sdtm/mod.rs",
    "crates/spacelab-propagation/src/sdtm/atmosphere.rs",
)
FIELDS = (
    "docs/sdtm1-baseline-fields/default.field",
    "docs/sdtm1-baseline-fields/solar_wind.field",
)
DATA = (
    "data/validation/tudelft-v02/corpus/manifest.json",
    "data/validation/tudelft-v02/corpus/corpus_CH.npz",
    "data/validation/tudelft-v02/corpus/corpus_GA.npz",
    "data/validation/tudelft-v02/corpus/corpus_GB.npz",
    "data/validation/tudelft-v02/corpus/corpus_GC.npz",
    "data/validation/tudelft-v02/corpus/corpus_GO.npz",
    "data/validation/tudelft-v02/corpus/corpus_SA.npz",
    "data/validation/tudelft-v02/corpus/corpus_SB.npz",
    "data/validation/tudelft-v02/corpus/corpus_SC.npz",
    "data/validation/density/SW-All.csv",
    "data/validation/density/Hp60_ap60_complete_series.txt",
    "data/validation/density/omni2_sw_hourly.txt",
)
EMIT = {
    "default": "tools/fit-sdtm-corpus.py --fit-sigma --cooling --excess-saturation fit "
    "--storm-gain input-power --caps storm-log1-lin --rival nitric_flux_wang_k2 --emit",
    "solar_wind": "tools/fit-sdtm-corpus.py --fit-sigma --cooling --ap60 --solar-wind fit "
    "--excess-saturation fit --storm-gain input-power --caps storm-log1-lin --emit",
}


def code_digest(path: pathlib.Path) -> str:
    """sha256 of the lines that are not whole-line comments."""
    kept = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("//")
    ]
    return hashlib.sha256("\n".join(kept).encode()).hexdigest()


def file_digest(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def npy_array(handle) -> tuple | None:
    """An `.npy` member's dtype, order, shape and sha256 of its data; `None` if it is not one."""
    magic = handle.read(8)
    if magic[:6] != b"\x93NUMPY" or magic[6] not in (1, 2, 3):
        return None
    length = int.from_bytes(handle.read(2 if magic[6] == 1 else 4), "little")
    text = handle.read(length).decode("latin1" if magic[6] < 3 else "utf8")
    header = ast.literal_eval(text)
    digest = hashlib.sha256()
    while chunk := handle.read(1 << 20):
        digest.update(chunk)
    return (
        header["descr"],
        header["fortran_order"],
        header["shape"],
        digest.hexdigest(),
    )


def npz_arrays(path: pathlib.Path) -> dict[str, tuple | None]:
    with zipfile.ZipFile(path) as archive:
        arrays = {}
        for member in archive.namelist():
            with archive.open(member) as handle:
                arrays[member] = npy_array(handle)
        return arrays


def compare_rebuild(root: pathlib.Path, rebuild: pathlib.Path) -> list[str]:
    """The baseline's corpus files against their rebuild in `rebuild`: arrays, or bytes for text."""
    baseline = json.loads((root / BASELINE).read_text(encoding="utf-8"))
    problems = []
    for name in baseline["data"]:
        if not name.startswith(CORPUS):
            continue
        frozen, fresh = root / name, rebuild / name.removeprefix(CORPUS)
        if not fresh.exists():
            problems.append(f"{fresh}: absent")
        elif not name.endswith(".npz"):
            if file_digest(fresh) != file_digest(frozen):
                problems.append(f"{fresh}: not the frozen file's bytes")
        else:
            want, got = npz_arrays(frozen), npz_arrays(fresh)
            for member in sorted(want.keys() | got.keys()):
                if member not in got:
                    problems.append(f"{fresh}: {member} absent")
                elif member not in want:
                    problems.append(f"{fresh}: {member} not in the frozen file")
                elif got[member] is None or got[member] != want[member]:
                    problems.append(f"{fresh}: {member} not the frozen array")
    return problems


def check(root: pathlib.Path, need_data: bool) -> list[str]:
    baseline = json.loads((root / BASELINE).read_text(encoding="utf-8"))
    problems = []
    for name, expected in baseline["code"].items():
        path = root / name
        if not path.exists():
            problems.append(f"{name}: gone")
        elif code_digest(path) != expected:
            problems.append(f"{name}: changed since the baseline")
    for name, expected in baseline["fields"].items():
        path = root / name
        if not path.exists():
            problems.append(f"{name}: gone")
        elif file_digest(path) != expected:
            problems.append(f"{name}: changed since the baseline")
    for name, expected in baseline["data"].items():
        path = root / name
        if not path.exists():
            if need_data:
                problems.append(f"{name}: absent")
            continue
        if path.stat().st_size != expected["size"]:
            problems.append(f"{name}: a different size from the baseline")
        elif file_digest(path) != expected["sha256"]:
            problems.append(f"{name}: changed since the baseline")
    return problems


def write(root: pathlib.Path) -> None:
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", CODE[0], CODE[1]],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    baseline = {
        "last_emit_commit": commit,
        "emit": EMIT,
        "code": {name: code_digest(root / name) for name in CODE},
        "fields": {name: file_digest(root / name) for name in FIELDS},
        "data": {
            name: {
                "size": (root / name).stat().st_size,
                "sha256": file_digest(root / name),
            }
            for name in DATA
        },
    }
    (root / BASELINE).write_text(
        json.dumps(baseline, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--rebuild",
        type=pathlib.Path,
        help="a rebuilt corpus directory, compared with the frozen corpus",
    )
    parser.add_argument(
        "--root", type=pathlib.Path, default=pathlib.Path(__file__).parent.parent
    )
    args = parser.parse_args()
    if args.write:
        write(args.root)
        return 0
    problems = check(args.root, args.data or args.rebuild is not None)
    for problem in problems:
        print(problem)
    print(f"SDTM-1 baseline: {len(problems)} problems")
    if args.rebuild is not None:
        if problems:
            return 1
        problems = compare_rebuild(args.root, args.rebuild)
        for problem in problems:
            print(problem)
        print(f"corpus rebuild against the frozen corpus: {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
