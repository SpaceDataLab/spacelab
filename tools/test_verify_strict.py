#!/usr/bin/env python3
"""`derivations/verify.sh --strict` fails on a skip it does not expect; the plain run only skips.

    uv run --no-project python -I tools/test_verify_strict.py

The planted defect is a machine with no engine: the script runs on a PATH from which every engine
is hidden, so each engine's block takes its skip branch and the run ends in seconds. The plain run
must exit 0 and the strict one 1, naming the skips, with the same name list from both.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFY = ROOT / "derivations" / "verify.sh"
# Every program verify.sh tests with `have` or `command -v`, and the compiler `cc` stands for.
ENGINES = {
    "maxima", "fricas", "gp", "gap", "octave", "python3", "cc", "gcc", "pkg-config", "gappa",
    "fptaylor", "sollya", "cargo", "pdftotext", "z3", "cvc5",
}  # fmt: skip


def path_without_engines(bin_dir: pathlib.Path) -> None:
    """Link into `bin_dir` every program of this PATH except the engines, first match first."""
    for entry in os.environ["PATH"].split(os.pathsep):
        directory = pathlib.Path(entry)
        if not directory.is_dir():
            continue
        for program in directory.iterdir():
            target = bin_dir / program.name
            if program.name in ENGINES or target.exists() or target.is_symlink():
                continue
            if program.is_file() and os.access(program, os.X_OK):
                target.symlink_to(program.resolve())


def run(tmp: pathlib.Path, *args: str) -> tuple[subprocess.CompletedProcess[str], str]:
    names = tmp / f"names{len(args)}.txt"
    env = dict(os.environ, PATH=str(tmp / "bin"))
    done = subprocess.run(
        ["bash", str(VERIFY), *args, "--names", str(names)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        stdin=subprocess.DEVNULL,
    )
    return done, names.read_text(encoding="utf-8") if names.exists() else ""


def test_strict_refuses_a_skip_the_plain_run_allows() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp = pathlib.Path(directory)
        (tmp / "bin").mkdir()
        path_without_engines(tmp / "bin")
        plain, plain_names = run(tmp)
        strict, strict_names = run(tmp, "--strict")
        usage = subprocess.run(
            ["bash", str(VERIFY), "--strickt"], capture_output=True, text=True
        )
    skipped = [
        line.split("\t")[0]
        for line in plain_names.splitlines()
        if line.endswith("\tSKIP")
    ]
    assert plain.returncode == 0, plain.stdout[-2000:] + plain.stderr[-2000:]
    assert "maxima derivations" in skipped and "Ф17.B GAP gates" in skipped, plain_names
    assert plain_names == strict_names, (plain_names, strict_names)
    assert plain_names.splitlines() == sorted(plain_names.splitlines(), key=str.encode)
    assert strict.returncode == 1, strict.stdout[-2000:]
    assert "skips are not expected in this tree" in strict.stdout, strict.stdout[-2000:]
    for name in (
        "maxima derivations",
        "fricas cross-check",
        "Ф28.D FPTaylor round-off bounds",
    ):
        assert f"\n    {name}\n" in strict.stdout, (name, strict.stdout[-2000:])
    assert usage.returncode == 2 and "usage:" in usage.stderr, usage.stderr


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
