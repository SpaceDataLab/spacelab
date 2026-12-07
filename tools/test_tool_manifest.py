#!/usr/bin/env python3
"""`tools/tool-manifest.py --check` is red on a changed or rebuilt engine and warns on a missing one.

    uv run --no-project python -I tools/test_tool_manifest.py

The engines here are stub scripts on a PATH of their own, and the Julia depot is a directory of
`Project.toml` files, so the test does not depend on what this machine has installed. `gp` is a
launcher that `exec`s another stub, as `/usr/bin/maxima` and `~/.local/bin/sollya` do: a change to
the program behind it, under the same version string, must still be caught. A stub `rpm` owns that
program and nothing else, so `--allow-rebuilt`, which lets the oracle image's own builds pass, must
still refuse a rebuilt `gp` and pass a rebuilt `julia`, which no rpm owns. A missing engine warns
on the workstation, is red in the image unless `--expected-missing` names it, keeps its pinned row
through `--write`, and refuses the write when no row pins it.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "tool_manifest", HERE / "tool-manifest.py"
)
assert spec is not None and spec.loader is not None
tool = importlib.util.module_from_spec(spec)
sys.modules["tool_manifest"] = tool
spec.loader.exec_module(tool)

# What each engine prints, as the workstation's do (2026-12-07); Octave 11 moved its version string.
VERSIONS = {
    "maxima": "Maxima 5.50post",
    "fricas": "FriCAS 1.4.0",
    "gap": "GAP 4.16.1 built on reproducible",
    "octave": "GNU Octave (x86_64-redhat-linux-gnu) version 11.3.0",
    "gappa": "Gappa 1.8.3",
    "fptaylor": "FPTaylor, version 0.9.4+dev",
    "sollya": "This is sollya 8.0 connected to a regular file.",
    "z3": "Z3 version 5.3.2 - 64 bit",
    "cvc5": "cvc5 1.4.2",
    "cargo-kani": "Kani Rust Verifier 0.68.0 (cargo plugin)\nCBMC 6.11.0",
    "Singular": "Singular for x86_64-Linux version 4.4.1 (44105, 64 bit)",
    "msolve": "0.11.0",
}


def stub(path: pathlib.Path, body: str) -> None:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def machine(tmp: pathlib.Path) -> dict[str, str]:
    """Stub engines and a stub depot under `tmp`; the environment that puts them first."""
    bin_dir, real, depot = tmp / "bin", tmp / "real", tmp / "depot"
    for directory in (bin_dir, real, real / "lib"):
        directory.mkdir()
    for command, version in VERSIONS.items():
        stub(bin_dir / command, f"printf '%s\\n' '{version}'")
    stub(real / "gp", "echo 2.17.4")
    stub(bin_dir / "gp", f'exec "{real}/gp" "$@"')
    stub(
        bin_dir / "rpm",
        f'[ "$4" = "{real}/gp" ] && echo pari-gp-2.17.4-2.fc45.x86_64 || exit 1',
    )
    (real / "lib" / "libflint.so").write_bytes(b"flint")
    stub(
        bin_dir / "pkg-config",
        f'[ "$1" = --modversion ] && echo 3.6.0 || echo "{real}/lib"',
    )
    (real / "julia").write_bytes(b"julia")
    stub(
        bin_dir / "julia",
        f'[ "$1" = --version ] && echo "julia version 1.13.4" || printf %s "{real}/julia"',
    )
    for package, (bound, _) in tool.julia_asserts(tool.ROOT).items():
        project = depot / "packages" / package / "slug" / "Project.toml"
        project.parent.mkdir(parents=True)
        project.write_text(
            f'name = "{package}"\nversion = "{bound}"\n', encoding="utf-8"
        )
    return dict(os.environ, PATH=str(bin_dir), JULIA_DEPOT_PATH=str(depot))


def manifest(
    env: dict[str, str], tmp: pathlib.Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(HERE / "tool-manifest.py"),
            *args,
            "--manifest",
            str(tmp / "m.tsv"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def statuses(done: subprocess.CompletedProcess[str]) -> dict[str, str]:
    return {
        line.split()[0]: line.split()[1]
        for line in done.stdout.splitlines()
        if "  " in line
    }


def test_drift_is_red_and_a_missing_engine_is_a_warning() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp = pathlib.Path(directory)
        env = machine(tmp)
        written = manifest(env, tmp, "--write")
        assert written.returncode == 0, written.stdout + written.stderr
        rows = tool.read(tmp / "m.tsv")
        assert rows["pari-gp"]["sha256"] == tool.sha256(tmp / "real" / "gp"), (
            "the launcher was hashed"
        )
        assert rows["pari-gp"]["package"] == "pari-gp-2.17.4-2.fc45.x86_64", rows
        assert rows["julia"]["package"] == "-", rows
        clean = manifest(env, tmp, "--check")
        assert clean.returncode == 0, clean.stdout
        assert set(statuses(clean).values()) == {"same"}, clean.stdout

        stub(tmp / "real" / "gp", "echo 2.17.4  # rebuilt")
        rebuilt = manifest(env, tmp, "--check")
        assert rebuilt.returncode == 1 and statuses(rebuilt)["pari-gp"] == "rebuilt", (
            rebuilt.stdout
        )
        owned = manifest(env, tmp, "--check", "--allow-rebuilt")
        assert owned.returncode == 1 and "drift in pari-gp:" in owned.stdout, (
            owned.stdout
        )
        stub(tmp / "real" / "gp", "echo 2.17.4")

        (tmp / "real" / "julia").write_bytes(b"julia, rebuilt")
        rebuilt = manifest(env, tmp, "--check")
        assert rebuilt.returncode == 1 and statuses(rebuilt)["julia"] == "rebuilt", (
            rebuilt.stdout
        )
        assert manifest(env, tmp, "--check", "--allow-rebuilt").returncode == 0
        (tmp / "real" / "julia").write_bytes(b"julia")

        stub(tmp / "bin" / "z3", "echo 'Z3 version 4.17.0 - 64 bit'")
        changed = manifest(env, tmp, "--check", "--allow-rebuilt")
        assert changed.returncode == 1 and statuses(changed)["z3"] == "changed", (
            changed.stdout
        )
        stub(tmp / "bin" / "z3", f"printf '%s\\n' '{VERSIONS['z3']}'")

        (tmp / "bin" / "msolve").unlink()
        missing = manifest(env, tmp, "--check", "--allow-rebuilt")
        assert missing.returncode == 0 and statuses(missing)["msolve"] == "missing", (
            missing.stdout
        )
        image = ("--check", "--allow-rebuilt", "--expected-missing", "julia*")
        unexpected = manifest(env, tmp, *image)
        assert unexpected.returncode == 1 and "missing: msolve;" in unexpected.stdout, (
            unexpected.stdout
        )
        expected = manifest(env, tmp, *image, "--expected-missing", "msolve")
        assert expected.returncode == 0, expected.stdout

        pinned = (tmp / "m.tsv").read_text(encoding="utf-8")
        kept = manifest(env, tmp, "--write")
        assert kept.returncode == 0 and "kept msolve 0.11.0" in kept.stdout, kept.stdout
        assert (tmp / "m.tsv").read_text(encoding="utf-8") == pinned
        (tmp / "m.tsv").write_text(
            "".join(
                line
                for line in pinned.splitlines(keepends=True)
                if not line.startswith("msolve\t")
            ),
            encoding="utf-8",
        )
        refused = manifest(env, tmp, "--write")
        assert refused.returncode == 1, refused.stdout
        assert "msolve neither installed nor pinned" in refused.stdout, refused.stdout
        (tmp / "m.tsv").write_text(pinned, encoding="utf-8")

        package = sorted(tool.julia_asserts(tool.ROOT))[0]
        project = tmp / "depot" / "packages" / package / "slug" / "Project.toml"
        project.write_text('version = "0.0.1"\n', encoding="utf-8")
        below = manifest(env, tmp, "--check", "--allow-rebuilt")
        assert below.returncode == 1, below.stdout
        assert statuses(below)[f"julia:{package}"] == "below", below.stdout


def test_the_julia_rows_follow_the_scripts() -> None:
    asserted = tool.julia_asserts(tool.ROOT)
    pinned = {
        name.removeprefix("julia:")
        for name in tool.read(tool.MANIFEST)
        if name.startswith("julia:")
    }
    assert asserted and pinned == set(asserted), (pinned, asserted)


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
