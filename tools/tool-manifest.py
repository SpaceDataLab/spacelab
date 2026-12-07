#!/usr/bin/env python3
"""The oracle's engines, pinned: each one's version string and the SHA-256 of the file that runs.

plans/18 Ф32.D (F108, F140). `derivations/verify.sh` decides its checks with whatever engines the
machine has, so a verdict is only reproducible beside the engines that gave it. `tools/tool-manifest.tsv`
records them: one row per engine with the version string the engine prints, the SHA-256 of the file
that runs (symlinks resolved, and a launcher script followed to the program it `exec`s), the rpm that
owns that file, and the gate the engine serves. The Julia rows are the packages the Julia scripts
assert a version of, as the depot holds them.

    python3 -I tools/tool-manifest.py --check                   # `just gates`, the private tree's
    python3 -I tools/tool-manifest.py --check --allow-rebuilt \
        --expected-missing julia ...                            # the oracle image (run-strict.sh)
    python3 -I tools/tool-manifest.py --write                   # after verify.sh --strict passed on them

The drift policy is rule 13's: a changed engine can change a verdict, so drift is red. `changed` (the
version string moved) and `rebuilt` (same version, another file: a distro rebuild, a new snapshot of
a Copr build whose version string stays `5.50post`) both fail, until `derivations/verify.sh --strict`
has passed on the engine as installed and `--write` records it in a commit of its own. A `missing`
engine is a warning: it decides nothing, its checks skip, and `verify.sh --strict` refuses the skip.
`--write` keeps the pinned row of an engine that is not installed and says so: the manifest records
every engine, and this machine has no newer row to give. An engine neither installed nor pinned
refuses the write.
`--expected-missing` is for the oracle image, which leaves out the engines `verify.sh` does not run:
with it, a missing engine is red unless it matches one of the given names (shell patterns), so an
image without an engine it should hold fails even where no check of `verify.sh` reads that engine.
`--allow-rebuilt` is for the oracle image, which builds Sollya and FPTaylor from the same pinned
sources into other files; it allows `rebuilt` on the rows no rpm owns (package `-`) and no other, so
an image whose rpm differs from the workstation's is still red. For those two the check names
compare instead (`just oracle-container`).
The gate row is the private tree's only: the file attests the workstation that ran the oracle, and
another machine's builds are not a defect of the change being committed there.

Standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tools" / "tool-manifest.tsv"
JULIA_SCRIPTS = ("derivations", "tools")
HEADER = """\
# The oracle's engines (plans/18 Ф32.D), written by `tools/tool-manifest.py --write` after
# `derivations/verify.sh --strict` passed on them, and held by its `--check` in `just gates`.
# Tab-separated: engine, its version string, the SHA-256 of the file that runs (symlinks resolved,
# launcher scripts followed), the rpm that owns it (`-`: none), and the gate it serves.
"""
FIELDS = ("engine", "version", "sha256", "package", "gate")


@dataclasses.dataclass(frozen=True)
class Engine:
    name: str
    command: str
    args: tuple[str, ...]
    pattern: str
    gate: str
    stdin: str = ""
    # A command whose output is the path of the file that runs, for a launcher that is not a script.
    binary: tuple[str, ...] = ()


ENGINES = (
    Engine("maxima", "maxima", ("--version",), r"Maxima \S+",
           "verify.sh: maxima *, maxima+pari ellipsoid_geodesic, oracle_constants.py"),
    Engine("fricas", "fricas", ("-nosman", "-nox"), r"FriCAS \d\S*",
           "verify.sh: fricas footprint.input", stdin=")quit\n"),
    Engine("pari-gp", "gp", ("--version-short",), r"\d+\.\d+\.\d+",
           "verify.sh: pari *, gp *, maxima+pari ellipsoid_geodesic"),
    Engine("gap", "gap", ("--version",), r"GAP \S+", "verify.sh: g *"),
    Engine("octave", "octave", ("--version",), r"GNU Octave.*? version \S+", "verify.sh: octave *"),
    Engine("gappa", "gappa", ("--version",), r"Gappa \S+", "verify.sh: gappa *"),
    Engine("fptaylor", "fptaylor", (), r"FPTaylor, version \S+", "verify.sh: fptaylor *"),
    Engine("sollya", "sollya", ("--version",), r"sollya \d\S*", "verify.sh: sollya *"),
    Engine("flint", "pkg-config", ("--modversion", "flint"), r"\d+\.\d+\.\d+", "verify.sh: arb *",
           binary=("pkg-config", "--variable=libdir", "flint")),
    Engine("julia", "julia", ("--version",), r"julia version \S+",
           "derivations/*.jl fixtures, the julia:* rows",
           binary=("julia", "--startup-file=no", "-e",
                   "print(joinpath(Sys.BINDIR, Base.julia_exename()))")),
    Engine("z3", "z3", ("--version",), r"Z3 version \S+", "verify.sh: smt *"),
    Engine("cvc5", "cvc5", ("--version",), r"cvc5 \d\S*", "verify.sh: smt *"),
    Engine("kani", "cargo-kani", ("--version",), r"Kani Rust Verifier \S+", "just kani"),
    Engine("singular", "Singular", ("--version",), r"Singular for \S+ version \S+", "not in verify.sh"),
    Engine("msolve", "msolve", ("-V",), r"\d+\.\d+\.\d+", "not in verify.sh"),
)  # fmt: skip


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def run(argv: list[str], stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, input=stdin, capture_output=True, text=True, timeout=300
    )


def exec_target(script: pathlib.Path, engine: Engine) -> pathlib.Path | None:
    """The program a launcher script ends in: its last `exec`, as the shell's trace prints it."""
    shebang = script.read_bytes()[:256].split(b"\n", 1)[0]
    if not shebang.startswith(b"#!"):
        return None
    shell = shebang[2:].decode().split()
    trace = run([*shell, "-x", str(script), *engine.args], engine.stdin).stderr
    found = re.findall(r"^\++ exec '?(/[^'\s]+)", trace, re.M)
    return pathlib.Path(found[-1]) if found else None


def library(libdir: str) -> pathlib.Path:
    return pathlib.Path(libdir.strip()) / "libflint.so"


def owner(path: pathlib.Path) -> str:
    if shutil.which("rpm") is None:
        return "-"
    done = run(["rpm", "-qf", "--qf", "%{NEVRA}\n", str(path)])
    return done.stdout.splitlines()[0] if done.returncode == 0 and done.stdout else "-"


def probe(engine: Engine) -> dict[str, str] | None:
    """The engine as installed here, or None when its command is not on PATH."""
    command = shutil.which(engine.command)
    if command is None:
        return None
    done = run([command, *engine.args], engine.stdin)
    if engine.name == "flint" and done.returncode != 0:
        return None
    found = re.search(engine.pattern, done.stdout + done.stderr)
    version = found.group(0) if found else "?"
    if engine.name == "kani":
        cbmc = re.search(r"CBMC \S+", done.stdout + done.stderr)
        version += f" ({cbmc.group(0)})" if cbmc else ""
    path = pathlib.Path(command).resolve()
    if engine.binary:
        out = run(list(engine.binary)).stdout
        path = (
            library(out) if engine.name == "flint" else pathlib.Path(out.strip())
        ).resolve()
    elif (target := exec_target(path, engine)) is not None:
        path = target.resolve()
    return {
        "engine": engine.name,
        "version": version,
        "sha256": sha256(path) if path.is_file() else "?",
        "package": owner(path),
        "gate": engine.gate,
    }


def julia_asserts(root: pathlib.Path) -> dict[str, tuple[str, str]]:
    """Each package a Julia script asserts a version of: the bound and the script that asserts it."""
    bounds: dict[str, tuple[str, str]] = {}
    for directory in JULIA_SCRIPTS:
        for script in sorted((root / directory).glob("*.jl")):
            text = script.read_text(encoding="utf-8")
            for package, bound in re.findall(
                r'pkgversion\((\w+)\) >= v"([^"]+)"', text
            ):
                bounds[package] = (bound, f"{directory}/{script.name}")
    return bounds


def depot_versions(package: str) -> list[str]:
    depots = os.environ.get("JULIA_DEPOT_PATH", "") or str(
        pathlib.Path.home() / ".julia"
    )
    versions = set()
    for depot in filter(None, depots.split(os.pathsep)):
        for project in pathlib.Path(depot).glob(f"packages/{package}/*/Project.toml"):
            found = re.search(
                r'^version = "([^"]+)"', project.read_text(encoding="utf-8"), re.M
            )
            if found:
                versions.add(found.group(1))
    return sorted(versions, key=release)


def release(version: str) -> tuple[int, ...]:
    return tuple(
        int(part) for part in re.findall(r"\d+", version.split("+")[0].split("-")[0])
    )


def names(root: pathlib.Path) -> list[str]:
    """Every row a manifest holds, in its order."""
    return [engine.name for engine in ENGINES] + [
        f"julia:{package}" for package in sorted(julia_asserts(root))
    ]


def installed(root: pathlib.Path) -> tuple[list[dict[str, str]], list[str]]:
    """The rows this machine gives, and the names whose command it does not have."""
    rows, missing = [], []
    for engine in ENGINES:
        row = probe(engine)
        if row is None:
            missing.append(engine.name)
        else:
            rows.append(row)
    for package, (bound, script) in sorted(julia_asserts(root).items()):
        versions = depot_versions(package)
        name = f"julia:{package}"
        if not versions:
            missing.append(name)
            continue
        row = {
            "engine": name,
            "version": ",".join(versions),
            "sha256": "-",
            "package": "-",
        }
        rows.append(row | {"gate": f"{script} asserts >= {bound}"})
    return rows, missing


def read(path: pathlib.Path) -> dict[str, dict[str, str]]:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line and line[0] != "#"
    ]
    if not lines or tuple(lines[0].split("\t")) != FIELDS:
        sys.exit(f"{path}: the first row is not the header {FIELDS}")
    rows = {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != len(FIELDS):
            sys.exit(f"{path}: malformed row {line!r}")
        rows[cells[0]] = dict(zip(FIELDS, cells, strict=True))
    return rows


def write(path: pathlib.Path, rows: list[dict[str, str]]) -> None:
    body = ["\t".join(FIELDS)] + [
        "\t".join(row[field] for field in FIELDS) for row in rows
    ]
    path.write_text(HEADER + "\n".join(body) + "\n", encoding="utf-8")


def drift(
    pinned: dict[str, dict[str, str]],
    rows: list[dict[str, str]],
    root: pathlib.Path,
) -> list[tuple[str, str, str]]:
    """(engine, status, detail) for every row of the manifest and every engine it lacks."""
    here = {row["engine"]: row for row in rows}
    bounds = julia_asserts(root)
    report = []
    for name, want in pinned.items():
        got = here.get(name)
        if got is None:
            report.append(
                (name, "missing", f"pinned {want['version']}; not installed here")
            )
        elif got["version"] != want["version"]:
            report.append((name, "changed", f"{want['version']} -> {got['version']}"))
        elif (got["sha256"], got["package"]) != (want["sha256"], want["package"]):
            detail = f"{want['package']} {want['sha256'][:12]} -> {got['package']} {got['sha256'][:12]}"
            report.append((name, "rebuilt", detail))
        else:
            report.append((name, "same", got["version"]))
        package = name.removeprefix("julia:")
        if got is not None and name != package and package in bounds:
            bound = bounds[package][0]
            if not any(release(v) >= release(bound) for v in got["version"].split(",")):
                report.append(
                    (
                        name,
                        "below",
                        f"{got['version']} < {bound}, which the script asserts",
                    )
                )
    for name in sorted(set(here) - set(pinned)):
        report.append(
            (name, "unpinned", f"{here[name]['version']} is not in the manifest")
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    parser.add_argument("--allow-rebuilt", action="store_true")
    parser.add_argument("--expected-missing", action="append", metavar="PATTERN")
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    args = parser.parse_args()
    rows, missing = installed(ROOT)
    if args.write:
        pinned = read(args.manifest) if args.manifest.exists() else {}
        unpinned = [name for name in missing if name not in pinned]
        if unpinned:
            print(
                f"refused: {', '.join(unpinned)} neither installed nor pinned; a manifest records every engine"
            )
            return 1
        unknown = [
            row["engine"] for row in rows if "?" in (row["version"], row["sha256"])
        ]
        if unknown:
            print(f"refused: no version or no file for {', '.join(unknown)}")
            return 1
        for name in missing:
            print(f"kept {name} {pinned[name]['version']}: not installed here")
        here = {row["engine"]: row for row in rows}
        written = [here.get(name) or pinned[name] for name in names(ROOT)]
        write(args.manifest, written)
        print(f"wrote {len(written)} rows to {args.manifest}")
        return 0
    pinned = read(args.manifest)
    report = drift(pinned, rows, ROOT)

    def is_red(name: str, status: str) -> bool:
        if status == "rebuilt":
            return not (args.allow_rebuilt and pinned[name]["package"] == "-")
        if status == "missing":
            return args.expected_missing is not None and not any(
                fnmatch.fnmatchcase(name, pattern) for pattern in args.expected_missing
            )
        return status in {"changed", "below", "unpinned"}

    for name, status, detail in report:
        mark = "red" if is_red(name, status) else ("warn" if status != "same" else "")
        print(f"{name:24} {status:9} {mark:5} {detail}")
    red = {name for name, status, _ in report if is_red(name, status)}
    absent = sorted(
        name for name, status, _ in report if status == "missing" and name in red
    )
    drifted = sorted(red - set(absent))
    if absent:
        print(
            f"missing: {', '.join(absent)}; only {', '.join(args.expected_missing)} may be"
        )
    if drifted:
        print(
            f"drift in {', '.join(drifted)}: run derivations/verify.sh --strict on them, then --write"
        )
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main())
