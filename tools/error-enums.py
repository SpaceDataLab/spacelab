#!/usr/bin/env python3
"""List the public error enums of the published crates, and whether each is `#[non_exhaustive]`.

    python3 tools/error-enums.py [--doc DIR] [--check]

`docs/adr/0004-non-exhaustive-errors.md` decides that every public error enum is
`#[non_exhaustive]`, so that a new way to fail is not a breaking release. This counts them from what
the compiler says is public, not from the source: rustdoc's JSON holds an item only when a user can
name it, so an enum in a private module that nothing re-exports is not counted, and a re-export is
counted once, in the crate that defines it.

The JSON is built here, one `cargo rustdoc` per crate with every feature (the bridge crate with its
defaults: its features exclude each other), on the pinned stable compiler with `RUSTC_BOOTSTRAP=1`
for rustdoc's JSON output, as `cargo semver-checks` builds it. It is not read from
`$CARGO_TARGET_DIR/doc` as found: `cargo semver-checks` writes the baseline's JSON there under the
same file names, and a count of 0.3.0's enums passed once for the tree's.

An error enum is a public enum that implements `core::error::Error` (`std`'s is the same trait), or
whose name ends in `Error`; the second catches a `no_std` crate's error that has no impl, and the
listing says which rule matched. A crate is published unless its manifest says `publish = false`;
a crate whose JSON does not build is a failure, not a smaller count. `--doc DIR` reads JSON built
elsewhere instead.

`--check` exits 1 if any listed enum is exhaustive. Standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ERROR_TRAIT = ["core", "error", "Error"]


def published() -> list[tuple[str, Path]]:
    """`(name, crate directory)` of every workspace crate a registry receives."""
    out = []
    for manifest in sorted((ROOT / "crates").glob("*/Cargo.toml")):
        package = tomllib.loads(manifest.read_text(encoding="utf-8")).get("package", {})
        if package.get("publish", True) is not False:
            out.append((package["name"], manifest.parent))
    return out


def error_enums(doc: dict) -> list[tuple[str, str, bool]]:
    """`(path, rule, non_exhaustive)` of each public error enum the crate defines."""
    index, paths = doc["index"], doc["paths"]
    found = []
    for item in index.values():
        if item["crate_id"] != 0 or "enum" not in item["inner"]:
            continue
        if item["visibility"] != "public":
            continue
        traits = [
            paths.get(str(index[str(i)]["inner"]["impl"]["trait"]["id"]), {}).get(
                "path"
            )
            for i in item["inner"]["enum"]["impls"]
            if str(i) in index and index[str(i)]["inner"]["impl"].get("trait")
        ]
        if ERROR_TRAIT in traits:
            rule = "impl Error"
        elif item["name"].endswith("Error"):
            rule = "name only"
        else:
            continue
        where = paths.get(str(item["id"]), {}).get("path") or [item["name"]]
        found.append(("::".join(where), rule, "non_exhaustive" in item["attrs"]))
    return sorted(found)


def build(name: str, doc_dir: Path) -> str | None:
    """Build `name`'s rustdoc JSON into `doc_dir`; the error output if it fails."""
    features = [] if name == "spacelab-python" else ["--all-features"]
    done = subprocess.run(
        [
            "cargo",
            "rustdoc",
            "-q",
            "--locked",
            "-p",
            name,
            "--lib",
            *features,
            "--",
            "-Z",
            "unstable-options",
            "--output-format",
            "json",
        ],
        cwd=ROOT,
        env={**os.environ, "RUSTC_BOOTSTRAP": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    return None if done.returncode == 0 else done.stderr[-2000:]


def main() -> int:
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    given = "--doc" in sys.argv
    doc_dir = Path(sys.argv[sys.argv.index("--doc") + 1]) if given else target / "doc"
    problems, rows = [], []
    for name, _ in published():
        path = doc_dir / f"{name.replace('-', '_')}.json"
        if not given and (failed := build(name, doc_dir)):
            problems.append(f"{name}: rustdoc failed\n{failed}")
            continue
        if not path.exists():
            problems.append(f"{path}: missing")
            continue
        rows += error_enums(json.loads(path.read_text(encoding="utf-8")))

    for where, rule, closed in rows:
        print(
            f"{'non_exhaustive' if closed else 'exhaustive    '}  {rule:<10}  {where}"
        )
    closed = sum(1 for *_, c in rows if c)
    by_name = sum(1 for _, rule, _ in rows if rule == "name only")
    crates = len({where.split("::")[0] for where, *_ in rows})
    print(
        f"{len(rows)} public error enums in {crates} crates ({by_name} by name only); "
        f"{closed} #[non_exhaustive], {len(rows) - closed} exhaustive"
    )
    for problem in problems:
        print(problem, file=sys.stderr)
    if "--check" in sys.argv and closed != len(rows):
        problems.append(f"{len(rows) - closed} public error enums are exhaustive")
        print(problems[-1], file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
