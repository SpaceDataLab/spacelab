#!/usr/bin/env python3
"""Every public entry point family of every crate has an example that `cargo test --doc` runs
(`plans/18` Ф32.J).

A family is read off the crate's `src/lib.rs`, not declared here:

  * the crate root -- its `//!` documentation has an `# Example` section, and the section's first
    fenced block is the example `tools/gen-readme.py` copies into the crate's README;
  * each `pub mod` that `lib.rs` declares;
  * each private `mod` that `lib.rs` re-exports from with `pub use`, the way a flat crate such as
    `spacelab-frames` shows its API.

A module family's files are `src/<name>.rs` and every file under `src/<name>/`. An example counts when
it is a fenced block in a `///` or `//!` comment that rustdoc compiles *and runs*: its info string is
empty or holds only `rust`, `should_panic` and an `edition` -- not `text`, another language,
`ignore`, `no_run` or `compile_fail`.

The README is the one example a crate shows on crates.io, and it is run as it ships: every published
crate's `lib.rs` hands the README to rustdoc under `cfg(doctest)`, so a broken README example fails
`cargo test --doc`. docs.rs builds what the manifest asks for, so every published crate asks it for
every feature it can build.

    uv run --no-project python -I tools/check-doctests.py           # the families, by crate
    uv run --no-project python -I tools/check-doctests.py --check   # fail on any of the cases below

`--check` fails when

  * a family has no runnable example and is not in EXEMPT;
  * an EXEMPT entry names no family of the tree, or a family that now has an example;
  * a published crate's `lib.rs` does not include `../README.md` under `cfg(doctest)`;
  * a published crate's `[package.metadata.docs.rs]` builds less than every feature: it sets
    `all-features = true`, or lists features that with the defaults cover all but the ones
    DOCS_RS_EXCLUDED names, with the reason docs.rs cannot build them.

Standard library only, like the other `check-*` tools.
"""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Families that cannot carry a runnable example, and why. The list can only shrink.
EXEMPT = {
    "spacelab-ephemeris::<root>": (
        "every entry point reads a JPL DE kernel, which the repository does not carry "
        "(tools/fetch-ephemeris.sh); its example is `no_run`, compiled but not run"
    ),
    "spacelab-ephemeris::bridge": (
        "reads a JPL DE kernel, which the repository does not carry; its example is `no_run`"
    ),
    "spacelab-python-harness::<root>": (
        "a `cdylib` with `doctest = false` that only loads spacelab-python into CPython; "
        "crates/spacelab-python/tests exercises it from Python"
    ),
    "spacelab-python::<root>": (
        "every entry point takes an interpreter token, and the default `extension-module` feature "
        "leaves the `Py*` symbols to the interpreter, so a doc test cannot link; "
        "crates/spacelab-python/tests is its example, run from Python"
    ),
}

# Features docs.rs cannot build, and why. Every other feature of a published crate is built there.
DOCS_RS_EXCLUDED = {
    "spacelab-python": {
        "test-interpreter": (
            "links libpython, which the default `extension-module` promises not to; the crate "
            "refuses the pair with `compile_error!`"
        ),
    },
}

PUB_MOD = re.compile(r"^\s*pub mod (\w+)\s*;", re.M)
PRIVATE_MOD = re.compile(r"^\s*mod (\w+)\s*;", re.M)
FENCE = re.compile(r"^\s*(?://!|///)\s?```\s*(.*?)\s*$")
EXAMPLE_HEADING = re.compile(r"^//!\s*#\s+Example\s*$")
RUNNABLE_TAGS = {"", "rust", "should_panic"}
README_DOCTEST = re.compile(
    r'#\[cfg\(doctest\)\]\s*#\[doc = include_str!\("\.\./README\.md"\)\]'
)


def runnable(info: str) -> bool:
    tags = {t.strip() for t in info.split(",")}
    return all(t in RUNNABLE_TAGS or t.startswith("edition") for t in tags)


def fences(path: pathlib.Path) -> list[str]:
    """The info string of every fenced block opened in a doc comment of `path`."""
    out = []
    inside = False
    for line in path.read_text(encoding="utf-8").splitlines():
        m = FENCE.match(line)
        if not m:
            continue
        if not inside:
            out.append(m.group(1))
        inside = not inside
    return out


def root_example(lib: pathlib.Path) -> bool:
    """Whether the crate doc's `# Example` section opens with a runnable fenced block."""
    head = []
    for line in lib.read_text(encoding="utf-8").splitlines():
        if not line.startswith("//!"):
            break
        head.append(line)
    for i, line in enumerate(head):
        if EXAMPLE_HEADING.match(line):
            for later in head[i + 1 :]:
                m = FENCE.match(later)
                if m:
                    return runnable(m.group(1))
            return False
    return False


def families(crate: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    src = crate / "src"
    lib = src / "lib.rs"
    text = lib.read_text(encoding="utf-8")
    names = PUB_MOD.findall(text)
    names += [
        m
        for m in PRIVATE_MOD.findall(text)
        if re.search(rf"^\s*pub use {m}::", text, re.M)
    ]
    out: dict[str, list[pathlib.Path]] = {"<root>": [lib]}
    for name in names:
        files = [src / f"{name}.rs"] if (src / f"{name}.rs").exists() else []
        if (src / name).is_dir():
            files += sorted((src / name).rglob("*.rs"))
        out[name] = files
    return out


def covered(family: str, files: list[pathlib.Path]) -> bool:
    if family == "<root>":
        return root_example(files[0])
    return any(runnable(info) for f in files for info in fences(f))


def crates() -> list[pathlib.Path]:
    return sorted(
        p.parent
        for p in (ROOT / "crates").glob("*/Cargo.toml")
        if (p.parent / "src" / "lib.rs").exists()
    )


def published(crate: pathlib.Path) -> bool:
    package = tomllib.loads((crate / "Cargo.toml").read_text(encoding="utf-8"))
    return package["package"].get("publish") is not False


def docs_rs_missing(crate: pathlib.Path) -> list[str]:
    """The features docs.rs would not build for `crate`, beyond the ones DOCS_RS_EXCLUDED names."""
    manifest = tomllib.loads((crate / "Cargo.toml").read_text(encoding="utf-8"))
    meta = manifest["package"].get("metadata", {}).get("docs", {}).get("rs", {})
    if meta.get("all-features") is True:
        return []
    features = manifest.get("features", {})
    built = set(meta.get("features", []))
    if not meta.get("no-default-features", False):
        built |= set(features.get("default", []))
    excluded = DOCS_RS_EXCLUDED.get(crate.name, {})
    return sorted(set(features) - {"default"} - built - set(excluded))


def main() -> int:
    check = "--check" in sys.argv[1:]
    seen: set[str] = set()
    missing: list[str] = []
    stale: list[str] = []
    problems: list[str] = []
    total = with_example = 0
    for crate in crates():
        fams = families(crate)
        bare = []
        exempt = []
        for family, files in fams.items():
            key = f"{crate.name}::{family}"
            seen.add(key)
            total += 1
            if covered(family, files):
                with_example += 1
                if key in EXEMPT:
                    stale.append(f"{key} (now has an example -- remove it from EXEMPT)")
            elif key in EXEMPT:
                exempt.append(family)
            else:
                bare.append(family)
                missing.append(key)
        print(
            f"{crate.name:26s} {len(fams) - len(bare) - len(exempt):3d}/{len(fams):<3d}"
            + (f"  exempt: {', '.join(exempt)}" if exempt else "")
            + (f"  no example: {', '.join(bare)}" if bare else "")
        )
        if published(crate):
            lib = (crate / "src" / "lib.rs").read_text(encoding="utf-8")
            if not README_DOCTEST.search(lib):
                problems.append(
                    f"{crate.name}: src/lib.rs does not hand ../README.md to rustdoc under cfg(doctest)"
                )
            if unbuilt := docs_rs_missing(crate):
                problems.append(
                    f"{crate.name}: Cargo.toml does not ask docs.rs for all features "
                    f"(missing: {', '.join(unbuilt)})"
                )
    stale += [f"{key} (names no family)" for key in EXEMPT if key not in seen]
    print(
        f"{with_example} of {total} families have a runnable example; {len(EXEMPT)} exempt"
    )
    if not check:
        return 0
    for key in missing:
        print(f"no runnable example and not exempt: {key}")
    for entry in stale:
        print(f"stale exemption: {entry}")
    for p in problems:
        print(p)
    return 1 if missing or stale or problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
