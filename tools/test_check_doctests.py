#!/usr/bin/env python3
"""`tools/check-doctests.py --check` exits 1 on a planted violation of each kind it is for.

    uv run --no-project python -I tools/test_check_doctests.py

Rule 16 of `plans/18`: a checker is shown red on a planted defect before it is trusted. Each test
builds a throwaway workspace that passes, plants one violation, and runs a copy of the checker inside
it, so the exit code under test is the one `just gates` reads.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

TOOLS = pathlib.Path(__file__).resolve().parent
CHECKER = "check-doctests.py"
LIB = "crates/x/src/lib.rs"
FLAT = "crates/x/src/flat.rs"
MANIFEST = "crates/x/Cargo.toml"
FENCE = "```"
TREE = {
    MANIFEST: '[package]\nname = "x"\n\n[package.metadata.docs.rs]\nall-features = true\n\n'
    '[features]\ndefault = ["std"]\nstd = []\nextra = []\n',
    LIB: "\n".join(
        [
            "//! A scratch crate.",
            "//!",
            "//! # Example",
            "//!",
            f"//! {FENCE}",
            "//! assert_eq!(x::one(), 1);",
            f"//! {FENCE}",
            "",
            "#[cfg(doctest)]",
            '#[doc = include_str!("../README.md")]',
            "struct ReadmeDoctests;",
            "",
            "pub mod tree;",
            "mod flat;",
            "pub use flat::one;",
            "",
        ]
    ),
    "crates/x/src/tree.rs": "\n".join(
        [
            "//! A public module whose example sits in a submodule.",
            "pub mod leaf;",
            "",
        ]
    ),
    "crates/x/src/tree/leaf.rs": "\n".join(
        [
            "/// Two.",
            "///",
            f"/// {FENCE}rust",
            "/// assert_eq!(x::tree::leaf::two(), 2);",
            f"/// {FENCE}",
            "pub fn two() -> u8 { 2 }",
            "",
        ]
    ),
    FLAT: "\n".join(
        [
            f"/// {FENCE}text",
            "/// one = 1",
            f"/// {FENCE}",
            "///",
            f"/// {FENCE}",
            "/// assert_eq!(x::one(), 1);",
            f"/// {FENCE}",
            "pub fn one() -> u8 { 1 }",
            "",
        ]
    ),
    # The exempt crates of the real tree, so that the untouched exemptions name families.
    "crates/spacelab-python/Cargo.toml": '[package]\nname = "spacelab-python"\n\n'
    "[package.metadata.docs.rs]\nall-features = true\n",
    "crates/spacelab-python/src/lib.rs": "//! Bindings.\n\n"
    '#[cfg(doctest)]\n#[doc = include_str!("../README.md")]\nstruct ReadmeDoctests;\n',
    "crates/spacelab-ephemeris/Cargo.toml": '[package]\nname = "spacelab-ephemeris"\n\n'
    "[package.metadata.docs.rs]\nall-features = true\n",
    "crates/spacelab-ephemeris/src/lib.rs": "//! Kernels.\n\npub mod bridge;\n\n"
    '#[cfg(doctest)]\n#[doc = include_str!("../README.md")]\nstruct ReadmeDoctests;\n',
    "crates/spacelab-ephemeris/src/bridge.rs": "//! A bridge.\n",
    "crates/spacelab-python-harness/Cargo.toml": '[package]\nname = "spacelab-python-harness"\n'
    "publish = false\n",
    "crates/spacelab-python-harness/src/lib.rs": "//! The module.\n",
}


def run(plant: Callable[[pathlib.Path], None]) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for name, text in TREE.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        (root / "tools").mkdir()
        shutil.copy(TOOLS / CHECKER, root / "tools" / CHECKER)
        plant(root)
        done = subprocess.run(
            [sys.executable, "-I", str(root / "tools" / CHECKER), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        return done.returncode, done.stdout + done.stderr


def edit(root: pathlib.Path, name: str, old: str, new: str) -> None:
    text = (root / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    (root / name).write_text(text.replace(old, new), encoding="utf-8")


def test_the_untouched_tree_passes() -> None:
    code, out = run(lambda _root: None)
    assert code == 0, out


def test_an_example_turned_to_text_fails() -> None:
    leaf = "crates/x/src/tree/leaf.rs"
    code, out = run(lambda root: edit(root, leaf, f"{FENCE}rust", f"{FENCE}text"))
    assert code == 1 and "no runnable example and not exempt: x::tree" in out, out


def test_an_example_that_is_only_compiled_fails() -> None:
    def plant(root: pathlib.Path) -> None:
        edit(root, FLAT, f"///\n/// {FENCE}\n", f"///\n/// {FENCE}no_run\n")

    code, out = run(plant)
    assert code == 1 and "no runnable example and not exempt: x::flat" in out, out


def test_a_root_without_an_example_section_fails() -> None:
    code, out = run(lambda root: edit(root, LIB, "//! # Example", "//! # Usage"))
    assert code == 1 and "no runnable example and not exempt: x::<root>" in out, out


def test_a_new_public_module_without_an_example_fails() -> None:
    def plant(root: pathlib.Path) -> None:
        edit(root, LIB, "pub mod tree;", "pub mod tree;\npub mod bare;")
        (root / "crates/x/src/bare.rs").write_text("//! Bare.\n", encoding="utf-8")

    code, out = run(plant)
    assert code == 1 and "no runnable example and not exempt: x::bare" in out, out


def test_a_readme_not_handed_to_rustdoc_fails() -> None:
    code, out = run(lambda root: edit(root, LIB, "#[cfg(doctest)]\n", ""))
    want = "x: src/lib.rs does not hand ../README.md to rustdoc under cfg(doctest)"
    assert code == 1 and want in out, out


def test_docs_rs_listing_every_feature_passes() -> None:
    code, out = run(
        lambda root: edit(root, MANIFEST, "all-features = true", 'features = ["extra"]')
    )
    assert code == 0, out


def test_docs_rs_without_a_feature_fails() -> None:
    def plant(root: pathlib.Path) -> None:
        edit(root, MANIFEST, "all-features = true", 'features = ["extra"]')
        edit(
            root,
            MANIFEST,
            "[package.metadata.docs.rs]\n",
            "[package.metadata.docs.rs]\nno-default-features = true\n",
        )

    code, out = run(plant)
    want = "x: Cargo.toml does not ask docs.rs for all features (missing: std)"
    assert code == 1 and want in out, out


def test_an_exemption_whose_family_has_an_example_fails() -> None:
    def plant(root: pathlib.Path) -> None:
        lib = "crates/spacelab-python/src/lib.rs"
        edit(
            root,
            lib,
            "//! Bindings.\n",
            f"//! Bindings.\n//!\n//! # Example\n//!\n//! {FENCE}\n//! {FENCE}\n",
        )

    code, out = run(plant)
    want = "stale exemption: spacelab-python::<root> (now has an example"
    assert code == 1 and want in out, out


def test_an_exemption_whose_crate_is_gone_fails() -> None:
    code, out = run(
        lambda root: shutil.rmtree(root / "crates" / "spacelab-python-harness")
    )
    want = "stale exemption: spacelab-python-harness::<root> (names no family)"
    assert code == 1 and want in out, out


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
