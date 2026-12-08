#!/usr/bin/env python3
"""`tools/check-platform-libm.py --check` exits 1 on a planted platform-libm call of each kind.

    uv run --no-project python -I tools/test_check_platform_libm.py

Rule 16 of `plans/18`: a checker is shown red on a planted defect before it is trusted. Each test
builds a throwaway tree that passes, plants one change, and runs a copy of the checker inside it, so
the exit code under test is the one `just gates` reads.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

TOOLS = pathlib.Path(__file__).resolve().parent
CHECKER = "check-platform-libm.py"
REGISTER = "derivations/platform_libm_sites.tsv"
WITH_LIBM = "crates/a/src/lib.rs"
WITHOUT_LIBM = "crates/b/src/lib.rs"
# One crate with `libm`, whose shipped code calls it and a `Scalar` method; one without, which keeps
# a registered platform call. Comments, strings, a raw string and the test module say `sin(` and
# `powf(` in every way the scan must not count.
TREE = {
    "crates/a/Cargo.toml": '[package]\nname = "a"\n\n[dependencies]\nlibm = "0.2"\n',
    WITH_LIBM: "\n".join(
        [
            "//! Calls `x.sin()` only through `libm`.",
            "use spacelab_autodiff::Scalar;",
            "",
            "/// Not `y.powf(2.0)`: /* x.cos() */",
            "pub fn f(x: f64) -> f64 {",
            '    let _ = "x.exp()";',
            '    let _ = r#"a "quoted" x.ln()"#;',
            "    let _ = '\"';",
            "    libm::sin(x) + libm::pow(x, 2.0)",
            "}",
            "",
            "pub fn g<S: Scalar>(x: S) -> S {",
            "    x.sin()",
            "}",
            "",
            "#[cfg(test)]",
            "mod tests {",
            "    #[test]",
            "    fn reference() {",
            "        assert!((1.0_f64.sin() - super::f(1.0)).abs() < 2.0);",
            "    }",
            "}",
            "",
        ]
    ),
    "crates/b/Cargo.toml": '[package]\nname = "b"\n\n[dependencies]\nspacelab-core = "0.3"\n',
    WITHOUT_LIBM: "pub fn h(x: f64) -> f64 {\n    x.cos()\n}\n",
    REGISTER: "\n".join(
        [
            "# Columns: path\tname\tcount\troute\treason",
            f"{WITH_LIBM}\tsin\t1\ttrait\tgeneric S: Scalar",
            f"{WITHOUT_LIBM}\tcos\t1\tplatform\tno libm dependency",
            "# inventory",
            "crates/a/src/lib.rs\t9\t5\tf64::sin\tlibm::sin",
            "",
        ]
    ),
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
    (root / name).write_text(text.replace(old, new, 1), encoding="utf-8")


def test_the_untouched_tree_passes() -> None:
    code, out = run(lambda _root: None)
    assert code == 0 and "1 trait calls and 1 platform calls" in out, out


def test_a_planted_inherent_call_fails() -> None:
    code, out = run(lambda root: edit(root, WITH_LIBM, "libm::sin(x) +", "x.sin() +"))
    want = f"{WITH_LIBM}: 2 `sin` in shipped code (lines 9, 13), the register says 1"
    assert code == 1 and want in out, out


def test_a_planted_powi_fails() -> None:
    code, out = run(
        lambda root: edit(root, WITH_LIBM, "libm::pow(x, 2.0)", "x.powi(2)")
    )
    assert code == 1 and f"{WITH_LIBM}: 1 `powi` in shipped code" in out, out


def test_a_planted_path_call_split_over_lines_fails() -> None:
    code, out = run(
        lambda root: edit(
            root, WITH_LIBM, "libm::pow(x, 2.0)", "f64::\n        powf(x, 2.0)"
        )
    )
    assert code == 1 and f"{WITH_LIBM}: 1 `powf` in shipped code" in out, out


def test_num_traits_in_shipped_code_fails() -> None:
    code, out = run(
        lambda root: edit(
            root, WITH_LIBM, "use spacelab_autodiff::Scalar;", "use num_traits::Float;"
        )
    )
    assert code == 1 and f"{WITH_LIBM}: 1 `num_traits` in shipped code" in out, out


def test_a_call_in_a_test_comment_or_string_passes() -> None:
    def plant(root: pathlib.Path) -> None:
        edit(
            root,
            WITH_LIBM,
            "fn reference() {",
            "fn reference() {\n        let _ = 2.0_f64.exp();",
        )
        edit(root, WITH_LIBM, '"x.exp()"', '"x.exp() \\" y.ln()"')

    code, out = run(plant)
    assert code == 0, out


def test_a_platform_row_in_a_crate_with_libm_fails() -> None:
    def plant(root: pathlib.Path) -> None:
        edit(root, "crates/b/Cargo.toml", 'spacelab-core = "0.3"', 'libm = "0.2"')

    code, out = run(plant)
    want = (
        f"{WITHOUT_LIBM}: a `platform` row for `cos` in a crate that depends on `libm`"
    )
    assert code == 1 and want in out, out


def test_a_stale_row_fails() -> None:
    code, out = run(lambda root: edit(root, WITHOUT_LIBM, "x.cos()", "x"))
    want = f"{WITHOUT_LIBM}: 0 `cos` in shipped code (lines none), the register says 1"
    assert code == 1 and want in out, out


def test_a_malformed_row_fails() -> None:
    code, out = run(lambda root: edit(root, REGISTER, "\tplatform\t", "\tstd\t"))
    assert code == 1 and "not `path name count route reason`" in out, out


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
