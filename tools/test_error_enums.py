#!/usr/bin/env python3
"""`tools/error-enums.py --check` passes when every public error enum is `#[non_exhaustive]`, and
fails each planted defect (rule 16).

    python3 tools/test_error_enums.py

Writes rustdoc-shaped JSON for every published crate into a temporary directory and runs the tool on
it with `--doc`. One crate holds an error enum that implements `core::error::Error`, one named
`…Error` with no impl, a public data enum, an error enum rustdoc marks private, and a re-export of
another crate's error. The clean set must pass with a count of exactly two; an exhaustive error
enum, an exhaustive name-only error enum, and a crate whose JSON is missing must each fail.
Standard library only.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "error-enums.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("error_enums", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def enum(
    i: int,
    name: str,
    impls: list[int],
    closed: bool,
    *,
    crate: int = 0,
    public: bool = True,
):
    return {
        "id": i,
        "crate_id": crate,
        "name": name,
        "visibility": "public" if public else "default",
        "attrs": ["non_exhaustive"] if closed else [],
        "inner": {"enum": {"impls": impls}},
    }


def impl(i: int, trait: int):
    return {
        "id": i,
        "crate_id": 0,
        "name": None,
        "visibility": "default",
        "attrs": [],
        "inner": {"impl": {"trait": {"id": trait, "path": "Error"}}},
    }


def doc(*, impl_closed: bool = True, name_closed: bool = True) -> dict:
    items = [
        enum(1, "ParseError", [2], impl_closed),
        impl(2, 90),
        enum(3, "SolveError", [], name_closed),
        enum(4, "Frame", [], False),
        enum(5, "HiddenError", [6], False, public=False),
        impl(6, 90),
        enum(7, "ForeignError", [8], False, crate=1),
        impl(8, 90),
    ]
    paths = {
        "90": {"path": ["core", "error", "Error"]},
        "1": {"path": ["demo", "parse", "ParseError"]},
        "3": {"path": ["demo", "solve", "SolveError"]},
    }
    return {"index": {str(it["id"]): it for it in items}, "paths": paths}


def run(doc_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), "--doc", str(doc_dir), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )


def write(
    doc_dir: Path, names: list[str], special: dict, skip: str | None = None
) -> None:
    for path in doc_dir.glob("*.json"):
        path.unlink()
    for name in names:
        if name == skip:
            continue
        body = special if name == names[0] else {"index": {}, "paths": {}}
        (doc_dir / f"{name.replace('-', '_')}.json").write_text(json.dumps(body))


def main() -> int:
    tool = load_tool()
    names = [name for name, _ in tool.published()]
    failures: list[str] = []

    found = tool.error_enums(doc())
    expected = [
        ("demo::parse::ParseError", "impl Error", True),
        ("demo::solve::SolveError", "name only", True),
    ]
    if found != expected:
        failures.append(f"counted {found}, expected {expected}")

    with tempfile.TemporaryDirectory() as tmp:
        doc_dir = Path(tmp)
        write(doc_dir, names, doc())
        done = run(doc_dir)
        if done.returncode != 0 or "2 public error enums" not in done.stdout:
            failures.append(f"the clean set fails:\n{done.stdout}{done.stderr}")

        planted = [
            ("an exhaustive error enum", doc(impl_closed=False), None),
            ("an exhaustive name-only error enum", doc(name_closed=False), None),
            ("a crate without JSON", doc(), names[-1]),
        ]
        for what, body, skip in planted:
            write(doc_dir, names, body, skip)
            if run(doc_dir).returncode == 0:
                failures.append(f"planted {what} passed")

    for failure in failures:
        print(failure, file=sys.stderr)
    if not failures:
        print(f"the clean set passes with 2 enums; {len(planted)} planted defects fail")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
