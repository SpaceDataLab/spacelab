#!/usr/bin/env python3
"""A form the harness can read and the ledger does not count fails `tools/check-sdtm-ledger.py` (rule 16).

    python3 tools/test_check_sdtm_ledger.py

Builds a throwaway tree with both registries and a ledger section (its count line and the sentence that
splits it by registry) that agree, checks that it is green,
then plants each defect and checks that it is red. Standard library only, like the check.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_sdtm_ledger", Path(__file__).with_name("check-sdtm-ledger.py")
)
assert spec is not None and spec.loader is not None
ledger = importlib.util.module_from_spec(spec)
sys.modules["check_sdtm_ledger"] = ledger
spec.loader.exec_module(ledger)

HARNESS = 'FORM = {"caps": "x"}\nFIELDS: dict = {\n    "default": FORM,\n    "rival": {**FORM, "r": 1},\n}\n'
METHODS = 'METHODS = ("bins6", "continuous")\n'
SECTION = """# Ledger

## Every form the harness has read

**4 forms in the harness's registries, 2 of them read since 2026-11-11.** Prose. Since then it has read 1
fields of the density and 1 rival uncertainties.

| form | registry | first read | where | read on | what it chose |
|---|---|---|---|---|---|
| `default` | `evaluate-sdtm.py` | 2026-11-01 | §1 | family | baseline |
| `bins6` | `uncertainty-scores.py` | 2026-09-14 | §2 | family | shipped |
| `rival` | `evaluate-sdtm.py` | 2026-11-11 | §3 | family | out |
| `continuous` | `uncertainty-scores.py` | 2026-11-12 | §4 | family | better |

## Registered before the read
"""


def build(root: Path, runs: tuple[str, ...] | None) -> None:
    (root / "tools").mkdir()
    (root / "docs").mkdir()
    (root / "tools/evaluate-sdtm.py").write_text(HARNESS, encoding="utf-8")
    (root / "tools/uncertainty-scores.py").write_text(METHODS, encoding="utf-8")
    (root / ledger.LEDGER).write_text(SECTION, encoding="utf-8")
    if runs is not None:
        for name in runs:
            (root / ledger.RUNS / name).mkdir(parents=True)
            (root / ledger.RUNS / name / "family-GOCE.npz").write_bytes(b"")
        # A directory of storm tables, no fold results: not a run of a form.
        (root / ledger.RUNS / "storm-tables").mkdir()
        (root / ledger.RUNS / "storm-tables" / "default-GOCE.csv").write_text("")


def run(change=None, runs=("default", "default-legacy", "rival")):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root, runs)
        if change is not None:
            change(root)
        try:
            return ledger.check(root)
        except ledger.Malformed as error:
            return [f"malformed: {error}"], []


def edit(root: Path, rel: str, old: str, new: str) -> None:
    text = (root / rel).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    (root / rel).write_text(text.replace(old, new), encoding="utf-8")


def main() -> int:
    problems, notes = run()
    assert problems == [] and notes == [], (problems, notes)
    problems, notes = run(runs=None)
    assert problems == [] and len(notes) == 1 and "not on disk" in notes[0], notes

    defects = {
        "a new field with no row": lambda r: edit(
            r,
            "tools/evaluate-sdtm.py",
            '    "rival"',
            '    "batch_rival": FORM,\n    "rival"',
        ),
        "a new uncertainty method with no row": lambda r: edit(
            r,
            "tools/uncertainty-scores.py",
            '"continuous")',
            '"continuous", "conformal")',
        ),
        "a row with no key": lambda r: edit(
            r,
            ledger.LEDGER,
            "\n\n## Registered",
            "\n| `ghost` | `evaluate-sdtm.py` | 2026-12-01 | §5 | family | x |\n\n## Registered",
        ),
        "a row under the wrong registry": lambda r: edit(
            r,
            ledger.LEDGER,
            "| `rival` | `evaluate-sdtm.py` |",
            "| `rival` | `uncertainty-scores.py` |",
        ),
        "a key with two rows": lambda r: edit(
            r,
            ledger.LEDGER,
            "\n\n## Registered",
            "\n| `rival` | `evaluate-sdtm.py` | 2026-11-11 | §3 | storm | out |\n\n## Registered",
        ),
        "a total that is not the table's": lambda r: edit(
            r, ledger.LEDGER, "**4 forms", "**5 forms"
        ),
        "a since-count that is not the table's": lambda r: edit(
            r, ledger.LEDGER, "2 of them read", "3 of them read"
        ),
        "a split sentence whose fields are not the table's": lambda r: edit(
            r, ledger.LEDGER, "read 1\nfields", "read 2\nfields"
        ),
        "a split sentence whose uncertainties are not the table's": lambda r: edit(
            r, ledger.LEDGER, "and 1 rival", "and 0 rival"
        ),
        "a split that moves one form between registries": lambda r: edit(
            r,
            ledger.LEDGER,
            "read 1\nfields of the density and 1 rival",
            "read 2\nfields of the density and 0 rival",
        ),
        "no split sentence": lambda r: edit(
            r, ledger.LEDGER, "Since then it has read", "It read"
        ),
        "a row dated across the cut": lambda r: edit(
            r,
            ledger.LEDGER,
            "| `rival` | `evaluate-sdtm.py` | 2026-11-11 |",
            "| `rival` | `evaluate-sdtm.py` | 2026-11-10 |",
        ),
        "a run directory of a form FIELDS no longer holds": lambda r: (
            (r / ledger.RUNS / "dropped").mkdir(),
            (r / ledger.RUNS / "dropped" / "storm-1.npz").write_bytes(b""),
        ),
        "a registry built at run time": lambda r: edit(
            r,
            "tools/uncertainty-scores.py",
            '("bins6", "continuous")',
            'tuple(["bins6", "continuous"])',
        ),
        "a key that is not a literal": lambda r: edit(
            r, "tools/evaluate-sdtm.py", '"rival": {', "NAME: {"
        ),
        "no count line": lambda r: edit(r, ledger.LEDGER, "**4 forms in", "4 forms in"),
        "a row in another shape": lambda r: edit(
            r,
            ledger.LEDGER,
            "| `bins6` | `uncertainty-scores.py` | 2026-09-14 |",
            "| `bins6` | uncertainty-scores.py | 2026-09-14 |",
        ),
    }
    for name, change in defects.items():
        problems, _ = run(change)
        assert problems, f"not caught: {name}"
        print(f"caught: {name}: {problems[0]}")
    print(
        f"tools/check-sdtm-ledger.py: green on the agreeing tree, red on {len(defects)} planted defects"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
