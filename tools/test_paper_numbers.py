#!/usr/bin/env python3
"""`tools/paper-numbers.py` fails on a planted wrong number, in each of its three copies (rule 16).

    uv run --no-project python -I tools/test_paper_numbers.py

Builds a throwaway tree whose list, section and command agree, checks that it is green, then plants each
defect and checks that the run or `--check` is red and names the number. Standard library only, like the tool.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "paper_numbers", Path(__file__).with_name("paper-numbers.py")
)
assert spec is not None and spec.loader is not None
paper = importlib.util.module_from_spec(spec)
sys.modules["paper_numbers"] = paper
spec.loader.exec_module(paper)

SECTION = """## 10 · Models

### 10.36 The folds

The family folds, 95 %:

| rows | SDTM-1 | difference |
|---|---|---|
| all, 365 146 | **20.83** % | −24.84 [−34.60,
−16.16] |

### 10.37 Another section

The folds score 99.9 %.
"""

PRINTER = """import pathlib, sys
print("365146 rows scored")
print()
print("all rows: 365146 rows")
print("level | difference")
print("year | -24.84 [-34.60, -16.16]")
print()
print("Ap >= 50: 4299 rows")
print("year | -11.55 [-16.68, -5.64]")
print("pooled: MAPE 20.834 %")
pathlib.Path(sys.argv[1], "extra.tsv").write_text("made by the command")
"""

LIST = """
[sets]
family = ["A", "B"]

[[commands]]
id = "folds"
run = "{python} -I tools/print-folds.py {out}"
cost = "fast"
data = ["data/{family}.npz"]

[[numbers]]
id = "family.mape"
value = "20.83"
metric = "MAPE, %"
set = "family folds"
state = "baseline"
r1 = "twin family.difference"
evidence = "held-out-fold"
section = "10.36"
stated = "| all, 365 146 | {} %"
command = "folds"
pattern = 'pooled: MAPE (\\S+) %'

[[numbers]]
id = "family.difference"
value = "−24.84 [−34.60, −16.16]"
metric = "MAPE difference, points"
set = "family folds"
state = "R1"
evidence = "held-out-fold"
section = "10.36"
stated = "% | {} |"
command = "folds"
block = "^all rows: "
pattern = '^year \\| (\\S+) \\[(\\S+), (\\S+)\\]$'

[[numbers]]
id = "family.rows"
value = "365 146"
metric = "rows"
set = "family folds"
state = "model-free"
evidence = "count"
section = "10.36"
stated = "| all, {} |"
command = "folds"
pattern = '^(\\d+) rows scored$'

[[pending]]
id = "blind.b1"
metric = "MAPE difference"
set = "the blind rows"
evidence = "blind-pending"
protocol = "docs/sdtm1-blind-protocol.md, B1"
"""


def build(root: Path) -> None:
    for name in ("tools", "docs", "data"):
        (root / name).mkdir()
    (root / "tools/print-folds.py").write_text(PRINTER, encoding="utf-8")
    (root / paper.VERIFICATION).write_text(SECTION, encoding="utf-8")
    # Not `str.format`: the list has braces of its own.
    (root / paper.LIST).write_text(
        LIST.replace("{python}", sys.executable), encoding="utf-8"
    )
    for name in ("A", "B"):
        (root / f"data/{name}.npz").write_bytes(b"fold")


def edit(root: Path, name: str, old: str, new: str) -> None:
    path = root / name
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{old!r} is in {name} {text.count(old)} times"
    path.write_text(text.replace(old, new), encoding="utf-8")


def run(root: Path, *argv: str) -> tuple[int, str]:
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        code = paper.main([one.replace("OUT", str(root / "out")) for one in argv], root)
    return code, said.getvalue()


def in_tree(test: Callable[[Path], None]) -> None:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        build(root)
        test(root)


def red(
    old: str,
    new: str,
    *expected: str,
    file: str = paper.LIST,
    argv: tuple = ("--check",),
) -> None:
    """Plant `new` for `old`; the tool must exit 1 and say every `expected` text."""

    def plant(root: Path) -> None:
        edit(root, file, old, new)
        code, said = run(root, *argv)
        assert code == 1, (new, code, said)
        for text in expected:
            assert text in said, (new, text, said)

    in_tree(plant)


RUN = ("--out", "OUT")
PRINT = "tools/print-folds.py"


def test_the_sound_tree_is_green_and_saves_its_outputs() -> None:
    def sound(root: Path) -> None:
        assert run(root, "--check")[0] == 0, run(root, "--check")
        code, said = run(root, *RUN, "--strict")
        assert code == 0 and "3 agree, 0 fail, 0 commands skipped, 1 pending" in said, (
            said
        )
        assert (root / "out/extra.tsv").is_file(), "{out} did not reach the command"
        code, said = run(root, "--reuse", "OUT")
        assert code == 0 and "3 agree" in said and "nothing run" in said, said

    in_tree(sound)


def test_a_wrong_number_in_the_list_fails_against_the_section() -> None:
    red(
        'value = "20.83"',
        'value = "20.38"',
        "family.mape",
        "the list says 20.38",
        "says 20.83",
    )
    red(
        "[−34.60, −16.16]",
        "[−34.60, −16.61]",
        "family.difference",
        "says −24.84 [−34.60, −16.61]",
    )
    red('value = "365 146"', 'value = "365 164"', "family.rows")


def test_a_wrong_number_in_the_section_fails() -> None:
    red("**20.83**", "**20.38**", "family.mape", file=paper.VERIFICATION)


def test_a_wrong_number_in_the_list_and_the_section_fails_against_the_output() -> None:
    def both(root: Path) -> None:
        edit(root, paper.LIST, 'value = "20.83"', 'value = "20.38"')
        edit(root, paper.VERIFICATION, "**20.83**", "**20.38**")
        assert run(root, "--check")[0] == 0
        code, said = run(root, *RUN)
        assert (
            code == 1
            and "FAIL family.mape: the list says 20.38, the output prints 20.834"
            in said
        )
        assert "2 agree, 1 fail" in said, said

    in_tree(both)


def test_a_wrong_number_in_the_output_fails() -> None:
    red("MAPE 20.834", "MAPE 20.836", "FAIL family.mape", file=PRINT, argv=RUN)
    red("-16.16", "16.16", "FAIL family.difference", file=PRINT, argv=RUN)
    red(
        "365146 rows scored",
        "365147 rows scored",
        "FAIL family.rows",
        file=PRINT,
        argv=RUN,
    )


def test_a_pattern_matches_once_or_fails() -> None:
    red(
        "MAPE 20.834",
        "mape 20.834",
        "FAIL family.mape",
        "0 times",
        file=PRINT,
        argv=RUN,
    )
    double = "pooled: MAPE 20.834 %\\npooled: MAPE 20.834"
    red(
        "pooled: MAPE 20.834",
        double,
        "FAIL family.mape",
        "2 times",
        file=PRINT,
        argv=RUN,
    )
    red(
        'block = "^all rows: "',
        'block = "^rows: "',
        "FAIL family.difference",
        "0 times",
        argv=RUN,
    )
    red('block = "^all rows: "\n', "", "FAIL family.difference", "2 times", argv=RUN)


def test_fewer_digits_than_the_list_fail() -> None:
    red("MAPE 20.834", "MAPE 20.8", "fewer digits", file=PRINT, argv=RUN)


def test_a_failing_command_fails_every_number_it_carries() -> None:
    names = ("FAIL family.mape", "FAIL family.difference", "FAIL family.rows", "exit 3")
    red('print("365146 rows scored")', "sys.exit(3)", *names, file=PRINT, argv=RUN)


def test_missing_data_is_a_named_skip_and_never_a_pass() -> None:
    def missing(root: Path) -> None:
        (root / "data/B.npz").unlink()
        code, said = run(root, *RUN)
        assert (
            code == 2 and "SKIP folds: no data/B.npz" in said and "family.mape" in said
        ), said
        assert run(root, *RUN, "--strict")[0] == 1

    in_tree(missing)


def test_fast_skips_a_slow_command_by_name() -> None:
    def slow(root: Path) -> None:
        edit(root, paper.LIST, 'cost = "fast"', 'cost = "slow"')
        code, said = run(root, *RUN, "--fast")
        assert code == 2 and "SKIP folds: slow" in said, said
        assert run(root, *RUN)[0] == 0

    in_tree(slow)


def test_reuse_refuses_an_edited_output_and_another_command() -> None:
    def edited(root: Path) -> None:
        run(root, *RUN)
        saved = root / "out/folds.txt"
        text = saved.read_text(encoding="utf-8")
        saved.write_text(text.replace("20.834", "20.830"), encoding="utf-8")
        code, said = run(root, "--reuse", "OUT")
        assert code == 1 and "edited after the run" in said, said
        saved.write_text(text, encoding="utf-8")
        edit(root, paper.LIST, "print-folds.py {out}", "print-folds.py {out} --other")
        code, said = run(root, "--reuse", "OUT")
        assert code == 1 and "another command" in said, said

    in_tree(edited)


def test_one_id_runs_alone_and_an_unknown_id_is_refused() -> None:
    def one(root: Path) -> None:
        code, said = run(root, *RUN, "--id", "family.rows")
        assert code == 0 and "1 agree" in said, said
        assert run(root, *RUN, "--id", "family.row")[0] == 2

    in_tree(one)


def test_check_refuses_a_malformed_entry() -> None:
    red('id = "family.rows"', 'id = "family.mape"', "an id is given once")
    red('state = "R1"', 'state = "R2"', "state 'R2'")
    red('evidence = "count"', 'evidence = "guess"', "evidence 'guess'")
    red('r1 = "twin family.difference"', 'r1 = "twin family.gone"', "'family.gone'")
    red(
        'r1 = "twin family.difference"',
        'r1 = "twin family.rows"',
        "'family.rows', which is not an R1 number",
    )
    red('r1 = "twin family.difference"\n', "", "says in `r1`")
    red("data/{family}.npz", "data/{familly}.npz", "names no set")
    red(
        "tools/print-folds.py {out}",
        "tools/gone.py {out}",
        "tools/gone.py does not exist",
    )
    red(
        'set = "family folds"\nstate = "R1"',
        'numerator = "x"\nset = "f"\nstate = "R1"',
        "a ratio",
    )
    red(
        "pattern = '^(\\d+) rows",
        "tolerance = 1\npattern = '^(\\d+) rows",
        "a tolerance",
    )
    red(r"MAPE (\S+) %", r"MAPE \S+ %", "0 groups for 1 numbers")
    red(
        'section = "10.36"\nstated = "| all, {} |"',
        'section = "10.99"\nstated = "{}"',
        "no §10.99",
    )
    red(
        'evidence = "blind-pending"',
        'evidence = "blind-pending"\nvalue = "1.0"',
        "no value",
    )


def test_a_baseline_number_may_say_r1_is_not_stated() -> None:
    def stated(root: Path) -> None:
        edit(
            root, paper.LIST, 'r1 = "twin family.difference"', 'r1 = "not stated: none"'
        )
        assert run(root, "--check")[0] == 0

    in_tree(stated)


def test_a_statement_is_unique_and_in_the_cited_section() -> None:
    red(
        "The family folds, 95 %:",
        "| all, 365 146 | 20.83 %",
        "states it 2 times",
        file=paper.VERIFICATION,
    )
    red(
        'section = "10.36"\nstated = "| all, 365 146',
        'section = "10.37"\nstated = "| all, 365 146',
        "no text",
    )


def test_a_private_statement_does_not_count() -> None:
    red(
        "| all, 365 146 |",
        f"<!-- {paper.PRIVATE} --> | all, 365 146 |",
        "no text",
        file=paper.VERIFICATION,
    )


def test_a_private_block_goes_and_the_text_around_it_stays() -> None:
    block = (
        f"<!-- {paper.PRIVATE}-begin -->\nhidden {{}}\n<!-- {paper.PRIVATE}-end -->\n"
    )
    text = f"### 10.1 One\nfirst\n{block.format(1)}second\n{block.format(2)}### 10.2 Two\nthird\n"
    assert paper.sections(text) == {
        "10.1": "### 10.1 One first second ",
        "10.2": "### 10.2 Two third",
    }


def test_agreement_is_at_the_listed_digits_and_a_tie_agrees() -> None:
    def agree(listed: str, printed: str, tolerance: str | None = None) -> bool:
        allowed = None if tolerance is None else Decimal(tolerance)
        return paper.disagreement(Decimal(listed), Decimal(printed), allowed) is None

    assert agree("20.8", "20.83") and agree("20.8", "20.85") and agree("20.9", "20.85")
    assert (
        not agree("20.8", "20.86")
        and not agree("20.8", "20.9")
        and not agree("20.83", "20.8")
    )
    assert agree("30", "30.4", "0.5") and not agree("30", "30.6", "0.5")


def main() -> int:
    tests = [
        value for name, value in sorted(globals().items()) if name.startswith("test_")
    ]
    for test in tests:
        test()
    print(f"paper-numbers: {len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
