#!/usr/bin/env python3
"""Ф30.P's batch rule: which candidate forms of SDTM-1 enter, decided on printed numbers only.

The rule is clauses B1-B7 of `docs/sdtm-selection-ledger.md` ("The batch rule", row R3), committed before this
code and before any joint fit (`plans/18` rule 24). This tool applies them and adds nothing:

* (1) against a form b: the upper end of the 95 % interval of the paired MAPE difference `c - b` is below zero
  in all four cells, the family and the storm-out folds by the family and the storm level, as
  `tools/cluster-intervals.py --field c --against b --kind K` prints them in the group "all rows";
* (2) against the baseline: no quantity's printed value lies on the worse side of the baseline's own 95 %
  interval, worse meaning `d(x) > 0` and `d(x) >= max(d(lo), d(hi))`, `d` the distance to the target;
* a candidate enters on (1) and (2) against the baseline and (1) against every candidate it nests;
* the selected form is the one entrant that no other entrant nests; m is printed beside its every number.

Numbers are read as the decimal text that was printed, never through a binary float, so a tie stays a tie.
A cell or a quantity that is missing fails its clause (rule 13: a missing number never accepts).

Inputs, tab-separated with a header row, an empty field where nothing was printed:

* candidates: `candidate`, `nests` (the candidates it nests, comma-separated, or empty);
* differences: `candidate`, `against`, `folds`, `level`, `difference`, `low`, `high`;
* quantities: `form`, `quantity`, `target_low`, `target_high`, `value`, `low`, `high`. The quantities are
  `peak_ratio_ap300` (target 1) and one `cd_<arm>` per sphere arm (target the arm's smooth-sphere band).
  The baseline's rows carry `low` and `high`, a candidate's row carries `value`.

    tools/batch-rule.py intervals --folds family PRINTED...  > differences.tsv   # from cluster-intervals.py
    tools/batch-rule.py decide --candidates C --differences D --quantities Q [--baseline default]

Run under `uv run --project tools --locked python -I`.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

import polars as pl

FOLDS = ("family", "storm")
LEVELS = ("family", "storm")
PEAK = "peak_ratio_ap300"
SPHERES = "cd_"
COLUMNS = {
    "candidates": ("candidate", "nests"),
    "differences": (
        "candidate",
        "against",
        "folds",
        "level",
        "difference",
        "low",
        "high",
    ),
    "quantities": (
        "form",
        "quantity",
        "target_low",
        "target_high",
        "value",
        "low",
        "high",
    ),
}
CELL = re.compile(r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\](?: spans 0)?")
ZERO = Decimal(0)


class InputError(ValueError):
    """An input the rule cannot be read from: refused, never guessed around."""


@dataclass(frozen=True)
class Cell:
    difference: Decimal
    low: Decimal
    high: Decimal

    def text(self) -> str:
        return f"{self.difference} [{self.low}, {self.high}]"


@dataclass(frozen=True)
class Quantity:
    target_low: Decimal
    target_high: Decimal
    value: Decimal | None
    low: Decimal | None
    high: Decimal | None


@dataclass
class Outcome:
    """One candidate: why it fails each clause, by the form it was compared with."""

    candidate: str
    nests: tuple[str, ...]
    failures: dict[str, list[str]] = field(default_factory=dict)
    numbers: list[str] = field(default_factory=list)

    @property
    def enters(self) -> bool:
        return not any(self.failures.values())


@dataclass
class Verdict:
    m: int
    outcomes: list[Outcome]
    selected: str | None
    unresolved: tuple[str, ...]


def number(text: str | None) -> Decimal | None:
    """A printed number as its exact decimal; the document's minus sign is read as `-`."""
    if text is None or not text.strip():
        return None
    try:
        return Decimal(text.strip().replace("−", "-"))
    except InvalidOperation as error:
        raise InputError(f"not a printed number: {text!r}") from error


def read(path: str, kind: str) -> pl.DataFrame:
    frame = pl.read_csv(path, separator="\t", infer_schema=False)
    if tuple(frame.columns) != COLUMNS[kind]:
        raise InputError(
            f"{path}: the columns are {frame.columns}, not {list(COLUMNS[kind])}"
        )
    return frame


def unique(frame: pl.DataFrame, keys: list[str], what: str) -> None:
    twice = frame.filter(frame.select(keys).is_duplicated())
    if twice.height:
        raise InputError(f"{what}: a key printed twice: {twice.select(keys).row(0)}")


def distance(v: Decimal, target_low: Decimal, target_high: Decimal) -> Decimal:
    return max(target_low - v, ZERO, v - target_high)


def worse_side(q: Quantity, x: Decimal) -> bool:
    """B4: x is at least as far from the target as the farthest point of the baseline's interval."""
    assert q.low is not None and q.high is not None
    reach = max(
        distance(q.low, q.target_low, q.target_high),
        distance(q.high, q.target_low, q.target_high),
    )
    d = distance(x, q.target_low, q.target_high)
    return d > ZERO and d >= reach


def clause_one(
    cells: dict[tuple[str, str], Cell], against: str
) -> tuple[list[str], list[str]]:
    """B3 against one form: the failures, and the four cells as read."""
    failures, numbers = [], []
    for folds in FOLDS:
        for level in LEVELS:
            where = f"- {against}, {folds} folds, {level} level"
            cell = cells.get((folds, level))
            if cell is None:
                failures.append(f"{where}: not printed")
                numbers.append(f"{where}: not printed")
                continue
            numbers.append(f"{where}: {cell.text()}")
            if not cell.high < ZERO:
                failures.append(f"{where}: the upper end {cell.high} is not below zero")
    return failures, numbers


def clause_two(
    baseline: dict[str, Quantity], mine: dict[str, Quantity]
) -> tuple[list[str], list[str]]:
    """B4: the failures, and each quantity as read."""
    failures, numbers = [], []
    for name, base in sorted(baseline.items()):
        band = f"target [{base.target_low}, {base.target_high}]"
        x = mine[name].value if name in mine else None
        if base.low is None or base.high is None:
            failures.append(f"{name}: the baseline's interval is not printed")
            numbers.append(f"{name}: {x}, the baseline's interval not printed, {band}")
            continue
        numbers.append(
            f"{name}: {x} against the baseline's [{base.low}, {base.high}], {band}"
        )
        if x is None:
            failures.append(f"{name}: not printed")
        elif worse_side(base, x):
            failures.append(
                f"{name}: {x} lies on the worse side of [{base.low}, {base.high}] ({band})"
            )
    return failures, numbers


def closure(nests: dict[str, tuple[str, ...]]) -> dict[str, set[str]]:
    """Every candidate each one nests, directly or through another (B6)."""
    out: dict[str, set[str]] = {}
    for start in nests:
        seen: set[str] = set()
        stack = list(nests[start])
        while stack:
            s = stack.pop()
            if s == start:
                raise InputError(f"{start} nests itself")
            if s not in seen:
                seen.add(s)
                stack.extend(nests[s])
        out[start] = seen
    return out


def decide(
    candidates: pl.DataFrame,
    differences: pl.DataFrame,
    quantities: pl.DataFrame,
    baseline: str,
) -> Verdict:
    unique(candidates, ["candidate"], "candidates")
    unique(differences, ["candidate", "against", "folds", "level"], "differences")
    unique(quantities, ["form", "quantity"], "quantities")
    nests: dict[str, tuple[str, ...]] = {
        row["candidate"]: tuple(
            s.strip() for s in (row["nests"] or "").split(",") if s.strip()
        )
        for row in candidates.iter_rows(named=True)
    }
    if baseline in nests:
        raise InputError(f"the baseline {baseline} is listed as a candidate")
    for c, smaller in nests.items():
        for s in smaller:
            if s not in nests:
                raise InputError(f"{c} nests {s}, which is not a candidate")
    inside = closure(nests)
    known = set(nests) | {baseline}
    bad = differences.filter(
        ~pl.col("folds").is_in(FOLDS)
        | ~pl.col("level").is_in(LEVELS)
        | ~pl.col("candidate").is_in(list(nests))
        | ~pl.col("against").is_in(list(known))
    )
    if bad.height:
        raise InputError(f"differences: a row outside the batch: {bad.row(0)}")
    if quantities.filter(~pl.col("form").is_in(list(known))).height:
        raise InputError("quantities: a form outside the batch")
    targets = quantities.group_by("quantity").agg(
        pl.struct("target_low", "target_high").n_unique().alias("n")
    )
    if targets.filter(pl.col("n") != 1).height:
        raise InputError("quantities: one quantity is printed with two targets")

    cells: dict[tuple[str, str], dict[tuple[str, str], Cell]] = {}
    for row in differences.iter_rows(named=True):
        values = [number(row[k]) for k in ("difference", "low", "high")]
        if any(v is None for v in values):
            continue
        cells.setdefault((row["candidate"], row["against"]), {})[
            (row["folds"], row["level"])
        ] = Cell(*values)
    by_form: dict[str, dict[str, Quantity]] = {}
    for row in quantities.iter_rows(named=True):
        low, high = number(row["target_low"]), number(row["target_high"])
        if low is None or high is None or low > high:
            raise InputError(f"quantities: {row['quantity']} has no target band")
        by_form.setdefault(row["form"], {})[row["quantity"]] = Quantity(
            low, high, number(row["value"]), number(row["low"]), number(row["high"])
        )
    base_quantities = by_form.get(baseline, {})
    if PEAK not in base_quantities or not any(
        n.startswith(SPHERES) for n in base_quantities
    ):
        raise InputError(
            f"quantities: B4 needs the baseline's {PEAK} and at least one {SPHERES}<arm>"
        )
    extra = {q for form in by_form.values() for q in form} - set(base_quantities)
    if extra:
        raise InputError(f"quantities: {sorted(extra)} printed without the baseline's")

    outcomes = []
    for c, direct in nests.items():
        outcome = Outcome(c, direct)
        for against in [
            baseline,
            *sorted(inside[c], key=lambda s: (len(inside[s]), s)),
        ]:
            failures, numbers = clause_one(cells.get((c, against), {}), against)
            outcome.failures[f"(1) against {against}"] = failures
            outcome.numbers += numbers
        failures, numbers = clause_two(base_quantities, by_form.get(c, {}))
        outcome.failures[f"(2) against {baseline}"] = failures
        outcome.numbers += numbers
        outcomes.append(outcome)
    entrants = {o.candidate for o in outcomes if o.enters}
    top = tuple(
        sorted(e for e in entrants if not any(e in inside[o] for o in entrants))
    )
    selected = top[0] if len(top) == 1 else None
    return Verdict(len(nests), outcomes, selected, top if len(top) > 1 else ())


def report(verdict: Verdict) -> list[str]:
    m = verdict.m
    lines = [f"The batch rule (ledger row R3) on m = {m} candidates."]
    for o in verdict.outcomes:
        nested = f", nests {', '.join(o.nests)}" if o.nests else ""
        lines.append(
            f"\n{o.candidate}{nested}: {'enters' if o.enters else 'does not enter'}"
        )
        for clause, failures in o.failures.items():
            lines.append(f"  {clause}: " + ("passes" if not failures else "fails"))
            lines += [f"    {f}" for f in failures]
        lines += [f"  {n}" for n in o.numbers]
    if verdict.selected is not None:
        chosen = next(o for o in verdict.outcomes if o.candidate == verdict.selected)
        lines.append(
            f"\nSelected: {verdict.selected}, a selection among m = {m}; its confirmation is a blind row"
        )
        lines += [f"  {n} (m = {m})" for n in chosen.numbers]
    elif verdict.unresolved:
        lines.append(
            f"\nSelected: none. {', '.join(verdict.unresolved)} enter and none nests another (B7): their union "
            f"is a new candidate for a second batch, and m counts both batches (m = {m} so far)"
        )
    else:
        lines.append(
            f"\nSelected: none; no candidate of m = {m} enters, so R1 changes no form (B7)"
        )
    return lines


def parse_intervals(text: str, folds: str) -> list[dict[str, str]]:
    """B2's four cells from one `cluster-intervals.py` printout: the group "all rows", levels family and storm."""
    lines = text.splitlines()
    starts = [
        i for i, line in enumerate(lines) if re.fullmatch(r"all rows: \d+ rows", line)
    ]
    if len(starts) != 1:
        raise InputError("not one group 'all rows' in the printout")
    header = lines[starts[0] + 1].split(" | ")
    if (
        len(header) != 7
        or header[:2] != ["level", "clusters"]
        or header[5] != f"{header[2]} - {header[4]}"
    ):
        raise InputError(
            f"not cluster-intervals.py's table header: {lines[starts[0] + 1]}"
        )
    candidate, against = header[2], header[4]
    rows = {}
    for line in lines[starts[0] + 2 :]:
        if not line.strip():
            break
        cells = line.split(" | ")
        if cells[0] in LEVELS:
            match = CELL.fullmatch(cells[-2])
            if match is None:
                raise InputError(f"not a difference cell: {cells[-2]}")
            rows[cells[0]] = {
                "candidate": candidate,
                "against": against,
                "folds": folds,
                "level": cells[0],
                "difference": match.group(1),
                "low": match.group(2),
                "high": match.group(3),
            }
    return [rows[level] for level in LEVELS if level in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    intervals = sub.add_parser(
        "intervals", help="cluster-intervals.py printouts to difference rows"
    )
    intervals.add_argument("--folds", required=True, choices=FOLDS)
    intervals.add_argument("printed", nargs="+")
    run = sub.add_parser("decide", help="apply clauses B1-B7")
    run.add_argument("--candidates", required=True)
    run.add_argument("--differences", required=True)
    run.add_argument("--quantities", required=True)
    run.add_argument("--baseline", default="default")
    args = parser.parse_args()
    try:
        if args.command == "intervals":
            rows = []
            for path in args.printed:
                with open(path, encoding="utf-8") as handle:
                    rows += parse_intervals(handle.read(), args.folds)
            pl.DataFrame(rows, schema=list(COLUMNS["differences"])).write_csv(
                sys.stdout, separator="\t"
            )
            return 0
        verdict = decide(
            read(args.candidates, "candidates"),
            read(args.differences, "differences"),
            read(args.quantities, "quantities"),
            args.baseline,
        )
    except InputError as error:
        print(f"batch-rule: {error}", file=sys.stderr)
        return 2
    print("\n".join(report(verdict)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
