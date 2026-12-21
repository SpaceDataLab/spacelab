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
* (2)'s sphere arms are needed only when some candidate passes every (1) it is read on. A rule may read them
  only then (row R10: "the sphere part is read only for a candidate that passes (1)"), and a rule that reads
  them for all (row R3) decides the same: (2) can only refuse, so a candidate that fails (1) does not enter
  whatever its spheres show. Without them a candidate that fails (1) has its arms printed as not run;
* the selected form is the one entrant that no other entrant nests; m is printed beside its every number.

Row R12 (R2 W2) reads the same rule with two changes, each an option: `--guard MARGIN` puts its density guard G in
the place of B3, an upper end below MARGIN instead of below zero; `--lifetimes L` adds its lifetime clause L, read
against the baseline and every nested candidate: the printed upper ends of the median and the mean difference
both below zero, as `tools/lifetime-campaign.py w2 --rule-out` writes them.

Row R13 (R2 W4) names, per candidate, the clauses it must pass and against which forms: `--requirements R`, one
row per candidate and form, its clauses comma-separated from D (B3's cells below zero), G (below +0.20), L (R12's
lifetime clause) and L' (the two lifetime upper ends below +0.010). A form named there need not be a candidate or
the baseline (R13's reference `r1_boundary_free` is neither). `--bounds B` adds R13's check A: each candidate's 17
fits with no parameter at a bound, as `tools/evaluate-sdtm.py bounds` prints it (`batch-rule.py bounds` reads the
printout). B4 is read against the baseline as before.

Numbers are read as the decimal text that was printed, never through a binary float, so a tie stays a tie.
A cell or a quantity that is missing fails its clause (rule 13: a missing number never accepts).

Inputs, tab-separated with a header row, an empty field where nothing was printed:

* candidates: `candidate`, `nests` (the candidates it nests, comma-separated, or empty);
* differences: `candidate`, `against`, `folds`, `level`, `difference`, `low`, `high`;
* quantities: `form`, `quantity`, `target_low`, `target_high`, `value`, `low`, `high`. The quantities are
  `peak_ratio_ap300` (target 1) and one `cd_<arm>` per sphere arm (target the arm's smooth-sphere band).
  The baseline's rows carry `low` and `high`, a candidate's row carries `value`.

    tools/batch-rule.py intervals --folds family PRINTED...  > differences.tsv   # from cluster-intervals.py
    tools/batch-rule.py quantities --form F --storm-tables T*5 --spheres S [--baseline]  > F.tsv   # row R5
    tools/batch-rule.py decide --candidates C --differences D --quantities Q... [--baseline default]
    tools/batch-rule.py bounds PRINTED...  > bounds.tsv        # from evaluate-sdtm.py bounds, row R13's A
    tools/batch-rule.py decide ... --lifetimes L --requirements R --bounds B             # row R13

`quantities` draws B4's two quantities as row R5 fixes them, from a form's five storm tables
(`fit-sdtm-corpus.py --storms --folds FAMILY --storm-table T`) and its sphere tables (`evaluate-sdtm.py spheres
--whole-history --out S`, row R6): the baseline's six fields, a candidate's `frozen-2020` field.

Run under `uv run --project tools --locked python -I`.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation

import numpy as np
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
    "lifetimes": ("candidate", "against", "statistic", "difference", "low", "high"),
    "requirements": ("candidate", "against", "clauses"),
    "bounds": ("candidate", "fits", "active"),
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
# Row R5: the peak ratio's rows, its draws and its seed.
HELD_OUT = "SDTM-1 held-out-mission"
PEAK_AP = 300.0
DRAWS = 4000
SEED = 20261205
STORM_TABLES = 5
BASELINE_FIELDS = 6
THOUSANDTH = Decimal("0.001")
# Row R13: its clauses' margins, the number of fits A reads, and how `evaluate-sdtm.py bounds` prints its verdict.
R13_MARGINS = {"D": ZERO, "G": Decimal("0.20"), "L": ZERO, "L'": Decimal("0.010")}
R13_FITS = 17
BOUNDS_LINE = re.compile(r"^A on (\S+), (\d+) fits: (?:holds|fails, (\d+) parameter\(s\) at a bound)$")
# B4's sphere arms (§10.43) by catalogue number, as `tools/evaluate-sdtm.py`'s `SPHERE_ARMS` holds them, and
# each arm's smooth-sphere band (Moe & Bowman 2005).
ARMS = {
    "GFZ-1": ((23558,), "2.23", "2.37"),
    "ODERACS": ((22994, 22995, 23471, 22990, 22991, 23472), "2.23", "2.37"),
    "Starshine-3": ((26929,), "2.18", "2.30"),
    "ANDE": ((29664, 29667, 35694, 35693), "2.23", "2.31"),
}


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
    row: str = "R3"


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


LIFETIME_STATISTICS = ("median", "mean")


def clause_lifetime(
    cells: dict[str, Cell], against: str, margin: Decimal = ZERO
) -> tuple[list[str], list[str]]:
    """Row R12's L against one form, or row R13's L' for a `margin` above zero: the failures, and the two cells
    as read."""
    failures, numbers = [], []
    name = "L" if margin == ZERO else "L'"
    for stat in LIFETIME_STATISTICS:
        where = f"{name} - {against}, {stat} |ln T/T_true|"
        cell = cells.get(stat)
        if cell is None:
            failures.append(f"{where}: not printed")
            numbers.append(f"{where}: not printed")
            continue
        numbers.append(f"{where}: {cell.text()}")
        if not cell.high < margin:
            bound = "zero" if margin == ZERO else str(margin)
            failures.append(f"{where}: the upper end {cell.high} is not below {bound}")
    return failures, numbers


def clause_bounds(row: dict[str, str] | None) -> tuple[list[str], list[str]]:
    """Row R13's A: the candidate's 17 fits, none with a parameter at a bound."""
    if row is None:
        return ["A: not printed"], ["A: not printed"]
    fits, active = int(row["fits"]), int(row["active"])
    numbers = [f"A: {active} parameter(s) at a bound in {fits} fits"]
    failures = []
    if fits != R13_FITS:
        failures.append(f"A: {fits} fits read, not {R13_FITS}")
    if active:
        failures.append(f"A: {active} parameter(s) at a bound")
    return failures, numbers


def parse_bounds(text: str) -> list[dict[str, str]]:
    """`evaluate-sdtm.py bounds`'s verdict line as a bounds row."""
    rows = []
    for line in text.splitlines():
        hit = BOUNDS_LINE.match(line.strip())
        if hit:
            rows.append({"candidate": hit[1], "fits": hit[2], "active": hit[3] or "0"})
    if len(rows) != 1:
        raise InputError(f"a bounds printout holds {len(rows)} verdict lines, not one")
    return rows


def clause_one(
    cells: dict[tuple[str, str], Cell], against: str, margin: Decimal = ZERO
) -> tuple[list[str], list[str]]:
    """B3 against one form, or row R12's G for a `margin` above zero: the failures, and the four cells as
    read."""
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
            if not cell.high < margin:
                bound = "zero" if margin == ZERO else str(margin)
                failures.append(f"{where}: the upper end {cell.high} is not below {bound}")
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
    margin: Decimal = ZERO,
    lifetimes: pl.DataFrame | None = None,
    requirements: pl.DataFrame | None = None,
    bounds: pl.DataFrame | None = None,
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
    required: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    if requirements is not None:
        unique(requirements, ["candidate", "against"], "requirements")
        for row in requirements.iter_rows(named=True):
            clauses = tuple(c.strip() for c in (row["clauses"] or "").split(",") if c.strip())
            if row["candidate"] not in nests:
                raise InputError(f"requirements: {row['candidate']} is not a candidate")
            if not clauses or any(c not in R13_MARGINS for c in clauses):
                raise InputError(f"requirements: {row['candidate']} against {row['against']}: {row['clauses']!r}")
            if row["against"] == row["candidate"]:
                raise InputError(f"requirements: {row['candidate']} against itself")
            required.setdefault(row["candidate"], []).append((row["against"], clauses))
        missing = sorted(set(nests) - set(required))
        if missing:
            raise InputError(f"requirements: no row for {', '.join(missing)}")
        known |= {a for rows in required.values() for a, _ in rows}
        if lifetimes is None:
            raise InputError("requirements: row R13 needs the lifetimes")
        if bounds is None:
            raise InputError("requirements: row R13 needs A's bounds")
        unique(bounds, ["candidate"], "bounds")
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
    if PEAK not in base_quantities:
        raise InputError(f"quantities: B4 needs the baseline's {PEAK}")
    spheres = any(n.startswith(SPHERES) for n in base_quantities)
    extra = {q for form in by_form.values() for q in form} - set(base_quantities)
    if extra:
        raise InputError(f"quantities: {sorted(extra)} printed without the baseline's")

    life: dict[tuple[str, str], dict[str, Cell]] = {}
    if lifetimes is not None:
        unique(lifetimes, ["candidate", "against", "statistic"], "lifetimes")
        bad = lifetimes.filter(
            ~pl.col("statistic").is_in(LIFETIME_STATISTICS)
            | ~pl.col("candidate").is_in(list(nests))
            | ~pl.col("against").is_in(list(known))
        )
        if bad.height:
            raise InputError(f"lifetimes: a row outside the batch: {bad.row(0)}")
        for row in lifetimes.iter_rows(named=True):
            values = [number(row[k]) for k in ("difference", "low", "high")]
            if any(v is None for v in values):
                continue
            life.setdefault((row["candidate"], row["against"]), {})[row["statistic"]] = Cell(*values)
    one = "(1)" if margin == ZERO else "G"
    outcomes = []
    for c, direct in nests.items():
        outcome = Outcome(c, direct)
        if requirements is not None:
            for against, clauses in required[c]:
                for clause in clauses:
                    if clause in ("D", "G"):
                        failures, numbers = clause_one(
                            cells.get((c, against), {}), against, R13_MARGINS[clause]
                        )
                    else:
                        failures, numbers = clause_lifetime(
                            life.get((c, against), {}), against, R13_MARGINS[clause]
                        )
                    outcome.failures[f"{clause} against {against}"] = failures
                    outcome.numbers += [f"{clause} {n}" if clause in ("D", "G") else n for n in numbers]
            if bounds is not None:
                found = bounds.filter(pl.col("candidate") == c)
                failures, numbers = clause_bounds(found.row(0, named=True) if found.height == 1 else None)
                outcome.failures["A"] = failures
                outcome.numbers += numbers
            outcomes.append(outcome)
            continue
        for against in [
            baseline,
            *sorted(inside[c], key=lambda s: (len(inside[s]), s)),
        ]:
            failures, numbers = clause_one(cells.get((c, against), {}), against, margin)
            outcome.failures[f"{one} against {against}"] = failures
            outcome.numbers += numbers
            if lifetimes is not None:
                failures, numbers = clause_lifetime(life.get((c, against), {}), against)
                outcome.failures[f"L against {against}"] = failures
                outcome.numbers += numbers
        outcomes.append(outcome)
    passing = [o.candidate for o in outcomes if o.enters]
    if passing and not spheres:
        raise InputError(
            f"quantities: B4 needs at least one {SPHERES}<arm> of the baseline, as "
            f"{', '.join(passing)} pass(es) (1)"
        )
    passed = one if lifetimes is None else f"{one} and L"
    if requirements is not None:
        passed = "its other clauses"
    for outcome in outcomes:
        failures, numbers = clause_two(
            base_quantities, by_form.get(outcome.candidate, {})
        )
        if not spheres:
            numbers.append(
                f"{SPHERES}<arm>: not run; no candidate passes {passed}, so (2) cannot change the outcome"
            )
        outcome.failures[f"(2) against {baseline}"] = failures
        outcome.numbers += numbers
    entrants = {o.candidate for o in outcomes if o.enters}
    top = tuple(
        sorted(e for e in entrants if not any(e in inside[o] for o in entrants))
    )
    selected = top[0] if len(top) == 1 else None
    row = "R3" if margin == ZERO and lifetimes is None else "R12"
    if requirements is not None:
        row = "R13"
    return Verdict(len(nests), outcomes, selected, top if len(top) > 1 else (), row)


def report(verdict: Verdict) -> list[str]:
    m = verdict.m
    lines = [f"The batch rule (ledger row {verdict.row}) on m = {m} candidates."]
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
            f"\nSelected: {verdict.selected}, a selection among m = {m}; its confirmation is "
            + ("C on the new set N (ledger R12)" if verdict.row == "R12" else "a blind row")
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


def nearest(value: float) -> str:
    """R5's value at three decimals, rounded to nearest as `evaluate-sdtm.py` prints it."""
    return f"{value:.3f}"


def inward(name: str, low: float, high: float) -> tuple[str, str]:
    """R5's interval at three decimals, rounded inward from each end's shortest decimal, as a table prints
    it: the exact binary value would carry 2.6 up to 2.601. An interval inside a single thousandth would
    come out empty, which B4 cannot read as a reach, so it is refused."""
    up = Decimal(repr(float(low))).quantize(THOUSANDTH, rounding=ROUND_CEILING)
    down = Decimal(repr(float(high))).quantize(THOUSANDTH, rounding=ROUND_FLOOR)
    if up > down:
        raise InputError(
            f"{name}: [{low!r}, {high!r}] rounded inward is empty: [{up}, {down}]"
        )
    return str(up), str(down)


def peak_comparisons(paths: list[str]) -> pl.DataFrame:
    """R5's rows: one a comparison, a storm seen by one satellite, pooled over the five held-out families.

    A storm table carries one row a scored phase; the comparison's `peak_ap` and peak ratio repeat on each.
    """
    if len(paths) != STORM_TABLES:
        raise InputError(f"R5 pools {STORM_TABLES} storm tables, not {len(paths)}")
    frames = []
    for path in paths:
        table = pl.read_csv(
            path,
            schema_overrides={
                "t0": pl.String,
                "mission": pl.String,
                "peak_ap": pl.Float64,
                "peak": pl.Float64,
            },
        ).filter(pl.col("model") == HELD_OUT)
        if table.is_empty():
            raise InputError(f"{path}: no {HELD_OUT} row")
        one = table.group_by("t0", "mission").agg(
            pl.col("peak_ap").n_unique().alias("n_ap"),
            pl.col("peak").n_unique().alias("n_peak"),
            pl.col("peak_ap").first(),
            pl.col("peak").first(),
        )
        if one.filter((pl.col("n_ap") != 1) | (pl.col("n_peak") != 1)).height:
            raise InputError(
                f"{path}: a comparison with two peak ratios or two peak ap"
            )
        frames.append(one.drop("n_ap", "n_peak"))
    pooled = pl.concat(frames)
    unique(pooled, ["t0", "mission"], "storm tables")
    return pooled.filter(
        (pl.col("peak_ap") >= PEAK_AP) & pl.col("peak").is_finite()
    ).sort("t0", "mission")


def peak_quantity(form: str, paths: list[str], baseline: bool) -> dict[str, str | None]:
    """B4's peak ratio at `peak_ap` >= 300: the median; for the baseline, the storms drawn with replacement."""
    rows = peak_comparisons(paths)
    out: dict[str, str | None] = dict.fromkeys(COLUMNS["quantities"])
    out |= {"form": form, "quantity": PEAK, "target_low": "1", "target_high": "1"}
    if rows.is_empty():
        return out
    ratios = rows["peak"].to_numpy()
    out["value"] = nearest(float(np.median(ratios)))
    if baseline:
        storm = rows["t0"].rank("dense").cast(pl.Int64).to_numpy() - 1
        groups = [ratios[storm == j] for j in range(int(storm.max()) + 1)]
        rng = np.random.default_rng(SEED)
        medians = np.empty(DRAWS)
        for i in range(DRAWS):
            pick = rng.integers(0, len(groups), len(groups))
            medians[i] = np.median(np.concatenate([groups[j] for j in pick]))
        low, high = np.percentile(medians, [2.5, 97.5])
        out["low"], out["high"] = inward(f"{form} {PEAK}", float(low), float(high))
    return out


def arm_medians(path: str) -> dict[str, float | None]:
    """Each arm's median `C_d` over its spheres and leads, as `evaluate-sdtm.py spheres` prints it; a lead
    whose needed `C_d` falls outside the worker's bracket is an empty cell and is left out, as there."""
    table = pl.read_csv(
        path, separator="\t", schema_overrides={"number": pl.Int64, "sdtm": pl.Float64}
    )
    if not {"number", "lead", "sdtm"} <= set(table.columns):
        raise InputError(f"{path}: not a spheres --out table")
    out: dict[str, float | None] = {}
    for arm, (numbers, _, _) in ARMS.items():
        needed = (
            table.filter(pl.col("number").is_in(numbers))["sdtm"]
            .drop_nulls()
            .to_numpy()
        )
        out[arm] = float(np.median(needed)) if needed.size else None
    return out


def sphere_quantities(
    form: str, paths: list[str], baseline: bool
) -> list[dict[str, str | None]]:
    """B4's `C_d` per arm: a candidate's median under its one field; for the baseline, the band R5 draws
    over its six fields, the smallest and the largest arm median."""
    want = BASELINE_FIELDS if baseline else 1
    if len(paths) != want:
        raise InputError(
            f"R5 reads {want} sphere table(s) for this form, not {len(paths)}"
        )
    medians = [arm_medians(p) for p in paths]
    rows = []
    for arm, (_, target_low, target_high) in ARMS.items():
        out: dict[str, str | None] = dict.fromkeys(COLUMNS["quantities"])
        out |= {
            "form": form,
            "quantity": f"{SPHERES}{arm}",
            "target_low": target_low,
            "target_high": target_high,
        }
        values = [m[arm] for m in medians if m[arm] is not None]
        if len(values) == len(medians):
            if baseline:
                out["low"], out["high"] = inward(
                    f"{form} {out['quantity']}", min(values), max(values)
                )
            else:
                out["value"] = nearest(values[0])
        rows.append(out)
    return rows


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
    drawn = sub.add_parser(
        "quantities", help="a form's B4 quantities, drawn as row R5 fixes them"
    )
    drawn.add_argument("--form", required=True)
    drawn.add_argument("--storm-tables", nargs="+", required=True)
    drawn.add_argument("--spheres", nargs="+", required=True)
    drawn.add_argument(
        "--baseline", action="store_true", help="draw the baseline's interval and band"
    )
    run = sub.add_parser("decide", help="apply clauses B1-B7")
    run.add_argument("--candidates", required=True)
    run.add_argument("--differences", required=True)
    run.add_argument("--quantities", nargs="+", required=True)
    run.add_argument("--baseline", default="default")
    run.add_argument(
        "--guard",
        default="0",
        help="row R12's G: a cell's upper end must be below this, in points, instead of below zero",
    )
    run.add_argument("--lifetimes", help="row R12's L: lifetime-campaign.py w2 --rule-out's table")
    run.add_argument("--requirements", help="row R13: each candidate's clauses by form")
    run.add_argument("--bounds", help="row R13's A: batch-rule.py bounds's table")
    printed_bounds = sub.add_parser("bounds", help="evaluate-sdtm.py bounds printouts to bounds rows")
    printed_bounds.add_argument("printed", nargs="+")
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
        if args.command == "bounds":
            rows = []
            for path in args.printed:
                with open(path, encoding="utf-8") as handle:
                    rows += parse_bounds(handle.read())
            pl.DataFrame(rows, schema=list(COLUMNS["bounds"])).write_csv(sys.stdout, separator="\t")
            return 0
        if args.command == "quantities":
            rows = [
                peak_quantity(args.form, args.storm_tables, args.baseline),
                *sphere_quantities(args.form, args.spheres, args.baseline),
            ]
            pl.DataFrame(
                rows, schema=dict.fromkeys(COLUMNS["quantities"], pl.String)
            ).write_csv(sys.stdout, separator="\t")
            return 0
        verdict = decide(
            read(args.candidates, "candidates"),
            read(args.differences, "differences"),
            pl.concat([read(p, "quantities") for p in args.quantities]),
            args.baseline,
            number(args.guard) or ZERO,
            None if args.lifetimes is None else read(args.lifetimes, "lifetimes"),
            None if args.requirements is None else read(args.requirements, "requirements"),
            None if args.bounds is None else read(args.bounds, "bounds"),
        )
    except InputError as error:
        print(f"batch-rule: {error}", file=sys.stderr)
        return 2
    print("\n".join(report(verdict)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
