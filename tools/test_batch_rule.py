#!/usr/bin/env python3
"""Rule 16 for `tools/batch-rule.py`: it tells a planted winner from planted losers on printed numbers.

    uv run --project tools --locked python -I tools/test_batch_rule.py

Every input is synthetic and written as it would be printed. The batch holds a winner; a loser whose
storm-out storm-level cell spans zero; a loser at a printed `-0.00`; a candidate that passes (1) and fails
(2) on the peak ratio, on the peak ratio past 1 and on a sphere arm's `C_d`; and a nested pair, the larger
failing (1) against the smaller. Then the same batch with the larger passing it, two entrants that nest
neither other, a missing cell, row R10's batch whose every candidate fails (1) decided without its sphere
arms, and a cluster-intervals printout read back to its cells. Then row R12's guard G and lifetime clause L on a
planted batch, and row R13's per-candidate clauses (D, G, L, L') and its check A on another. Last, row R5's
draw of B4's two quantities from storm tables and sphere tables.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import polars as pl

spec = importlib.util.spec_from_file_location(
    "batch_rule", Path(__file__).with_name("batch-rule.py")
)
assert spec is not None and spec.loader is not None
rule = importlib.util.module_from_spec(spec)
sys.modules["batch_rule"] = rule
spec.loader.exec_module(rule)

BASE = "default"
GOOD = (
    "-0.30 [-0.45, -0.12]",
    "-0.30 [-0.60, -0.05]",
    "-0.40 [-0.90, -0.10]",
    "-0.40 [-1.10, -0.02]",
)


def cells(candidate: str, against: str, printed=GOOD) -> list[dict[str, str]]:
    rows = []
    for (folds, level), text in zip(
        [(f, lev) for f in rule.FOLDS for lev in rule.LEVELS], printed, strict=True
    ):
        match = rule.CELL.fullmatch(text)
        assert match is not None, text
        rows.append(
            {
                "candidate": candidate,
                "against": against,
                "folds": folds,
                "level": level,
                "difference": match.group(1),
                "low": match.group(2),
                "high": match.group(3),
            }
        )
    return rows


def quantities(values: dict[str, tuple[str, str]]) -> pl.DataFrame:
    """The baseline's intervals, and each candidate's (peak ratio, ODERACS C_d)."""
    rows = [
        {
            "form": BASE,
            "quantity": rule.PEAK,
            "target_low": "1",
            "target_high": "1",
            "value": "0.73",
            "low": "0.60",
            "high": "0.85",
        },
        {
            "form": BASE,
            "quantity": "cd_oderacs",
            "target_low": "2.23",
            "target_high": "2.37",
            "value": "2.92",
            "low": "2.77",
            "high": "3.17",
        },
    ]
    for form, (peak, cd) in values.items():
        rows.append(
            {
                "form": form,
                "quantity": rule.PEAK,
                "target_low": "1",
                "target_high": "1",
                "value": peak,
                "low": None,
                "high": None,
            }
        )
        rows.append(
            {
                "form": form,
                "quantity": "cd_oderacs",
                "target_low": "2.23",
                "target_high": "2.37",
                "value": cd,
                "low": None,
                "high": None,
            }
        )
    return pl.DataFrame(rows, schema=list(rule.COLUMNS["quantities"]))


def frame(rows: list[dict[str, str]], kind: str) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=list(rule.COLUMNS[kind]))


def batch(larger_beats_smaller: bool):
    candidates = frame(
        [
            {"candidate": "winner", "nests": ""},
            {"candidate": "loser_spans", "nests": ""},
            {"candidate": "loser_rounded", "nests": ""},
            {"candidate": "loser_peak", "nests": ""},
            {"candidate": "loser_overshoot", "nests": ""},
            {"candidate": "loser_cd", "nests": ""},
            {"candidate": "small", "nests": ""},
            {"candidate": "large", "nests": "small"},
        ],
        "candidates",
    )
    spans = (*GOOD[:3], "-0.20 [-0.70, +0.03] spans 0")
    rounded = (*GOOD[:3], "-0.20 [-0.70, -0.00]")
    differences = (
        cells("winner", BASE)
        + cells("loser_spans", BASE, spans)
        + cells("loser_rounded", BASE, rounded)
        + cells("loser_peak", BASE)
        + cells("loser_overshoot", BASE)
        + cells("loser_cd", BASE)
        + cells("small", BASE)
        + cells("large", BASE)
        + cells("large", "small", GOOD if larger_beats_smaller else spans)
    )
    values = {
        "winner": ("0.80", "2.60"),
        "loser_spans": ("0.80", "2.60"),
        "loser_rounded": ("0.80", "2.60"),
        # Farther from 1 than the baseline's far end, 0.60.
        "loser_peak": ("0.55", "2.60"),
        # Past 1, and 0.45 from it against the interval's farthest reach, 0.40.
        "loser_overshoot": ("1.45", "2.60"),
        # 0.81 above the band, against the interval's 0.80 at 3.17.
        "loser_cd": ("0.80", "3.18"),
        "small": ("0.90", "2.50"),
        "large": ("0.95", "2.40"),
    }
    return candidates, frame(differences, "differences"), quantities(values)


def entered(verdict) -> set[str]:
    return {o.candidate for o in verdict.outcomes if o.enters}


HELD = rule.HELD_OUT
STORM = ["t0", "peak_ap", "mission", "phase", "peak", "model"]


def storm_tables(root: Path, name: str, tables: list[list[tuple]]) -> list[str]:
    """Five storm tables, each row `(t0, peak_ap, mission, peak)` written once a scored phase, and one
    NRLMSISE-00 row a comparison at a peak ratio the rule must not read."""
    paths = []
    for i, comparisons in enumerate(tables):
        rows = []
        for t0, peak_ap, mission, peak in comparisons:
            for phase in (2, 3, 4):
                rows.append([t0, str(peak_ap), mission, str(phase), peak, HELD])
            rows.append([t0, str(peak_ap), mission, "2", "9.0", "NRLMSISE-00 ap[]"])
        path = root / f"{name}-{i}.csv"
        pl.DataFrame(rows, schema=STORM, orient="row").write_csv(path)
        paths.append(str(path))
    return paths


def sphere_table(root: Path, name: str, needed: dict[int, list[str]]) -> str:
    rows = [
        [str(number), f"sphere {number}", str(30 * (k + 1)), "100.0", value or None]
        for number, values in needed.items()
        for k, value in enumerate(values)
    ]
    path = root / f"{name}.tsv"
    pl.DataFrame(
        rows, schema=["number", "sphere", "lead", "true_d", "sdtm"], orient="row"
    ).write_csv(path, separator="\t")
    return str(path)


def refused(call) -> None:
    try:
        call()
    except rule.InputError as error:
        print(f"refused: {error}")
    else:
        raise AssertionError("a malformed input was drawn")


def drawn_quantities(root: Path) -> None:
    """Row R5: the rows the peak ratio reads, its storm-clustered interval, and the sphere band."""
    a, b, c, d = (
        "2003-10-29 07:30:00",
        "2004-11-08 01:30:00",
        "2005-05-15 06:00:00",
        "2024-05-10 18:00:00",
    )
    # 300 enters and 299 does not; a missing ratio does not; one storm seen by two satellites is two rows.
    tables = [
        [(a, 400.0, "CH", "0.5"), (b, 300.0, "CH", "0.9"), (c, 299.0, "CH", "5.0")],
        [(a, 400.0, "GO", ""), (c, 299.0, "GO", "0.1")],
        [(a, 400.0, "GA", "1.2"), (a, 400.0, "GB", "1.4"), (b, 300.0, "GA", "0.7")],
        [(d, 450.0, "GC", "0.8")],
        [(d, 450.0, "SA", "1.1"), (d, 450.0, "SB", "1.0"), (d, 450.0, "SC", "1.05")],
    ]
    paths = storm_tables(root, "mixed", tables)
    rows = rule.peak_comparisons(paths)
    assert rows.height == 9, rows
    peak = rule.peak_quantity("c", paths, baseline=False)
    assert (peak["value"], peak["low"], peak["high"]) == ("1.000", None, None), peak
    base = rule.peak_quantity("default", paths, baseline=True)
    assert base == rule.peak_quantity("default", paths[::-1], baseline=True), base
    # The storm is the cluster: storm 1 holds 0.25 and 0.75, storm 2 holds 1.5. Whole storms drawn give
    # medians 0.5, 0.75 and 1.5 only; rows drawn alone would reach 0.25 on (0.25, 0.25, 0.25).
    clustered = [
        [(a, 400.0, "CH", "0.25"), (a, 400.0, "GO", "0.75")],
        [(b, 320.0, "GA", "1.5")],
        [(c, 100.0, "GC", "0.1")],
        [(c, 100.0, "SA", "0.1")],
        [(c, 100.0, "SB", "0.1")],
    ]
    base = rule.peak_quantity("default", storm_tables(root, "two", clustered), True)
    assert (base["value"], base["low"], base["high"]) == ("0.750", "0.500", "1.500"), (
        base
    )
    refused(lambda: rule.peak_comparisons(paths[:4]))
    refused(lambda: rule.peak_comparisons([paths[0], *paths[:4]]))
    split = storm_tables(root, "split", [[(a, 400.0, "CH", "0.5")], *tables[1:]])
    frame_ = pl.read_csv(split[0])
    frame_.with_columns(
        pl.when(pl.col("phase") == 4).then(pl.lit(0.6)).otherwise("peak").alias("peak")
    ).write_csv(split[0])
    refused(lambda: rule.peak_comparisons(split))

    # The sphere arms: a candidate's arm median at three decimals; the baseline's band over six fields,
    # rounded inward; Starshine 1 and 2 are no arm of B4; an arm with no printed C_d prints nothing.
    gfz, oderacs, star3, ande, star1 = 23558, 22994, 26929, 29664, 25769
    one = sphere_table(
        root,
        "candidate",
        {
            gfz: ["2.3", "2.5"],
            oderacs: ["2.0", "2.1", "2.9"],
            star3: ["2.2"],
            ande: ["", ""],
            star1: ["9"],
        },
    )
    drawn = {
        r["quantity"]: r for r in rule.sphere_quantities("c", [one], baseline=False)
    }
    assert set(drawn) == {"cd_GFZ-1", "cd_ODERACS", "cd_Starshine-3", "cd_ANDE"}, drawn
    assert [
        drawn[q]["value"]
        for q in ("cd_GFZ-1", "cd_ODERACS", "cd_Starshine-3", "cd_ANDE")
    ] == [
        "2.400",
        "2.100",
        "2.200",
        None,
    ], drawn
    six = [
        sphere_table(
            root, f"base{i}", {gfz: [g], oderacs: ["2.6"], star3: ["2.2"], ande: [e]}
        )
        for i, (g, e) in enumerate(
            [
                ("2.3001", "2.3"),
                ("2.4", "2.3"),
                ("2.5009", "2.3"),
                ("2.4", "2.3"),
                ("2.4", "2.3"),
                ("2.4", ""),
            ]
        )
    ]
    band = {
        r["quantity"]: r for r in rule.sphere_quantities("default", six, baseline=True)
    }
    assert (band["cd_GFZ-1"]["low"], band["cd_GFZ-1"]["high"]) == ("2.301", "2.500"), (
        band
    )
    assert (band["cd_ODERACS"]["low"], band["cd_ODERACS"]["high"]) == (
        "2.600",
        "2.600",
    ), band
    assert (band["cd_ANDE"]["low"], band["cd_ANDE"]["high"]) == (None, None), band
    narrow = [
        sphere_table(
            root,
            f"narrow{i}",
            {gfz: [g], oderacs: ["2.6"], star3: ["2.2"], ande: ["2.3"]},
        )
        for i, g in enumerate(
            ["2.6004", "2.6008", "2.6005", "2.6006", "2.6007", "2.6004"]
        )
    ]
    refused(lambda: rule.sphere_quantities("default", narrow, baseline=True))
    refused(lambda: rule.sphere_quantities("default", six[:5], baseline=True))
    refused(lambda: rule.sphere_quantities("c", six[:2], baseline=False))

    # The arms are evaluate-sdtm.py's, by catalogue number.
    spec_ = importlib.util.spec_from_file_location(
        "evaluate_sdtm", Path(__file__).with_name("evaluate-sdtm.py")
    )
    assert spec_ is not None and spec_.loader is not None
    evaluate = importlib.util.module_from_spec(spec_)
    sys.modules["evaluate_sdtm"] = evaluate
    spec_.loader.exec_module(evaluate)
    for arm, (numbers, _, _) in rule.ARMS.items():
        (key,) = [
            k for k in evaluate.SPHERE_ARMS if k.split(",")[0].replace(" ", "-") == arm
        ]
        assert evaluate.SPHERE_ARMS[key] == numbers, (arm, key)


def lifetime_rows(candidate: str, against: str, median: str, mean: str) -> list[dict[str, str]]:
    rows = []
    for stat, text in (("median", median), ("mean", mean)):
        match = rule.CELL.fullmatch(text)
        assert match is not None, text
        rows.append(
            {
                "candidate": candidate,
                "against": against,
                "statistic": stat,
                "difference": match.group(1),
                "low": match.group(2),
                "high": match.group(3),
            }
        )
    return rows


def r12() -> None:
    """Row R12: G reads an upper end against +0.20, not zero; L needs both lifetime upper ends below zero,
    against the baseline and against the nested candidate; B3's rule is unchanged without the options."""
    base = "nitric_flux_wang_k2"
    worse = ("+0.05 [-0.10, +0.19]", "+0.05 [-0.02, +0.15]", "+0.10 [-0.20, +0.18]", "+0.10 [-0.05, +0.19]")
    at_margin = (*worse[:3], "+0.10 [-0.05, +0.20]")
    candidates = frame(
        [
            {"candidate": "free", "nests": "zero"},
            {"candidate": "zero", "nests": ""},
            {"candidate": "edge", "nests": ""},
            {"candidate": "longer", "nests": ""},
        ],
        "candidates",
    )
    differences = frame(
        cells("free", base, worse)
        + cells("free", "zero", worse)
        + cells("zero", base, worse)
        + cells("edge", base, at_margin)
        + cells("longer", base, worse),
        "differences",
    )
    good = ("-0.020 [-0.040, -0.004]", "-0.012 [-0.025, -0.001]")
    lifetimes = frame(
        lifetime_rows("free", base, *good)
        + lifetime_rows("free", "zero", "-0.010 [-0.030, +0.006]", good[1])
        + lifetime_rows("zero", base, *good)
        + lifetime_rows("edge", base, *good)
        # Its median gains, its mean's interval reaches zero as printed.
        + lifetime_rows("longer", base, good[0], "-0.012 [-0.025, -0.000]"),
        "lifetimes",
    )
    q = quantities(
        {"free": ("0.80", "2.60"), "zero": ("0.80", "2.60"), "edge": ("0.80", "2.60"), "longer": ("0.80", "2.60")}
    ).with_columns(pl.col("form").replace(BASE, base))
    margin = rule.number("0.20")
    verdict = rule.decide(candidates, differences, q, base, margin, lifetimes)
    text = "\n".join(rule.report(verdict))
    print("\n" + text)
    by_name = {o.candidate: o for o in verdict.outcomes}
    assert entered(verdict) == {"zero"} and verdict.selected == "zero", entered(verdict)
    assert by_name["edge"].failures["G against nitric_flux_wang_k2"]
    assert not by_name["edge"].failures["L against nitric_flux_wang_k2"]
    assert by_name["longer"].failures["L against nitric_flux_wang_k2"]
    assert not by_name["free"].failures["G against zero"]
    assert by_name["free"].failures["L against zero"]
    assert "ledger row R12" in text
    # Without the guard the same cells fail B3, and without L nothing reads the lifetimes.
    plain = rule.decide(candidates, differences, q, base)
    assert not entered(plain) and "ledger row R3" in "\n".join(rule.report(plain))
    # A lifetime cell that was not printed fails L.
    missing = rule.decide(
        candidates, differences, q, base, margin,
        lifetimes.filter(~((pl.col("candidate") == "zero") & (pl.col("statistic") == "mean"))),
    )
    assert "zero" not in entered(missing)
    try:
        rule.decide(
            candidates, differences, q, base, margin,
            lifetimes.with_columns(
                pl.when((pl.col("candidate") == "edge") & (pl.col("statistic") == "mean"))
                .then(pl.lit("trimmed"))
                .otherwise("statistic")
                .alias("statistic")
            ),
        )
    except rule.InputError as error:
        print(f"refused: {error}")
    else:
        raise AssertionError("a lifetime statistic outside L was read")


def r13() -> None:
    """Row R13: each candidate passes the clauses its row names against the forms its row names, a reference
    that is neither candidate nor baseline among them, and A on its 17 fits; the union nests both parts."""
    base, ref = "nitric_flux_wang_k2", "r1_boundary_free"
    gain = ("-0.30 [-0.45, -0.12]", "-0.30 [-0.60, -0.05]", "-0.40 [-0.90, -0.10]", "-0.40 [-1.10, -0.02]")
    guard = ("+0.05 [-0.10, +0.19]", "+0.05 [-0.02, +0.15]", "+0.10 [-0.20, +0.18]", "+0.10 [-0.05, +0.19]")
    rounded = (*gain[:3], "-0.40 [-1.10, -0.00]")
    better = ("-0.020 [-0.040, -0.004]", "-0.012 [-0.025, -0.001]")
    small_loss = ("+0.002 [-0.004, +0.008]", "+0.001 [-0.003, +0.009]")
    at_guard = ("+0.002 [-0.004, +0.008]", "+0.004 [-0.002, +0.010]")
    no_gain = ("-0.003 [-0.010, +0.002]", better[1])
    candidates = frame(
        [
            {"candidate": "helium", "nests": ""},
            {"candidate": "shape", "nests": ""},
            {"candidate": "both", "nests": "helium,shape"},
        ],
        "candidates",
    )
    need = [
        ("helium", base, "D,L'"), ("helium", ref, "D,L'"),
        ("shape", base, "G,L"), ("shape", ref, "G,L"),
        ("both", base, "D,L"), ("both", ref, "D,L"), ("both", "helium", "G,L"), ("both", "shape", "D,L'"),
    ]
    requirements = frame([{"candidate": c, "against": a, "clauses": k} for c, a, k in need], "requirements")

    def decide(diffs, lives, active=None, fits=None):
        active = active or {}
        fits = fits or {}
        bounds = frame(
            [{"candidate": c, "fits": str(fits.get(c, 17)), "active": str(active.get(c, 0))} for c in ("helium", "shape", "both")],
            "bounds",
        )
        q = quantities(dict.fromkeys(("helium", "shape", "both"), ("0.80", "2.60"))).with_columns(
            pl.col("form").replace(BASE, base)
        )
        return rule.decide(
            candidates, frame(diffs, "differences"), q, base, rule.ZERO, frame(lives, "lifetimes"), requirements, bounds
        )

    diffs = (
        cells("helium", base) + cells("helium", ref)
        + cells("shape", base, guard) + cells("shape", ref, guard)
        + cells("both", base) + cells("both", ref) + cells("both", "helium", guard) + cells("both", "shape")
    )
    lives = (
        lifetime_rows("helium", base, *small_loss) + lifetime_rows("helium", ref, *small_loss)
        + lifetime_rows("shape", base, *better) + lifetime_rows("shape", ref, *no_gain)
        + lifetime_rows("both", base, *better) + lifetime_rows("both", ref, *better)
        + lifetime_rows("both", "helium", *better) + lifetime_rows("both", "shape", *small_loss)
    )
    verdict = decide(diffs, lives)
    text = "\n".join(rule.report(verdict))
    print("\n" + text)
    by_name = {o.candidate: o for o in verdict.outcomes}
    assert entered(verdict) == {"helium", "both"} and verdict.selected == "both", entered(verdict)
    assert by_name["shape"].failures[f"L against {ref}"] and not by_name["shape"].failures[f"G against {ref}"]
    assert not by_name["helium"].failures[f"L' against {ref}"]
    assert "ledger row R13" in text and "a blind row" in text
    # A parameter at a bound in one of the union's fits: the helium alone is selected.
    assert decide(diffs, lives, active={"both": 1}).selected == "helium"
    # Sixteen fits read are not A's seventeen.
    assert "both" not in entered(decide(diffs, lives, fits={"both": 16}))
    # L' at its printed +0.010 does not pass, nor does D at a printed -0.00.
    edge = [r for r in lives if not (r["candidate"] == "helium" and r["against"] == ref)]
    assert "helium" not in entered(decide(diffs, edge + lifetime_rows("helium", ref, *at_guard)))
    flat = [r for r in diffs if not (r["candidate"] == "helium" and r["against"] == base)]
    assert "helium" not in entered(decide(flat + cells("helium", base, rounded), lives))
    # A candidate with no requirement row, or a clause the row does not know, is refused.
    for bad in (
        requirements.filter(pl.col("candidate") != "shape"),
        requirements.with_columns(pl.col("clauses").replace("G,L", "G,M")),
    ):
        try:
            rule.decide(candidates, frame(diffs, "differences"), quantities({}).with_columns(pl.col("form").replace(BASE, base)),
                        base, rule.ZERO, frame(lives, "lifetimes"), bad, frame([], "bounds"))
        except rule.InputError as error:
            print(f"refused: {error}")
        else:
            raise AssertionError("a requirement table that names no form for a candidate was read")
    # evaluate-sdtm.py bounds's verdict line, both ways.
    assert rule.parse_bounds("x: y\nA on helium, 17 fits: holds\n") == [{"candidate": "helium", "fits": "17", "active": "0"}]
    assert rule.parse_bounds("A on both, 17 fits: fails, 3 parameter(s) at a bound")[0]["active"] == "3"
    try:
        rule.parse_bounds("A on both, 17 fits: maybe")
    except rule.InputError:
        pass
    else:
        raise AssertionError("a bounds printout without its verdict was read")


def main() -> int:
    verdict = rule.decide(*batch(larger_beats_smaller=False), BASE)
    text = "\n".join(rule.report(verdict))
    print(text)
    assert verdict.m == 8
    assert entered(verdict) == {"winner", "small"}, entered(verdict)
    by_name = {o.candidate: o for o in verdict.outcomes}
    assert by_name["loser_spans"].failures["(1) against default"]
    assert not by_name["loser_peak"].failures["(1) against default"]
    assert by_name["loser_peak"].failures["(2) against default"]
    assert by_name["loser_overshoot"].failures["(2) against default"]
    assert by_name["loser_cd"].failures["(2) against default"]
    assert by_name["large"].failures["(1) against small"]
    assert not by_name["large"].failures["(1) against default"]
    # winner and small both enter and neither nests the other: no selection, their union goes on.
    assert verdict.selected is None and verdict.unresolved == ("small", "winner")

    # The winner among the losers alone: it is selected, with m beside its numbers.
    candidates, differences, quantities_ = batch(larger_beats_smaller=False)
    out = ["small", "large"]
    verdict = rule.decide(
        candidates.filter(~pl.col("candidate").is_in(out)),
        differences.filter(~pl.col("candidate").is_in(out)),
        quantities_.filter(~pl.col("form").is_in(out)),
        BASE,
    )
    assert verdict.selected == "winner" and entered(verdict) == {"winner"}
    assert "Selected: winner, a selection among m = 6" in "\n".join(
        rule.report(verdict)
    )

    # Only the winner and the nested pair, the larger now beating the smaller: the larger is selected.
    candidates, differences, quantities_ = batch(larger_beats_smaller=True)
    keep = ["small", "large"]
    verdict = rule.decide(
        candidates.filter(pl.col("candidate").is_in(keep)),
        differences.filter(pl.col("candidate").is_in(keep)),
        quantities_.filter(pl.col("form").is_in([BASE, *keep])),
        BASE,
    )
    text = "\n".join(rule.report(verdict))
    print("\n" + text)
    assert entered(verdict) == {"small", "large"} and verdict.selected == "large"
    chosen = text.split("Selected: large")[1].splitlines()[1:]
    assert len(chosen) == 4 + 4 + 2 and all(
        line.endswith("(m = 2)") for line in chosen
    ), chosen

    # A tie at the far end is the worse side; a value on target never is, even when the interval is.
    on_target = rule.Quantity(
        rule.number("2.23"),
        rule.number("2.37"),
        None,
        rule.number("2.25"),
        rule.number("2.30"),
    )
    assert not rule.worse_side(on_target, rule.number("2.37"))
    assert rule.worse_side(on_target, rule.number("2.38"))
    peak = rule.Quantity(
        rule.number("1"),
        rule.number("1"),
        None,
        rule.number("0.60"),
        rule.number("0.85"),
    )
    assert rule.worse_side(peak, rule.number("0.60")) and rule.worse_side(
        peak, rule.number("1.40")
    )
    assert not rule.worse_side(peak, rule.number("1.39"))
    assert rule.number("−0.00") == 0

    # A candidate with a cell missing does not enter.
    candidates, differences, quantities_ = batch(larger_beats_smaller=True)
    verdict = rule.decide(
        candidates.filter(pl.col("candidate") == "winner"),
        differences.filter(
            (pl.col("candidate") == "winner") & (pl.col("level") != "storm")
        ),
        quantities_.filter(pl.col("form").is_in([BASE, "winner"])),
        BASE,
    )
    assert verdict.selected is None and not entered(verdict)

    # Nesting is transitive: `big` names only `mid`, which nests `small`; beating `mid` is not enough.
    chain = frame(
        [
            {"candidate": "small", "nests": ""},
            {"candidate": "mid", "nests": "small"},
            {"candidate": "big", "nests": "mid"},
        ],
        "candidates",
    )
    spans = (*GOOD[:3], "-0.20 [-0.70, +0.03] spans 0")
    verdict = rule.decide(
        chain,
        frame(
            cells("small", BASE)
            + cells("mid", BASE)
            + cells("mid", "small")
            + cells("big", BASE)
            + cells("big", "mid")
            + cells("big", "small", spans),
            "differences",
        ),
        quantities(
            {
                "small": ("0.90", "2.50"),
                "mid": ("0.90", "2.50"),
                "big": ("0.90", "2.50"),
            }
        ),
        BASE,
    )
    assert entered(verdict) == {"small", "mid"} and verdict.selected == "mid", entered(
        verdict
    )
    order = next(o for o in verdict.outcomes if o.candidate == "big").failures
    assert list(order) == [
        "(1) against default",
        "(1) against small",
        "(1) against mid",
        "(2) against default",
    ]

    # Row R10's order: the spheres are read only for a candidate that passes (1). A batch whose every
    # candidate fails (1) is decided on the peak ratio alone, with nothing selected and the arms not run;
    # one candidate passing (1) without the baseline's arms is refused.
    r10 = frame(
        [
            {"candidate": "quiet", "nests": ""},
            {"candidate": "depletion", "nests": ""},
            {"candidate": "two_part", "nests": "quiet, depletion"},
        ],
        "candidates",
    )
    r10_cells = (
        cells("quiet", BASE, spans)
        + cells("depletion", BASE, spans)
        + cells("two_part", BASE, spans)
        + cells("two_part", "quiet", spans)
        + cells("two_part", "depletion", spans)
    )
    peak_only = quantities(
        {"quiet": ("0.80", ""), "depletion": ("0.80", ""), "two_part": ("0.80", "")}
    ).filter(pl.col("quantity") == rule.PEAK)
    verdict = rule.decide(r10, frame(r10_cells, "differences"), peak_only, BASE)
    assert verdict.m == 3 and verdict.selected is None and not entered(verdict)
    lines = rule.report(verdict)
    assert sum("not run" in line for line in lines) == 3, lines
    assert (
        lines[-1].lstrip().startswith("Selected: none; no candidate of m = 3 enters")
    ), lines
    for o in verdict.outcomes:
        assert (
            o.failures["(1) against default"] and not o.failures["(2) against default"]
        )
    one_passes = frame(
        cells("quiet", BASE) + [r for r in r10_cells if r["candidate"] != "quiet"],
        "differences",
    )
    try:
        rule.decide(r10, one_passes, peak_only, BASE)
    except rule.InputError as error:
        assert "quiet pass(es) (1)" in str(error), error
        print(f"refused: {error}")
    else:
        raise AssertionError("a candidate passing (1) was decided without the spheres")

    # Malformed batches are refused, not guessed around.
    for broken in (
        lambda c, d, q: (
            c.vstack(frame([{"candidate": "x", "nests": "ghost"}], "candidates")),
            d,
            q,
        ),
        lambda c, d, q: (
            c.with_columns(
                pl.when(pl.col("candidate") == "small")
                .then(pl.lit("large"))
                .otherwise("nests")
                .alias("nests")
            ),
            d,
            q,
        ),
        lambda c, d, q: (c, d.vstack(d.head(1)), q),
        lambda c, d, q: (c, d, q.filter(pl.col("quantity") != rule.PEAK)),
        lambda c, d, q: (
            c,
            d,
            q.filter((pl.col("form") != BASE) | (pl.col("quantity") != rule.PEAK)),
        ),
        lambda c, d, q: (
            c,
            d,
            q.vstack(
                q.filter(
                    (pl.col("form") == "winner") & (pl.col("quantity") == rule.PEAK)
                ).with_columns(pl.lit("cd_starshine1").alias("quantity"))
            ),
        ),
        lambda c, d, q: (
            c,
            d,
            q.with_columns(
                pl.when(pl.col("form") == "winner")
                .then(pl.lit("2"))
                .otherwise("target_high")
                .alias("target_high")
            ),
        ),
    ):
        try:
            rule.decide(*broken(*batch(True)), BASE)
        except rule.InputError as error:
            print(f"refused: {error}")
        else:
            raise AssertionError("a malformed batch was decided")

    # cluster-intervals.py's printout, read back to B2's cells.
    printout = """365146 rows scored, 365146 with default; 203 storm windows
MAPE in %, 95 % percentile intervals, the difference paired on each draw:

all rows: 365146 rows
level | clusters | nitric_flux_wang | debiased | default | nitric_flux_wang - default | its design effect
row | 365146 | 20.78 [20.70, 20.86] | 19.00 [18.9, 19.1] | 20.83 [20.75, 20.91] | -0.06 [-0.07, -0.05] | 1
storm | 600 | 20.78 [20.2, 21.3] | 19.00 [18.5, 19.5] | 20.83 [20.3, 21.4] | -0.06 [-0.09, -0.03] | 31
family | 5 | 20.78 [18.0, 23.0] | 19.00 [17.0, 21.0] | 20.83 [18.1, 23.1] | -0.06 [-0.12, +0.01] spans 0 | 140

Ap < 15: 302082 rows
level | clusters | nitric_flux_wang | debiased | default | nitric_flux_wang - default | its design effect
family | 5 | 20.0 [1, 2] | 1 [1, 2] | 20.0 [1, 2] | -0.50 [-0.90, -0.10] | 9
"""
    rows = rule.parse_intervals(printout, "storm")
    assert [(r["level"], r["high"]) for r in rows] == [
        ("family", "+0.01"),
        ("storm", "-0.03"),
    ], rows
    assert {(r["candidate"], r["against"], r["folds"]) for r in rows} == {
        ("nitric_flux_wang", "default", "storm")
    }
    try:
        rule.parse_intervals(printout.replace("all rows:", "every row:"), "storm")
    except rule.InputError:
        pass
    else:
        raise AssertionError("a printout without 'all rows' was read")

    r12()
    r13()

    with tempfile.TemporaryDirectory() as root:
        drawn_quantities(Path(root))

    print(
        "\ntools/batch-rule.py: the planted winner enters; every planted loser is refused, each by its clause;"
        " R5's quantities are drawn as registered"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
