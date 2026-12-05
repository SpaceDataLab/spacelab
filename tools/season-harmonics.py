#!/usr/bin/env python3
"""The annual and semiannual harmonics of SDTM-1's held-out residual, by flux tercile and by family: `plans/18`
Ф23.AE, step 1.

The shipped cap set `storm-log1-lin` drops drivers 12-15 (`f cos w`, `f sin w`, `f cos 2w`, `f sin 2w`), so the
field's season is additive in `ln(T_inf - T_0)` and nearly independent of the flux at a fixed height. This tool
asks the held-out residual whether that is enough, with no refit: on each group of rows it fits

    r = c_sat + a1 cos w + b1 sin w + a2 cos 2w + b2 sin 2w,      w = 2 pi doy / 365.25,

by least squares, `r = ln(model/measured)` from the harness's saved folds, one intercept per satellite so a
satellite's level does not alias into the season, and `doy` as the harness builds it (`fit_arguments`: the day
of the year plus the hour over 24). The groups: every row, each tercile of the trailing 81-day F10.7 over the
scored rows, and each mission family. A harmonic that changes sign with the flux asks for the cross terms; one
that is flat across the families' heights asks for a season on the boundary scale (`plans/18` I10).

Intervals: 95 % percentile, whole years drawn with replacement (`cluster-intervals.py`'s `year` level, the one
§10.36 prints the models on), 4 000 draws, or every resample when a group spans fewer than seven years. Each
draw sums the years' normal equations and solves them again. The amplitude `hypot(a, b)` is biased upward when
it is small, so the two components carry their own intervals, and the day of the maximum is printed only
where the interval of one component clears zero.

The rows are the harness's: every `STEP`-th row of each satellite's corpus file, in `fit-sdtm-corpus.py`'s
satellite order, so a saved fold's `test` indexes them. The tool holds each fold's saved satellite codes to the
rows it rebuilds, and prints the SHA-256 of every file it reads.

    tools/season-harmonics.py [--field default] [--kind family] [--draws 4000]
    tools/season-harmonics.py --pari FILE     # also write the all-rows normal equations as a PARI check

Run under `uv run --project tools --locked python -I`, after `tools/evaluate-sdtm.py run --kind family`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import pathlib
import sys
from fractions import Fraction

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CORPUS = ROOT / "data" / "validation" / "tudelft-v02" / "corpus"
FEED = ROOT / "data" / "validation" / "density" / "SW-All.csv"
EVAL = ROOT / "data" / "validation" / "sdtm-eval"
SPLITS = ROOT / "docs" / "sdtm-splits.json"
# `fit-sdtm-corpus.py`'s satellites and families, in its order: a fold's `test` indexes rows built in it.
SATELLITES = ("GC", "SA", "SB", "SC", "GA", "GB", "CH", "GO")
FAMILY = {
    "CH": "CHAMP",
    "GA": "GRACE",
    "GB": "GRACE",
    "GO": "GOCE",
    "GC": "GRACE-FO",
    "SA": "Swarm",
    "SB": "Swarm",
    "SC": "Swarm",
}
EPOCH_2000 = dt.datetime(2000, 1, 1)
YEAR_DAYS = 365.25
ENUMERATE_BELOW = 7
CONFIDENCE = 0.95
SEED = 20261205
HARMONICS = ("annual cos", "annual sin", "semiannual cos", "semiannual sin")


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def harness_rows(step: int, phase: int = 0) -> pl.DataFrame:
    """The harness's rows: `row` (the index a fold's `test` holds), `sat`, `family`, `t`, `altitude` (m),
    `rho` (kg/m^3), `f107` (the day before's), `f107a` (the trailing 81-day mean of the day), `doy`."""
    frames = []
    start = 0
    for sat in SATELLITES:
        z = np.load(CORPUS / f"corpus_{sat}.npz")
        pick = np.arange(phase, z["t_ms"].size, step)
        frames.append(
            pl.DataFrame(
                {
                    "row": np.arange(start, start + pick.size),
                    "sat": [sat] * pick.size,
                    "t_ms": z["t_ms"][pick],
                    "altitude": z["altitude_m"][pick],
                    "rho": z["rho"][pick],
                }
            )
        )
        start += pick.size
    rows = pl.concat(frames).with_columns(
        family=pl.col("sat").replace_strict(FAMILY),
        t=pl.lit(EPOCH_2000) + pl.duration(milliseconds=pl.col("t_ms")),
    )
    feed = pl.read_csv(
        FEED,
        columns=["DATE", "F10.7_OBS", "F10.7_OBS_LAST81"],
        schema_overrides={"F10.7_OBS": pl.Float64, "F10.7_OBS_LAST81": pl.Float64},
    ).with_columns(pl.col("DATE").str.to_date())
    rows = rows.with_columns(
        day=pl.col("t").dt.date(),
        before=pl.col("t").dt.date() - pl.duration(days=1),
    )
    rows = rows.join(
        feed.select(day="DATE", f107a="F10.7_OBS_LAST81"), on="day", how="left"
    ).join(feed.select(before="DATE", f107="F10.7_OBS"), on="before", how="left")
    rows = rows.sort("row").with_columns(
        doy=pl.col("t").dt.ordinal_day().cast(pl.Float64)
        + pl.col("t").dt.hour().cast(pl.Float64) / 24.0
    )
    if rows["f107a"].is_null().any() or rows["f107"].is_null().any():
        sys.exit("SW-All.csv lacks a flux for some corpus day")
    return rows.drop("t_ms", "day", "before")


def fold_residuals(field: str, kind: str) -> tuple[pl.DataFrame, list[str]]:
    """Every saved fold of `kind` under `field`: `row`, `residual`, `fold`; and one line per file read."""
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    parts, lines = [], []
    for split in splits["splits"]:
        path = EVAL / field / f"{split['name']}.npz"
        if split["kind"] != kind or not path.exists():
            continue
        z = np.load(path)
        parts.append(
            pl.DataFrame(
                {
                    "row": z["test"],
                    "residual": z["residual"],
                    "saved_sat": z["sat"].astype(str),
                    "fold": [split["name"]] * z["test"].size,
                }
            )
        )
        lines.append(f"{path.relative_to(ROOT)} sha256 {digest(path)}")
    if not parts:
        sys.exit(f"no {kind} folds under {field}")
    return pl.concat(parts), lines


def design(doy: np.ndarray, sat_codes: np.ndarray, k: int) -> np.ndarray:
    """`k` satellite indicator columns, then the four harmonics."""
    w = 2.0 * np.pi * doy / YEAR_DAYS
    out = np.zeros((doy.size, k + 4))
    out[np.arange(doy.size), sat_codes] = 1.0
    out[:, k:] = np.column_stack(
        [np.cos(w), np.sin(w), np.cos(2.0 * w), np.sin(2.0 * w)]
    )
    return out


def solve(normal: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The least-squares coefficients from summed normal equations. A satellite absent from a resample leaves
    its indicator's row and column at zero; `lstsq` gives that intercept 0 and the rest their solution."""
    return np.linalg.lstsq(normal, right, rcond=None)[0]


def fit_group(
    doy: np.ndarray,
    residual: np.ndarray,
    sat: np.ndarray,
    year: np.ndarray,
    draws: int,
    seed: int = SEED,
) -> dict:
    """The four harmonic coefficients, their year-clustered draws, and what is needed to print them."""
    sats, sat_codes = np.unique(sat, return_inverse=True)
    years, year_codes = np.unique(year, return_inverse=True)
    k = sats.size
    x = design(doy, sat_codes, k)
    width = x.shape[1]
    normal = np.zeros((years.size, width, width))
    right = np.zeros((years.size, width))
    for c in range(years.size):
        here = year_codes == c
        normal[c] = x[here].T @ x[here]
        right[c] = x[here].T @ residual[here]
    point = solve(normal.sum(axis=0), right.sum(axis=0))[k:]
    if years.size < ENUMERATE_BELOW:
        picks = np.array(list(itertools.product(range(years.size), repeat=years.size)))
    else:
        picks = np.random.default_rng(seed).integers(0, years.size, (draws, years.size))
    resampled = np.array(
        [solve(normal[p].sum(axis=0), right[p].sum(axis=0))[k:] for p in picks]
    )
    return {
        "rows": residual.size,
        "years": years.size,
        "sats": "".join(f"{s} " for s in sats).strip(),
        "point": point,
        "draws": resampled,
        "normal": normal.sum(axis=0),
        "right": right.sum(axis=0),
        "k": k,
    }


def interval(values: np.ndarray) -> tuple[float, float]:
    tail = 100.0 * (1.0 - CONFIDENCE) / 2.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)


def peak_day(cos_term: float, sin_term: float, order: int) -> float:
    """The first day of the year at which `a cos(order w) + b sin(order w)` is largest."""
    phase = np.arctan2(sin_term, cos_term) % (2.0 * np.pi)
    return float(phase / order * YEAR_DAYS / (2.0 * np.pi))


def cells(result: dict) -> list[str]:
    """Each coefficient and each amplitude in per cent of `ln rho` (100 x), with its interval."""
    out = []
    for j in range(4):
        low, high = interval(result["draws"][:, j])
        out.append(
            f"{100 * result['point'][j]:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]"
        )
    for order, (c, s) in ((1, (0, 1)), (2, (2, 3))):
        amplitude = float(np.hypot(*result["point"][[c, s]]))
        low, high = interval(np.hypot(result["draws"][:, c], result["draws"][:, s]))
        clear = any(interval(result["draws"][:, j])[0] > 0.0 for j in (c, s)) or any(
            interval(result["draws"][:, j])[1] < 0.0 for j in (c, s)
        )
        day = (
            f", max at day {peak_day(*result['point'][[c, s]], order):.0f}"
            if clear
            else ""
        )
        out.append(f"{100 * amplitude:.2f} [{100 * low:.2f}, {100 * high:.2f}]{day}")
    return out


def pari_check(result: dict, path: pathlib.Path) -> None:
    """A PARI file that solves the all-rows normal equations exactly, over the rationals the doubles are, and
    holds this tool's four coefficients to them."""

    def exact(v: float) -> str:
        f = Fraction(float(v))
        return f"{f.numerator}/{f.denominator}"

    n = result["normal"]
    lines = [
        f"/* Written by tools/season-harmonics.py --pari: {result['rows']} rows. The normal equations of the",
        "   all-rows fit as the doubles summed them, solved exactly; the tool's coefficients against them. */",
        "M = [" + "; ".join(", ".join(exact(v) for v in row) for row in n) + "];",
        "b = [" + ", ".join(exact(v) for v in result["right"]) + "]~;",
        f"x = matsolve(M, b); k = {result['k']};",
        "tool = [" + ", ".join(exact(v) for v in result["point"]) + "];",
        "worst = vecmax(vector(4, j, abs(x[k + j] - tool[j]) / max(abs(x[k + j]), 1/10^6)));",
        'print("exact coefficients x 100: ", vector(4, j, precision(100. * x[k + j], 6)));',
        'print("worst relative difference from the tool: ", precision(1. * worst, 3));',
        'print(if (worst < 10^-9, "PASS", "FAIL"), ": the tool solves its normal equations to 1e-9");',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(name: str, result: dict) -> str:
    return f"{name} | {result['rows']} | {result['years']} | " + " | ".join(
        cells(result)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--field", default="default")
    parser.add_argument("--kind", default="family")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--pari", type=pathlib.Path)
    args = parser.parse_args()
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    rows = harness_rows(splits["step"], splits["phase"])
    folds, lines = fold_residuals(args.field, args.kind)
    data = folds.join(rows, on="row", how="left", validate="1:1")
    if (data["sat"] != data["saved_sat"]).any() or data["sat"].is_null().any():
        sys.exit("a saved fold's satellites differ from the rows rebuilt here")
    if not data["residual"].is_finite().all():
        sys.exit("a saved residual is not finite")
    print("\n".join(lines))
    print(f"{FEED.relative_to(ROOT)} sha256 {digest(FEED)}")
    edges = (
        data["f107a"].quantile(1 / 3, "linear"),
        data["f107a"].quantile(2 / 3, "linear"),
    )
    data = data.with_columns(
        tercile=pl.when(pl.col("f107a") < edges[0])
        .then(pl.lit("low"))
        .when(pl.col("f107a") < edges[1])
        .then(pl.lit("middle"))
        .otherwise(pl.lit("high")),
        year=pl.col("t").dt.year(),
    )
    print(
        f"{data.height} held-out rows of the {args.kind} folds of field {args.field}; "
        f"F10.7a terciles split at {edges[0]:.1f} and {edges[1]:.1f} sfu"
    )
    print(
        "Coefficients and amplitudes of ln(model/measured) x 100 (about per cent), 95 % intervals over years"
    )
    print(
        "group | rows | years | "
        + " | ".join(HARMONICS)
        + " | annual amplitude | semiannual amplitude"
    )
    groups: list[tuple[str, pl.Expr]] = [("all rows", pl.lit(True))]
    groups += [
        (
            f"F10.7a {label}",
            pl.col("tercile") == label,
        )
        for label in ("low", "middle", "high")
    ]
    groups += [
        (family, pl.col("family") == family)
        for family in ("GOCE", "CHAMP", "GRACE", "Swarm", "GRACE-FO")
    ]
    first = None
    for name, selected in groups:
        part = data.filter(selected)
        result = fit_group(
            part["doy"].to_numpy(),
            part["residual"].to_numpy(),
            part["sat"].to_numpy(),
            part["year"].to_numpy(),
            args.draws,
        )
        first = first or result
        extra = ""
        if name.startswith("F10.7a"):
            extra = f" ({part['f107a'].min():.0f}-{part['f107a'].max():.0f} sfu)"
        elif name != "all rows":
            extra = f" ({part['altitude'].quantile(0.05) / 1e3:.0f}-{part['altitude'].quantile(0.95) / 1e3:.0f} km)"
        print(report(name + extra, result))
    if args.pari:
        pari_check(first, args.pari)
        print(f"wrote {args.pari}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
