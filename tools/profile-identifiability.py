#!/usr/bin/env python3
"""Can the corpus tell SDTM-1's profile shape from its exospheric temperature? `plans/18` Ф23.AB, step 1.

`derivations/sdtm_profile_identifiability.mac` shows that the two columns a fit reads, `c_sig = d ln rho/d ln
sigma` and `c_T = d ln rho/d ln T_inf`, are not parallel: their ratio falls from `(T_inf - T0)/T_inf` at the
120 km boundary to 0 far above it. So a flux-dependent `sigma(F)` can be told from `T_inf` only where rows at
two quite different heights see the same flux. This tool counts where the corpus has them: the UTC days on
which a row below 300 km (GOCE, and CHAMP in its last months) and a row at or above 300 km are both scored,
so that both read that day's F10.7 and F10.7a. On those days it prints the condition number of the two
columns, each scaled to unit length (Belsley's scaling, so the number does not depend on the columns' units):
pooled over every row of the shared days, per day, and on the same days without the rows below 300 km. Two
more lines add the columns the fit also carries: the boundary scale's column of ones, and GOCE's own scale.

The columns are evaluated where the fit stands: `T_inf` of each row from the field the harness fitted on every
row before 2020 (`frozen-2020`, which holds all of GOCE and CHAMP), its `sigma`, and the row's geopotential
height. The closed forms are the derivation's items 1-3; `tools/test_profile_identifiability.py` holds them to
Maxima's printed values. The rows are the harness's (`season-harmonics.py`'s `harness_rows`).

    tools/profile-identifiability.py [--split frozen-2020] [--pari FILE]

`--pari` writes the pooled Gram matrices as the doubles summed them, for PARI/GP to take their condition
numbers from exact eigenvalues. Run under `uv run --project tools --locked python -I`.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
from fractions import Fraction

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# The profile's physics, which is the Rust's: the 120 km boundary and the five species.
import gen_sdtm_coefficients as g  # noqa: E402

LOW = 300_000.0

def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def columns(
    t_inf: np.ndarray, sigma: float, zeta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`(c_sig, c_T)`, the log-derivatives of the five-species profile in `ln sigma` and `ln T_inf`."""
    t_inf = np.asarray(t_inf, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    beta = g.MASS * g.BOUNDARY_GRAVITY / g.BOLTZMANN
    alpha = g.ALPHA
    t0 = g.BOUNDARY_TEMPERATURE
    decay = np.exp(-sigma * zeta)
    t = t_inf - (t_inf - t0) * decay
    integral = (sigma * zeta + np.log(t / t0)) / (sigma * t_inf)
    log_part = (
        np.log(g.MASS * g.NUMBER)
        - np.log(t / t0)[:, None] * (1.0 + alpha)
        - np.outer(integral, beta)
    )
    weight = np.exp(log_part - log_part.max(axis=1, keepdims=True))
    weight /= weight.sum(axis=1, keepdims=True)
    dt_dinf = 1.0 - decay
    dt_dsig = (t_inf - t0) * zeta * decay
    di_dinf = (dt_dinf / t) / (sigma * t_inf) - integral / t_inf
    di_dsig = (zeta + dt_dsig / t) / (sigma * t_inf) - integral / sigma
    per_t = -(1.0 + alpha) * (dt_dinf / t)[:, None] - np.outer(di_dinf, beta)
    per_s = -(1.0 + alpha) * (dt_dsig / t)[:, None] - np.outer(di_dsig, beta)
    return sigma * (weight * per_s).sum(axis=1), t_inf * (weight * per_t).sum(axis=1)


def condition(matrix: np.ndarray) -> float:
    """The 2-norm condition number of `matrix` with each column scaled to unit length."""
    scaled = matrix / np.linalg.norm(matrix, axis=0)
    s = np.linalg.svd(scaled, compute_uv=False)
    return float(s[0] / s[-1])


def frozen_temperatures(split: str) -> tuple[np.ndarray, float]:
    """`T_inf` on every harness row under `split`'s saved field, and its `sigma`, the way `evaluate-sdtm.py
    export` rebuilds a fold's field."""
    harness = load("evaluate_sdtm", "evaluate-sdtm.py")
    fit = harness.fit
    saved = np.load(harness.OUT / "default" / f"{split}.npz")
    rows, drivers = fit.load_corpus(
        harness.STEP, trailing_mean=True, phase=harness.PHASE
    )
    arg = g.fit_arguments(rows, drivers, 2)
    model = harness.fold_model(
        arg,
        rows["sat"].to_numpy(),
        tuple(saved["train_sats"]),
        harness.FIELDS["default"],
        None,
    )
    p = saved["parameters"]
    if p.size != model.pack.size:
        sys.exit(f"{split}: {p.size} parameters saved, the form has {model.pack.size}")
    kernel = model.kernel(p)
    exponent = (
        model.design(*kernel, excess=model.excess(p), gain=model.gain(p))
        @ p[: model.pack.n_c]
    )
    return g.BOUNDARY_TEMPERATURE + np.exp(exponent), model.shape(p)


def pari_check(grams: dict[str, tuple[np.ndarray, float]], path: pathlib.Path) -> None:
    def exact(v: float) -> str:
        f = Fraction(float(v))
        return f"{f.numerator}/{f.denominator}"

    lines = [
        "/* Written by tools/profile-identifiability.py --pari: each pooled Gram matrix of the unit-scaled",
        "   columns as the doubles summed them; the condition number from its exact eigenvalues. */",
        "default(realprecision, 50);",
        "kappa(G) = my(e = qfjacobi(G)[1]); sqrt(vecmax(e)/vecmin(e));",
    ]
    for name, (gram, tool) in grams.items():
        matrix = "; ".join(", ".join(exact(v) for v in row) for row in gram)
        lines.append(
            f"k = kappa([{matrix}]); ok = abs(k - {exact(tool)})/k < 10^-9; "
            f'print("{name}: condition number ", precision(k, 8), if (ok, " PASS", " FAIL"));'
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", default="frozen-2020")
    parser.add_argument("--pari", type=pathlib.Path)
    args = parser.parse_args()
    season = load("season_harmonics", "season-harmonics.py")
    splits = season.json.loads(season.SPLITS.read_text(encoding="utf-8"))
    rows = season.harness_rows(splits["step"], splits["phase"])
    t_inf, sigma = frozen_temperatures(args.split)
    if t_inf.size != rows.height:
        sys.exit("the harness's rows and the ones rebuilt here differ in number")
    c_sig, c_t = columns(t_inf, sigma, g.geopotential(rows["altitude"].to_numpy()))
    rows = rows.with_columns(
        t_inf=pl.Series(t_inf),
        c_sig=pl.Series(c_sig),
        c_t=pl.Series(c_t),
        day=pl.col("t").dt.date(),
        low=pl.col("altitude") < LOW,
    )
    days = (
        rows.group_by("day")
        .agg(
            low=pl.col("low").sum(),
            high=(~pl.col("low")).sum(),
            f107a=pl.col("f107a").first(),
        )
        .filter((pl.col("low") > 0) & (pl.col("high") > 0))
        .sort("day")
    )
    shared = rows.join(days.select("day"), on="day", how="semi")
    print(
        f"field {args.split}: sigma {sigma:.6e} /m; {rows.height} harness rows, "
        f"{int(rows['low'].sum())} below {LOW / 1e3:.0f} km"
    )
    by_sat = (
        shared.group_by("sat", "low")
        .agg(rows=pl.len(), km=pl.col("altitude").median() / 1e3)
        .sort("low", "sat")
    )
    print(
        f"{days.height} shared days, {days['day'].min()} to {days['day'].max()}; "
        f"{int(days['low'].sum())} rows below and {int(days['high'].sum())} at or above {LOW / 1e3:.0f} km"
    )
    for r in by_sat.iter_rows(named=True):
        side = "below" if r["low"] else "above"
        print(f"  {r['sat']} {side}: {r['rows']} rows, median {r['km']:.0f} km")
    edges = (79.7, 126.3)
    terciles = days.select(
        low=(pl.col("f107a") < edges[0]).sum(),
        middle=((pl.col("f107a") >= edges[0]) & (pl.col("f107a") < edges[1])).sum(),
        high=(pl.col("f107a") >= edges[1]).sum(),
    ).row(0)
    print(
        f"F10.7a on the shared days {days['f107a'].min():.1f}-{days['f107a'].max():.1f} sfu; days in §10.59's "
        f"terciles (below {edges[0]}, to {edges[1]}, above): {terciles[0]}, {terciles[1]}, {terciles[2]}"
    )
    low = shared["low"].to_numpy()
    both = np.column_stack([shared["c_sig"].to_numpy(), shared["c_t"].to_numpy()])
    goce = (shared["sat"] == "GO").to_numpy().astype(float)
    ones = np.ones(low.size)
    cases = {
        "the two columns, every row of the shared days": both,
        "the two columns, the same days without the rows below 300 km": both[~low],
        "with the boundary scale's column of ones": np.column_stack([ones, both]),
        "with the boundary scale and GOCE's own scale": np.column_stack(
            [ones, goce, both]
        ),
    }
    print("condition number of the unit-scaled columns:")
    grams = {}
    for name, matrix in cases.items():
        value = condition(matrix)
        print(f"  {name}: {value:.2f} ({matrix.shape[0]} rows)")
        scaled = matrix / np.linalg.norm(matrix, axis=0)
        grams[name] = (scaled.T @ scaled, value)
    per_day = [
        condition(np.column_stack([part["c_sig"].to_numpy(), part["c_t"].to_numpy()]))
        for part in shared.partition_by("day")
    ]
    q = np.percentile(per_day, [10, 50, 90])
    print(
        f"  per shared day, the two columns: median {q[1]:.2f}, 10-90 % {q[0]:.2f}-{q[2]:.2f} "
        f"({len(per_day)} days)"
    )
    for name, part in (
        ("below", shared.filter(pl.col("low"))),
        ("above", shared.filter(~pl.col("low"))),
    ):
        ratio = (part["c_sig"] / part["c_t"]).to_numpy()
        print(
            f"  c_sig/c_T on the rows {name} {LOW / 1e3:.0f} km: median {np.median(ratio):.3f}, "
            f"10-90 % {np.percentile(ratio, 10):.3f}-{np.percentile(ratio, 90):.3f}; "
            f"T_inf median {part['t_inf'].median():.0f} K"
        )
    if args.pari:
        pari_check(grams, args.pari)
        print(f"wrote {args.pari}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
