#!/usr/bin/env python3
"""A drag-weighted residual as the prediction target: the statistic `J` of `plans/18` Ф23.AH, and its test.

A fitted drag scale absorbs a density model's level, so what reaches a 1-3-day orbit prediction is how the
density departs from its level of the day before (F81). To first order in the integrated decay
(`derivations/drag_weighted_drift.mac`) that departure moves the satellite along its track by

    delta_s(T) = -(3/2) n int_0^T (T - tau) adot0(tau) eps~(tau) dtau,

`adot0` the decay rate of the semi-major axis under the measured density and `eps~` the relative density error
left after the fit span's mean is taken out. `J` is that integral on the harness's residuals, with no
propagation. Every choice below is ledger row R2's (`docs/sdtm-selection-ledger.md`), written before `J` was
computed: the arcs, the propagated error it is ranked against, the constants, the quadrature, the cluster and
the threshold. The tool prints the registered row's outcome first, then the description it names, and only
if the row holds, `J` on every satellite and year of the family folds.

    tools/drag-weighted-residual.py [--draws 4000] [--pari FILE]

`--pari` writes a PARI/GP file that recomputes three arcs' `J` from their rows and the rank correlation from
the pairs, exactly. Run under `uv run --project tools --locked python -I`, after `tools/evaluate-sdtm.py run
--kind frozen` and `--kind family`, and `tools/orbit-pilot.py run` and `run --calibrated`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import pathlib
import statistics
import sys
from fractions import Fraction

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = pathlib.Path(__file__).resolve().parent

# Ledger row R2.
SPAN_FIT = 24 * 3600.0
HORIZON = 72 * 3600.0
MIN_FIT_ROWS = 9
MIN_PREDICTION_ROWS = 27
MAX_GAP = 6 * 3600.0
BALLISTIC = 0.004  # m^2/kg, the pilot's nominal C_d A/m (`orbit_prediction.rs`)
EARTH_RADIUS = 6_378_137.0  # m, WGS 84
MU = 3.986004418e14  # m^3/s^2, WGS 84
THRESHOLD = 0.5
DRAWS = 4000
SEED = 20261205
ARCS = 149
ARCS_BY_SAT = {"GC": 40, "SA": 34, "SB": 40, "SC": 35}
CORPUS_FIRST_EPOCH = dt.datetime(2000, 1, 1)
STEP_DAYS = 14


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cell_widths(tau: np.ndarray, horizon: float) -> np.ndarray:
    """The length of the part of `[0, horizon]` nearer to each sorted `tau` than to any other."""
    edges = np.concatenate([[0.0], (tau[1:] + tau[:-1]) / 2.0, [horizon]])
    return np.diff(edges)


def drift(
    tau: np.ndarray,
    adot0: np.ndarray,
    eps: np.ndarray,
    n: float,
    horizon: float = HORIZON,
) -> float:
    """`-(3/2) n sum (T - tau_i) adot0_i eps_i w_i`: `delta_s(T)` on samples, in metres."""
    return float(
        -1.5 * n * np.sum((horizon - tau) * adot0 * eps * cell_widths(tau, horizon))
    )


def arc_j(part: pl.DataFrame, epoch: dt.datetime) -> tuple[float | None, str, dict]:
    """`J` of one arc from one satellite's scored rows (`t`, `altitude`, `rho`, `residual`), or `None` and why.

    Also returns what PARI needs to recompute it."""
    seconds = (part["t"] - epoch).dt.total_microseconds().to_numpy() / 1e6
    fit = (seconds >= -SPAN_FIT) & (seconds < 0.0)
    ahead = (seconds >= 0.0) & (seconds <= HORIZON)
    if fit.sum() < MIN_FIT_ROWS:
        return None, f"{int(fit.sum())} fit-span rows", {}
    if ahead.sum() < MIN_PREDICTION_ROWS:
        return None, f"{int(ahead.sum())} prediction rows", {}
    span = np.concatenate([[-SPAN_FIT], np.sort(seconds[fit | ahead]), [HORIZON]])
    if np.diff(span).max() > MAX_GAP:
        return None, f"a gap of {np.diff(span).max() / 3600:.1f} h", {}
    eps = np.expm1(part["residual"].to_numpy())
    level = float(eps[fit].mean())
    tau = seconds[ahead]
    order = np.argsort(tau)
    tau = tau[order]
    a = EARTH_RADIUS + part["altitude"].to_numpy()[ahead][order]
    rho = part["rho"].to_numpy()[ahead][order]
    adot0 = -BALLISTIC * rho * np.sqrt(MU * a)
    n = float(np.sqrt(MU / a.mean() ** 3))
    tilde = eps[ahead][order] - level
    inputs = {
        "tau": tau,
        "a": a,
        "rho": rho,
        "eps": eps[ahead][order],
        "fit_eps": eps[fit],
    }
    return drift(tau, adot0, tilde, n), "", inputs


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def clustered(
    x: np.ndarray, y: np.ndarray, epochs: np.ndarray, statistic, draws: int
) -> tuple[float, float, float]:
    """`statistic(x, y)` and its 95 % percentile interval, whole epochs drawn with replacement."""
    labels, codes = np.unique(epochs, return_inverse=True)
    members = [np.flatnonzero(codes == k) for k in range(labels.size)]
    rng = np.random.default_rng(SEED)
    values = np.empty(draws)
    for i in range(draws):
        pick = np.concatenate(
            [members[k] for k in rng.integers(0, labels.size, labels.size)]
        )
        values[i] = statistic(x[pick], y[pick])
    low, high = np.percentile(values, [2.5, 97.5])
    return statistic(x, y), float(low), float(high)


def pilot_arcs(pilot) -> list[str]:
    """§10.57's calibrated arcs, by `orbit-pilot.py`'s `score` and `score_calibrated` rules."""
    _, fits = pilot.read_results()
    arcs = sorted({k[0] for k in fits})
    per_sat = {
        sat: statistics.median(v[1] for k, v in fits.items() if k[0].startswith(sat))
        for sat in pilot.SATELLITES
    }
    kept = [
        a
        for a in arcs
        if all(
            fits[a, m, o][1] <= pilot.OUTLIER * per_sat[a[:2]]
            for m in pilot.MODELS
            for o in pilot.MODES
        )
    ]
    calibrated = {}
    for line in pilot.CALIBRATED.read_text().splitlines():
        cells = line.split("\t")
        if len(cells) >= 10:
            calibrated[cells[0], cells[1]] = float(cells[8])
    subset = [a for a in kept if pilot.in_calibrated_subset(a)]
    both = [a for a in subset if all((a, m) in calibrated for m in pilot.MODELS)]
    limit = {
        sat: pilot.OUTLIER
        * statistics.median(
            calibrated[a, m] for a in both if a.startswith(sat) for m in pilot.MODELS
        )
        for sat in pilot.SATELLITES
    }
    return [
        a for a in both if all(calibrated[a, m] <= limit[a[:2]] for m in pilot.MODELS)
    ]


def along_track(pilot, mode: str) -> dict[str, float]:
    out = {}
    for line in pilot.RESULTS.read_text().splitlines():
        cells = line.split("\t")
        if (
            len(cells) >= 10
            and cells[1] == "sdtm"
            and cells[2] == mode
            and int(float(cells[3])) == 72
        ):
            out[cells[0]] = float(cells[5])
    return out


def scored(season, field: str, kind: str) -> pl.DataFrame:
    folds, _ = season.fold_residuals(field, kind)
    splits = season.json.loads(season.SPLITS.read_text(encoding="utf-8"))
    rows = season.harness_rows(splits["step"], splits["phase"])
    data = folds.join(rows, on="row", how="left", validate="1:1")
    if (data["sat"] != data["saved_sat"]).any():
        sys.exit("a saved fold's satellites differ from the rows rebuilt here")
    return data.select("sat", "t", "altitude", "rho", "residual").sort("sat", "t")


def exact(v: float) -> str:
    f = Fraction(float(v))
    return f"{f.numerator}/{f.denominator}"


def pari_check(
    samples: list[tuple[float, dict]],
    pairs: tuple[np.ndarray, np.ndarray],
    rho: float,
    path,
):
    vec = lambda values: "[" + ", ".join(exact(v) for v in values) + "]"  # noqa: E731
    lines = [
        "/* Written by tools/drag-weighted-residual.py --pari: three arcs' J from their rows, and Spearman's",
        "   rank correlation from the (J, s) pairs, in exact arithmetic on the doubles the tool read. */",
        "default(realprecision, 50);",
        f"B = {exact(BALLISTIC)}; R = {EARTH_RADIUS:.0f}; mu = {MU:.0f}; T = {HORIZON:.0f};",
        "J(tau, a, rho, eps, fit) = {",
        "  my(m = #tau, lev = vecsum(fit)/#fit, n = sqrt(mu/(vecsum(a)/m)^3), e, w, s = 0);",
        "  e = concat(concat([0], vector(m - 1, i, (tau[i] + tau[i + 1])/2)), [T]);",
        "  for (i = 1, m, w = e[i + 1] - e[i];",
        "    s += (T - tau[i])*(-B*rho[i]*sqrt(mu*a[i]))*(eps[i] - lev)*w);",
        "  -3/2*n*s;",
        "}",
        "ok = 1;",
    ]
    for value, d in samples:
        lines.append(
            f"j = J({vec(d['tau'])}, {vec(d['a'])}, {vec(d['rho'])}, {vec(d['eps'])}, {vec(d['fit_eps'])}); "
            f'ok = ok && abs(j - {exact(value)}) <= 1e-9*abs(j); print("J ", precision(j, 10), " m");'
        )
    x, y = pairs
    lines += [
        f"x = {vec(x)}; y = {vec(y)};",
        "rk(v) = my(m = #v, r = vector(m)); for (i = 1, m, my(lt = 0, eq = 0); for (j = 1, m, "
        "if (v[j] < v[i], lt++, if (v[j] == v[i], eq++))); r[i] = lt + (eq + 1)/2); r;",
        "pear(u, v) = my(m = #u, mu1 = vecsum(u)/m, mv = vecsum(v)/m); "
        "sum(i = 1, m, (u[i] - mu1)*(v[i] - mv))/sqrt(sum(i = 1, m, (u[i] - mu1)^2)*sum(i = 1, m, (v[i] - mv)^2));",
        f"rs = pear(rk(x), rk(y)); ok = ok && abs(rs - {exact(rho)}) < 1e-12;",
        'print("Spearman ", precision(rs, 10));',
        'print(if (ok, "PASS", "FAIL"), ": three arcs\' J to 1e-9 and Spearman\'s rank correlation to 1e-12");',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def corpus_table(season) -> None:
    """`J` at 72 h on every satellite and year of the family folds, as the row says when it holds."""
    data = scored(season, "default", "family")
    print(
        "\nJ at 72 h on the family folds' residuals: median |J| by satellite and year, m, 95 % over arcs"
    )
    print("satellite | year | arcs | median |J| [95 %]")
    for sat in season.SATELLITES:
        part = data.filter(pl.col("sat") == sat)
        first, last = part["t"].min(), part["t"].max()
        epoch = CORPUS_FIRST_EPOCH
        values: dict[int, list[float]] = {}
        while epoch <= last:
            if epoch - dt.timedelta(seconds=SPAN_FIT) >= first:
                window = part.filter(
                    (pl.col("t") >= epoch - dt.timedelta(seconds=SPAN_FIT))
                    & (pl.col("t") <= epoch + dt.timedelta(seconds=HORIZON))
                )
                if window.height:
                    j, _, _ = arc_j(window, epoch)
                    if j is not None:
                        values.setdefault(epoch.year, []).append(abs(j))
            epoch += dt.timedelta(days=STEP_DAYS)
        for year, v in sorted(values.items()):
            v = np.array(v)
            rng = np.random.default_rng(SEED)
            draws = np.median(v[rng.integers(0, v.size, (DRAWS, v.size))], axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            print(
                f"{sat} | {year} | {v.size} | {np.median(v):.0f} [{low:.0f}, {high:.0f}]"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--pari", type=pathlib.Path)
    args = parser.parse_args()
    pilot = load("orbit_pilot", "orbit-pilot.py")
    season = load("season_harmonics", "season-harmonics.py")
    arcs = pilot_arcs(pilot)
    by_sat = {s: sum(a.startswith(s) for a in arcs) for s in ARCS_BY_SAT}
    if len(arcs) != ARCS or by_sat != ARCS_BY_SAT:
        sys.exit(
            f"the pilot's calibrated arcs are {len(arcs)}, {by_sat}: not §10.57's 149"
        )
    data = scored(season, "default", "frozen")
    observed, forecast = along_track(pilot, "observed"), along_track(pilot, "forecast")
    rows, samples = [], []
    for arc in arcs:
        sat, epoch = arc[:2], dt.datetime.fromisoformat(arc[3:])
        window = data.filter(
            (pl.col("sat") == sat)
            & (pl.col("t") >= epoch - dt.timedelta(seconds=SPAN_FIT))
            & (pl.col("t") <= epoch + dt.timedelta(seconds=HORIZON))
        )
        j, why, inputs = arc_j(window, epoch)
        if j is None:
            print(f"{arc} leaves: {why}")
            continue
        rows.append((arc, sat, arc[3:], j, observed[arc], forecast[arc]))
        if len(samples) < 3:
            samples.append((j, inputs))
    table = pl.DataFrame(
        rows, schema=["arc", "sat", "epoch", "J", "s", "s_forecast"], orient="row"
    )
    x, y, epochs = (
        table["J"].to_numpy(),
        table["s"].to_numpy(),
        table["epoch"].to_numpy(),
    )
    rho, low, high = clustered(x, y, epochs, spearman, args.draws)
    holds = low > THRESHOLD
    print(
        f"\nledger row R2: {table.height} arcs in {np.unique(epochs).size} epochs; Spearman's rank correlation "
        f"of J with the observed-mode 72 h along-track error: {rho:+.3f} [{low:+.3f}, {high:+.3f}]"
    )
    print(
        f"registered threshold: the lower end above {THRESHOLD} -> "
        + (
            "J tracks the propagated arcs"
            if holds
            else "J does not track the propagated arcs"
        )
    )
    print("\ndescription, deciding nothing:")
    print(
        f"  median |J| {np.median(np.abs(x)):.0f} m, median |s| {np.median(np.abs(y)):.0f} m"
    )
    lines = (
        ("|J| against |s|", np.abs(x), np.abs(y), epochs, spearman),
        (
            "J against the forecast mode's s",
            x,
            table["s_forecast"].to_numpy(),
            epochs,
            spearman,
        ),
        (
            "Pearson's r of J with s",
            x,
            y,
            epochs,
            lambda u, v: float(np.corrcoef(u, v)[0, 1]),
        ),
    )
    for name, u, v, e, stat in lines:
        value, lo, hi = clustered(u, v, e, stat, args.draws)
        print(f"  {name}: {value:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for sat in ARCS_BY_SAT:
        part = table.filter(pl.col("sat") == sat)
        value, lo, hi = clustered(
            part["J"].to_numpy(),
            part["s"].to_numpy(),
            part["epoch"].to_numpy(),
            spearman,
            args.draws,
        )
        print(
            f"  {sat}, {part.height} arcs: Spearman {value:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        )
    if args.pari:
        pari_check(samples, (x, y), rho, args.pari)
        print(f"wrote {args.pari}")
    if holds:
        corpus_table(season)
    else:
        print("\nthe row does not hold: J scores no satellite or year (ledger row R2)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
