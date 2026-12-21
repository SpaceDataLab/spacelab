#!/usr/bin/env python3
"""Where a field's held-out residual carries structure, on its family folds (`plans/20` §5.11, R2 W4, step 1).

Descriptive: it fits nothing and decides nothing. It reads a field's five family folds as
`tools/evaluate-sdtm.py run --kind family` wrote them, and prints three tables:

* `night`: the mean of `ln(model/measured)` at local solar time 0-9 h minus that at 12-18 h, each satellite's
  own mean removed, in percent, for the field and for NRLMSISE-00 on the same rows, with a 95 % interval from
  4 000 draws of 27-day blocks (`cluster-intervals.py`'s `rotation` level);
* `spread`: the field's MAPE by 3-hour bin of local time, per family and per band of the 81-day flux;
* `projection`: how much of the residual a structure would explain if it transferred to a family it never
  saw. Each fold's fitted parameters rebuild its model on its test rows, and the profile's partial derivatives
  there give a structure's columns: helium's mass fraction `w_He` times a harmonic for a term in helium's
  boundary density, `d ln rho / d ln T_inf` times one for a term in `T_inf`, `d ln rho / d ln sigma` or
  `d ln rho / d ln T0` for the profile. With each satellite's mean removed from the residual and the
  columns, the columns are regressed on four families' residuals and the fit is applied to the fifth. The
  printed number is the pooled MAPE after minus before, each satellite's mean removed, in points. It is a
  first-order screen: a refit moves every other parameter as well.

    tools/residual-structure.py [--field nitric_flux_wang_k2] night|spread|projection

Run under `uv run --project tools --locked python -I`. It reads `data/validation/sdtm-eval/`, never a
`frozen-2020` row, and writes nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SEED = 20261221
DRAWS = 4000
ROTATION_DAYS = 27
NIGHT, AFTERNOON = (0.0, 9.0), (12.0, 18.0)
FLUX_BANDS = ((60.0, 90.0), (90.0, 130.0), (130.0, 400.0))
STEP = 1.0e-3


def load_harness():
    spec = importlib.util.spec_from_file_location(
        "evaluate_sdtm", HERE / "evaluate-sdtm.py"
    )
    assert spec is not None and spec.loader is not None
    harness = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_sdtm"] = harness
    spec.loader.exec_module(harness)
    return harness


def species(g, t_inf: np.ndarray, sigma, zeta: np.ndarray, t0: float, helium=None) -> np.ndarray:
    """Each species' mass density of the Bates profile with boundary temperature `t0`, helium's times `e^helium`
    where a field carries R2 W4's helium term: rows x species."""
    decay = np.exp(-sigma * zeta)
    t = t_inf - (t_inf - t0) * decay
    integral = (sigma * zeta + np.log(t / t0)) / (sigma * t_inf)
    barometric = g.MASS * g.BOUNDARY_GRAVITY / g.BOLTZMANN
    out = (
        g.MASS
        * g.NUMBER
        * (t0 / t)[:, None] ** (1.0 + g.ALPHA)
        * np.exp(-np.outer(integral, barometric))
    )
    if helium is not None:
        out[:, g.HELIUM] *= np.exp(helium)
    return out


def demeaned(values: np.ndarray, sat: np.ndarray) -> np.ndarray:
    out = np.array(values, dtype=float, copy=True)
    for s in np.unique(sat):
        k = sat == s
        out[k] -= out[k].mean(axis=0)
    return out


def block_contrast(x, block, first, second, rng) -> tuple[float, float, float]:
    """`100 (mean x[first] - mean x[second])` and its 95 % interval over whole blocks."""
    ids = np.unique(block[first | second], return_inverse=True)[1]
    full = np.zeros(block.size, dtype=int)
    full[first | second] = ids
    k = ids.max() + 1
    sums = [np.bincount(full[m], weights=x[m], minlength=k) for m in (first, second)]
    counts = [np.bincount(full[m], minlength=k) for m in (first, second)]
    point = 100.0 * (x[first].mean() - x[second].mean())
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        draws[i] = 100.0 * (
            (w * sums[0]).sum() / (w * counts[0]).sum()
            - (w * sums[1]).sum() / (w * counts[1]).sum()
        )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("table", choices=("night", "spread", "projection"))
    parser.add_argument("--field", default="nitric_flux_wang_k2")
    args = parser.parse_args()
    harness = load_harness()
    fit, g = harness.fit, harness.g
    rows, drivers = fit.load_corpus(harness.STEP, phase=harness.PHASE)
    folds = sorted((harness.OUT / args.field).glob("family-*.npz"))
    if len(folds) != 5:
        sys.exit(f"{args.field}: {len(folds)} family folds on disk, not 5")
    loaded = [harness.load_fold(p) for p in folds]
    test = np.concatenate([z["test"] for z in loaded])
    residual = np.concatenate([z["residual"] for z in loaded])
    msis = np.concatenate([z["msis"] for z in loaded])
    sat = rows["sat"].to_numpy()[test]
    family = rows["family"].to_numpy()[test]
    lst = rows["lst"].to_numpy()[test]
    lat = rows["latitude"].to_numpy()[test]
    f107a = rows["f107a"].to_numpy()[test]
    t = rows["t"].to_numpy()[test]
    block = (
        (t - np.datetime64("2000-01-01")) // np.timedelta64(ROTATION_DAYS, "D")
    ).astype(int)
    print(
        f"{args.field}: {test.size} rows on the five family folds, MAPE {g.mape(residual):.2f}"
    )

    if args.table == "night":
        rng = np.random.default_rng(SEED)
        first = (lst >= NIGHT[0]) & (lst < NIGHT[1])
        second = (lst >= AFTERNOON[0]) & (lst < AFTERNOON[1])
        answered = np.isfinite(msis)
        own, theirs = demeaned(residual, sat), np.full(msis.size, np.nan)
        theirs[answered] = demeaned(msis[answered], sat[answered])
        subsets = {
            "all": np.ones(test.size, dtype=bool),
            "rows before 2020": t < np.datetime64("2020-01-01"),
            "|lat| < 40": np.abs(lat) < 40.0,
            "|lat| >= 60": np.abs(lat) >= 60.0,
            "F10.7a < 100": f107a < 100.0,
            "F10.7a >= 150": f107a >= 150.0,
            **{f"family {f}": family == f for f in np.unique(family)},
        }
        print(
            "night (0-9 h) minus afternoon (12-18 h), 100 x mean ln(M/O), each satellite's mean removed"
        )
        print("| rows | field | NRLMSISE-00 |")
        for name, mask in subsets.items():
            m = mask & answered
            a = block_contrast(own, block, m & first, m & second, rng)
            b = block_contrast(theirs, block, m & first, m & second, rng)
            print(
                f"| {name} | {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] | {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] |"
            )
        return 0

    if args.table == "spread":
        edges = np.arange(0.0, 24.1, 3.0)
        print("MAPE of the field by local time, 3-hour bins from 0 h")
        print(
            "| family | flux | "
            + " | ".join(f"{a:.0f}-{b:.0f} h" for a, b in itertools.pairwise(edges))
            + " |"
        )
        for f in np.unique(family):
            for band in ((0.0, 1e9), *FLUX_BANDS):
                k = (family == f) & (f107a >= band[0]) & (f107a < band[1])
                cells = []
                for a, b in itertools.pairwise(edges):
                    m = k & (lst >= a) & (lst < b)
                    cells.append(
                        f"{g.mape(residual[m]):.1f}" if m.sum() >= 100 else "-"
                    )
                label = "all" if band[1] > 1e8 else f"{band[0]:.0f}-{band[1]:.0f}"
                print(f"| {f} | {label} | " + " | ".join(cells) + " |")
        return 0

    settings = harness.FIELDS[args.field]
    arg = g.fit_arguments(rows, drivers, 2)
    arg["wind"], arg["wind_map"] = drivers.wind, drivers.wind_map
    every_sat = rows["sat"].to_numpy()
    harmonic3 = g.basis(
        np.deg2rad(rows["latitude"].to_numpy()), rows["lst"].to_numpy(), 3
    )
    blocks: dict[str, list[np.ndarray]] = {}
    for z in loaded:
        index, p = z["test"], z["parameters"]
        model = harness.fold_model(
            arg, every_sat, tuple(str(s) for s in z["train_sats"]), settings, None
        )
        design = model.design_at(p)
        t_inf, _ = model.temperature(p, index, design)
        sigma = model.shape_rows(p, index, t_inf)
        zeta = arg["zeta"][index]
        helium = model.helium(p, index)
        part = species(g, t_inf, sigma, zeta, g.BOUNDARY_TEMPERATURE, helium)
        ln_rho = np.log(part.sum(axis=1))
        w_he = part[:, -1] / part.sum(axis=1)
        w_o = part[:, g.OXYGEN] / part.sum(axis=1)
        s_t = (
            np.log(
                species(g, t_inf * (1 + STEP), sigma, zeta, g.BOUNDARY_TEMPERATURE, helium).sum(
                    axis=1
                )
            )
            - ln_rho
        ) / STEP
        s_s = (
            np.log(
                species(g, t_inf, sigma * (1 + STEP), zeta, g.BOUNDARY_TEMPERATURE, helium).sum(
                    axis=1
                )
            )
            - ln_rho
        ) / STEP
        s_0 = (
            np.log(
                species(g, t_inf, sigma, zeta, g.BOUNDARY_TEMPERATURE * (1 + STEP), helium).sum(
                    axis=1
                )
            )
            - ln_rho
        ) / STEP
        y = harmonic3[index]
        f = (arg["f107a"][index] - g.REFERENCE_F107) / g.F107_SCALE
        omega = 2.0 * np.pi * arg["doy"][index] / 365.25
        annual = np.column_stack([y[:, 1] * np.cos(omega), y[:, 1] * np.sin(omega)])
        storm = design[
            :,
            int(np.flatnonzero((model.pairs[:, 0] == 6) & (model.pairs[:, 1] == 0))[0]),
        ][index]
        new = {
            "helium, its level": w_he[:, None],
            "helium, zonal: Y00 Y10 Y20 and the annual Y10": w_he[:, None]
            * np.column_stack([y[:, [0, 1, 4]], annual]),
            "helium, degree 2 and the annual Y10": w_he[:, None]
            * np.column_stack([y[:, :9], annual]),
            "helium, local time alone: Y11 Y21 Y22": w_he[:, None]
            * y[:, [2, 3, 5, 6, 7, 8]],
            "oxygen, degree 2": w_o[:, None] * y[:, :9],
            "T_inf, degree 3 of the mean field (read as degree3)": s_t[:, None]
            * y[:, 9:16],
            "T_inf, flux x degree 2": s_t[:, None] * f[:, None] * y[:, 4:9],
            "T_inf, season x degree 2": s_t[:, None]
            * np.column_stack(
                [np.cos(omega)[:, None] * y[:, 4:9], np.sin(omega)[:, None] * y[:, 4:9]]
            ),
            "T_inf, storm x degree 2": s_t[:, None] * storm[:, None] * y[:, 4:9],
            "sigma by ln(T_inf - T0)": s_s[:, None]
            * np.log((t_inf - g.BOUNDARY_TEMPERATURE) / 600.0)[:, None],
            "sigma and sigma x flux": np.column_stack([s_s, s_s * f]),
            "T0 and T0 x flux": np.column_stack([s_0, s_0 * f]),
        }
        for name, columns in new.items():
            blocks.setdefault(name, []).append(columns)
    stacked = {name: np.concatenate(v) for name, v in blocks.items()}
    stacked["helium zonal and sigma by ln(T_inf - T0)"] = np.column_stack(
        [
            stacked["helium, zonal: Y00 Y10 Y20 and the annual Y10"],
            stacked["sigma by ln(T_inf - T0)"],
        ]
    )
    base = demeaned(residual, sat)
    families = np.unique(family)
    print(f"each satellite's mean removed: MAPE {g.mape(base):.2f}")
    print("| structure | columns | pooled | " + " | ".join(families) + " |")
    for name, columns in stacked.items():
        x = demeaned(columns, sat)
        after = base.copy()
        for f in families:
            k = family == f
            beta, *_ = np.linalg.lstsq(x[~k], base[~k], rcond=None)
            after[k] = base[k] - x[k] @ beta
        cells = [
            f"{g.mape(after[family == f]) - g.mape(base[family == f]):+.2f}"
            for f in families
        ]
        print(
            f"| {name} | {columns.shape[1]} | {g.mape(after) - g.mape(base):+.3f} | "
            + " | ".join(cells)
            + " |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
