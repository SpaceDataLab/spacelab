#!/usr/bin/env python3
"""Ф23.AD's rows that decide nothing: the candidates' parameters, two named storm-out folds, and the composition
validation rows (`docs/sdtm-selection-ledger.md` R10, `docs/verification.md` §10.69).

The rule that decides is `tools/batch-rule.py`'s, on `tools/cluster-intervals.py`'s cells and R5's quantities.
This tool prints what R10 lists as printed, deciding nothing:

    params   each candidate's c_q, d0, d2 and tau_c in each fold, and which sit at a bound
    storms   the storm-out folds of 2003-10-29 and 2024-05-10: MAPE beside R1's on the same rows, and on the
             2024-05-10 fold the mean ln(model/measured) in 30° bands of geographic latitude
    gold     GOLD's column O/N2 (§10.42's pixels) against each field's frozen-2020 fit: bias by phase and
             magnetic latitude, and each pixel's change from its own pre-storm mean
    tianmu   TianMu-1's local O/N2 at 520 km: the quiet level and the changes, by node and latitude
    guvi     GUVI's column O/N2, where its files are on disk

A field's column ratio is `derivations/sdtm_oxygen_two_part.mac` 3's closed form at its `c` and boundary scale:
G1 makes T∞ unnecessary there. GOLD's ratio is that times the geometric column's area factor, read from §10.42's
`pixels.out` as its ratio over its own field's closed form. Nothing here fits: the fields are the harness's saved
folds, and the validation files are read only after the fits exist (rule 8). The corpus rows read stop at a blind
row (2026-05-01 on) or a Swarm row of 2026-03 (`docs/sdtm1-blind-protocol.md` §2, §9 A4).

    uv run --project tools --locked python -I tools/oxygen-rows.py params|storms|gold|tianmu|guvi
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import pathlib
import sys

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
GOLD = ROOT / "data" / "validation" / "gold-on2"
TIANMU = ROOT / "data" / "validation" / "tianmu-ngms"
GUVI = ROOT / "data" / "validation" / "guvi-on2"
FROZEN_END = np.datetime64("2026-05-01T00:00:00")
SWARM_GAP = (np.datetime64("2026-03-01T00:00:00"), np.datetime64("2026-04-01T00:00:00"))
BASELINE = "nitric_flux_wang_k2"
CANDIDATES = ("r1_oxygen_quiet", "r1_oxygen_depletion", "r1_oxygen_two_part")
SPLIT = "frozen-2020"
NAMED_FOLDS = ("storm-2003-10-29T07", "storm-2024-05-10T19")
LATITUDE_BANDS = tuple((lo, lo + 30.0) for lo in np.arange(-90.0, 90.0, 30.0))
TIANMU_KM = 520.0
# §10.42's GOLD pixels were scored by the baseline field of `e06f607`: its boundary scale, exact from
# `sdtm/coefficients.rs`'s literal then (derivations/sdtm_composition.mac).
GOLD_FIELD_SCALE = 49658530381854077 / 10**17
# N2's column at the depth, m^-2 (Strickland et al. 1995's 1e17 cm^-2).
DEPTH_COLUMN = 1.0e21


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


harness = load("evaluate_sdtm", "evaluate-sdtm.py")
fit, g = harness.fit, harness.g


def barometric(species: int) -> float:
    """`b = m g0/k` of a species at the boundary, 1/(K m)."""
    return float(g.MASS[species] * g.BOUNDARY_GRAVITY / g.BOLTZMANN)


B_N2, B_O = barometric(0), barometric(g.OXYGEN)


def column_ratio(c: np.ndarray, log_scale: float) -> np.ndarray:
    """The column O/N2 at the N2 depth in geopotential height: `derivations/sdtm_oxygen_two_part.mac` 3,
    `(bN/bO) (nO0 e^c/nN0) (nN0 e^s T0/(bN N*))^(1 - bO/bN)`, free of T∞ and sigma."""
    n_n2, n_o = g.NUMBER[0], g.NUMBER[g.OXYGEN]
    level = (
        n_n2 * math.exp(log_scale) * g.BOUNDARY_TEMPERATURE / (B_N2 * DEPTH_COLUMN)
    ) ** (1.0 - B_O / B_N2)
    return (B_N2 / B_O) * (n_o / n_n2) * np.exp(c) * level


def local_ratio(c: np.ndarray, t_inf: np.ndarray, sigma, zeta: float) -> np.ndarray:
    """O/N2 at geopotential height `zeta` of the Bates profile, oxygen's `e^c` on the boundary."""
    t = t_inf - (t_inf - g.BOUNDARY_TEMPERATURE) * np.exp(-sigma * zeta)
    integral = (sigma * zeta + np.log(t / g.BOUNDARY_TEMPERATURE)) / (sigma * t_inf)
    return (
        (g.NUMBER[g.OXYGEN] / g.NUMBER[0])
        * np.exp(c)
        * np.exp(-(B_O - B_N2) * integral)
    )


def guard(t: np.ndarray, sat: np.ndarray) -> None:
    """No blind row, no Swarm row of 2026-03."""
    if t.size and t.max() >= FROZEN_END:
        sys.exit("a row from 2026-05-01 on: the blind months are never read here")
    swarm = np.isin(sat, ["SA", "SB", "SC"]) & (t >= SWARM_GAP[0]) & (t < SWARM_GAP[1])
    if swarm.any():
        sys.exit("a Swarm row of 2026-03: protocol §9 A4 scores that month apart")


def saved(field: str, split: str) -> dict[str, np.ndarray]:
    path = harness.OUT / field / f"{split}.npz"
    if not path.exists():
        sys.exit(
            f"no {path}: run tools/evaluate-sdtm.py run --field {field} --only {split}"
        )
    return harness.load_fold(path)


def bounds_of(m) -> tuple[np.ndarray, np.ndarray]:
    """The bounds `CorpusModel.fit` gives the oxygen slots, from the fit module's own constants."""
    pk = m.pack
    lower = np.full(pk.size, -np.inf)
    upper = np.full(pk.size, np.inf)
    if pk.oxygen_quiet:
        lower[pk.i_quiet], upper[pk.i_quiet] = fit.OXYGEN_QUIET_BOUNDS
    if pk.oxygen_depletion:
        o = pk.i_depletion
        lower[o : o + 3], upper[o : o + 3] = fit.OXYGEN_DEPLETION_BOUNDS
    return lower, upper


def point_model(rows: pl.DataFrame, field: str, train_sats: tuple[str, ...]):
    """`field`'s `CorpusModel` on validation points (`t`, `latitude`, `lst`, `altitude`), each the reference
    satellite's: the drivers joined as the corpus's."""
    rows, drivers = fit.corpus_drivers(rows)
    rows = rows.with_columns(rho=pl.lit(1.0), mission=pl.lit("corpus"))
    arg = g.fit_arguments(rows, drivers, harness.FIELDS[field].get("degree", 2))
    arg["wind"], arg["wind_map"] = None, None
    sat = np.full(len(rows), train_sats[0])
    return harness.fold_model(arg, sat, train_sats, harness.FIELDS[field], None)


def field_at(
    rows: pl.DataFrame, field: str, temperature: bool = True
) -> dict[str, np.ndarray | float]:
    """`c` and the boundary's log scale of `field`'s frozen-2020 fit at the points, and with `temperature`
    its `T∞` and `sigma` there; the column ratio needs neither (G1)."""
    fold = saved(field, SPLIT)
    train_sats = tuple(str(s) for s in fold["train_sats"])
    m = point_model(rows, field, train_sats)
    p = fold["parameters"]
    if p.size != m.pack.size:
        sys.exit(f"{field}/{SPLIT}: {p.size} parameters for a form of {m.pack.size}")
    every = np.arange(len(rows))
    c = m.oxygen(p, every)
    out: dict[str, np.ndarray | float] = {
        "c": np.zeros(len(rows)) if c is None else c,
        "s": float(p[m.pack.i_boundary]),
    }
    if temperature:
        out["t_inf"] = m.temperature(p, every, m.design_at(p))[0]
        out["sigma"] = m.shape_rows(p, every)
    return out


def command_params(_args) -> int:
    rows, drivers = fit.load_corpus(harness.STEP, phase=harness.PHASE)
    guard(rows["t"].to_numpy(), rows["sat"].to_numpy())
    arg = g.fit_arguments(rows, drivers, 2)
    arg["wind"], arg["wind_map"] = None, None
    sat = rows["sat"].to_numpy()
    print("candidate | split | c_q | d0 | d2 | tau_c h | at a bound")
    for field in CANDIDATES:
        for split in harness.read_splits():
            if split["kind"] not in ("family", "storm", "frozen"):
                continue
            path = harness.OUT / field / f"{split['name']}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            m = harness.fold_model(
                arg,
                sat,
                tuple(str(s) for s in z["train_sats"]),
                harness.FIELDS[field],
                None,
            )
            p, pk = z["parameters"], m.pack
            lower, upper = bounds_of(m)
            names = []
            if pk.oxygen_quiet:
                names.append(("c_q", pk.i_quiet))
            if pk.oxygen_depletion:
                o = pk.i_depletion
                names += [("d0", o), ("d2", o + 1), ("tau_c", o + 2)]
            cells = {n: "" for n in ("c_q", "d0", "d2", "tau_c")}
            hits = []
            for n, j in names:
                v = p[j]
                cells[n] = f"{np.exp(v):.1f}" if n == "tau_c" else f"{v:+.4f}"
                if np.isclose(v, lower[j], rtol=0.0, atol=1e-6) or np.isclose(
                    v, upper[j], rtol=0.0, atol=1e-6
                ):
                    hits.append(n)
            print(
                f"{field} | {split['name']} | {cells['c_q']} | {cells['d0']} | {cells['d2']} | {cells['tau_c']} | "
                + (", ".join(hits) or "none")
            )
    return 0


def command_storms(_args) -> int:
    rows, _ = fit.load_corpus(harness.STEP, phase=harness.PHASE)
    t, sat = rows["t"].to_numpy(), rows["sat"].to_numpy()
    guard(t, sat)
    latitude = rows["latitude"].to_numpy()
    print(
        "fold | rows | "
        + " | ".join([BASELINE, *CANDIDATES])
        + " | MAPE, %; candidate minus R1, points"
    )
    for split in NAMED_FOLDS:
        folds = {f: saved(f, split) for f in (BASELINE, *CANDIDATES)}
        test = folds[BASELINE]["test"]
        for f, z in folds.items():
            if not np.array_equal(z["test"], test):
                sys.exit(f"{f}/{split}: other rows than R1's")
        mape = {f: g.mape(z["residual"]) for f, z in folds.items()}
        print(
            f"{split} | {test.size} | {mape[BASELINE]:.2f} | "
            + " | ".join(
                f"{mape[f]:.2f} ({mape[f] - mape[BASELINE]:+.2f})" for f in CANDIDATES
            )
        )
    split = NAMED_FOLDS[1]
    folds = {f: saved(f, split) for f in (BASELINE, *CANDIDATES)}
    test = folds[BASELINE]["test"]
    lat = latitude[test]
    print(
        f"\n{split}: mean ln(model/measured) by geographic latitude, rows | "
        + " | ".join([BASELINE, *CANDIDATES])
    )
    for lo, hi in LATITUDE_BANDS:
        a = (lat >= lo) & (lat < hi)
        if not a.any():
            continue
        print(
            f"[{lo:+.0f}, {hi:+.0f}) | {a.sum()} | "
            + " | ".join(
                f"{folds[f]['residual'][a].mean():+.3f}"
                for f in (BASELINE, *CANDIDATES)
            )
        )
    return 0


def gold_table(column: dict[str, np.ndarray], fields: list[str], draws: int) -> None:
    """§10.42's two tables for the GOLD column and each field's, by `tools/column-on2.py`'s phases and bands."""
    on2 = load("column_on2", "column-on2.py")
    maps = load("residual_maps", "residual-maps.py")
    found, _ = on2.storms(g)
    table = pl.DataFrame(column)
    phase, storm = on2.phases(g, found, table["t"].to_numpy())
    table = table.with_columns(phase=phase, storm=storm).filter(pl.col("phase") >= 0)
    col = {c: table[c].to_numpy() for c in table.columns}
    rng = np.random.default_rng(23)
    print(f"{np.unique(col['storm']).size} storms, {len(table)} pixels")
    print("\nbias, 100 (exp(mean ln(model/GOLD)) - 1) %, [95 % storm-resampled]")
    print("phase | magnetic latitude | pixels | " + " | ".join(fields))
    for k, name in enumerate(maps.PHASE_NAMES):
        for low, high in ((0.0, on2.MAX_MLAT), *on2.MLAT_BANDS):
            a = (
                (col["phase"] == k)
                & (np.abs(col["mlat"]) >= low)
                & (np.abs(col["mlat"]) < high)
            )
            if not a.any():
                continue
            cells = []
            for f in fields:
                m, lo, hi = maps.mean_interval(
                    np.log(col[f] / col["on2"]), a, col["storm"], draws, rng
                )
                cells.append(
                    f"{100 * np.expm1(m):+.1f} [{100 * np.expm1(lo):+.1f}, {100 * np.expm1(hi):+.1f}]"
                )
            print(f"{name} | {low:g}-{high:g}° | {a.sum()} | " + " | ".join(cells))
    key = ["storm", "i", "j"]
    names = ["on2", *fields]
    base = (
        table.filter(pl.col("phase") == 0)
        .group_by(key)
        .agg(pl.col(c).mean().name.suffix("_pre") for c in names)
    )
    joined = table.join(base, on=key, how="inner", maintain_order="left").filter(
        pl.col("on2_pre").is_not_nan() & (pl.col("phase") > 0)
    )
    col = {c: joined[c].to_numpy() for c in joined.columns}
    col["peak_ap"] = np.array([found[n]["peak_ap"] for n in col["storm"]])

    def change(a: np.ndarray, label: str) -> None:
        cells = []
        for c in names:
            m, lo, hi = maps.mean_interval(
                np.log(col[c] / col[f"{c}_pre"]), a, col["storm"], draws, rng
            )
            cells.append(
                f"{100 * np.expm1(m):+.1f} [{100 * np.expm1(lo):+.1f}, {100 * np.expm1(hi):+.1f}]"
            )
        print(
            f"{label} | {a.sum()} | {np.unique(col['storm'][a]).size} | "
            + " | ".join(cells)
        )

    print("\nchange from the pixel's own pre-storm mean, %, [95 % storm-resampled]")
    print("phase | magnetic latitude | pixels | storms | GOLD | " + " | ".join(fields))
    for k, name in enumerate(maps.PHASE_NAMES):
        if k == 0:
            continue
        for low, high in ((0.0, on2.MAX_MLAT), *on2.MLAT_BANDS):
            a = (
                (col["phase"] == k)
                & (np.abs(col["mlat"]) >= low)
                & (np.abs(col["mlat"]) < high)
            )
            if a.any():
                change(a, f"{name} | {low:g}-{high:g}°")
    print("\nthe same, main and recovery, by the storm's first-peak ap")
    for p_low, p_high in on2.PEAK_CLASSES:
        for low, high in on2.MLAT_BANDS:
            a = (
                (col["phase"] == 2)
                & (col["peak_ap"] >= p_low)
                & (col["peak_ap"] < p_high)
                & (np.abs(col["mlat"]) >= low)
                & (np.abs(col["mlat"]) < high)
            )
            if a.any():
                label = (
                    f"{p_low:g}-{p_high:g}" if np.isfinite(p_high) else f">= {p_low:g}"
                )
                change(a, f"{label} | {low:g}-{high:g}°")


def command_gold(args) -> int:
    pixels = pl.read_csv(GOLD / "pixels.csv", try_parse_dates=True)
    out = pl.read_csv(
        GOLD / "pixels.out",
        separator=" ",
        has_header=False,
        schema=dict.fromkeys(["t_inf", "sdtm", "sdtm_z", "msis", "msis_z"], pl.Float64),
    )
    if len(out) != len(pixels):
        sys.exit(f"{len(out)} model rows for {len(pixels)} pixels")
    keep = out["sdtm"].is_finite() & out["msis"].is_finite()
    pixels, out = pixels.filter(keep), out.filter(keep)
    # The geometric column's area factor, the old field's: its ratio over its own closed form.
    area = (
        out["sdtm"].to_numpy()
        / column_ratio(np.zeros(1), math.log(GOLD_FIELD_SCALE))[0]
    )
    print(f"area factor of the geometric column: {area.min():.5f} to {area.max():.5f}")
    rows = pl.DataFrame(
        {
            "t": pixels["t"].cast(pl.Datetime("us")),
            "latitude": pixels["lat"],
            "lst": pixels["lst"],
            "altitude": np.full(len(pixels), 200.0e3),
        }
    )
    column = {
        "t": pixels["t"].cast(pl.Datetime("us")).to_numpy(),
        "i": pixels["i"].to_numpy(),
        "j": pixels["j"].to_numpy(),
        "mlat": pixels["mlat"].to_numpy(),
        "on2": pixels["on2"].to_numpy(),
    }
    fields = [BASELINE, *CANDIDATES]
    for f in fields:
        at = field_at(rows, f, temperature=False)
        column[f] = column_ratio(at["c"], at["s"]) * area
        print(
            f"{f}: boundary log scale {at['s']:+.4f}, c from {at['c'].min():+.3f} to {at['c'].max():+.3f}, "
            f"median column O/N2 {np.median(column[f]):.3f}"
        )
    print(f"GOLD median {np.median(column['on2']):.3f}")
    gold_table(column, fields, args.draws)
    return 0


def command_tianmu(_args) -> int:
    tianmu = load("tianmu_on2", "tianmu-on2.py")
    table = pl.read_csv(TIANMU / "samples.csv", try_parse_dates=True)
    rows = pl.DataFrame(
        {
            "t": table["t"].cast(pl.Datetime("us")),
            "latitude": table["lat"],
            "lst": table["lst"],
            "altitude": np.full(len(table), TIANMU_KM * 1e3),
        }
    )
    zeta = float(g.geopotential(np.array([TIANMU_KM * 1e3]))[0])
    columns = {"measured": np.log(table["o"].to_numpy() / table["n2"].to_numpy())}
    fields = [BASELINE, *CANDIDATES]
    for f in fields:
        at = field_at(rows, f)
        columns[f] = np.log(local_ratio(at["c"], at["t_inf"], at["sigma"], zeta))
    table = table.with_columns(
        window=pl.Series(tianmu.window_of(table["t"].to_numpy()), dtype=pl.String),
        band=pl.Series(tianmu.band_of(table["lat"].to_numpy()), dtype=pl.String),
        **columns,
    ).filter((pl.col("window") != "") & (pl.col("band") != ""))
    groups = table.group_by(tianmu.GROUP).agg(
        pl.len(), *(pl.col(c).mean() for c in columns)
    )
    mean = {tuple(r[k] for k in tianmu.GROUP): r for r in groups.iter_rows(named=True)}
    bands = [f"[{lo}, {hi})" for lo, hi in tianmu.BANDS]
    names = ["measured", *fields]
    print(f"quiet O/N2 at {TIANMU_KM:g} km: " + " / ".join(names))
    for node in ("ascending", "descending"):
        for band in bands:
            if (node, band, "quiet") in mean:
                q = mean[(node, band, "quiet")]
                print(
                    f"{node} {band}: "
                    + " / ".join(f"{np.exp(q[c]):.1f}" for c in names)
                )
    print(
        "\nchange of O/N2 from quiet, %: "
        + " | ".join(names)
        + "   (samples quiet/window)"
    )
    for node in ("ascending", "descending"):
        for band in bands:
            for w in ("main", "recovery"):
                if (node, band, w) not in mean or (node, band, "quiet") not in mean:
                    continue
                q, here = mean[(node, band, "quiet")], mean[(node, band, w)]
                print(
                    f"{node} {band} {w}: "
                    + " | ".join(
                        f"{100 * np.expm1(here[c] - q[c]):+.1f}" for c in names
                    )
                    + f"   ({q['len']}/{here['len']})"
                )
    return 0


def command_guvi(_args) -> int:
    files = sorted(GUVI.glob("*.nc")) if GUVI.exists() else []
    if not files:
        print(f"GUVI: no files under {GUVI.relative_to(ROOT)}; the row is not run")
        return 0
    sys.exit(f"GUVI: {len(files)} files, but no reader is written for them yet")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("params", "storms", "gold", "tianmu", "guvi"))
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    return {
        "params": command_params,
        "storms": command_storms,
        "gold": command_gold,
        "tianmu": command_tianmu,
        "guvi": command_guvi,
    }[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
