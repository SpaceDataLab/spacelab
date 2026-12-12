#!/usr/bin/env python3
"""The interval: location or scale (`plans/18` Ф23.AG), by L1-L11 of `docs/verification.md` §10.67.

F76 says the worst family in each regime cell is covered 78-88 % by SDTM-1's 90 % interval. This tool asks
whether that is a location, a satellite's level off the reference a new satellite gets, or a scale, a wider
spread. It reads the family folds of `tools/evaluate-sdtm.py` for SDTM-1 as shipped (R1,
`nitric_flux_wang_k2`) and for the solar-wind field (`solar_wind`), and prints:

* L3: per family and regime cell, the mean `m` and spread `k` of the held-out standardised residual
  `z = r/sigma_c`, sigma_c the six-cell table built without the row's family, with the measured coverage, the
  normal map `C(m, k)` and `C(0, k)` (`derivations/interval_location_scale.mac`);
* L4-L5: the between-satellite share `rho = tau^2/(tau^2 + sigma_w^2)` of `z`'s variance, pooled over the
  cells, eight satellites weighted equally, `tau^2` by the method of moments less the 27-day-block noise of each
  satellite's mean, with its exact chi-square 95 % interval, and the decision against the threshold 1/4;
* L9: the share per cell and with the family as the unit, deciding nothing;
* L10: regime 1, the low-flux active cell: its rows by family and year, and its campaign rows.

L6's location form is `location_form`; `tools/uncertainty-scores.py` scores it as its method `location` beside
`bins6` and `continuous` (L8). The rule was committed before this tool existed. It reads only the frozen
corpus and stops on a row from 2026-05-01 on (`docs/sdtm1-blind-protocol.md`).

    uv run --project tools --locked python -I tools/interval-location-scale.py [--fields nitric_flux_wang_k2]
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import math
import pathlib
import sys

import numpy as np
from scipy import special, stats

HERE = pathlib.Path(__file__).resolve().parent
FIELDS_READ = ("nitric_flux_wang_k2", "solar_wind")
FAMILIES = ("CHAMP", "GOCE", "GRACE", "GRACE-FO", "Swarm")
SATELLITES = ("CH", "GA", "GB", "GC", "GO", "SA", "SB", "SC")
FAMILY_OF = {
    "CH": "CHAMP",
    "GO": "GOCE",
    "GA": "GRACE",
    "GB": "GRACE",
    "GC": "GRACE-FO",
    "SA": "Swarm",
    "SB": "Swarm",
    "SC": "Swarm",
}
# The regime cells of `gen_sdtm_coefficients.regime`, `flux * 2 + storm`: the 81-day flux below 100, 100-150,
# above; the storm state below 15, or at and above it (L10).
CELL_NAMES = (
    "low-flux quiet",
    "low-flux active",
    "moderate-flux quiet",
    "moderate-flux active",
    "high-flux quiet",
    "high-flux active",
)
THRESHOLD = 0.25
"""L5's `rho*`: at 1/4 the 90th-percentile satellite is covered 82.67 % (`interval_location_scale.mac` 6)."""
BLOCK_DAYS = 27
MIN_CELL_ROWS = 100
FROZEN_END = np.datetime64("2026-05-01T00:00:00")
"""The first blind instant (`docs/sdtm1-blind-protocol.md`): no row from it on is read."""


def coverage(m, k, q: float):
    """`C(m, k) = Phi((q - m)/k) - Phi((-q - m)/k)`, each tail through erfc."""
    upper = 0.5 * special.erfc((q - m) / (k * math.sqrt(2.0)))
    lower = 0.5 * special.erfc((q + m) / (k * math.sqrt(2.0)))
    return 1.0 - upper - lower


def mean_variance(z: np.ndarray, block: np.ndarray) -> float:
    """The variance of `z`'s mean with the rows clustered by `block`:
    `(B/(B - 1)) sum_b (S_b - n_b mean)^2 / n^2` (L4). One block cannot measure it."""
    ids = np.unique(block, return_inverse=True)[1]
    b = int(ids.max()) + 1
    if b < 2:
        raise ValueError("one block: the noise of the mean is not measurable")
    total = np.bincount(ids, weights=z, minlength=b)
    count = np.bincount(ids, minlength=b)
    mean = z.mean()
    return float(b / (b - 1) * np.sum((total - count * mean) ** 2) / z.size**2)


@dataclasses.dataclass(frozen=True)
class Share:
    """L4's statistic over `units`, each unit one draw of the levels."""

    units: tuple[str, ...]
    means: np.ndarray
    rows: np.ndarray
    noise: np.ndarray
    blocks: int
    s_b2: float
    sigma_w2: float
    tau2: float
    tau2_lo: float
    tau2_hi: float

    @property
    def j(self) -> int:
        return len(self.units)

    @property
    def v_bar(self) -> float:
        return float(self.noise.mean())

    def rho(self, tau2: float) -> float:
        return tau2 / (tau2 + self.sigma_w2)


def share(
    z: np.ndarray, unit: np.ndarray, block: np.ndarray, min_rows: int = 1
) -> Share:
    """`rho = tau^2/(tau^2 + sigma_w^2)` by the one-way random-effects model `z = mu + u + e`, the units with at
    least `min_rows` rows weighted equally; `tau^2 = max(0, s_b^2 - mean v)`, its 95 % interval from
    `(J - 1) s_b^2/(tau^2 + mean v) ~ chi^2_(J - 1)`. Fewer than three units refuse."""
    names = tuple(u for u in np.unique(unit) if int(np.sum(unit == u)) >= min_rows)
    j = len(names)
    if j < 3:
        raise ValueError(f"{j} units: a variance of the levels needs at least three")
    means, rows, noise = np.empty(j), np.empty(j, dtype=int), np.empty(j)
    within = 0.0
    blocks = 0
    for i, u in enumerate(names):
        here = unit == u
        zu = z[here]
        means[i] = zu.mean()
        rows[i] = zu.size
        noise[i] = mean_variance(zu, block[here])
        blocks += np.unique(block[here]).size
        within += float(np.sum((zu - means[i]) ** 2))
    sigma_w2 = within / (rows.sum() - j)
    s_b2 = float(np.var(means, ddof=1))
    v_bar = float(noise.mean())
    low, high = stats.chi2.ppf([0.025, 0.975], j - 1)
    return Share(
        units=names,
        means=means,
        rows=rows,
        noise=noise,
        blocks=blocks,
        s_b2=s_b2,
        sigma_w2=sigma_w2,
        tau2=max(0.0, s_b2 - v_bar),
        tau2_lo=max(0.0, (j - 1) * s_b2 / high - v_bar),
        tau2_hi=max(0.0, (j - 1) * s_b2 / low - v_bar),
    )


def decide(rho_lo: float, rho_hi: float) -> tuple[str, str]:
    """L5: `(verdict, branch)`. The interval decides, never the point; straddling resolves to scale."""
    if rho_lo > THRESHOLD:
        return "location-led", "location"
    if rho_hi < THRESHOLD:
        return "scale-led", "scale"
    return "undecided, resolved to scale-led", "scale"


@dataclasses.dataclass(frozen=True)
class Location:
    """L6's form in `z` units: centre `mu`, half-width `quantile sqrt(variance)`."""

    mu: float
    tau2: float
    between: float
    variance: float
    nu: float
    quantile: float
    j: int


def location_form(z: np.ndarray, unit: np.ndarray, block: np.ndarray) -> Location:
    """A new satellite's predictive interval from the calibration satellites' `z` (Higgins, Thompson and
    Spiegelhalter 2009): `B = tau^2 + s_b^2/J`, `V = sigma_w^2 + B`, Student's t at 0.95 on
    `nu = (J - 2)(V/B)^2` (`interval_location_scale.mac` 7)."""
    s = share(z, unit, block)
    between = s.tau2 + s.s_b2 / s.j
    variance = s.sigma_w2 + between
    nu = (s.j - 2) * (variance / between) ** 2
    return Location(
        mu=float(s.means.mean()),
        tau2=s.tau2,
        between=between,
        variance=variance,
        nu=nu,
        quantile=float(stats.t.ppf(0.95, nu)),
        j=s.j,
    )


def assert_frozen(t: np.ndarray) -> None:
    """No row of the blind months is read."""
    if t.max() >= FROZEN_END:
        sys.exit("a row from 2026-05-01 on: the blind months are never read here")


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def share_line(label: str, s: Share) -> str:
    return (
        f"{label}: J {s.j}, rows {int(s.rows.sum())}, blocks {s.blocks}; s_b^2 {s.s_b2:.5f}, mean v "
        f"{s.v_bar:.2e}, sigma_w^2 {s.sigma_w2:.4f}; tau^2 {s.tau2:.5f} [{s.tau2_lo:.5f}, {s.tau2_hi:.5f}]; "
        f"rho {s.rho(s.tau2):.4f} [{s.rho(s.tau2_lo):.4f}, {s.rho(s.tau2_hi):.4f}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fields", nargs="+", default=list(FIELDS_READ))
    args = parser.parse_args()
    harness = load("evaluate_sdtm", "evaluate-sdtm.py")
    scores = load("uncertainty_scores", "uncertainty-scores.py")
    fit, g = harness.fit, harness.g
    q = g.NORMAL_90
    rows, drivers = fit.load_corpus(harness.STEP, phase=harness.PHASE)
    t = rows["t"].to_numpy()
    assert_frozen(t)
    arg = g.fit_arguments(rows, drivers, 2)
    per_day = round(86_400.0 / arg["cadence"])
    first = max(int(arg["interval"].min()) - 120 * per_day, 0)
    storm = fit.shipped_storm(arg, first)[arg["interval"]]
    f107a = arg["f107a"]
    cells = g.regime(f107a, storm)
    family = rows["family"].to_numpy()
    sat = rows["sat"].to_numpy()
    if set(np.unique(sat)) != set(SATELLITES):
        sys.exit(f"the corpus holds {sorted(set(sat))}, not the eight of L1")
    for s, f in FAMILY_OF.items():
        if set(family[sat == s]) != {f}:
            sys.exit(f"{s}: not only {f}")
    block = (t - t.min()) // np.timedelta64(1, "D") // BLOCK_DAYS
    year = rows["t"].dt.year().to_numpy()
    campaign = np.isin(sat, scores.CAMPAIGN_SATS) & np.isin(
        rows["month"].to_numpy(), scores.CAMPAIGN_MONTHS
    )
    print(
        f"{len(rows)} rows, {t.min()} to {t.max()}; cells by the shipped storm state; q = {q!r}"
    )

    for field in args.fields:
        held = np.full(len(rows), np.nan)
        for fam in FAMILIES:
            z = np.load(harness.OUT / field / f"family-{fam}.npz")
            if not np.array_equal(z["sat"], sat[z["test"]]):
                sys.exit(
                    f"{field}/{fam}: the fold's satellites are not the load's rows"
                )
            held[z["test"]] = z["residual"]
        if not np.isfinite(held).all():
            sys.exit(f"{field}: the family folds do not cover every row")
        zs = np.empty(len(rows))
        for fam in FAMILIES:
            here, cal = family == fam, family != fam
            table, _ = g.uncertainty(held[cal], f107a[cal], storm[cal])
            zs[here] = held[here] / table[cells[here]]

        print(f"\n=== {field} ===")
        print(
            "\nL3: family | cell | rows | m | k | covered % | C(m, k) % | C(0, k) %, the location removed"
        )
        for fam in FAMILIES:
            for c, name in enumerate(CELL_NAMES):
                keep = (family == fam) & (cells == c)
                if not keep.any():
                    print(f"{fam} | {c} {name} | 0 | — | — | — | — | —")
                    continue
                zz = zs[keep]
                m = float(zz.mean())
                k = float(zz.std(ddof=1)) if zz.size > 1 else math.nan
                print(
                    f"{fam} | {c} {name} | {zz.size} | {m:+.3f} | {k:.3f} | "
                    f"{100 * np.mean(np.abs(zz) <= q):.1f} | {100 * coverage(m, k, q):.1f} | "
                    f"{100 * coverage(0.0, k, q):.1f}"
                )

        pooled = share(zs, sat, block)
        verdict, _ = decide(pooled.rho(pooled.tau2_lo), pooled.rho(pooled.tau2_hi))
        print("\nL4: the satellites' mean z (rows, the noise sd of the mean):")
        for u, mean, n, v in zip(
            pooled.units, pooled.means, pooled.rows, pooled.noise, strict=True
        ):
            print(f"  {u} ({FAMILY_OF[u]}): {mean:+.4f} ({n}, {math.sqrt(v):.4f})")
        print(share_line("L4 pooled over the cells, satellites", pooled))
        print(f"L5: threshold {THRESHOLD}; {field}: {verdict}")

        print("\nL9, deciding nothing:")
        for c, name in enumerate(CELL_NAMES):
            keep = cells == c
            try:
                s = share(zs[keep], sat[keep], block[keep], MIN_CELL_ROWS)
            except ValueError as err:
                print(f"cell {c} {name}: — ({err})")
                continue
            print(share_line(f"cell {c} {name}", s))
        print(share_line("families as the unit", share(zs, family, block)))

        if field != args.fields[0]:
            continue
        print(f"\nL10: regime 1, the {CELL_NAMES[1]} cell: rows by family and year")
        one = cells == 1
        for fam in FAMILIES:
            keep = one & (family == fam)
            years, counts = np.unique(year[keep], return_counts=True)
            text = ", ".join(f"{y} {n}" for y, n in zip(years, counts, strict=True))
            print(f"  {fam}: {int(keep.sum())} ({text})")
        days = np.unique(t[one & campaign].astype("datetime64[D]"))
        print(
            f"  campaign rows: {int((one & campaign).sum())} on {', '.join(str(d) for d in days)}; "
            f"median storm state {np.median(storm[one]):.1f}, median F10.7a {np.median(f107a[one]):.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
