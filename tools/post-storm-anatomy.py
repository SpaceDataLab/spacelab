#!/usr/bin/env python3
"""The anatomy of the post-storm drop: the height-ratio test on every storm seen at two heights (`plans/18` Ф23.AC).

Two satellites at two heights that see one change of the exospheric temperature see log changes in the ratio
SDTM-1's profile gives (`derivations/post_storm_height_ratio.mac`). This tool applies the criterion of
`docs/verification.md` §10.66, C1–C13, written and committed before any storm was read (ledger row R8):

* every storm of §10.14's protocol, the post-storm phase P4 against the pre-storm phase P1, in orbit means, for
  CHAMP with GRACE A (or B) and for Swarm A (or C) with Swarm B; the measured ratio `R = Δ_up/Δ_low` with its
  Fieller interval against the band of a pure temperature change over the storm's own temperature bracket; and the
  share of thermal drops with its Clopper–Pearson interval, per pairing and pooled;
* the two named cases of §10.34, Halloween 2003 and May 2024: F127's ratios reproduced, then the residual of the
  measured change against one additive temperature change, by centred-dipole magnetic latitude and magnetic local
  time (§10.40's coordinates).

It reads only the frozen corpus and stops on a blind row (from 2026-05-01) or a Swarm row of 2026-03 (blind
protocol §9 A4). It writes nothing.

    uv run --project tools --locked python -I tools/post-storm-anatomy.py
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.util
import math
import pathlib
import re
import sys

import numpy as np
import polars as pl
from scipy import optimize, stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fit = load("fit_sdtm_corpus", "fit-sdtm-corpus.py")
maps = load("residual_maps", "residual-maps.py")
g = fit.g

COEFFICIENTS = (
    HERE.parent / "crates" / "spacelab-propagation" / "src" / "sdtm" / "coefficients.rs"
)
FROZEN_END = dt.datetime(2026, 5, 1)
"""The first blind instant (`docs/sdtm1-blind-protocol.md`): no row from it on is read."""
SWARM_GAP = (dt.datetime(2026, 3, 1), dt.datetime(2026, 4, 1))
"""Swarm's month that the frozen corpus lacks (protocol §9 A4): scored apart if it ever appears, never here."""
SEARCH_FROM = dt.date(2000, 1, 1)
"""Storms are found on the `ap` series from here, before the corpus's first month (2000-07)."""
PAIRINGS = {
    "CHAMP-GRACE": (("CH",), ("GA", "GB")),
    "Swarm": (("SA", "SC"), ("SB",)),
}
"""C3: the lower and the upper satellites, each in order of preference."""
SATELLITES = ("CH", "GA", "GB", "SA", "SB", "SC")
ORBIT_H = 1.5
MIN_BINS = 4
MIN_SEPARATION = 20_000.0
"""C4: m between the two satellites' mean altitudes."""
T_TOP = 5000.0
MARGIN = 100.0
"""C6: K added to each side of the inverted temperatures."""
DECISIVE = 3.0
"""C8: |Δ_low| in units of its standard error."""
Z95 = 1.959963984540054
INFORMATIVE = 0.5
"""C11: the widest Fieller interval of the secondary, informative subset."""
NAMED = (
    (0, "CH", ("CH", "GA", "GB"), {("GA", "CH"): 1.22, ("GB", "CH"): 1.25}),
    (2, "SA", ("SA", "SC", "SB"), {("SB", "SA"): 0.42, ("SB", "SC"): 0.47}),
)
"""C12: `fit.CASES` index, the anchor, the satellites, and F127's ratios (upper, lower) that must reproduce."""
MLAT_BANDS = (
    (-90.0, -60.0),
    (-60.0, -40.0),
    (-40.0, 40.0),
    (40.0, 60.0),
    (60.0, 90.01),
)
PASS_GAP = np.timedelta64(30, "m")
MAP_SPREAD = 0.10
"""C13: ln-density difference between two bins of one satellite that, with disjoint intervals, makes a case regional."""


@dataclasses.dataclass(frozen=True)
class Shipped:
    """What the inversion reads from `coefficients.rs` (R1): the profile's shape, the boundary scale, the
    satellites' log scales against GRACE-FO C."""

    sigma: float
    boundary: float
    scale: dict[str, float]


def shipped(path: pathlib.Path = COEFFICIENTS) -> Shipped:
    text = path.read_text(encoding="utf-8")
    number = r"([-+0-9.eE]+)"
    head = re.search(
        r"pub const FIELD: Thermosphere<HARMONICS> = Thermosphere::from_fitted\(\s*COEFFICIENTS,\s*"
        + number
        + r",\s*"
        + number
        + ",",
        text,
    )
    block = re.search(r"pub const SATELLITE_SCALE[^=]*= \[(.*?)\];", text, re.S)
    if head is None or block is None:
        sys.exit(
            f"{path.name}: the field or the satellite scales are not where they were"
        )
    code = {name: sat for sat, name in fit.NAME.items()}
    scale = {
        code[name]: float(value)
        for name, value in re.findall(r'\("([^"]+)", ' + number + r"\)", block.group(1))
    }
    return Shipped(float(head.group(1)), float(head.group(2)), scale)


def log_profile(t_inf: float | np.ndarray, zeta: float | np.ndarray, sigma: float):
    """`(L, dL/dT∞)` of the shipped profile, `L = ln Σ m n f` without the level: `g.profile`'s closed forms."""
    t = np.atleast_1d(np.asarray(t_inf, dtype=float))
    z = np.broadcast_to(np.atleast_1d(np.asarray(zeta, dtype=float)), t.shape)
    return g.profile(t, sigma, np.ascontiguousarray(z))


def invert(log_rho: float, zeta: float, sigma: float) -> float:
    """C6: the T∞ at which the profile's `L` at `zeta` is `log_rho` (the level already removed); `nan` when the
    root is not in `(T₀ + 1, T_TOP)`."""
    lo, hi = g.BOUNDARY_TEMPERATURE + 1.0, T_TOP

    def f(t: float) -> float:
        return float(log_profile(t, zeta, sigma)[0][0]) - log_rho

    a, b = f(lo), f(hi)
    if not (np.isfinite(a) and np.isfinite(b)) or a * b > 0.0:
        return float("nan")
    return float(optimize.brentq(f, lo, hi, xtol=1e-9, rtol=1e-14))


@dataclasses.dataclass
class Phase:
    """One satellite in one phase: each kept orbit bin's log mean density and mean altitude (m)."""

    log_rho: np.ndarray
    altitude: np.ndarray
    samples: int
    mean_altitude: float


def phase_bins(
    hours: np.ndarray, rho: np.ndarray, altitude: np.ndarray, start: float, end: float
) -> Phase | None:
    """C4: 90 min bins counted from `t0` inside `[start, end)`, the partial ones (below half the median
    count) dropped, as `g.orbit_bins`; `None` below `MIN_BINS` kept."""
    inside = (hours >= start) & (hours < end)
    if not inside.any():
        return None
    key = np.floor(hours[inside] / ORBIT_H).astype(int)
    keys, counts = np.unique(key, return_counts=True)
    keep = keys[counts >= np.median(counts) / 2.0]
    if keep.size < MIN_BINS:
        return None
    r, a = rho[inside], altitude[inside]
    kept = np.isin(key, keep)
    return Phase(
        np.log([r[key == k].mean() for k in keep]),
        np.array([a[key == k].mean() for k in keep]),
        int(kept.sum()),
        float(a[kept].mean()),
    )


@dataclasses.dataclass
class Side:
    sat: str
    p1: Phase
    p4: Phase

    @property
    def mean_altitude(self) -> float:
        n1, n4 = self.p1.samples, self.p4.samples
        return (n1 * self.p1.mean_altitude + n4 * self.p4.mean_altitude) / (n1 + n4)


def temperatures(side: Side, ship: Shipped) -> tuple[np.ndarray, np.ndarray]:
    """C6: each kept bin's T∞, P1's and P4's."""
    level = math.log(ship.boundary) + ship.scale.get(side.sat, 0.0)
    return tuple(
        np.array(
            [
                invert(y - level, float(g.geopotential(np.array([z]))[0]), ship.sigma)
                for y, z in zip(p.log_rho, p.altitude, strict=True)
            ]
        )
        for p in (side.p1, side.p4)
    )


def change(side: Side, t_star: float, sigma: float) -> tuple[float, float]:
    """C5: P4's mean bin log minus P1's, less the profile's own change between the phases' mean heights at
    `t_star`; and its standard error."""
    zeta = g.geopotential(np.array([side.p1.mean_altitude, side.p4.mean_altitude]))
    shift = log_profile(np.array([t_star, t_star]), zeta, sigma)[0]
    delta = side.p4.log_rho.mean() - side.p1.log_rho.mean() - (shift[1] - shift[0])
    se = math.sqrt(
        side.p4.log_rho.var(ddof=1) / side.p4.log_rho.size
        + side.p1.log_rho.var(ddof=1) / side.p1.log_rho.size
    )
    return float(delta), se


def band(
    altitude_low: float, altitude_up: float, t_lo: float, t_hi: float, sigma: float
) -> tuple[float, float] | None:
    """C7: `[min r − δ, max r + δ]` over the whole kelvins of `[t_lo, t_hi]`; `None` where `∂L/∂T∞ ≤ 0` at the
    lower height."""
    grid = np.arange(math.ceil(t_lo), math.floor(t_hi) + 1, dtype=float)
    zeta = g.geopotential(np.array([altitude_low, altitude_up]))
    low = log_profile(grid, zeta[0], sigma)[1]
    up = log_profile(grid, zeta[1], sigma)[1]
    if (low <= 0.0).any():
        return None
    r = up / low
    step = float(np.abs(np.diff(r)).max()) if r.size > 1 else 0.0
    return float(r.min()) - step, float(r.max()) + step


def fieller(
    up: float, se_up: float, low: float, se_low: float, z: float = Z95
) -> tuple[float, float]:
    """C9: `{R : (up − R low)² ≤ z² (se_up² + R² se_low²)}`, bounded when `low² > z² se_low²`."""
    a = low * low - z * z * se_low * se_low
    if a <= 0.0:
        raise ValueError(
            "the lower change is not resolved: the Fieller set is unbounded"
        )
    b = -2.0 * up * low
    c = up * up - z * z * se_up * se_up
    root = math.sqrt(b * b - 4.0 * a * c)
    return (-b - root) / (2.0 * a), (-b + root) / (2.0 * a)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """C11: the exact two-sided interval of a binomial share."""
    tail = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - tail, k + 1, n - k))
    return lo, hi


def judge(low: Side, up: Side, ship: Shipped) -> dict:
    """C4–C10 for one storm and one pair of satellites; a `refused` key names a refusal."""
    out: dict = {
        "low": low.sat,
        "up": up.sat,
        "alt_low": low.mean_altitude,
        "alt_up": up.mean_altitude,
    }
    if up.mean_altitude - low.mean_altitude < MIN_SEPARATION:
        out["refused"] = "heights closer than 20 km"
        return out
    t_low, t_up = temperatures(low, ship), temperatures(up, ship)
    every = np.concatenate([*t_low, *t_up])
    if not np.isfinite(every).all():
        out["refused"] = "a bin's temperature outside the profile's range"
        return out
    t_lo = max(g.BOUNDARY_TEMPERATURE + 20.0, float(every.min()) - MARGIN)
    t_hi = float(every.max()) + MARGIN
    d_low, se_low = change(low, float(np.median(t_low[0])), ship.sigma)
    d_up, se_up = change(up, float(np.median(t_up[0])), ship.sigma)
    b = band(low.mean_altitude, up.mean_altitude, t_lo, t_hi, ship.sigma)
    out.update(d_low=d_low, se_low=se_low, d_up=d_up, se_up=se_up, t_lo=t_lo, t_hi=t_hi)
    if b is None:
        out["refused"] = "d ln rho/d T_inf <= 0 at the lower height"
        return out
    out["band"] = b
    if abs(d_low) < DECISIVE * se_low:
        out["class"] = "undecided"
        return out
    out["class"] = "drop" if d_low < 0.0 else "rise"
    lo, hi = fieller(d_up, se_up, d_low, se_low)
    out.update(ratio=d_up / d_low, interval=(lo, hi), thermal=lo <= b[1] and hi >= b[0])
    return out


def side(frame: dict[str, tuple], sat: str, t0: np.datetime64, windows) -> Side | None:
    t, rho, altitude = frame[sat]
    hours = (t - t0) / np.timedelta64(1, "h")
    p1 = phase_bins(hours, rho, altitude, *windows[0])
    p4 = phase_bins(hours, rho, altitude, *windows[3])
    return None if p1 is None or p4 is None else Side(sat, p1, p4)


def guard(rows: pl.DataFrame) -> None:
    """C2: no blind row, no Swarm row of 2026-03."""
    if rows.is_empty():
        return
    if rows["t"].max() >= FROZEN_END:
        sys.exit("a row from 2026-05-01 on: the blind months are never read here")
    swarm = rows.filter(
        pl.col("sat").is_in(["SA", "SB", "SC"])
        & (pl.col("t") >= SWARM_GAP[0])
        & (pl.col("t") < SWARM_GAP[1])
    )
    if not swarm.is_empty():
        sys.exit("a Swarm row of 2026-03: protocol §9 A4 scores that month apart")


def candidate_storms() -> list[dict]:
    """C1: every storm of §10.14's protocol whose post-storm phase ends by 2026-04-30 24:00."""
    flux = g.load_flux("F10.7_OBS_LAST81")
    ap = g.ap_series(flux)
    epoch = dt.datetime.combine(flux["DATE"][0], dt.time())
    start = (SEARCH_FROM - epoch.date()).days * 8
    found = g.storm_onsets(ap[start:], epoch + dt.timedelta(days=start // 8))
    return [
        s
        for s in found
        if s["t0"] + dt.timedelta(hours=s["phase3_end"] + 12.0) <= FROZEN_END
    ]


def fmt_interval(x: tuple[float, float]) -> str:
    return f"[{x[0]:+.2f}, {x[1]:+.2f}]"


def storm_table(storms: list[dict], frame: dict, ship: Shipped) -> dict[str, list]:
    """C1–C10 on every storm and pairing; the twin's verdict printed beside, counted nowhere."""
    results: dict[str, list] = {name: [] for name in PAIRINGS}
    refused: dict[str, list] = {name: [] for name in PAIRINGS}
    print(
        "t0                peak ap type pair   alt km      Δ_low ± SE       Δ_up ± SE        "
        "R  [R−, R+]          band            T∞ bracket K  class      verdict      twin"
    )
    for storm in storms:
        t0 = np.datetime64(storm["t0"])
        windows = g.storm_windows(storm)
        for name, (lowers, uppers) in PAIRINGS.items():
            sides = {
                s: side(frame, s, t0, windows) for s in (*lowers, *uppers) if s in frame
            }
            low = next((sides[s] for s in lowers if sides.get(s)), None)
            up = next((sides[s] for s in uppers if sides.get(s)), None)
            if low is None or up is None:
                continue
            twin = None
            if name == "CHAMP-GRACE":
                other = next(
                    (sides[s] for s in uppers if s != up.sat and sides.get(s)), None
                )
                twin = None if other is None else (low, other)
            else:
                other = next(
                    (sides[s] for s in lowers if s != low.sat and sides.get(s)), None
                )
                twin = None if other is None else (other, up)
            res = judge(low, up, ship)
            res.update(
                t0=storm["t0"], peak_ap=storm["peak_ap"], mp=storm["multiple_peak"]
            )
            if "refused" in res:
                refused[name].append(res)
                print(
                    f"{storm['t0']:%Y-%m-%d %H:%M}  {storm['peak_ap']:5.0f}  "
                    f"{'MP' if storm['multiple_peak'] else 'SP'}  {low.sat}/{up.sat}  refused: {res['refused']}"
                )
                continue
            results[name].append(res)
            twin_text = "-"
            if twin is not None:
                tw = judge(*twin, ship)
                twin_text = f"{tw['low']}/{tw['up']} " + (
                    tw.get("refused")
                    or (
                        tw["class"]
                        if "thermal" not in tw
                        else f"{tw['ratio']:+.2f} {'thermal' if tw['thermal'] else 'not thermal'}"
                    )
                )
            decided = "thermal" in res
            print(
                f"{storm['t0']:%Y-%m-%d %H:%M}  {storm['peak_ap']:5.0f}  "
                f"{'MP' if storm['multiple_peak'] else 'SP'}  {low.sat}/{up.sat}  "
                f"{res['alt_low'] / 1e3:5.1f}/{res['alt_up'] / 1e3:5.1f}  "
                f"{res['d_low']:+.3f} ± {res['se_low']:.3f}  {res['d_up']:+.3f} ± {res['se_up']:.3f}  "
                + (
                    f"{res['ratio']:+6.2f} {fmt_interval(res['interval'])}"
                    if decided
                    else f"{'-':>6} {'-':>16}"
                )
                + f"  [{res['band'][0]:.3f}, {res['band'][1]:.3f}]  {res['t_lo']:5.0f}–{res['t_hi']:5.0f}  "
                f"{res['class']:<9}  "
                + (
                    ("thermal" if res["thermal"] else "not thermal").ljust(11)
                    if decided
                    else f"{'-':<11}"
                )
                + f"  {twin_text}"
            )
    for name, items in refused.items():
        if items:
            print(f"{name}: {len(items)} refused")
    return results


def share_lines(results: dict[str, list]) -> None:
    """C11."""
    print(
        "\nshare thermal (k of n, Clopper–Pearson exact 95 %); a storm counts once per pairing"
    )
    groups = {**results, "pooled": [r for items in results.values() for r in items]}
    for name, items in groups.items():
        seen = len(items)
        undecided = sum(r["class"] == "undecided" for r in items)
        print(f"{name}: {seen} storms seen at two heights, {undecided} undecided")
        subsets = (
            ("decisive drops (primary)", [r for r in items if r["class"] == "drop"]),
            ("decisive rises", [r for r in items if r["class"] == "rise"]),
            ("all decisive changes", [r for r in items if r["class"] != "undecided"]),
            (
                f"drops with [R−, R+] at most {INFORMATIVE} wide",
                [
                    r
                    for r in items
                    if r["class"] == "drop"
                    and r["interval"][1] - r["interval"][0] <= INFORMATIVE
                ],
            ),
        )
        for label, subset in subsets:
            n = len(subset)
            k = sum(r["thermal"] for r in subset)
            if n == 0:
                print(f"  {label}: none")
                continue
            lo, hi = clopper_pearson(k, n)
            print(f"  {label}: {k} of {n}, {k / n:.3f} [{lo:.3f}, {hi:.3f}]")


def passes(t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mean of `values` over each run of samples with no gap above 30 min."""
    if t.size == 0:
        return np.empty(0)
    run = np.concatenate([[0], np.cumsum(np.diff(t) > PASS_GAP)])
    return np.array([values[run == k].mean() for k in range(run[-1] + 1)])


def magnetic_coordinates(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """§10.40's centred-dipole magnetic latitude (deg) and magnetic local time (h), as `residual-maps.py`."""
    doy = rows["t"].dt.ordinal_day().to_numpy()
    year = rows["t"].dt.year().to_numpy() + (doy - 0.5) / 365.25
    lat = np.radians(rows["latitude"].to_numpy())
    lon = np.radians(rows["longitude"].to_numpy())
    axis = maps.dipole_axis(year)
    mlat = np.degrees(maps.magnetic(axis, lat, lon)[0])
    mlt = maps.magnetic_local_time(
        axis, lat, lon, rows["lst"].to_numpy(), maps.declination(doy)
    )
    return mlat, mlt


def residual(
    t_ref: float, z_ref: float, z_win: float, d_t: float, measured: float, sigma: float
) -> float:
    """C12: the measured log change less one additive temperature change's, `L(ζ_w, T + δT) − L(ζ_r, T)`."""
    zeta = g.geopotential(np.array([z_ref, z_win]))
    pred = log_profile(np.array([t_ref, t_ref + d_t]), zeta, sigma)[0]
    return measured - float(pred[1] - pred[0])


def reference_temperature(
    rho: np.ndarray, altitude: np.ndarray, sat: str, ship: Shipped
) -> float:
    level = math.log(ship.boundary) + ship.scale.get(sat, 0.0)
    zeta = float(g.geopotential(np.array([altitude.mean()]))[0])
    return invert(math.log(rho.mean()) - level, zeta, ship.sigma)


def named_case(
    rows: pl.DataFrame, index: int, anchor: str, sats, expected, ship: Shipped
) -> dict:
    """C12 and C13 for one named case."""
    case = fit.CASES[index]
    t = rows["t"].to_numpy()
    sat_of = rows["sat"].to_numpy()
    rho = rows["rho"].to_numpy()
    altitude = rows["altitude"].to_numpy()
    reference = (t >= np.datetime64(case.reference[0])) & (
        t < np.datetime64(case.reference[1])
    )
    window = (t >= np.datetime64(case.window[0])) & (t < np.datetime64(case.window[1]))
    print(f"\n== {case.name} ==")

    # (a) F127's numbers by §10.34's reduction.
    density = pl.DataFrame({"t": rows["t"], "sat": rows["sat"], "measured": rho})
    lat, lst = rows["latitude"].to_numpy(), rows["lst"].to_numpy()
    drop = {}
    for sat in sats:
        here = sat_of == sat
        if case.regions is not None:
            region = case.regions[sat]
            here &= (
                (lat > region.latitude) & (lst > region.lst[0]) & (lst < region.lst[1])
            )
        drop[sat] = fit.case_change(density, here & reference, here & window, case)[0][
            "measured"
        ]
    print(
        "§10.34's reduction: "
        + ", ".join(f"{s} {100 * v:+.1f} %" for s, v in drop.items())
    )
    for (u, lo), want in expected.items():
        got = math.log1p(drop[u]) / math.log1p(drop[lo])
        print(f"  F127's ratio ln(1 + {u})/ln(1 + {lo}) = {got:.4f} (F127: {want})")
        if round(got, 2) != want:
            sys.exit(
                f"F127's ratio {u}/{lo} does not reproduce: {got:.4f} against {want}"
            )

    # (b) the map, every orbit.
    mlat, mlt = magnetic_coordinates(rows)
    log_rho = np.log(rho)
    whole = {}
    for sat in sats:
        here = sat_of == sat
        r_, w_ = here & reference, here & window
        whole[sat] = (
            reference_temperature(rho[r_], altitude[r_], sat, ship),
            float(altitude[r_].mean()),
            float(altitude[w_].mean()),
            float(log_rho[w_].mean() - log_rho[r_].mean()),
            r_,
            w_,
        )
    t_a, zr_a, zw_a, d_a, _, _ = whole[anchor]
    d_t = optimize.brentq(
        lambda x: residual(t_a, zr_a, zw_a, x, d_a, ship.sigma),
        g.BOUNDARY_TEMPERATURE + 1.0 - t_a,
        T_TOP - t_a,
    )
    print(
        f"one additive temperature change on {anchor}'s whole-window change {d_a:+.4f}: "
        f"δT = {d_t:+.1f} K from {t_a:.0f} K"
    )
    out = {"d_t": d_t, "whole": {}, "bins": []}
    for sat in sats:
        t_r, z_r, z_w, d, r_, w_ = whole[sat]
        u = residual(t_r, z_r, z_w, d_t, d, ship.sigma)
        # The whole orbit is one pass, so its standard error is C5's, over 90 min orbit bins from each span's start.
        br, bw = (
            phase_bins(
                (t[m] - np.datetime64(s0)) / np.timedelta64(1, "h"),
                rho[m],
                altitude[m],
                0.0,
                1e9,
            )
            for m, s0 in ((r_, case.reference[0]), (w_, case.window[0]))
        )
        se = math.sqrt(
            bw.log_rho.var(ddof=1) / bw.log_rho.size
            + br.log_rho.var(ddof=1) / br.log_rho.size
        )
        out["whole"][sat] = (u, se)
        verdict = "within" if abs(u) <= Z95 * se else "outside"
        print(
            f"  {sat}: {z_r / 1e3:.1f}/{z_w / 1e3:.1f} km, T {t_r:.0f} K, measured {d:+.4f}, "
            f"residual u = {u:+.4f} ± {Z95 * se:.4f} (95 %, {br.log_rho.size}/{bw.log_rho.size} orbits): "
            f"0 {verdict} its interval"
        )
    sectors = maps.MLT_SECTORS
    print(
        "residual u by magnetic latitude (rows) and local time (columns): u ± 1.96 SE (passes ref/window)"
    )
    for sat in sats:
        *_, r_all, w_all = whole[sat]
        print(f"  {sat} | " + " | ".join(name for name, _, _ in sectors))
        for lo, hi in MLAT_BANDS:
            cells = []
            for name, a, b in sectors:
                in_sector = (mlt >= a) & (mlt < b) if a < b else (mlt >= a) | (mlt < b)
                cell = (mlat >= lo) & (mlat < hi) & in_sector
                r_, w_ = r_all & cell, w_all & cell
                pr, pw = passes(t[r_], log_rho[r_]), passes(t[w_], log_rho[w_])
                if pr.size < 2 or pw.size < 2:
                    cells.append("—")
                    continue
                t_b = reference_temperature(rho[r_], altitude[r_], sat, ship)
                if not np.isfinite(t_b):
                    cells.append("refused")
                    continue
                u = residual(
                    t_b,
                    float(altitude[r_].mean()),
                    float(altitude[w_].mean()),
                    d_t,
                    float(log_rho[w_].mean() - log_rho[r_].mean()),
                    ship.sigma,
                )
                se = math.sqrt(pw.var(ddof=1) / pw.size + pr.var(ddof=1) / pr.size)
                out["bins"].append((sat, (lo, min(hi, 90.0)), name, u, se))
                cells.append(f"{u:+.3f} ± {Z95 * se:.3f} ({pr.size}/{pw.size})")
            print(f"    [{lo:g}, {min(hi, 90.0):g}) | " + " | ".join(cells))
    out["reading"] = reading(out["bins"])
    print(f"reading (C13): {out['reading']}")
    return out


def reading(bins: list[tuple]) -> str:
    """C13: regional when two bins of one satellite differ by more than `MAP_SPREAD` with disjoint intervals."""
    regional = False
    for sat in {b[0] for b in bins}:
        mine = [b for b in bins if b[0] == sat]
        for i, a in enumerate(mine):
            for b in mine[i + 1 :]:
                apart = abs(a[3] - b[3]) > MAP_SPREAD
                disjoint = (a[3] + Z95 * a[4] < b[3] - Z95 * b[4]) or (
                    b[3] + Z95 * b[4] < a[3] - Z95 * a[4]
                )
                regional |= apart and disjoint
    if not bins:
        return "no bin"
    worst = min(bins, key=lambda b: b[3])
    lowest = f"most negative bin {worst[0]} MLat [{worst[1][0]:g}, {worst[1][1]:g}) {worst[2]}: {worst[3]:+.3f}"
    return ("regional; " if regional else "uniform; ") + lowest


def main() -> int:
    ship = shipped()
    storms = candidate_storms()
    windows: list[tuple[dt.datetime, dt.datetime]] = []
    for s in storms:
        for a, b in (g.storm_windows(s)[0], g.storm_windows(s)[3]):
            windows.append(
                (s["t0"] + dt.timedelta(hours=a), s["t0"] + dt.timedelta(hours=b))
            )
    for index, *_ in NAMED:
        case = fit.CASES[index]
        windows += [case.reference, case.window]
    rows, _ = fit.load_corpus(1, windows=windows, satellites=SATELLITES)
    guard(rows)
    print(
        f"{len(storms)} storms of §10.14's protocol from {SEARCH_FROM} with P4 ending by 2026-04-30; "
        f"{len(rows)} rows at 120 s; R1 sigma {ship.sigma:.6e} /m, boundary scale {ship.boundary:.6f}"
    )
    frame = {}
    for sat in SATELLITES:
        part = rows.filter(pl.col("sat") == sat).sort("t")
        frame[sat] = (
            part["t"].to_numpy(),
            part["rho"].to_numpy(),
            part["altitude"].to_numpy(),
        )
    print(
        "Δ: P4 against P1, ln of orbit-mean density at a fixed height; R = Δ_up/Δ_low, Fieller 95 %; "
        "band: a pure T∞ change over the bracket"
    )
    results = storm_table(storms, frame, ship)
    share_lines(results)
    for index, anchor, sats, expected in NAMED:
        case = fit.CASES[index]
        span = rows.filter(
            pl.col("sat").is_in(list(sats))
            & (
                ((pl.col("t") >= case.reference[0]) & (pl.col("t") < case.reference[1]))
                | ((pl.col("t") >= case.window[0]) & (pl.col("t") < case.window[1]))
            )
        ).sort("sat", "t")
        named_case(span, index, anchor, sats, expected, ship)
    return 0


if __name__ == "__main__":
    sys.exit(main())
