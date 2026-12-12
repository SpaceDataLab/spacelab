#!/usr/bin/env python3
"""`post-storm-anatomy.py` against Maxima's printed values, closed forms, and planted defects (rule 16).

The pinned values are `derivations/post_storm_height_ratio.mac`'s at R1's sigma, which PARI recomputes by
quadrature of 1/T at 60 digits (`derivations/post_storm_height_ratio.gp`). The planted defects: a storm whose two
satellites' densities are swapped between the heights is not thermal; a depletion confined to one bin reads as
regional; a blind row or a Swarm row of 2026-03 stops the tool.

uv run --project tools --locked python -I tools/test_post_storm_anatomy.py
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import math
import pathlib
import sys

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "post_storm_anatomy", HERE / "post-storm-anatomy.py"
)
assert spec is not None and spec.loader is not None
tool = importlib.util.module_from_spec(spec)
sys.modules["post_storm_anatomy"] = tool
spec.loader.exec_module(tool)
g = tool.g

SHIP = tool.shipped()
SIGMA = SHIP.sigma
# derivations/post_storm_height_ratio.mac, 40-digit bfloat, R1's sigma.
R_1000_CHAMP_GRACE = 1.251713501586483233050657142155439980247
R_700_SWARM = 1.015258213680155265789782857666606185442
FINITE_1000_900 = 1.257271721617262178506329336229799100322
L_450_1000 = -27.12188506201398961575875163268658205096
# The same file's band over 800-1300 K at 400.9/490.5 km: least at 1300 K, greatest at 870 K.
BAND_CHAMP_GRACE = (1.2201062899800503, 1.262090258447582)


def test_the_shipped_constants_are_r1s() -> None:
    assert SIGMA == 3.3370562963336444e-05
    assert SHIP.boundary == 0.49658530379170274
    assert set(SHIP.scale) == {"SA", "SB", "SC", "GA", "GB", "CH", "GO"}
    assert SHIP.scale["GA"] == 0.07195310992713515


def test_the_profile_against_maxima() -> None:
    assert (
        abs(
            tool.log_profile(1000.0, g.geopotential(np.array([450e3]))[0], SIGMA)[0][0]
            - L_450_1000
        )
        < 1e-12
    )
    for t, low, up, want in (
        (1000.0, 400.9e3, 490.5e3, R_1000_CHAMP_GRACE),
        (700.0, 482.5e3, 518.1e3, R_700_SWARM),
    ):
        b = tool.band(low, up, t, t, SIGMA)
        assert b is not None and b[0] == b[1]
        assert abs(b[0] / want - 1.0) < 1e-12, (b, want)
    zeta = g.geopotential(np.array([400.9e3, 490.5e3]))
    lo = tool.log_profile(np.array([1000.0, 900.0]), zeta[0], SIGMA)[0]
    hi = tool.log_profile(np.array([1000.0, 900.0]), zeta[1], SIGMA)[0]
    assert abs((hi[1] - hi[0]) / (lo[1] - lo[0]) / FINITE_1000_900 - 1.0) < 1e-11


def test_the_band_holds_maximas_extremes_and_errs_wide() -> None:
    lo, hi = tool.band(400.9e3, 490.5e3, 800.0, 1300.0, SIGMA)
    assert lo <= BAND_CHAMP_GRACE[0] and hi >= BAND_CHAMP_GRACE[1]
    assert BAND_CHAMP_GRACE[0] - lo < 2e-3 and hi - BAND_CHAMP_GRACE[1] < 2e-3


def test_inversion_returns_the_temperature() -> None:
    zeta = g.geopotential(np.array([430e3]))[0]
    for t in (650.0, 1000.0, 1700.0):
        y = tool.log_profile(t, zeta, SIGMA)[0][0]
        assert abs(tool.invert(y, zeta, SIGMA) - t) < 1e-6
    assert math.isnan(tool.invert(0.0, zeta, SIGMA))


def test_fieller_against_its_closed_form_and_its_refusal() -> None:
    a, b, sb = 0.4, 0.3, 0.05
    lo, hi = tool.fieller(a, 0.0, b, sb)
    assert (
        abs(lo - a / (b + tool.Z95 * sb)) < 1e-12
        and abs(hi - a / (b - tool.Z95 * sb)) < 1e-12
    )
    lo, hi = tool.fieller(-0.4, 0.02, -0.3, 0.03)
    assert lo < 0.4 / 0.3 < hi
    try:
        tool.fieller(0.4, 0.02, 0.05, 0.03)
    except ValueError:
        pass
    else:
        raise AssertionError("an unresolved lower change gave a bounded Fieller set")


def test_clopper_pearson_at_its_closed_forms() -> None:
    for n in (1, 7, 30):
        lo, hi = tool.clopper_pearson(0, n)
        assert lo == 0.0 and abs(hi - (1.0 - 0.025 ** (1.0 / n))) < 1e-12
        lo, hi = tool.clopper_pearson(n, n)
        assert hi == 1.0 and abs(lo - 0.025 ** (1.0 / n)) < 1e-12


def synthetic_side(
    sat: str, altitude: float, t1: float, t2: float, density_altitude: float
) -> tool.Side:
    """Eight orbit bins a phase at `altitude`, densities of the profile at `density_altitude` (the same, unless a
    defect is planted), with SDTM-1's level and the satellite's scale, and a ±0.01 orbit-to-orbit wobble."""
    level = math.log(SHIP.boundary) + SHIP.scale[sat]
    zeta = g.geopotential(np.array([density_altitude]))[0]
    wobble = 0.01 * np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float)
    phases = []
    for t in (t1, t2):
        y = level + tool.log_profile(np.full(8, t), zeta, SIGMA)[0] + wobble
        phases.append(tool.Phase(y, np.full(8, altitude), 8 * 45, altitude))
    return tool.Side(sat, *phases)


def test_a_pure_temperature_drop_is_thermal() -> None:
    low = synthetic_side("CH", 400.9e3, 1000.0, 900.0, 400.9e3)
    up = synthetic_side("GA", 490.5e3, 1000.0, 900.0, 490.5e3)
    res = tool.judge(low, up, SHIP)
    assert res["class"] == "drop" and res["thermal"], res
    assert abs(res["ratio"] / FINITE_1000_900 - 1.0) < 1e-9
    assert res["band"][0] <= res["ratio"] <= res["band"][1]


def test_planted_defect_heights_swapped_is_not_thermal() -> None:
    # The densities of each satellite belong to the other's height: the ratio inverts, 1/1.257.
    low = synthetic_side("CH", 400.9e3, 1000.0, 900.0, 490.5e3)
    up = synthetic_side("GA", 490.5e3, 1000.0, 900.0, 400.9e3)
    res = tool.judge(low, up, SHIP)
    assert res["class"] == "drop" and not res["thermal"], res
    assert abs(res["ratio"] * FINITE_1000_900 - 1.0) < 1e-9


def test_a_drop_smaller_above_is_not_thermal_and_close_heights_refuse() -> None:
    low = synthetic_side("SA", 482.5e3, 1000.0, 900.0, 482.5e3)
    up = synthetic_side("SB", 518.1e3, 1000.0, 900.0, 518.1e3)
    half = tool.Side(
        "SB",
        up.p1,
        tool.Phase(
            up.p1.log_rho + 0.45 * (up.p4.log_rho - up.p1.log_rho),
            up.p4.altitude,
            up.p4.samples,
            up.p4.mean_altitude,
        ),
    )
    res = tool.judge(low, half, SHIP)
    assert res["class"] == "drop" and not res["thermal"], res
    near = synthetic_side("SB", 495.0e3, 1000.0, 900.0, 495.0e3)
    assert tool.judge(low, near, SHIP)["refused"] == "heights closer than 20 km"


def test_planted_regional_bin_is_read_as_regional() -> None:
    flat = [
        ("SB", (-40.0, 40.0), s, 0.01 * k, 0.02)
        for k, s in enumerate(("night", "dawn", "day", "dusk"))
    ]
    assert tool.reading(flat).startswith("uniform")
    planted = [*flat, ("SB", (40.0, 60.0), "dawn", -0.30, 0.02)]
    text = tool.reading(planted)
    assert text.startswith("regional") and "[40, 60) dawn" in text


def test_partial_and_thin_phases() -> None:
    hours = np.concatenate([np.linspace(-29.9, -18.1, 360), [-17.95]])
    rho = np.ones(hours.size)
    phase = tool.phase_bins(hours, rho, np.full(hours.size, 4e5), -30.0, -18.0)
    assert phase is not None and phase.log_rho.size == 8
    assert (
        tool.phase_bins(hours[:100], rho[:100], np.full(100, 4e5), -30.0, -18.0) is None
    )


def test_planted_blind_and_gap_rows_stop_the_tool() -> None:
    def rows(t: dt.datetime, sat: str) -> pl.DataFrame:
        return pl.DataFrame({"t": [t], "sat": [sat]})

    tool.guard(rows(dt.datetime(2026, 4, 30, 23, 59), "SA"))
    tool.guard(rows(dt.datetime(2026, 3, 15), "GC"))
    for t, sat in ((dt.datetime(2026, 5, 1), "GC"), (dt.datetime(2026, 3, 15), "SB")):
        try:
            tool.guard(rows(t, sat))
        except SystemExit:
            continue
        raise AssertionError(f"{sat} at {t} was read")


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
