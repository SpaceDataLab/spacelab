#!/usr/bin/env python3
"""Fit SDTM-1 on the whole TU Delft corpus and score it on held-out missions (`plans/16` Ф15.E).

The form, the drivers and the storm kernel are `tools/gen_sdtm_coefficients.py`'s, imported rather
than copied, so this fits the shipped model and nothing else. What differs is the corpus — the eight
satellites `tools/build-density-corpus.py` writes (`docs/verification.md` §10.20) instead of twelve
satellite-months — and what that forces:

* **one log scale per satellite**, not one for "the second mission". Each accelerometer is calibrated
  on its own, and orbit determination (Swarm) is a different method again; one satellite of the
  training set is the reference and carries none;
* **folds by mission family**, not by satellite: GRACE-A and -B fly the same orbit 220 km apart, and
  Swarm A and C side by side, so holding out one of a pair would score the model on its twin;
* **a held-out family's scales are not fitted** — there is nothing to fit them on — so its residual is
  reported twice: raw (the model's absolute level transfers) and debiased per satellite (only the
  structure transfers), the two readings `gen_sdtm_coefficients.py` already prints for one mission.

The design matrix holds the admitted (driver, harmonic) pairs only: the full 16 x K product is 840 MB
at the default thinning, for 35 columns of which the rest are zeros.

The comparator is NRLMSISE-00 on the same rows with §10.2's drivers (storm-time `ap[]`), evaluated by
the library itself through `examples/nrlmsise00_rows.rs`. `--fit-sigma` frees the Bates shape, which
the pilot held fixed because two satellites in one altitude band could not identify it; GOCE at 250 km
and CHAMP at 300-450 km can.

`--cooling` replaces the two-constant storm kernel by heating with nitric-oxide cooling
(`cooling_grid`, `derivations/sdtm_no_cooling.mac`), the Ф23.B state equation. `--cooling-mix`
drives its nitric oxide by `mix H + (1 - mix) D`, `mix` fixed or fitted, which is that equation
at `mix = 1` (`mixed_cooling_grid`). `--fast-heating` passes a share `w` of the heating through a
fast first-order mode that the nitric oxide does not cool (`fast_grid`). `--ap60` drives the storm
state by GFZ's hourly `ap60` instead of the 3-hourly `ap`, and `--solar-wind` mixes into it the
hourly solar-wind coupling of NASA's OMNI (`newell_driver`). `--storms` then scores every archived
storm on Bruinsma & Laurens (2024)'s protocol (Ф15.H), and per storm phase on Wang et al. (2026)'s
storms and satellites too (Ф23.C). `--storm-table` writes those per-phase statistics, and
`--scorecard` pools the tables of runs that held out different families. Both print the storms
`NAMED_STORMS` names apart, and `--storms` scores the `CASES` too: the density's change after a
storm, post-storm overcooling among them, from a quiet day (Ф23.D).

`--emit` (with `--cooling`, every fold) writes the shipped field: the same form fitted on all eight
satellites, GRACE-FO C the reference, into `crates/spacelab-propagation/src/sdtm/coefficients.rs`,
and the Rust test's fixture. Its uncertainty table is the held-out-family residual's spread; its
storm-history length is the shortest whole number of days whose truncation moves the driver by
less than `HISTORY_TOLERANCE` anywhere in the corpus span. Nothing from the density files is in
either output: the coefficients are ours, the fixture is our own model's values; a fixture of
closed-form synthetic 3-hour intervals (`emit_intervals`) holds the storm state beside them. With
`--rival nitric_flux_wang_k2`, Ф23.AA's selection, the field's nitric oxide's time follows the 81-day
flux and each interval is two frozen steps. With `--ap60 --solar-wind fit` it writes the solar-wind
field instead, `solar_wind_coefficients.rs` with its coupling map, its fixture, and an hourly fixture
of closed-form synthetic hours (`emit_hours`).

Run:

    cargo build -p spacelab-propagation --release --example nrlmsise00_rows
    uv run --project tools --locked python -I tools/fit-sdtm-corpus.py --fit-sigma
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import itertools
import math
import pathlib
import re
import subprocess
import sys
import time
from typing import Literal

import numpy as np
import polars as pl
from scipy import signal
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_sdtm_coefficients as g

CORPUS = g.ROOT / "data" / "validation" / "tudelft-v02" / "corpus"
SATELLITES = ("GC", "SA", "SB", "SC", "GA", "GB", "CH", "GO")
VALIDATION_ONLY = tuple(
    g.ROOT / "data" / "validation" / name for name in ("gold-on2", "tianmu-ngms", "guvi-on2")
)
"""Composition data that validate a field and never fit one (`plans/18` rule 8, Ф23.P, Ф23.AD): `load_corpus`
refuses a corpus inside any of them."""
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
NAME = {
    "CH": "CHAMP",
    "GA": "GRACE A",
    "GB": "GRACE B",
    "GO": "GOCE",
    "GC": "GRACE-FO C",
    "SA": "Swarm A",
    "SB": "Swarm B",
    "SC": "Swarm C",
}
WANG_2026 = (
    dt.datetime.fromisoformat("2001-01-01"),
    dt.datetime.fromisoformat("2024-01-01"),
    ("CH", "GA", "GO", "GC", "SA"),
)
"""Wang et al. (2026)'s storms and satellites: `t0` in 2001-2023, and CHAMP, GRACE, GOCE, GRACE-FO and
Swarm A. Of the GRACE pair only A: the two fly one orbit 220 km apart, so both would count GRACE twice."""
NAMED_STORMS = {
    dt.datetime.fromisoformat("2003-10-29 07:30"): "Halloween 2003",
    dt.datetime.fromisoformat("2024-05-10 19:30"): "May 2024 (Gannon)",
    dt.datetime.fromisoformat("2024-10-10 22:30"): "October 2024",
}
"""The storms the gate names (Ф23.D), by the `t0` that `g.storm_onsets` finds for them. The protocol
joins the Halloween storms of 29 and 30 October 2003 into one multiple-peak storm."""


@dataclasses.dataclass(frozen=True)
class Region:
    """Where a case reads one satellite: north of `latitude` (deg), local solar time inside `lst` (h)."""

    latitude: float
    lst: tuple[float, float]


@dataclasses.dataclass(frozen=True)
class Case:
    """A named change of the density after a storm, from a quiet reference span (Ф23.D).

    The reference is the mean over the span's samples; the window's value is the extreme -- the lowest
    for a depletion, the highest for an enhancement -- of the means over passes through the region,
    or over 90 min orbit bins where the case has no region. The measured density and both models get
    the same reduction at the same samples, so each model's change is its prediction of the measured.
    """

    name: str
    reference: tuple[dt.datetime, dt.datetime]
    window: tuple[dt.datetime, dt.datetime]
    effect: Literal["depletion", "enhancement"]
    regions: dict[str, Region] | None = None
    """By satellite; `None` reads every satellite in whole orbits."""


CASES = (
    Case(
        "Halloween 2003 recovery (Lei et al. 2012; Licata et al. 2022)",
        (
            dt.datetime.fromisoformat("2003-10-28 01:30"),
            dt.datetime.fromisoformat("2003-10-28 13:30"),
        ),
        (
            dt.datetime.fromisoformat("2003-11-02"),
            dt.datetime.fromisoformat("2003-11-04"),
        ),
        "depletion",
    ),
    Case(
        "February 2022 Starlink loss (Berger et al. 2023)",
        (
            dt.datetime.fromisoformat("2022-01-25"),
            dt.datetime.fromisoformat("2022-02-03"),
        ),
        (
            dt.datetime.fromisoformat("2022-02-03"),
            dt.datetime.fromisoformat("2022-02-06"),
        ),
        "enhancement",
    ),
    Case(
        "May 2024 overcooling (Ranjan et al. 2024)",
        (
            dt.datetime.fromisoformat("2024-05-09"),
            dt.datetime.fromisoformat("2024-05-10"),
        ),
        (
            dt.datetime.fromisoformat("2024-05-12"),
            dt.datetime.fromisoformat("2024-05-13"),
        ),
        "depletion",
        {
            "SA": Region(45.0, (7.0, 9.0)),
            "SC": Region(45.0, (7.0, 9.0)),
            "SB": Region(45.0, (8.0, 11.5)),
        },
    ),
)
"""Ranjan et al.'s reference, window and regions are theirs, and Berger et al.'s reference is theirs:
the nine days before the launch. Lei et al. do not say which quiet time they compare with, so the
Halloween reference is the storm's own pre-storm phase, `t0` - 30 h to `t0` - 18 h, and its window the
recovery days over which Licata et al. find NRLMSIS 2.0 high."""
PASS_GAP = dt.timedelta(minutes=30)
"""A gap that ends one pass through a case's region: the region is crossed once an orbit."""
PEAK_AP_EDGES = (80.0, 100.0, 150.0, 200.0, 300.0)
"""Lower edges of `by_storm_size`'s bins in a storm's peak `ap`; the last bin is open."""
WANG_KN = math.log(3.5) / math.log(200.0 / 70.0)
"""`kn` for Wang et al.'s middle ratio, 3.5, of the nitric oxide's times between F10.7a 70 and 200
(`derivations/sdtm_nitric_flux.mac` 5)."""
WINDOW_START = 7.0
"""The two-scale excess's trailing window starts at a week, idea I3 I3's first rival, inside [1, 81] days."""
WEIMER_START = (1.0, 1000.0)
"""`theta_0` in K per `ap` of storm state and `eps` in K where the kelvin forms start."""
ZETA_300 = float(g.geopotential(np.array([300_000.0]))[0])
"""300 km as the profile's geopotential height: the level reference's GOCE band lies below it."""
LYMAN_ALPHA = (
    pathlib.Path.home()
    / ".cache"
    / "spacelab"
    / "space-weather"
    / "composite_lyman_alpha.csv"
)
"""LISIRD's composite Lyman-alpha (CC0, register row `lisird-lyman-alpha`), as `tools/solar_proxy_admissibility.py`
caches it."""
RIVALS: dict[str, dict] = {
    "nitric_flux_wang_k2": {"nitric_flux": WANG_KN, "substeps": 2},
    "flux_memory_k2": {"flux_memory": "heating", "substeps": 2},
    "nitric_wang_memory_k2": {
        "nitric_flux": WANG_KN,
        "flux_memory": "heating",
        "substeps": 2,
    },
    "excess_two_scales": {"excess_window": "fit"},
    "storm_kelvin": {"kelvin": True},
    "storm_kelvin_weimer": {"kelvin": True, "weimer": True},
    "sigma_flux": {"sigma_flux": True},
    "level_reference": {"level": "mean-goce300"},
    "goce_zero": {"zero_scales": ("GO",), "boundary_bound": 3.0},
    # Ф23.AD's batch (`docs/sdtm-selection-ledger.md` R10): R1 with the boundary's oxygen in one or two parts.
    "r1_oxygen_quiet": {"nitric_flux": WANG_KN, "substeps": 2, "oxygen": "quiet"},
    "r1_oxygen_depletion": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "oxygen": "depletion",
    },
    "r1_oxygen_two_part": {"nitric_flux": WANG_KN, "substeps": 2, "oxygen": "two-part"},
    # R2 W2's batch (`docs/sdtm-selection-ledger.md` R12): R1 with the boundary's log scale off its bound, and
    # that with GOCE's log scale held at 0 as the reference's.
    "r1_boundary_free": {"nitric_flux": WANG_KN, "substeps": 2, "boundary_bound": 3.0},
    "r1_goce_zero": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "zero_scales": ("GO",),
        "boundary_bound": 3.0,
    },
    # R2 W4's batch (`docs/sdtm-selection-ledger.md` R13): `r1_boundary_free` with helium's boundary structure, the
    # shape that follows T_inf, and both.
    "r1_helium": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "boundary_bound": 3.0,
        "helium": True,
    },
    "r1_sigma_temperature": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "boundary_bound": 3.0,
        "sigma_temperature": True,
    },
    "r1_helium_sigma": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "boundary_bound": 3.0,
        "helium": True,
        "sigma_temperature": True,
    },
    # R2 W5's batch (`docs/sdtm-selection-ledger.md` R14): `r1_boundary_free` on MSIS's profile form with the 120 km
    # gradient in its published range, alone, with the boundary's oxygen and helium levels, and with R13's helium
    # structure too.
    "r1_gradient": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "boundary_bound": 3.0,
        "sigma_gradient": True,
    },
    "r1_gradient_composition": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "boundary_bound": 3.0,
        "sigma_gradient": True,
        "oxygen": "quiet",
        "helium": "level",
    },
    "r1_gradient_composition_helium": {
        "nitric_flux": WANG_KN,
        "substeps": 2,
        "boundary_bound": 3.0,
        "sigma_gradient": True,
        "oxygen": "quiet",
        "helium": True,
    },
}
"""Ф23.AA's candidates (`docs/sdtm-selection-ledger.md` R4) as `CorpusModel`'s keywords. `storm_kelvin` and
`storm_kelvin_weimer` take the caps `storm-kelvin` and no gain, `season_flux` is only the caps
`storm-log1-lin-season`, and `lyman_alpha` is `load_corpus`'s `euv`."""
OXYGEN_FORMS = (None, "quiet", "depletion", "two-part")
"""`CorpusModel`'s `oxygen`: Ф23.AD's boundary oxygen in no, one or two parts (ledger R10)."""
OXYGEN_QUIET_BOUNDS = (-1.0, 1.5)
"""`c_q`'s bounds (ledger R10): oxygen from e^-1 to e^1.5 of Jacchia's, as Ф23.J's; its start is 0."""
OXYGEN_DEPLETION_START = (0.05, 0.05, float(np.log(24.0)))
OXYGEN_DEPLETION_BOUNDS = (
    (-1.0, -3.0, float(np.log(3.0))),
    (1.0, 3.0, float(np.log(480.0))),
)
"""`d0`, `d2` and `ln tau_c` (hours), ledger R10: a depletion of either sign up to one e-fold per unit of `S`, `d2`
three times that because its weight is 2/3 at the pole, the time from a heating's 3 h to 20 days; started off 0
so that `tau_c` has a gradient."""
HELIUM_BOUNDS = (-3.0, 3.0)
"""Each `h` of R2 W4's helium boundary (ledger R13): helium from e^-3 to e^3 of Jacchia's per unit of its harmonic;
the start is 0."""
SIGMA_TEMPERATURE_REFERENCE = 600.0
"""`T_inf - T0`, K, at which R2 W4's shape `sigma0 ((T_inf - T0)/600)^(-q)` is `sigma0` (ledger R13)."""
SIGMA_TEMPERATURE_BOUNDS = (-3.0, 3.0)
"""`q`'s bounds (ledger R13), as the flux-dependent shape's `p`; the start is 0, Bates's constant shape."""
GRADIENT_BOUNDS = (10.0, 50.0)
"""R2 W5's 120 km temperature gradient `T'(120 km)`, K/km (ledger R14, `docs/verification.md` §10.73): the published
range, Donahue & Carignan (1975) with Jacchia (1971)'s largest gradient at its lower end."""
HELIUM_FORMS = (False, True, "level")
"""`CorpusModel`'s `helium`: none, R13's five terms, or R14's level `h0` alone."""
EPOCH_2000 = dt.datetime.fromisoformat("2000-01-01")


def profile_sigma(
    t_inf: np.ndarray,
    sigma: np.ndarray | float,
    zeta: np.ndarray,
    oxygen: np.ndarray | None = None,
    helium: np.ndarray | None = None,
) -> np.ndarray:
    """`d ln rho / d sigma` of the shipped profile with the boundary factors of `g.profile`, analytic: each species'
    `-(1 + alpha) z D e^(-sigma z)/T - b dI1/dsigma`, weighted by its mass fraction
    (`derivations/sdtm_helium_shape.mac` 9, 10)."""
    decay = np.exp(-sigma * zeta)
    drop = (t_inf - g.BOUNDARY_TEMPERATURE) * decay
    t = t_inf - drop
    integral = (sigma * zeta + np.log(t / g.BOUNDARY_TEMPERATURE)) / (sigma * t_inf)
    d_integral = zeta * (1.0 + drop / t) / (sigma * t_inf) - integral / sigma
    barometric = g.MASS * g.BOUNDARY_GRAVITY / g.BOLTZMANN
    partial = (
        g.MASS
        * g.NUMBER
        * (g.BOUNDARY_TEMPERATURE / t)[:, None] ** (1.0 + g.ALPHA)
        * np.exp(-np.outer(integral, barometric))
    )
    if oxygen is not None:
        partial[:, g.OXYGEN] *= np.exp(oxygen)
    if helium is not None:
        partial[:, g.HELIUM] *= np.exp(helium)
    per_species = -(1.0 + g.ALPHA) * (zeta * drop / t)[:, None] - np.outer(
        d_integral, barometric
    )
    return (partial * per_species).sum(axis=1) / partial.sum(axis=1)
OUT_RS = g.ROOT / "crates" / "spacelab-propagation" / "src" / "sdtm" / "coefficients.rs"
OUT_FIXTURE = (
    g.ROOT
    / "crates"
    / "spacelab-propagation"
    / "tests"
    / "fixtures"
    / "sdtm_reference.csv"
)
OUT_RS_WIND = OUT_RS.with_name("solar_wind_coefficients.rs")
OUT_FIXTURE_WIND = OUT_FIXTURE.with_name("sdtm_solar_wind_reference.csv")
OUT_FIXTURE_HOURS = OUT_FIXTURE.with_name("sdtm_solar_wind_hours.csv")
OUT_FIXTURE_INTERVALS = OUT_FIXTURE.with_name("sdtm_storm_intervals.csv")
OUT_FIXTURE_CONTINUOUS = OUT_FIXTURE.with_name("sdtm_uncertainty_continuous.csv")
EMIT_RIVAL = "nitric_flux_wang_k2"
"""The one `--rival` `--emit` writes: Ф23.AA's selection (`docs/verification.md` §10.63), on the 3-hourly field."""
HISTORY_TOLERANCE = 0.01
"""Largest change in the storm driver, in `ap`, that the shipped history length may make: a
hundredth of the index's own resolution."""


def refuse_validation(path: pathlib.Path) -> None:
    """Stop when `path` lies inside a `VALIDATION_ONLY` directory, symlinks resolved: rule 8."""
    resolved = path.resolve()
    for root in VALIDATION_ONLY:
        if resolved == root.resolve() or root.resolve() in resolved.parents:
            sys.exit(f"{path}: validation data ({root.name}) never enter a fit (plans/18 rule 8)")


def load_corpus(
    step: int,
    trailing_mean: bool = True,
    windows: list[tuple[dt.datetime, dt.datetime]] | None = None,
    phase: int = 0,
    ap60: bool = False,
    wind: bool = False,
    corpus: pathlib.Path = CORPUS,
    satellites: tuple[str, ...] = SATELLITES,
) -> tuple[pl.DataFrame, g.Drivers]:
    """Every `step`-th corpus row of each satellite, with `gen_sdtm_coefficients.load`'s drivers.

    `windows`, when given, keeps only the rows inside one of those `[start, end)` spans, before any
    driver is joined: the storm windows of the whole archive are a few per cent of its 22 million rows.
    `ap60` drives the storm state by GFZ's hourly series, as `gen_sdtm_coefficients.load` does; the
    storms are still found on the 3-hourly `ap`, so the same storms are scored. Measured and not
    shipped: better peak timing and a fifth of the large-storm gap (`docs/verification.md` §10.30).
    `wind`, with `ap60`, adds `newell_driver`'s series on the same hourly grid as the drivers' `wind`,
    and the map that put it on `ap60`'s scale as their `wind_map`. `corpus` is the directory read: a
    variant from `tools/corpus-variant.py` has the same rows. `satellites` are the files it must hold: a
    directory of blind months holds only the missions still flying (`plans/17` Ф30.J). A directory under
    `VALIDATION_ONLY` is refused: those files are never fitted (rule 8).
    """
    refuse_validation(corpus)
    frames = []
    for sat in satellites:
        path = corpus / f"corpus_{sat}.npz"
        if not path.exists():
            sys.exit(f"no {path.name}; run tools/build-density-corpus.py")
        z = np.load(path)
        pick = np.arange(phase, z["t_ms"].size, step)
        if windows is not None:
            t_ms = z["t_ms"][pick]
            inside = np.zeros(pick.size, dtype=bool)
            for start, end in windows:
                lo, hi = (
                    (x - EPOCH_2000) // dt.timedelta(milliseconds=1)
                    for x in (start, end)
                )
                inside[np.searchsorted(t_ms, lo) : np.searchsorted(t_ms, hi)] = True
            pick = pick[inside]
        frames.append(
            pl.DataFrame(
                {
                    "t": (
                        np.datetime64(EPOCH_2000, "ms")
                        + z["t_ms"][pick].astype("timedelta64[ms]")
                    ).astype("datetime64[us]"),
                    "altitude": z["altitude_m"][pick],
                    "latitude": z["latitude"][pick],
                    "longitude": z["longitude"][pick],
                    "lst": z["lst"][pick],
                    "rho": z["rho"][pick],
                }
            ).with_columns(sat=pl.lit(sat))
        )
    rows = pl.concat(frames).with_columns(
        family=pl.col("sat").replace_strict(FAMILY),
        month=pl.col("t").dt.strftime("%Y-%m"),
        # Unused by this script's model, which carries its own per-satellite scales; `fit_arguments`
        # reads the column, so it is present and constant.
        mission=pl.lit("corpus"),
    )

    rows, drivers = corpus_drivers(rows, trailing_mean)
    t = rows["t"].to_numpy()
    if ap60:
        hourly, hourly_epoch = g.load_ap60()
        elapsed = (t - np.datetime64(hourly_epoch, "us")) / np.timedelta64(1, "s")
        offset = np.floor(elapsed / g.AP60_CADENCE).astype(int)
        if offset.min() < 1 or offset.max() >= hourly.size:
            sys.exit("the ap60 series does not span the corpus")
        rows = rows.with_columns(pl.Series("interval", offset - 1))
        drivers = dataclasses.replace(
            drivers,
            driver=hourly,
            driver_epoch=hourly_epoch,
            driver_cadence=g.AP60_CADENCE,
            flux_grid=None,
        )
        if wind:
            drivers.wind, drivers.wind_map = newell_driver(hourly, hourly_epoch)
    if not (
        np.isfinite(rows["f107"].to_numpy()).all()
        and np.isfinite(rows["f107a"].to_numpy()).all()
    ):
        sys.exit("SW-All.csv lacks a flux for some corpus day")
    return rows, drivers


def corpus_drivers(
    rows: pl.DataFrame, trailing_mean: bool = True
) -> tuple[pl.DataFrame, g.Drivers]:
    """`rows` (a `t` column) with the 3-hourly field's drivers joined exactly as `gen_sdtm_coefficients.load`
    joins them: the day before's F10.7, the 81-day mean, the day before's place in the daily series and each
    row's previous 3-hourly interval; and the drivers themselves."""
    mean_column = "F10.7_OBS_LAST81" if trailing_mean else "F10.7_OBS_CENTER81"
    flux = g.load_flux(mean_column)
    t = rows["t"].to_numpy()
    day = g.day_of(t)
    before = day - np.timedelta64(1, "D")
    rows = rows.with_columns(
        pl.Series("f107", g.read_days(flux, before, "F10.7_OBS")),
        pl.Series("f107a", g.read_days(flux, day, mean_column)),
        # The day before's place in the daily series, for the flux's memory (`plans/17` Ф23.L).
        pl.Series("f107_index", g.on_days(flux["DATE"].to_numpy(), before)),
    )
    ap = g.ap_series(flux)
    first = flux["DATE"][0]
    epoch = dt.datetime.combine(first, dt.time())
    offset = (day - np.datetime64(first, "D")).astype(int) * 8 + rows[
        "t"
    ].dt.hour().to_numpy() // 3
    rows = rows.with_columns(pl.Series("interval", np.maximum(offset - 1, 0)))
    drivers = g.Drivers(
        ap=ap,
        ap_epoch=epoch,
        driver=ap,
        driver_epoch=epoch,
        driver_cadence=g.AP_CADENCE,
        # The 81-day flux on the 3-hourly grid, each day's eight intervals alike; the hourly driver has none.
        flux_grid=np.repeat(flux[mean_column].to_numpy(), 8),
        f107_daily=flux["F10.7_OBS"].to_numpy(),
    )
    return rows, drivers


def lyman_alpha_flux(rows: pl.DataFrame) -> np.ndarray:
    """Ф23.AA's measured-EUV arm (`lyman_alpha`, `derivations/sdtm_lyman_excess.mac`): each row's
    `F10.7a L/Lbar81`, `L` LISIRD's composite Lyman-alpha on the day before and `Lbar81` its mean over the
    81 days that end on the row's day, in place of the day before's F10.7. Refuses a row any of whose days
    the composite lacks."""
    if not LYMAN_ALPHA.exists():
        sys.exit(f"no {LYMAN_ALPHA}; run tools/solar_proxy_admissibility.py")
    table = pl.read_csv(LYMAN_ALPHA)
    since = table["time (days since 1947-01-01T12:00)"].to_numpy()
    if not np.array_equal(since, np.round(since)):
        sys.exit(f"{LYMAN_ALPHA.name}: a day not at noon")
    first = np.datetime64("1947-01-01", "D") + int(since[0])
    daily = np.full(int(since[-1] - since[0]) + 1, np.nan)
    daily[(since - since[0]).astype(int)] = table["irradiance (W/m^2)"].to_numpy()
    day = (g.day_of(rows["t"].to_numpy()) - first).astype(int)
    if day.min() < 81 or day.max() >= daily.size:
        sys.exit(f"{LYMAN_ALPHA.name} does not span the rows' 81-day windows")
    total = np.concatenate([[0.0], np.cumsum(daily)])
    mean81 = (total[day + 1] - total[day - 80]) / 81.0
    ratio = daily[day - 1] / mean81
    if not (np.isfinite(ratio).all() and (ratio > 0.0).all()):
        sys.exit(f"{LYMAN_ALPHA.name} lacks a day some row reads")
    return rows["f107a"].to_numpy() * ratio


def shipped_kernel() -> tuple[float, float, float]:
    """The shipped field's `(heating h, nitric h, saturation ap)`, as `coefficients.rs` holds them."""
    text = OUT_RS.read_text()
    heating, nitric, saturation = (
        float(re.search(rf"\b{name}: ([0-9.eE+-]+),", text).group(1))
        for name in ("heating", "nitric_oxide", "saturation")
    )
    return heating / 3600.0, nitric / 3600.0, saturation


def shipped_cooling(
    text: str | None = None,
) -> tuple[float, float, float, float | None, int]:
    """The shipped field's `(heating h, nitric h, saturation ap, kn, substeps)` as `coefficients.rs` (or
    `text`) holds them: `kn` is `None` for `NitricFlux::Constant`."""
    text = OUT_RS.read_text() if text is None else text
    heating, nitric, saturation = (
        float(re.search(rf"\b{name}: ([0-9.eE+-]+),", text).group(1))
        for name in ("heating", "nitric_oxide", "saturation")
    )
    flux = re.search(
        r"\bnitric_flux: NitricFlux::(?:Constant|Power \{\s*exponent: ([0-9.eE+-]+),\s*\}),",
        text,
    )
    steps = re.search(r"\bsubsteps: (\d+),", text)
    if flux is None or steps is None:
        sys.exit(f"{OUT_RS.name} holds no nitric_flux or substeps")
    kn = None if flux.group(1) is None else float(flux.group(1))
    return heating / 3600.0, nitric / 3600.0, saturation, kn, int(steps.group(1))


def shipped_storm(arg: dict, first: int) -> np.ndarray:
    """The shipped field's storm driver on the 3-hourly grid, from rest at `first`: `cooling_grid` with the
    cooling `shipped_cooling` reads."""
    heating, nitric, saturation, kn, substeps = shipped_cooling()
    return cooling_grid(
        arg["ap"],
        heating,
        nitric_time(nitric, kn, arg["flux_grid"]),
        saturation,
        arg["cadence"],
        first,
        substeps=substeps,
    )


def newell_coupling(speed: np.ndarray, by: np.ndarray, bz: np.ndarray) -> np.ndarray:
    """Newell et al. (2007)'s `V^(4/3) B_T^(2/3) sin^(8/3)(theta/2)`, with `B_T` and the clock angle
    `theta` from the IMF's GSM `By` and `Bz`: `sdtm::SolarWind::coupling`'s arithmetic, in its order.
    """
    coupling = speed ** (4.0 / 3.0) * np.hypot(by, bz) ** (2.0 / 3.0)
    return coupling * np.abs(np.sin(np.arctan2(by, bz) / 2.0)) ** (8.0 / 3.0)


@dataclasses.dataclass(frozen=True)
class CouplingMap:
    """The map from Newell's coupling onto `ap60`'s scale, and the hours it was read from."""

    coupling: np.ndarray
    """The knots' coupling, strictly increasing."""
    ap60: np.ndarray
    """The knots' `ap60`: one class of the series each."""
    hours: int
    first: dt.datetime
    last: dt.datetime

    def __call__(self, coupling: np.ndarray) -> np.ndarray:
        """Linear between the knots and held at the end values outside them, as `np.interp` and
        `sdtm::CouplingMap::ap60` read them."""
        return np.interp(coupling, self.coupling, self.ap60)


def coupling_map(
    coupling: np.ndarray, ap60: np.ndarray, hours: np.ndarray
) -> CouplingMap:
    """One knot per `ap60` class over `hours`: the class's value at the coupling's quantile at the
    class's mid-probability.

    The quantile map this replaces is a step at every class boundary and is read off 240 000 hours,
    so it cannot ship; the table is continuous and monotone, and it is what the solar-wind field
    ships.
    """
    values, counts = np.unique(ap60, return_counts=True)
    knots = np.quantile(coupling, (np.cumsum(counts) - 0.5 * counts) / counts.sum())
    if not (np.diff(knots) > 0.0).all():
        sys.exit("the coupling's quantiles at ap60's classes do not strictly increase")
    return CouplingMap(
        knots, values, hours.size, hours.min().item(), hours.max().item()
    )


def coupling_on_grid(hourly: np.ndarray, epoch: dt.datetime) -> np.ndarray:
    """`newell_coupling` on `ap60`'s hourly grid, NaN where the solar wind is missing."""
    path = g.DENSITY / "omni2_sw_hourly.txt"
    if not path.exists():
        sys.exit(f"no {path.name}; run tools/fetch-omni.sh")
    fields = g.text_fields(path, {0: "hour", 5: "by", 6: "bz", 9: "v"})
    start = (fields["hour"] + ":00").str.to_datetime("%Y-%m-%dT%H:%M", time_unit="us")
    first = g.hourly_grid(start, path)
    frame = g.numbers(fields.select("by", "bz", "v"), pl.Float64, null="null")
    by, bz, v = (frame[c].to_numpy() for c in ("by", "bz", "v"))
    coupling = newell_coupling(v, by, bz)
    lead = int((first - epoch) / dt.timedelta(hours=1))
    if lead < 0:
        sys.exit(f"{path.name} starts before the ap60 series")
    on_grid = np.full(hourly.size, np.nan)
    span = min(coupling.size, hourly.size - lead)
    on_grid[lead : lead + span] = coupling[:span]
    return on_grid


def newell_driver(
    hourly: np.ndarray, epoch: dt.datetime
) -> tuple[np.ndarray, CouplingMap]:
    """`newell_coupling` on `ap60`'s grid and scale, and the map that put it there.

    The speed and the IMF are OMNI's hourly averages from their stamp, as `ap60`'s are
    (`tools/fetch-omni.sh`). `coupling_map` puts the coupling onto `ap60`'s scale over every hour both
    series have, so the two share one distribution, to the table's interpolation, and differ in
    which hours carry which value; an hour without the solar wind takes its `ap60`. Of three
    couplings it agrees best with `ap60` by the hour, Spearman 0.547 against Kan & Lee's 0.542 and
    `V Bs`'s 0.407 over 2000-2026.
    """
    on_grid = coupling_on_grid(hourly, epoch)
    present = np.isfinite(on_grid)
    hours = np.datetime64(epoch, "us") + np.flatnonzero(present).astype(
        "timedelta64[h]"
    )
    wind_map = coupling_map(on_grid[present], hourly[present], hours)
    out = hourly.copy()
    out[present] = wind_map(on_grid[present])
    print(
        f"omni2_sw_hourly.txt: the solar wind fills {present.sum()} of the "
        f"{on_grid.size} hours of the grid, "
        f"{wind_map.first:%Y-%m-%dT%H} to {wind_map.last:%Y-%m-%dT%H}; "
        f"{wind_map.coupling.size} knots",
        flush=True,
    )
    return out, wind_map


STORM_COLUMNS = [4, 5, 6, 7]
"""`s`, `s^2`, `a`, `a^2`: the columns of `g.driver_matrix` the storm state enters."""


@dataclasses.dataclass(frozen=True)
class Packing:
    n_c: int
    scaled: tuple[str, ...]
    """Satellites with a fitted log scale: the training set less its reference."""
    free_sigma: bool
    cooling: bool
    """The storm response is `cooling_grid`'s two-state equation, with a third kernel slot."""
    capped: bool = False
    """And the cooling's largest factor `q` is fitted, in a fourth kernel slot (Ф23.B)."""
    mixed: bool = False
    """Or the nitric oxide's drive mixes the index and the response, `ln mix` in that slot."""
    fast: bool = False
    """And a fast, uncooled heating mode: `ln tau_f` and `ln w` in two kernel slots after those."""
    wind: bool = False
    """Or the solar wind's share of the drive, `ln share` in the fourth kernel slot."""
    free_excess: bool = False
    """The daily flux excess's saturation scale is fitted, after `sigma` (Ф23.G)."""
    free_gain: bool = False
    """The storm term's flux exponent `kappa` is fitted, after the excess (Ф23.B)."""
    free_knee: bool = False
    """And a constant `mu` beside it, `exp(mu + kappa f)`: the log regressor's knee, fitted."""
    delta: bool = False
    """With cooling, the cooling acts on `D + delta`, Weimer's quiet offset (`plans/17` Ф23.J,
    `derivations/sdtm_overcooling.mac` A): `delta` in `ap` units, last."""
    linear: bool = False
    """With cooling, the review's linear form `dD/dt = (H - D - beta N)/heating` instead
    (`derivations/sdtm_overcooling.mac` B): `ln beta` in the cooling's slot."""
    nitric_flux: bool = False
    """With cooling, the nitric oxide's time is `tn (F10.7a/150)^(-kn)` (`plans/17` Ф23.J,
    `derivations/sdtm_nitric_flux.mac`): `kn` last."""
    composition: bool = False
    """The boundary's atomic oxygen carries `e^c`, `c = c0 - c1 ln(1 + X/15)`, `X` the drive filtered with
    its own time `tau_c` (`plans/17` Ф23.J): `c0`, `c1` and `ln tau_c` in hours, last."""
    flux_memory: bool = False
    """The daily F10.7 reaches `T_inf` through `flux_memory`'s filter with its own time (`plans/17` Ф23.L,
    `derivations/sdtm_flux_memory.mac`): `ln tau_m` in hours, last."""
    boundary_latitude: bool = False
    """The boundary's `ln rho` carries `b20 Y20 + Y10 (b1c cos w + b1s sin w)`, `w` the annual phase
    (`plans/17` Ф23.V): a latitude structure below `T_inf`, three slots after every other."""
    window: bool = False
    """Ф23.AA's two-time-scale excess: `ln W`, `W` the trailing window in days, after the latitude slots
    (`derivations/sdtm_two_scale_excess.mac`)."""
    kelvin: bool = False
    """Ф23.AA's storm term in kelvins, `T_inf = T0 + exp(E_q) + D Theta`: the four `theta_k` of `Theta` at
    degree <= 1, after `ln W` (`derivations/sdtm_storm_kelvin.mac`)."""
    weimer: bool = False
    """With `kelvin`, Weimer's loss `delta = (T_g - eps)/theta_0`: `eps` in K, after the `theta_k`
    (`derivations/sdtm_weimer_loss.mac`)."""
    sigma_flux: bool = False
    """Ф23.AA's profile shape `sigma0 (F10.7a/150)^p`: `p`, after the batch's other slots
    (`derivations/sdtm_sigma_flux.mac`)."""
    oxygen_quiet: bool = False
    """Ф23.AD's quiet level of the boundary's oxygen, `c_q` of `e^c`, after every other slot
    (`docs/sdtm-selection-ledger.md` R10, `derivations/sdtm_oxygen_two_part.mac`)."""
    oxygen_depletion: bool = False
    """Ф23.AD's storm depletion `-S (d0 + d2 (sin^2 phi - 1/3))`, `S = ln(1 + X/15)`, `X` the drive filtered with
    `tau_c`: `d0`, `d2` and `ln tau_c` in hours, after `c_q`."""
    helium: bool | str = False
    """R2 W4's helium boundary `n_He e^c`, `c = h0 + h1 Y10 + h2 Y20 + Y10 (hc cos w + hs sin w)`: the five `h`,
    after every other slot of the forms before it (`docs/sdtm-selection-ledger.md` R13,
    `derivations/sdtm_helium_shape.mac`); `"level"` is R2 W5's `h0` alone (R14)."""
    sigma_temperature: bool = False
    """R2 W4's shape `sigma0 ((T_inf - T0)/600)^(-q)` at each row: `q`, last."""
    sigma_gradient: bool = False
    """R2 W5's MSIS form, that shape with `q` held at 1, so `sigma0` is `T'(120 km)/600 K`: no slot of its own."""
    limit: str | None = None
    """A rung of the ablation below the kernels (Ф30.F, `derivations/sdtm_ablation.mac`):
    `"first-order"`, the heating alone, `cooling_grid` at `H_s -> inf`, with its time in the onset slot;
    `"instant"`, the index held over its interval, the filter at `tau -> 0`, with no kernel slot."""

    @property
    def i_onset(self) -> int:
        """`ln` of the onset time, of the heating time with cooling or at `"first-order"`; absent at `"instant"`."""
        return self.n_c if self.limit != "instant" else -1

    @property
    def i_gap(self) -> int:
        """`ln` of the recovery's gap, or of the nitric oxide's time with cooling; absent at a limit."""
        return self.n_c + 1 if self.limit is None else -1

    @property
    def i_cool(self) -> int:
        """`ln(H_s / ap)`, the cooling's saturation level; absent without cooling."""
        return self.n_c + 2 if self.cooling else -1

    @property
    def i_cap(self) -> int:
        """`ln q`, the cooling's largest factor; absent unless the cooling is capped."""
        return self.n_c + 3 if self.capped else -1

    @property
    def i_mix(self) -> int:
        """`ln mix`, the index's share of the nitric oxide's drive; absent unless it is mixed."""
        return self.n_c + 3 if self.mixed else -1

    @property
    def i_wind(self) -> int:
        """`ln share`, the solar wind's share of the drive; absent unless it is fitted."""
        return self.n_c + 3 if self.wind else -1

    @property
    def i_fast(self) -> int:
        """`ln tau_f`, the fast mode's time in hours, then `ln w`; absent without the mode."""
        return self.n_c + 3 + int(self.capped or self.mixed) if self.fast else -1

    @property
    def n_kernel(self) -> int:
        if self.limit is not None:
            return int(self.limit == "first-order")
        if not self.cooling:
            return 2
        return 3 + int(self.capped or self.mixed or self.wind) + 2 * int(self.fast)

    @property
    def i_boundary(self) -> int:
        return self.n_c + self.n_kernel

    @property
    def i_scale(self) -> int:
        return self.n_c + self.n_kernel + 1

    @property
    def i_sigma(self) -> int:
        """`sigma / 1e-5 m^-1`, last, and absent when `sigma` is held fixed."""
        return self.i_scale + len(self.scaled) if self.free_sigma else -1

    @property
    def i_excess(self) -> int:
        """`ln D` of `D tanh(d/D)`, after `sigma`, and absent when the excess is not fitted."""
        return (
            self.i_scale + len(self.scaled) + int(self.free_sigma)
            if self.free_excess
            else -1
        )

    @property
    def i_gain(self) -> int:
        """`kappa`, after the excess, and absent when the storm term does not scale with the flux."""
        return (
            self.tail_end - 1 - int(self.free_knee) - self.n_tail
            if self.free_gain
            else -1
        )

    @property
    def i_knee(self) -> int:
        """`mu`, last, and absent unless the knee is fitted."""
        return self.tail_end - 1 - self.n_tail if self.free_knee else -1

    @property
    def n_tail(self) -> int:
        """The rivals' slots after the knee: the composition's three, then `delta`, `kn` and `ln tau_m`."""
        return (
            3 * int(self.composition)
            + int(self.delta)
            + int(self.nitric_flux)
            + int(self.flux_memory)
        )

    @property
    def i_oxygen(self) -> int:
        """`c0`, then `c1` and `ln tau_c`; absent without the composition rival."""
        return self.tail_end - self.n_tail if self.composition else -1

    @property
    def i_delta(self) -> int:
        """`delta`; absent unless the cooling carries the quiet offset."""
        return (
            self.tail_end - 1 - int(self.nitric_flux) - int(self.flux_memory)
            if self.delta
            else -1
        )

    @property
    def i_kn(self) -> int:
        """`kn`; absent unless the nitric oxide's time scales with the flux."""
        return self.tail_end - 1 - int(self.flux_memory) if self.nitric_flux else -1

    @property
    def i_memory(self) -> int:
        """`ln tau_m` in hours, last; absent unless the flux's memory has its own time."""
        return self.tail_end - 1 if self.flux_memory else -1

    @property
    def n_latitude(self) -> int:
        return 3 * int(self.boundary_latitude)

    @property
    def i_latitude(self) -> int:
        """`b20`, then `b1c` and `b1s`; absent without the boundary's latitude structure."""
        return self.tail_end if self.boundary_latitude else -1

    @property
    def tail_end(self) -> int:
        """One past the rivals' tail: where the boundary's latitude slots start."""
        return self.core - self.n_latitude - self.n_batch - self.n_oxygen

    @property
    def n_batch(self) -> int:
        """Ф23.AA's slots, after the latitude's: `ln W`, the four `theta_k`, `eps`, `p`."""
        return (
            int(self.window)
            + 4 * int(self.kelvin)
            + int(self.weimer)
            + int(self.sigma_flux)
        )

    @property
    def i_window(self) -> int:
        return self.tail_end + self.n_latitude if self.window else -1

    @property
    def i_theta(self) -> int:
        return self.tail_end + self.n_latitude + int(self.window) if self.kelvin else -1

    @property
    def i_eps(self) -> int:
        return self.i_theta + 4 if self.weimer else -1

    @property
    def i_p(self) -> int:
        return self.core - 1 - self.n_oxygen if self.sigma_flux else -1

    @property
    def n_oxygen(self) -> int:
        """Ф23.AD's slots, after the batch's: `c_q`, then `d0`, `d2` and `ln tau_c`."""
        return int(self.oxygen_quiet) + 3 * int(self.oxygen_depletion)

    @property
    def i_quiet(self) -> int:
        """`c_q`; absent without the quiet level."""
        return self.core - self.n_oxygen if self.oxygen_quiet else -1

    @property
    def i_depletion(self) -> int:
        """`d0`, then `d2` and `ln tau_c`; absent without the depletion."""
        return self.core - 3 if self.oxygen_depletion else -1

    @property
    def n_helium(self) -> int:
        """R2 W4's helium slots, after the forms before it: `h0`, `h1`, `h2`, `hc`, `hs`; R2 W5's level, `h0`."""
        return 1 if self.helium == "level" else 5 * int(bool(self.helium))

    @property
    def i_helium(self) -> int:
        return self.core if self.helium else -1

    @property
    def i_q(self) -> int:
        """`q` of the shape that follows `T_inf`; absent without it."""
        return self.core + self.n_helium if self.sigma_temperature else -1

    @property
    def size(self) -> int:
        return self.core + self.n_helium + int(self.sigma_temperature)

    @property
    def core(self) -> int:
        """The slots of every form before R2 W4's, which keep their places."""
        return (
            self.n_oxygen
            + self.n_batch
            + self.n_latitude
            + self.i_scale
            + len(self.scaled)
            + int(self.free_sigma)
            + int(self.free_excess)
            + int(self.free_gain)
            + int(self.free_knee)
            + self.n_tail
        )


def flux_memory(daily: np.ndarray, tau: float) -> np.ndarray:
    """The daily F10.7 through `dG/dt = (F - G)/tau`, `F` held over each day and `G = F` on the first:
    `G1 = (1 - a) F + a G0`, `a = exp(-24 h / tau)`, `tau` in hours (`derivations/sdtm_flux_memory.mac`).
    As `tau -> 0`, `a` is 0 and the series is returned bit for bit."""
    a = np.exp(-24.0 / tau)
    out, _ = signal.lfilter([1.0 - a], [1.0, -a], daily, zi=[a * daily[0]])
    return out


def nitric_time(
    nitric: float, kn: float | None, flux: np.ndarray | None
) -> float | np.ndarray:
    """The nitric oxide's time on the driver's grid: `nitric`, or with `kn` that time at F10.7a 150 scaled by
    `(F10.7a/150)^-kn`, `flux` the 81-day flux held over each interval (`derivations/sdtm_nitric_flux.mac`)."""
    return nitric if kn is None else nitric * (flux / g.REFERENCE_F107) ** (-kn)


def cooling_grid(
    ap: np.ndarray,
    heating: float,
    nitric: float | np.ndarray,
    saturation: float,
    cadence: float,
    first: int,
    cap: float = np.inf,
    delta: float | np.ndarray = 0.0,
    substeps: int = 1,
) -> np.ndarray:
    """Heating with nitric-oxide cooling, on the driver's grid (`derivations/sdtm_no_cooling.mac`).

    `dD/dt = (H - D)/heating - D N/(heating saturation)`, `dN/dt = (H - N)/nitric`, `H` the driver
    held over each interval. `N` takes its exact step; `D` the exact step of the system with `N`
    frozen at its exact mean over the interval, whose local error starts at `h^3`. Element `i` is
    the state after interval `i`, the convention `storm_grid` has, so the same `interval` index
    reads it. Without cooling (`saturation` -> infinity) it is the unit-gain first-order filter;
    in steady state it is `H / (1 + H/saturation)`.

    A finite `cap` = `q` bounds the cooling: `N/saturation` becomes `(N/saturation)/(1 + N/(q
    saturation))`, the same below `q saturation` and at most `q` above it, so the steady state grows as
    `H/(1 + q)` instead of stopping at `saturation`. Refuted, not derived: the fit sends `q` to
    its 1e4 bound in every fold (`docs/verification.md` §10.27).

    A `delta` > 0 cools `D + delta` instead of `D`, Weimer's quiet offset: the step's target is
    `(H - delta c)/(1 + c)`, `c` the cooling factor, below zero where a quiet drive meets a high `N`
    (`derivations/sdtm_overcooling.mac` A). At 0 it is the shipped step bit for bit.

    `nitric` may be an array on the driver's grid, the time held over each interval
    (`derivations/sdtm_nitric_flux.mac`); a constant array is the scalar bit for bit. So may `delta`,
    held over each interval: Weimer's loss, whose offset moves with the flux (`derivations/sdtm_weimer_loss.mac`).

    `substeps` = k takes each interval as k frozen steps of `h/k`, the drive held: the error of the peak
    falls as `1/k^2`, to at most 0.40 % at k = 2 on the corpus's storms (`derivations/sdtm_no_step.mac`,
    `docs/verification.md` §10.41). k = 1 is the shipped step bit for bit.

    The recursion starts at `first` from rest; entries before it are zero and are never read.
    """
    h = cadence / 3600.0 / substeps
    times = np.broadcast_to(np.asarray(nitric, dtype=float), ap.shape)
    offsets = None if np.ndim(delta) == 0 else np.broadcast_to(delta, ap.shape)
    offset = float(delta) if offsets is None else 0.0
    decays = np.exp(-h / times)
    out = np.zeros(ap.size)
    d = n = 0.0
    mean_weights = times / h * (1.0 - decays)
    for i in range(first, ap.size):
        drive = ap[i]
        decay, mean_weight = decays[i], mean_weights[i]
        if offsets is not None:
            offset = offsets[i]
        for _ in range(substeps):
            n_mean = drive + (n - drive) * mean_weight
            cooling = n_mean / saturation / (1.0 + n_mean / (cap * saturation))
            rate = (1.0 + cooling) / heating
            target = (drive - offset * cooling) / (heating * rate)
            d = target + (d - target) * np.exp(-rate * h)
            n = drive + (n - drive) * decay
        out[i] = d
    return out


def linear_grid(
    ap: np.ndarray,
    heating: float,
    nitric: float,
    beta: float,
    cadence: float,
    first: int,
) -> np.ndarray:
    """The review's linear heating and cooling, `dD/dt = (H - D - beta N)/heating`, `dN/dt = (H - N)/nitric`.

    Exact for the driver held over each interval, `N` and `D` both (`derivations/sdtm_overcooling.mac`
    B): `D <- (1 - beta) H + (D - (1 - beta) H) e^(-h/heating) - beta (N - H) nitric phi`, with `phi =
    (e^(-h/nitric) - e^(-h/heating))/(nitric - heating)`, which is `h e^(-h/heating)/heating^2` where the
    two times meet. Its steady state `(1 - beta) H` has no saturation, and after a storm it undershoots
    below zero. Conventions as `cooling_grid`'s.
    """
    h = cadence / 3600.0
    slow, fast = np.exp(-h / nitric), np.exp(-h / heating)
    gap = nitric - heating
    phi = (slow - fast) / gap if abs(gap) > 1.0e-9 * heating else h * fast / heating**2
    out = np.zeros(ap.size)
    d = n = 0.0
    for i in range(first, ap.size):
        drive = ap[i]
        level = (1.0 - beta) * drive
        d = level + (d - level) * fast - beta * (n - drive) * nitric * phi
        n = drive + (n - drive) * slow
        out[i] = d
    return out


def mixed_cooling_grid(
    ap: np.ndarray,
    heating: float,
    nitric: float,
    saturation: float,
    mix: float,
    cadence: float,
    first: int,
) -> np.ndarray:
    """`cooling_grid` with the nitric oxide driven by `mix H + (1 - mix) D` rather than `H`.

    `dN/dt = (mix H + (1 - mix) D - N)/nitric`. At `mix = 1` it is `cooling_grid` bit for bit; at
    `mix = 0` the nitric oxide follows the response, and the steady state `D (1 + D/saturation) =
    H` grows as `sqrt(H saturation)` instead of stopping at `saturation`. The step is
    `cooling_grid`'s, with the drive of `N` frozen at the interval mean of `D` from the frozen-`N`
    step and the pair iterated once. Against RK4 on a two-day `ap` 300 storm at the shipped
    constants it errs by 0.46 % of the peak at `mix = 0` and 0.75 % at `mix = 0.5`, and at
    `mix = 1` by `cooling_grid`'s own 1.28 % (Maxima). Refuted, not derived: the fit sends `mix`
    to 1 in every fold, and fixed at 0 or 0.5 it leaves the largest storms' peaks where they
    were (`docs/verification.md` §10.30).
    """
    h = cadence / 3600.0
    decay = np.exp(-h / nitric)
    mean_weight = nitric / h * (1.0 - decay)
    out = np.zeros(ap.size)
    d = n = 0.0
    for i in range(first, ap.size):
        index = ap[i]
        d_mean = d
        for _ in range(2):
            drive = mix * index + (1.0 - mix) * d_mean
            n_mean = drive + (n - drive) * mean_weight
            rate = (1.0 + n_mean / saturation) / heating
            target = index / (heating * rate)
            relax = np.exp(-rate * h)
            d_mean = target + (d - target) * (1.0 - relax) / (rate * h)
        d = target + (d - target) * relax
        n = drive + (n - drive) * decay
        out[i] = d
    return out


def fast_grid(ap: np.ndarray, fast: float, cadence: float, first: int) -> np.ndarray:
    """The unit-gain first-order filter `dF/dt = (H - F)/fast`, `fast` in hours, on the ap grid.

    Its exact step for the driver held over each interval is the nitric-oxide step of
    `derivations/sdtm_no_cooling.mac` 1, with `fast` for `tn`. `--fast-heating` makes the storm
    state `(1 - w) D + w F`: the share `w` of the heating that reaches the density before the
    nitric oxide builds and is not cooled by it, so the steady state grows as `w H` past
    `cooling_grid`'s saturation. Conventions as `cooling_grid`'s. Refuted: the fit sends `fast`
    to its 0.25 h bound with `w` 0.004-0.014, and fixed at 1.5 h and 0.1 it leaves the largest
    storms' peaks where they were (`docs/verification.md` §10.30).
    """
    decay = np.exp(-cadence / 3600.0 / fast)
    out = np.zeros(ap.size)
    f = 0.0
    for i in range(first, ap.size):
        f = ap[i] + (f - ap[i]) * decay
        out[i] = f
    return out


class CorpusModel:
    """`ln rho` of the shipped form with one log scale per satellite; `sigma` fitted when `None`."""

    def __init__(
        self,
        arg: dict,
        sat: np.ndarray,
        train: tuple[str, ...],
        caps,
        ridge: float,
        sigma: float | None,
        cooling: bool | str = False,
        excess: float | str | None = None,
        gain: str | None = None,
        mix: float | str | None = None,
        fast: tuple[float, float] | str | None = None,
        wind: float | str | None = None,
        penalty_rows: np.ndarray | None = None,
        limit: str | None = None,
        scales: bool = True,
        composition: bool = False,
        delta: bool = False,
        linear: bool = False,
        nitric_flux: float | str | None = None,
        flux_memory: str | None = None,
        boundary_latitude: bool = False,
        substeps: int = 1,
        excess_window: str | None = None,
        kelvin: bool = False,
        weimer: bool = False,
        sigma_flux: bool = False,
        level: str | None = None,
        zero_scales: tuple[str, ...] = (),
        boundary_bound: float = 0.7,
        oxygen: str | None = None,
        helium: bool | str = False,
        sigma_temperature: bool = False,
        sigma_gradient: bool = False,
    ):
        """`penalty_rows` are the rows whose scale sets the ridge, every row when `None`; a harness
        that holds rows out passes the training rows, so that nothing of a test row reaches the fit
        (`tools/evaluate-sdtm.py`). `excess` saturates the daily flux excess: `None` keeps it linear, a number is a fixed
        scale `D`, `"fit"` fits `D` with the other nonlinear parameters. `gain`, with `kappa`
        fitted and `f` the 81-day flux regressor: `"amplitude"` multiplies every storm regressor by
        `exp(kappa f)`; `"input"` multiplies the storm state by it before the regressors are formed,
        so inside `a = ln(1 + storm/15)` it is a gain on a minor storm and a shift on a large one;
        `"input-knee"` is `"input"` with `exp(mu + kappa f)`, `mu` fitted too; `"input-power"` is
        `"input"` with `(F10.7a/150)^kappa`, flatter than `exp(kappa f)` at high flux. `mix`, with
        cooling, drives the nitric oxide by `mix H + (1 - mix) D`: `None` keeps `H`, a number is a
        fixed share, `"fit"` fits it in a fourth kernel slot. `fast`, with cooling: `None` has no
        fast mode, `(tau_f h, w)` a fixed one, `"fit"` fits both after the other kernel slots.
        `wind`, with cooling and an hourly driver: the drive is `(1 - share) ap60 + share N`, `N` in
        `arg["wind"]`; `None` has no solar wind, a number is a fixed share, `"fit"` fits it. `limit`,
        without cooling, mix, fast mode or wind, is one of `Packing.limit`'s rungs. `scales=False`
        fits no satellite a log scale of its own, so every satellite shares the field's level
        (`plans/17` Ф30.G). `composition`, `delta`, `linear` and `nitric_flux` add `Packing`'s rivals of
        those names; the last three each need the plain cooling, without a cap, mix or fast mode, and
        not each other. `nitric_flux` needs the 3-hourly driver's `arg["flux_grid"]`: `None` keeps the
        nitric oxide's time constant, a number holds `kn` there, `"fit"` fits it. `flux_memory` passes the
        daily F10.7 through `flux_memory`'s filter before it reaches `T_inf` (`plans/17` Ф23.L): `None` reads
        the day's own flux, `"heating"` filters it with the fitted heating time, so with cooling and no
        parameter added, and `"fit"` with a time of its own. `boundary_latitude` adds `Packing`'s
        latitude structure of the boundary's `ln rho` (`plans/17` Ф23.V), from `arg["harmonics"]`'s `Y10`
        and `Y20`, so at degree 2 or more.

        Ф23.AA's batch (`docs/sdtm-selection-ledger.md` R4): `substeps` takes the plain cooling's step in that
        many frozen sub-steps; `excess_window="fit"` splits the saturated excess at a fitted trailing window
        of `W` days; `kelvin` takes the storm out of the exponent and adds `D Theta` kelvins, so it needs caps
        without drivers 4-7 and no gain; `weimer`, with `kelvin`, cools `D + delta`, `delta = (T_g - eps)/theta_0`;
        `sigma_flux` makes the shape `sigma0 (F10.7a/150)^p`; `level="mean-goce300"` sets the level of a row
        whose satellite has no scale; `zero_scales` holds those satellites' scales at 0, as the reference's,
        and `boundary_bound` bounds the boundary's log scale.

        Ф23.AD's batch (`docs/sdtm-selection-ledger.md` R10): `oxygen` multiplies the boundary's atomic oxygen by
        `e^c`, `"quiet"` with `c = c_q`, `"depletion"` with `c = -S (d0 + d2 (sin^2 phi - 1/3))`, `"two-part"` with
        both; not with Ф23.J's `composition`, which moves the same oxygen.

        R2 W4's batch (`docs/sdtm-selection-ledger.md` R13, `derivations/sdtm_helium_shape.mac`): `helium` multiplies
        the boundary's helium by `e^c`, `c = h0 + h1 Y10 + h2 Y20 + Y10 (hc cos w + hs sin w)`, so at degree 2 or
        more; `sigma_temperature` makes the shape `sigma0 ((T_inf - T0)/600)^(-q)` at each row, on a fitted
        `sigma0`, not with the flux-dependent shape or the kelvin form.

        R2 W5's batch (`docs/sdtm-selection-ledger.md` R14, `derivations/sdtm_gradient_composition.mac`):
        `sigma_gradient` is that shape with `q` held at 1, MSIS's `sigma = T'(120 km)/(T_inf - T0)`, its `sigma0`
        bounded by `GRADIENT_BOUNDS`; `helium="level"` is helium's `h0` alone."""
        if limit is not None and (cooling or mix or fast or wind):
            raise ValueError(f"the {limit} rung has no cooling, mix, fast mode or wind")
        rivals = int(delta) + int(linear) + int(nitric_flux is not None)
        if rivals and (cooling is not True or mix or fast or rivals > 1):
            raise ValueError(
                "delta, linear and nitric_flux each need the plain cooling, alone"
            )
        if nitric_flux is not None and arg.get("flux_grid") is None:
            raise ValueError("nitric_flux needs the 3-hourly driver's flux grid")
        if flux_memory not in (None, "heating", "fit"):
            raise ValueError(
                f"flux_memory is None, 'heating' or 'fit', not {flux_memory!r}"
            )
        if flux_memory is not None and arg.get("f107_daily") is None:
            raise ValueError("flux_memory needs the daily F10.7 series")
        if flux_memory == "heating" and not cooling:
            raise ValueError(
                "the flux memory at the heating time needs the cooling's heating slot"
            )
        if boundary_latitude and arg["k"] < 9:
            raise ValueError(
                "the boundary's latitude structure needs degree-2 harmonics"
            )
        plain = cooling is True and not (mix or fast or wind or delta or linear)
        if substeps != 1 and not plain:
            raise ValueError("sub-steps are the plain cooling's step")
        if excess_window not in (None, "fit"):
            raise ValueError(f"excess_window is None or 'fit', not {excess_window!r}")
        if excess_window and (excess is None or arg.get("f107_daily") is None):
            raise ValueError(
                "the two-scale excess splits a saturated excess, on the daily F10.7"
            )
        mask = g.harmonic_mask(caps, arg["k"]).reshape(g.DRIVERS, arg["k"])
        if kelvin and (not plain or gain is not None or mask[STORM_COLUMNS].any()):
            raise ValueError(
                "the storm in kelvins needs the plain cooling, no gain and no storm driver in the exponent"
            )
        if weimer and not (kelvin and arg.get("flux_grid") is not None):
            raise ValueError(
                "Weimer's loss acts on the kelvin form, on the 3-hourly flux grid"
            )
        if sigma_flux and sigma is not None:
            raise ValueError("the flux-dependent shape scales a fitted sigma0")
        if level not in (None, "mean-goce300"):
            raise ValueError(f"level is None or 'mean-goce300', not {level!r}")
        if oxygen not in OXYGEN_FORMS:
            raise ValueError(f"oxygen is one of {OXYGEN_FORMS}, not {oxygen!r}")
        if oxygen is not None and composition:
            raise ValueError("Ф23.AD's oxygen and Ф23.J's composition move the same oxygen")
        if helium not in HELIUM_FORMS:
            raise ValueError(f"helium is one of {HELIUM_FORMS}, not {helium!r}")
        if helium is True and arg["k"] < 9:
            raise ValueError("helium's boundary structure needs degree-2 harmonics")
        if (sigma_temperature or sigma_gradient) and (sigma is not None or sigma_flux or kelvin):
            raise ValueError(
                "the shape that follows T_inf scales a fitted sigma0, alone, on the exponent's T_inf"
            )
        if sigma_temperature and sigma_gradient:
            raise ValueError("the gradient form holds the shape's q at 1; it does not fit it")
        self.a = arg
        self.sat = sat
        self.sigma = sigma
        self.excess_scale = excess if isinstance(excess, float) else None
        self.mix_share = mix if isinstance(mix, float) else None
        self.fast_mode = fast if isinstance(fast, tuple) else None
        self.wind_share = wind if isinstance(wind, float) else None
        self.held_kn = nitric_flux if isinstance(nitric_flux, float) else None
        self.memory_form = flux_memory
        self.substeps = substeps
        self.trained = train
        self.level = level
        self.boundary_bound = boundary_bound
        self.pairs = np.argwhere(mask)
        # The Y00 coefficients of drivers 0-2 (1, f, f^2): Weimer's loss reads the field's global quiet
        # temperature from them.
        self.quiet_global = [
            int(np.flatnonzero((self.pairs[:, 0] == d) & (self.pairs[:, 1] == 0))[0])
            for d in (0, 1, 2)
            if weimer
        ]
        if excess_window:
            # The daily F10.7's running sum, for the trailing means of `window_shift`; a row's own day is
            # the day after the `f107_index` it reads.
            self.daily_sum = np.concatenate([[0.0], np.cumsum(arg["f107_daily"])])
            self.row_day = arg["f107_index"] + 1
        self.pack = Packing(
            n_c=len(self.pairs),
            scaled=tuple(s for s in train[1:] if s not in zero_scales)
            if scales
            else (),
            free_sigma=sigma is None,
            cooling=bool(cooling),
            capped=cooling == "capped",
            mixed=mix == "fit",
            fast=fast == "fit",
            wind=wind == "fit",
            free_excess=excess == "fit",
            free_gain=gain is not None,
            free_knee=gain == "input-knee",
            delta=delta,
            linear=linear,
            nitric_flux=nitric_flux == "fit",
            flux_memory=flux_memory == "fit",
            composition=composition,
            boundary_latitude=boundary_latitude,
            window=excess_window == "fit",
            kelvin=kelvin,
            weimer=weimer,
            sigma_flux=sigma_flux,
            limit=limit,
            oxygen_quiet=oxygen in ("quiet", "two-part"),
            oxygen_depletion=oxygen in ("depletion", "two-part"),
            helium=helium,
            sigma_temperature=sigma_temperature,
            sigma_gradient=sigma_gradient,
        )
        self.gain_form = gain
        # 120 days before the first sample: the slowest admitted state (480 h) has forgotten its
        # start by e^-6 there.
        per_day = round(86_400.0 / arg["cadence"])
        self.first = max(int(arg["interval"].min()) - 120 * per_day, 0)
        self.indicator = (
            np.column_stack([(sat == s).astype(float) for s in self.pack.scaled])
            if self.pack.scaled
            else np.zeros((sat.size, 0))
        )
        omega = 2.0 * np.pi * arg["doy"] / 365.25
        y10 = arg["harmonics"][:, 1]
        self.latitude_terms = (
            np.column_stack(
                [arg["harmonics"][:, 4], y10 * np.cos(omega), y10 * np.sin(omega)]
            )
            if boundary_latitude
            else np.zeros((sat.size, 0))
        )
        # R2 W4's helium terms: Y00, Y10, Y20 and the annual Y10 (`derivations/sdtm_helium_shape.mac` 11-15).
        self.helium_terms = (
            np.column_stack(
                [
                    arg["harmonics"][:, 0],
                    y10,
                    arg["harmonics"][:, 4],
                    y10 * np.cos(omega),
                    y10 * np.sin(omega),
                ]
            )[:, : self.pack.n_helium]
            if helium
            else np.zeros((sat.size, 0))
        )
        self.ridge = ridge
        self.root_weight: np.ndarray | None = None
        """Per-row `sqrt(weight)` of the loss, or `None` for every row alike."""
        self._design_key: tuple[float | None, ...] | None = None
        self._design: np.ndarray | None = None
        self._depletion_key: tuple[float, ...] | None = None
        self._depletion: np.ndarray | None = None
        # Ф23.AD: `sin^2 phi - 1/3` from the basis's `Y10 = sqrt(3) sin phi`
        # (`derivations/sdtm_oxygen_two_part.mac` 4, 5).
        self.oxygen_weight = (
            arg["harmonics"][:, 1] ** 2 / 3.0 - 1.0 / 3.0
            if oxygen in ("depletion", "two-part")
            else None
        )
        reference = self.design(
            *(
                (
                    (6.0, 20.0, 0.3 if linear else 300.0)
                    + ((10.0,) if cooling == "capped" else ())
                    + ((0.5,) if mix == "fit" or wind == "fit" else ())
                    + ((2.0, 0.1) if fast == "fit" else ())
                )
                if cooling
                else (3.0 * 3600.0, 18.0 * 3600.0)
            ),
            excess=0.5 if self.pack.free_excess else self.excess_scale,
            gain=0.0 if gain else None,
            delta=10.0 if delta else None,
            kn=0.0 if nitric_flux == "fit" else self.held_kn,
            memory={"heating": 6.0, "fit": 24.0}.get(flux_memory or ""),
            window=WINDOW_START if excess_window else None,
            loss=(np.log(700.0), 0.0, 0.0, *WEIMER_START) if weimer else None,
        )
        if penalty_rows is not None:
            reference = reference[penalty_rows]
        self.penalty = np.sqrt(ridge) * np.sqrt(np.mean(reference**2, axis=0))
        self.penalty[0] = 0.0

    def shape(self, p: np.ndarray) -> float:
        return p[self.pack.i_sigma] * 1.0e-5 if self.sigma is None else self.sigma

    def kernel(self, p: np.ndarray) -> tuple[float, ...]:
        """`(onset s, recovery s)`, or with cooling `(heating h, nitric h, saturation ap)` and then
        `q` or `mix` where either is fitted."""
        pk = self.pack
        if pk.limit is not None:
            return tuple(float(np.exp(p[j])) for j in (pk.i_onset,)[: pk.n_kernel])
        if pk.cooling:
            slots = (pk.i_onset, pk.i_gap, pk.i_cool) + (
                (pk.i_cap,) if pk.capped else ((pk.i_mix,) if pk.mixed else ())
            )
            slots += (pk.i_wind,) if pk.wind else ()
            slots += (pk.i_fast, pk.i_fast + 1) if pk.fast else ()
            return tuple(float(np.exp(p[j])) for j in slots)
        onset = np.exp(p[pk.i_onset]) * 3600.0
        return onset, onset + np.exp(p[pk.i_gap]) * 3600.0

    def excess(self, p: np.ndarray) -> float | None:
        """The saturation scale `D` of the daily flux excess, or `None` where it is linear."""
        return (
            float(np.exp(p[self.pack.i_excess]))
            if self.pack.free_excess
            else self.excess_scale
        )

    def gain(self, p: np.ndarray) -> float | None:
        """`kappa` of the storm term's flux gain, or `None` where the term ignores the flux."""
        return float(p[self.pack.i_gain]) if self.pack.free_gain else None

    def _gain_argument(self, f107a: np.ndarray) -> np.ndarray:
        """`f`, or `ln(F10.7a/150)` for `"input-power"`, whose gain is `(F10.7a/150)^kappa`."""
        if self.gain_form == "input-power":
            return np.log(f107a / g.REFERENCE_F107)
        return (f107a - g.REFERENCE_F107) / g.F107_SCALE

    def delta(self, p: np.ndarray) -> float | None:
        """`delta`, the cooling's quiet offset in `ap` units, or `None` where the cooling has none."""
        return float(p[self.pack.i_delta]) if self.pack.delta else None

    def kn(self, p: np.ndarray) -> float | None:
        """`kn`, the nitric oxide's time's elasticity in the flux, fitted or held, or `None` where the
        time is constant."""
        return float(p[self.pack.i_kn]) if self.pack.nitric_flux else self.held_kn

    def memory(self, p: np.ndarray) -> float | None:
        """The flux memory's time in hours: the heating's, its own, or `None` without the memory."""
        if self.memory_form == "heating":
            return self.kernel(p)[0]
        return float(np.exp(p[self.pack.i_memory])) if self.pack.flux_memory else None

    def knee(self, p: np.ndarray) -> float | None:
        """`mu` of `exp(mu + kappa f)`, or `None` where the knee is held at `ln(1 + storm/15)`'s."""
        return float(p[self.pack.i_knee]) if self.pack.free_knee else None

    def window(self, p: np.ndarray) -> float | None:
        """The two-scale excess's trailing window in days, or `None` with the shipped excess."""
        return float(np.exp(p[self.pack.i_window])) if self.pack.window else None

    def loss(self, p: np.ndarray) -> tuple[float, ...] | None:
        """What Weimer's loss reads: the `Y00` coefficients of drivers 0-2, `theta_0` and `eps`; or `None`."""
        if not self.pack.weimer:
            return None
        return (
            *(float(p[j]) for j in self.quiet_global),
            float(p[self.pack.i_theta]),
            float(p[self.pack.i_eps]),
        )

    def design_at(self, p: np.ndarray) -> np.ndarray:
        """`design` at the nonlinear parameters `p` holds."""
        return self.design(
            *self.kernel(p),
            excess=self.excess(p),
            gain=self.gain(p),
            knee=self.knee(p),
            delta=self.delta(p),
            kn=self.kn(p),
            memory=self.memory(p),
            window=self.window(p),
            loss=self.loss(p),
        )

    def window_shift(self, window: float) -> np.ndarray:
        """`M_W - M81` on each row: the slow part of the two-scale excess, in sfu
        (`derivations/sdtm_two_scale_excess.mac`). `M_W` is the mean of the daily F10.7 held over the `W` days
        that end on the row's day, the oldest weighted `W - floor(W)`; at `W` = 81 it is 0 bit for bit."""
        c, j = self.daily_sum, self.row_day
        n = int(np.floor(window))
        whole = c[j + 1] - c[j + 1 - n]
        part = (window - n) * self.a["f107_daily"][j - n] if window > n else 0.0
        return (whole + part) / window - (c[j + 1] - c[j - 80]) / 81.0

    def level_offset(self, p: np.ndarray, index: np.ndarray) -> np.ndarray:
        """`level="mean-goce300"`: on rows whose satellite did not train, the mean of the training satellites'
        log scales, the reference's 0 among them, and GOCE's below 300 km where GOCE trained; 0 elsewhere."""
        pk = self.pack
        values = p[pk.i_scale : pk.i_scale + len(pk.scaled)]
        offset = np.full(index.size, values.sum() / len(self.trained))
        if "GO" in pk.scaled:
            below = self.a["zeta"][index] < ZETA_300
            offset[below] = values[pk.scaled.index("GO")]
        offset[np.isin(self.sat[index], self.trained)] = 0.0
        return offset

    def share(self, kernel: tuple[float, ...]) -> float | None:
        """The solar wind's share of the drive, or `None` without it."""
        return kernel[3] if self.pack.wind else self.wind_share

    def drive(self, kernel: tuple[float, ...]) -> np.ndarray:
        """The series the storm state integrates: the index, or `(1 - share) ap60 + share N`."""
        share = self.share(kernel)
        if share is None:
            return self.a["ap"]
        return (1.0 - share) * self.a["ap"] + share * self.a["wind"]

    def design(
        self,
        *kernel: float,
        excess: float | None = None,
        gain: float | None = None,
        knee: float | None = None,
        delta: float | None = None,
        kn: float | None = None,
        memory: float | None = None,
        window: float | None = None,
        loss: tuple[float, ...] | None = None,
    ) -> np.ndarray:
        key = (*kernel, excess, gain, knee, delta, kn, memory, window, loss)
        if self._design_key == key and self._design is not None:
            return self._design
        drive = self.drive(kernel)
        if self.pack.limit == "instant":
            grid = drive
        elif self.pack.limit == "first-order":
            grid = cooling_grid(
                drive, kernel[0], 1.0, np.inf, self.a["cadence"], self.first
            )
        elif self.pack.mixed or self.mix_share is not None:
            share = kernel[3] if self.pack.mixed else self.mix_share
            grid = mixed_cooling_grid(
                self.a["ap"], *kernel[:3], share, self.a["cadence"], self.first
            )
        elif self.pack.linear:
            grid = linear_grid(drive, *kernel[:3], self.a["cadence"], self.first)
        elif self.pack.cooling:
            nitric = nitric_time(kernel[1], kn, self.a["flux_grid"])
            grid = cooling_grid(
                drive,
                kernel[0],
                nitric,
                kernel[2],
                self.a["cadence"],
                self.first,
                cap=kernel[3] if self.pack.capped else np.inf,
                delta=delta or 0.0 if loss is None else self.weimer_delta(loss),
                substeps=self.substeps,
            )
        else:
            grid = g.storm_grid(self.a["ap"], *kernel, self.a["cadence"])
        if self.pack.fast or self.fast_mode is not None:
            fast, share = kernel[-2:] if self.pack.fast else self.fast_mode
            grid = (1.0 - share) * grid + share * fast_grid(
                self.a["ap"], fast, self.a["cadence"], self.first
            )
        storm = grid[self.a["interval"]]
        self.storm_rows = storm
        f107, f107a = self.field_flux(memory), self.a["f107a"]
        if excess is not None and window is not None:
            span = g.F107_SCALE * excess
            shift = self.window_shift(window)
            f107 = f107a + span * np.tanh((f107 - f107a - shift) / span) + shift
        elif excess is not None:
            span = g.F107_SCALE * excess
            f107 = f107a + span * np.tanh((f107 - f107a) / span)
        scale = (
            None
            if gain is None
            else np.exp((knee or 0.0) + gain * self._gain_argument(f107a))
        )
        if scale is not None and self.gain_form in (
            "input",
            "input-knee",
            "input-power",
        ):
            storm = storm * scale
        drivers = g.driver_matrix(f107, f107a, storm, self.a["doy"])
        if self.pack.delta or self.pack.linear:
            # These states go below zero, where `ln(1 + storm/15)` has no value: its odd extension
            # (`derivations/sdtm_overcooling.mac` A6-A9), the same above zero.
            a = np.sign(storm) * np.log1p(np.abs(storm) / g.REFERENCE_AP)
            drivers[:, STORM_COLUMNS[2]], drivers[:, STORM_COLUMNS[3]] = a, a * a
        if scale is not None and self.gain_form == "amplitude":
            drivers[:, STORM_COLUMNS] *= scale[:, None]
        out = np.empty((drivers.shape[0], len(self.pairs)))
        for j, (d, k) in enumerate(self.pairs):
            out[:, j] = drivers[:, d] * self.a["harmonics"][:, k]
        self._design_key, self._design = key, out
        return out

    def weimer_delta(self, loss: tuple[float, ...]) -> np.ndarray:
        """`delta = (T_g - eps)/theta_0` on the driver's grid, held over each interval: `T_g` the field's
        global quiet temperature at its `Y00` coefficients of 1, f and f^2 (`derivations/sdtm_weimer_loss.mac`)."""
        c0, c1, c2, theta0, eps = loss
        f = (self.a["flux_grid"] - g.REFERENCE_F107) / g.F107_SCALE
        quiet = g.BOUNDARY_TEMPERATURE + np.exp(
            np.clip(c0 + c1 * f + c2 * f * f, -50.0, 50.0)
        )
        return (quiet - eps) / theta0

    def field_flux(self, memory: float | None) -> np.ndarray:
        """The day before's flux `T_inf` reads before the excess saturates it: `arg["f107"]`, or with the
        memory the daily F10.7 through `flux_memory`'s filter at `memory` hours."""
        if memory is None:
            return self.a["f107"]
        return flux_memory(self.a["f107_daily"], memory)[self.a["f107_index"]]

    def temperature(
        self, p: np.ndarray, index: np.ndarray, design: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(T_inf, T_inf - T0 of the exponent alone)` on `index`, `design` at `p`: the second is what
        the coefficients move. The kelvin form reads `storm_rows`, which `design` set."""
        exponent = design[index] @ p[: self.pack.n_c]
        t_inf = g.BOUNDARY_TEMPERATURE + np.exp(np.clip(exponent, -50.0, 50.0))
        quiet = t_inf - g.BOUNDARY_TEMPERATURE
        if self.pack.kelvin:
            # `T0 + exp(E_q) + D Theta`, `Theta` at degree <= 1 (`derivations/sdtm_storm_kelvin.mac`); kept a
            # kelvin above the boundary, where a negative `Theta` term would end the profile.
            i = self.pack.i_theta
            theta = self.a["harmonics"][index, :4] @ p[i : i + 4]
            t_inf = np.maximum(
                t_inf + self.storm_rows[index] * theta, g.BOUNDARY_TEMPERATURE + 1.0
            )
        return t_inf, quiet

    def shape_rows(
        self, p: np.ndarray, index: np.ndarray, t_inf: np.ndarray | None = None
    ) -> float | np.ndarray:
        """The Bates shape on `index`: `shape(p)`, or `sigma0 (F10.7a/150)^p` with the flux-dependent one, or
        `sigma0 ((T_inf - T0)/600)^(-q)` with R2 W4's, which reads the rows' `t_inf`."""
        sigma = self.shape(p)
        if self.pack.sigma_flux:
            sigma = (
                sigma * (self.a["f107a"][index] / g.REFERENCE_F107) ** p[self.pack.i_p]
            )
        if self.pack.sigma_temperature or self.pack.sigma_gradient:
            if t_inf is None:
                raise ValueError("the shape that follows T_inf needs the rows' T_inf")
            sigma = sigma * (
                (t_inf - g.BOUNDARY_TEMPERATURE) / SIGMA_TEMPERATURE_REFERENCE
            ) ** (-self.exponent_q(p))
        return sigma

    def exponent_q(self, p: np.ndarray) -> float:
        """`q` of the shape that follows `T_inf`: fitted (R13), 1 in the gradient form (R14), 0 otherwise."""
        if self.pack.sigma_temperature:
            return float(p[self.pack.i_q])
        return 1.0 if self.pack.sigma_gradient else 0.0

    def helium(self, p: np.ndarray, index: np.ndarray) -> np.ndarray | None:
        """R2 W4's `c` of the boundary's helium on `index`, or `None` without it."""
        if not self.pack.helium:
            return None
        i = self.pack.i_helium
        return self.helium_terms[index] @ p[i : i + self.pack.n_helium]

    def score(self, p: np.ndarray, index: np.ndarray, design: np.ndarray | None = None):
        """`(ln(model/measured), d/d coefficients factor)` on `index`."""
        if design is None:
            design = self.design_at(p)
        t_inf, quiet = self.temperature(p, index, design)
        sigma = self.shape_rows(p, index, t_inf)
        oxygen, helium = self.oxygen(p, index), self.helium(p, index)
        ln_rho, d_ln = g.profile(t_inf, sigma, self.a["zeta"][index], oxygen, helium)
        scales = (
            self.indicator[index]
            @ p[self.pack.i_scale : self.pack.i_scale + len(self.pack.scaled)]
        )
        if self.pack.boundary_latitude:
            i = self.pack.i_latitude
            scales = scales + self.latitude_terms[index] @ p[i : i + 3]
        if self.level is not None:
            scales = scales + self.level_offset(p, index)
        residual = ln_rho + p[self.pack.i_boundary] + scales - self.a["ln_rho"][index]
        if self.pack.kelvin:
            return residual, d_ln * quiet
        if self.pack.sigma_temperature or self.pack.sigma_gradient:
            # sigma follows D = T_inf - T0 = e^E, so d ln rho/dE = D d_T ln rho - q sigma d_sigma ln rho
            # (`derivations/sdtm_helium_shape.mac` 8).
            d_sigma = profile_sigma(t_inf, sigma, self.a["zeta"][index], oxygen, helium)
            return residual, d_ln * quiet - self.exponent_q(p) * sigma * d_sigma
        return residual, d_ln * (t_inf - g.BOUNDARY_TEMPERATURE)

    def oxygen(self, p: np.ndarray, index: np.ndarray) -> np.ndarray | None:
        """`c` of the boundary's atomic oxygen on `index`, or `None` without the composition rival or Ф23.AD's
        oxygen."""
        pk = self.pack
        if pk.oxygen_quiet or pk.oxygen_depletion:
            return self.oxygen_two_part(p, index)
        if not pk.composition:
            return None
        quiet, depletion, tau = p[pk.i_oxygen : pk.i_oxygen + 3]
        key = (self.share(self.kernel(p)) or 0.0, float(tau))
        if self._depletion_key != key or self._depletion is None:
            state = fast_grid(
                self.drive(self.kernel(p)), np.exp(tau), self.a["cadence"], self.first
            )
            self._depletion_key = key
            self._depletion = np.log1p(state[self.a["interval"]] / 15.0)
        return quiet - depletion * self._depletion[index]

    def depletion_state(self, p: np.ndarray, tau: float) -> np.ndarray:
        """`S = ln(1 + X/15)` on every row, `X` the drive through `fast_grid`'s filter with `tau` hours, from 0 at
        `first`; cached on the drive's share and `tau`."""
        key = (self.share(self.kernel(p)) or 0.0, float(tau))
        if self._depletion_key != key or self._depletion is None:
            state = fast_grid(
                self.drive(self.kernel(p)), tau, self.a["cadence"], self.first
            )
            self._depletion_key = key
            self._depletion = np.log1p(state[self.a["interval"]] / 15.0)
        return self._depletion

    def oxygen_two_part(self, p: np.ndarray, index: np.ndarray) -> np.ndarray:
        """Ф23.AD's `c = c_q - S (d0 + d2 (sin^2 phi - 1/3))` on `index`, each part 0 where the form lacks it."""
        pk = self.pack
        c = np.full(index.size, p[pk.i_quiet] if pk.oxygen_quiet else 0.0)
        if pk.oxygen_depletion:
            d0, d2, tau = p[pk.i_depletion : pk.i_depletion + 3]
            state = self.depletion_state(p, np.exp(tau))[index]
            c = c - state * (d0 + d2 * self.oxygen_weight[index])
        return c

    def residual(self, p: np.ndarray, index: np.ndarray) -> np.ndarray:
        r, _ = self.score(p, index)
        if self.root_weight is not None:
            r = r * self.root_weight[index]
        return np.concatenate(
            [r, np.sqrt(index.size) * self.penalty * p[: self.pack.n_c]]
        )

    def jacobian(self, p: np.ndarray, index: np.ndarray) -> np.ndarray:
        n, pk = index.size, self.pack
        out = np.zeros((n + pk.n_c, pk.size))
        design = self.design_at(p)
        base, chain = self.score(p, index, design)
        out[:n, : pk.n_c] = design[index] * chain[:, None]
        out[:n, pk.i_boundary] = 1.0
        out[:n, pk.i_scale : pk.i_scale + len(pk.scaled)] = self.indicator[index]
        if pk.boundary_latitude:
            out[:n, pk.i_latitude : pk.i_latitude + 3] = self.latitude_terms[index]
        step = 1.0e-4
        slots = (pk.i_onset, pk.i_gap)[: pk.n_kernel] + (
            (pk.i_cool,) if pk.cooling else ()
        )
        slots += (pk.i_cap,) if pk.capped else ()
        slots += (pk.i_mix,) if pk.mixed else ()
        slots += (pk.i_wind,) if pk.wind else ()
        slots += (pk.i_fast, pk.i_fast + 1) if pk.fast else ()
        slots += (pk.i_sigma,) if pk.free_sigma else ()
        slots += (pk.i_excess,) if pk.free_excess else ()
        slots += (pk.i_gain,) if pk.free_gain else ()
        slots += (pk.i_knee,) if pk.free_knee else ()
        slots += tuple(range(pk.i_oxygen, pk.i_oxygen + 3)) if pk.composition else ()
        slots += (pk.i_delta,) if pk.delta else ()
        slots += (pk.i_kn,) if pk.nitric_flux else ()
        slots += (pk.i_memory,) if pk.flux_memory else ()
        slots += (pk.i_window,) if pk.window else ()
        slots += tuple(range(pk.i_theta, pk.i_theta + 4)) if pk.kelvin else ()
        # Weimer's loss reads three quiet coefficients, so their columns carry the state's path too.
        slots += (pk.i_eps, *self.quiet_global) if pk.weimer else ()
        slots += (pk.i_p,) if pk.sigma_flux else ()
        slots += (pk.i_quiet,) if pk.oxygen_quiet else ()
        slots += tuple(range(pk.i_helium, pk.i_helium + pk.n_helium)) if pk.helium else ()
        slots += (pk.i_q,) if pk.sigma_temperature else ()
        slots += (
            tuple(range(pk.i_depletion, pk.i_depletion + 3))
            if pk.oxygen_depletion
            else ()
        )
        for j in slots:
            shifted = p.copy()
            shifted[j] += step
            out[:n, j] = (self.score(shifted, index)[0] - base) / step
        if self.root_weight is not None:
            out[:n] *= self.root_weight[index][:, None]
        # restore the cache to the unshifted kernel
        self.design_at(p)
        out[n:, : pk.n_c] = np.diag(np.sqrt(n) * self.penalty)
        return out

    def start_and_bounds(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The fit's start and its lower and upper bounds, one per parameter (R13's check A reads them)."""
        pk = self.pack
        start = np.zeros(pk.size)
        start[0] = np.log(700.0)
        lower, upper = np.full(pk.size, -np.inf), np.full(pk.size, np.inf)
        if pk.limit == "first-order":
            # The cooling's heating bounds, which this rung is the limit of.
            start[pk.i_onset] = np.log(6.0)
            lower[pk.i_onset], upper[pk.i_onset] = np.log(0.5), np.log(72.0)
        elif pk.limit == "instant":
            pass
        elif pk.cooling:
            # Heating 0.5-72 h and nitric oxide 1-480 h, in hours; the saturation from 5 ap, where
            # cooling halves the response of a minor storm, to 1e5, where there is none.
            start[pk.i_onset], start[pk.i_gap], start[pk.i_cool] = np.log(
                [6.0, 20.0, 300.0]
            )
            lower[pk.i_onset], upper[pk.i_onset] = np.log(0.5), np.log(72.0)
            lower[pk.i_gap], upper[pk.i_gap] = np.log(1.0), np.log(480.0)
            lower[pk.i_cool], upper[pk.i_cool] = np.log(5.0), np.log(1.0e5)
            if pk.linear:
                # beta from a cooling that is a sign to one that takes 99 % of the drive.
                start[pk.i_cool] = np.log(0.3)
                lower[pk.i_cool], upper[pk.i_cool] = np.log(1.0e-3), np.log(0.99)
        else:
            start[pk.i_onset], start[pk.i_gap] = np.log(3.0), np.log(15.0)
            lower[pk.i_onset], upper[pk.i_onset] = np.log(1.0 / 60.0), np.log(12.0)
            lower[pk.i_gap], upper[pk.i_gap] = np.log(1.0), np.log(72.0)
        if pk.capped:
            # From cooling that at most doubles the decay rate to one that is never reached.
            start[pk.i_cap] = np.log(10.0)
            lower[pk.i_cap], upper[pk.i_cap] = np.log(1.0), np.log(1.0e4)
        if pk.mixed:
            # From a drive that is almost all response to the shipped one, all index.
            start[pk.i_mix] = np.log(0.5)
            lower[pk.i_mix], upper[pk.i_mix] = np.log(1.0e-3), 0.0
        if pk.wind:
            # From a drive that is almost all ap60 to one that is all solar wind.
            start[pk.i_wind] = np.log(0.5)
            lower[pk.i_wind], upper[pk.i_wind] = np.log(1.0e-3), 0.0
        if pk.fast:
            # Faster than a 3 h interval to a quarter day; a share from none to half the heating.
            start[pk.i_fast], start[pk.i_fast + 1] = np.log(2.0), np.log(0.1)
            lower[pk.i_fast], upper[pk.i_fast] = np.log(0.25), np.log(12.0)
            lower[pk.i_fast + 1], upper[pk.i_fast + 1] = np.log(1.0e-3), np.log(0.5)
        lower[pk.i_boundary] = -self.boundary_bound
        upper[pk.i_boundary] = self.boundary_bound
        if pk.window:
            # From a day to the shipped 81, which is the form without the slow part.
            start[pk.i_window] = np.log(WINDOW_START)
            lower[pk.i_window], upper[pk.i_window] = 0.0, np.log(81.0)
        if pk.kelvin:
            # Kelvins per ap of storm state: the global part positive, the degree-1 parts either way.
            i = pk.i_theta
            start[i] = WEIMER_START[0]
            lower[i : i + 4] = 1.0e-3, -50.0, -50.0, -50.0
            upper[i : i + 4] = 50.0
        if pk.weimer:
            # From the boundary's temperature to well above any quiet one.
            start[pk.i_eps] = WEIMER_START[1]
            lower[pk.i_eps], upper[pk.i_eps] = g.BOUNDARY_TEMPERATURE, 2000.0
        if pk.sigma_flux:
            lower[pk.i_p], upper[pk.i_p] = -3.0, 3.0
        if pk.helium:
            h = slice(pk.i_helium, pk.i_helium + pk.n_helium)
            lower[h], upper[h] = HELIUM_BOUNDS
        if pk.sigma_temperature:
            lower[pk.i_q], upper[pk.i_q] = SIGMA_TEMPERATURE_BOUNDS
        # The accelerometer-to-accelerometer and accelerometer-to-POD scales, bounded as
        # `gen_sdtm_coefficients.fit` bounds its one mission scale and for the same reason.
        scales = slice(pk.i_scale, pk.i_scale + len(pk.scaled))
        lower[scales], upper[scales] = -0.3, 0.3
        if pk.free_sigma:
            start[pk.i_sigma] = 2.0
            lower[pk.i_sigma], upper[pk.i_sigma] = 0.5, 6.0
            if pk.sigma_gradient:
                # sigma0 = T'(120 km)/600 K in 1e-5/m: a gradient in K/km over 6 (ledger R14); 2 is 12 K/km.
                lower[pk.i_sigma], upper[pk.i_sigma] = (b / 6.0 for b in GRADIENT_BOUNDS)
        if pk.free_excess:
            # 2 to 1000 sfu: from a term that is a sign to one that is linear across the corpus.
            start[pk.i_excess] = np.log(0.5)
            lower[pk.i_excess], upper[pk.i_excess] = np.log(0.02), np.log(10.0)
        if pk.free_gain:
            # A factor e^3 either way across one unit of f, 100 sfu of the 81-day mean.
            lower[pk.i_gain], upper[pk.i_gain] = -3.0, 3.0
        if pk.free_knee:
            lower[pk.i_knee], upper[pk.i_knee] = -3.0, 3.0
        if pk.composition:
            # Oxygen from e^-1 to e^1.5 of the boundary's, GOLD's column ratio at c = 0.76
            # (`derivations/sdtm_composition.mac`); a storm term of either sign up to one e-fold per unit
            # of `ln(1 + X/15)`, which is 3 at ap 300; its time from a heating's 3 h to 20 days. The
            # term starts away from 0 so that `tau_c` has a gradient.
            o = pk.i_oxygen
            start[o : o + 3] = 0.0, 0.05, np.log(24.0)
            lower[o : o + 3] = -1.0, -1.0, np.log(3.0)
            upper[o : o + 3] = 1.5, 1.0, np.log(480.0)
        if pk.oxygen_quiet:
            lower[pk.i_quiet], upper[pk.i_quiet] = OXYGEN_QUIET_BOUNDS
        if pk.oxygen_depletion:
            o = pk.i_depletion
            start[o : o + 3] = OXYGEN_DEPLETION_START
            lower[o : o + 3], upper[o : o + 3] = OXYGEN_DEPLETION_BOUNDS
        if pk.nitric_flux:
            # The time from e^-1 to e^3 per unit of ln(F10.7a/150); Wang et al.'s 3-4 between 70 and 200
            # sfu is 1.05-1.32 (`derivations/sdtm_nitric_flux.mac`). The shipped constant time starts it.
            lower[pk.i_kn], upper[pk.i_kn] = -1.0, 3.0
        if pk.flux_memory:
            # From an hour, the day's own flux, to a month; a day starts it.
            start[pk.i_memory] = np.log(24.0)
            lower[pk.i_memory], upper[pk.i_memory] = np.log(1.0), np.log(720.0)
        if pk.delta:
            # From the shipped cooling, 0, to an offset well past any saturation level the fit has found.
            start[pk.i_delta] = 10.0
            lower[pk.i_delta], upper[pk.i_delta] = 0.0, 2000.0
        return start, lower, upper

    def fit(self, index: np.ndarray) -> np.ndarray:
        pk = self.pack
        start, lower, upper = self.start_and_bounds()
        out = least_squares(
            self.residual,
            start,
            jac=self.jacobian,
            args=(index,),
            bounds=(lower, upper),
            x_scale="jac",
            max_nfev=80,
            verbose=0,
        )
        if pk.wind or self.wind_share is not None:
            # With the solar wind in the drive a second basin, nitric oxide at its 1 h bound and
            # a training cost 1.2 % higher, catches the start above in one fold of five
            # (`docs/verification.md` §10.31): start again from the shipped field's kernel and
            # keep the lower cost.
            start = start.copy()
            start[[pk.i_onset, pk.i_gap, pk.i_cool]] = np.log(shipped_kernel())
            again = least_squares(
                self.residual,
                start,
                jac=self.jacobian,
                args=(index,),
                bounds=(lower, upper),
                x_scale="jac",
                max_nfev=80,
                verbose=0,
            )
            if again.cost < out.cost:
                out = again
        return out.x


def truncated_cooling(
    ap: np.ndarray,
    heating: float,
    nitric: float | np.ndarray,
    saturation: float,
    cadence: float,
    ends: np.ndarray,
    length: int,
    substeps: int = 1,
) -> np.ndarray:
    """`NitricOxideCooling::response` over the `length` intervals ending at each of `ends`.

    The Rust's convention, not `cooling_grid`'s: each window starts in steady state at its own first
    value instead of from rest far back, so the difference between the two is what a finite history
    costs. `nitric` and `substeps` are `cooling_grid`'s: an array on the driver's grid is the time held
    over each interval, and a constant array is the scalar bit for bit.
    """
    start = ends - length + 1
    h = cadence / 3600.0 / substeps
    times = np.broadcast_to(np.asarray(nitric, dtype=float), ap.shape)
    decays = np.exp(-h / times)
    mean_weights = times / h * (1.0 - decays)
    first = ap[start]
    d, n = first / (1.0 + first / saturation), first.copy()
    for j in range(length):
        here = start + j
        drive, decay, mean_weight = ap[here], decays[here], mean_weights[here]
        for _ in range(substeps):
            n_mean = drive + (n - drive) * mean_weight
            rate = (1.0 + n_mean / saturation) / heating
            target = drive / (heating * rate)
            d = target + (d - target) * np.exp(-rate * h)
            n = drive + (n - drive) * decay
    return d


def history_length(model: CorpusModel, p: np.ndarray) -> tuple[int, float]:
    """The shortest whole-day history whose response is within `HISTORY_TOLERANCE` of the fit's own.

    Scored on every interval of the drive's cadence from the corpus's first row to its last,
    against `cooling_grid` warmed up from rest 120 days before the first, with the fit's own nitric-oxide
    time and steps. With a storm gain the regressors read the gained driver, so the change is scaled by
    the largest gain any corpus row has. Returns the length in intervals.
    """
    kernel = model.kernel(p)
    heating, saturation = kernel[0], kernel[2]
    nitric = nitric_time(kernel[1], model.kn(p), model.a.get("flux_grid"))
    gain = model.gain(p)
    largest = (
        1.0
        if gain is None
        else float(np.exp(gain * model._gain_argument(model.a["f107a"])).max())
    )
    drive, cadence = model.drive(kernel), model.a["cadence"]
    per_day = round(86_400.0 / cadence)
    reference = cooling_grid(
        drive,
        heating,
        nitric,
        saturation,
        cadence,
        model.first,
        substeps=model.substeps,
    )
    interval = model.a["interval"]
    ends = np.arange(int(interval.min()), int(interval.max()) + 1)
    for days in range(1, 61):
        truncated = truncated_cooling(
            drive,
            heating,
            nitric,
            saturation,
            cadence,
            ends,
            per_day * days,
            model.substeps,
        )
        worst = largest * float(np.abs(truncated - reference[ends]).max())
        print(
            f"  history {days:2d} d: worst storm-driver change {worst:.3g} ap",
            flush=True,
        )
        if worst < HISTORY_TOLERANCE:
            return per_day * days, worst
    sys.exit("no history up to 60 days reaches HISTORY_TOLERANCE")


def wind_note(wind_map: CouplingMap, share: float) -> list[str]:
    """The solar-wind field's header lines: its drive, and the attribution its map's sources ask."""
    return [
        f"It runs hourly on (1 - s) ap60 + s N, s = {share:.3f} fitted (`DRIVE`): GFZ's ap60, and N",
        "Newell et al. (2007)'s coupling of NASA's OMNI solar wind on ap60's scale, by a table whose",
        f"{wind_map.coupling.size} knots are read off the {wind_map.hours} hours both series have, "
        f"{wind_map.first:%Y-%m-%dT%H} to",
        f"{wind_map.last:%Y-%m-%dT%H}: OMNI from NASA/GSFC's SPDF, CC0 1.0 (King & Papitashvili 2005,",
        "doi:10.1029/2004JA010649), and ap60 from GFZ Helmholtz Centre for Geosciences, CC BY 4.0",
        "(Matzka et al. 2024, doi:10.5880/Hpo.0003), which is the attribution that licence asks of",
        "adapted material. An hour without the solar wind takes its ap60.",
    ]


def drive_rs(wind_map: CouplingMap, share: float) -> str:
    """`KNOTS` and `DRIVE` for `solar_wind_coefficients.rs`."""

    def rows(values: np.ndarray, per_line: int) -> str:
        return "".join(
            "            "
            + ", ".join(g.literal(v) for v in values[i : i + per_line])
            + ",\n"
            for i in range(0, values.size, per_line)
        )

    return (
        "/// Number of knots in [`DRIVE`]'s coupling map.\n"
        f"pub const KNOTS: usize = {wind_map.coupling.size};\n\n"
        "/// How [`FIELD`]'s storm state is driven: hourly, by `(1 - share) ap60 + share N` with `N` the\n"
        "/// solar-wind coupling on `ap60`'s scale, and by `ap60` alone in an hour without the solar\n"
        "/// wind. Built by the unchecked constructors for the reason [`FIELD`] is;\n"
        "/// `sdtm_solar_wind_reference.rs` puts the literals through `CouplingMap::new` and\n"
        "/// `SolarWindDrive::new`.\n"
        "#[rustfmt::skip]\n"
        "pub const DRIVE: SolarWindDrive<KNOTS> = SolarWindDrive::from_fitted(\n"
        f"    {g.literal(share)},\n"
        "    CouplingMap::from_fitted(\n"
        "        [\n" + rows(wind_map.coupling, 4) + "        ],\n"
        "        [\n" + rows(wind_map.ap60, 12) + "        ],\n"
        "    ),\n"
        ");\n\n"
    )


def synthetic_hours(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(ap60, speed km/s, By nT, Bz nT)` over `n` hours: a minor storm, a major one peaking 36 h
    before the end, and the cases `sdtm::SolarWindDrive` and `sdtm::CouplingMap` branch on.

    Closed-form rather than measured, so the fixture carries nothing of OMNI's or GFZ's: gaps of a
    day, of four hours and of one (all three values NaN), a northward field with `By = 0` and a zero
    field (coupling zero, below the first knot), the clock angle at `-pi/2` and at `pi`, and a coupling
    above the last knot.
    """
    t = np.arange(n, dtype=float)
    major = np.exp(-0.5 * ((t - (n - 36)) / 10.0) ** 2)
    minor = np.exp(-0.5 * ((t - n / 2) / 6.0) ** 2)
    ap60 = np.round(2.0 + 300.0 * major + 60.0 * minor)
    speed = (
        350.0 + 450.0 * major + 120.0 * minor + 15.0 * np.sin(2.0 * np.pi * t / 29.0)
    )
    transverse = 3.0 + 35.0 * major + 8.0 * minor
    clock = 2.0 * np.pi * t / 41.0 + np.pi * major
    by, bz = transverse * np.sin(clock), transverse * np.cos(clock)
    for hour, (v, y, z) in {
        n - 30: (1100.0, 0.0, -50.0),
        n - 10: (400.0, 0.0, 5.0),
        n - 9: (400.0, 0.0, 0.0),
        n - 8: (500.0, -6.0, 0.0),
        n - 7: (500.0, 0.0, -6.0),
    }.items():
        speed[hour], by[hour], bz[hour] = v, y, z
    for gap in (np.arange(100, 124), np.arange(n - 40, n - 36), np.array([n - 20])):
        speed[gap] = by[gap] = bz[gap] = np.nan
    return ap60, speed, by, bz


def synthetic_intervals(days: int) -> tuple[np.ndarray, np.ndarray]:
    """`(ap, F10.7a)` over `days` days of 3-hour intervals: a minor storm, a major one peaking 36 h before the
    end, and the 81-day flux rising from 65 to 250 sfu, held over each day's eight intervals as the corpus
    grid holds it, so the nitric oxide's time spans the factor 5 it has between solar minimum and maximum.
    Closed-form rather than measured: the fixture carries nothing of GFZ's or of the flux's publishers'.
    """
    n = 8 * days
    t = np.arange(n, dtype=float)
    major = np.exp(-0.5 * ((t - (n - 12)) / 4.0) ** 2)
    minor = np.exp(-0.5 * ((t - n / 2) / 3.0) ** 2)
    ap = np.round(4.0 + 300.0 * major + 80.0 * minor)
    rise = 0.5 - 0.5 * np.cos(np.pi * np.arange(days) / (days - 1))
    f107a = np.repeat(np.round(65.0 + 185.0 * rise, 1), 8)
    return ap, f107a


def emit_intervals(
    heating: float,
    nitric: float,
    saturation: float,
    kn: float | None,
    substeps: int,
    history: int,
) -> None:
    """The 3-hourly field's storm fixture: `synthetic_intervals` through `truncated_cooling`, with the field's
    nitric-oxide time and steps, over each `history`-interval window that ends in the last 48."""
    ap, f107a = synthetic_intervals(history // 8 + 6)
    ends = np.arange(history - 1, ap.size)
    storm = np.full(ap.size, np.nan)
    storm[ends] = truncated_cooling(
        ap,
        heating,
        nitric_time(nitric, kn, f107a),
        saturation,
        g.AP_CADENCE,
        ends,
        history,
        substeps,
    )
    lines = [
        "# SDTM-1 storm-state reference -- generated by tools/fit-sdtm-corpus.py.",
        "# Closed-form synthetic intervals (`synthetic_intervals`), not measured data; `storm` is the",
        f"# driver over the {history} intervals ending at the row, NaN before the first full window.",
        "# ap,f107a,storm",
    ]
    for row in zip(ap, f107a, storm, strict=True):
        lines.append(",".join("NaN" if np.isnan(x) else g.literal(x) for x in row))
    OUT_FIXTURE_INTERVALS.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_FIXTURE_INTERVALS.relative_to(g.ROOT)} ({ap.size} intervals)")


def emit_hours(model: CorpusModel, kernel: tuple[float, ...], history: int) -> None:
    """The solar-wind field's hourly fixture: `synthetic_hours` through `newell_coupling`, the map,
    the drive, and `truncated_cooling` over each `history`-hour window that ends in the last 48."""
    share, wind_map = model.share(kernel), model.a["wind_map"]
    ap60, speed, by, bz = synthetic_hours(history + 48)
    coupling = newell_coupling(speed, by, bz)
    present = np.isfinite(coupling)
    drive = np.where(present, (1.0 - share) * ap60 + share * wind_map(coupling), ap60)
    ends = np.arange(history - 1, ap60.size)
    storm = np.full(ap60.size, np.nan)
    storm[ends] = truncated_cooling(drive, *kernel[:3], 3600.0, ends, history)
    lines = [
        "# SDTM-1 solar-wind field hourly reference -- generated by tools/fit-sdtm-corpus.py.",
        "# Closed-form synthetic hours (`synthetic_hours`), not measured data. NaN marks an hour without",
        f"# the solar wind; `storm` is the driver over the {history} hours ending at the row.",
        "# ap60,speed_km_s,by_nT,bz_nT,coupling,drive,storm",
    ]
    for row in zip(ap60, speed, by, bz, coupling, drive, storm, strict=True):
        lines.append(",".join("NaN" if np.isnan(x) else g.literal(x) for x in row))
    OUT_FIXTURE_HOURS.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_FIXTURE_HOURS.relative_to(g.ROOT)} ({ap60.size} hours)")


def emit(
    model: CorpusModel,
    p: np.ndarray,
    rows: pl.DataFrame,
    argument: argparse.Namespace,
    held: np.ndarray,
) -> None:
    """Write the shipped field and the fixture: `p` fitted on every satellite, `held` the residual
    each row had in the fold that held its family out. With the solar wind in the drive the field
    is the solar-wind one, and `emit_hours` writes its hourly fixture beside it."""
    pk, arg = model.pack, model.a
    kernel = model.kernel(p)
    heating, nitric, saturation = kernel[:3]
    share = model.share(kernel)
    out_rs, out_fixture = (
        (OUT_RS, OUT_FIXTURE) if share is None else (OUT_RS_WIND, OUT_FIXTURE_WIND)
    )
    kn = model.kn(p)
    grid = np.zeros((g.DRIVERS, arg["k"]))
    for (d, k), c in zip(model.pairs, p[: pk.n_c], strict=True):
        grid[d, k] = c
    design = model.design_at(p)
    storm = model.storm_rows
    f107a = arg["f107a"]

    sigma, count = g.uncertainty(held, f107a, storm)
    if not (count > 0).all():
        sys.exit(f"an uncertainty cell has no held-out rows: {count}")
    cells = g.regime(f107a, storm)
    family = rows["family"].to_numpy()
    coverage = {}
    covered = np.zeros(len(held), dtype=bool)
    for fam in sorted(set(family)):
        here = family == fam
        table, _ = g.uncertainty(held[~here], f107a[~here], storm[~here])
        covered[here] = np.abs(held[here]) <= g.NORMAL_90 * table[cells[here]]
        coverage[fam] = 100.0 * float(covered[here].mean())
        print(
            f"  the 90 % interval built without {fam} covers {coverage[fam]:.1f} % of it"
        )
    # The table's claim is per regime, so it is checked per regime too: a pooled family figure can
    # hide one cell, and one family's cell is the floor a single campaign cell is held to.
    for c in range(len(sigma)):
        cell = cells == c
        worst = min(covered[cell & (family == f)].mean() for f in set(family[cell]))
        print(
            f"  regime {c}: held out, the 90 % interval covers {100.0 * covered[cell].mean():.1f} %"
            f" of {cell.sum()} rows, {100.0 * worst:.1f} % of its worst family"
        )
    history, worst = history_length(model, p)
    terms = g.uncertainty_terms(
        rows["altitude"].to_numpy(),
        rows["latitude"].to_numpy(),
        rows["lst"].to_numpy(),
        f107a,
        storm,
    )
    beta = g.fit_log_sigma(terms, held) if share is None else None

    scales = p[pk.i_scale : pk.i_scale + len(pk.scaled)]
    boundary = p[pk.i_boundary]
    at_bound = " (on its bound)" if abs(abs(boundary) - 0.7) < 1e-9 else ""
    note = [
        f"Fitted {dt.date.today():%Y-%m-%d} by `tools/fit-sdtm-corpus.py` on {len(rows)} rows,",
        f"every {argument.step}th of the TU Delft v02 corpus (`docs/verification.md` §10.20):",
        "CHAMP, GRACE A/B, GOCE, GRACE-FO C and Swarm A/B/C, "
        f"{rows['t'].min():%Y-%m} to {rows['t'].max():%Y-%m}, from TU Delft,",
        "Siemes et al. (2023), CC BY 4.0 -- which is the attribution that licence asks of adapted",
        "material, and `docs/provenance.md` (`sdtm-reference`) is the rest of it.",
        "",
        f"Degree {argument.degree}, harmonic caps `{argument.caps}`: {pk.n_c} of the "
        f"{g.DRIVERS * arg['k']} possible",
        f"coefficients, ridge {argument.ridge:g}, the Bates shape fitted, the boundary scale fitted"
        f"{at_bound}.",
        "The storm driver is heating with nitric-oxide cooling (`derivations/sdtm_no_cooling.mac`).",
        *(
            []
            if kn is None
            else [
                f"The nitric oxide's time scales as (F10.7a/150)^-kn, kn = {kn:.4f} held at Wang et al.'s ratio",
                "(`derivations/sdtm_nitric_flux.mac`), Ф23.AA's selection (`docs/verification.md` §10.63).",
            ]
        ),
        *(
            []
            if model.substeps == 1
            else [
                f"Each interval is {model.substeps} frozen steps (`derivations/sdtm_no_step.mac`)."
            ]
        ),
        *([] if share is None else wind_note(model.a["wind_map"], share)),
        *(
            [
                "The daily flux excess saturates as D tanh(d/D), D fitted "
                "(`derivations/sdtm_flux_excess.mac`)."
            ]
            if model.excess(p) is not None
            else []
        ),
        *(
            [
                "The storm driver scales as (F10.7a/150)^kappa, kappa fitted "
                "(`derivations/sdtm_storm_gain.mac`)."
            ]
            if model.gain(p) is not None
            else []
        ),
        f"Held out by mission family, MAPE {g.mape(held):.1f} % pooled.",
        "",
        "The uncertainty table below is that held-out residual's spread about zero, per regime. A",
        "table built without one family's rows has a 90 % interval that covers, of that family:",
        *(f"{k} {v:.1f} %," for k, v in coverage.items()),
    ]
    satellite_rows = "".join(
        f'    ("{NAME[s]}", {g.literal(v)}),\n'
        for s, v in zip(pk.scaled, scales, strict=True)
    )
    rows_rs = ["    [" + ", ".join(g.literal(c) for c in row) + "]," for row in grid]
    out_rs.write_text(
        (
            "//! Fitted SDTM-1 coefficients -- generated by `tools/fit-sdtm-corpus.py`, do not edit.\n"
            if share is None
            else "//! Fitted SDTM-1 solar-wind field -- generated by `tools/fit-sdtm-corpus.py`, do not "
            "edit.\n"
        )
        + "//!\n"
        + "".join(f"//! {line}\n".replace("//! \n", "//!\n") for line in note)
        + (
            "//!\n"
            "//! The fit's own verdict, the folds it was scored on and what it does not claim are in\n"
            f"//! `docs/verification.md` §10.21-§10.{28 if share is None else 32}.\n"
            "#![allow(clippy::unreadable_literal)]\n\n"
            "use super::{\n"
            + (
                "    ContinuousUncertainty, DRIVERS, DensityUncertainty, Envelope, FLUX_EDGES, FluxExcess,\n"
                "    NitricFlux, NitricOxideCooling, STORM_EDGES, StormGain, StormResponse, Thermosphere,\n"
                if share is None
                else "    CouplingMap, DRIVERS, DensityUncertainty, Envelope, FLUX_EDGES, FluxExcess, NitricFlux,\n"
                "    NitricOxideCooling, STORM_EDGES, SolarWindDrive, StormGain, StormResponse, Thermosphere,\n"
            )
            + "};\n\n"
            "/// Degree of the sun-fixed spherical-harmonic expansion this fit used.\n"
            f"pub const DEGREE: usize = {argument.degree};\n"
            "/// Number of harmonics, `(DEGREE + 1)^2`.\n"
            f"pub const HARMONICS: usize = {arg['k']};\n\n"
            "/// `ln(T_inf - T_0)` coefficients, driver-major: `[driver][harmonic]`. A zero is a pair the\n"
            "/// fit did not admit, not a pair that came out small.\n"
            "#[rustfmt::skip]\n"
            "const COEFFICIENTS: [[f64; HARMONICS]; DRIVERS] = [\n"
            + "\n".join(rows_rs)
            + "\n];\n\n"
            "/// The fitted field.\n"
            "///\n"
            "/// Built by the unchecked constructor because every argument is a literal in this file;\n"
            "/// `sdtm_reference.rs` puts the same six through `Thermosphere::from_coefficients`,\n"
            "/// `with_flux_excess` and `with_storm_gain` and asserts they accept them, which is where the\n"
            "/// refusals bind.\n"
            "pub const FIELD: Thermosphere<HARMONICS> = Thermosphere::from_fitted(\n"
            "    COEFFICIENTS,\n"
            f"    {g.literal(model.shape(p))},\n"
            f"    {g.literal(np.exp(boundary))},\n"
            "    StormResponse::Cooling(NitricOxideCooling {\n"
            f"        heating: {g.literal(heating * 3600.0)},\n"
            f"        nitric_oxide: {g.literal(nitric * 3600.0)},\n"
            f"        saturation: {g.literal(saturation)},\n"
            + (
                "        nitric_flux: NitricFlux::Constant,\n"
                if kn is None
                else "        nitric_flux: NitricFlux::Power {\n"
                f"            exponent: {g.literal(kn)},\n"
                "        },\n"
            )
            + f"        substeps: {model.substeps},\n"
            "    }),\n"
            + (
                "    FluxExcess::Saturated {\n"
                f"        scale: {g.literal(model.excess(p))},\n"
                "    },\n"
                if model.excess(p) is not None
                else "    FluxExcess::Linear,\n"
            )
            + (
                "    StormGain::FluxPower {\n"
                f"        exponent: {g.literal(model.gain(p))},\n"
                "    },\n"
                if model.gain(p) is not None
                else "    StormGain::Unity,\n"
            )
            + ");\n\n"
            + ("" if share is None else drive_rs(model.a["wind_map"], share))
            + "/// Where [`FIELD`] was fitted: the lowest and the highest geodetic altitude, m, and 81-day mean\n"
            "/// F10.7 among its rows.\n"
            "pub const ENVELOPE: Envelope = Envelope {\n"
            f"    altitude: {g.literal(rows['altitude'].min())}..={g.literal(rows['altitude'].max())},\n"
            f"    f107a: {g.literal(rows['f107a'].min())}..={g.literal(rows['f107a'].max())},\n"
            "};\n\n"
            + (
                "/// Number of 3-hourly `ap` intervals the storm state is to be run over: the shortest whole\n"
                "/// number of days whose truncation moves the driver by less than a hundredth of an `ap` at\n"
                f"/// every interval of the corpus span (worst {worst:.2g}).\n"
                if share is None
                else "/// Number of hours the storm state is to be run over: the shortest whole number of days\n"
                "/// whose truncation moves the driver by less than a hundredth of an `ap` at every hour of\n"
                f"/// the corpus span (worst {worst:.2g}).\n"
            )
            + f"pub const HISTORY: usize = {history};\n\n"
            "/// Log-scale offset of each satellite's densities against GRACE-FO C's, reported rather\n"
            "/// than applied: the model is the physics, and these are what the calibrations disagree by.\n"
            f"pub const SATELLITE_SCALE: [(&str, f64); {len(pk.scaled)}] = [\n"
            + satellite_rows
            + "];\n\n"
            "/// Spread of `ln(rho_model/rho_measured)` by regime, from the residual each row had with its\n"
            "/// mission family held out -- see `DensityUncertainty` for why a held-out split.\n"
            "pub const UNCERTAINTY: DensityUncertainty = DensityUncertainty::from_fitted([\n"
            + "".join(f"    {g.literal(x)},\n" for x in sigma)
            + "]);\n\n"
            + (
                ""
                if beta is None
                else "/// `ln σ` of the same residual, linear in the model's own inputs ([`ContinuousUncertainty::terms`])\n"
                "/// and fitted by the zero-mean normal likelihood: `plans/18` D-36's opt-in method beside\n"
                "/// [`UNCERTAINTY`], which stays the default (`docs/verification.md` §10.50).\n"
                "pub const UNCERTAINTY_CONTINUOUS: ContinuousUncertainty = ContinuousUncertainty::from_fitted([\n"
                + "".join(f"    {g.literal(b)},\n" for b in beta)
                + "]);\n\n"
            )
            + "// The regime edges the table above was measured on. If the crate's edges move and this\n"
            "// file is not regenerated, every entry is indexed by a bin it was not measured in -- and\n"
            "// silently, because the table would still be the right length. So it is a compile error.\n"
            + "".join(
                f"const _: () = assert!(FLUX_EDGES[{i}] == {g.literal(e)});\n"
                for i, e in enumerate(g.UNCERTAINTY_FLUX)
            )
            + "".join(
                f"const _: () = assert!(STORM_EDGES[{i}] == {g.literal(e)});\n"
                for i, e in enumerate(g.UNCERTAINTY_STORM)
            )
        )
    )
    print(f"wrote {out_rs.relative_to(g.ROOT)}")

    index = np.linspace(0, len(rows) - 1, 64).astype(int)
    exponent = design[index] @ p[: pk.n_c]
    t_inf = g.BOUNDARY_TEMPERATURE + np.exp(exponent)
    ln_rho, _ = g.profile(t_inf, model.shape(p), arg["zeta"][index])
    lines = [
        f"# SDTM-1{'' if share is None else ' solar-wind field'} reference values -- generated by "
        "tools/fit-sdtm-corpus.py.",
        "# Our own model evaluated at our own sample of geometries: nothing here is measured data.",
        "# altitude_m,latitude_rad,local_solar_time_h,day_of_year,f107,f107a,storm_ap,t_inf_K,density_kg_m3",
    ]
    for j, i in enumerate(index):
        field = [
            rows["altitude"][int(i)],
            np.deg2rad(rows["latitude"][int(i)]),
            rows["lst"][int(i)],
            arg["doy"][i],
            arg["f107"][i],
            f107a[i],
            storm[i],
            t_inf[j],
            np.exp(ln_rho[j] + boundary),
        ]
        lines.append(",".join(g.literal(x) for x in field))
    out_fixture.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_fixture.relative_to(g.ROOT)} ({index.size} rows)")
    if beta is not None:
        lines = [
            "# SDTM-1 continuous uncertainty reference -- generated by tools/fit-sdtm-corpus.py.",
            "# `UNCERTAINTY_CONTINUOUS` at the reference fixture's geometries and drivers; nothing here is measured.",
            "# altitude_m,latitude_rad,local_solar_time_h,f107a,storm_ap,log_sigma",
        ]
        log_sigma = np.exp(terms[index] @ beta)
        for j, i in enumerate(index):
            field = [
                rows["altitude"][int(i)],
                np.deg2rad(rows["latitude"][int(i)]),
                rows["lst"][int(i)],
                f107a[i],
                storm[i],
                log_sigma[j],
            ]
            lines.append(",".join(g.literal(x) for x in field))
        OUT_FIXTURE_CONTINUOUS.write_text("\n".join(lines) + "\n")
        print(f"wrote {OUT_FIXTURE_CONTINUOUS.relative_to(g.ROOT)} ({index.size} rows)")
    if share is None:
        emit_intervals(heating, nitric, saturation, kn, model.substeps, history)
    else:
        emit_hours(model, kernel, history)


def debias(residual: np.ndarray, sat: np.ndarray) -> np.ndarray:
    """Each satellite's mean log residual removed: what is left when only the structure transfers."""
    out = residual.copy()
    for s in set(sat):
        here = sat == s
        out[here] -= residual[here].mean()
    return out


def nrlmsise00(rows: pl.DataFrame) -> np.ndarray:
    """`ln rho` of NRLMSISE-00 with the storm-time `ap[]`, from the Rust evaluator (§10.2's drivers)."""
    program = g.ROOT / "target" / "release" / "examples" / "nrlmsise00_rows"
    if not program.exists():
        sys.exit(
            "no NRLMSISE-00 evaluator; run cargo build -p spacelab-propagation --release "
            "--example nrlmsise00_rows"
        )
    t = rows["t"]
    dates = np.column_stack(
        [t.dt.year().to_numpy(), t.dt.month().to_numpy(), t.dt.day().to_numpy()]
    )
    instant = t.to_numpy()
    values = np.column_stack(
        [
            (instant - g.day_of(instant)) / np.timedelta64(1, "s"),
            rows["altitude"].to_numpy() / 1000.0,
            rows["latitude"].to_numpy(),
            rows["longitude"].to_numpy(),
            rows["lst"].to_numpy(),
        ]
    )
    # `repr` is the shortest string that round-trips, so the evaluator sees the corpus's own doubles.
    text = "".join(
        f"{d[0]} {d[1]} {d[2]} " + " ".join(repr(float(x)) for x in v) + "\n"
        for d, v in zip(dates, values, strict=True)
    )
    done = subprocess.run(
        [str(program), str(g.DENSITY / "SW-All.csv")],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    rho = np.array(done.stdout.split(), dtype=float)
    if rho.size != len(rows):
        sys.exit(f"NRLMSISE-00 answered {rho.size} rows of {len(rows)}")
    return np.log(rho)


def report(
    rows: pl.DataFrame, ap_daily: np.ndarray, columns: dict[str, np.ndarray]
) -> None:
    f107a = rows["f107a"].to_numpy()
    bins = {
        "all": np.ones(len(rows), dtype=bool),
        "F10.7a < 100": f107a < 100,
        "100-150": (f107a >= 100) & (f107a < 150),
        ">= 150": f107a >= 150,
        "Ap < 15": ap_daily < 15,
        "15-50": (ap_daily >= 15) & (ap_daily < 50),
        "Ap >= 50": ap_daily >= 50,
    }
    # The daily excess enters `T∞` linearly (`driver_matrix`'s `d`); these bins are where that
    # linearity is tested (Ф23.G), so they also print the median O/C, which says which way it errs.
    excess = (rows["f107"].to_numpy() - f107a) / g.F107_SCALE
    excess_bins = {
        "d < 0": excess < 0.0,
        "0 <= d < 0.3": (excess >= 0.0) & (excess < 0.3),
        "0.3 <= d < 0.7": (excess >= 0.3) & (excess < 0.7),
        "d >= 0.7": excess >= 0.7,
    }
    bins.update(excess_bins)
    family = rows["family"].to_numpy()
    for fam in sorted(set(family)):
        bins[fam] = family == fam
    print("== held out by mission family, MAPE")
    print(f"{'bin':<14} {'n':>8}" + "".join(f" {name:>16}" for name in columns))
    for name, mask in bins.items():
        if mask.any():
            cells = "".join(f" {g.mape(r[mask]):15.1f}%" for r in columns.values())
            print(f"{name:<14} {mask.sum():8d}{cells}")
    print("== by daily flux excess, median model/measured")
    for name, mask in excess_bins.items():
        if mask.any():
            cells = "".join(
                f" {np.exp(np.median(r[mask])):16.3f}" for r in columns.values()
            )
            print(f"{name:<14} {mask.sum():8d}{cells}")


def excess_option(argument: argparse.Namespace) -> float | str | None:
    """`--excess-saturation` as `CorpusModel` takes it."""
    value = argument.excess_saturation
    return value if value in (None, "fit") else float(value)


def fast_option(argument: argparse.Namespace) -> tuple[float, float] | str | None:
    """`--fast-heating` as `CorpusModel` takes it."""
    value = argument.fast_heating
    if value in (None, "fit"):
        return value
    tau, share = (float(x) for x in value.split(","))
    return tau, share


def wind_option(argument: argparse.Namespace) -> float | str | None:
    """`--solar-wind` as `CorpusModel` takes it."""
    value = argument.solar_wind
    return value if value in (None, "fit") else float(value)


def rival_option(argument: argparse.Namespace) -> dict[str, bool | str | float | None]:
    """`--rival` as `CorpusModel`'s keywords; `nitric_flux` fits `kn`, `nitric_flux_wang` holds it at
    `WANG_KN`; `flux_memory` filters the daily flux with the heating time, `flux_memory_fit` with its own."""
    rivals: dict[str, bool | str | float | None] = {
        name: argument.rival == name for name in ("composition", "delta", "linear")
    }
    held = {"nitric_flux": "fit", "nitric_flux_wang": WANG_KN}
    memory = {"flux_memory": "heating", "flux_memory_fit": "fit"}
    return {
        **rivals,
        "nitric_flux": held.get(argument.rival),
        "flux_memory": memory.get(argument.rival),
        **RIVALS.get(argument.rival, {}),
    }


def euv_option(argument: argparse.Namespace, rows: pl.DataFrame, arg: dict) -> None:
    """`--rival lyman_alpha`: the day before's flux in `arg` from the Lyman-alpha composite."""
    if argument.rival == "lyman_alpha":
        arg["f107"] = lyman_alpha_flux(rows)


def mix_option(argument: argparse.Namespace) -> float | str | None:
    """`--cooling-mix` as `CorpusModel` takes it."""
    value = argument.cooling_mix
    return value if value in (None, "fit") else float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--step", type=int, default=60, help="keep every n-th 120 s corpus row"
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=0,
        help="start the thinning at this row (0 <= phase < step)",
    )
    parser.add_argument(
        "--score-step",
        type=int,
        help="also print the held-out scores on the rows a run at this step and phase 0 would read: "
        "the same rows for every --step that divides it (Ф30.E)",
    )
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--caps", choices=sorted(g.CAPS), default="storm-log1")
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--sigma", type=float, default=2.0e-5, help="Bates shape, /m")
    shape.add_argument(
        "--fit-sigma",
        action="store_true",
        help="fit the Bates shape: the corpus spans 250-540 km, which the pilot did not",
    )
    parser.add_argument("--folds", nargs="*", help="only these held-out families")
    parser.add_argument(
        "--storms",
        action="store_true",
        help="then score every storm of the archive on Bruinsma & Laurens (2024)'s protocol, "
        "each satellite by the fold that held its family out (Ф15.H), and the named storms and "
        "cases (Ф23.D)",
    )
    parser.add_argument(
        "--storm-table",
        type=pathlib.Path,
        help="with --storms, write every comparison's per-phase statistics to this CSV",
    )
    parser.add_argument(
        "--scorecard",
        nargs="+",
        type=pathlib.Path,
        metavar="CSV",
        help="print the per-phase scorecards of these --storm-table files pooled, and fit nothing",
    )
    parser.add_argument(
        "--rival",
        choices=(
            "composition",
            "delta",
            "linear",
            "nitric_flux",
            "nitric_flux_wang",
            "flux_memory",
            "flux_memory_fit",
            *RIVALS,
            "lyman_alpha",
        ),
        help="with --cooling, one of `plans/17` Ф23.J's rivals for the post-storm drop, Ф23.L's memory "
        "arm, or `plans/18` Ф23.AA's batch in every fold (tools/evaluate-sdtm.py's fields of those names; "
        "storm_kelvin and storm_kelvin_weimer with --caps storm-kelvin, season_flux is --caps "
        "storm-log1-lin-season); never emitted",
    )
    parser.add_argument(
        "--emit",
        action="store_true",
        help="then fit on every satellite and write coefficients.rs and the fixture, or with "
        "--ap60 --solar-wind fit the solar-wind field's; needs --cooling and every fold",
    )
    parser.add_argument(
        "--cooling",
        action="store_true",
        help="drive the storm term by heating with nitric-oxide cooling (Ф23.B) instead of the "
        "two-constant kernel",
    )
    parser.add_argument(
        "--storm-weight",
        type=float,
        help="weight the fold fits' rows with daily Ap >= 50 by this factor; scoring is unweighted",
    )
    parser.add_argument(
        "--cooling-cap",
        action="store_true",
        help="bound the cooling's factor at a fitted q, so the steady response keeps growing",
    )
    parser.add_argument(
        "--cooling-mix",
        metavar="MIX|fit",
        help="drive the nitric oxide by mix H + (1 - mix) D, mix fixed in [0, 1] or fitted in "
        "every fold: the shipped closure at mix = 1, the response's own at mix = 0",
    )
    parser.add_argument(
        "--ap60",
        action="store_true",
        help="drive the storm state by GFZ's hourly ap60 instead of CelesTrak's 3-hourly ap; "
        "storms are still found on the 3-hourly ap",
    )
    parser.add_argument(
        "--solar-wind",
        metavar="SHARE|fit",
        help="with --ap60, drive the storm state by (1 - SHARE) ap60 + SHARE N, N the Newell "
        "coupling of OMNI's hourly solar wind on ap60's scale, SHARE fixed in [0, 1] or fitted "
        "in every fold",
    )
    parser.add_argument(
        "--fast-heating",
        metavar="TAU,W|fit",
        help="pass a share W of the heating through a fast uncooled mode of TAU hours, fixed or "
        "fitted in every fold: the storm state becomes (1 - W) D + W F",
    )
    parser.add_argument(
        "--storm-gain",
        choices=("amplitude", "input", "input-knee", "input-power"),
        help="scale the storm term (amplitude) or the storm state inside it (input) by "
        "exp(kappa f), by exp(mu + kappa f) (input-knee) or by (F10.7a/150)^kappa (input-power), "
        "kappa and mu fitted in every fold (Ф23.B); --emit writes input-power",
    )
    parser.add_argument(
        "--excess-saturation",
        metavar="D|fit",
        help="saturate the daily flux excess as D tanh(d/D) (Ф23.G), D fixed or fitted in every "
        "fold; the comparator and the bins read the raw flux",
    )
    argument = parser.parse_args()
    if argument.scorecard:
        table = pl.concat(read_storm_table(path) for path in argument.scorecard)
        scorecards(table)
        named_storms(table)
        by_storm_size(table)
        level_split(table)
        return
    if argument.storm_table and not argument.storms:
        sys.exit("--storm-table writes what --storms scores: give both")
    if argument.emit and argument.excess_saturation not in (None, "fit"):
        sys.exit(
            "a fixed --excess-saturation is a measurement, not a shippable field: fit it"
        )
    if argument.emit and argument.storm_weight is not None:
        sys.exit("--storm-weight is a fold experiment: --emit fits every row alike")
    if argument.rival and not argument.cooling:
        sys.exit("--rival is a rival of --cooling's form: give --cooling")
    if (
        argument.rival
        and argument.emit
        and (argument.rival != EMIT_RIVAL or argument.solar_wind is not None)
    ):
        sys.exit(
            f"--emit writes one rival, {EMIT_RIVAL}, and on the 3-hourly field only"
        )
    if RIVALS.get(argument.rival, {}).get("kelvin") and (
        argument.caps != "storm-kelvin" or argument.storm_gain is not None
    ):
        sys.exit(
            f"--rival {argument.rival} takes --caps storm-kelvin and no --storm-gain"
        )
    if argument.cooling_cap:
        if not argument.cooling or argument.emit:
            sys.exit("--cooling-cap bounds --cooling, and --emit does not write it yet")
        argument.cooling = "capped"
    if argument.cooling_mix is not None:
        if not argument.cooling or argument.emit or argument.cooling_cap:
            sys.exit(
                "--cooling-mix changes --cooling's closure, alone: --emit does not write it yet"
            )
        if (
            argument.cooling_mix != "fit"
            and not 0.0 <= float(argument.cooling_mix) <= 1.0
        ):
            sys.exit(
                f"--cooling-mix is a share in [0, 1] or fit, not {argument.cooling_mix}"
            )
    if argument.ap60 and argument.emit and argument.solar_wind is None:
        sys.exit(
            "--ap60 alone is a fold experiment: --emit writes the 3-hourly field, or the "
            "solar-wind one with --solar-wind fit"
        )
    if argument.solar_wind is not None:
        if not (argument.cooling and argument.ap60):
            sys.exit("--solar-wind mixes into --ap60's hourly drive under --cooling")
        if argument.emit and argument.solar_wind != "fit":
            sys.exit(
                "a fixed --solar-wind share is a measurement, not a shippable field: fit it"
            )
        if (
            argument.cooling_cap
            or argument.cooling_mix is not None
            or argument.fast_heating
        ):
            sys.exit(
                "--solar-wind takes --cooling alone, without a cap, a mix or a fast mode"
            )
        if (
            argument.solar_wind != "fit"
            and not 0.0 <= float(argument.solar_wind) <= 1.0
        ):
            sys.exit(
                f"--solar-wind is a share in [0, 1] or fit, not {argument.solar_wind}"
            )
    if argument.fast_heating is not None:
        if (
            not argument.cooling
            or argument.emit
            or argument.cooling_cap
            or argument.cooling_mix is not None
        ):
            sys.exit(
                "--fast-heating adds to --cooling alone, without a cap or a mix: --emit does not "
                "write it yet"
            )
        if argument.fast_heating != "fit":
            tau, share = fast_option(argument)
            if not (tau > 0.0 and 0.0 <= share <= 1.0):
                sys.exit(
                    f"--fast-heating wants TAU > 0 h, W in [0, 1] or fit: {argument.fast_heating}"
                )
    if argument.emit and argument.storm_gain not in (None, "input-power"):
        sys.exit(
            "--emit writes the storm gain as sdtm::StormGain::FluxPower: give input-power"
        )
    if argument.emit and (argument.folds or not argument.cooling):
        sys.exit(
            "--emit writes the cooling field and its held-out table: give --cooling, no --folds"
        )
    sigma = None if argument.fit_sigma else argument.sigma

    began = time.time()
    rows, drivers = load_corpus(
        argument.step,
        phase=argument.phase,
        ap60=argument.ap60,
        wind=argument.solar_wind is not None,
    )
    day_ap = drivers.ap.reshape(-1, 8).mean(axis=1)
    ap_daily = day_ap[
        (g.day_of(rows["t"].to_numpy()) - np.datetime64(drivers.ap_epoch, "D")).astype(
            int
        )
    ]
    print(
        f"{len(rows)} rows, {rows['sat'].n_unique()} satellites, {time.time() - began:.0f}s",
        flush=True,
    )
    arg = g.fit_arguments(rows, drivers, argument.degree)
    arg["wind"] = drivers.wind
    arg["wind_map"] = drivers.wind_map
    euv_option(argument, rows, arg)
    excess = excess_option(argument)
    mix = mix_option(argument)
    fast = fast_option(argument)
    wind = wind_option(argument)
    sat = rows["sat"].to_numpy()
    caps = g.CAPS[argument.caps]

    families = argument.folds or sorted(set(FAMILY.values()))
    held = np.full(len(rows), np.nan)
    fitted: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for fam in families:
        test = rows["family"].to_numpy() == fam
        train_sats = tuple(s for s in SATELLITES if s in set(sat[~test]))
        model = CorpusModel(
            arg,
            sat,
            train_sats,
            caps,
            argument.ridge,
            sigma,
            argument.cooling,
            excess,
            argument.storm_gain,
            mix,
            fast,
            wind,
            **rival_option(argument),
        )
        if argument.storm_weight is not None:
            model.root_weight = np.sqrt(
                np.where(ap_daily >= 50.0, argument.storm_weight, 1.0)
            )
        t0 = time.time()
        p = model.fit(np.where(~test)[0])
        r, _ = model.score(p, np.where(test)[0])
        held[test] = r
        fitted[fam] = (train_sats, p)
        kernel = model.kernel(p)
        pk = model.pack
        scales = " ".join(
            f"{s} {np.exp(v):.3f}"
            for s, v in zip(
                pk.scaled, p[pk.i_scale : pk.i_scale + len(pk.scaled)], strict=True
            )
        )
        print(
            f"held out {fam:<9} {test.sum():8d} rows: raw {g.mape(r):5.1f}%  "
            f"debiased {g.mape(debias(r, sat[test])):5.1f}%  bias {np.exp(r.mean()):.3f}  "
            + (
                f"heating {kernel[0]:.2f} h  NO {kernel[1]:.1f} h  "
                + (
                    f"beta {kernel[2]:.3f}  "
                    if pk.linear
                    else f"saturation {kernel[2]:.0f} ap  "
                )
                + (f"cap q {kernel[3]:.2f}  " if pk.capped else "")
                + (f"mix {kernel[3]:.3f}  " if pk.mixed else "")
                + (f"solar wind {kernel[3]:.3f}  " if pk.wind else "")
                + (
                    f"fast {kernel[-2]:.2f} h share {kernel[-1]:.3f}  "
                    if pk.fast
                    else ""
                )
                if pk.cooling
                else f"kernel {kernel[0] / 3600:.2f}/{kernel[1] / 3600:.2f} h  "
            )
            + f"boundary {np.exp(p[pk.i_boundary]):.3f}  sigma {model.shape(p) * 1e3:.4f}/km  "
            + (
                f"excess D {model.excess(p):.3f}  "
                if model.excess(p) is not None
                else ""
            )
            + (
                f"storm gain kappa {model.gain(p):+.3f}  "
                if model.gain(p) is not None
                else ""
            )
            + (f"knee mu {model.knee(p):+.3f}  " if model.knee(p) is not None else "")
            + (
                "oxygen c0 {:+.3f} c1 {:+.3f} tau {:.1f} h  ".format(
                    *p[pk.i_oxygen : pk.i_oxygen + 2], np.exp(p[pk.i_oxygen + 2])
                )
                if pk.composition
                else ""
            )
            + (f"delta {model.delta(p):.1f} ap  " if pk.delta else "")
            + (f"kn {model.kn(p):+.3f}  " if pk.nitric_flux else "")
            + (
                f"flux memory {model.memory(p):.1f} h  "
                if model.memory(p) is not None
                else ""
            )
            + f"scales vs {train_sats[0]}: {scales}  {time.time() - t0:.0f}s",
            flush=True,
        )
    msis = np.full(len(rows), np.nan)
    scored = np.isfinite(held)
    msis[scored] = nrlmsise00(rows.filter(scored)) - arg["ln_rho"][scored]
    # Both models are scored on the same rows. NRLMSISE-00 has no answer where the feed lacks a day
    # it reads, or where it has no temperature profile: on 2005-09-10 the previous day's F10.7 is the
    # 707.6 sfu of the 2005-09-09 X-class flare, T_inf falls below T_lb, and the evaluator refuses
    # every row above 123.435 km (`Nrlmsise00Error`; `derivations/nrlmsise00_flux_domain.mac`).
    done = scored & np.isfinite(msis)
    for day, n in (
        rows.filter(scored & ~done)["t"].dt.date().value_counts().sort("t").iter_rows()
    ):
        print(
            f"NRLMSISE-00 has no answer on {n} rows of {day}; dropped from both models"
        )
    report(
        rows.filter(done),
        ap_daily[done],
        {
            "SDTM-1 raw": held[done],
            "SDTM-1 debiased": debias(held[done], sat[done]),
            "NRLMSISE-00": msis[done],
            "MSIS debiased": debias(msis[done], sat[done]),
        },
    )
    if argument.score_step:
        index = argument.phase + argument.step * (
            rows.select(pl.int_range(pl.len()).over("sat")).to_series().to_numpy()
        )
        common = done & (index % argument.score_step == 0)
        storm = ap_daily >= 50.0
        print(
            f"\non the rows of --step {argument.score_step}: {common.sum()} rows, SDTM-1 held out "
            f"{g.mape(held[common]):.2f} %, debiased {g.mape(debias(held[common], sat[common])):.2f} %, "
            f"Ap >= 50 {g.mape(held[common & storm]):.2f} % ({(common & storm).sum()} rows); "
            f"NRLMSISE-00 {g.mape(msis[common]):.2f} %",
            flush=True,
        )
    if argument.emit:
        print("\nthe shipped field, fitted on every satellite", flush=True)
        model = CorpusModel(
            arg,
            sat,
            SATELLITES,
            caps,
            argument.ridge,
            sigma,
            argument.cooling,
            excess,
            argument.storm_gain,
            mix,
            fast,
            wind,
            **rival_option(argument),
        )
        p = model.fit(np.arange(len(rows)))
        r, _ = model.score(p, np.arange(len(rows)))
        names = ("heating h", "NO h", "saturation ap") + (
            ("solar wind",) if model.pack.wind else ()
        )
        print(
            f"  in sample MAPE {g.mape(r):.1f}%  "
            + "  ".join(
                f"{name} {v:.4g}"
                for name, v in zip(names, model.kernel(p), strict=True)
            ),
            flush=True,
        )
        emit(model, p, rows, argument, held)
    if argument.storms:
        storms(rows, drivers, fitted, argument, sigma)
        cases(fitted, argument, sigma)


def storms(
    rows: pl.DataFrame,
    drivers: g.Drivers,
    fitted: dict[str, tuple[tuple[str, ...], np.ndarray]],
    argument: argparse.Namespace,
    sigma: float | None,
) -> None:
    """Ф15.H: every storm the archive covers, each satellite scored by the model that never saw it.

    The fit is on thinned rows; the storm protocol averages over orbits, so it reads the corpus at
    its full 120 s inside the storm windows only. Storms are found on the 3-hourly `ap` from the
    corpus's first day, so `storm_onsets` does not scan sixty years the corpus does not cover.
    """
    ap, epoch = drivers.ap, drivers.ap_epoch
    first = (rows["t"].min().date() - epoch.date()).days * 8
    found = g.storm_onsets(ap[first:], epoch + dt.timedelta(days=first // 8))
    windows = [
        (
            s["t0"] + dt.timedelta(hours=g.PHASES[0][0]),
            s["t0"] + dt.timedelta(hours=s["phase3_end"] + 12.0),
        )
        for s in found
    ]
    window_rows, window_drivers = load_corpus(
        1, windows=windows, ap60=argument.ap60, wind=argument.solar_wind is not None
    )
    window_rows = window_rows.filter(pl.col("family").is_in(list(fitted))).with_columns(
        mission=pl.col("sat")
    )
    print(
        f"\n{len(found)} storms with ap >= {g.STORM_AP:g} since {rows['t'].min():%Y-%m}, "
        f"{sum(WANG_2026[0] <= s['t0'] < WANG_2026[1] for s in found)} with t0 in 2001-2023; "
        f"{len(window_rows)} rows at 120 s inside their windows",
        flush=True,
    )
    held, msis = held_out(window_rows, window_drivers, fitted, argument, sigma)
    done = np.isfinite(held) & np.isfinite(msis)
    print(
        f"{int((~done).sum())} window rows without an NRLMSISE-00 answer; dropped from both"
    )
    scored = window_rows.filter(done)
    scored_drivers = dataclasses.replace(
        drivers, ap=ap[first:], ap_epoch=epoch + dt.timedelta(days=first // 8)
    )
    present = tuple(s for s in SATELLITES if s in set(scored["sat"]))
    table = pl.concat(
        [
            g.storm_assessment(
                scored, scored_drivers, residual, model, present
            ).with_columns(model=pl.lit(model))
            for model, residual in (
                ("SDTM-1 held-out-mission", held[done]),
                ("NRLMSISE-00 ap[]", msis[done]),
            )
        ]
    )
    scorecards(table)
    named_storms(table)
    by_storm_size(table)
    level_split(table)
    if argument.storm_table:
        write_storm_table(table, argument.storm_table)
        print(f"wrote {len(table)} per-phase rows to {argument.storm_table}")


def write_storm_table(table: pl.DataFrame, path: str) -> None:
    """`--storm-table`'s file, which `read_storm_table` reads back."""
    g.write_table(path, table.columns, table.iter_rows())


def read_storm_table(path: str) -> pl.DataFrame:
    """A `--storm-table` file, as `write_storm_table` writes it: an empty number is NaN. A table
    written before the pre-storm level was recorded has no `log_level`."""
    table = pl.read_csv(path, infer_schema=False)
    columns = {**g.PHASE_RECORD, "model": pl.String}
    unknown = set(table.columns) - set(columns)
    if unknown:
        sys.exit(f"{path}: columns {sorted(unknown)} are not a storm table's")
    return table.select(
        (
            pl.col(name).str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us")
            if dtype == pl.Datetime("us")
            else pl.col(name).replace_strict({"True": True, "False": False})
            if dtype == pl.Boolean
            else pl.col(name).cast(dtype).fill_null(float("nan"))
            if dtype == pl.Float64
            else pl.col(name).cast(dtype)
        ).alias(name)
        for name, dtype in columns.items()
        if name in table.columns
    )


def held_out(
    window_rows: pl.DataFrame,
    window_drivers: g.Drivers,
    fitted: dict[str, tuple[tuple[str, ...], np.ndarray]],
    argument: argparse.Namespace,
    sigma: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """`ln(rho_model/rho_measured)` on rows read apart from the fit: SDTM-1's from the fold that held
    each row's family out, and NRLMSISE-00's."""
    excess = excess_option(argument)
    mix = mix_option(argument)
    fast = fast_option(argument)
    wind = wind_option(argument)
    arg = g.fit_arguments(window_rows, window_drivers, argument.degree)
    arg["wind"] = window_drivers.wind
    euv_option(argument, window_rows, arg)
    sat = window_rows["sat"].to_numpy()
    family = window_rows["family"].to_numpy()
    caps = g.CAPS[argument.caps]
    held = np.full(len(window_rows), np.nan)
    for fam, (train_sats, p) in fitted.items():
        model = CorpusModel(
            arg,
            sat,
            train_sats,
            caps,
            argument.ridge,
            sigma,
            argument.cooling,
            excess,
            argument.storm_gain,
            mix,
            fast,
            wind,
            **rival_option(argument),
        )
        here = np.where(family == fam)[0]
        held[here] = model.score(p, here)[0]
    return held, nrlmsise00(window_rows) - arg["ln_rho"]


def orbit_means(frame: pl.DataFrame, by_pass: bool) -> pl.DataFrame:
    """Every density column's mean per orbit, with the orbit's mean time `t`, in time order.

    An orbit is one pass through a case's region (`PASS_GAP`) or, with `by_pass` false, a 90 min bin
    from midnight. Partial ones go, against half the median count, as `g.orbit_bins` drops them.
    """
    if by_pass:
        key = (pl.col("t").diff() > PASS_GAP).fill_null(False).cum_sum()
    else:
        key = (
            pl.col("t") - pl.col("t").dt.truncate("1d").min()
        ).dt.total_microseconds() // (90 * 60 * 1_000_000)
    groups = (
        frame.drop("sat")
        .group_by(key.alias("orbit"))
        .agg(
            pl.len().alias("count"),
            pl.col(pl.Float64).fill_nan(None).mean(),
            pl.exclude(pl.Float64).mean(),
        )
        .sort("orbit")
    )
    return groups.filter(pl.col("count") >= pl.col("count").median() / 2.0).drop(
        "orbit", "count"
    )


def cases(
    fitted: dict[str, tuple[tuple[str, ...], np.ndarray]],
    argument: argparse.Namespace,
    sigma: float | None,
) -> None:
    """Ф23.D: every named case on each satellite of a held-out family that flew it."""
    day = dt.timedelta(days=1)
    every, every_drivers = load_corpus(
        1,
        windows=[span for c in CASES for span in (c.reference, c.window)],
        ap60=argument.ap60,
        wind=argument.solar_wind is not None,
    )
    window_rows = every.filter(pl.col("family").is_in(list(fitted)))
    if window_rows.is_empty():
        print("\n== named cases (Ф23.D): no held-out family flew one ==")
        return
    held, msis = held_out(window_rows, every_drivers, fitted, argument, sigma)
    done = np.isfinite(held) & np.isfinite(msis)
    print(
        f"\n== named cases (Ф23.D): {len(window_rows)} rows at 120 s, "
        f"{int((~done).sum())} without an NRLMSISE-00 answer dropped from both models =="
    )
    rows = window_rows.filter(done)
    rho = rows["rho"].to_numpy()
    density = pl.DataFrame(
        {
            "t": rows["t"],
            "sat": rows["sat"],
            "measured": rho,
            "SDTM-1": rho * np.exp(held[done]),
            "NRLMSISE-00": rho * np.exp(msis[done]),
        }
    )
    ap, epoch = every_drivers.ap, every_drivers.ap_epoch
    interval = dt.timedelta(seconds=g.AP_CADENCE)
    every_t = every["t"].to_numpy()
    every_f107, every_f107a = every["f107"].to_numpy(), every["f107a"].to_numpy()

    def drivers(start: dt.datetime, end: dt.datetime) -> str:
        """The span's mean F10.7 and F10.7a as the models read them, over every satellite's rows,
        and the mean of the `ap` intervals it overlaps."""
        inside = (every_t >= np.datetime64(start)) & (every_t < np.datetime64(end))
        mean_ap = ap[(start - epoch) // interval : -((epoch - end) // interval)].mean()
        return f"{every_f107[inside].mean():.1f}/{every_f107a[inside].mean():.1f}/{mean_ap:.0f}"

    t = rows["t"].to_numpy()
    sat_of = rows["sat"].to_numpy()
    latitude, lst = rows["latitude"].to_numpy(), rows["lst"].to_numpy()
    altitude = rows["altitude"].to_numpy()
    for case in CASES:
        reference = (t >= np.datetime64(case.reference[0])) & (
            t < np.datetime64(case.reference[1])
        )
        window = (t >= np.datetime64(case.window[0])) & (
            t < np.datetime64(case.window[1])
        )
        lines = []
        for sat in SATELLITES:
            here = sat_of == sat
            if case.regions is not None:
                if sat not in case.regions:
                    continue
                region = case.regions[sat]
                here &= latitude > region.latitude
                here &= (lst > region.lst[0]) & (lst < region.lst[1])
            if not (here & reference).any() or not (here & window).any():
                continue
            change, at, orbits = case_change(
                density, here & reference, here & window, case
            )
            lines.append(
                f"{sat:<4}{altitude[here & reference].mean() / 1e3:6.1f}/"
                f"{altitude[here & window].mean() / 1e3:5.1f}"
                f"{int((here & reference).sum()):14d}{orbits:8d}    "
                + "".join(
                    f"{100.0 * change[c]:+9.1f}% {at[c]:%m-%d %H:%M}" for c in change
                )
            )
        print(
            f"\n{case.name}: the {case.effect} from [{case.reference[0]:%Y-%m-%d %H:%M}, "
            f"{case.reference[1]:%Y-%m-%d %H:%M}) to [{case.window[0]:%Y-%m-%d %H:%M}, "
            f"{case.window[1]:%Y-%m-%d %H:%M})"
        )
        if not lines:
            print("no satellite of the held-out families flew it")
            continue
        days = math.ceil((case.window[1] - case.window[0]) / day)
        print(
            f"F10.7 / F10.7a the models read / mean ap: reference {drivers(*case.reference)}"
            + "".join(
                f", {d:%m-%d} {drivers(d, d + day)}"
                for d in (case.window[0] + k * day for k in range(days))
            )
        )
        print(
            "sat  altitude km   reference n  orbits    "
            + "".join(f"{name:>22}" for name in density.columns[2:])
        )
        print("\n".join(lines))


def case_change(
    density: pl.DataFrame, reference: np.ndarray, window: np.ndarray, case: Case
) -> tuple[dict[str, float], dict[str, dt.datetime], int]:
    """`Case`'s reduction on one satellite's samples: each density column's change from the mean over
    `reference` to the extreme orbit mean over `window`, that orbit's time, and the window's orbits."""
    columns = [c for c in density.columns if c not in ("t", "sat")]
    quiet = {c: g.nan_mean(density[c].to_numpy()[reference]) for c in columns}
    means = orbit_means(density.filter(window), case.regions is not None)
    pick = "arg_min" if case.effect == "depletion" else "arg_max"
    place = {c: getattr(means[c], pick)() for c in columns}
    change = {c: means[c][place[c]] / quiet[c] - 1.0 for c in columns}
    return change, {c: means["t"][place[c]] for c in columns}, len(means)


def named_storms(table: pl.DataFrame) -> None:
    """The per-phase records of `NAMED_STORMS`, the models side by side (Ф23.D)."""
    models = table["model"].unique(maintain_order=True).to_list()
    print(
        "\n== named storms (Ф23.D): n, <O/C>, StD % and R by phase; "
        + " | ".join(models)
        + " =="
    )
    print(g.OC_LEGEND)
    for t0, name in NAMED_STORMS.items():
        here = table.filter(pl.col("t0") == t0)
        if here.is_empty():
            print(f"{name}, t0 {t0:%Y-%m-%d %H:%M}: no comparison in this run")
            continue
        print(
            f"{name}, t0 {t0:%Y-%m-%d %H:%M}: peak ap {here['peak_ap'][0]:.0f}, "
            f"{'multiple' if here['multiple_peak'][0] else 'single'} peak"
        )
        for mission in (s for s in SATELLITES if s in set(here["mission"])):
            for phase, label in g.SCORED_PHASES.items():
                cells = []
                for model in models:
                    r = here.filter(
                        (pl.col("model") == model)
                        & (pl.col("mission") == mission)
                        & (pl.col("phase") == phase)
                    )
                    cells.append(
                        f"{r['n'][0]:5d}{np.exp(r['log_mean'][0]):7.3f}"
                        f"{r['scatter'][0]:6.1f}{r['R'][0]:7.3f}"
                        if len(r)
                        else f"{'-':>25}"
                    )
                print(f"  {mission:<4}{label:<18}" + " | ".join(cells))


def by_storm_size(table: pl.DataFrame) -> None:
    """Each model's per-phase `<O/C>` by the storm's peak `ap`, over every comparison (Ф23.D).

    Overcooling would make the post-storm value fall as the storms grow: more nitric oxide, more
    cooling after the heating has gone.
    """
    bins = list(itertools.pairwise([*PEAK_AP_EDGES, np.inf]))
    print("\n== per-phase <O/C> by peak ap (Ф23.D), comparisons in brackets ==")
    print(g.OC_LEGEND)
    print(
        f"{'':<42}"
        + "".join(
            f"{f'{lo:g}-{hi:g}' if np.isfinite(hi) else f'>= {lo:g}':>15}"
            for lo, hi in bins
        )
    )
    for model in table["model"].unique(maintain_order=True):
        for phase, name in g.SCORED_PHASES.items():
            here = table.filter((pl.col("model") == model) & (pl.col("phase") == phase))
            cells = []
            for lo, hi in bins:
                part = here.filter((pl.col("peak_ap") >= lo) & (pl.col("peak_ap") < hi))
                cells.append(
                    f"{np.exp(g.nan_mean(part['log_mean'].to_numpy())):9.3f} ({len(part):3d})"
                )
            print(f"{model:<24}{name:<18}" + "".join(cells))


def level_split(table: pl.DataFrame) -> None:
    """The two parts of each phase's mean `ln(model/measured)` at the largest storms (`plans/18` Ф23.Z).

    `<O/C>` is measured over the model divided by its pre-storm level, so `ln(model/measured) =
    ln(level) - ln<O/C>` on the same pairs: a `<O/C>` above 1 is a model below the measurement in the storm,
    whatever its level. Each comparison at the last `PEAK_AP_EDGES` bin is printed with its level, then
    each scored phase's `<O/C>` and the model/measured it makes with the level, and the geometric means.
    """
    if "log_level" not in table.columns:
        print(
            "\n== the level split: this storm table has no pre-storm level; rerun --storms =="
        )
        return
    edge = PEAK_AP_EDGES[-1]
    for model in table["model"].unique(maintain_order=True):
        here = table.filter((pl.col("model") == model) & (pl.col("peak_ap") >= edge))
        if here.is_empty():
            print(f"\n== {model}: no comparison at peak ap >= {edge:g} to split ==")
            continue
        # One row a comparison, one column a scored phase; a phase no comparison kept has none. The
        # means skip NaN, and a phase whose two means are both NaN is no entry.
        key = ["t0", "mission", "peak_ap"]
        wide = (
            here.group_by(*key, "phase")
            .agg(
                pl.col("log_mean", "log_level")
                .fill_nan(None)
                .mean()
                .fill_null(float("nan"))
            )
            .filter(~(pl.col("log_mean").is_nan() & pl.col("log_level").is_nan()))
            .pivot(on="phase", index=key, values=["log_mean", "log_level"])
            .sort(key)
        )
        phases = list(g.SCORED_PHASES)
        log_mean = {
            k: wide[f"log_mean_{k}"].fill_null(float("nan")).to_numpy() for k in phases
        }
        log_level = np.column_stack(
            [wide[f"log_level_{k}"].fill_null(float("nan")).to_numpy() for k in phases]
        )
        print(
            f"\n== {model}: the split at peak ap >= {edge:g} (Ф23.Z), "
            f"{len(wide)} comparisons; ln(model/measured) = ln(level) - ln<O/C> =="
        )
        print(g.OC_LEGEND)
        print(
            f"{'t0':<17} {'sat':<3} {'peak ap':>7} {'level':>7}"
            + "".join(
                f" {name + ' <O/C>':>26} {'model/measured':>15}"
                for name in g.SCORED_PHASES.values()
            )
        )
        level = np.array([g.nan_mean(row) for row in log_level])
        for i, (t0, mission, peak) in enumerate(wide.select(key).iter_rows()):
            cells = "".join(
                f" {np.exp(log_mean[k][i]):26.3f}"
                f" {np.exp(log_level[i, j] - log_mean[k][i]):15.3f}"
                if np.isfinite(log_mean[k][i])
                else f" {'-':>26} {'-':>15}"
                for j, k in enumerate(phases)
            )
            print(
                f"{t0:%Y-%m-%d %H:%M} {mission:<3} {peak:7.0f} {np.exp(level[i]):7.3f}"
                + cells
            )
        cells = "".join(
            f" {np.exp(g.nan_mean(log_mean[k])):20.3f} ({int((~np.isnan(log_mean[k])).sum()):2d})"
            f" {np.exp(g.nan_mean(log_level[:, j] - log_mean[k])):15.3f}"
            for j, k in enumerate(phases)
        )
        print(f"{'geometric mean':<29} {np.exp(g.nan_mean(level)):7.3f}" + cells)


def scorecards(table: pl.DataFrame) -> None:
    """Each model's per-phase scorecard over every comparison, then over Wang et al. (2026)'s scope."""
    start, end, satellites = WANG_2026
    scope = (
        (pl.col("t0") >= start)
        & (pl.col("t0") < end)
        & pl.col("mission").is_in(list(satellites))
    )
    for model in table["model"].unique(maintain_order=True):
        mine = pl.col("model") == model
        g.phase_scorecard(table.filter(mine), f"{model}, every comparison")
        g.phase_scorecard(
            table.filter(mine & scope),
            f"{model}, Wang et al. (2026)'s scope: 2001-2023, {' '.join(satellites)}",
        )


if __name__ == "__main__":
    main()
