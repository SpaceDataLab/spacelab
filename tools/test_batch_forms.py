#!/usr/bin/env python3
"""Ф23.AA's batch in `tools/fit-sdtm-corpus.py`: each new term against its derivation or the shipped form it
reduces to (`docs/sdtm-selection-ledger.md` R4, `docs/verification.md` §10.62).

    uv run --project tools --locked python -I tools/test_batch_forms.py
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import types

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


harness = load("evaluate_sdtm", "evaluate-sdtm.py")
step_tool = load("no_step_accuracy", "no-step-accuracy.py")
fit, g = harness.fit, harness.g
# The shipped kernel in hours and ap, as `tools/test_no_step_accuracy.py` holds it.
SHIPPED = (
    6295024178295275 / 3.6e14,
    11864859040774021 / 3.6e14,
    2477339239626375 / 1e14,
)
AP = np.random.default_rng(23).gamma(0.6, 25.0, 3000)
BATCH = (
    "nitric_flux_wang_k2",
    "flux_memory_k2",
    "nitric_wang_memory_k2",
    "excess_two_scales",
    "storm_kelvin",
    "storm_kelvin_weimer",
    "season_flux",
    "sigma_flux",
    "level_reference",
    "goce_zero",
    "lyman_alpha",
)


def test_sub_steps_are_the_frozen_step_taken_k_times() -> None:
    for k in (1, 2, 4):
        ours = fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40, substeps=k)
        assert np.array_equal(
            ours, step_tool.frozen_grid(AP, *SHIPPED, 10_800.0, 40, k)
        ), k
    assert not np.array_equal(
        fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40, substeps=2),
        fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40),
    )


def test_a_constant_delta_array_is_the_scalar_bit_for_bit() -> None:
    scalar = fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40, delta=37.5)
    held = fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40, delta=np.full(AP.size, 37.5))
    assert np.array_equal(scalar, held)
    assert np.array_equal(
        fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40, delta=np.zeros(AP.size)),
        fit.cooling_grid(AP, *SHIPPED, 10_800.0, 40),
    )


def shift_model(daily: np.ndarray, row_day: np.ndarray):
    return types.SimpleNamespace(
        daily_sum=np.concatenate([[0.0], np.cumsum(daily)]),
        row_day=row_day,
        a={"f107_daily": daily},
    )


def test_the_window_shift_is_the_held_mean_less_the_81_day_one() -> None:
    daily = np.random.default_rng(5).uniform(65.0, 260.0, 400)
    days = np.array([90, 200, 399])
    model = shift_model(daily, days)
    shift = fit.CorpusModel.window_shift
    assert np.array_equal(shift(model, 81.0), np.zeros(days.size))
    for window in (1.0, 7.0, 7.5, 30.25):
        n = int(window)
        held = np.array(
            [
                (daily[j - n + 1 : j + 1].sum() + (window - n) * daily[j - n]) / window
                for j in days
            ]
        )
        mean81 = np.array([daily[j - 80 : j + 1].mean() for j in days])
        assert np.allclose(shift(model, window), held - mean81, rtol=0.0, atol=1e-11), (
            window
        )


def test_weimer_s_offset_is_r1_s_at_its_printed_digits() -> None:
    theta = 708e-6 * 60 * 16.3
    model = types.SimpleNamespace(a={"flux_grid": np.full(3, g.REFERENCE_F107)})
    for quiet, expected in ((700.0, 225), (1000.0, 659), (1200.0, 947)):
        loss = (np.log(quiet - g.BOUNDARY_TEMPERATURE), 0.4, -0.2, theta, 544.0)
        delta = fit.CorpusModel.weimer_delta(model, loss)
        assert np.all(np.round(delta) == expected), (quiet, delta)


def test_the_level_of_an_untrained_satellite_is_the_training_mean() -> None:
    pack = types.SimpleNamespace(i_scale=2, scaled=("GA", "GO"))
    zeta = g.geopotential(np.array([250e3, 280e3, 320e3, 450e3]))
    model = types.SimpleNamespace(
        pack=pack,
        trained=("CH", "GA", "GO"),
        a={"zeta": zeta},
        sat=np.array(["SA", "SA", "SA", "GA"]),
    )
    p = np.array([0.0, 0.0, 0.3, -0.12])
    offset = fit.CorpusModel.level_offset(model, p, np.arange(4))
    assert np.allclose(
        offset, [-0.12, -0.12, (0.0 + 0.3 - 0.12) / 3, 0.0], rtol=0, atol=1e-15
    )


def test_a_proportional_proxy_gives_back_the_day_before_s_flux() -> None:
    days = np.arange(0, 400)
    flux = np.random.default_rng(9).uniform(65.0, 260.0, days.size)
    t = np.datetime64("2001-01-01", "D") + np.array([200, 250, 399])
    since = (
        np.datetime64("2001-01-01", "D") - np.datetime64("1947-01-01", "D")
    ).astype(int)
    f107a = np.array([flux[j - 80 : j + 1].mean() for j in (200, 250, 399)])
    rows = pl.DataFrame({"t": t.astype("datetime64[us]"), "f107a": f107a})
    saved = fit.LYMAN_ALPHA
    with tempfile.TemporaryDirectory() as scratch:
        path = pathlib.Path(scratch) / "composite_lyman_alpha.csv"
        pl.DataFrame(
            {
                "time (days since 1947-01-01T12:00)": (since + days).astype(float),
                "irradiance (W/m^2)": 4.0e-5 * flux,
            }
        ).write_csv(path)
        fit.LYMAN_ALPHA = path
        try:
            proxy = fit.lyman_alpha_flux(rows)
        finally:
            fit.LYMAN_ALPHA = saved
    assert np.allclose(proxy, flux[[199, 249, 398]], rtol=1e-13, atol=0.0)


def test_the_cap_sets_change_only_what_r4_says() -> None:
    k = (2 + 1) ** 2
    shipped, kelvin, season = (
        g.harmonic_mask(g.CAPS[name], k).reshape(g.DRIVERS, k)
        for name in (harness.FORM["caps"], "storm-kelvin", "storm-log1-lin-season")
    )
    storm = fit.STORM_COLUMNS
    assert not kelvin[storm].any()
    assert np.array_equal(
        np.delete(kelvin, storm, axis=0), np.delete(shipped, storm, axis=0)
    )
    assert shipped.sum() - kelvin.sum() == 5
    assert season.sum() - shipped.sum() == 4 and season[12:16, 0].all()
    assert np.array_equal(season[:12], shipped[:12])


def test_every_candidate_is_a_field_of_the_harness() -> None:
    assert all(name in harness.FIELDS for name in BATCH)
    # Each exports to the Rust worker (`examples/lifetime_campaign.rs --check-export`).
    assert set(BATCH) <= set(harness.EXPORTS) <= set(harness.FIELDS)
    for name in ("storm_kelvin", "storm_kelvin_weimer"):
        assert (
            harness.FIELDS[name]["caps"] == "storm-kelvin"
            and harness.FIELDS[name]["gain"] is None
        )
    assert harness.FIELDS["level_reference"]["reuse"] == "default"


def test_r12_s_candidates_are_r1_with_only_their_change() -> None:
    """Ledger R12: each candidate is R1 with the bound of the boundary's log scale at 3, and the second with
    GOCE's log scale held at 0 as well; nothing else of R1's form moves."""
    r1 = harness.FIELDS["nitric_flux_wang_k2"]
    free, zero = harness.FIELDS["r1_boundary_free"], harness.FIELDS["r1_goce_zero"]
    assert free == {**r1, "boundary_bound": 3.0}, free
    assert zero == {**free, "zero_scales": ("GO",)}, zero
    assert {"r1_boundary_free", "r1_goce_zero"} <= set(harness.EXPORTS)
    model = fit.CorpusModel.__init__.__code__.co_varnames
    assert "boundary_bound" in model and "zero_scales" in model


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
