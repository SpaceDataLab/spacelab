#!/usr/bin/env python3
"""`tools/fit-sdtm-corpus.py`'s emit with the nitric oxide's time per interval and frozen sub-steps (`plans/18`
Ф30.Q): the truncated response, the history it is scored against, the literal it reads back, and the
synthetic intervals of its storm fixture.

    uv run --project tools --locked python -I tools/test_sdtm_emit.py
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fit = load("fit_sdtm_corpus", "fit-sdtm-corpus.py")
g = fit.g
# The shipped kernel in hours and ap, as `tools/test_no_step_accuracy.py` holds it.
SHIPPED = (
    6295024178295275 / 3.6e14,
    11864859040774021 / 3.6e14,
    2477339239626375 / 1e14,
)
AP = np.random.default_rng(30).gamma(0.6, 25.0, 3000)
FLUX = np.repeat(np.random.default_rng(31).uniform(65.0, 260.0, AP.size // 8), 8)


def one_step_truncation(ap, heating, nitric, saturation, cadence, ends, length):
    """`truncated_cooling` as it stood before the time per interval and the sub-steps."""
    start = ends - length + 1
    h = cadence / 3600.0
    decay = np.exp(-h / nitric)
    mean_weight = nitric / h * (1.0 - decay)
    first = ap[start]
    d, n = first / (1.0 + first / saturation), first.copy()
    for j in range(length):
        drive = ap[start + j]
        n_mean = drive + (n - drive) * mean_weight
        rate = (1.0 + n_mean / saturation) / heating
        target = drive / (heating * rate)
        d = target + (d - target) * np.exp(-rate * h)
        n = drive + (n - drive) * decay
    return d


def test_one_constant_step_is_the_old_truncation_bit_for_bit() -> None:
    ends = np.arange(400, AP.size)
    old = one_step_truncation(AP, *SHIPPED, 10_800.0, ends, 320)
    assert np.array_equal(fit.truncated_cooling(AP, *SHIPPED, 10_800.0, ends, 320), old)
    heating, nitric, saturation = SHIPPED
    held = np.full(AP.size, nitric)
    assert np.array_equal(
        fit.truncated_cooling(AP, heating, held, saturation, 10_800.0, ends, 320), old
    )


def test_a_window_from_rest_is_cooling_grid_bit_for_bit() -> None:
    # A window whose first drive is zero starts where `cooling_grid` starts, from rest: the two recursions
    # are then the same arithmetic, with the time per interval and the sub-steps both.
    ap = AP.copy()
    ap[100] = 0.0
    heating, nitric, saturation = SHIPPED
    times = fit.nitric_time(nitric, fit.WANG_KN, FLUX)
    for k in (1, 2):
        grid = fit.cooling_grid(
            ap, heating, times, saturation, 10_800.0, 100, substeps=k
        )
        for end in (100, 101, 517, ap.size - 1):
            window = fit.truncated_cooling(
                ap, heating, times, saturation, 10_800.0, np.array([end]), end - 99, k
            )
            assert np.array_equal(window, grid[end : end + 1]), (k, end)


def test_the_time_per_interval_and_the_steps_each_move_the_truncation() -> None:
    heating, nitric, saturation = SHIPPED
    ends = np.arange(400, AP.size)
    constant = fit.truncated_cooling(AP, *SHIPPED, 10_800.0, ends, 320)
    flux = fit.truncated_cooling(
        AP,
        heating,
        fit.nitric_time(nitric, fit.WANG_KN, FLUX),
        saturation,
        10_800.0,
        ends,
        320,
    )
    steps = fit.truncated_cooling(AP, *SHIPPED, 10_800.0, ends, 320, 2)
    assert not np.array_equal(flux, constant) and not np.array_equal(steps, constant)
    # Two frozen steps move the driver by a fraction of a percent (`docs/verification.md` §10.41).
    assert np.max(np.abs(steps - constant) / np.maximum(constant, 1.0)) < 0.01


def test_the_nitric_time_is_wang_s_ratio_between_70_and_200() -> None:
    assert fit.nitric_time(20.0, None, None) == 20.0
    times = fit.nitric_time(20.0, fit.WANG_KN, np.array([70.0, 150.0, 200.0]))
    assert times[1] == 20.0
    assert abs(times[0] / times[2] - 3.5) < 1e-14


def test_the_shipped_cooling_reads_both_literals_and_refuses_neither() -> None:
    constant = (
        "    StormResponse::Cooling(NitricOxideCooling {\n"
        "        heating: 62950.24178295275,\n"
        "        nitric_oxide: 118648.59040774021,\n"
        "        saturation: 24.77339239626375,\n"
        "        nitric_flux: NitricFlux::Constant,\n"
        "        substeps: 1,\n"
        "    }),\n"
    )
    assert fit.shipped_cooling(constant) == (*SHIPPED, None, 1)
    power = constant.replace(
        "NitricFlux::Constant,",
        "NitricFlux::Power {\n            exponent: 1.1931538146566516,\n        },",
    ).replace("substeps: 1,", "substeps: 2,")
    assert fit.shipped_cooling(power) == (*SHIPPED, 1.1931538146566516, 2)
    # The storm gain's own `exponent` is not the nitric oxide's.
    gain = constant.replace("        nitric_flux: NitricFlux::Constant,\n", "") + (
        "    StormGain::FluxPower {\n        exponent: -1.25,\n    },\n"
    )
    try:
        fit.shipped_cooling(gain)
    except SystemExit:
        pass
    else:
        raise AssertionError("a literal without nitric_flux was read")


def test_the_synthetic_intervals_hold_the_flux_a_day_and_span_its_range() -> None:
    ap, f107a = fit.synthetic_intervals(46)
    assert ap.size == f107a.size == 368
    assert (f107a.reshape(-1, 8) == f107a[::8, None]).all()
    assert f107a[0] == 65.0 and f107a[-1] == 250.0
    assert int(np.argmax(ap)) == ap.size - 12 and ap.max() == 304.0
    assert (ap == np.round(ap)).all() and ap.min() == 4.0


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
