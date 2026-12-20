#!/usr/bin/env python3
"""Ф23.AD's boundary oxygen in `tools/fit-sdtm-corpus.py` and the column O/N2 of `tools/oxygen-rows.py`, against
`derivations/sdtm_oxygen_two_part.mac` (`docs/sdtm-selection-ledger.md` R10, `docs/verification.md` §10.69).

The pinned sample is the derivation's: `c_q` 0.3, `d0` 0.1, `d2` 0.2, `X` 120, `phi` 50 degrees and the
boundary's log scale 0.05 above R1's. Maxima prints `c` = -3.1117681356105160948e-2 and the column ratio
4.7714623428274109435e-1 at 40 digits; PARI/GP (`sdtm_oxygen_two_part.gp`) checks that the two doubles below
are within one ulp of them. Rule 8: `load_corpus` refuses a validation directory, and the planted corpus in
GOLD's directory is refused.

    uv run --project tools --locked python -I tools/test_oxygen_two_part.py
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


harness = load("evaluate_sdtm", "evaluate-sdtm.py")
rows_tool = load("oxygen_rows", "oxygen-rows.py")
fit, g = harness.fit, harness.g
SAMPLE_C = -0.031117681356105157
SAMPLE_COLUMN = 0.47714623428274107
# sdtm/coefficients.rs's boundary scale, R1's (derivations/sdtm_column.mac).
R1_SCALE = 49658530379170274 / 10**17
FORMS = ("r1_oxygen_quiet", "r1_oxygen_depletion", "r1_oxygen_two_part")


def ulp(x: float) -> float:
    return math.ulp(abs(x))


def synthetic(n: int = 240, intervals: int = 1200, drive: float | None = None):
    """A small corpus on the 3-hourly grid: rows at 250-520 km at every latitude, the drive random or held."""
    rng = np.random.default_rng(20261220)
    latitude = np.deg2rad(np.linspace(-87.0, 87.0, n))
    lst = rng.uniform(0.0, 24.0, n)
    ap = (
        np.full(intervals, drive)
        if drive is not None
        else rng.gamma(0.6, 25.0, intervals)
    )
    arg = {
        "zeta": g.geopotential(rng.uniform(250e3, 520e3, n)),
        "harmonics": g.basis(latitude, lst, 2),
        "f107": rng.uniform(70.0, 220.0, n),
        "f107a": rng.uniform(70.0, 200.0, n),
        "doy": rng.uniform(1.0, 365.0, n),
        "interval": np.sort(rng.integers(intervals // 2, intervals, n)),
        "ap": ap,
        "cadence": 10_800.0,
        "flux_grid": rng.uniform(70.0, 200.0, intervals),
        "f107_daily": None,
        "f107_index": None,
        "mission": np.zeros(n),
        "ln_rho": rng.normal(-27.0, 0.5, n),
        "k": 9,
    }
    sat = np.array(["CH", "GA"] * (n // 2))
    return arg, sat


def model(arg, sat, field: str):
    return harness.fold_model(arg, sat, ("CH", "GA"), harness.FIELDS[field], None)


def r1_vector(m) -> np.ndarray:
    """A parameter vector of R1's form at the start of its fit, with a coefficient pattern so that `T_inf`
    varies."""
    p = np.zeros(m.pack.size)
    p[0] = np.log(700.0)
    p[1 : m.pack.n_c] = np.linspace(-0.02, 0.02, m.pack.n_c - 1)
    p[[m.pack.i_onset, m.pack.i_gap, m.pack.i_cool]] = np.log([6.0, 20.0, 300.0])
    p[m.pack.i_boundary] = math.log(R1_SCALE)
    p[m.pack.i_sigma] = 3.337
    p[m.pack.i_excess] = math.log(0.5)
    return p


def test_the_forms_are_r1_with_the_oxygen_slots_last() -> None:
    arg, sat = synthetic()
    base = model(arg, sat, "nitric_flux_wang_k2")
    extra = {"r1_oxygen_quiet": 1, "r1_oxygen_depletion": 3, "r1_oxygen_two_part": 4}
    for form in FORMS:
        m = model(arg, sat, form)
        pk = m.pack
        assert pk.size == base.pack.size + extra[form], form
        assert pk.n_oxygen == extra[form]
        assert (pk.i_quiet, pk.i_depletion) == {
            "r1_oxygen_quiet": (base.pack.size, -1),
            "r1_oxygen_depletion": (-1, base.pack.size),
            "r1_oxygen_two_part": (base.pack.size, base.pack.size + 1),
        }[form]
        # R1's own slots are where R1 has them.
        for name in (
            "i_boundary",
            "i_scale",
            "i_sigma",
            "i_excess",
            "i_gain",
            "i_kn",
            "tail_end",
        ):
            assert getattr(pk, name) == getattr(base.pack, name), (form, name)


def test_at_zero_oxygen_each_form_is_r1_bit_for_bit() -> None:
    arg, sat = synthetic()
    base = model(arg, sat, "nitric_flux_wang_k2")
    p0 = r1_vector(base)
    every = np.arange(sat.size)
    want, _ = base.score(p0, every)
    for form in FORMS:
        m = model(arg, sat, form)
        p = np.concatenate([p0, np.zeros(m.pack.n_oxygen)])
        if m.pack.oxygen_depletion:
            p[m.pack.i_depletion + 2] = math.log(24.0)
        got, _ = m.score(p, every)
        assert np.array_equal(got, want), form


def test_the_pinned_sample_c() -> None:
    """X held at 120 long enough that the filter sits on it exactly; phi 50 degrees."""
    arg, sat = synthetic(drive=120.0)
    arg["harmonics"] = g.basis(
        np.full(sat.size, np.deg2rad(50.0)), np.zeros(sat.size), 2
    )
    m = model(arg, sat, "r1_oxygen_two_part")
    p = np.concatenate(
        [
            r1_vector(model(arg, sat, "nitric_flux_wang_k2")),
            [0.3, 0.1, 0.2, math.log(3.0)],
        ]
    )
    c = m.oxygen(p, np.arange(sat.size))
    # c is 0.3 less 0.331: the sum cancels, so the bound is in units of the larger term, not of c.
    depletion = np.log1p(120.0 / 15.0) * (0.1 + 0.2 * (np.sin(np.deg2rad(50.0)) ** 2 - 1.0 / 3.0))
    tolerance = 4 * ulp(max(0.3, depletion))
    assert np.all(np.abs(c - SAMPLE_C) <= tolerance), np.abs(c - SAMPLE_C).max() / ulp(depletion)
    # A planted defect: the weight without its -1/3 misses by far more than an ulp.
    planted = 0.3 - np.log1p(120.0 / 15.0) * (0.1 + 0.2 * np.sin(np.deg2rad(50.0)) ** 2)
    assert abs(planted - SAMPLE_C) > 1e3 * ulp(SAMPLE_C)


def test_the_depletion_state_is_the_held_filter() -> None:
    arg, sat = synthetic()
    m = model(arg, sat, "r1_oxygen_depletion")
    p = np.concatenate(
        [r1_vector(model(arg, sat, "nitric_flux_wang_k2")), [0.1, 0.2, math.log(18.5)]]
    )
    state = m.depletion_state(p, 18.5)
    x, decay = 0.0, math.exp(-3.0 / 18.5)
    want = np.zeros(arg["ap"].size)
    for i in range(m.first, arg["ap"].size):
        x = arg["ap"][i] + (x - arg["ap"][i]) * decay
        want[i] = x
    assert np.allclose(
        state, np.log1p(want[arg["interval"]] / 15.0), rtol=0.0, atol=1e-13
    )


def test_the_column_ratio_against_maxima() -> None:
    ratio = rows_tool.column_ratio(np.array([0.0]), math.log(R1_SCALE))[0]
    assert abs(ratio - 0.4817847255586440788) <= 4 * ulp(ratio), ratio
    sample = rows_tool.column_ratio(np.array([SAMPLE_C]), math.log(R1_SCALE) + 0.05)[0]
    assert abs(sample - SAMPLE_COLUMN) <= 4 * ulp(SAMPLE_COLUMN), (
        sample - SAMPLE_COLUMN
    ) / ulp(SAMPLE_COLUMN)


def test_a_validation_directory_never_enters_a_fit() -> None:
    for name in ("gold-on2", "tianmu-ngms", "guvi-on2"):
        try:
            fit.load_corpus(60, corpus=g.ROOT / "data" / "validation" / name)
        except SystemExit as stop:
            assert "never enter a fit" in str(stop), stop
        else:
            raise AssertionError(f"{name} entered a fit")
    # The guard reads the resolved path, so a planted symlink into GOLD's directory is refused too, and the
    # corpus itself passes.
    with tempfile.TemporaryDirectory() as scratch:
        link = pathlib.Path(scratch) / "corpus"
        link.symlink_to(g.ROOT / "data" / "validation" / "gold-on2" / "raw")
        try:
            fit.refuse_validation(link)
        except SystemExit:
            pass
        else:
            raise AssertionError("a symlink into GOLD's directory entered a fit")
    fit.refuse_validation(fit.CORPUS)


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"{len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
