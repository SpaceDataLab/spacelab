#!/usr/bin/env python3
"""R2 W4's helium boundary and shape that follows `T_inf` in `tools/fit-sdtm-corpus.py`, against
`derivations/sdtm_helium_shape.mac` (`docs/sdtm-selection-ledger.md` R13, `docs/verification.md` §10.72).

The pinned sample is the derivation's: `T_inf` 900 K at 450 km, `sigma0` 3.3e-5 per m, `q` 0.4, the five `h`
(0.2, -0.1, 0.3, 0.05, -0.07), latitude 50 degrees, day of the year 80.5. PARI/GP at 60 digits
(`sdtm_helium_shape.gp`) checks that the three doubles below are within one ulp of the exact values.

    uv run --project tools --locked python -I tools/test_helium_shape.py
"""

from __future__ import annotations

import importlib.util
import math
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


harness = load("evaluate_sdtm", "evaluate-sdtm.py")
fit, g = harness.fit, harness.g
SAMPLE_SIGMA = 3.494403909537989e-05
SAMPLE_C = 0.24337995872815624
SAMPLE_RHO = 9.936778105587378e-13
SAMPLE_H = (0.2, -0.1, 0.3, 0.05, -0.07)
FORMS = ("r1_helium", "r1_sigma_temperature", "r1_helium_sigma")
EXTRA = {"r1_helium": 5, "r1_sigma_temperature": 1, "r1_helium_sigma": 6}


def synthetic(n: int = 240, intervals: int = 1200):
    """A small corpus on the 3-hourly grid: rows at 250-520 km at every latitude, a random drive."""
    rng = np.random.default_rng(20261221)
    latitude = np.deg2rad(np.linspace(-87.0, 87.0, n))
    lst = rng.uniform(0.0, 24.0, n)
    arg = {
        "zeta": g.geopotential(rng.uniform(250e3, 520e3, n)),
        "harmonics": g.basis(latitude, lst, 2),
        "f107": rng.uniform(70.0, 220.0, n),
        "f107a": rng.uniform(70.0, 200.0, n),
        "doy": rng.uniform(1.0, 365.0, n),
        "interval": np.sort(rng.integers(intervals // 2, intervals, n)),
        "ap": rng.gamma(0.6, 25.0, intervals),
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


def base_vector(m) -> np.ndarray:
    """A vector of `r1_boundary_free`'s form at its fit's start, with a coefficient pattern so `T_inf` varies."""
    p = np.zeros(m.pack.size)
    p[0] = np.log(700.0)
    p[1 : m.pack.n_c] = np.linspace(-0.02, 0.02, m.pack.n_c - 1)
    p[[m.pack.i_onset, m.pack.i_gap, m.pack.i_cool]] = np.log([6.0, 20.0, 300.0])
    p[m.pack.i_boundary] = -1.2
    p[m.pack.i_sigma] = 3.337
    p[m.pack.i_excess] = math.log(0.5)
    return p


def test_the_forms_are_the_free_boundary_with_their_slots_last() -> None:
    arg, sat = synthetic()
    base = model(arg, sat, "r1_boundary_free")
    for form in FORMS:
        m = model(arg, sat, form)
        pk = m.pack
        assert pk.size == base.pack.size + EXTRA[form], form
        assert pk.core == base.pack.size, form
        assert pk.i_helium == (base.pack.size if pk.helium else -1), form
        want_q = base.pack.size + 5 * int(pk.helium) if pk.sigma_temperature else -1
        assert pk.i_q == want_q, form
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
        assert m.boundary_bound == 3.0


def test_at_zero_each_form_is_the_free_boundary_bit_for_bit() -> None:
    """Helium's `h` at 0 and `q` at 0 are the limit `r1_boundary_free` (ledger R13: every candidate nests it)."""
    arg, sat = synthetic()
    base = model(arg, sat, "r1_boundary_free")
    p0 = base_vector(base)
    every = np.arange(sat.size)
    want, want_chain = base.score(p0, every)
    for form in FORMS:
        m = model(arg, sat, form)
        p = np.concatenate([p0, np.zeros(EXTRA[form])])
        got, chain = m.score(p, every)
        assert np.array_equal(got, want), form
        assert np.array_equal(chain, want_chain), form


def test_the_pinned_sample() -> None:
    """sigma, c and the density of the derivation's sample, each within a few ulps of PARI's exact value."""
    n = 2
    arg, sat = synthetic(n=n)
    arg["zeta"] = g.geopotential(np.full(n, 450.0e3))
    arg["harmonics"] = g.basis(np.full(n, np.deg2rad(50.0)), np.zeros(n), 2)
    arg["doy"] = np.full(n, 80.5)
    m = model(arg, sat, "r1_helium_sigma")
    p = np.zeros(m.pack.size)
    p[m.pack.i_sigma] = 3.3
    p[m.pack.i_q] = 0.4
    p[m.pack.i_helium : m.pack.i_helium + 5] = SAMPLE_H
    index = np.arange(n)
    t_inf = np.full(n, 900.0)
    sigma = m.shape_rows(p, index, t_inf)
    c = m.helium(p, index)
    ln_rho, _ = g.profile(t_inf, sigma, arg["zeta"], None, c)
    assert np.all(np.abs(sigma - SAMPLE_SIGMA) <= 4 * math.ulp(SAMPLE_SIGMA)), (
        sigma - SAMPLE_SIGMA
    )
    assert np.all(np.abs(c - SAMPLE_C) <= 4 * math.ulp(1.0)), c - SAMPLE_C
    rho = np.exp(ln_rho)
    # ln rho is about -27.6, so exp carries its absolute error 27.6 ulp(1) relative.
    assert np.all(np.abs(rho / SAMPLE_RHO - 1.0) <= 64 * math.ulp(1.0)), (
        rho / SAMPLE_RHO - 1.0
    )
    # A planted defect: the shape with +q misses by far more.
    planted = 3.3e-5 * (520.0 / 600.0) ** 0.4
    assert abs(planted - SAMPLE_SIGMA) > 1e6 * math.ulp(SAMPLE_SIGMA)


def test_the_coefficients_chain_is_the_derivative_in_the_exponent() -> None:
    """With the shape following T_inf, score's chain is d ln rho/dE (`sdtm_helium_shape.mac` 8): each design column
    times it is the derivative of the residual in that coefficient, by central differences."""
    arg, sat = synthetic()
    m = model(arg, sat, "r1_helium_sigma")
    p = np.concatenate(
        [
            base_vector(model(arg, sat, "r1_boundary_free")),
            [0.2, -0.1, 0.3, 0.05, -0.07, 0.6],
        ]
    )
    every = np.arange(sat.size)
    design = m.design_at(p)
    _, chain = m.score(p, every)
    for j in (0, 3, m.pack.n_c - 1):
        h = 1e-5
        up, dn = p.copy(), p.copy()
        up[j] += h
        dn[j] -= h
        numeric = (m.score(up, every)[0] - m.score(dn, every)[0]) / (2 * h)
        assert np.allclose(design[every, j] * chain, numeric, rtol=1e-7, atol=1e-8), j
    # A planted defect: the chain without its sigma term misses.
    no_sigma = m.score(p, every)[1] + p[m.pack.i_q] * m.shape_rows(
        p, every, m.temperature(p, every, design)[0]
    ) * (
        fit.profile_sigma(
            m.temperature(p, every, design)[0],
            m.shape_rows(p, every, m.temperature(p, every, design)[0]),
            arg["zeta"],
            None,
            m.helium(p, every),
        )
    )
    j = 0
    up, dn = p.copy(), p.copy()
    up[j] += 1e-6
    dn[j] -= 1e-6
    numeric = (m.score(up, every)[0] - m.score(dn, every)[0]) / 2e-6
    assert not np.allclose(design[every, j] * no_sigma, numeric, rtol=1e-7, atol=1e-8)


def test_profile_sigma_is_the_derivative_in_sigma() -> None:
    arg, _ = synthetic()
    t_inf = np.linspace(500.0, 1600.0, arg["zeta"].size)
    sigma = np.full(t_inf.size, 3.2e-5)
    c = np.linspace(-0.5, 0.5, t_inf.size)
    h = 1e-9
    numeric = (
        g.profile(t_inf, sigma + h, arg["zeta"], None, c)[0]
        - g.profile(t_inf, sigma - h, arg["zeta"], None, c)[0]
    ) / (2 * h)
    assert np.allclose(
        fit.profile_sigma(t_inf, sigma, arg["zeta"], None, c),
        numeric,
        rtol=1e-6,
        atol=0.0,
    )


def test_helium_columns_are_its_mass_fraction() -> None:
    """d ln rho/dh_k = w_He Y_k (`sdtm_helium_shape.mac` 11), through the fit's own Jacobian."""
    arg, sat = synthetic()
    m = model(arg, sat, "r1_helium")
    p = np.concatenate([base_vector(model(arg, sat, "r1_boundary_free")), SAMPLE_H])
    every = np.arange(sat.size)
    jac = m.jacobian(p, every)[: sat.size]
    t_inf, _ = m.temperature(p, every, m.design_at(p))
    sigma = m.shape_rows(p, every, t_inf)
    decay = np.exp(-sigma * arg["zeta"])
    t = t_inf - (t_inf - g.BOUNDARY_TEMPERATURE) * decay
    integral = (sigma * arg["zeta"] + np.log(t / g.BOUNDARY_TEMPERATURE)) / (
        sigma * t_inf
    )
    part = (
        g.MASS
        * g.NUMBER
        * (g.BOUNDARY_TEMPERATURE / t)[:, None] ** (1.0 + g.ALPHA)
        * np.exp(-np.outer(integral, g.MASS * g.BOUNDARY_GRAVITY / g.BOLTZMANN))
    )
    part[:, g.HELIUM] *= np.exp(m.helium(p, every))
    w = part[:, g.HELIUM] / part.sum(axis=1)
    want = w[:, None] * m.helium_terms
    i = m.pack.i_helium
    # The fit takes these columns by a forward difference of 1e-4.
    assert np.allclose(jac[:, i : i + 5], want, rtol=0.0, atol=2e-4), np.abs(
        jac[:, i : i + 5] - want
    ).max()


def test_the_bounds_are_the_registered_ones() -> None:
    arg, sat = synthetic()
    m = model(arg, sat, "r1_helium_sigma")
    assert fit.HELIUM_BOUNDS == (-3.0, 3.0)
    assert fit.SIGMA_TEMPERATURE_BOUNDS == (-3.0, 3.0)
    assert fit.SIGMA_TEMPERATURE_REFERENCE == 600.0
    assert m.boundary_bound == 3.0


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"{len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
