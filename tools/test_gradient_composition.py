#!/usr/bin/env python3
"""R2 W5's profile on MSIS's gradient form and the boundary's oxygen and helium levels in
`tools/fit-sdtm-corpus.py` (`docs/sdtm-selection-ledger.md` R14, `docs/verification.md` §10.73,
`derivations/sdtm_gradient_composition.mac`).

    uv run --project tools --locked python -I tools/test_gradient_composition.py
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


shape = load("test_helium_shape", "test_helium_shape.py")
harness, fit, g = shape.harness, shape.fit, shape.g
synthetic, model, base_vector = shape.synthetic, shape.model, shape.base_vector
FORMS = ("r1_gradient", "r1_gradient_composition", "r1_gradient_composition_helium")
EXTRA = {
    "r1_gradient": 0,
    "r1_gradient_composition": 2,
    "r1_gradient_composition_helium": 6,
}


def test_the_forms_are_the_free_boundary_with_their_slots_last() -> None:
    arg, sat = synthetic()
    base = model(arg, sat, "r1_boundary_free")
    for form in FORMS:
        m = model(arg, sat, form)
        pk = m.pack
        assert pk.size == base.pack.size + EXTRA[form], form
        assert pk.sigma_gradient and not pk.sigma_temperature, form
        assert pk.i_q == -1, form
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
    m = model(arg, sat, "r1_gradient_composition")
    assert (m.pack.n_helium, m.pack.i_quiet, m.pack.i_helium) == (
        1,
        base.pack.size,
        base.pack.size + 1,
    )
    m = model(arg, sat, "r1_gradient_composition_helium")
    assert (m.pack.n_helium, m.pack.i_quiet, m.pack.i_helium) == (
        5,
        base.pack.size,
        base.pack.size + 1,
    )


def test_the_gradient_form_is_the_shape_at_q_one_bit_for_bit() -> None:
    """`r1_gradient` is `r1_sigma_temperature` with `q` held at 1: the same residual and chain."""
    arg, sat = synthetic()
    m = model(arg, sat, "r1_gradient")
    r13 = model(arg, sat, "r1_sigma_temperature")
    p = base_vector(m)
    every = np.arange(sat.size)
    got, chain = m.score(p, every)
    want, want_chain = r13.score(np.concatenate([p, [1.0]]), every)
    assert np.array_equal(got, want)
    assert np.array_equal(chain, want_chain)
    # A planted defect: q at 0, Bates's constant shape, is not the gradient form.
    planted, _ = r13.score(np.concatenate([p, [0.0]]), every)
    assert not np.allclose(planted, got, rtol=1e-6, atol=1e-6)


def test_the_boundary_gradient_does_not_depend_on_t_inf() -> None:
    """`sigma (T_inf - T0)` is `600 K sigma0` at every row (`sdtm_gradient_composition.mac` 11), in K/km."""
    arg, sat = synthetic()
    m = model(arg, sat, "r1_gradient")
    p = base_vector(m)
    every = np.arange(sat.size)
    t_inf, _ = m.temperature(p, every, m.design_at(p))
    assert np.ptp(t_inf) > 50.0
    gradient = m.shape_rows(p, every, t_inf) * (t_inf - g.BOUNDARY_TEMPERATURE) * 1.0e3
    want = p[m.pack.i_sigma] * 1.0e-5 * 600.0 * 1.0e3
    assert np.all(np.abs(gradient / want - 1.0) <= 4 * math.ulp(1.0)), np.abs(
        gradient / want - 1.0
    ).max()


def test_the_bounds_are_the_registered_ones() -> None:
    """`sigma0` in 1e-5/m spans 10-50 K/km over 600 K; the start, 12 K/km, lies inside; every other bound is R13's."""
    arg, sat = synthetic()
    assert fit.GRADIENT_BOUNDS == (10.0, 50.0)
    assert fit.OXYGEN_QUIET_BOUNDS == (-1.0, 1.5)
    for form in FORMS:
        m = model(arg, sat, form)
        start, lower, upper = m.start_and_bounds()
        i = m.pack.i_sigma
        k_per_km = np.array([lower[i], start[i], upper[i]]) * 1.0e-5 * 600.0 * 1.0e3
        assert np.allclose(
            k_per_km, [10.0, 12.0, 50.0], rtol=4 * math.ulp(1.0), atol=0.0
        ), (form, k_per_km)
        if m.pack.oxygen_quiet:
            assert (
                lower[m.pack.i_quiet],
                upper[m.pack.i_quiet],
                start[m.pack.i_quiet],
            ) == (-1.0, 1.5, 0.0)
        if m.pack.helium:
            h = slice(m.pack.i_helium, m.pack.i_helium + m.pack.n_helium)
            assert (
                np.all(lower[h] == -3.0)
                and np.all(upper[h] == 3.0)
                and np.all(start[h] == 0.0)
            ), form
    # The reference keeps Bates's bound, 0.06/km: 36 K/km at 600 K, not the gradient form's 50.
    base = model(arg, sat, "r1_boundary_free")
    _, _, upper = base.start_and_bounds()
    assert upper[base.pack.i_sigma] == 6.0


def test_at_zero_each_composition_nests_the_form_before_it_bit_for_bit() -> None:
    """`c_O` and `h0` at 0 give `r1_gradient`; the four structure terms at 0 give `r1_gradient_composition`."""
    arg, sat = synthetic()
    every = np.arange(sat.size)
    m1 = model(arg, sat, "r1_gradient")
    p1 = base_vector(m1)
    m2 = model(arg, sat, "r1_gradient_composition")
    m3 = model(arg, sat, "r1_gradient_composition_helium")
    for a, b in (
        (m1.score(p1, every), m2.score(np.concatenate([p1, [0.0, 0.0]]), every)),
    ):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    p2 = np.concatenate([p1, [-0.2, -0.7]])
    p3 = np.concatenate([p1, [-0.2, -0.7, 0.0, 0.0, 0.0, 0.0]])
    a, b = m2.score(p2, every), m3.score(p3, every)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    # A planted defect: the helium level read as oxygen's moves the residual.
    swapped = np.concatenate([p1, [-0.7, -0.2]])
    assert not np.allclose(m2.score(swapped, every)[0], a[0], rtol=1e-9, atol=1e-9)


def test_the_composition_columns_are_the_mass_fractions() -> None:
    """d ln rho/dc_O = w_O and d ln rho/dh0 = w_He Y00, through the fit's own Jacobian (forward step 1e-4)."""
    arg, sat = synthetic()
    m = model(arg, sat, "r1_gradient_composition")
    p = np.concatenate([base_vector(model(arg, sat, "r1_gradient")), [-0.2, -0.7]])
    every = np.arange(sat.size)
    jac = m.jacobian(p, every)[: sat.size]
    t_inf, _ = m.temperature(p, every, m.design_at(p))
    sigma = m.shape_rows(p, every, t_inf)
    t = t_inf - (t_inf - g.BOUNDARY_TEMPERATURE) * np.exp(-sigma * arg["zeta"])
    integral = (sigma * arg["zeta"] + np.log(t / g.BOUNDARY_TEMPERATURE)) / (
        sigma * t_inf
    )
    part = (
        g.MASS
        * g.NUMBER
        * (g.BOUNDARY_TEMPERATURE / t)[:, None] ** (1.0 + g.ALPHA)
        * np.exp(-np.outer(integral, g.MASS * g.BOUNDARY_GRAVITY / g.BOLTZMANN))
    )
    part[:, g.OXYGEN] *= np.exp(-0.2)
    part[:, g.HELIUM] *= np.exp(-0.7)
    w = part / part.sum(axis=1)[:, None]
    assert np.allclose(jac[:, m.pack.i_quiet], w[:, g.OXYGEN], rtol=0.0, atol=2e-4)
    assert np.allclose(
        jac[:, m.pack.i_helium],
        w[:, g.HELIUM] * arg["harmonics"][:, 0],
        rtol=0.0,
        atol=2e-4,
    )
    # A planted defect: oxygen's fraction is not helium's column.
    assert not np.allclose(jac[:, m.pack.i_helium], w[:, g.OXYGEN], rtol=0.0, atol=2e-4)


def test_the_coefficients_chain_is_the_derivative_in_the_exponent() -> None:
    """On the gradient form the chain is d ln rho/dE with q = 1 (`sdtm_helium_shape.mac` 8), by central differences."""
    arg, sat = synthetic()
    m = model(arg, sat, "r1_gradient_composition_helium")
    p = np.concatenate([base_vector(model(arg, sat, "r1_gradient")), [-0.2, -0.7, 0.1, 0.2, 0.3, -0.1]])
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


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"{len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
