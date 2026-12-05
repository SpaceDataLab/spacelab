#!/usr/bin/env python3
"""`drag-weighted-residual.py`'s quadrature against the closed forms of `derivations/drag_weighted_drift.mac`,
its row rule, and its rank correlation.

uv run --project tools --locked python -I tools/test_drag_weighted_residual.py
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import pathlib
import sys

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "drag_weighted_residual", HERE / "drag-weighted-residual.py"
)
assert spec is not None and spec.loader is not None
tool = importlib.util.module_from_spec(spec)
sys.modules["drag_weighted_residual"] = tool
spec.loader.exec_module(tool)

T = tool.HORIZON
N = 1.1e-3
ADOT = -2.0e-3  # m/s
EPS = 0.2


def constant_case(drift) -> bool:
    """Item 6 of the derivation: constant adot0 and eps give -(3/4) n adot0 eps T^2, which the cell rule
    integrates exactly, rows at the cells' centres or on a grid with both ends."""
    want = -0.75 * N * ADOT * EPS * T**2
    h = T / 36
    centred = (np.arange(36) + 0.5) * h
    ends = np.linspace(0.0, T, 37)
    return all(
        abs(drift(tau, np.full(tau.size, ADOT), np.full(tau.size, EPS), N) - want) <= 1e-12 * abs(want)
        for tau in (centred, ends)
    )


def test_the_cells_tile_the_horizon() -> None:
    tau = np.array([100.0, 7300.0, 14500.0, 250000.0])
    w = tool.cell_widths(tau, T)
    assert abs(w.sum() - T) < 1e-9 and np.all(w > 0)
    assert abs(w[0] - 3700.0) < 1e-9 and abs(w[-1] - (T - (14500.0 + 250000.0) / 2)) < 1e-9


def test_the_constant_case_is_the_closed_form() -> None:
    assert constant_case(tool.drift)


def test_a_drift_without_its_weight_is_caught() -> None:
    # The planted defect: the single integral, the (T - tau) weight dropped.
    def planted(tau, adot0, eps, n, horizon=T):
        return float(-1.5 * n * np.sum(adot0 * eps * tool.cell_widths(tau, horizon)))

    assert not constant_case(planted)


def test_a_dense_smooth_case_converges_to_the_integral() -> None:
    # adot0 eps = cos(w tau): int_0^T (T - tau) cos(w tau) dtau = (1 - cos w T)/w^2 (Maxima, item 3's g).
    w = 2 * np.pi / 5000.0
    want = -1.5 * N * (1 - np.cos(w * T)) / w**2
    errors = []
    for m in (2000, 4000):
        tau = (np.arange(m) + 0.5) * T / m
        errors.append(abs(tool.drift(tau, np.cos(w * tau), np.ones(m), N) - want))
    assert errors[0] < 2e-3 * abs(want) and errors[1] < errors[0] / 3.5


def test_too_dense_a_model_runs_ahead() -> None:
    tau = np.linspace(0.0, T, 37)
    assert tool.drift(tau, np.full(37, ADOT), np.full(37, 0.1), N) > 0


def rows(hours: np.ndarray, epoch: dt.datetime, residual: float = 0.1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "t": [epoch + dt.timedelta(hours=float(h)) for h in hours],
            "altitude": np.full(hours.size, 450e3),
            "rho": np.full(hours.size, 2e-12),
            "residual": np.full(hours.size, residual),
        }
    )


def test_the_row_rule() -> None:
    epoch = dt.datetime(2021, 3, 1)
    full = np.arange(-24.0, 72.1, 2.0)
    j, why, _ = tool.arc_j(rows(full, epoch), epoch)
    # A constant residual is the fit span's level: nothing is left to drift.
    assert why == "" and abs(j) < 1e-9
    assert tool.arc_j(rows(full[full >= -16], epoch), epoch)[1] == "8 fit-span rows"
    assert tool.arc_j(rows(full[(full < 0) | (full > 20)], epoch), epoch)[0] is None
    gap = full[(full < 10) | (full > 17)]
    assert tool.arc_j(rows(gap, epoch), epoch)[1].startswith("a gap of 10.0 h")


def test_the_rank_correlation_and_its_epochs() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert abs(tool.spearman(x, x**3) - 1.0) < 1e-15
    assert abs(tool.spearman(x, -x) + 1.0) < 1e-15
    value, low, high = tool.clustered(x, x**3, np.array(list("aabbcc")), tool.spearman, 200)
    assert max(abs(value - 1.0), abs(low - 1.0), abs(high - 1.0)) < 1e-12


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
