#!/usr/bin/env python3
"""`profile-identifiability.py`'s columns against Maxima's printed values, and its condition number.

The values are `derivations/sdtm_profile_identifiability.mac`'s, at the shipped sigma, which PARI recomputes by
central differences at 60 digits (`derivations/sdtm_profile_identifiability.gp`).

uv run --project tools --locked python -I tools/test_profile_identifiability.py
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "profile_identifiability", HERE / "profile-identifiability.py"
)
assert spec is not None and spec.loader is not None
tool = importlib.util.module_from_spec(spec)
sys.modules["profile_identifiability"] = tool
spec.loader.exec_module(tool)

SIGMA = 3.341439818644104e-05
HEIGHTS = np.array([200e3, 250e3, 300e3, 400e3, 500e3])
MAXIMA = {
    700.0: (
        [
            0.47114533480147847,
            0.5472166308709949,
            0.5238604817424369,
            0.4733159903067026,
            0.4129190611513973,
        ],
        [
            1.6282080693124337,
            2.866827154936166,
            3.828022314576438,
            5.673877699994253,
            6.912636110743223,
        ],
    ),
    1000.0: (
        [
            0.5540966028354409,
            0.6757571250190931,
            0.6613135556188894,
            0.5794884713688536,
            0.532382678052853,
        ],
        [
            1.2183443381514765,
            2.2762051150032545,
            3.0932151009632247,
            4.365653261657179,
            5.593517768754426,
        ],
    ),
    1200.0: (
        [
            0.5575073667925494,
            0.696775375399291,
            0.6954909368918432,
            0.6136972398606846,
            0.5548888551438208,
        ],
        [
            1.0089798142074387,
            1.963775986420432,
            2.73456175306032,
            3.8777685446431795,
            4.865869933820055,
        ],
    ),
}
COND_LOW_HIGH = {
    700.0: 3.869802814258405,
    1000.0: 3.9616929571340136,
    1200.0: 3.9815301294497494,
}


def agrees(columns) -> bool:
    for t_inf, (want_s, want_t) in MAXIMA.items():
        c_s, c_t = columns(np.full(5, t_inf), SIGMA, tool.g.geopotential(HEIGHTS))
        if not (
            np.allclose(c_s, want_s, rtol=1e-12, atol=0)
            and np.allclose(c_t, want_t, rtol=1e-12, atol=0)
        ):
            return False
    return True


def test_the_columns_are_maximas() -> None:
    assert agrees(tool.columns)


def test_the_columns_at_the_frozen_fields_sigma_are_caught() -> None:
    # The planted defect: the frozen-2020 field's sigma, 10 % below the shipped one, read in its place.
    def planted(t_inf, sigma, zeta):
        return tool.columns(t_inf, 2.990897241373626e-05, zeta)

    assert not agrees(planted)


def test_the_condition_number_at_two_heights_is_maximas() -> None:
    zeta = tool.g.geopotential(np.array([250e3, 480e3]))
    for t_inf, want in COND_LOW_HIGH.items():
        c_s, c_t = tool.columns(np.full(2, t_inf), SIGMA, zeta)
        assert abs(tool.condition(np.column_stack([c_s, c_t])) - want) < 1e-10 * want


def test_the_condition_number_ignores_the_columns_units_and_sees_parallel_columns() -> (
    None
):
    a = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 0.5]])
    assert abs(tool.condition(a) - tool.condition(a * np.array([1e3, 1e-3]))) < 1e-9
    parallel = np.column_stack([a[:, 0], 2.0 * a[:, 0] + 1e-9 * a[:, 1]])
    assert tool.condition(parallel) > 1e8


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
