#!/usr/bin/env python3
"""`season-harmonics.py`'s fit against series whose season is planted, and its checks on a planted defect.

uv run --project tools --locked python -I tools/test_season_harmonics.py
"""

from __future__ import annotations

import importlib.util
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "season_harmonics", HERE / "season-harmonics.py"
)
assert spec is not None and spec.loader is not None
tool = importlib.util.module_from_spec(spec)
sys.modules["season_harmonics"] = tool
spec.loader.exec_module(tool)

PLANTED = np.array([0.03, -0.02, 0.015, 0.01])


def synthetic(seed: int = 7) -> tuple[np.ndarray, ...]:
    """Three satellites at their own levels over eight years, a planted season, and noise."""
    rng = np.random.default_rng(seed)
    n = 24_000
    year = rng.integers(2010, 2018, n)
    doy = rng.uniform(1.0, 366.0, n)
    sat = rng.choice(np.array(["GA", "GB", "CH"]), n)
    level = np.select([sat == "GA", sat == "GB"], [0.2, -0.1], 0.05)
    w = 2.0 * np.pi * doy / tool.YEAR_DAYS
    season = PLANTED @ np.array([np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    residual = level + season + rng.normal(0.0, 0.05, n)
    return doy, residual, sat, year


def recovered(result: dict) -> bool:
    """Each planted coefficient within 0.002 of its fit and inside its 95 % interval."""
    for j, value in enumerate(PLANTED):
        low, high = tool.interval(result["draws"][:, j])
        if abs(result["point"][j] - value) > 0.002 or not low <= value <= high:
            return False
    return True


def test_the_fit_recovers_a_planted_season_under_satellite_levels() -> None:
    doy, residual, sat, year = synthetic()
    result = tool.fit_group(doy, residual, sat, year, 400)
    assert result["years"] == 8 and result["sats"] == "CH GA GB"
    assert recovered(result)


def test_a_shifted_calendar_is_caught() -> None:
    # The planted defect: the regressors read a calendar a quarter of a year off.
    doy, residual, sat, year = synthetic()
    result = tool.fit_group(doy + 91.3, residual, sat, year, 400)
    assert not recovered(result)


def test_without_its_intercepts_the_level_aliases_into_the_season() -> None:
    # One satellite flies only in the first half of the year: with one common intercept its level would
    # look like an annual term. The per-satellite intercepts keep it out.
    rng = np.random.default_rng(3)
    n = 20_000
    doy = rng.uniform(1.0, 366.0, n)
    sat = np.where(doy < 183.0, "GO", "CH")
    year = rng.integers(2010, 2014, n)
    residual = np.where(sat == "GO", 0.3, 0.0) + rng.normal(0.0, 0.01, n)
    result = tool.fit_group(doy, residual, sat, year, 100)
    assert np.all(np.abs(result["point"]) < 2e-3), result["point"]
    one = tool.fit_group(doy, residual, np.full(n, "CH"), year, 100)
    assert abs(one["point"][1]) > 0.1


def test_few_years_enumerate_every_resample() -> None:
    doy, residual, sat, year = synthetic()
    keep = year < 2013
    result = tool.fit_group(doy[keep], residual[keep], sat[keep], year[keep], 400)
    assert result["draws"].shape == (27, 4)


def test_the_day_of_the_maximum() -> None:
    assert abs(tool.peak_day(1.0, 0.0, 1)) < 1e-12
    assert abs(tool.peak_day(0.0, 1.0, 1) - tool.YEAR_DAYS / 4) < 1e-9
    assert abs(tool.peak_day(0.0, 1.0, 2) - tool.YEAR_DAYS / 8) < 1e-9
    assert abs(tool.peak_day(-1.0, 0.0, 2) - tool.YEAR_DAYS / 4) < 1e-9


def test_the_pari_check_passes_and_fails_on_a_planted_coefficient() -> None:
    if shutil.which("gp") is None:
        print("skip: gp not installed")
        return
    doy, residual, sat, year = synthetic()
    result = tool.fit_group(doy, residual, sat, year, 10)
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "check.gp"
        outputs = []
        for shift in (0.0, 1e-6):
            planted = dict(result, point=result["point"] + np.array([shift, 0, 0, 0]))
            tool.pari_check(planted, path)
            done = subprocess.run(
                ["gp", "-q", "-f", str(path)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert "***" not in done.stdout + done.stderr, done.stdout + done.stderr
            outputs.append(done.stdout)
        assert "PASS" in outputs[0] and "FAIL" not in outputs[0]
        assert "FAIL" in outputs[1]


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
