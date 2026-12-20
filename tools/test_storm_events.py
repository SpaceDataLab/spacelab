#!/usr/bin/env python3
"""The declustering of `tools/storm-events.py` on series whose events are known by construction.

uv run --no-project python -I tools/test_storm_events.py
"""

from __future__ import annotations

import importlib.util
import math
import statistics
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "storm_events", Path(__file__).with_name("storm-events.py")
)
assert spec is not None and spec.loader is not None
storms = importlib.util.module_from_spec(spec)
sys.modules["storm_events"] = storms
spec.loader.exec_module(storms)

START = datetime(2000, 1, 1)


def series(hours: int, peaks: dict[int, int]) -> list[tuple[datetime, int]]:
    return [(START + timedelta(hours=h), peaks.get(h, 0)) for h in range(hours)]


def at(event) -> tuple[int, int]:
    return round((event.peak_at - START).total_seconds() / 3600), event.peak


def test_gap_of_48_hours_is_one_event_and_49_is_two() -> None:
    assert [at(e) for e in storms.decluster(series(200, {10: 300, 58: 310}), 300)] == [
        (58, 310)
    ]
    assert len(storms.decluster(series(200, {10: 300, 59: 310}), 300)) == 2


def test_gap_runs_from_the_last_exceedance_not_the_first() -> None:
    chain = {0: 100, 40: 100, 80: 100, 120: 100}
    assert len(storms.decluster(series(200, chain), 100)) == 1


def test_event_is_dated_at_its_first_maximum() -> None:
    events = storms.decluster(series(50, {5: 200, 8: 456, 9: 456, 12: 300}), 200)
    assert [at(e) for e in events] == [(8, 456)]


def test_threshold_is_inclusive_and_missing_hours_do_not_count() -> None:
    rows = series(100, {5: 299, 60: 300, 70: -1})
    assert [at(e) for e in storms.decluster(rows, 300)] == [(60, 300)]


def test_longest_gap_and_window_ends() -> None:
    events = storms.decluster(series(1000, {10: 300, 100: 300, 900: 300}), 300)
    assert [at(e)[0] for e in storms.longest_gap(events)] == [100, 900]
    assert (
        len(
            storms.within(
                events, START + timedelta(hours=100), START + timedelta(hours=900)
            )
        )
        == 2
    )


def test_a_hole_in_the_series_is_refused() -> None:
    row = "{:%Y %m %d} {:04.1f} {:04.1f} 0.0 0.0 0.0 {} 1\n"
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "series.txt"
        stamps = [START, START + timedelta(hours=1), START + timedelta(hours=3)]
        lines = [row.format(t, t.hour, t.hour + 0.5, 7) for t in stamps]
        path.write_text("# header\n" + "".join(lines[:2]), encoding="utf-8")
        assert [value for _, value in storms.read_series(path)] == [7, 7]
        path.write_text("# header\n" + "".join(lines), encoding="utf-8")
        try:
            storms.read_series(path)
        except SystemExit as refused:
            assert "does not follow" in str(refused)
        else:
            raise AssertionError("a missing hour passed")


def test_years_to_ten_storms_follow_the_covered_share() -> None:
    assert storms.years_to_storms(5.0, 24) == storms.years_to_storms(5.0, 72) == 2.0
    assert abs(storms.years_to_storms(5.0, 168) - 2.0 * 168 / 72) < 1e-12


def test_a_window_counts_its_last_hour_and_a_chance_is_poisson() -> None:
    assert storms.length_years(START, START) == 1 / 24 / 365.25
    assert storms.chance(0.0, 1.0) == 0.0
    assert abs(storms.chance(2.0, 0.5) - (1 - math.exp(-1.0))) < 1e-15


def quantiles(shape: float, scale: float, n: int) -> list[float]:
    """A sample that sits at a generalized Pareto distribution's quantiles (i - 1/2)/n."""
    return [
        scale / shape * ((1 - (i - 0.5) / n) ** -shape - 1) for i in range(1, n + 1)
    ]


def test_the_tail_fit_solves_its_score_equations_and_its_interval_drops_by_the_quantile() -> (
    None
):
    y = quantiles(0.2, 50.0, 200)
    shape, scale, best, low, high = storms.gpd_fit(y)
    assert abs(shape - 0.2) < 0.05 and abs(scale - 50.0) < 5.0
    by_scale = -len(y) + (1 + shape) * sum(v / (scale + shape * v) for v in y)
    by_shape = sum(math.log1p(shape * v / scale) for v in y) / shape**2 - (
        1 + 1 / shape
    ) * sum(v / (scale + shape * v) for v in y)
    assert abs(by_scale) < 1e-9 and abs(by_shape) < 1e-4
    assert abs(best - storms.gpd_loglik(shape, scale, y)) < 1e-12
    for end in (low, high):
        assert abs(storms.profile(end, y) - (best - storms.DROP)) < 1e-6
    assert low < shape < high
    assert abs(statistics.NormalDist().cdf(math.sqrt(2 * storms.DROP)) - 0.975) < 1e-12


def test_the_tail_likelihood_is_continuous_at_shape_zero() -> None:
    y = quantiles(0.1, 30.0, 50)
    assert (
        abs(storms.gpd_loglik(0.0, 30.0, y) - storms.gpd_loglik(1e-9, 30.0, y)) < 1e-5
    )


def main() -> int:
    tests = [
        value for name, value in sorted(globals().items()) if name.startswith("test_")
    ]
    for test in tests:
        test()
    print(f"storm-events: {len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
