#!/usr/bin/env python3
"""Count the independent geomagnetic storms in GFZ's Hp60 record, and list the extreme ones.

    uv run --no-project python -I tools/storm-events.py
    uv run --no-project python -I tools/storm-events.py --markdown    # §10.68's tables

PARI/GP recomputes the probabilities, the gap and the tail fit: `derivations/ap60_storm_tail.gp`.

The definition is runs declustering, per threshold u: an hour with ap60 >= u opens a new event when more
than 48 h have passed since the last hour with ap60 >= u. An event's size is its largest ap60, its date
the first hour that reaches it, and it is counted in the window that holds that hour. A missing hour
(ap60 = -1) is no exceedance, and the output prints how many there are.

The windows are the span of the density corpus SDTM-1 is fitted to, which is the span every fold and
table is scored on, its part from 2020 on that `frozen-2020` scores, and the blind window from 2026-05-01
on, as far as the index file reaches. A window's length counts its hours, the last one included.

Two derived quantities, on the corpus's events. The chance of at least one event in a span of `t` years is
`1 - exp(-rate t)`, the rate being the corpus's events over its years: a Poisson process, which events that
come in bursts are not, so it is a cycle mean and not a forecast. The tail is a generalized Pareto
distribution fitted by maximum likelihood to the event peaks over 200 minus 200, on the record up to the
corpus's end; its shape has a 95 % profile-likelihood interval. This tool reads the index only. It reads no density, so it spends nothing of the blind window
(`docs/sdtm1-blind-protocol.md`).

Data: `data/validation/density/Hp60_ap60_complete_series.txt` (GFZ, CC BY 4.0, `gfz-hpo` in
`docs/provenance.md`). Standard library only.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "data/validation/density/Hp60_ap60_complete_series.txt"

GAP_HOURS = 48
THRESHOLDS = (100, 200, 300, 400, 600)
EXTREME = 300
CORPUS = (datetime(2000, 7, 29), datetime(2026, 4, 30, 23))
FROZEN_FROM = datetime(2020, 1, 1)
BLIND_FROM = datetime(2026, 5, 1)
YEAR_DAYS = 365.25
CHANCE_THRESHOLDS = (200, 300, 400)
CHANCE_YEARS = (0.5, 1.0, 1.5)
TAIL_FROM = 200
# Half the 0.95 quantile of chi-square with one degree of freedom: the profile interval's drop.
DROP = NormalDist().inv_cdf(0.975) ** 2 / 2
# The shapes the fit searches; a maximum or an interval end at either is refused.
SHAPES = (-0.5, 2.0)
# A forecast table's units (`docs/sdtm1-forecast-design.md`): the horizon, and the fewest storms that carry an
# interval in `docs/sdtm1-blind-protocol.md`.
HORIZON_HOURS = 72
MIN_STORMS = 10


class Event(NamedTuple):
    peak_at: datetime
    peak: int


def read_series(path: Path) -> list[tuple[datetime, int]]:
    """(start of the hour, ap60) per row; refuses a series that is not one row per hour."""
    rows: list[tuple[datetime, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        field = line.split()
        when = datetime(int(field[0]), int(field[1]), int(field[2])) + timedelta(
            hours=float(field[3])
        )
        if rows and when - rows[-1][0] != timedelta(hours=1):
            raise SystemExit(
                f"{path.name}: {when} does not follow {rows[-1][0]} by one hour"
            )
        rows.append((when, round(float(field[8]))))
    if not rows:
        raise SystemExit(f"{path.name}: no rows")
    return rows


def decluster(rows: list[tuple[datetime, int]], threshold: int) -> list[Event]:
    """The events at `threshold`, in time order."""
    events: list[Event] = []
    last: datetime | None = None
    for when, value in rows:
        if value < threshold:
            continue
        if last is None or when - last > timedelta(hours=GAP_HOURS):
            events.append(Event(when, value))
        elif value > events[-1].peak:
            events[-1] = Event(when, value)
        last = when
    return events


def within(events: list[Event], start: datetime, end: datetime) -> list[Event]:
    return [event for event in events if start <= event.peak_at <= end]


def longest_gap(events: list[Event]) -> tuple[Event, Event]:
    """The two consecutive events furthest apart."""
    if len(events) < 2:
        raise SystemExit("a gap needs two events")
    return max(
        itertools.pairwise(events), key=lambda pair: pair[1].peak_at - pair[0].peak_at
    )


def length_years(start: datetime, end: datetime) -> float:
    """The length of the hours from `start` to `end`, both included, in years of 365.25 days."""
    return ((end - start).total_seconds() / 3600 + 1) / 24 / YEAR_DAYS


def chance(rate: float, span_years: float) -> float:
    """At least one event in `span_years`, for a Poisson process of `rate` events a year."""
    return -math.expm1(-rate * span_years)


def gpd_loglik(shape: float, scale: float, excesses: list[float]) -> float:
    if shape == 0:
        return -len(excesses) * math.log(scale) - sum(excesses) / scale
    return -len(excesses) * math.log(scale) - (1 + 1 / shape) * sum(
        math.log1p(shape * y / scale) for y in excesses
    )


def gpd_scale(shape: float, excesses: list[float]) -> float:
    """The scale that maximizes the likelihood at `shape`: the root of sum y/(scale + shape y) = n/(1 + shape).

    The left side falls from +inf at the support's edge to 0, so the root is unique, and bisection finds it.
    """
    target = len(excesses) / (1 + shape)
    low = max(0.0, -shape * max(excesses))
    high = max(1.0, 2 * low)
    while sum(y / (high + shape * y) for y in excesses) > target:
        high *= 2
    while high - low > 1e-15 * high:
        middle = (low + high) / 2
        if middle in (low, high):
            break
        if sum(y / (middle + shape * y) for y in excesses) > target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def profile(shape: float, excesses: list[float]) -> float:
    return gpd_loglik(shape, gpd_scale(shape, excesses), excesses)


def gpd_fit(excesses: list[float]) -> tuple[float, float, float, float, float]:
    """Shape, scale, log-likelihood at the maximum, and the shape's 95 % profile interval."""
    low, high = SHAPES
    ratio = (math.sqrt(5) - 1) / 2
    while high - low > 1e-12:
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        if profile(a, excesses) < profile(b, excesses):
            low = a
        else:
            high = b
    shape = (low + high) / 2
    if min(abs(shape - end) for end in SHAPES) < 1e-6:
        raise SystemExit(
            f"the likelihood is largest at the search's end, shape {shape}"
        )
    best = profile(shape, excesses)

    def crossing(inside: float, outside: float) -> float:
        if profile(outside, excesses) >= best - DROP:
            raise SystemExit(f"the shape's interval reaches the search's end {outside}")
        while abs(outside - inside) > 1e-12:
            middle = (inside + outside) / 2
            if profile(middle, excesses) >= best - DROP:
                inside = middle
            else:
                outside = middle
        return (inside + outside) / 2

    return (
        shape,
        gpd_scale(shape, excesses),
        best,
        crossing(shape, SHAPES[0]),
        crossing(shape, SHAPES[1]),
    )


def windows(rows: list[tuple[datetime, int]]) -> list[tuple[str, datetime, datetime]]:
    last = rows[-1][0]
    if last < CORPUS[1]:
        raise SystemExit(f"the series ends {last}, before the corpus does")
    spans = [
        ("record", rows[0][0], last),
        ("corpus", *CORPUS),
        ("frozen-2020's span", FROZEN_FROM, CORPUS[1]),
    ]
    if last >= BLIND_FROM:
        spans.append(("blind window so far", BLIND_FROM, last))
    return spans


def years_to_storms(rate: float, issue_every_hours: int) -> float:
    """Expected years until `MIN_STORMS` peaks lie inside some issue's horizon, at `rate` storms a year.

    One issue covers its own horizon, so the share of time covered is the horizon over the spacing, at most 1.
    """
    return MIN_STORMS / (rate * min(1.0, HORIZON_HOURS / issue_every_hours))


def report(rows: list[tuple[datetime, int]], markdown: bool) -> None:
    by_threshold = {u: decluster(rows, u) for u in THRESHOLDS}
    missing = sum(value < 0 for _, value in rows)
    print(
        f"{len(rows)} hours, {missing} missing, largest ap60 {max(value for _, value in rows)}"
    )
    print()
    print(
        "| window | from | to | "
        + " | ".join(f"ap60 >= {u}" for u in THRESHOLDS)
        + " |"
    )
    print("|---|---|---|" + "---|" * len(THRESHOLDS))
    for name, start, end in windows(rows):
        counts = " | ".join(
            str(len(within(by_threshold[u], start, end))) for u in THRESHOLDS
        )
        print(f"| {name} | {start:%Y-%m-%d} | {end:%Y-%m-%d} | {counts} |")

    extreme = within(by_threshold[EXTREME], *CORPUS)
    print()
    if markdown:
        print("| event | peak (UT) | ap60 |")
        print("|---|---|---|")
    else:
        print(f"events with ap60 >= {EXTREME} in the corpus's span:")
    for number, event in enumerate(extreme, 1):
        print(f"| {number} | {event.peak_at:%Y-%m-%d %H} h | {event.peak} |")
    before, after = longest_gap(extreme)
    years = (after.peak_at - before.peak_at).total_seconds() / 86400 / YEAR_DAYS
    print()
    print(
        f"longest gap: {before.peak_at:%Y-%m-%d} to {after.peak_at:%Y-%m-%d}, {years:.1f} years "
        f"without an event of ap60 >= {EXTREME}"
    )

    span = length_years(*CORPUS)
    print()
    print(
        f"chance of at least one event in {', '.join(str(t) for t in CHANCE_YEARS)} years, "
        f"at the corpus's rate over its {span:.3f} years:"
    )
    print(
        "| ap60 | events | events a year | "
        + " | ".join(f"{t} years" for t in CHANCE_YEARS)
        + " |"
    )
    print("|---|---|---|" + "---|" * len(CHANCE_YEARS))
    for u in CHANCE_THRESHOLDS:
        count = len(within(by_threshold[u], *CORPUS))
        chances = " | ".join(f"{chance(count / span, t):.3f}" for t in CHANCE_YEARS)
        print(f"| >= {u} | {count} | {count / span:.3f} | {chances} |")

    peaks = within(decluster(rows, TAIL_FROM), rows[0][0], CORPUS[1])
    excesses = [float(event.peak - TAIL_FROM) for event in peaks]
    shape, scale, best, low, high = gpd_fit(excesses)
    print()
    print(
        f"generalized Pareto over ap60 = {TAIL_FROM}, events from {rows[0][0]:%Y-%m-%d} to "
        f"{CORPUS[1]:%Y-%m-%d}: n = {len(excesses)}"
    )
    print(
        f"shape {shape:.3f}, 95 % profile interval [{low:.3f}, {high:.3f}]; scale {scale:.2f}; "
        f"log-likelihood {best:.5f}"
    )
    print(
        f"excesses over {TAIL_FROM}, in time order: "
        + ",".join(f"{y:.0f}" for y in excesses)
    )
    print()
    print(
        f"years until {MIN_STORMS} storm peaks lie inside a {HORIZON_HOURS} h forecast, at the corpus's rate:"
    )
    print("| ap60 | storms a year | one issue a week | one issue a day |")
    print("|---|---|---|---|")
    for u in (100, 200, 300):
        rate = len(within(by_threshold[u], *CORPUS)) / span
        weekly, daily = years_to_storms(rate, 168), years_to_storms(rate, 24)
        print(f"| >= {u} | {rate:.2f} | {weekly:.1f} | {daily:.1f} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--markdown", action="store_true", help="the event list as a table"
    )
    args = parser.parse_args()
    if not SERIES.is_file():
        print(
            f"{SERIES.relative_to(ROOT)} is missing: tools/fetch-density-data.sh",
            file=sys.stderr,
        )
        return 2
    report(read_series(SERIES), args.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
