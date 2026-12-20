#!/usr/bin/env python3
"""Count the independent geomagnetic storms in GFZ's Hp60 record, and list the extreme ones.

    uv run --no-project python -I tools/storm-events.py
    uv run --no-project python -I tools/storm-events.py --markdown    # §10.68's tables

The definition is runs declustering, per threshold u: an hour with ap60 >= u opens a new event when more
than 48 h have passed since the last hour with ap60 >= u. An event's size is its largest ap60, its date
the first hour that reaches it, and it is counted in the window that holds that hour. A missing hour
(ap60 = -1) is no exceedance, and the output prints how many there are.

The windows are the span of the density corpus SDTM-1 is fitted to, which is the span every fold and
table is scored on, and the blind window from 2026-05-01 on, as far as the index file reaches. This tool
reads the index only. It reads no density, so it spends nothing of the blind window
(`docs/sdtm1-blind-protocol.md`).

Data: `data/validation/density/Hp60_ap60_complete_series.txt` (GFZ, CC BY 4.0, `gfz-hpo` in
`docs/provenance.md`). Standard library only.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "data/validation/density/Hp60_ap60_complete_series.txt"

GAP_HOURS = 48
THRESHOLDS = (100, 200, 300, 400, 600)
EXTREME = 300
CORPUS = (datetime(2000, 7, 29), datetime(2026, 4, 30, 23))
BLIND_FROM = datetime(2026, 5, 1)
YEAR_DAYS = 365.25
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


def windows(rows: list[tuple[datetime, int]]) -> list[tuple[str, datetime, datetime]]:
    last = rows[-1][0]
    if last < CORPUS[1]:
        raise SystemExit(f"the series ends {last}, before the corpus does")
    spans = [("record", rows[0][0], last), ("corpus", *CORPUS)]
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

    span = (CORPUS[1] - CORPUS[0]).total_seconds() / 86400 / YEAR_DAYS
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
