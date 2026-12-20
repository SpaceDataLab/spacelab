#!/usr/bin/env python3
"""Draw the SDTM-1 paper's figures from the outputs that `tools/paper-numbers.py` saved. No fit, no data.

    uv run --project tools --locked --group figures python -I tools/paper-figures.py RUN --out DIR

RUN is the `--out` directory of a `tools/paper-numbers.py` run. The script reads only the text in it, so a
figure can show nothing the run did not print, and it draws every figure or stops: an output that is missing
from RUN, or whose command failed, is an error that names it. `--only NAME` draws one figure.

The model states are on the figure: "baseline" is the field frozen at `e06f607`, "R1" the field shipped since
`fffabad` (`docs/verification.md` §10.65). A figure shows R1 only where a section states R1's numbers, as the
list does. matplotlib is in `tools/pyproject.toml`'s `figures` group, which `just paper-figures` takes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#dddddd"
# One colour per entity, the same in every figure.
BASELINE, MSIS, R1 = "#257de0", "#f47230", "#00b894"
DPI = 200
INTERVAL = r"(\S+) \[(\S+), (\S+?)\]"


class Run:
    """The saved outputs of one run, read by command."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.record = json.loads((path / "record.json").read_text(encoding="utf-8"))[
            "commands"
        ]

    def text(self, command: str) -> str:
        entry = self.record.get(command)
        if entry is None or entry.get("exit") != 0:
            raise SystemExit(f"{self.path} holds no good output of {command!r}")
        return (
            (self.path / f"{command}.txt").read_text(encoding="utf-8").replace("−", "-")
        )

    def rows(
        self, command: str, pattern: str, block: str = ""
    ) -> list[tuple[str, ...]]:
        """Every match of `pattern`, in the block whose first line matches `block`."""
        text = self.text(command)
        if block:
            start = re.search(block, text, re.MULTILINE)
            if start is None:
                raise SystemExit(f"{command}: no block {block!r}")
            text = re.split(r"\n[ \t]*\n", text[start.start() :], maxsplit=1)[0]
        found = [match.groups() for match in re.finditer(pattern, text, re.MULTILINE)]
        if not found:
            raise SystemExit(f"{command}: nothing matches {pattern!r}")
        return found

    def one(self, command: str, pattern: str, block: str = "") -> list[float]:
        found = self.rows(command, pattern, block)
        if len(found) != 1:
            raise SystemExit(
                f"{command}: {pattern!r} matches {len(found)} times, not once"
            )
        return [float(value) for value in found[0]]


def tidy(axes: plt.Axes, grid: str) -> None:
    axes.grid(axis=grid, color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.tick_params(length=0, colors=MUTED)


def whisker(
    axes: plt.Axes,
    y: float,
    low: float,
    high: float,
    at: float,
    colour: str,
    label=None,
) -> None:
    """An interval and its point on a horizontal axis."""
    axes.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
    axes.plot(
        at, y, "o", color=colour, markersize=7, markeredgecolor=SURFACE, label=label
    )


def splits(run: Run) -> plt.Figure:
    names = {
        "family": "one mission family out",
        "storm": "one storm out",
        "joint": "storm and family out",
        "origin": "trained on the past",
    }
    table = {
        kind: run.one(
            "summary", rf"^pooled {kind}: \d+ rows, MAPE (\S+) %.*NRLMSISE-00 (\S+) %"
        )
        for kind in names
    }
    frozen = r"^frozen-2020 \| \d+ \| \d+ \| (\S+) % \| \S+ % \| (\S+) %"
    labels = [*names.values(), "frozen at 2020, on 2020-2026"]
    values = [*table.values(), run.one("summary", frozen)]
    figure, axes = plt.subplots(figsize=(6.4, 3.0))
    for y, (ours, theirs) in enumerate(values):
        axes.plot([ours, theirs], [y, y], color=GRID, linewidth=2, zorder=1)
        axes.plot(
            ours,
            y,
            "o",
            color=BASELINE,
            markersize=8,
            label="SDTM-1, baseline" if not y else None,
        )
        axes.plot(
            theirs,
            y,
            "o",
            color=MSIS,
            markersize=8,
            label="NRLMSISE-00" if not y else None,
        )
        axes.annotate(
            f"{ours:.1f}",
            (ours, y),
            (-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
        )
        axes.annotate(
            f"{theirs:.1f}",
            (theirs, y),
            (8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
        )
    axes.set_yticks(range(len(labels)), labels)
    axes.invert_yaxis()
    axes.set_xlim(0, 85)
    axes.set_xlabel("mean absolute percentage error of density, held-out rows (%)")
    tidy(axes, "x")
    figure.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.6, 1.05))
    return figure


def frozen(run: Run) -> plt.Figure:
    levels = {
        "day": "day",
        "rotation": "27-day block",
        "storm": "storm",
        "year": "year",
    }
    figure, panels = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
    for axes, block, title in zip(
        panels,
        ("^all rows: ", "^Ap >= 50: "),
        ("all rows", "days of Ap ≥ 50"),
        strict=True,
    ):
        found = {
            name: (float(at), float(low), float(high))
            for name, _, at, low, high in run.rows(
                "clusters-frozen",
                r"^(\w+) \| (\d+) \|.*\| " + INTERVAL + r"[^|]*\| \d+$",
                block,
            )
        }
        for y, level in enumerate(levels):
            at, low, high = found[level]
            whisker(axes, y, low, high, at, BASELINE)
        axes.set_yticks(range(len(levels)), levels.values())
        axes.axvline(0.0, color=MUTED, linewidth=1)
        axes.set_title(title, loc="left", fontsize=10)
        tidy(axes, "x")
    panels[0].invert_yaxis()
    panels[0].set_ylabel("resampled unit")
    figure.supxlabel(
        "SDTM-1 (baseline) minus NRLMSISE-00, percentage points, 95 % interval",
        fontsize=10,
    )
    return figure


def ladder(run: Run) -> plt.Figure:
    fields = {
        "bates": "Bates profile on the flux",
        "harmonics": "+ geography and season",
        "instant": "+ ap, held",
        "first_order": "+ first-order heating",
        "nitric": "+ nitric-oxide cooling",
        "no_gain": "+ flux saturation",
        "default": "+ flux gain (baseline)",
        "solar_wind": "+ solar wind (opt-in)",
    }
    cells = {
        field: (float(family), float(storm))
        for field, family, storm in run.rows(
            "ablation", r"^[^|\n]+ \| (\w+) \| \d+ \| (\S+) \|.*\| (\S+)$"
        )
        if field in fields
    }
    missing = set(fields) - set(cells)
    if missing:
        raise SystemExit(f"ablation: no row for {', '.join(sorted(missing))}")
    figure, axes = plt.subplots(figsize=(6.4, 3.6))
    for column, colour, label in (
        (0, BASELINE, "mission-family folds"),
        (1, MSIS, "storm-out folds"),
    ):
        values = [cells[field][column] for field in fields]
        axes.plot(
            values,
            range(len(fields)),
            "o-",
            color=colour,
            linewidth=1.5,
            markersize=7,
            label=label,
        )
    for y, field in enumerate(fields):
        left, right = sorted(cells[field])
        axes.annotate(
            f"{left:.1f}",
            (left, y),
            (-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
        )
        axes.annotate(
            f"{right:.1f}",
            (right, y),
            (8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    axes.set_yticks(range(len(fields)), fields.values())
    axes.invert_yaxis()
    axes.set_xlim(15, 52)
    axes.set_xlabel("mean absolute percentage error of density, held-out rows (%)")
    tidy(axes, "x")
    axes.legend(loc="lower right")
    return figure


def coverage(run: Run) -> plt.Figure:
    cells = [
        "low flux,\nquiet",
        "low flux,\nactive",
        "moderate,\nquiet",
        "moderate,\nactive",
        "high flux,\nquiet",
        "high flux,\nactive",
    ]
    (pooled_text,) = run.rows("uncertainty-r1", r"^bins6 \| pooled (.*)$")[0]
    pooled = [float(value) for value in pooled_text.split(" / ")]
    worst = run.rows(
        "uncertainty-r1", r"(\d+\.\d+) \(([\w-]+)\)", r"^bins6 \| worst family "
    )[:6]
    figure, axes = plt.subplots(figsize=(6.4, 3.2))
    axes.axhline(90.0, color=MUTED, linewidth=1)
    axes.annotate(
        "nominal 90 %",
        (5.45, 90.0),
        (0, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        color=MUTED,
        fontsize=8,
    )
    axes.plot(range(6), pooled, "o", color=R1, markersize=8, label="R1, all families")
    axes.plot(
        range(6),
        [float(value) for value, _ in worst],
        "D",
        color=R1,
        markerfacecolor=SURFACE,
        markersize=7,
        label="R1, the worst family, named",
    )
    for x, (value, name) in enumerate(worst):
        axes.annotate(
            name,
            (x, float(value)),
            (0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes.set_xticks(range(6), cells)
    axes.set_xlim(-0.5, 5.5)
    axes.set_ylim(78, 94)
    axes.set_ylabel("rows inside the 90 % interval (%)")
    tidy(axes, "y")
    axes.legend(loc="lower right", ncols=2)
    return figure


def spheres(run: Run) -> plt.Figure:
    arms = {
        "gfz1": "GFZ-1, 1995-1999",
        "oderacs": "ODERACS, 1994-1996",
        "starshine3": "Starshine 3, 2001-2003",
        "ande": "ANDE, 2007-2010",
    }
    table = {
        command: {
            re.sub(r"\W", "", arm).lower(): cells
            for arm, *cells in run.rows(
                command, r"^\w+\tcd_(\S+)\t(\S*)\t(\S*)\t(\S*)\t(\S*)\t(\S*)$"
            )
        }
        for command in ("peaks", "peaks-r1")
    }
    figure, axes = plt.subplots(figsize=(6.4, 2.9))
    for y, arm in enumerate(arms):
        low, high, _, bottom, top = table["peaks"][arm]
        value = float(table["peaks-r1"][arm][2])
        axes.plot(
            [float(low), float(high)],
            [y, y],
            color="#bbbbbb",
            linewidth=12,
            solid_capstyle="butt",
            label="smooth sphere, Moe and Bowman (2005)" if not y else None,
        )
        axes.plot(
            [float(bottom), float(top)],
            [y, y],
            color=BASELINE,
            linewidth=3,
            label="the baseline's six fits" if not y else None,
        )
        axes.plot(
            value,
            y,
            "o",
            color=R1,
            markersize=8,
            markeredgecolor=SURFACE,
            label="R1 frozen at 2020" if not y else None,
        )
    axes.set_yticks(range(len(arms)), arms.values())
    axes.set_ylim(len(arms) - 0.5, -0.5)
    axes.set_xlabel("drag coefficient the model needs for the observed decay")
    tidy(axes, "x")
    figure.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.07), fontsize=8)
    return figure


def extremes(run: Run) -> plt.Figure:
    events = [
        (dt.datetime.strptime(when, "%Y-%m-%d %H"), int(peak))
        for when, peak in run.rows(
            "storm-events", r"^\| \d+ \| (\d{4}-\d\d-\d\d \d\d) h \| (\d+) \|$"
        )
    ]
    ((end,),) = run.rows("storm-events", r"^\| blind window so far \| \S+ \| (\S+) \|")
    ((opened, closed),) = run.rows("storm-events", r"^\| corpus \| (\S+) \| (\S+) \|")
    opened, closed = (
        dt.datetime.fromisoformat(opened),
        dt.datetime.fromisoformat(closed),
    )
    (years,) = run.one("storm-events", r"^longest gap: .*, (\S+) years")
    figure, axes = plt.subplots(figsize=(6.8, 2.8))
    axes.axvspan(
        closed, dt.datetime.fromisoformat(end), color=MSIS, alpha=0.5, linewidth=0
    )
    axes.vlines(
        [when for when, _ in events],
        300,
        [peak for _, peak in events],
        color=BASELINE,
        linewidth=2,
    )
    axes.plot(
        [when for when, _ in events],
        [peak for _, peak in events],
        "o",
        color=BASELINE,
        markersize=6,
        markeredgecolor=SURFACE,
    )
    gap = max(itertools.pairwise(events), key=lambda pair: pair[1][0] - pair[0][0])
    left, right = gap[0][0], gap[1][0]
    axes.annotate(
        "", (left, 420), (right, 420), arrowprops={"arrowstyle": "<->", "color": MUTED}
    )
    axes.annotate(
        f"{years:.1f} years without an event",
        (left + (right - left) / 2, 420),
        (0, 5),
        textcoords="offset points",
        ha="center",
    )
    axes.annotate(
        "blind window",
        (closed, 590),
        (-4, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=MUTED,
        fontsize=8,
    )
    axes.set_xlim(
        opened - dt.timedelta(days=200),
        dt.datetime.fromisoformat(end) + dt.timedelta(days=200),
    )
    axes.set_ylim(300, 620)
    axes.set_ylabel("peak ap60 of the event")
    tidy(axes, "y")
    return figure


def orbit(run: Run) -> plt.Figure:
    pattern = r"^forecast \| (\d+) \| along \| 598 \| (\d+) \| (\d+) \| " + INTERVAL
    table = [tuple(map(float, row)) for row in run.rows("orbit", pattern)]
    hours = [row[0] for row in table]
    figure, (errors, ratio) = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for column, colour, label in (
        (1, BASELINE, "SDTM-1, baseline"),
        (2, MSIS, "NRLMSISE-00"),
    ):
        errors.plot(
            hours,
            [row[column] / 1000 for row in table],
            "o-",
            color=colour,
            linewidth=2,
            markersize=6,
            label=label,
        )
    errors.set_xticks(hours, [f"{hour:.0f}" for hour in hours])
    errors.set_xlabel("hours after the epoch")
    errors.set_ylabel("median along-track error (km)")
    errors.legend(loc="upper left")
    tidy(errors, "y")
    for y, (_, _, _, at, low, high) in enumerate(table):
        whisker(ratio, y, low, high, at, BASELINE)
    ratio.set_yticks(range(len(hours)), [f"{hour:.0f} h" for hour in hours])
    ratio.invert_yaxis()
    ratio.axvline(0.0, color=MUTED, linewidth=1)
    ratio.set_xlabel("median ln(SDTM-1 error / NRLMSISE-00 error)")
    tidy(ratio, "x")
    return figure


FIGURES: dict[str, Callable[[Run], plt.Figure]] = {
    "splits": splits,
    "frozen": frozen,
    "ladder": ladder,
    "coverage": coverage,
    "spheres": spheres,
    "extremes": extremes,
    "orbit": orbit,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run", type=Path, help="the --out directory of tools/paper-numbers.py"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=FIGURES)
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
        }
    )
    run = Run(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in [args.only] if args.only else FIGURES:
        figure = FIGURES[name](run)
        path = args.out / f"sdtm1-{name}.png"
        # No date and no version in the file, so the same outputs give the same bytes.
        figure.savefig(path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
        plt.close(figure)
        print(f"{path.name}: {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
