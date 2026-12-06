#!/usr/bin/env python3
"""Which hours a tail above the solar-wind coupling map's last knot could move: `plans/18` Ф23.N, ledger row R7.

The map (`fit-sdtm-corpus.py`'s `coupling_map`, the solar-wind field's `CouplingMap`) puts one knot per `ap60`
class at the coupling's quantile at the class's mid-probability, and holds the last knot's `ap60` above it. R7's
tail changes the map only above that knot. This tool builds the map over every hour both series have, as
`newell_driver` does for the field's fits, and prints the last knot, the hours above it, and for each window of
R7's case and the two largest named storms of §10.34 the largest coupling as a share of the knot. No fit is read.

    uv run --project tools --locked python -I tools/coupling-tail-reach.py
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "fit_sdtm_corpus", HERE / "fit-sdtm-corpus.py"
)
assert spec is not None and spec.loader is not None
fit = importlib.util.module_from_spec(spec)
sys.modules["fit_sdtm_corpus"] = fit
spec.loader.exec_module(fit)

# R7's case, §10.34's "February 2022 Starlink": its reference and window, and the shipped field's 15 days of
# storm-state history before the reference; then §10.34's two largest named storms.
WINDOWS = (
    ("February 2022: history, reference and window", "2022-01-10", "2022-02-06"),
    ("Halloween 2003", "2003-10-28", "2003-11-04"),
    ("May 2024", "2024-05-10", "2024-05-13"),
)


def main() -> int:
    hourly, epoch = fit.g.load_ap60()
    coupling = fit.coupling_on_grid(hourly, epoch)
    present = np.isfinite(coupling)
    stamps = np.datetime64(epoch, "us") + np.arange(hourly.size).astype(
        "timedelta64[h]"
    )
    knots = fit.coupling_map(coupling[present], hourly[present], stamps[present])
    last = knots.coupling[-1]
    print(
        f"{knots.coupling.size} knots over {present.sum()} hours; the last at coupling {last:.1f}, "
        f"ap60 {knots.ap60[-1]:g}; the one before at {knots.coupling[-2]:.1f}, ap60 {knots.ap60[-2]:g}"
    )
    above = np.flatnonzero(present & (np.where(present, coupling, -np.inf) > last))
    print(f"hours above the last knot: {above.size} of {present.sum()}")
    for i in above:
        print(
            f"  {stamps[i].astype('datetime64[h]')}: coupling {coupling[i]:.1f}, "
            f"{coupling[i] / last:.3f} of the knot, ap60 {hourly[i]:g}"
        )
    for name, start, end in WINDOWS:
        inside = (stamps >= np.datetime64(start)) & (stamps < np.datetime64(end))
        values = coupling[inside & present]
        print(
            f"{name}, {start} to {end}: largest coupling {values.max():.1f}, "
            f"{values.max() / last:.3f} of the knot; hours above it {(values > last).sum()}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
