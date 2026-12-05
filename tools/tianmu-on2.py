#!/usr/bin/env python3
"""TianMu-1's in-situ O/N2 through the storm of 10-12 October 2024 against SDTM-1's and NRLMSISE-00's
(`plans/17` Ф23.P), validation only.

The record (Ai et al. 2026, Zenodo doi:10.5281/zenodo.20195710, CC BY 4.0) is the paper's plot data. Its
`figure9.mat` holds TM-19's neutral gas mass spectrometer O and N2 every 2 s, ascending (about 01 h local time)
and descending (about 13 h), with time, latitude and local time but no altitude; `figure5.mat`'s axis ticks
put the orbit at 518-545 km. So the models are run at 520 and 545 km, and what is compared is the change of
ln(O/N2) from the quiet window to the main and recovery windows, per node and 10° latitude band, which an
orbit that does not change over three days leaves free of the unknown height. The windows are the paper's
own (its figures 7-8): quiet before 15:40 UT on 10 October, main 16:00 UT to 03:00 UT on 11 October,
recovery 15:00 UT on 11 October to 02:30 UT on 12 October. `figure10-11.mat`'s NRLMSIS 2.0 columns are not
read.

    points  every 15th sample (30 s) as `column_on2 --local`'s input
    score   the changes, measured and modelled, by node and latitude band

    uv run --project tools --locked python -I tools/tianmu-on2.py points|score
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import polars as pl

ROOT = pathlib.Path(__file__).resolve().parent.parent
TIANMU = ROOT / "data" / "validation" / "tianmu-ngms"
HEIGHTS_KM = (520, 545)
THIN = 15
WINDOWS = {
    "quiet": ("2024-10-10T00:00", "2024-10-10T15:40"),
    "main": ("2024-10-10T16:00", "2024-10-11T03:00"),
    "recovery": ("2024-10-11T15:00", "2024-10-12T02:30"),
}
BANDS = ((0.0, 30.0), (30.0, 60.0), (60.0, 90.0))
GROUP = ["node", "band", "window"]


def samples() -> pl.DataFrame:
    from scipy.io import loadmat

    m = loadmat(TIANMU / "raw" / "figure9.mat")
    frames = []
    for node, key in (
        ("ascending", "TM19_Asc_O_N2_ON2ratio"),
        ("descending", "TM19_Des_O_N2_ON2ratio"),
    ):
        a = m[key][::THIN]
        # MATLAB's datenum counts days from year 0; 719529 is 1970-01-01. To the whole second.
        seconds = np.round((a[:, 0] - 719529.0) * 86400.0).astype(np.int64)
        frames.append(
            pl.DataFrame(
                {
                    "node": np.full(a.shape[0], node),
                    "t": seconds.astype("datetime64[s]").astype("datetime64[us]"),
                    "lat": a[:, 1],
                    "lst": a[:, 2],
                    "o": a[:, 3],
                    "n2": a[:, 4],
                }
            )
        )
    table = pl.concat(frames)
    t = table["t"].to_numpy()
    ut = (t - t.astype("datetime64[D]")) / np.timedelta64(1, "h")
    lon = np.remainder((table["lst"].to_numpy() - ut) * 15.0 + 180.0, 360.0) - 180.0
    return table.with_columns(lon=lon, sec=ut * 3600.0)


def points() -> int:
    table = samples()
    table.write_csv(TIANMU / "samples.csv", datetime_format="%Y-%m-%d %H:%M:%S")
    with (TIANMU / "points.in").open("w") as out:
        for r in table.iter_rows(named=True):
            t = r["t"]
            out.write(
                f"{t.year} {t.month} {t.day} {r['sec']:.1f} {r['lat']:.4f} {r['lon']:.4f} {r['lst']:.5f}\n"
            )
    print(f"{len(table)} samples -> {TIANMU / 'points.in'}")
    return 0


def window_of(t: np.ndarray) -> np.ndarray:
    out = np.full(t.size, "", dtype=object)
    for name, (lo, hi) in WINDOWS.items():
        out[(t >= np.datetime64(lo)) & (t < np.datetime64(hi))] = name
    return out


def band_of(lat: np.ndarray) -> np.ndarray:
    """Each `|lat|`'s band of `BANDS`, labelled `[low, high)`; empty outside them."""
    out = np.full(lat.size, "", dtype=object)
    for low, high in BANDS:
        out[(np.abs(lat) >= low) & (np.abs(lat) < high)] = f"[{low}, {high})"
    return out


def score() -> int:
    table = pl.read_csv(TIANMU / "samples.csv", try_parse_dates=True)
    columns = {"measured": np.log(table["o"].to_numpy() / table["n2"].to_numpy())}
    for h in HEIGHTS_KM:
        names = ["t_inf", "sdtm", "z_sdtm", "msis", "z_msis"]
        models = pl.read_csv(
            TIANMU / f"points-{h}.out",
            separator=" ",
            has_header=False,
            schema=dict.fromkeys(names, pl.Float64),
        )
        if len(models) != len(table):
            raise ValueError(f"{len(models)} model rows for {len(table)} samples")
        columns[f"sdtm {h}"] = np.log(models["sdtm"].to_numpy())
        columns[f"msis {h}"] = np.log(models["msis"].to_numpy())
    table = table.with_columns(
        window=pl.Series(window_of(table["t"].to_numpy()), dtype=pl.String),
        band=pl.Series(band_of(table["lat"].to_numpy()), dtype=pl.String),
        **columns,
    ).filter((pl.col("window") != "") & (pl.col("band") != ""))
    groups = table.group_by(GROUP).agg(pl.len(), *(pl.col(c).mean() for c in columns))
    mean = {
        tuple(r[k] for k in GROUP): {c: r[c] for c in columns}
        for r in groups.iter_rows(named=True)
    }
    counts = {
        tuple(r[k] for k in GROUP): r["len"] for r in groups.iter_rows(named=True)
    }
    bands = [f"[{low}, {high})" for low, high in BANDS]
    print(
        "quiet O/N2 at TM-19, measured / SDTM-1 / NRLMSISE-00 at "
        + " and ".join(f"{h} km" for h in HEIGHTS_KM)
    )
    for node in ("ascending", "descending"):
        for band in (b for b in bands if any((node, b, w) in mean for w in WINDOWS)):
            q = {c: np.exp(v) for c, v in mean[(node, band, "quiet")].items()}
            print(
                f"{node} {band}: {q['measured']:.1f} / "
                + " / ".join(
                    f"{q[f'sdtm {h}']:.1f}, {q[f'msis {h}']:.1f}" for h in HEIGHTS_KM
                )
            )
    print(
        "\nchange of O/N2 from quiet, %: measured | SDTM-1 "
        + " | ".join(f"{h}" for h in HEIGHTS_KM)
        + " km | NRLMSISE-00 "
        + " | ".join(f"{h}" for h in HEIGHTS_KM)
        + " km   (samples quiet/window)"
    )
    for node in ("ascending", "descending"):
        for band in (b for b in bands if any((node, b, w) in mean for w in WINDOWS)):
            for w in ("main", "recovery"):
                if (node, band, w) not in mean:
                    continue
                d = {
                    c: 100.0 * np.expm1(v - mean[(node, band, "quiet")][c])
                    for c, v in mean[(node, band, w)].items()
                }
                print(
                    f"{node} {band} {w}: {d['measured']:+.1f} | "
                    + " | ".join(f"{d[f'sdtm {h}']:+.1f}" for h in HEIGHTS_KM)
                    + " | "
                    + " | ".join(f"{d[f'msis {h}']:+.1f}" for h in HEIGHTS_KM)
                    + f"   ({counts[(node, band, 'quiet')]}/{counts[(node, band, w)]})"
                )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("points", "score"))
    args = parser.parse_args()
    return points() if args.step == "points" else score()


if __name__ == "__main__":
    sys.exit(main())
