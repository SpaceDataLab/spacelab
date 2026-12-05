#!/usr/bin/env python3
"""GOLD's column O/N2 against SDTM-1's and NRLMSISE-00's, by storm phase (`plans/17` Ф23.P), validation only.

GOLD retrieves ΣO/N2, the ratio of O's vertical column to N2's above the height where N2's is 1e17 cm^-2
(Strickland et al. 1995), over the day-side disk it sees from geostationary orbit. The models' ratios are
`crates/spacelab-propagation/examples/column_on2.rs`'s, checked against `derivations/sdtm_column.mac` and
`.gp`. The storms are the protocol of Bruinsma & Laurens (2024) on the 3-hourly `ap`, from GOLD's first ON2
day on; the phases are `tools/residual-maps.py`'s, pre-storm through post-storm.

    days    the GOLD days the storms' phases cover, `year doy` a line, for `tools/fetch-gold-on2.sh`
    points  GOLD's good pixels, per scan, on its fixed 2.5° x 3° grid; writes them and the example's input
    score   the models' ratios beside GOLD's: the bias by phase and magnetic latitude, and each pixel's change
            from its own pre-storm value, with intervals resampling whole storms

A pixel is good where its own and its scan's quality flag are 0, the solar zenith and emission angles are
below 75°, and the magnetic latitude is below 60° (GOLD's V04 release notes: contaminated poleward of 60°).
Days within 10 days of the 2024-10-07 grating shift are left out, which removes the October 2024 storm.

    uv run --project tools --locked python -I tools/column-on2.py days|points|score
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import pathlib
import sys

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
GOLD = ROOT / "data" / "validation" / "gold-on2"
FIRST_DAY = dt.datetime(2018, 10, 5)
GRATING_SHIFT = dt.datetime(2024, 10, 7)
SHIFT_GUARD = dt.timedelta(days=10)
MAX_ANGLE = 75.0
MAX_MLAT = 60.0
MLAT_BANDS = ((0.0, 30.0), (30.0, 60.0))
PEAK_CLASSES = ((80.0, 150.0), (150.0, 300.0), (300.0, np.inf))


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def storms(g) -> tuple[list[dict], dt.datetime]:
    """The protocol's storms from GOLD's first day on, and the `ap` epoch."""
    columns = [f"AP{i}" for i in range(1, 9)]
    flux = pl.read_csv(
        g.DENSITY / "SW-All.csv",
        columns=["DATE", *columns],
        schema_overrides=dict.fromkeys(columns, pl.Float64),
    )
    epoch = dt.datetime.fromisoformat(flux["DATE"][0])
    ap = flux.select(columns).to_numpy().reshape(-1)
    ap = np.where(np.isfinite(ap), ap, 0.0)
    start = (FIRST_DAY - epoch).days * 8
    return g.storm_onsets(ap[start:], epoch + dt.timedelta(days=start // 8)), epoch


def edges(g, storm: dict) -> tuple[float, ...]:
    """Hours from `t0` bounding pre-storm, onset, main and recovery, post-storm."""
    return (
        g.PHASES[0][0],
        g.PHASES[1][0],
        0.0,
        storm["phase3_end"],
        storm["phase3_end"] + 12.0,
    )


def excluded(t: np.ndarray) -> np.ndarray:
    """`t`, `datetime64`: within `SHIFT_GUARD` of the grating shift."""
    return np.abs(t - np.datetime64(GRATING_SHIFT)) <= np.timedelta64(SHIFT_GUARD)


def phases(g, found: list[dict], t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each time's phase (0-3) and storm, -1 outside every storm; a time in two storms' phases goes to the first."""
    phase = np.full(t.size, -1)
    storm = np.full(t.size, -1)
    for n, s in enumerate(found):
        hours = (t - np.datetime64(s["t0"])) / np.timedelta64(1, "h")
        e = edges(g, s)
        for k in range(4):
            here = (phase < 0) & (hours >= e[k]) & (hours < e[k + 1])
            phase[here], storm[here] = k, n
    return phase, storm


def days(g) -> int:
    found, _ = storms(g)
    wanted: set[dt.date] = set()
    for s in found:
        e = edges(g, s)
        first = (s["t0"] + dt.timedelta(hours=e[0])).date()
        last = (s["t0"] + dt.timedelta(hours=e[-1])).date()
        wanted.update(
            first + dt.timedelta(days=k) for k in range((last - first).days + 1)
        )
    kept = sorted(
        d for d in wanted if not excluded(np.array([d], dtype="datetime64[us]"))[0]
    )
    print(
        f"{len(found)} storms from {FIRST_DAY:%Y-%m-%d}; {len(kept)} GOLD days",
        file=sys.stderr,
    )
    for d in kept:
        print(f"{d.year} {d.timetuple().tm_yday:03d}")
    return 0


def scan_times(stamps: list[str]) -> np.ndarray:
    """GOLD's `YYYY-MM-DDTHH:MM:SS[.fff]Z` scan times, as naive UTC `datetime64[us]`."""
    return (
        pl.Series(stamps)
        .str.strip_chars()
        .str.to_datetime(time_unit="us", time_zone="UTC")
        .dt.replace_time_zone(None)
        .to_numpy()
    )


def pixels_of(path: pathlib.Path, maps) -> pl.DataFrame:
    """One day file's good pixels: grid row and column, place, time, ratio and its three uncertainties."""
    import h5py

    with h5py.File(path, "r") as f:
        on2, dqi = f["on2"][:], f["on2_dqi"][:]
        sza, ea = f["solar_zenith_angle"][:], f["emission_angle"][:]
        unc = {k: f[f"on2_unc_{k}"][:] for k in ("ran", "sys", "mod")}
        lat, lon = f["latitude"][:].astype(float), f["longitude"][:].astype(float)
        scan_ok = f["dqi"][:] == 0
        start = [b"".join(r).decode() for r in f["scan_start_time"][:]]
        stop = [b"".join(r).decode() for r in f["scan_stop_time"][:]]
    t_start, t_stop = scan_times(start), scan_times(stop)
    middle = t_start + (t_stop - t_start) / 2
    rows = []
    for s in np.flatnonzero(scan_ok):
        good = (
            (dqi[s] == 0)
            & np.isfinite(on2[s])
            & (on2[s] > 0)
            & (sza[s] < MAX_ANGLE)
            & (ea[s] < MAX_ANGLE)
            & np.isfinite(lat)
            & np.isfinite(lon)
        )
        if not good.any():
            continue
        i, j = np.nonzero(good)
        moment = middle[s].item()
        year = moment.year + (moment.timetuple().tm_yday - 0.5) / 365.25
        axis = maps.dipole_axis(np.full(i.size, year))
        mlat = np.degrees(
            maps.magnetic(axis, np.radians(lat[i, j]), np.radians(lon[i, j]))[0]
        )
        keep = np.abs(mlat) < MAX_MLAT
        i, j = i[keep], j[keep]
        rows.append(
            pl.DataFrame(
                {
                    "i": i,
                    "j": j,
                    "lat": lat[i, j],
                    "lon": lon[i, j],
                    "mlat": mlat[keep],
                    "on2": on2[s][i, j].astype(float),
                    **{f"unc_{k}": v[s][i, j].astype(float) for k, v in unc.items()},
                    "t": np.full(i.size, middle[s]),
                }
            )
        )
    return pl.concat(rows) if rows else pl.DataFrame()


def time_format(t: pl.Series) -> str:
    """The layout `pandas.DataFrame.to_csv` gives a time column: seconds, with the fraction only to the
    precision some time of the column needs."""
    micro = t.dt.microsecond()
    if (micro == 0).all():
        return "%Y-%m-%d %H:%M:%S"
    return (
        "%Y-%m-%d %H:%M:%S%.3f"
        if (micro % 1000 == 0).all()
        else "%Y-%m-%d %H:%M:%S%.6f"
    )


def points(g, maps) -> int:
    files = sorted((GOLD / "raw").glob("gold_l2_on2_*.nc"))
    table = pl.concat(
        frame for frame in (pixels_of(p, maps) for p in files) if not frame.is_empty()
    )
    table = table.filter(~excluded(table["t"].to_numpy()))
    t = table["t"].to_numpy()
    lon = np.remainder(table["lon"].to_numpy() + 180.0, 360.0) - 180.0
    ut = (t - t.astype("datetime64[D]")) / np.timedelta64(1, "s")
    table = table.with_columns(
        lon=lon, sec=ut, lst=np.remainder(ut / 3600.0 + lon / 15.0, 24.0)
    )
    table.write_csv(GOLD / "pixels.csv", datetime_format=time_format(table["t"]))
    with (GOLD / "pixels.in").open("w") as out:
        for r in table.iter_rows(named=True):
            t = r["t"]
            out.write(
                f"{t.year} {t.month} {t.day} {r['sec']:.1f} {r['lat']:.4f} {r['lon']:.4f} {r['lst']:.5f}\n"
            )
    print(f"{len(files)} days, {len(table)} pixels -> {GOLD / 'pixels.in'}")
    return 0


def score(g, maps, draws: int) -> int:
    table = pl.read_csv(GOLD / "pixels.csv", try_parse_dates=True)
    names = ["t_inf", "sdtm", "sdtm_z", "msis", "msis_z"]
    models = pl.read_csv(
        GOLD / "pixels.out",
        separator=" ",
        has_header=False,
        schema=dict.fromkeys(names, pl.Float64),
    )
    if len(models) != len(table):
        raise ValueError(f"{len(models)} model rows for {len(table)} pixels")
    table = pl.concat([table, models], how="horizontal")
    found, _ = storms(g)
    phase, storm = phases(g, found, table["t"].to_numpy())
    table = table.with_columns(phase=phase, storm=storm).filter(
        (pl.col("phase") >= 0) & pl.col("sdtm").is_finite() & pl.col("msis").is_finite()
    )
    column = {c: table[c].to_numpy() for c in table.columns}
    names = maps.PHASE_NAMES
    rng = np.random.default_rng(23)
    clusters = column["storm"]
    print(
        f"{np.unique(clusters).size} storms, {len(table)} pixels; GOLD median {np.nanmedian(column['on2']):.3f} "
        f"(uncertainty medians: random {np.nanmedian(column['unc_ran']):.3f}, "
        f"systematic {np.nanmedian(column['unc_sys']):.3f}, model {np.nanmedian(column['unc_mod']):.3f}), "
        f"SDTM-1 {column['sdtm'].min():.3f} to {column['sdtm'].max():.3f}, "
        f"NRLMSISE-00 median {np.nanmedian(column['msis']):.3f}"
    )
    print(
        "\nbias, 100 (exp(mean ln(model/GOLD)) - 1) %, [95 % storm-resampled]: SDTM-1 | NRLMSISE-00"
    )
    print("phase | magnetic latitude | pixels | storms | SDTM-1 | NRLMSISE-00")
    for k, name in enumerate(names):
        for low, high in ((0.0, MAX_MLAT), *MLAT_BANDS):
            a = (
                (column["phase"] == k)
                & (np.abs(column["mlat"]) >= low)
                & (np.abs(column["mlat"]) < high)
            )
            if not a.any():
                continue
            row = []
            for model in ("sdtm", "msis"):
                v = np.log(column[model] / column["on2"])
                m, lo, hi = maps.mean_interval(v, a, clusters, draws, rng)
                row.append(
                    f"{100 * np.expm1(m):+.1f} [{100 * np.expm1(lo):+.1f}, {100 * np.expm1(hi):+.1f}]"
                )
            print(
                f"{name} | {low:g}-{high:g}° | {a.sum()} | {np.unique(clusters[a]).size} | "
                + " | ".join(row)
            )
    # Each pixel's change from the same pixel's pre-storm mean in the same storm: what the storm did there.
    key = ["storm", "i", "j"]
    base = (
        table.filter(pl.col("phase") == 0)
        .group_by(key)
        .agg(pl.col(c).mean().name.suffix("_pre") for c in ("on2", "sdtm", "msis"))
    )
    joined = table.join(base, on=key, how="inner", maintain_order="left").filter(
        pl.col("on2_pre").is_not_nan() & (pl.col("phase") > 0)
    )
    column = {c: joined[c].to_numpy() for c in joined.columns}
    column["peak_ap"] = np.array([found[n]["peak_ap"] for n in column["storm"]])
    clusters = column["storm"]

    def change(a: np.ndarray, label: str) -> None:
        row = []
        for col in ("on2", "sdtm", "msis"):
            v = np.log(column[col] / column[f"{col}_pre"])
            m, lo, hi = maps.mean_interval(v, a, clusters, draws, rng)
            row.append(
                f"{100 * np.expm1(m):+.1f} [{100 * np.expm1(lo):+.1f}, {100 * np.expm1(hi):+.1f}]"
            )
        print(
            f"{label} | {a.sum()} | {np.unique(clusters[a]).size} | " + " | ".join(row)
        )

    print(
        "\nchange from the pixel's own pre-storm mean, %, [95 % storm-resampled]: GOLD | SDTM-1 | NRLMSISE-00"
    )
    print("phase | magnetic latitude | pixels | storms | GOLD | SDTM-1 | NRLMSISE-00")
    for k, name in enumerate(names):
        if k == 0:
            continue
        for low, high in ((0.0, MAX_MLAT), *MLAT_BANDS):
            a = (
                (column["phase"] == k)
                & (np.abs(column["mlat"]) >= low)
                & (np.abs(column["mlat"]) < high)
            )
            if a.any():
                change(a, f"{name} | {low:g}-{high:g}°")
    print("\nthe same, main and recovery, by the storm's first-peak ap")
    print(
        "first-peak ap | magnetic latitude | pixels | storms | GOLD | SDTM-1 | NRLMSISE-00"
    )
    for p_low, p_high in PEAK_CLASSES:
        for low, high in MLAT_BANDS:
            a = (
                (column["phase"] == 2)
                & (column["peak_ap"] >= p_low)
                & (column["peak_ap"] < p_high)
                & (np.abs(column["mlat"]) >= low)
                & (np.abs(column["mlat"]) < high)
            )
            if a.any():
                label = (
                    f"{p_low:g}-{p_high:g}" if np.isfinite(p_high) else f">= {p_low:g}"
                )
                change(a, f"{label} | {low:g}-{high:g}°")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("days", "points", "score"))
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    g = load("gen_sdtm_coefficients", "gen_sdtm_coefficients.py")
    if args.step == "days":
        return days(g)
    maps = load("residual_maps", "residual-maps.py")
    if args.step == "points":
        return points(g, maps)
    return score(g, maps, args.draws)


if __name__ == "__main__":
    sys.exit(main())
