#!/usr/bin/env python3
"""The evaluation harness for SDTM-1, separate from its fit: `plans/17` Ф30.B, D-30.

The fit tool's folds chose the form they report (`docs/sdtm-selection-ledger.md`), so its numbers are
validation. This tool asks the question those folds cannot: the same form, fitted without the time or
the storm it is then scored on. It holds four kinds of split, declared in `docs/sdtm-splits.json` before
any of them is read:

* `family`: the fit tool's folds, kept for continuity. Under `--legacy-penalty` they reproduce its numbers;
* `origin`: rolling-origin by date, training on the rows before the cut and scoring up to the next;
* `frozen`: one cut, training before it and scoring every row after it, with the comparators of
  `plans/17` Ф30.D read on the same rows. Its own kind, so that it never enters the pooled `origin`;
* `storm`: one storm out, the rows of its window and its recovery masked. The indices before and during it
  stay as input, because the storm state needs them and they are not what is being predicted;
* `joint`: a storm and a mission family out together;
* `windows`: another benchmark's cases, read from its manifest (`plans/17` Ф25.E). Every case's span, padded
  by `pad_hours`, is out of training on every satellite; the `hold_out` satellites are out entirely, and
  with `until` so is every row from then on. The scored rows are each case's own satellite inside its span.

Two kinds read no corpus row. They score a field below 350 km, where no fold has a row, on the objects
`tools/lifetime-campaign.py` runs (`plans/18` Ф30.O). A field enters them as a file `export` writes, or as
`lifetime_campaign --write-field` writes the shipped one; with no file they read the shipped field compiled in:

* `spheres`: the drag coefficient at which the field's lifetime of each sphere of known area-to-mass equals
  the true one (`docs/verification.md` §10.39, §10.43), by sphere and lead, and its median by arm;
* `lifetimes`: the error `|ln T/T_true|` of a lifetime with its ballistic coefficient fitted to the decay
  already seen, on §10.37's calibration part only, under the measured indices and under persistence, by lead,
  and paired by launch against NRLMSISE-00 and against another field's run (`--against`). NRLMSISE-00's
  errors are the ones §10.37's run recorded, since they do not depend on the field; `--msis` runs them again.

Inside each fold everything derived from the data is rebuilt from the training rows or the training hours:
the ridge's scale and, for the solar-wind field, the coupling map. `guard` and `guard_map` refuse a fold
that breaks this, and `tools/test_evaluate_sdtm.py` holds them to it with deliberate leaks. This is
reconstruction: every fold reads the measured indices, as `plans/17` rule 12 says it must state.

    tools/evaluate-sdtm.py splits                      # declare the splits
    tools/evaluate-sdtm.py run --kind family --legacy-penalty
    tools/evaluate-sdtm.py run --kind origin [--field solar_wind]
    tools/evaluate-sdtm.py summary [--field default]
    tools/evaluate-sdtm.py msis [--field gc_v02]       # NRLMSISE-00 on the corpus rows, with its fingerprint
    tools/evaluate-sdtm.py export --split frozen-2020 [--field solar_wind]   # for a Rust caller (Ф30.H, J)
    tools/evaluate-sdtm.py spheres [--field-file F] [--msis] [--whole-history] [--out T]    # needs the lifetime worker built
    tools/evaluate-sdtm.py lifetimes [--field-file F] [--msis] [--whole-history] [--against T] [--out T]
    tools/evaluate-sdtm.py bounds --field F            # R13's check A: which fitted parameters sit at a bound

NRLMSISE-00's answer on the corpus rows is computed once per corpus and cached as `msis.npy`, beside a JSON
file that holds a fingerprint of what made it: the NRLMSISE-00 sources and the evaluator, the locked `libm`,
the driver file, the corpus's manifest, and the step and phase that pick the rows. Every reader takes the
column from that cache through `load_fold`, never from a fold's file, and a cache whose fingerprint is not
today's is refused by name: a change to NRLMSISE-00 cannot pass unseen. A fold's file therefore carries no
NRLMSISE-00 column; one written before this rule keeps its column, and `load_fold` ignores it.

`--whole-history` hands the worker its flag of the same name: every field, the shipped one included, runs its
storm state once over the whole feed, as the arms of Ф23.AA's batch read it (`docs/sdtm-selection-ledger.md`
R6). Without it a field whose storm state is the shipped one runs it over the shipped 120-interval window.

Run under `uv run --project tools --locked python -I`. Results stay under
`data/`, which is never committed.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import itertools
import json
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np
import polars as pl

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location(
    "fit_sdtm_corpus", HERE / "fit-sdtm-corpus.py"
)
assert spec is not None and spec.loader is not None
fit = importlib.util.module_from_spec(spec)
sys.modules["fit_sdtm_corpus"] = fit
spec.loader.exec_module(fit)
g = fit.g

ROOT = HERE.parent
SPLITS = ROOT / "docs" / "sdtm-splits.json"
OUT = ROOT / "data" / "validation" / "sdtm-eval"

STEP, PHASE = 60, 0
# What NRLMSISE-00's column depends on, besides the rows: `fit.nrlmsise00` runs this example on that module.
MSIS_SOURCES = (
    "crates/spacelab-propagation/src/nrlmsise00",
    "crates/spacelab-propagation/src/space_weather.rs",
    "crates/spacelab-propagation/examples/nrlmsise00_rows.rs",
)
ORIGINS = ("2005", "2008", "2011", "2014", "2017", "2020", "2023")
FROZEN = "2020"
# The storms large enough to carry a peak the gate names: the first-peak `ap` of the G4-G5 storms.
STORM_PEAK_AP = 300.0
JOINT_NAMED = ("2003-10-29 07:30:00", "2024-05-10 19:30:00", "2024-10-10 22:30:00")
# The recovery is masked with the storm: 72 h past the last phase the protocol scores.
RECOVERY_HOURS = 72.0
FORM: dict[str, Any] = {
    "caps": "storm-log1-lin",
    "ridge": 1.0e-3,
    "sigma": None,
    "cooling": True,
    "excess": "fit",
    "gain": "input-power",
    "ap60": False,
    "wind": None,
    "limit": None,
}
# The ablation's rungs below the shipped form (Ф30.F, `derivations/sdtm_ablation.mac`), each the rung above
# in a limit: no flux gain or saturation, then each storm state, then no storm term, then no geography.
RUNG = {**FORM, "cooling": False, "excess": None, "gain": None}
# The shipped form, and that form with one mechanism taken away or added: `plans/17` Ф30.C and Ф30.F.
FIELDS: dict[str, dict[str, Any]] = {
    "default": FORM,
    "solar_wind": {**FORM, "ap60": True, "wind": "fit"},
    "ap60": {**FORM, "ap60": True},
    "no_gain": {**FORM, "gain": None},
    "no_saturation": {**FORM, "excess": None},
    "no_cooling": {**FORM, "cooling": False},
    # The centred 81-day flux, which NRLMSISE-00 reads, for the trailing one: reconstruction only,
    # since a centred mean needs 40 days of the future.
    "centred": {**FORM, "centred": True},
    "bates": {**RUNG, "caps": "bates", "limit": "instant"},
    "harmonics": {**RUNG, "caps": "harmonics", "limit": "instant"},
    "instant": {**RUNG, "limit": "instant"},
    "first_order": {**RUNG, "limit": "first-order"},
    "two_constant": RUNG,
    "nitric": {**RUNG, "cooling": True},
    # Every satellite on the field's level, no log scale of its own (Ф30.G): with the shipped free
    # scales, the two ends a hierarchical prior on the scales lies between.
    "no_scales": {**FORM, "scales": False},
    # Ф23.J's rivals for the post-storm drop. The composition rival: the boundary's atomic oxygen carries a
    # quiet factor and a storm depletion that outlasts the heating (`derivations/sdtm_composition.mac`).
    "composition": {**FORM, "composition": True},
    # The delta rival: the cooling carries Weimer's quiet offset, so a quiet drive under a high nitric-oxide
    # state overcools; and the review's linear form, which has no saturation
    # (`derivations/sdtm_overcooling.mac`).
    "delta": {**FORM, "delta": True},
    "linear": {**FORM, "linear": True},
    # The nitric oxide's time scaled by the flux, `tn (F10.7a/150)^(-kn)` (`derivations/sdtm_nitric_flux.mac`).
    "nitric_flux": {**FORM, "nitric_flux": "fit"},
    # The same with `kn` held at Wang et al.'s middle ratio.
    "nitric_flux_wang": {**FORM, "nitric_flux": fit.WANG_KN},
    # Ф23.L's memory arm: the daily F10.7 filtered before it reaches T_inf (`derivations/sdtm_flux_memory.mac`),
    # with the fitted heating time and with a time of its own.
    "flux_memory": {**FORM, "flux_memory": "heating"},
    "flux_memory_fit": {**FORM, "flux_memory": "fit"},
    # Ф23.V's latitude rows: the mean field at degree 3, a richer latitude structure of T_inf alone; and the
    # boundary's ln rho with Y20 and an annual Y10, a latitude structure below T_inf.
    "degree3": {**FORM, "degree": 3},
    "boundary_latitude": {**FORM, "boundary_latitude": True},
    # Read after the split by flux: the flux's response at degree 2, alone and with the boundary's structure.
    "flux_latitude": {**FORM, "caps": "storm-log1-lin-f2"},
    # Read after §10.49's smoothing table: no Swarm row in any fold's training set, so no row whose density
    # comes from GPS accelerations at about 20 min resolution. The Swarm fold is the shipped one.
    "no_swarm": {**FORM, "drop_families": ("Swarm",)},
    "flux_boundary_latitude": {
        **FORM,
        "caps": "storm-log1-lin-f2",
        "boundary_latitude": True,
    },
    # The shipped form on GRACE-FO C's v02 densities where v02 exists, v02c elsewhere, the rows unchanged
    # (`tools/corpus-variant.py`; Ф30.G-2, F72).
    "gc_v02": {**FORM, "corpus": "corpus-gc-v02"},
    # `plans/18` Ф23.AA's batch, registered before its first fit (`docs/sdtm-selection-ledger.md` R4, its
    # numbers 1-11). The two forms in kelvins take the storm out of the exponent and have no gain.
    "nitric_flux_wang_k2": {**FORM, **fit.RIVALS["nitric_flux_wang_k2"]},
    "flux_memory_k2": {**FORM, **fit.RIVALS["flux_memory_k2"]},
    "nitric_wang_memory_k2": {**FORM, **fit.RIVALS["nitric_wang_memory_k2"]},
    "excess_two_scales": {**FORM, **fit.RIVALS["excess_two_scales"]},
    "storm_kelvin": {
        **FORM,
        **fit.RIVALS["storm_kelvin"],
        "caps": "storm-kelvin",
        "gain": None,
    },
    "storm_kelvin_weimer": {
        **FORM,
        **fit.RIVALS["storm_kelvin_weimer"],
        "caps": "storm-kelvin",
        "gain": None,
    },
    "season_flux": {**FORM, "caps": "storm-log1-lin-season"},
    "sigma_flux": {**FORM, **fit.RIVALS["sigma_flux"]},
    # Fits nothing: `default`'s fold, scored with the held-out satellites' level set from the training ones.
    "level_reference": {**FORM, **fit.RIVALS["level_reference"], "reuse": "default"},
    "goce_zero": {**FORM, **fit.RIVALS["goce_zero"]},
    "lyman_alpha": {**FORM, "euv": "lyman-alpha"},
    # `plans/18` Ф23.AD's batch, registered before its first fit (`docs/sdtm-selection-ledger.md` R10): R1 with the
    # boundary's oxygen as a quiet level, a storm depletion with latitude, or both
    # (`derivations/sdtm_oxygen_two_part.mac`).
    "r1_oxygen_quiet": {**FORM, **fit.RIVALS["r1_oxygen_quiet"]},
    "r1_oxygen_depletion": {**FORM, **fit.RIVALS["r1_oxygen_depletion"]},
    "r1_oxygen_two_part": {**FORM, **fit.RIVALS["r1_oxygen_two_part"]},
    # R2 W2's batch, registered before its first fit (`docs/sdtm-selection-ledger.md` R12): R1 with the boundary's
    # log scale bounded at +-3, and that with GOCE's log scale held at 0.
    "r1_boundary_free": {**FORM, **fit.RIVALS["r1_boundary_free"]},
    "r1_goce_zero": {**FORM, **fit.RIVALS["r1_goce_zero"]},
    # R2 W4's batch, registered before its first fit (`docs/sdtm-selection-ledger.md` R13): `r1_boundary_free` with
    # helium's boundary in latitude and season, with the shape that follows T_inf, and with both
    # (`derivations/sdtm_helium_shape.mac`).
    "r1_helium": {**FORM, **fit.RIVALS["r1_helium"]},
    "r1_sigma_temperature": {**FORM, **fit.RIVALS["r1_sigma_temperature"]},
    "r1_helium_sigma": {**FORM, **fit.RIVALS["r1_helium_sigma"]},
    # R2 W5's batch, registered before its first fit (`docs/sdtm-selection-ledger.md` R14): `r1_boundary_free` on
    # MSIS's profile form with the 120 km gradient in 10-50 K/km, alone, with the boundary's oxygen and helium
    # levels, and with R13's helium structure too (`derivations/sdtm_gradient_composition.mac`).
    "r1_gradient": {**FORM, **fit.RIVALS["r1_gradient"]},
    "r1_gradient_composition": {**FORM, **fit.RIVALS["r1_gradient_composition"]},
    "r1_gradient_composition_helium": {
        **FORM,
        **fit.RIVALS["r1_gradient_composition_helium"],
    },
}
# The fields `export` writes, which `examples/lifetime_campaign.rs` rebuilds: the shipped form and its solar-wind
# one, the one-step forms two of the batch take in sub-steps, and Ф23.AA's batch (`docs/sdtm-selection-ledger.md`
# R4), whose terms are `spacelab_propagation::sdtm_candidate`'s.
EXPORTS = (
    "default",
    "solar_wind",
    "nitric_flux_wang",
    "flux_memory",
    "nitric_flux_wang_k2",
    "flux_memory_k2",
    "nitric_wang_memory_k2",
    "excess_two_scales",
    "storm_kelvin",
    "storm_kelvin_weimer",
    "season_flux",
    "sigma_flux",
    "level_reference",
    "goce_zero",
    "lyman_alpha",
    "r1_boundary_free",
    "r1_goce_zero",
    "r1_helium",
    "r1_sigma_temperature",
    "r1_helium_sigma",
    "r1_gradient",
)


class LeakError(ValueError):
    """A fold's training set holds something of what it is scored on."""


def stamp(text: str) -> np.datetime64:
    return np.datetime64(dt.datetime.fromisoformat(text), "us")


def declared_splits(
    ap: np.ndarray, epoch: dt.datetime, first: dt.datetime, last: dt.datetime
):
    """The splits, in a fixed order, from the 3-hourly `ap` and the corpus's span alone."""
    out: list[dict[str, str]] = [
        {"name": f"family-{f}", "kind": "family", "family": f}
        for f in sorted(set(fit.FAMILY.values()))
    ]
    cuts = [*ORIGINS, f"{last.year + 1}"]
    out += [
        {
            "name": f"origin-{cut}",
            "kind": "origin",
            "cut": f"{cut}-01-01",
            "until": f"{following}-01-01",
        }
        for cut, following in itertools.pairwise(cuts)
    ]
    out.append(
        {
            "name": f"frozen-{FROZEN}",
            "kind": "frozen",
            "cut": f"{FROZEN}-01-01",
            "until": f"{last.year + 1}-01-01",
        }
    )
    start_index = (first.date() - epoch.date()).days * 8
    found = g.storm_onsets(
        ap[start_index:], epoch + dt.timedelta(days=start_index // 8)
    )
    for s in found:
        if s["peak_ap"] < STORM_PEAK_AP:
            continue
        start = s["t0"] + dt.timedelta(hours=g.PHASES[0][0])
        end = s["t0"] + dt.timedelta(hours=s["phase3_end"] + RECOVERY_HOURS)
        name = s["t0"].strftime("%Y-%m-%dT%H")
        window = {"start": str(start), "end": str(end)}
        out.append({"name": f"storm-{name}", "kind": "storm", **window})
        if str(s["t0"]) in JOINT_NAMED:
            out += [
                {"name": f"joint-{name}-{f}", "kind": "joint", "family": f, **window}
                for f in sorted(set(fit.FAMILY.values()))
            ]
    return out + list(BENCHMARKS)


# Other benchmarks' cases, each manifest written by `tools/benchmark-splits.py`. STORM-AI trained without
# Swarm B; its orbit means read half an orbit past each end of the 72 h. AETHER-P3 Nowcast trained on
# densities up to 2023 and on neither Swarm A nor Swarm B; its scores are at points.
BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "name": "storm-ai",
        "kind": "windows",
        "manifest": "docs/storm-ai-split.json",
        "hold_out": ["SB"],
        "pad_hours": 1.0,
    },
    {
        "name": "aether-p3",
        "kind": "windows",
        "manifest": "docs/aether-p3-cases.json",
        "hold_out": ["SA", "SB"],
        "pad_hours": 0.0,
        "until": "2024-01-01",
    },
)


def case_spans(split: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(satellite, start, end)` of a `windows` split's cases: inline `cases`, else its manifest's."""
    cases = split.get("cases")
    if cases is None:
        manifest = json.loads((ROOT / split["manifest"]).read_text(encoding="utf-8"))
        cases = [
            dict(zip(manifest["columns"], c, strict=True)) for c in manifest["cases"]
        ]
    sat = np.array([c["sat"] for c in cases])
    start, end = (
        np.array([stamp(c[key]) for c in cases], dtype="datetime64[ns]")
        for key in ("start", "end")
    )
    return sat, start, end


def inside_spans(t: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Whether each `t` lies in some `[start, end)`: inside one exactly when it is before the latest end
    of the spans that begin at or before it."""
    order = np.argsort(start, kind="stable")
    begins, reach = start[order], np.maximum.accumulate(end[order])
    i = np.searchsorted(begins, t, side="right") - 1
    return (i >= 0) & (t < reach[np.maximum(i, 0)])


def window_masks(
    t: np.ndarray, sat: np.ndarray, split: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """A `windows` split's training and scored rows, as boolean masks."""
    case_sat, start, end = case_spans(split)
    pad = np.timedelta64(round(split["pad_hours"] * 3600), "s")
    train = ~inside_spans(t, start - pad, end + pad) & ~np.isin(sat, split["hold_out"])
    if "until" in split:
        train &= t < stamp(split["until"])
    test = np.zeros(t.size, dtype=bool)
    for s in np.unique(case_sat):
        mine = case_sat == s
        test |= (sat == s) & inside_spans(t, start[mine], end[mine])
    return train, test


def masks(
    t: np.ndarray,
    family: np.ndarray,
    split: dict[str, Any],
    sat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The training rows and the scored rows of one split, as indices. A `windows` split needs `sat`."""
    kind = split["kind"]
    if kind == "family":
        test = family == split["family"]
        train = ~test
    elif kind in ("origin", "frozen"):
        train = t < stamp(split["cut"])
        test = (t >= stamp(split["cut"])) & (t < stamp(split["until"]))
    elif kind in ("storm", "joint"):
        inside = (t >= stamp(split["start"])) & (t < stamp(split["end"]))
        if kind == "storm":
            train, test = ~inside, inside
        else:
            held = family == split["family"]
            train, test = ~(inside | held), inside & held
    elif kind == "windows":
        if sat is None:
            raise ValueError(
                f"{split['name']}: a windows split needs each row's satellite"
            )
        train, test = window_masks(t, sat, split)
    else:
        raise ValueError(f"no such split kind: {kind}")
    return np.flatnonzero(train), np.flatnonzero(test)


def guard(
    t: np.ndarray,
    family: np.ndarray,
    split: dict[str, Any],
    train: np.ndarray,
    test: np.ndarray,
    sat: np.ndarray | None = None,
) -> None:
    """Refuse a fold whose training rows hold anything it is scored on."""
    if np.intersect1d(train, test).size:
        raise LeakError(f"{split['name']}: a row is in both sets")
    kind = split["kind"]
    if kind == "windows":
        if sat is None:
            raise ValueError(
                f"{split['name']}: a windows split needs each row's satellite"
            )
        _, start, end = case_spans(split)
        pad = np.timedelta64(round(split["pad_hours"] * 3600), "s")
        if inside_spans(t[train], start - pad, end + pad).any():
            raise LeakError(f"{split['name']}: a training row from inside a case")
        if np.isin(sat[train], split["hold_out"]).any():
            raise LeakError(
                f"{split['name']}: a held-out satellite is in the training rows"
            )
        if "until" in split and (t[train] >= stamp(split["until"])).any():
            raise LeakError(f"{split['name']}: a training row from after its end")
    if kind in ("family", "joint") and (family[train] == split["family"]).any():
        raise LeakError(f"{split['name']}: the held-out family is in the training rows")
    if kind in ("origin", "frozen") and (t[train] >= stamp(split["cut"])).any():
        raise LeakError(f"{split['name']}: a training row from after the cut")
    if kind in ("storm", "joint"):
        inside = (t[train] >= stamp(split["start"])) & (t[train] < stamp(split["end"]))
        if inside.any():
            raise LeakError(f"{split['name']}: a training row from inside the storm")


def training_hours(hours: np.ndarray, split: dict[str, str]) -> np.ndarray:
    """The hours a fold may read a whole-series table from: its training time, not its test time."""
    kind = split["kind"]
    if kind in ("origin", "frozen"):
        return hours < stamp(split["cut"])
    if kind in ("storm", "joint"):
        return (hours < stamp(split["start"])) | (hours >= stamp(split["end"]))
    if kind == "windows":
        _, start, end = case_spans(split)
        pad = np.timedelta64(round(split["pad_hours"] * 3600), "s")
        allowed = ~inside_spans(hours, start - pad, end + pad)
        return (
            allowed & (hours < stamp(split["until"])) if "until" in split else allowed
        )
    return np.ones(hours.size, dtype=bool)


def guard_map(hours_used: np.ndarray, split: dict[str, str]) -> None:
    """Refuse a coupling map built on any hour the fold is scored on."""
    if not training_hours(hours_used, split).all():
        raise LeakError(
            f"{split['name']}: the coupling map read an hour of the test span"
        )


def fold_map(
    on_grid: np.ndarray, hourly: np.ndarray, epoch: dt.datetime, split: dict[str, str]
):
    """The coupling map rebuilt from the fold's training hours only."""
    present = np.isfinite(on_grid)
    hours = np.datetime64(epoch, "us") + np.flatnonzero(present).astype(
        "timedelta64[h]"
    )
    allowed = training_hours(hours, split)
    guard_map(hours[allowed], split)
    return fit.coupling_map(
        on_grid[present][allowed], hourly[present][allowed], hours[allowed]
    )


def fold_drive(
    on_grid: np.ndarray, hourly: np.ndarray, epoch: dt.datetime, split: dict[str, str]
):
    """The solar-wind drive with the coupling map rebuilt from the fold's training hours only."""
    present = np.isfinite(on_grid)
    out = hourly.copy()
    out[present] = fold_map(on_grid, hourly, epoch, split)(on_grid[present])
    return out


def read_splits() -> list[dict[str, str]]:
    return json.loads(SPLITS.read_text(encoding="utf-8"))["splits"]


def command_splits(_args) -> int:
    rows, drivers = fit.load_corpus(STEP, phase=PHASE)
    splits = declared_splits(
        drivers.ap, drivers.ap_epoch, rows["t"].min(), rows["t"].max()
    )
    SPLITS.write_text(
        json.dumps(
            {
                "step": STEP,
                "phase": PHASE,
                "recovery_hours": RECOVERY_HOURS,
                "splits": splits,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    kinds = dict(collections.Counter(s["kind"] for s in splits).most_common())
    print(f"{len(splits)} splits: {kinds}")
    return 0


def fold_model(
    arg: dict,
    sat: np.ndarray,
    train_sats: tuple[str, ...],
    settings: dict[str, Any],
    penalty_rows: np.ndarray | None,
):
    """A field's `CorpusModel` on `arg`'s rows, with a slot for each satellite of `train_sats`: a fold's
    fitted parameters score any rows through it."""
    return fit.CorpusModel(
        arg,
        sat,
        train_sats,
        g.CAPS[settings["caps"]],
        settings["ridge"],
        settings["sigma"],
        settings["cooling"],
        settings["excess"],
        settings["gain"],
        None,
        None,
        settings["wind"],
        penalty_rows=penalty_rows,
        limit=settings["limit"],
        scales=settings.get("scales", True),
        composition=settings.get("composition", False),
        delta=settings.get("delta", False),
        linear=settings.get("linear", False),
        nitric_flux=settings.get("nitric_flux"),
        flux_memory=settings.get("flux_memory"),
        boundary_latitude=settings.get("boundary_latitude", False),
        substeps=settings.get("substeps", 1),
        excess_window=settings.get("excess_window"),
        kelvin=settings.get("kelvin", False),
        weimer=settings.get("weimer", False),
        sigma_flux=settings.get("sigma_flux", False),
        level=settings.get("level"),
        zero_scales=settings.get("zero_scales", ()),
        boundary_bound=settings.get("boundary_bound", 0.7),
        oxygen=settings.get("oxygen"),
        helium=settings.get("helium", False),
        sigma_temperature=settings.get("sigma_temperature", False),
        sigma_gradient=settings.get("sigma_gradient", False),
    )


def corpus_dir(variant: str | None) -> pathlib.Path:
    return fit.CORPUS if variant is None else fit.CORPUS.parent / variant


def msis_files(variant: str | None) -> tuple[pathlib.Path, pathlib.Path]:
    """The cache of NRLMSISE-00's `ln(model/measured)` on a corpus's rows, and its fingerprint file."""
    stem = "msis" if variant is None else f"msis-{variant}"
    return OUT / f"{stem}.npy", OUT / f"{stem}.json"


def msis_fingerprint(variant: str | None) -> str:
    """A hash of everything NRLMSISE-00's column on these rows depends on, read from the files themselves."""
    files: list[pathlib.Path] = []
    for source in MSIS_SOURCES:
        path = ROOT / source
        files += sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    files += [g.DENSITY / "SW-All.csv", corpus_dir(variant) / "manifest.json"]
    lock = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    libm = re.search(r'^name = "libm"\nversion = "([^"]+)"', lock, re.MULTILINE)
    if libm is None:
        sys.exit("Cargo.lock locks no libm, which NRLMSISE-00 calls")
    digest = hashlib.sha256(f"step {STEP} phase {PHASE} libm {libm.group(1)}\n".encode())
    for path in files:
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def write_msis(variant: str | None, column: np.ndarray) -> None:
    cache, stamp = msis_files(variant)
    np.save(cache, column)
    stamp.write_text(
        json.dumps({"fingerprint": msis_fingerprint(variant), "rows": int(column.size)}, indent=1) + "\n",
        encoding="utf-8",
    )


def msis_column(variant: str | None) -> np.ndarray:
    """The cached column, refused unless its fingerprint is today's."""
    cache, stamp = msis_files(variant)
    rebuild = f"tools/evaluate-sdtm.py msis{'' if variant is None else ' --field ' + variant_field(variant)}"
    if not cache.exists():
        sys.exit(f"no {cache.name}: run {rebuild}")
    if not stamp.exists():
        sys.exit(f"{cache.name} has no fingerprint, so what made it is unknown: run {rebuild}")
    made = json.loads(stamp.read_text(encoding="utf-8"))
    if made["fingerprint"] != msis_fingerprint(variant):
        sys.exit(
            f"{cache.name} was made by another NRLMSISE-00, driver file or corpus than today's: run {rebuild}"
        )
    column = np.load(cache)
    if column.size != made["rows"]:
        sys.exit(f"{cache.name} holds {column.size} rows, its fingerprint file {made['rows']}")
    return column


def variant_field(variant: str) -> str:
    return next(name for name, settings in FIELDS.items() if settings.get("corpus") == variant)


def load_fold(path: pathlib.Path) -> dict[str, np.ndarray]:
    """A saved fold, with NRLMSISE-00's column on its rows taken from the fingerprinted cache.

    The field is the fold's directory, `-legacy` folded into its field; a column the file may carry from
    before the cache was fingerprinted is replaced, never read.
    """
    field = path.parent.name.removesuffix("-legacy")
    if field not in FIELDS:
        sys.exit(f"{path}: {field!r} is not a field of this harness")
    fold = dict(np.load(path))
    column = msis_column(FIELDS[field].get("corpus"))
    if fold["test"].size and fold["test"].max() >= column.size:
        sys.exit(f"{path}: its rows reach past the {column.size} of NRLMSISE-00's cache")
    fold["msis"] = column[fold["test"]]
    return fold


def command_msis(args) -> int:
    variant = FIELDS[args.field].get("corpus")
    rows, _ = fit.load_corpus(STEP, phase=PHASE, corpus=corpus_dir(variant))
    began = time.time()
    column = fit.nrlmsise00(rows) - np.log(rows["rho"].to_numpy())
    write_msis(variant, column)
    print(
        f"{msis_files(variant)[0].name}: {column.size} rows, {int((~np.isfinite(column)).sum())} refused, "
        f"{time.time() - began:.0f} s"
    )
    return 0


def command_run(args) -> int:
    settings = FIELDS[args.field]
    variant = settings.get("corpus")
    rows, drivers = fit.load_corpus(
        STEP,
        trailing_mean=not settings.get("centred", False),
        phase=PHASE,
        ap60=settings["ap60"],
        wind=settings["wind"] is not None,
        corpus=corpus_dir(variant),
    )
    arg = g.fit_arguments(rows, drivers, settings.get("degree", 2))
    arg["wind"] = drivers.wind
    arg["wind_map"] = drivers.wind_map
    if settings.get("euv") == "lyman-alpha":
        arg["f107"] = fit.lyman_alpha_flux(rows)
    sat = rows["sat"].to_numpy()
    family = rows["family"].to_numpy()
    t = rows["t"].to_numpy()
    day_ap = drivers.ap.reshape(-1, 8).mean(axis=1)
    ap_daily = day_ap[(g.day_of(t) - np.datetime64(drivers.ap_epoch, "D")).astype(int)]
    suffix = "-legacy" if args.legacy_penalty else ""
    out_dir = OUT / f"{args.field}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Refuse a stale NRLMSISE-00 before any fit: every reader of these folds takes its column.
    if msis_column(variant).size != len(rows):
        sys.exit("NRLMSISE-00's cache and this field's corpus hold different rows")
    if settings["wind"] is not None:
        hourly, hourly_epoch = drivers.driver, drivers.driver_epoch
        on_grid = fit.coupling_on_grid(hourly, hourly_epoch)
    for split in read_splits():
        if split["kind"] != args.kind or (args.only and split["name"] != args.only):
            continue
        target = out_dir / f"{split['name']}.npz"
        if target.exists():
            continue
        train, test = masks(t, family, split, sat)
        train = train[~np.isin(family[train], settings.get("drop_families", ()))]
        guard(t, family, split, train, test, sat)
        if test.size == 0:
            print(f"{split['name']}: no rows to score", flush=True)
            continue
        fold_arg = arg
        if settings["wind"] is not None and not args.legacy_penalty:
            # `wind_map` is the whole span's, and only the emitter reads it: a stray read here must fail.
            fold_arg = dict(
                arg,
                wind=fold_drive(on_grid, hourly, hourly_epoch, split),
                wind_map=None,
            )
        seen = set(sat[train])
        train_sats = tuple(s for s in fit.SATELLITES if s in seen)
        began = time.time()
        model = fold_model(
            fold_arg,
            sat,
            train_sats,
            settings,
            None if args.legacy_penalty else train,
        )
        p = reused(settings, split, train_sats, model)
        if p is None:
            p = model.fit(train)
        residual, _ = model.score(p, test)
        np.savez_compressed(
            target,
            test=test,
            residual=residual,
            sat=sat[test].astype("U2"),
            ap_daily=ap_daily[test],
            train_rows=train.size,
            parameters=p,
            train_sats=np.array(train_sats),
        )
        print(
            f"{split['name']}: {train.size} train, {test.size} test, MAPE {g.mape(residual):.1f} %, "
            f"{time.time() - began:.0f} s",
            flush=True,
        )
    return 0


def reused(
    settings: dict[str, Any],
    split: dict[str, Any],
    train_sats: tuple[str, ...],
    model,
) -> np.ndarray | None:
    """A field that fits nothing (`"reuse"`): the named field's parameters on this split, refused unless that
    fold trained on the same satellites and has this form's size."""
    source = settings.get("reuse")
    if source is None:
        return None
    path = OUT / source / f"{split['name']}.npz"
    if not path.exists():
        sys.exit(f"{split['name']}: run --field {source} first")
    saved = np.load(path)
    # A fold saved before `command_run` kept its training satellites cannot show that it trained on these.
    if "train_sats" not in saved.files:
        sys.exit(
            f"{split['name']}: {source}'s fold keeps no training satellites; run --field {source} again"
        )
    if (
        tuple(saved["train_sats"]) != train_sats
        or saved["parameters"].size != model.pack.size
    ):
        sys.exit(f"{split['name']}: {source}'s fold is not this form's")
    return saved["parameters"]


def command_summary(args) -> int:
    in_dir = OUT / args.field
    print(
        "split | train | test | MAPE | debiased | NRLMSISE-00 | Ap >= 50 | NRLMSISE-00 | median model/measured"
    )
    pooled: dict[str, list[np.ndarray]] = {}
    for split in read_splits():
        path = in_dir / f"{split['name']}.npz"
        if not path.exists():
            continue
        z = load_fold(path)
        residual, msis = z["residual"], z["msis"]
        done = np.isfinite(msis)
        storm = z["ap_daily"] >= 50.0
        pooled.setdefault(split["kind"], []).append(
            np.column_stack([residual, fit.debias(residual, z["sat"]), msis])
        )
        stormy = (done & storm).any()
        print(
            f"{split['name']} | {int(z['train_rows'])} | {residual.size} | {g.mape(residual[done]):.1f} % | "
            f"{g.mape(fit.debias(residual, z['sat'])[done]):.1f} % | {g.mape(msis[done]):.1f} % | "
            + (
                f"{g.mape(residual[done & storm]):.1f} % | {g.mape(msis[done & storm]):.1f} % | "
                if stormy
                else "— | — | "
            )
            + f"{np.exp(np.median(residual[done])):.3f}"
        )
    for kind, parts in pooled.items():
        stacked = np.vstack(parts)
        done = np.isfinite(stacked[:, 2])
        print(
            f"pooled {kind}: {done.sum()} rows, MAPE {g.mape(stacked[done, 0]):.1f} %, "
            f"debiased by fold {g.mape(stacked[done, 1]):.1f} %, NRLMSISE-00 {g.mape(stacked[done, 2]):.1f} %"
        )
    return 0


def command_export(args) -> int:
    """Write a fold's fitted field as `Thermosphere::from_coefficients`'s arguments, and the generator's own
    values at 64 of the fold's scored rows, so a Rust caller can rebuild the field and check it (Ф30.H,
    Ф30.J).

    The field file also holds each satellite's log scale against the fold's reference (`scale_<SAT>`),
    and for the solar-wind field the share and the coupling map the fold rebuilt from its training hours
    (`share`, `knot_coupling`, `knot_ap60`). A candidate of Ф23.AA's batch adds its terms' keys, each only
    where its form has the term (`substeps`, `nitric_flux_exponent`, `flux_memory_s`, `excess_window_days`,
    `storm_kelvin`, `weimer_floor_k`, `sigma_flux_exponent`, `lyman_alpha`), R2 W4's batch its own (`helium`, the
    five `h`; `sigma_temperature_exponent`, `q`, which R2 W5's gradient form writes as 1), and a form without a gain
    has no `gain_exponent`. R2 W5's forms with the boundary's oxygen are not exported: the Rust worker has no oxygen
    term (ledger R14 adds it only for a candidate that reaches the lifetime arm).

    The second file has the columns of `crates/spacelab-propagation/tests/fixtures/sdtm_reference.csv`, the
    field alone with no satellite's log scale as `fit-sdtm-corpus.py`'s `emit` writes it, and two more: the
    two-scale excess's slow part `M_W - M81` (0 without it) and the row's Unix time. Its `f107` is the flux
    the field reads before the excess saturates it: the filtered one with the memory, `F10.7a L/Lbar81` on
    the Lyman-alpha arm. `examples/lifetime_campaign.rs --check-export` holds the field to both files, and
    the drivers it builds from the feed to the last five columns.
    """
    settings = FIELDS[args.field]
    if args.field not in EXPORTS:
        sys.exit(
            f"export writes the forms the Rust worker rebuilds: {', '.join(EXPORTS)}"
        )
    saved = np.load(OUT / args.field / f"{args.split}.npz")
    wind = settings["wind"] is not None
    rows, drivers = fit.load_corpus(
        STEP, trailing_mean=True, phase=PHASE, ap60=settings["ap60"], wind=wind
    )
    arg = g.fit_arguments(rows, drivers, 2)
    lyman = settings.get("euv") == "lyman-alpha"
    if lyman:
        arg["f107"] = fit.lyman_alpha_flux(rows)
    split = next(s for s in read_splits() if s["name"] == args.split)
    sat = rows["sat"].to_numpy()
    # The fold's training satellites, as `command_run` read them; a fold saved before it kept them
    # has none to compare with.
    train, _ = masks(rows["t"].to_numpy(), rows["family"].to_numpy(), split, sat)
    train_sats = tuple(s for s in fit.SATELLITES if s in set(sat[train]))
    if "train_sats" in saved.files and tuple(saved["train_sats"]) != train_sats:
        sys.exit(f"{args.split}: the fold trained on {tuple(saved['train_sats'])}")
    wind_lines = []
    if wind:
        hourly, epoch = drivers.driver, drivers.driver_epoch
        on_grid = fit.coupling_on_grid(hourly, epoch)
        wind_map = fold_map(on_grid, hourly, epoch, split)
        # As `command_run` scores the fold: the drive on the fold's own map, and no whole-span map.
        arg["wind"] = fold_drive(on_grid, hourly, epoch, split)
        arg["wind_map"] = None
        wind_lines = [
            f"knot_coupling {' '.join(g.literal(c) for c in wind_map.coupling)}",
            f"knot_ap60 {' '.join(g.literal(a) for a in wind_map.ap60)}",
        ]
    p = saved["parameters"]
    model = fold_model(arg, sat, train_sats, settings, None)
    if p.size != model.pack.size:
        sys.exit(
            f"{args.split}: {p.size} parameters saved, the form has {model.pack.size}"
        )
    pk = model.pack
    kernel = model.kernel(p)
    heating, nitric, saturation = kernel[:3]
    design = model.design_at(p)
    storm = model.storm_rows
    gain, memory, window = model.gain(p), model.memory(p), model.window(p)
    grid = np.zeros((g.DRIVERS, arg["k"]))
    for (d, k), c in zip(model.pairs, p[: pk.n_c], strict=True):
        grid[d, k] = c
    boundary = p[pk.i_boundary]
    lines = [
        f"# SDTM-1 field fitted by tools/evaluate-sdtm.py, field {args.field}, split {args.split}.",
        f"sigma {g.literal(model.shape(p))}",
        f"boundary_scale {g.literal(np.exp(boundary))}",
        f"heating_s {g.literal(heating * 3600.0)}",
        f"nitric_oxide_s {g.literal(nitric * 3600.0)}",
        f"saturation {g.literal(saturation)}",
        f"excess_scale {g.literal(model.excess(p))}",
        *(() if gain is None else (f"gain_exponent {g.literal(gain)}",)),
        *(f"coefficients {' '.join(g.literal(c) for c in row)}" for row in grid),
        *(
            f"scale_{sat} {g.literal(s)}"
            for sat, s in zip(
                pk.scaled,
                p[pk.i_scale : pk.i_scale + len(pk.scaled)],
                strict=True,
            )
        ),
    ]
    share = model.share(kernel)
    if share is not None:
        lines += [f"share {g.literal(share)}", *wind_lines]
    terms = {
        "substeps": None if model.substeps == 1 else float(model.substeps),
        "nitric_flux_exponent": model.kn(p),
        "flux_memory_s": None if memory is None else memory * 3600.0,
        "excess_window_days": window,
        "weimer_floor_k": float(p[pk.i_eps]) if pk.weimer else None,
        "sigma_flux_exponent": float(p[pk.i_p]) if pk.sigma_flux else None,
        "lyman_alpha": 1.0 if lyman else None,
        "sigma_temperature_exponent": model.exponent_q(p)
        if pk.sigma_temperature or pk.sigma_gradient
        else None,
    }
    lines += [f"{key} {g.literal(v)}" for key, v in terms.items() if v is not None]
    if pk.kelvin:
        theta = p[pk.i_theta : pk.i_theta + 4]
        lines.append(f"storm_kelvin {' '.join(g.literal(x) for x in theta)}")
    if pk.helium:
        # The level alone is the five terms with the four structure terms at 0.
        h = np.zeros(5)
        h[: pk.n_helium] = p[pk.i_helium : pk.i_helium + pk.n_helium]
        lines.append(f"helium {' '.join(g.literal(x) for x in h)}")
    stem = OUT / args.field / args.split
    stem.with_suffix(".field").write_text("\n".join(lines) + "\n")

    test = saved["test"]
    index = test[np.linspace(0, test.size - 1, 64).astype(int)]
    t_inf, _ = model.temperature(p, index, design)
    ln_rho, _ = g.profile(
        t_inf,
        model.shape_rows(p, index, t_inf),
        arg["zeta"][index],
        None,
        model.helium(p, index),
    )
    f107 = model.field_flux(memory)
    shift = np.zeros(sat.size) if window is None else model.window_shift(window)
    unix = rows["t"].dt.epoch("us").to_numpy() / 1.0e6
    fixture = [
        "# altitude_m,latitude_rad,local_solar_time_h,day_of_year,f107,f107a,storm_ap,t_inf_K,density_kg_m3,"
        "excess_shift_sfu,unix_s"
    ]
    for j, i in enumerate(index):
        fixture.append(
            ",".join(
                g.literal(x)
                for x in (
                    rows["altitude"][int(i)],
                    np.deg2rad(rows["latitude"][int(i)]),
                    rows["lst"][int(i)],
                    arg["doy"][i],
                    f107[i],
                    arg["f107a"][i],
                    storm[i],
                    t_inf[j],
                    np.exp(ln_rho[j] + boundary),
                    shift[i],
                    unix[i],
                )
            )
        )
    stem.with_suffix(".fixture.csv").write_text("\n".join(fixture) + "\n")
    print(f"wrote {stem.with_suffix('.field')} and {stem.with_suffix('.fixture.csv')}")
    return 0


def lifetime_campaign():
    """`tools/lifetime-campaign.py`, whose jobs and worker the two field kinds run."""
    spec = importlib.util.spec_from_file_location(
        "lifetime_campaign", HERE / "lifetime-campaign.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["lifetime_campaign"] = module
    spec.loader.exec_module(module)
    return module


# §10.43's arms: the spheres of one era and one surface, by catalogue number. Starshine 1 and 2 are
# 68 % mirrors, whose edges raise the physical `C_d` by an amount nobody has measured (§10.39).
SPHERE_ARMS = {
    "GFZ-1, 1995-1999": (23558,),
    "ODERACS, 1994-1996": (22994, 22995, 23471, 22990, 22991, 23472),
    "Starshine 1 and 2, 1999-2002": (25769, 26996),
    "Starshine 3, 2001-2003": (26929,),
    "ANDE, 2007-2010": (29664, 29667, 35694, 35693),
}
MODEL_NAMES = {"sdtm": "SDTM-1", "msis": "NRLMSISE-00"}


def worker_field(args) -> tuple[str, ...]:
    """The worker's arguments that read `--field-file`; none for the shipped field. A field of the Lyman-alpha
    arm (`lyman_alpha`) also gets the composite its flux reads. `--whole-history` passes through, for the
    shipped field too."""
    whole = ("--whole-history",) if args.whole_history else ()
    if args.field_file is None:
        return whole
    extra = ("--field", str(args.field_file.resolve()), *whole)
    keys = {
        line.split()[0]
        for line in args.field_file.read_text().splitlines()
        if line.strip()
    }
    if "lyman_alpha" in keys:
        if not fit.LYMAN_ALPHA.exists():
            sys.exit(f"no {fit.LYMAN_ALPHA}; run tools/solar_proxy_admissibility.py")
        extra += ("--lyman-alpha", str(fit.LYMAN_ALPHA))
    return extra


def field_label(args) -> str:
    label = (
        "the shipped field, compiled in"
        if args.field_file is None
        else str(args.field_file)
    )
    return label + (", its storm state over the whole feed" if args.whole_history else "")


def sphere_rows(lc, chosen, models, processes, extra) -> list[dict[str, Any]]:
    """One row a sphere and lead: its true remaining time, d, and the `C_d` each model needs."""
    truth, _, needed = lc.sphere_needs(chosen, models, processes, extra)
    rows = []
    for number, name, *_ in chosen:
        for lead in lc.LEADS_DAYS:
            if (number, lead) in truth:
                rows.append(
                    {
                        "number": number,
                        "sphere": name,
                        "lead": lead,
                        "true_d": truth[(number, lead)] / lc.DAY,
                        **{model: needed[(number, lead, model)] for model in models},
                    }
                )
    return rows


def arm_lines(rows: list[dict[str, Any]], models: tuple[str, ...]) -> list[str]:
    """Each arm's needed `C_d`: median and range over its spheres and leads, and the median at leads of
    90 days or less."""
    lines = []
    for arm, numbers in SPHERE_ARMS.items():
        mine = [r for r in rows if r["number"] in numbers]
        if not mine:
            continue
        cells = []
        for model in models:
            every = [r[model] for r in mine if r[model] is not None]
            short = [r[model] for r in mine if r[model] is not None and r["lead"] <= 90]
            if not every:
                cells.append("— | —")
                continue
            cells.append(
                f"{np.median(every):.3f} ({min(every):.3f}-{max(every):.3f}) | "
                + (f"{np.median(short):.3f}" if short else "—")
            )
        spheres = len({r["number"] for r in mine})
        lines.append(f"{arm} | {spheres} | " + " | ".join(cells))
    return lines


BOUND_REACH = 1.0e-6
"""R13's check A: a parameter within this fraction of its bound interval's width from an end is at the bound."""


def slot_names(pk) -> dict[int, str]:
    """A name for each slot of `pk` that has one: its `i_*` index, the helium's five, the satellites' scales."""
    names = {}
    for attr in dir(pk):
        if attr.startswith("i_") and attr not in ("i_helium", "i_scale"):
            value = getattr(pk, attr)
            if isinstance(value, int) and 0 <= value < pk.size:
                names.setdefault(value, attr.removeprefix("i_"))
    if getattr(pk, "helium", False):
        for k, term in enumerate(("h0", "h1", "h2", "hc", "hs")[: pk.n_helium]):
            names[pk.i_helium + k] = f"helium {term}"
    for k, sat in enumerate(pk.scaled):
        names[pk.i_scale + k] = f"scale {sat}"
    return names


def at_bounds(parameters: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """The indices of the parameters with a finite bound interval that lie within `BOUND_REACH` of its width
    from either end."""
    width = upper - lower
    finite = np.isfinite(lower) & np.isfinite(upper)
    reach = BOUND_REACH * np.where(finite, width, 0.0)
    near = (parameters - lower <= reach) | (upper - parameters <= reach)
    return np.flatnonzero(finite & near)


def command_bounds(args) -> int:
    """R13's check A on a field's saved fits: each fitted parameter against the bounds its fit had
    (`CorpusModel.start_and_bounds`). Reads the fits' parameters only, no scored row."""
    settings = FIELDS[args.field]
    paths = sorted((OUT / args.field).glob("*.npz"))
    if not paths:
        sys.exit(f"{OUT / args.field}: no saved fit")
    rows, drivers = fit.load_corpus(
        STEP,
        trailing_mean=True,
        phase=PHASE,
        ap60=settings["ap60"],
        wind=settings["wind"] is not None,
    )
    arg = g.fit_arguments(rows, drivers, 2)
    sat = rows["sat"].to_numpy()
    active = 0
    for path in paths:
        saved = np.load(path)
        model = fold_model(arg, sat, tuple(saved["train_sats"]), settings, None)
        _, lower, upper = model.start_and_bounds()
        p = saved["parameters"]
        if p.size != lower.size:
            sys.exit(f"{path.name}: {p.size} parameters, the form has {lower.size}")
        names = slot_names(model.pack)
        hit = at_bounds(p, lower, upper)
        active += hit.size
        cells = [f"{names.get(int(j), f'slot {j}')} = {p[j]:.6g} in [{lower[j]:.6g}, {upper[j]:.6g}]" for j in hit]
        print(f"{path.stem}: {'; '.join(cells) if cells else 'no parameter at a bound'}")
    verdict = "holds" if active == 0 else f"fails, {active} parameter(s) at a bound"
    print(f"A on {args.field}, {len(paths)} fits: {verdict}")
    return 0


def command_spheres(args) -> int:
    lc = lifetime_campaign()
    chosen = [s for s in lc.SPHERES if not args.objects or s[0] in args.objects]
    models = ("sdtm", "msis") if args.msis else ("sdtm",)
    print(f"field: {field_label(args)}", flush=True)
    rows = sphere_rows(lc, chosen, models, args.processes, worker_field(args))
    print(
        "sphere | lead d | true remaining d | "
        + " | ".join(f"C_d {MODEL_NAMES[m]} needs" for m in models)
    )
    for r in rows:
        print(
            f"{r['sphere']} | {r['lead']} | {r['true_d']:.2f} | "
            + " | ".join(
                "outside 1.2-3.6" if r[m] is None else f"{r[m]:.3f}" for m in models
            )
        )
    print(
        "\narm | spheres | "
        + " | ".join(
            f"C_d {MODEL_NAMES[m]} needs, median (range) | at leads <= 90 d, median"
            for m in models
        )
    )
    print("\n".join(arm_lines(rows, models)))
    if args.out is not None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
        g.write_table(
            args.out, columns, ([r.get(k) for k in columns] for r in rows), "\t"
        )
    return 0


def calibration_lines(lc, by, models: tuple[str, ...]) -> list[str]:
    """Each model's own error on the calibration part, by lead."""
    lines = []
    for model in models:
        for lead in lc.LEADS_DAYS:
            rows = [v[model] for (_, k, _), v in by.items() if k == lead and model in v]
            if not rows:
                continue
            observed = [float(r["ln_observed"]) for r in rows]
            lines.append(
                f"{MODEL_NAMES.get(model, model)} | {lead} | {len(rows)} | {np.median(observed):.3f} | "
                f"{np.mean(observed):.3f} | {np.median([float(r['signed_observed']) for r in rows]):+.3f} | "
                f"{np.median([float(r['ln_persistence']) for r in rows]):.3f}"
            )
    return lines


def command_lifetimes(args) -> int:
    lc = lifetime_campaign()
    models = ("sdtm", "msis") if args.msis else ("sdtm",)
    print(f"field: {field_label(args)}", flush=True)
    by = lc.calibration_scores(
        models, args.processes, worker_field(args), tuple(args.leads), args.part
    )
    if not args.msis and args.part == "cal":
        recorded = lc.recorded_calibration()
        for key, v in by.items():
            if "msis" in recorded[key]:
                v["msis"] = recorded[key]["msis"]
    print(
        ("§10.37's calibration part" if args.part == "cal" else "R2 W2's new set N")
        + ", |ln T/T_true|, T the predicted and T_true the true remaining time\n"
        "model | lead d | objects | median, observed | mean, observed | median ln(T/T_true), observed | "
        "median, persistence"
    )
    print("\n".join(calibration_lines(lc, by, models)))
    if args.against is not None:
        other = pl.read_csv(
            args.against,
            separator="\t",
            infer_schema=False,
            empty_string_is_null=False,
        )
        for r in other.filter(pl.col("model") == "sdtm").iter_rows(named=True):
            key = (args.part, int(r["lead"]), r["launch"])
            if key in by:
                by[key]["against"] = {
                    "ln_observed": r["ln_observed"],
                    "ln_persistence": r["ln_persistence"],
                }
    msis = "NRLMSISE-00" if args.msis else "NRLMSISE-00 as §10.37's run recorded it"
    for second, label in (("msis", msis), ("against", str(args.against))):
        lines = lc.paired_lines(by, (args.part,), first="sdtm", second=second)
        if lines:
            print(
                f"\nthis field minus {label}, paired by launch: part | leads | objects | "
                "mean, observed | median, observed | mean, persistence"
            )
            print("\n".join(lines))
    if args.out is not None:
        table = [
            {"lead": lead, "launch": launch, "model": model, **row}
            for (_, lead, launch), v in by.items()
            for model, row in v.items()
            if model in models
        ]
        columns = list(dict.fromkeys(k for r in table for k in r))
        g.write_table(
            args.out, columns, ([r.get(k) for k in columns] for r in table), "\t"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(required=True)
    sub.add_parser("splits").set_defaults(func=command_splits)
    runner = sub.add_parser("run")
    runner.add_argument(
        "--kind",
        required=True,
        choices=("family", "origin", "frozen", "storm", "joint", "windows"),
    )
    runner.add_argument("--only")
    runner.add_argument("--field", default="default", choices=sorted(FIELDS))
    runner.add_argument(
        "--legacy-penalty",
        action="store_true",
        help="scale the ridge over every row, as the fit tool does: the reproduction gate only",
    )
    runner.set_defaults(func=command_run)
    cache = sub.add_parser("msis", help="compute NRLMSISE-00 on a corpus's rows, and fingerprint it")
    cache.add_argument("--field", default="default", choices=sorted(FIELDS))
    cache.set_defaults(func=command_msis)
    summary = sub.add_parser("summary")
    summary.add_argument("--field", default="default")
    summary.set_defaults(func=command_summary)
    export = sub.add_parser("export")
    export.add_argument("--split", required=True)
    export.add_argument("--field", default="default", choices=sorted(FIELDS))
    export.set_defaults(func=command_export)
    bounds = sub.add_parser(
        "bounds", help="R13's check A: which fitted parameters sit at a bound, in each saved fit"
    )
    bounds.add_argument("--field", required=True, choices=sorted(FIELDS))
    bounds.set_defaults(func=command_bounds)
    for name, command in (
        ("spheres", command_spheres),
        ("lifetimes", command_lifetimes),
    ):
        kind = sub.add_parser(name)
        kind.add_argument(
            "--field-file",
            type=pathlib.Path,
            help="a field as export or lifetime_campaign --write-field writes it; none reads the "
            "shipped field compiled in",
        )
        kind.add_argument(
            "--msis", action="store_true", help="NRLMSISE-00 too, the comparator"
        )
        kind.add_argument(
            "--out", type=pathlib.Path, help="write the rows as a tab-separated table"
        )
        kind.add_argument("--processes", type=int, default=4)
        kind.add_argument(
            "--whole-history",
            action="store_true",
            help="run every field's storm state over the whole feed, the shipped one's too: docs/sdtm-selection-ledger.md R6",
        )
        kind.set_defaults(func=command)
    sub.choices["spheres"].add_argument(
        "--objects",
        type=int,
        nargs="+",
        metavar="N",
        help="only these catalogue numbers",
    )
    sub.choices["lifetimes"].add_argument(
        "--leads",
        type=int,
        nargs="+",
        default=(7, 30, 90, 365, 1095),
        help="only these leads, days",
    )
    sub.choices["lifetimes"].add_argument(
        "--part",
        choices=("cal", "new"),
        default="cal",
        help="§10.37's calibration part, or R2 W2's new set N (docs/sdtm-selection-ledger.md R12)",
    )
    sub.choices["lifetimes"].add_argument(
        "--against",
        type=pathlib.Path,
        help="another field's lifetimes --out table, to pair this field with launch by launch",
    )
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
