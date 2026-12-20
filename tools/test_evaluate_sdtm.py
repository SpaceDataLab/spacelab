#!/usr/bin/env python3
"""The harness refuses a leak: `tools/evaluate-sdtm.py`'s guards against deliberately leaked folds.

    uv run --project tools --locked python -I tools/test_evaluate_sdtm.py

The tests build a small fake corpus and hand each guard the fold it must refuse. They also rebuild the
coupling map with and without an extreme test hour, to show that the hour reaches the leaked map and does
not reach the fold's own.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "evaluate_sdtm", HERE / "evaluate-sdtm.py"
)
assert spec is not None and spec.loader is not None
harness = importlib.util.module_from_spec(spec)
sys.modules["evaluate_sdtm"] = harness
spec.loader.exec_module(harness)

T = np.datetime64("2010-01-01", "us") + np.arange(240).astype("timedelta64[D]")
FAMILY = np.array(["CHAMP", "GRACE", "Swarm"] * 80)
ORIGIN = {"name": "o", "kind": "origin", "cut": "2010-05-01", "until": "2010-07-01"}
FROZEN = {**ORIGIN, "name": "z", "kind": "frozen", "until": "2011-01-01"}
STORM = {"name": "s", "kind": "storm", "start": "2010-03-01", "end": "2010-03-11"}
JOINT = {**STORM, "name": "j", "kind": "joint", "family": "GRACE"}
FOLD = {"name": "f", "kind": "family", "family": "Swarm"}
SAT = np.array(["CH", "GA", "SB"] * 80)
# Two cases of another benchmark: a CHAMP one, and a Swarm B one on the satellite the benchmark held out.
WINDOWS = {
    "name": "w",
    "kind": "windows",
    "cases": [
        {"sat": "CH", "start": "2010-02-01", "end": "2010-02-04"},
        {"sat": "SB", "start": "2010-06-01", "end": "2010-06-04"},
    ],
    "hold_out": ["SB"],
    "pad_hours": 24.0,
    "until": "2010-08-01",
}


def refused(split, train, test) -> bool:
    try:
        harness.guard(T, FAMILY, split, train, test)
    except harness.LeakError:
        return True
    return False


def test_each_split_passes_its_own_guard() -> None:
    for split in (ORIGIN, FROZEN, STORM, JOINT, FOLD):
        train, test = harness.masks(T, FAMILY, split)
        assert train.size and test.size, split
        assert not refused(split, train, test), split


def test_origin_scores_after_the_cut_and_trains_before_it() -> None:
    train, test = harness.masks(T, FAMILY, ORIGIN)
    assert T[train].max() < T[test].min()
    assert T[test].max() < np.datetime64("2010-07-01")


def test_a_future_row_is_refused() -> None:
    for split in (ORIGIN, FROZEN):
        train, test = harness.masks(T, FAMILY, split)
        assert refused(split, np.append(train, test[0]), test[1:]), split


def test_frozen_scores_every_row_after_its_cut() -> None:
    train, test = harness.masks(T, FAMILY, FROZEN)
    cut = harness.stamp(FROZEN["cut"])
    assert np.array_equal(T[test], T[np.searchsorted(T, cut) :])
    assert T[train].max() < cut


def test_a_row_in_both_sets_is_refused() -> None:
    train, test = harness.masks(T, FAMILY, ORIGIN)
    assert refused(ORIGIN, np.append(train, test[0]), test)


def test_a_row_of_the_storm_is_refused() -> None:
    train, test = harness.masks(T, FAMILY, STORM)
    assert refused(STORM, np.append(train, test[0]), test[1:])


def test_the_held_out_family_is_refused() -> None:
    train, test = harness.masks(T, FAMILY, FOLD)
    assert refused(FOLD, np.append(train, test[0]), test[1:])


def test_joint_holds_out_the_family_and_the_storm_both() -> None:
    train, test = harness.masks(T, FAMILY, JOINT)
    assert (FAMILY[test] == "GRACE").all()
    assert not (FAMILY[train] == "GRACE").any()
    inside = (T[train] >= np.datetime64("2010-03-01")) & (
        T[train] < np.datetime64("2010-03-11")
    )
    assert not inside.any()
    outside_family = np.flatnonzero(FAMILY != "GRACE")
    in_storm = outside_family[
        (T[outside_family] >= np.datetime64("2010-03-01"))
        & (T[outside_family] < np.datetime64("2010-03-11"))
    ]
    assert refused(JOINT, np.append(train, in_storm[0]), test)


def windows_refused(train: np.ndarray, test: np.ndarray) -> bool:
    try:
        harness.guard(T, FAMILY, WINDOWS, train, test, SAT)
    except harness.LeakError:
        return True
    return False


def test_windows_score_each_case_on_its_own_satellite_and_train_outside_every_padded_span() -> (
    None
):
    days = T
    train, test = harness.masks(days, FAMILY, WINDOWS, SAT)
    assert not windows_refused(train, test)
    feb = (days >= np.datetime64("2010-02-01")) & (days < np.datetime64("2010-02-04"))
    jun = (days >= np.datetime64("2010-06-01")) & (days < np.datetime64("2010-06-04"))
    assert np.array_equal(
        test, np.flatnonzero((feb & (SAT == "CH")) | (jun & (SAT == "SB")))
    )
    padded = (days >= np.datetime64("2010-01-31")) & (
        days < np.datetime64("2010-02-05")
    )
    padded |= (days >= np.datetime64("2010-05-31")) & (
        days < np.datetime64("2010-06-05")
    )
    expected = ~padded & (SAT != "SB") & (days < np.datetime64("2010-08-01"))
    assert np.array_equal(train, np.flatnonzero(expected))


def test_windows_refuse_a_padded_row_a_held_out_satellite_and_a_row_after_the_end() -> (
    None
):
    days = T
    train, test = harness.masks(days, FAMILY, WINDOWS, SAT)
    pad_row = np.flatnonzero((days == np.datetime64("2010-02-04")) & (SAT == "GA"))[0]
    swarm_b = np.flatnonzero((SAT == "SB") & (days < np.datetime64("2010-05-01")))[0]
    late = np.flatnonzero((SAT == "CH") & (days >= np.datetime64("2010-08-01")))[0]
    for leaked in (pad_row, swarm_b, late):
        assert windows_refused(np.append(train, leaked), test), days[leaked]


def test_every_benchmark_manifest_reads_as_its_cases() -> None:
    for split in harness.BENCHMARKS:
        sat, start, end = harness.case_spans(split)
        assert sat.size and (start < end).all(), split["name"]
        assert set(split["hold_out"]) <= set(harness.fit.SATELLITES), split["name"]


def test_inside_spans_is_the_brute_force_membership_of_overlapping_spans() -> None:
    rng = np.random.default_rng(25)
    base = np.datetime64("2010-01-01T00:00", "ns")
    hour = np.timedelta64(3600, "s")
    for _ in range(50):
        start = base + rng.integers(0, 500, 12) * hour
        end = start + rng.integers(0, 80, 12) * hour
        t = base + rng.integers(-10, 600, 400) * hour
        brute = ((t[:, None] >= start) & (t[:, None] < end)).any(axis=1)
        assert np.array_equal(harness.inside_spans(t, start, end), brute)


def test_a_map_on_a_test_hour_is_refused() -> None:
    late = np.array(
        [np.datetime64("2010-04-01"), np.datetime64("2010-05-02")],
        dtype="datetime64[ns]",
    )
    try:
        harness.guard_map(late, ORIGIN)
    except harness.LeakError:
        return
    raise AssertionError("the guard let a test hour through")


def test_an_extreme_test_hour_moves_a_leaked_map_and_not_the_folds_own() -> None:
    epoch = dt.datetime(2010, 1, 1)
    n = 24 * 180
    rng = np.random.default_rng(1)
    hourly = rng.choice(np.array([0.0, 2.0, 4.0, 7.0, 15.0, 27.0, 48.0, 80.0]), size=n)
    coupling = 100.0 * (hourly + rng.uniform(0.0, 1.0, n))
    hours = np.datetime64(epoch, "us") + np.arange(n).astype("timedelta64[h]")
    cut = harness.stamp(ORIGIN["cut"])
    test_hours = hours >= cut
    assert test_hours.any()
    changed = coupling.copy()
    changed[test_hours] *= 50.0

    own_before = harness.fold_drive(coupling, hourly, epoch, ORIGIN)
    own_after = harness.fold_drive(changed, hourly, epoch, ORIGIN)
    # The drive on training hours reads a map that never saw the test hours, so it is unchanged.
    assert np.array_equal(own_before[~test_hours], own_after[~test_hours])

    def leaked(values: np.ndarray) -> np.ndarray:
        return harness.fit.coupling_map(values, hourly, hours)(values)

    assert not np.array_equal(
        leaked(coupling)[~test_hours], leaked(changed)[~test_hours]
    )


def test_heating_alone_is_the_shipped_state_without_cooling_and_the_kernel_without_its_onset() -> (
    None
):
    fit, g = harness.fit, harness.g
    ap = np.random.default_rng(5).gamma(0.6, 25.0, 4000)
    cadence, heating = 10_800.0, 17.4
    alone = fit.cooling_grid(ap, heating, 32.6, np.inf, cadence, 0)
    decay = np.exp(-cadence / 3600.0 / heating)
    y, explicit = 0.0, np.empty(ap.size)
    for i, u in enumerate(ap):
        y = u + (y - u) * decay
        explicit[i] = y
    assert np.allclose(alone, explicit, rtol=1e-12, atol=0.0)
    # `storm_grid` starts in steady state and `cooling_grid` from rest: compare after 300 steps, 50 heating times.
    gap = [
        np.abs(g.storm_grid(ap, onset, heating * 3600.0, cadence) - alone)[300:].max()
        / alone[300:].max()
        for onset in (1.0, 1.0e-3)
    ]
    assert gap[1] < 1e-7 and 500.0 < gap[0] / gap[1] < 2000.0, gap


def test_the_rungs_pack_their_kernel_slots_and_refuse_a_state_they_are_the_limit_of() -> (
    None
):
    fit = harness.fit
    for limit, n_kernel in ((None, 2), ("first-order", 1), ("instant", 0)):
        pk = fit.Packing(
            n_c=7, scaled=("SA", "SB"), free_sigma=True, cooling=False, limit=limit
        )
        assert pk.n_kernel == n_kernel and pk.i_boundary == 7 + n_kernel
        used = [j for j in (pk.i_onset, pk.i_gap) if j >= 0]
        assert used == list(range(7, 7 + n_kernel)), (limit, used)
        assert pk.size == 7 + n_kernel + 1 + 2 + 1
    try:
        fit.CorpusModel({}, np.array([]), (), (), 0.0, None, True, limit="instant")
    except ValueError:
        pass
    else:
        raise AssertionError("a rung with cooling was accepted")


def test_no_scales_is_the_shipped_form_on_one_level() -> None:
    fields = harness.FIELDS
    assert "scales" not in fields["default"]
    assert {k: v for k, v in fields["no_scales"].items() if k != "scales"} == fields[
        "default"
    ]
    assert fields["no_scales"]["scales"] is False
    pk = harness.fit.Packing(n_c=7, scaled=(), free_sigma=True, cooling=True)
    assert pk.i_scale == pk.i_boundary + 1 and pk.size == pk.i_scale + 1


def test_the_composition_rival_takes_three_slots_last_and_moves_no_other() -> None:
    fields, fit = harness.FIELDS, harness.fit
    assert {k: v for k, v in fields["composition"].items() if k != "composition"} == (
        fields["default"]
    )
    common = {
        "n_c": 7,
        "scaled": ("SA",),
        "free_sigma": True,
        "cooling": True,
        "free_excess": True,
    }
    shipped = fit.Packing(**common, free_gain=True, free_knee=True)
    rival = fit.Packing(**common, free_gain=True, free_knee=True, composition=True)
    assert (rival.i_gain, rival.i_knee, rival.i_excess) == (
        shipped.i_gain,
        shipped.i_knee,
        shipped.i_excess,
    )
    assert rival.size == shipped.size + 3 and rival.i_oxygen == shipped.size
    assert shipped.i_oxygen == -1


def test_the_delta_and_linear_rivals_pack_their_slots_and_refuse_each_other() -> None:
    fields, fit = harness.FIELDS, harness.fit
    for name in ("delta", "linear"):
        assert {k: v for k, v in fields[name].items() if k != name} == fields["default"]
    common = {"n_c": 7, "scaled": ("SA",), "free_sigma": True, "cooling": True}
    shipped = fit.Packing(**common, free_gain=True)
    both = fit.Packing(**common, free_gain=True, composition=True, delta=True)
    assert both.i_gain == shipped.i_gain and both.size == shipped.size + 4
    assert (both.i_oxygen, both.i_delta) == (shipped.size, shipped.size + 3)
    linear = fit.Packing(**common, free_gain=True, linear=True)
    assert linear.size == shipped.size and linear.i_cool == shipped.i_cool
    for wrong in ({"delta": True, "linear": True}, {"delta": True, "mix": 0.5}):
        try:
            fit.CorpusModel({}, np.array([]), (), (), 0.0, None, True, **wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong} was accepted")


def test_the_delta_cooling_is_the_shipped_one_at_zero_and_settles_where_maxima_says() -> (
    None
):
    fit = harness.fit
    ap = np.random.default_rng(7).gamma(0.6, 25.0, 3000)
    shipped = fit.cooling_grid(ap, 6.0, 20.0, 300.0, 10_800.0, 0)
    assert np.array_equal(
        fit.cooling_grid(ap, 6.0, 20.0, 300.0, 10_800.0, 0, delta=0.0), shipped
    )
    # `sdtm_overcooling.mac` A4: under a held drive h the state settles at h (Hs - delta)/(Hs + h).
    h, hs, delta = 120.0, 250.0, 40.0
    held = fit.cooling_grid(np.full(2000, h), 9.0, 30.0, hs, 10_800.0, 0, delta=delta)
    assert np.isclose(held[-1], h * (hs - delta) / (hs + h), rtol=1e-12, atol=0.0)
    # A storm, then quiet under a still-high N: below zero while delta N > H Hs.
    storm = np.r_[np.full(8, 300.0), np.full(400, 5.0)]
    after = fit.cooling_grid(storm, 9.0, 30.0, hs, 10_800.0, 0, delta=delta)
    assert after.min() < 0.0 < after[-1]


def test_the_linear_form_is_exact_settles_linearly_and_undershoots() -> None:
    fit = harness.fit
    tc, tn, beta, q = 9.0, 30.0, 0.35, 200.0
    held = fit.linear_grid(np.full(3000, q), tc, tn, beta, 3600.0, 0)
    assert np.isclose(held[-1], (1.0 - beta) * q, rtol=1e-12, atol=0.0)
    # `sdtm_overcooling.mac` B4: after the drive stops, D e^(t/tn) -> -beta Q tn/(tn - tc).
    out = fit.linear_grid(
        np.r_[np.full(3000, q), np.zeros(600)], tc, tn, beta, 3600.0, 0
    )
    t = np.arange(1, 601, dtype=float)
    assert out[3000:].min() < 0.0
    assert np.isclose(
        out[-1] * np.exp(t[-1] / tn), -beta * q * tn / (tn - tc), rtol=1e-9
    )
    # Exact for a held drive: three 1 h steps are one 3 h step.
    ap = np.random.default_rng(3).gamma(0.6, 25.0, 500)
    coarse = fit.linear_grid(ap, tc, tn, beta, 10_800.0, 0)
    fine = fit.linear_grid(np.repeat(ap, 3), tc, tn, beta, 3600.0, 0)
    assert np.allclose(fine[2::3], coarse, rtol=1e-12, atol=1e-10)
    # Where the two times meet, the step is the limit of the steps beside it.
    met = fit.linear_grid(ap, 12.0, 12.0, beta, 10_800.0, 0)
    near = fit.linear_grid(ap, 12.0, 12.0 * (1.0 + 1e-7), beta, 10_800.0, 0)
    assert np.allclose(met, near, rtol=1e-5, atol=1e-9)


def test_the_corpus_variant_field_is_the_shipped_form_on_another_corpus() -> None:
    fields = harness.FIELDS
    assert {k: v for k, v in fields["gc_v02"].items() if k != "corpus"} == fields[
        "default"
    ]
    assert "corpus" not in fields["default"]


def test_a_flux_scaled_nitric_time_is_the_shipped_one_at_a_constant_and_faster_at_high_flux() -> (
    None
):
    fit, fields = harness.fit, harness.FIELDS
    assert {k: v for k, v in fields["nitric_flux"].items() if k != "nitric_flux"} == (
        fields["default"]
    )
    common = {"n_c": 7, "scaled": ("SA",), "free_sigma": True, "cooling": True}
    shipped = fit.Packing(**common, free_gain=True)
    rival = fit.Packing(**common, free_gain=True, composition=True, nitric_flux=True)
    assert rival.i_gain == shipped.i_gain
    assert (rival.i_oxygen, rival.i_kn) == (shipped.size, shipped.size + 3)
    ap = np.random.default_rng(11).gamma(0.6, 25.0, 3000)
    scalar = fit.cooling_grid(ap, 6.0, 20.0, 300.0, 10_800.0, 0)
    held = fit.cooling_grid(ap, 6.0, np.full(ap.size, 20.0), 300.0, 10_800.0, 0)
    assert np.array_equal(held, scalar)
    # `sdtm_nitric_flux.mac` 4: the time does not move the steady state, only how fast it is reached.
    storm = np.r_[np.full(16, 250.0), np.full(80, 4.0)]
    slow = fit.cooling_grid(
        storm, 6.0, 20.0 * (200.0 / 150.0) ** 1.2, 300.0, 10_800.0, 0
    )
    fast = fit.cooling_grid(
        storm, 6.0, 20.0 * (200.0 / 150.0) ** -1.2, 300.0, 10_800.0, 0
    )
    assert np.isclose(slow[-1], fast[-1], rtol=1e-3)
    assert not np.allclose(slow[16:40], fast[16:40], rtol=1e-3)
    try:
        fit.CorpusModel({}, np.array([]), (), (), 0.0, None, True, nitric_flux="fit")
    except ValueError:
        pass
    else:
        raise AssertionError("a flux-scaled time without a flux grid was accepted")


def test_the_held_nitric_time_field_is_wang_et_al_s_middle_and_fits_no_slot() -> None:
    fit, fields = harness.fit, harness.FIELDS
    held = fields["nitric_flux_wang"]
    assert {k: v for k, v in held.items() if k != "nitric_flux"} == fields["default"]
    # `derivations/sdtm_nitric_flux.mac` 5 at a ratio of 7/2 between F10.7a 70 and 200, to 30 digits in
    # Maxima and PARI/GP: 1.19330974196566946430933276836.
    assert abs(held["nitric_flux"] - 1.1933097419656695) <= 1e-16
    try:
        fit.CorpusModel({}, np.array([]), (), (), 0.0, None, True, nitric_flux=1.2)
    except ValueError:
        pass
    else:
        raise AssertionError("a held flux-scaled time without a flux grid was accepted")


def test_the_flux_memory_is_the_day_s_flux_at_tau_0_and_delays_a_spike_without_losing_it() -> (
    None
):
    fit, fields = harness.fit, harness.FIELDS
    for name, form in (("flux_memory", "heating"), ("flux_memory_fit", "fit")):
        assert fields[name] == {**fields["default"], "flux_memory": form}
    daily = 100.0 + np.random.default_rng(7).gamma(1.5, 20.0, 400)
    # `sdtm_flux_memory.mac` 2: as tau -> 0 the filter returns the day's own flux, bit for bit.
    assert np.array_equal(fit.flux_memory(daily, 1e-3), daily)
    # 1 and 4: lfilter's recursion is the exact daily step G1 = F + (G0 - F) exp(-24/tau).
    tau, state, stepped = 30.0, daily[0], np.empty_like(daily)
    for i, f in enumerate(daily):
        state = f + (state - f) * np.exp(-24.0 / tau)
        stepped[i] = state
    assert np.allclose(fit.flux_memory(daily, tau), stepped, rtol=0.0, atol=1e-11)
    # 5 and 7: a one-day spike's excess peaks at A (1 - a) and sums to A.
    spike = np.full(200, 100.0)
    spike[10] += 500.0
    excess = fit.flux_memory(spike, 18.0) - 100.0
    assert np.isclose(excess[10], 500.0 * (1.0 - np.exp(-24.0 / 18.0)), rtol=1e-13)
    assert np.isclose(excess.sum(), 500.0, rtol=1e-12)
    common = {
        "n_c": 7,
        "scaled": ("SA",),
        "free_sigma": True,
        "cooling": True,
        "free_gain": True,
    }
    shipped = fit.Packing(**common)
    both = fit.Packing(**common, nitric_flux=True, flux_memory=True)
    assert (both.i_gain, both.i_kn, both.i_memory) == (
        shipped.i_gain,
        shipped.size,
        shipped.size + 1,
    )
    for form in ("fit", "heating", "daily"):
        try:
            fit.CorpusModel({}, np.array([]), (), (), 0.0, None, True, flux_memory=form)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"flux_memory={form!r} without a daily series was accepted"
            )


def test_the_latitude_rows_are_the_shipped_form_plus_one_key_and_move_no_other_slot() -> (
    None
):
    fit, fields = harness.fit, harness.FIELDS
    assert fields["degree3"] == {**fields["default"], "degree": 3}
    assert fields["boundary_latitude"] == {
        **fields["default"],
        "boundary_latitude": True,
    }
    shipped_caps = fit.g.CAPS[fields["default"]["caps"]]
    flux_caps = fit.g.CAPS[fields["flux_latitude"]["caps"]]
    assert [
        i
        for i, (a, b) in enumerate(zip(shipped_caps, flux_caps, strict=True))
        if a != b
    ] == [1]
    assert (shipped_caps[1], flux_caps[1]) == (1, 2)
    assert fields["flux_boundary_latitude"] == {
        **fields["flux_latitude"],
        "boundary_latitude": True,
    }
    # The Swarm fold trains on no Swarm row already, so dropping the family leaves that fold the shipped one.
    assert fields["no_swarm"] == {**fields["default"], "drop_families": ("Swarm",)}
    train, _ = harness.masks(T, FAMILY, FOLD)
    assert train.size and not np.isin(FAMILY[train], ("Swarm",)).any()
    common = {
        "n_c": 7,
        "scaled": ("SA",),
        "free_sigma": True,
        "cooling": True,
        "free_gain": True,
        "free_knee": True,
        "composition": True,
        "delta": True,
        "nitric_flux": True,
        "flux_memory": True,
    }
    shipped = fit.Packing(**common)
    rival = fit.Packing(**common, boundary_latitude=True)
    slots = ("i_gain", "i_knee", "i_oxygen", "i_delta", "i_kn", "i_memory")
    assert [getattr(rival, s) for s in slots] == [getattr(shipped, s) for s in slots]
    assert rival.size == shipped.size + 3 and rival.i_latitude == shipped.size
    assert shipped.i_latitude == -1
    # The columns the boundary term reads: fully normalised Y10 = sqrt(3) sin(phi) and
    # Y20 = sqrt(5) (3 sin^2(phi) - 1) / 2, at the pole, the equator and 30 degrees.
    latitude = np.radians(np.array([90.0, 0.0, 30.0]))
    y = fit.g.basis(latitude, np.zeros(3), 2)
    assert np.allclose(y[:, 1], np.sqrt(3.0) * np.sin(latitude), rtol=0.0, atol=1e-15)
    expected = np.sqrt(5.0) * (3.0 * np.sin(latitude) ** 2 - 1.0) / 2.0
    assert np.allclose(y[:, 4], expected, rtol=0.0, atol=1e-15)
    try:
        fit.CorpusModel(
            {"k": 4}, np.array([]), (), (), 0.0, None, True, boundary_latitude=True
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "the boundary's latitude structure at degree 1 was accepted"
        )


def test_the_oxygen_factor_moves_ln_rho_by_the_oxygen_mass_fraction() -> None:
    g = harness.g
    # `derivations/sdtm_composition.mac`'s shipped boundary at T_inf 700 and 1000 K, 200 km.
    sigma, radius, base = 3.341439818644104e-5, 6_356_766.0, 120_000.0
    zeta = np.full(2, (200_000.0 - base) * (radius + base) / (radius + 200_000.0))
    t_inf = np.array([700.0, 1000.0])
    w = np.array([0.38866192176198305, 0.2908741220196561])
    d_ln = np.array([0.002326011527589191, 0.0012183443381514763])
    shipped, slope = g.profile(t_inf, sigma, zeta)
    assert np.allclose(slope, d_ln, rtol=1e-12, atol=0.0)
    same = g.profile(t_inf, sigma, zeta, np.zeros(2))
    assert np.array_equal(same[0], shipped) and np.array_equal(same[1], slope)
    c = np.log(1.040 / 0.487542453257362)
    moved, moved_slope = g.profile(t_inf, sigma, zeta, np.full(2, c))
    assert np.allclose(moved - shipped, np.log1p(w * np.expm1(c)), rtol=1e-12, atol=0.0)
    h = 1.0e-3
    central = (
        g.profile(t_inf + h, sigma, zeta, np.full(2, c))[0]
        - g.profile(t_inf - h, sigma, zeta, np.full(2, c))[0]
    ) / (2.0 * h)
    assert np.allclose(moved_slope, central, rtol=1e-8, atol=0.0)


def test_the_cap_sets_of_the_lowest_rungs_are_nested_in_the_shipped_one() -> None:
    g = harness.g
    k = (9 + 1) ** 2
    shipped, harmonics, bates = (
        g.harmonic_mask(g.CAPS[name], k).reshape(g.DRIVERS, k)
        for name in (harness.FORM["caps"], "harmonics", "bates")
    )
    storm = harness.fit.STORM_COLUMNS
    assert not harmonics[storm].any() and np.array_equal(
        np.delete(harmonics, storm, axis=0), np.delete(shipped, storm, axis=0)
    )
    assert (bates <= harmonics).all() and bates.sum() == 4 and bates[:4, 0].all()


def test_the_whole_history_flag_reaches_the_worker_with_or_without_a_field_file() -> None:
    # `docs/sdtm-selection-ledger.md` R6: the arms run every field's storm state over the whole feed,
    # the shipped field compiled in among them; without the flag the worker's arguments are as before.
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "default.field"
        path.write_text("sigma 3.3e-05\n")
        field = ("--field", str(path.resolve()))
        for field_file, before in ((None, ()), (path, field)):
            for whole, flag in ((False, ()), (True, ("--whole-history",))):
                args = argparse.Namespace(field_file=field_file, whole_history=whole)
                assert harness.worker_field(args) == before + flag, (field_file, whole)


def in_msis_tree(test) -> None:
    """Run `test(root)` with the harness pointed at a throwaway tree: sources, lock, drivers, corpus, OUT."""
    saved = harness.ROOT, harness.OUT, harness.g.DENSITY, harness.fit.CORPUS
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        for source in harness.MSIS_SOURCES:
            path = root / source
            if path.suffix:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("// evaluator\n")
            else:
                path.mkdir(parents=True)
                (path / "mod.rs").write_text("// module\n")
        (root / "Cargo.lock").write_text('[[package]]\nname = "libm"\nversion = "0.2.15"\n')
        (root / "density").mkdir()
        (root / "density" / "SW-All.csv").write_text("drivers\n")
        (root / "corpus").mkdir()
        (root / "corpus" / "manifest.json").write_text("{}\n")
        (root / "out" / "default").mkdir(parents=True)
        harness.ROOT, harness.OUT = root, root / "out"
        harness.g.DENSITY, harness.fit.CORPUS = root / "density", root / "corpus"
        try:
            test(root)
        finally:
            harness.ROOT, harness.OUT, harness.g.DENSITY, harness.fit.CORPUS = saved


def exits(call) -> str:
    try:
        call()
    except SystemExit as stop:
        return str(stop)
    raise AssertionError("not refused")


def test_the_msis_fingerprint_moves_with_each_thing_the_column_depends_on() -> None:
    def moves(root: pathlib.Path) -> None:
        first = harness.msis_fingerprint(None)
        assert harness.msis_fingerprint(None) == first
        for path, text in (
            (root / harness.MSIS_SOURCES[0] / "mod.rs", "// refuse a row\n"),
            (root / harness.MSIS_SOURCES[2], "// another evaluator\n"),
            (root / "Cargo.lock", '[[package]]\nname = "libm"\nversion = "0.2.16"\n'),
            (root / "density" / "SW-All.csv", "revised drivers\n"),
            (root / "corpus" / "manifest.json", '{"months": 1}\n'),
        ):
            before = path.read_text()
            path.write_text(text)
            assert harness.msis_fingerprint(None) != first, path
            path.write_text(before)
        assert harness.msis_fingerprint(None) == first

    in_msis_tree(moves)


def test_a_stale_or_unstamped_msis_cache_is_refused_and_a_fold_reads_the_cache() -> None:
    def stale(root: pathlib.Path) -> None:
        column = np.array([0.1, np.nan, -0.2, 0.3])
        cache, stamp = harness.msis_files(None)
        np.save(cache, column)
        assert "no fingerprint" in exits(lambda: harness.msis_column(None))
        harness.write_msis(None, column)
        assert np.array_equal(harness.msis_column(None), column, equal_nan=True)
        # The planted defect: NRLMSISE-00 changes after the cache was made.
        (root / harness.MSIS_SOURCES[0] / "mod.rs").write_text("// refuse a row\n")
        assert "another NRLMSISE-00" in exits(lambda: harness.msis_column(None))
        harness.write_msis(None, column)
        # A fold written before the rule carries its own, older column; the cache's is the one read.
        fold = root / "out" / "default" / "family-X.npz"
        np.savez(fold, test=np.array([2, 0]), residual=np.zeros(2), msis=np.array([9.0, 9.0]))
        assert np.array_equal(harness.load_fold(fold)["msis"], [-0.2, 0.1])
        np.savez(fold, test=np.array([4]), residual=np.zeros(1))
        assert "reach past" in exits(lambda: harness.load_fold(fold))

    in_msis_tree(stale)


def test_a_benchmark_score_with_another_msis_column_is_refused() -> None:
    bench_spec = importlib.util.spec_from_file_location(
        "benchmark_splits", HERE / "benchmark-splits.py"
    )
    assert bench_spec is not None and bench_spec.loader is not None
    bench = importlib.util.module_from_spec(bench_spec)
    bench_spec.loader.exec_module(bench)
    bench.harness = harness
    sys.modules["evaluate_sdtm"] = harness

    def scores(root: pathlib.Path) -> None:
        path = root / "out" / "default" / "storm-ai-orbit-means.npz"
        bench.check_msis(path, harness.msis_fingerprint(None), "storm-ai")
        assert "fingerprint" in exits(lambda: bench.check_msis(path, None, "storm-ai"))
        made = harness.msis_fingerprint(None)
        (root / harness.MSIS_SOURCES[1]).write_text("// a changed driver reader\n")
        assert "another NRLMSISE-00" in exits(lambda: bench.check_msis(path, made, "storm-ai"))

    in_msis_tree(scores)


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
