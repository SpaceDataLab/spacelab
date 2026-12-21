#!/usr/bin/env python3
"""The campaign's arithmetic against its derivations.

    python3 tools/test_lifetime_campaign.py

Pins each value to what PARI/GP printed from `derivations/tle_kozai_recovery.gp` and
`derivations/split_conformal_coverage.gp`, and checks the parsers on hand-made lines. Standard library
only, like the campaign.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib.util
import io
import math
import sys
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "lifetime_campaign", Path(__file__).with_name("lifetime-campaign.py")
)
assert spec is not None and spec.loader is not None
campaign = importlib.util.module_from_spec(spec)
sys.modules["lifetime_campaign"] = campaign
spec.loader.exec_module(campaign)


GP_A = 6795375.473460956


def test_recovery_matches_the_second_engine() -> None:
    got = campaign.mean_motion_to_semi_major_axis(15.5, 0.001, math.radians(51.6))
    assert abs(got - GP_A) < 1e-7, got


def test_bands_match_the_second_engine() -> None:
    for n, m, lo, hi in (
        (20, 9, 6, 9),
        (30, 19, 14, 19),
        (50, 29, 22, 29),
        (100, 49, 40, 48),
        (100, 99, 82, 95),
    ):
        assert campaign.beta_binomial_band(m, n, 0.1) == (lo, hi), (n, m)


def test_tle_epochs_and_decay_dates() -> None:
    utc = dt.UTC
    assert (
        campaign.tle_epoch("90001.50000000")
        == dt.datetime(1990, 1, 1, 12, tzinfo=utc).timestamp()
    )
    assert (
        campaign.tle_epoch("05032.00000000")
        == dt.datetime(2005, 2, 1, tzinfo=utc).timestamp()
    )
    assert (
        campaign.decay_time("1994 Mar  7")
        == dt.datetime(1994, 3, 7, 12, tzinfo=utc).timestamp()
    )
    assert (
        campaign.decay_time("1994 Mar  7 0559?")
        == dt.datetime(1994, 3, 7, 5, 59, tzinfo=utc).timestamp()
    )
    assert campaign.decay_time("-") is None
    assert campaign.decay_time("1994 Mar") is None


def test_element_lines_parse_and_a_bad_line_is_skipped() -> None:
    text = (
        "1 00028U 60002 1  60092.49305556 0.00000000 +00000-0 +00000-0 0    17\n"
        "2 00028  48.3000 256.6100 0473631 241.3700 180.4578 15.50819974     4\n"
        "3 00028     1 UNK       SGP4 TEME UTC  Earth                          misc/bbels\n"
        "1 00028U 60002 1  60093.49305556 0.00000000 +00000-0 +00000-0 0    17\n"
        "2 00028  48.3000 256.6100 04x3631 241.3700 180.4578 15.50819974     4\n"
    )
    sets = campaign.read_elements(text)
    assert len(sets) == 1
    epoch, state = sets[0]
    assert epoch == campaign.tle_epoch("60092.49305556")
    assert abs(state[1] - 0.0473631) < 1e-12
    assert abs(state[2] - math.radians(48.3)) < 1e-12


def test_quantile_is_nearest_rank_and_censored_sorts_last() -> None:
    values = [1.0, 2.0, 3.0, 4.0, math.inf]
    assert campaign.quantile(values, 0.5) == 3.0
    assert campaign.quantile(values, 0.05) == 1.0
    assert campaign.quantile(values, 0.95) == math.inf


def test_needed_cd_is_exact_on_a_power_law_and_refuses_outside_the_grid() -> None:
    # Log-linear interpolation is exact where the lifetime is a power of C_d, as it is in a static atmosphere.
    lifetimes = {cd: 100.0 / cd**1.3 for cd in campaign.SPHERE_CD}
    for cd in (1.35, 2.2, 3.05):
        found = campaign.needed_cd(lifetimes, 100.0 / cd**1.3)
        assert found is not None and math.isclose(found, cd, rel_tol=1e-12), (cd, found)
    assert campaign.needed_cd(lifetimes, 100.0) is None
    assert campaign.needed_cd(lifetimes, 1.0) is None
    survivor = {**lifetimes, 1.2: math.inf}
    assert campaign.needed_cd(survivor, 100.0 / 1.4**1.3) is None


def test_the_clustered_difference_draws_whole_launches() -> None:
    # Launch A's two leads both gain 0.2, launch B's one lead loses 0.1. Every draw takes whole launches, so a
    # mean difference can only be a mix of A's +0.2 (weight two) and B's -0.1: never outside [-0.1, +0.2].
    groups = {"A": [(0.5, 0.3), (0.6, 0.4)], "B": [(0.2, 0.3)]}
    text = campaign.clustered(groups, lambda v: sum(v) / len(v))
    point, low, high = (float(x) for x in text.replace("[", "").replace("]", "").replace(",", "").split())
    assert math.isclose(point, (1.3 / 3) - (1.0 / 3), abs_tol=5e-4), text
    assert -0.1 - 1e-9 <= low <= point <= high <= 0.2 + 1e-9, text
    # One launch alone: every draw is that launch, so the interval has no width.
    assert campaign.clustered({"A": groups["A"]}, max) == "+0.200 [+0.200, +0.200]"


def test_the_height_contrast_reads_the_two_bands() -> None:
    rows = {
        (7, "A"): {"signed": 0.10, "perigee_km": 220.0},
        (30, "B"): {"signed": 0.06, "perigee_km": 250.0},
        (90, "C"): {"signed": -0.05, "perigee_km": 350.0},
        (365, "D"): {"signed": -0.07, "perigee_km": 399.0},
        (365, "E"): {"signed": 9.0, "perigee_km": 280.0},
    }
    point = campaign.height_contrast(rows).split()[0]
    assert point == "+0.140", point
    assert campaign.height_contrast({k: v for k, v in rows.items() if k[1] in "AB"}).startswith("no starts")


def test_the_diagnosis_reads_the_shipped_flux_envelope() -> None:
    text = (Path(__file__).parent.parent / "crates/spacelab-propagation/src/sdtm/coefficients.rs").read_text()
    assert f"f107a: {campaign.ENVELOPE_F107A_LOW}..={campaign.ENVELOPE_F107A_HIGH}," in text



def test_w2_names_r1_by_its_form_for_the_rule() -> None:
    # `batch-rule.py decide --lifetimes` refuses a row against a form outside the batch, and "R1" is none.
    header = "model\tlead\tlaunch\tln_observed\tsigned_observed\tln_persistence\tperigee_km\n"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, model, ln in (("r1", "sdtm", 0.2), ("c", "sdtm", 0.1), ("m", "msis", 0.3)):
            (root / name).write_text(
                header + "".join(f"{model}\t7\t{launch}\t{ln}\t{ln}\t0.5\t250\n" for launch in "AB")
            )
        args = argparse.Namespace(
            part="new", baseline=root / "r1", candidate=[f"c={root / 'c'}"], msis=root / "m", nests=[],
            rule_out=root / "out",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            assert campaign.w2(args) == 0
        rows = [line.split("\t") for line in (root / "out").read_text().splitlines()[1:]]
    assert [r[:3] for r in rows] == [["c", campaign.R1_FORM, "median"], ["c", campaign.R1_FORM, "mean"]], rows


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
