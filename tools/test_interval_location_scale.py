#!/usr/bin/env python3
"""`interval-location-scale.py` against PARI/GP's values, closed forms and planted defects (rule 16).

The pinned values are `derivations/interval_location_scale.gp`'s at 60 digits: the threshold's coverage, the
chi-square quantiles of L4's interval and Student's quantiles of L6's form. The planted defects: satellite
offsets on a common spread read as location-led; one satellite's wider spread with no offsets reads as
scale-led; offsets whose interval straddles 1/4 read as undecided and resolve to scale-led, which a decision
on the point estimate would not; a blind row stops the tool.

    uv run --project tools --locked python -I tools/test_interval_location_scale.py
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "interval_location_scale", HERE / "interval-location-scale.py"
)
assert spec is not None and spec.loader is not None
tool = importlib.util.module_from_spec(spec)
sys.modules["interval_location_scale"] = tool
spec.loader.exec_module(tool)

Q = 1.6448536269514727
# derivations/interval_location_scale.gp, 60 digits.
THRESHOLD_COVERAGE = 0.826663586565499030521781726718
CHI2 = {
    4: (0.4844185570879298058040805, 11.14328678187779719445457),
    5: (0.8312116134866624177998475, 12.83250199403002822170886),
    6: (1.237344245791202573139635, 14.44937533544792163009764),
    7: (1.689869180677354580598048, 16.01276427462932423335252),
}
STUDENT_95 = {
    3: 2.353363434801823877671224,
    4: 2.131846786326650318346867,
    5: 2.015048373333024237840722,
    6.5: 1.916735891524927090104030,
    10: 1.812461122811676413625524,
    30: 1.697260886593957848609253,
    1000: 1.646378817285464715593215,
}
OFFSETS = np.array([-1.5, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 1.5])


def corpus(offsets, spread, rows=4000, blocks=40, seed=1):
    """Eight satellites, `rows` each in `blocks` blocks, `z = offset + spread e`."""
    rng = np.random.default_rng(seed)
    z, unit, block = [], [], []
    for i, s in enumerate(tool.SATELLITES):
        z.append(offsets[i] + spread[i] * rng.standard_normal(rows))
        unit.append(np.full(rows, s))
        block.append(np.repeat(np.arange(blocks), rows // blocks) + 1000 * i)
    return np.concatenate(z), np.concatenate(unit), np.concatenate(block)


def test_the_coverage_map_against_pari() -> None:
    assert abs(tool.coverage(0.0, 1.0, Q) - 0.9) < 1e-15
    assert abs(tool.coverage(Q / 2, math.sqrt(3) / 2, Q) - THRESHOLD_COVERAGE) < 1e-15
    assert abs(tool.coverage(0.68, 1.0, Q) - tool.coverage(-0.68, 1.0, Q)) < 1e-15
    for m, k, want in ((0.0, 1.22, 0.822), (0.68, 1.0, 0.822), (0.0, 0.57, 0.996)):
        assert abs(tool.coverage(m, k, Q) - want) < 1e-3


def test_scipys_quantiles_against_pari() -> None:
    for df, (low, high) in CHI2.items():
        got = stats.chi2.ppf([0.025, 0.975], df)
        assert abs(got[0] / low - 1) < 1e-12 and abs(got[1] / high - 1) < 1e-12, df
    for nu, want in STUDENT_95.items():
        assert abs(stats.t.ppf(0.95, nu) / want - 1) < 1e-12, nu


def test_the_mean_variance_by_hand() -> None:
    z = np.array([1.0, 3.0, 2.0, 6.0])
    block = np.array([0, 0, 1, 1])
    # mean 3; block sums 4 and 8 against 2 * 3: (4 - 6)^2 + (8 - 6)^2 = 8; 2/1 * 8/16 = 1.
    assert tool.mean_variance(z, block) == 1.0
    try:
        tool.mean_variance(z, np.zeros(4))
    except ValueError:
        pass
    else:
        raise AssertionError("one block was accepted")


def test_planted_offsets_read_location_led() -> None:
    z, unit, block = corpus(0.9 * OFFSETS, np.full(8, 0.6))
    s = tool.share(z, unit, block)
    assert s.j == 8 and abs(s.sigma_w2 - 0.36) < 0.01
    assert abs(s.s_b2 - np.var(0.9 * OFFSETS, ddof=1)) < 0.01
    assert tool.decide(s.rho(s.tau2_lo), s.rho(s.tau2_hi)) == (
        "location-led",
        "location",
    )


def test_a_planted_scale_reads_scale_led() -> None:
    spread = np.ones(8)
    spread[3] = 1.4
    z, unit, block = corpus(np.zeros(8), spread)
    s = tool.share(z, unit, block)
    assert s.rho(s.tau2_hi) < 0.01
    assert tool.decide(s.rho(s.tau2_lo), s.rho(s.tau2_hi))[0] == "scale-led"
    wide = unit == tool.SATELLITES[3]
    assert abs(z[wide].std(ddof=1) - 1.4) < 0.05 and abs(z[wide].mean()) < 0.05


def test_a_straddling_interval_is_undecided_and_not_the_point() -> None:
    z, unit, block = corpus(0.35 * OFFSETS, np.full(8, 0.6))
    s = tool.share(z, unit, block)
    lo, point, hi = s.rho(s.tau2_lo), s.rho(s.tau2), s.rho(s.tau2_hi)
    assert lo < tool.THRESHOLD < hi and point > tool.THRESHOLD
    assert tool.decide(lo, hi) == ("undecided, resolved to scale-led", "scale")


def test_the_block_noise_is_taken_out() -> None:
    """With no offsets but a level shared by each block, each satellite's mean carries the block noise,
    variance 1/40 + 0.09/400 here; `mean v` measures it, and the method-of-moments tau^2 removes it."""
    rng = np.random.default_rng(7)
    z, unit, block = corpus(np.zeros(8), np.full(8, 0.3), rows=400, blocks=40)
    z = z + rng.standard_normal(int(block.max()) + 1)[block]
    s = tool.share(z, unit, block)
    assert abs(s.v_bar / (1 / 40 + 0.09 / 400) - 1) < 0.2, s.v_bar
    assert s.tau2 == max(0.0, s.s_b2 - s.v_bar)


def test_the_location_form_covers_a_new_satellite() -> None:
    rng = np.random.default_rng(20261212)
    hits, total = 0, 0
    for _ in range(300):
        u = 0.7 * rng.standard_normal(9)
        z, unit, block = corpus(u[:8], np.full(8, 0.7), rows=200, blocks=10, seed=rng)
        form = tool.location_form(z, unit, block)
        assert form.j == 8 and form.nu >= 6
        new = u[8] + 0.7 * rng.standard_normal(200)
        hits += int(
            np.sum(np.abs(new - form.mu) <= form.quantile * math.sqrt(form.variance))
        )
        total += new.size
    assert 0.88 < hits / total < 0.95, hits / total


def test_the_location_form_falls_to_the_normal_without_levels() -> None:
    z, unit, block = corpus(np.zeros(8), np.ones(8), rows=20000, blocks=200)
    form = tool.location_form(z, unit, block)
    assert form.nu > 1e4 and abs(form.quantile - Q) < 1e-3


def test_too_few_units_refuse() -> None:
    z, unit, block = corpus(np.zeros(8), np.ones(8))
    keep = np.isin(unit, ("CH", "GA"))
    try:
        tool.share(z[keep], unit[keep], block[keep])
    except ValueError:
        return
    raise AssertionError("two satellites were accepted")


def test_a_blind_row_stops_the_tool() -> None:
    tool.assert_frozen(np.array(["2026-04-30T23:59:00"], dtype="datetime64[s]"))
    try:
        tool.assert_frozen(np.array(["2026-05-01T00:00:00"], dtype="datetime64[s]"))
    except SystemExit:
        return
    raise AssertionError("a blind row was read")


def main() -> int:
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok {name}")
    print(f"{len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
