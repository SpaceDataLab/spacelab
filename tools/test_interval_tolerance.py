#!/usr/bin/env python3
"""Rule 16 for `tools/interval-tolerance.py`, R2 W3's family-robust scale and its rule (ledger row R11).

    uv run --project tools --locked python -I tools/test_interval_tolerance.py

The quantiles the tool takes from scipy are pinned to PARI/GP's 60 digits (`derivations/interval_tolerance.gp`),
and its scale at the .gp's exact sample input to the value PARI/GP rounds to binary64. The predictive bound
covers a new family's scale about `gamma` of the time over simulated corpora, and two planted bounds do not:
the widest family seen, and the bound without the `1 + 1/J` term. The block sandwich is unbiased on an
enumerated binomial. The decision follows V5-V8 on planted numbers, and a row of 2026-05-01 stops the tool.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

spec = importlib.util.spec_from_file_location(
    "interval_tolerance", Path(__file__).with_name("interval-tolerance.py")
)
assert spec is not None and spec.loader is not None
tol = importlib.util.module_from_spec(spec)
sys.modules["interval_tolerance"] = tol
spec.loader.exec_module(tol)

# derivations/interval_tolerance.gp, 60 digits, printed to 25.
T_PARI = {
    (16, 0.90): 1.336757167327314719877153,
    (18, 0.90): 1.330390943569909054918564,
    (22, 0.90): 1.321236741613361616630342,
    (16, 0.95): 1.745883676276249927718066,
    (18, 0.95): 1.734063606617538753637483,
    (22, 0.95): 1.717144374380242804892798,
    (16, 0.99): 2.583487185275991281967411,
    (18, 0.99): 2.552379630182251481330619,
    (22, 0.99): 2.508324552899080168782758,
}
Z_PARI = {1: 1.959963984540054, 31: 3.153563159121525433390211}
SAMPLE = [[-3 / 10, 1 / 20, 1 / 5], [-1 / 10, 1 / 5, 1 / 4, -1 / 5], [3 / 100, -1 / 50]]
SAMPLE_OMEGA = 0.2159443086641656421972661
SAMPLE_T = 1.943180280515303206605725
SAMPLE_F64 = (1.5965855183306612, 1.6597184737035251, 1.6802219168577630)


def quantiles() -> None:
    for (nu, g), value in T_PARI.items():
        got = float(stats.t.ppf(g, nu))
        assert abs(got - value) < 1e-12 * value, (nu, g, got, value)
    for k, value in Z_PARI.items():
        assert abs(tol.bonferroni_z(k) - value) < 1e-12 * value, (k, value)


def sample_scale() -> None:
    logs = [{f"F{i}": v for i, v in enumerate(cell)} for cell in SAMPLE]
    s = tol.predictive_scale(logs, 0.95)
    assert s.nu == 6 and list(s.j) == [3, 4, 2], (s.nu, s.j)
    assert abs(s.omega - SAMPLE_OMEGA) < 4e-16 and abs(s.t - SAMPLE_T) < 1e-12, s
    for got, exact in zip(s.factor, SAMPLE_F64, strict=True):
        assert abs(got - exact) < 1e-12 * exact, (got, exact)
    # A cell with one family gets no scale and adds no degree of freedom.
    s1 = tol.predictive_scale(logs + [{"F0": 0.3}], 0.95)
    assert s1.nu == 6 and math.isnan(s1.factor[3]) and s1.factor[0] == s.factor[0]
    for bad in ([{"F0": 0.1}], [{}, {}]):
        try:
            tol.predictive_scale(bad, 0.95)
        except tol.Refused:
            pass
        else:
            raise AssertionError("a spread with no degree of freedom was formed")


def simulated_calibration(seed: int = 20261221) -> None:
    """Corpora of 6 cells: 4 seen families and one new one, log scales mu_c + N(0, omega^2) with the
    spread estimated from noisy family scales. The bound holds the new family about gamma of the time;
    the widest seen family and the bound without `1 + 1/J` hold it clearly less often at gamma = 0.95."""
    rng = np.random.default_rng(seed)
    n_cells, j, omega, corpora = 6, 4, 0.2, 4000
    hits = {g: 0 for g in tol.GAMMAS}
    widest = no_j = 0
    for _ in range(corpora):
        mu = rng.normal(0.0, 0.5, n_cells)
        levels = mu[:, None] + rng.normal(0.0, omega, (n_cells, j + 1))
        logs = [{f"F{i}": levels[c, i] for i in range(j)} for c in range(n_cells)]
        new = levels[:, j]
        for g in tol.GAMMAS:
            s = tol.predictive_scale(logs, g)
            hits[g] += int(np.sum(np.log(s.factor) >= new))
        s = tol.predictive_scale(logs, 0.95)
        widest += int(np.sum(levels[:, :j].max(axis=1) >= new))
        no_j += int(np.sum(s.mu + s.t * s.omega >= new))
    total = corpora * n_cells
    for g, h in hits.items():
        assert abs(h / total - g) < 0.01, (g, h / total)
    assert widest / total < 0.82 and no_j / total < 0.935, (
        widest / total,
        no_j / total,
    )
    print(
        "predictive bound holds a new family "
        + ", ".join(f"{h / total:.4f} at gamma {g}" for g, h in hits.items())
        + f"; planted: the widest seen {widest / total:.4f}, without 1 + 1/J {no_j / total:.4f}"
    )


def sandwich() -> None:
    """The block sandwich, by enumeration of equal blocks of binomial(m, 0.9) covered counts."""
    for b, m in ((3, 2), (3, 4), (5, 2)):
        p0, expected, total = 0.9, 0.0, 0.0
        for counts in itertools.product(range(m + 1), repeat=b):
            w = math.prod(math.comb(m, x) * p0**x * (1 - p0) ** (m - x) for x in counts)
            covered = np.concatenate([[1] * x + [0] * (m - x) for x in counts]).astype(
                bool
            )
            blocks = np.repeat(np.arange(b), m)
            # Below MIN_BLOCKS the tool forms no interval; the formula is the same one.
            s = np.array(counts, dtype=float)
            p = s.sum() / (b * m)
            expected += w * b / (b - 1) * np.sum((s - p * m) ** 2) / (b * m) ** 2
            total += w
            assert tol.block_coverage(covered, blocks).se is None
        assert abs(total - 1.0) < 1e-12
        assert abs(expected - m * p0 * (1 - p0) / (b * m**2)) < 1e-14, (b, m, expected)
    # By hand: 10 blocks of 3 rows, one row uncovered in each of the first four.
    covered = np.ones(30, dtype=bool)
    covered[[0, 3, 6, 9]] = False
    blocks = np.repeat(np.arange(10), 3)
    cov = tol.block_coverage(covered, blocks)
    p = 26 / 30
    hand = math.sqrt(10 / 9 * (4 * (2 - 3 * p) ** 2 + 6 * (3 - 3 * p) ** 2) / 30**2)
    assert cov.blocks == 10 and abs(cov.p - p) < 1e-15 and abs(cov.se - hand) < 1e-15, (
        cov
    )


def rule() -> None:
    z = tol.bonferroni_z(31)
    tight = tol.Coverage(0.85, 0.005, 40, 4000)
    near = tol.Coverage(0.89, 0.01, 40, 4000)
    few = tol.Coverage(0.899, None, 9, 300)
    assert not tol.consistent(tight, z) and tol.consistent(near, z)
    assert not tol.consistent(few, z) and tol.consistent(
        tol.Coverage(0.9, None, 3, 60), z
    )
    forms = (tol.SHIPPED, tol.REFERENCE, *tol.CANDIDATES)
    meets = dict.fromkeys(forms, False)
    price = dict.fromkeys(tol.CANDIDATES, -0.01)
    score = {c: 0.1 + i / 100 for i, c in enumerate(tol.CANDIDATES)}
    d = tol.decide(meets, price, score)
    assert not d.void and d.admitted == () and d.selected is None
    # Two meet the target; the cheaper one fails the price; the other is selected.
    meets |= {"tolerance_cells_95": True, "tolerance_continuous_95": True}
    price["tolerance_cells_95"] = 0.0
    d = tol.decide(meets, price, score)
    assert (
        d.admitted == ("tolerance_continuous_95",)
        and d.selected == "tolerance_continuous_95"
    )
    price["tolerance_cells_95"] = -0.001
    d = tol.decide(meets, price, score)
    assert d.selected == "tolerance_cells_95", d
    # The guard: the shipped table meeting the target voids the rule.
    d = tol.decide(meets | {tol.SHIPPED: True}, price, score)
    assert d.void and d.selected is None and d.admitted == ()
    try:
        tol.decide({tol.SHIPPED: False}, price, score)
    except tol.Refused:
        pass
    else:
        raise AssertionError("a decision without every form was made")
    assert tol.gamma_of("tolerance_continuous_99") == 0.99
    tol.refuse_blind(np.array(["2026-04-30T23:59"], dtype="datetime64[m]"))
    try:
        tol.refuse_blind(np.array(["2026-05-01T00:00"], dtype="datetime64[m]"))
    except tol.Refused:
        pass
    else:
        raise AssertionError("a row of the blind months was read")


def main() -> int:
    quantiles()
    sample_scale()
    simulated_calibration()
    sandwich()
    rule()
    print(
        "tools/interval-tolerance.py: quantiles at PARI/GP's digits, the sample scale to 1e-12, the bound "
        "calibrated and two planted bounds short, the sandwich unbiased, V5-V8 on planted numbers"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
