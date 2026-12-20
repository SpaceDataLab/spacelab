#!/usr/bin/env python3
"""R2 W3's family-robust scale for SDTM-1's 90 % interval, and the rule that decides it (ledger row R11).

`docs/verification.md` §10.70 fixes the rule, V1-V11, before this code; `tools/uncertainty-scores.py --rule r11`
runs it on R1's family folds. This module holds its mathematics and its decision, and reads no data:

* `predictive_scale`: per cell, `S_c = exp(mu_c + t_nu(gamma) omega sqrt(1 + 1/J_c))`, `mu_c` the mean of the
  seen families' log scales in the cell, `omega^2` their variance about it pooled over the cells on
  `nu = sum(J_c - 1)` degrees of freedom (V2; `derivations/interval_tolerance.mac` 3-5);
* `block_coverage`: a coverage and its 27-day block sandwich standard error (V4; items 6, 7);
* `bonferroni_z` and `consistent`: V5's joint test of the `K` gated sets;
* `decide`: V6-V8.

The quantiles come from scipy; `tools/test_interval_tolerance.py` pins them to PARI/GP's 60 digits
(`derivations/interval_tolerance.gp`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

LEVEL = 0.9
MIN_ROWS = 50
MIN_BLOCKS = 10
JOINT = 0.05
GAMMAS = (0.90, 0.95, 0.99)
CANDIDATES = tuple(
    f"tolerance_{base}_{round(100 * g)}"
    for base in ("cells", "continuous")
    for g in GAMMAS
)
REFERENCE = "bins6_q95"
SHIPPED = "bins6"
FROZEN_END = np.datetime64("2026-05-01T00:00:00")


class Refused(ValueError):
    """An input the rule cannot be read from: refused, never guessed around."""


def gamma_of(method: str) -> float:
    """The `gamma` a candidate's name carries, its suffix `100 gamma`."""
    return int(method.rsplit("_", 1)[1]) / 100.0


def refuse_blind(t: np.ndarray) -> None:
    """V1: no row of the blind months is read."""
    if t.size and t.max() >= FROZEN_END:
        raise Refused(
            f"a row of {t.max()} is at or after {FROZEN_END}: the blind months are never read"
        )


@dataclass(frozen=True)
class Scale:
    """V2's scale per cell, and what it was built from. A cell with fewer than two families is NaN."""

    factor: np.ndarray
    mu: np.ndarray
    j: np.ndarray
    omega: float
    nu: int
    t: float


def family_log_scales(
    values: np.ndarray, family: np.ndarray, cells: np.ndarray, n_cells: int
) -> list[dict[str, float]]:
    """Per cell, `1/2 ln mean(v^2)` of each family with at least `MIN_ROWS` rows there: the spread about zero."""
    out: list[dict[str, float]] = [{} for _ in range(n_cells)]
    for fam in np.unique(family):
        mine = family == fam
        for c in range(n_cells):
            v = values[mine & (cells == c)]
            if v.size >= MIN_ROWS:
                out[c][str(fam)] = 0.5 * math.log(float(np.mean(v * v)))
    return out


def predictive_scale(logs: list[dict[str, float]], gamma: float) -> Scale:
    """`S_c = exp(mu_c + t_nu(gamma) omega sqrt(1 + 1/J_c))` from each cell's family log scales."""
    if not 0.5 < gamma < 1.0:
        raise Refused(f"gamma {gamma} is not in (0.5, 1)")
    j = np.array([len(cell) for cell in logs])
    mu = np.array(
        [np.mean(list(cell.values())) if len(cell) >= 2 else math.nan for cell in logs]
    )
    nu = int(sum(n - 1 for n in j if n >= 2))
    if nu < 1:
        raise Refused("no cell holds two families: the spread has no degree of freedom")
    ss = sum(
        sum((v - mu[c]) ** 2 for v in cell.values())
        for c, cell in enumerate(logs)
        if len(cell) >= 2
    )
    omega = math.sqrt(ss / nu)
    t = float(stats.t.ppf(gamma, nu))
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.exp(mu + t * omega * np.sqrt(1.0 + 1.0 / j))
    factor[j < 2] = math.nan
    return Scale(factor, mu, j, omega, nu, t)


@dataclass(frozen=True)
class Coverage:
    p: float
    se: float | None
    blocks: int
    n: int


def block_coverage(covered: np.ndarray, blocks: np.ndarray) -> Coverage:
    """V4: the share covered, and `se^2 = (B/(B - 1)) sum_b (S_b - p n_b)^2/n^2`; no `se` below `MIN_BLOCKS`."""
    n = covered.size
    if n == 0:
        raise Refused("a coverage of no rows")
    ids = np.unique(blocks, return_inverse=True)[1]
    b = int(ids.max()) + 1
    s = np.bincount(ids, weights=covered.astype(float), minlength=b)
    m = np.bincount(ids, minlength=b).astype(float)
    p = float(s.sum() / n)
    if b < MIN_BLOCKS:
        return Coverage(p, None, b, n)
    se = math.sqrt(b / (b - 1) * float(np.sum((s - p * m) ** 2)) / n**2)
    return Coverage(p, se, b, n)


def bonferroni_z(k: int) -> float:
    """V5: `Phi^-1(1 - 0.025/K)`, each of `K` sets tested on one side at a joint 95 %."""
    if k < 1:
        raise Refused("no gated set")
    return float(stats.norm.ppf(1.0 - JOINT / 2.0 / k))


def consistent(c: Coverage, z: float) -> bool:
    """V5: `p >= 0.90`, or `B >= 10` and `p + z se >= 0.90`."""
    if c.p >= LEVEL:
        return True
    return c.se is not None and c.p + z * c.se >= LEVEL


@dataclass(frozen=True)
class Decision:
    void: bool
    admitted: tuple[str, ...]
    selected: str | None
    reference_meets: bool


def decide(
    meets: dict[str, bool],
    price_upper: dict[str, float],
    log_score: dict[str, float],
) -> Decision:
    """V6-V8: the guard, admission (the target and the price), and the lowest mean log score among the admitted."""
    missing = {SHIPPED, REFERENCE, *CANDIDATES} - set(meets)
    if (
        missing
        or set(CANDIDATES) - set(price_upper)
        or set(CANDIDATES) - set(log_score)
    ):
        raise Refused(f"the rule needs every form's numbers; missing {sorted(missing)}")
    void = meets[SHIPPED]
    admitted = (
        ()
        if void
        else tuple(c for c in CANDIDATES if meets[c] and price_upper[c] < 0.0)
    )
    selected = min(admitted, key=lambda c: (log_score[c], c)) if admitted else None
    return Decision(void, admitted, selected, meets[REFERENCE])
