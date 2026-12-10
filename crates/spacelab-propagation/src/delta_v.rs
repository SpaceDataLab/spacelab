//! The Δv budget of a mission (plan 18 Ф31.L): injection correction, plane spreading by
//! differential `J₂` precession, phasing, drag make-up, a collision-avoidance allowance and
//! de-orbit, summed by a stated rule with margins.
//!
//! **What every item assumes.** Impulsive burns; circular orbits, and the transfer and phasing
//! ellipses between them; a point mass `µ`, and for the node rate the first-order secular `J₂`
//! term only, `Ω̇ = −³⁄₂ n J₂ (R/a)² cos i`. No launch-vehicle performance enters. SI units: m, s,
//! m/s, radians. `docs/limitations.md#lim-delta-v-budget` states the limits for a report.
//!
//! **The items.**
//!
//! * [`hohmann`]: the two burns between circles `r₁` and `r₂`, each vis-viva on the transfer
//!   ellipse, evaluated as `v_c(r₁)·|r₂ − r₁| / ((r₁ + r₂)(√(2r₂/(r₁ + r₂)) + 1))` and its mirror,
//!   which have no cancellation as `r₂ → r₁`.
//! * Injection correction: [`semi_major_axis_correction`] is the exact Hohmann pair from `a` to
//!   `a + δa`. Gauss's tangential `δa = 2Δv/n` gives `n|δa|/2`, its limit; the exact cost is
//!   `n|δa|/2 ∓ (3/8)n δa²/a` raising and lowering, so the Gauss form is not an upper bound when
//!   lowering. [`inclination_correction`] is the chord `2v sin(|δi|/2)` of a plane change at the
//!   node, `v|δi|` in Gauss's limit and never more than it.
//! * Plane spreading ([`plane_spread_by_time`], [`plane_spread_by_drift_orbit`]): satellites
//!   injected together at `a₀` reach a node difference `ΔΩ` when one of them drifts at `a_d` for
//!   a time `T` with `(Ω̇(a_d) − Ω̇(a₀))·T = ΔΩ`. With `y = ΔΩ/(T·Ω̇(a₀))` the drift orbit is
//!   `a_d = a₀(1 + y)^(−2/7)`, and the cost is the Hohmann pair there and back. The trade-off is
//!   the curve `Δv(T)`: `T·Δv → 2n₀a₀|ΔΩ|/(7|Ω̇(a₀)|)` as `T → ∞`, so halving the time doubles the
//!   Δv while the drift is small. A positive `ΔΩ` needs a higher orbit when the orbit is prograde.
//!   The node drift during the two transfers (half a period each) is left out; the S1 test in
//!   `tests/delta_v.rs` measures what it and the short-period terms add.
//! * [`phasing`]: a phase change `θ` (radians of argument of latitude, positive ahead) by `k`
//!   revolutions of a tangent ellipse of period `T_ph = T₀(1 − θ/(2πk))`, `a_ph = a₀(1 −
//!   θ/(2πk))^(2/3)`, entered and left at `a₀`. The phase gained is exactly `t·(n_ph − n₀)`, the
//!   time on the phasing orbit times the mean-motion difference — the gate "phasing time against
//!   Δa" — and `θ/(t·Δa) → −3n₀/(2a₀)` as `Δa → 0`. The burn is the first Hohmann burn to the
//!   ellipse's other apsis (the Hohmann limit), and `Δv·t → (2/3)a₀|θ|` as `k → ∞`.
//! * [`drag_makeup`]: holding `a` against the decay rate
//!   [`crate::lifetime::circular_decay_rate`] costs `|ȧ|·v/(2a) = ½ρBv²` per second — the drag
//!   acceleration itself. Through a co-rotating atmosphere the true rate is smaller, so the item
//!   errs high; pass the upper end of the density's interval for a budget.
//! * [`avoidance_allowance`]: a count per year times a Δv per manoeuvre, both the caller's. It is
//!   an **allowance**, not physics: nothing here predicts how many conjunctions a mission meets.
//! * [`deorbit`]: one retrograde burn at `a₀` that puts the perigee at `r_p`, the first Hohmann
//!   burn down to `r_p`.
//! * Low thrust: Edelbaum's spiral is `spacelab_astro::lowthrust::edelbaum_delta_v` (this crate
//!   does not depend on that one); its result enters a budget through
//!   [`DeltaV::from_metres_per_second`], which names the unit.
//!
//! **The sum rule.** [`DeltaVBudget`] adds magnitudes: `total = Σ (1 + m_k)·|Δv_k|`, each item
//! with its own relative margin `m_k ≥ 0`. A magnitude sum bounds the magnitude of any vector sum
//! of the same burns (the triangle inequality), so combining burns can only lower the real cost. A
//! [`DeltaV`] is a non-negative magnitude in m/s and carries no frame — an
//! [`crate::maneuver::ImpulsiveManeuver`] enters through its norm, which no rotation between the
//! inertial and RTN frames changes — and a per-time item is a [`DeltaVRate`], which becomes a
//! `DeltaV` only over a stated duration. So a rate cannot be added as a Δv, nor a Δv in km/s
//! without naming the unit. Every sum and product of the total is rounded upward, each to the
//! smallest double at or above its exact value (rule 13), so the total is at or above the exact
//! sum of the items as stored and [`DeltaVBudget::fits`] errs on the refusing side. The items themselves are evaluated under `libm`, not outward-rounded; the tests
//! hold them within a few ulps of the exact values.
//!
//! **Gate.** `derivations/delta_v_budget.mac` (38 identities) derives every closed form and the
//! forms the code evaluates, with the limits above; `derivations/delta_v_budget.gp` evaluates each
//! item at 60 digits by routes that share none of them (vis-viva from the angular momentum, the
//! drift and phasing orbits by root finding, the chord from rotated vectors) and writes the rows
//! `tests/delta_v.rs` holds the code to (G2, G3); `tests/delta_v.rs` also flies each impulsive item
//! through the tree's integrator (S1).
//!
//! # Example
//!
//! ```
//! use spacelab_propagation::delta_v::{DeltaV, DeltaVBudget, DeltaVRate, JULIAN_YEAR, deorbit, hohmann};
//!
//! let mu = 3.986_004_418e14;
//! let raise = hohmann(6_878_137.0, 6_928_137.0, mu)?;
//! let mut budget = DeltaVBudget::new();
//! budget.add(raise.total(), 0.05)?;
//! budget.add_rate(DeltaVRate::from_metres_per_second_per_year(2.0)?, 5.0 * JULIAN_YEAR, 0.5)?;
//! budget.add(deorbit(6_928_137.0, 6_378_137.0 + 50_000.0, mu)?, 0.05)?;
//! assert!(budget.total().metres_per_second() > raise.total().metres_per_second());
//! assert!(!budget.fits(DeltaV::from_metres_per_second(100.0)?));
//! # Ok::<(), spacelab_propagation::delta_v::DeltaVError>(())
//! ```

use core::f64::consts::{PI, TAU};

use libm::{exp, expm1, log1p, sin, sqrt};

use crate::launch::J2Field;
use crate::lifetime::{LifetimeError, circular_decay_rate};
use crate::maneuver::ImpulsiveManeuver;

/// The Julian year, s: the unit of [`DeltaVRate::from_metres_per_second_per_year`].
pub const JULIAN_YEAR: f64 = 365.25 * 86_400.0;

/// Why a budget item was not computed: every variant names the argument outside the domain.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum DeltaVError {
    /// A radius or semi-major axis is not positive and finite.
    Radius,
    /// `µ` is not positive and finite.
    Mu,
    /// A Δv, a rate or their sum is not finite and non-negative.
    Value,
    /// A margin is not finite and non-negative.
    Margin,
    /// A duration or time is not positive and finite.
    Time,
    /// A count is not finite and non-negative.
    Count,
    /// `|δi|` is not finite or exceeds `π`.
    PlaneChange,
    /// The inclination is not in `[0, π]`.
    Inclination,
    /// The `J₂` field is not finite with a positive `µ` and radius.
    Field,
    /// The node difference is not finite.
    NodeChange,
    /// The node does not precess at `a₀` (a polar orbit or `J₂ = 0`): no drift orbit opens a node
    /// difference.
    NoPrecession,
    /// No circular orbit opens the node difference in the time given, or the drift orbit given
    /// opens it backwards or not at all.
    NoDriftOrbit,
    /// The drift orbit, or the phasing orbit's other apsis, is below the floor radius, m.
    BelowFloor(f64),
    /// The floor radius is not positive and at most `a₀`.
    Floor,
    /// The phase is not finite, or is a whole number of revolutions' worth or more ahead.
    Phase,
    /// The phasing takes no revolutions.
    Revolutions,
    /// The target perigee is not in `(0, a₀]`.
    Perigee,
    /// The drag make-up's decay rate was refused.
    Decay(LifetimeError),
}

impl core::fmt::Display for DeltaVError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Radius => write!(f, "a radius is not positive and finite"),
            Self::Mu => write!(f, "µ is not positive and finite"),
            Self::Value => write!(f, "a Δv or rate is not finite and non-negative"),
            Self::Margin => write!(f, "a margin is not finite and non-negative"),
            Self::Time => write!(f, "a time is not positive and finite"),
            Self::Count => write!(f, "a count is not finite and non-negative"),
            Self::PlaneChange => write!(f, "the plane change is not finite and at most π"),
            Self::Inclination => write!(f, "the inclination is not in [0, π]"),
            Self::Field => write!(f, "the J2 field is not finite with positive µ and radius"),
            Self::NodeChange => write!(f, "the node difference is not finite"),
            Self::NoPrecession => write!(f, "the node does not precess at this orbit"),
            Self::NoDriftOrbit => write!(f, "no drift orbit opens this node difference"),
            Self::BelowFloor(r) => write!(f, "the orbit reaches {r} m, below the floor"),
            Self::Floor => write!(f, "the floor radius is not positive and at most a0"),
            Self::Phase => write!(f, "the phase is not finite and below 2πk"),
            Self::Revolutions => write!(f, "the phasing takes no revolutions"),
            Self::Perigee => write!(f, "the target perigee is not in (0, a0]"),
            Self::Decay(e) => write!(f, "decay rate: {e}"),
        }
    }
}

impl core::error::Error for DeltaVError {}

/// A Δv magnitude, m/s: finite and non-negative, and in no frame.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct DeltaV(f64);

impl DeltaV {
    /// No Δv.
    pub const ZERO: Self = Self(0.0);

    /// From metres per second.
    ///
    /// # Errors
    /// [`DeltaVError::Value`] unless finite and non-negative.
    pub fn from_metres_per_second(value: f64) -> Result<Self, DeltaVError> {
        if value.is_finite() && value >= 0.0 {
            Ok(Self(value))
        } else {
            Err(DeltaVError::Value)
        }
    }

    /// The magnitude, m/s.
    #[must_use]
    pub const fn metres_per_second(self) -> f64 {
        self.0
    }

    /// The magnitude of an impulse, the same in either of its frames.
    ///
    /// # Errors
    /// [`DeltaVError::Value`] when a component is not finite.
    pub fn of_impulse(burn: &ImpulsiveManeuver) -> Result<Self, DeltaVError> {
        let [x, y, z] = burn.delta_v;
        Self::from_metres_per_second(sqrt(x * x + y * y + z * z))
    }
}

/// A Δv spent per unit time, m/s per second: finite and non-negative. It becomes a [`DeltaV`]
/// only over a duration ([`Self::over`]).
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct DeltaVRate(f64);

impl DeltaVRate {
    /// From metres per second per Julian year.
    ///
    /// # Errors
    /// [`DeltaVError::Value`] unless finite and non-negative.
    pub fn from_metres_per_second_per_year(value: f64) -> Result<Self, DeltaVError> {
        if value.is_finite() && value >= 0.0 {
            Ok(Self(value / JULIAN_YEAR))
        } else {
            Err(DeltaVError::Value)
        }
    }

    /// The rate, m/s per Julian year.
    #[must_use]
    pub fn metres_per_second_per_year(self) -> f64 {
        self.0 * JULIAN_YEAR
    }

    /// The rate, m/s per second.
    #[must_use]
    pub const fn metres_per_second_per_second(self) -> f64 {
        self.0
    }

    /// The Δv spent over `seconds`.
    ///
    /// # Errors
    /// [`DeltaVError::Time`] unless `seconds` is positive and finite, and [`DeltaVError::Value`]
    /// if the product overflows.
    pub fn over(self, seconds: f64) -> Result<DeltaV, DeltaVError> {
        if !(seconds.is_finite() && seconds > 0.0) {
            return Err(DeltaVError::Time);
        }
        DeltaV::from_metres_per_second(self.0 * seconds)
    }
}

/// The two burns of a Hohmann transfer between circles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hohmann {
    /// The burn at the starting radius.
    pub first: DeltaV,
    /// The burn at the final radius.
    pub second: DeltaV,
    /// The transfer time, half the ellipse's period, s.
    pub time: f64,
}

impl Hohmann {
    /// Both burns.
    #[must_use]
    pub fn total(&self) -> DeltaV {
        DeltaV(self.first.0 + self.second.0)
    }
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn check_mu(mu: f64) -> Result<(), DeltaVError> {
    if positive(mu) {
        Ok(())
    } else {
        Err(DeltaVError::Mu)
    }
}

/// The Hohmann transfer between circles of radii `r1` and `r1 + step`; `step` is passed apart so
/// a small change keeps its digits.
fn hohmann_step(r1: f64, step: f64, mu: f64) -> Hohmann {
    let r2 = r1 + step;
    let sum = r1 + r2;
    let first = sqrt(mu / r1) * step.abs() / (sum * (sqrt(2.0 * r2 / sum) + 1.0));
    let second = sqrt(mu / r2) * step.abs() / (sum * (1.0 + sqrt(2.0 * r1 / sum)));
    let half = 0.5 * sum;
    Hohmann {
        first: DeltaV(first),
        second: DeltaV(second),
        time: PI * sqrt(half * half * half / mu),
    }
}

/// The Hohmann transfer from a circle of radius `r1` to one of radius `r2`, m (either way).
///
/// # Errors
/// [`DeltaVError::Radius`] and [`DeltaVError::Mu`].
pub fn hohmann(r1: f64, r2: f64, mu: f64) -> Result<Hohmann, DeltaVError> {
    if !(positive(r1) && positive(r2)) {
        return Err(DeltaVError::Radius);
    }
    check_mu(mu)?;
    Ok(hohmann_step(r1, r2 - r1, mu))
}

/// The Δv that moves a circular orbit of semi-major axis `semi_major_axis` (m) to `a + δa`, the
/// injection correction for an error `−δa`: the Hohmann pair, whose limit is Gauss's `n|δa|/2`.
///
/// # Errors
/// [`DeltaVError::Radius`] unless `a` and `a + δa` are positive and finite, and
/// [`DeltaVError::Mu`].
pub fn semi_major_axis_correction(
    semi_major_axis: f64,
    delta_a: f64,
    mu: f64,
) -> Result<DeltaV, DeltaVError> {
    if !(positive(semi_major_axis) && delta_a.is_finite() && positive(semi_major_axis + delta_a)) {
        return Err(DeltaVError::Radius);
    }
    check_mu(mu)?;
    Ok(hohmann_step(semi_major_axis, delta_a, mu).total())
}

/// The Δv that turns the plane of a circular orbit of semi-major axis `semi_major_axis` (m) by
/// `delta_i` (radians, either sign, `|δi| ≤ π`) at the node: `2v sin(|δi|/2)`, `v = √(µ/a)`.
///
/// # Errors
/// [`DeltaVError::Radius`], [`DeltaVError::Mu`] and [`DeltaVError::PlaneChange`].
pub fn inclination_correction(
    semi_major_axis: f64,
    delta_i: f64,
    mu: f64,
) -> Result<DeltaV, DeltaVError> {
    if !positive(semi_major_axis) {
        return Err(DeltaVError::Radius);
    }
    check_mu(mu)?;
    if delta_i.is_nan() || delta_i.abs() > PI {
        return Err(DeltaVError::PlaneChange);
    }
    Ok(DeltaV(
        2.0 * sqrt(mu / semi_major_axis) * sin(0.5 * delta_i.abs()),
    ))
}

/// The first-order `J₂` node rate of a circular orbit, `−³⁄₂ n J₂ (R/a)² cos i`, rad/s.
///
/// # Errors
/// [`DeltaVError::Radius`], [`DeltaVError::Inclination`] and [`DeltaVError::Field`].
pub fn circular_node_rate(
    semi_major_axis: f64,
    inclination: f64,
    field: J2Field,
) -> Result<f64, DeltaVError> {
    if !positive(semi_major_axis) {
        return Err(DeltaVError::Radius);
    }
    if !(0.0..=PI).contains(&inclination) {
        return Err(DeltaVError::Inclination);
    }
    if !(positive(field.mu) && positive(field.radius) && field.j2.is_finite()) {
        return Err(DeltaVError::Field);
    }
    let a = semi_major_axis;
    let n = sqrt(field.mu / (a * a * a));
    let ratio = field.radius / a;
    Ok(-1.5 * n * field.j2 * ratio * ratio * libm::cos(inclination))
}

/// A plane-spreading drift: where to drift, at what cost, for how long.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneSpread {
    /// The drift orbit's semi-major axis, m.
    pub drift_axis: f64,
    /// The Hohmann pair to the drift orbit and back.
    pub delta_v: DeltaV,
    /// The time on the drift orbit, s.
    pub time: f64,
}

fn spread_inputs(
    initial_axis: f64,
    inclination: f64,
    delta_raan: f64,
    field: J2Field,
    floor_radius: f64,
) -> Result<f64, DeltaVError> {
    let rate = circular_node_rate(initial_axis, inclination, field)?;
    if !delta_raan.is_finite() {
        return Err(DeltaVError::NodeChange);
    }
    if !(positive(floor_radius) && floor_radius <= initial_axis) {
        return Err(DeltaVError::Floor);
    }
    if rate == 0.0 {
        return Err(DeltaVError::NoPrecession);
    }
    Ok(rate)
}

/// The drift orbit that opens a node difference `delta_raan` (radians, signed, east positive)
/// against satellites left at `initial_axis` (m) in `time` seconds, inclination `inclination`
/// (radians) held: `a_d = a₀(1 + y)^(−2/7)`, `y = ΔΩ/(T·Ω̇(a₀))` (module docs).
///
/// # Errors
/// [`DeltaVError::Time`]; the domain errors of [`circular_node_rate`]; [`DeltaVError::NodeChange`],
/// [`DeltaVError::Floor`] unless `0 < floor_radius ≤ a₀`, [`DeltaVError::NoPrecession`],
/// [`DeltaVError::NoDriftOrbit`] when `1 + y ≤ 0` (no circle precesses that much slower), and
/// [`DeltaVError::BelowFloor`].
pub fn plane_spread_by_time(
    initial_axis: f64,
    inclination: f64,
    delta_raan: f64,
    time: f64,
    field: J2Field,
    floor_radius: f64,
) -> Result<PlaneSpread, DeltaVError> {
    if !positive(time) {
        return Err(DeltaVError::Time);
    }
    let rate = spread_inputs(initial_axis, inclination, delta_raan, field, floor_radius)?;
    let y = delta_raan / (time * rate);
    if !y.is_finite() || y <= -1.0 {
        return Err(DeltaVError::NoDriftOrbit);
    }
    let step = initial_axis * expm1(-2.0 / 7.0 * log1p(y));
    let drift_axis = initial_axis + step;
    if !drift_axis.is_finite() {
        return Err(DeltaVError::NoDriftOrbit);
    }
    if drift_axis < floor_radius {
        return Err(DeltaVError::BelowFloor(drift_axis));
    }
    let leg = hohmann_step(initial_axis, step, field.mu).total();
    Ok(PlaneSpread {
        drift_axis,
        delta_v: DeltaV(2.0 * leg.0),
        time,
    })
}

/// The time a drift orbit of semi-major axis `drift_axis` (m) takes to open `delta_raan` (radians,
/// signed) against satellites left at `initial_axis`, with the same cost as
/// [`plane_spread_by_time`]: `T = ΔΩ / (Ω̇(a₀)·((a₀/a_d)^(7/2) − 1))`.
///
/// # Errors
/// As [`plane_spread_by_time`], with [`DeltaVError::Radius`] for the drift axis, and
/// [`DeltaVError::NoDriftOrbit`] when that orbit opens the difference backwards or not at all.
pub fn plane_spread_by_drift_orbit(
    initial_axis: f64,
    inclination: f64,
    delta_raan: f64,
    drift_axis: f64,
    field: J2Field,
    floor_radius: f64,
) -> Result<PlaneSpread, DeltaVError> {
    if !positive(drift_axis) {
        return Err(DeltaVError::Radius);
    }
    let rate = spread_inputs(initial_axis, inclination, delta_raan, field, floor_radius)?;
    if drift_axis < floor_radius {
        return Err(DeltaVError::BelowFloor(drift_axis));
    }
    let step = drift_axis - initial_axis;
    let difference = rate * expm1(3.5 * log1p(-step / drift_axis));
    let time = delta_raan / difference;
    if !positive(time) {
        return Err(DeltaVError::NoDriftOrbit);
    }
    let leg = hohmann_step(initial_axis, step, field.mu).total();
    Ok(PlaneSpread {
        drift_axis,
        delta_v: DeltaV(2.0 * leg.0),
        time,
    })
}

/// A phasing manoeuvre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phasing {
    /// The phasing orbit's semi-major axis, m.
    pub semi_major_axis: f64,
    /// Its apsis opposite the burn point, m.
    pub other_apsis: f64,
    /// The burn into the phasing orbit and the burn out of it.
    pub delta_v: DeltaV,
    /// The time on the phasing orbit, `k` of its periods, s.
    pub time: f64,
}

/// The phasing orbit that moves a satellite on a circle of radius `axis` (m) by `phase` radians of
/// argument of latitude (positive ahead) in `revolutions` revolutions of it (module docs).
///
/// # Errors
/// [`DeltaVError::Radius`], [`DeltaVError::Mu`], [`DeltaVError::Revolutions`],
/// [`DeltaVError::Floor`] unless `0 < floor_radius ≤ axis`, [`DeltaVError::Phase`] unless
/// `phase < 2π·revolutions` and finite, and [`DeltaVError::BelowFloor`] for an other apsis under
/// `floor_radius`.
pub fn phasing(
    axis: f64,
    phase: f64,
    revolutions: u32,
    mu: f64,
    floor_radius: f64,
) -> Result<Phasing, DeltaVError> {
    if !positive(axis) {
        return Err(DeltaVError::Radius);
    }
    check_mu(mu)?;
    if revolutions == 0 {
        return Err(DeltaVError::Revolutions);
    }
    if !(positive(floor_radius) && floor_radius <= axis) {
        return Err(DeltaVError::Floor);
    }
    let k = f64::from(revolutions);
    let x = -phase / (TAU * k);
    if !x.is_finite() || x <= -1.0 {
        return Err(DeltaVError::Phase);
    }
    let log_ratio = log1p(x);
    let semi_major_axis = axis * exp(2.0 / 3.0 * log_ratio);
    // w = a₀/a_ph − 1; the burn is v_c·|w|/(√(1 − w) + 1).
    let w = expm1(-2.0 / 3.0 * log_ratio);
    let other_apsis = 2.0 * semi_major_axis - axis;
    if other_apsis.is_nan() || other_apsis < floor_radius {
        return Err(DeltaVError::BelowFloor(other_apsis));
    }
    let burn = sqrt(mu / axis) * w.abs() / (sqrt(1.0 - w) + 1.0);
    let period = TAU * sqrt(axis * axis * axis / mu);
    Ok(Phasing {
        semi_major_axis,
        other_apsis,
        delta_v: DeltaV(2.0 * burn),
        time: k * period * (1.0 + x),
    })
}

/// The Δv rate that holds a circular orbit of semi-major axis `semi_major_axis` (m) against drag
/// through density `density` (kg/m³) with ballistic coefficient `ballistic_coefficient`
/// `B = C_D·S/m` (m²/kg): `|ȧ|·v/(2a)` with `ȧ` from [`circular_decay_rate`], which is `½ρBv²`.
///
/// # Errors
/// [`DeltaVError::Decay`] for an argument [`circular_decay_rate`] refuses.
pub fn drag_makeup(
    semi_major_axis: f64,
    density: f64,
    ballistic_coefficient: f64,
    mu: f64,
) -> Result<DeltaVRate, DeltaVError> {
    let decay = circular_decay_rate(semi_major_axis, density, ballistic_coefficient, mu)
        .map_err(DeltaVError::Decay)?;
    let speed = sqrt(mu / semi_major_axis);
    Ok(DeltaVRate(-decay * speed / (2.0 * semi_major_axis)))
}

/// A collision-avoidance allowance: `manoeuvres_per_year` (finite, non-negative) times
/// `per_manoeuvre`. Both are the caller's assumptions; nothing here derives them.
///
/// # Errors
/// [`DeltaVError::Count`], and [`DeltaVError::Value`] on overflow.
pub fn avoidance_allowance(
    manoeuvres_per_year: f64,
    per_manoeuvre: DeltaV,
) -> Result<DeltaVRate, DeltaVError> {
    if !(manoeuvres_per_year.is_finite() && manoeuvres_per_year >= 0.0) {
        return Err(DeltaVError::Count);
    }
    DeltaVRate::from_metres_per_second_per_year(manoeuvres_per_year * per_manoeuvre.0)
}

/// The retrograde burn that lowers the perigee of a circular orbit of radius `axis` (m) to
/// `perigee_radius` (m): `v_c(a₀) − √(2µr_p/(a₀(a₀ + r_p)))`, the first Hohmann burn down.
///
/// # Errors
/// [`DeltaVError::Radius`], [`DeltaVError::Mu`] and [`DeltaVError::Perigee`].
pub fn deorbit(axis: f64, perigee_radius: f64, mu: f64) -> Result<DeltaV, DeltaVError> {
    if !positive(axis) {
        return Err(DeltaVError::Radius);
    }
    check_mu(mu)?;
    if perigee_radius.is_nan() || perigee_radius <= 0.0 || perigee_radius > axis {
        return Err(DeltaVError::Perigee);
    }
    Ok(hohmann_step(axis, perigee_radius - axis, mu).first)
}

/// `a + b` rounded up: the smallest double at or above the exact sum (Knuth's two-sum gives the
/// rounding error exactly).
fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    if err > 0.0 { s.next_up() } else { s }
}

/// `a·b` rounded up, the error of the product exact by a fused multiply-add.
fn mul_up(a: f64, b: f64) -> f64 {
    let p = a * b;
    if a.mul_add(b, -p) > 0.0 {
        p.next_up()
    } else {
        p
    }
}

/// A Δv budget: `Σ (1 + m_k)·|Δv_k|`, rounded upward (module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeltaVBudget {
    total: f64,
    items: usize,
}

impl DeltaVBudget {
    /// An empty budget.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0.0,
            items: 0,
        }
    }

    /// Add `item` with the relative margin `margin` (0.1 for 10 %).
    ///
    /// # Errors
    /// [`DeltaVError::Margin`] unless `margin` is finite and non-negative, and
    /// [`DeltaVError::Value`] if the total overflows; the budget is then unchanged.
    pub fn add(&mut self, item: DeltaV, margin: f64) -> Result<(), DeltaVError> {
        if !(margin.is_finite() && margin >= 0.0) {
            return Err(DeltaVError::Margin);
        }
        let total = add_up(self.total, mul_up(item.0, add_up(1.0, margin)));
        if !total.is_finite() {
            return Err(DeltaVError::Value);
        }
        self.total = total;
        self.items += 1;
        Ok(())
    }

    /// Add `rate` spent over `seconds`, with the relative margin `margin`.
    ///
    /// # Errors
    /// [`DeltaVError::Time`] unless `seconds` is positive and finite, and as [`Self::add`].
    pub fn add_rate(
        &mut self,
        rate: DeltaVRate,
        seconds: f64,
        margin: f64,
    ) -> Result<(), DeltaVError> {
        if !positive(seconds) {
            return Err(DeltaVError::Time);
        }
        let item = DeltaV::from_metres_per_second(mul_up(rate.0, seconds))?;
        self.add(item, margin)
    }

    /// The total, at or above the exact sum of the items with their margins.
    #[must_use]
    pub const fn total(&self) -> DeltaV {
        DeltaV(self.total)
    }

    /// How many items were added.
    #[must_use]
    pub const fn items(&self) -> usize {
        self.items
    }

    /// Whether the total is within `capacity`. Since the total is rounded up, a budget whose exact
    /// sum is within one rounding of the capacity may be refused; none above it is accepted.
    #[must_use]
    pub fn fits(&self, capacity: DeltaV) -> bool {
        self.total <= capacity.0
    }
}
