//! Orbit design: solving for the elements that meet a mission constraint, rather than describing an
//! orbit already flown. The inverse direction to the rest of the crate — and the reason the verified
//! `J₂` secular rates ([`KeplerianElements::nodal_regression_rate`]) matter beyond analysis.
//!
//! `derivations/design_orbit.mac` shows each solver's answer satisfies the condition that defines it
//! — the coded fixed point closes the repeat-ground-track resonance exactly — and computes 40-digit
//! roots that `derivations/design_orbit.gp` reproduces in a second engine; the gates are the module
//! tests `the_repeat_ground_track_axis_is_the_root_of_the_resonance` (G2),
//! `the_sun_synchronous_inclination_is_the_root_of_the_node_rate` (G2) and
//! `the_frozen_eccentricity_matches_the_solved_j2_j3_balance` (G2, from
//! `derivations/j2_secular_rates.mac`).
//!
//! [`KeplerianElements::nodal_regression_rate`]: crate::KeplerianElements::nodal_regression_rate

// The design formulae are single letters — n (mean motion), a, e, i, p, q — as every reference
// writes them. The repeat solver's eight arguments are each a distinct, named physical quantity (the
// resonance, the orbit shape, the gravity field μ/Rₑ/J₂, Earth rotation), not a grab-bag of flags; a
// `GeopotentialField` parameter object is the refactor if this surface grows.
#![allow(clippy::many_single_char_names, clippy::too_many_arguments)]

use spacelab_core::Angle;

use crate::EcksteinHechlerError;
use crate::eckstein_hechler::{SecularRates, secular_rates};

/// The nodal precession rate that holds an orbit plane fixed relative to the mean Sun: one turn per
/// tropical year, `2π / (365.2422 · 86400 s)`. An orbit whose node regresses at exactly this rate
/// keeps a constant mean local solar time at the ascending node — the defining property of a
/// Sun-synchronous orbit, and why nearly every Earth-observation satellite flies one.
///
/// Computed from the tropical year, not written as a truncated decimal.
pub const SUN_SYNCHRONOUS_NODE_RATE: f64 = core::f64::consts::TAU / (365.2422 * 86_400.0);

/// The (prograde) critical inclination `i = acos(1/√5) ≈ 63.43°`, where the first-order apsidal
/// precession `ω̇ ∝ 5cos²i − 1` vanishes and the argument of perigee is frozen. Molniya and Tundra
/// orbits fly it to hold apogee over one hemisphere; its retrograde complement is `180° − i`.
///
/// A closed form, `acos(1/√5)`, not a tabled angle.
#[must_use]
pub fn critical_inclination() -> Angle {
    Angle::from_radians(libm::acos(1.0 / libm::sqrt(5.0)))
}

/// The inclination whose first-order nodal regression equals `node_rate` — Sun-synchronous when
/// `node_rate` is [`SUN_SYNCHRONOUS_NODE_RATE`].
///
/// Inverts `Ω̇ = −³⁄₂ n J₂ (Rₑ/p)² cos i` for `i`, with `n = √(μ/a³)` and `p = a(1 − e²)`. Returns
/// `None` when the required `cos i` exceeds unity in magnitude: the orbit is then too high — its mean
/// motion too slow — for `J₂` to precess the node fast enough, and no inclination is Sun-synchronous.
/// For the eastward solar rate the solution is retrograde, `i > 90°` (≈ 98° in low orbit).
///
/// # Example
///
/// ```
/// use spacelab_core::Angle;
/// use spacelab_elements::{KeplerianElements, SUN_SYNCHRONOUS_NODE_RATE, sun_synchronous_inclination};
///
/// // Earth's μ, Rₑ and J₂, rounded: the defining condition below holds for any of them.
/// let (mu, re, j2) = (3.986e14, 6.378e6, 1.0826e-3);
/// let a = re + 7.0e5;
/// let i = sun_synchronous_inclination(a, 0.0, mu, re, j2, SUN_SYNCHRONOUS_NODE_RATE)
///     .expect("a low orbit has a Sun-synchronous inclination");
/// assert!(i.degrees() > 90.0); // retrograde
/// // The defining condition: J₂ turns the node once per tropical year.
/// let zero = Angle::from_radians(0.0);
/// let orbit = KeplerianElements {
///     semi_major_axis: a, eccentricity: 0.0, inclination: i,
///     raan: zero, arg_periapsis: zero, true_anomaly: zero, mu,
/// };
/// let rate = orbit.nodal_regression_rate(re, j2);
/// assert!((rate / SUN_SYNCHRONOUS_NODE_RATE - 1.0).abs() < 1e-12);
/// ```
#[must_use]
pub fn sun_synchronous_inclination(
    semi_major_axis: f64,
    eccentricity: f64,
    mu: f64,
    re: f64,
    j2: f64,
    node_rate: f64,
) -> Option<Angle> {
    let n = libm::sqrt(mu / (semi_major_axis * semi_major_axis * semi_major_axis));
    let p = semi_major_axis * (1.0 - eccentricity * eccentricity);
    let factor = 1.5 * n * j2 * (re / p) * (re / p);
    if factor == 0.0 {
        return None;
    }
    let cos_i = -node_rate / factor;
    if cos_i.abs() > 1.0 {
        return None;
    }
    Some(Angle::from_radians(libm::acos(cos_i)))
}

/// The semi-major axis whose ground track repeats after `revs` orbital revolutions in `days` nodal
/// days — the resonance every imaging mission (Landsat, Sentinel) is designed around.
///
/// The track closes when the draconitic mean motion `Ṁ + ω̇` and the Earth's rotation relative to the
/// precessing node `ω⊕ − Ω̇` are in the ratio `revs/days`. All three `J₂` secular rates scale with the
/// mean motion `n ∝ a^{−3/2}`, so the condition `Ṁ + ω̇ = (revs/days)(ω⊕ − Ω̇)` closes to
/// `n = (revs/days) ω⊕ / (C + (revs/days) D)`, with `C, D` the (weakly `a`-dependent) `J₂` factors —
/// a fixed point in `a` that converges in a handful of iterations from the Keplerian guess.
///
/// `earth_rotation_rate` is `ω⊕` (sidereal), `revs`/`days` the repeat parameters (e.g. 233 and 16 for
/// Landsat-8).
#[must_use]
pub fn repeat_ground_track_sma(
    revs: u32,
    days: u32,
    eccentricity: f64,
    inclination: Angle,
    mu: f64,
    re: f64,
    j2: f64,
    earth_rotation_rate: f64,
) -> f64 {
    let q = f64::from(revs) / f64::from(days);
    let cos_i = libm::cos(inclination.radians());
    let root_1_e2 = libm::sqrt(1.0 - eccentricity * eccentricity);

    // Keplerian starting guess: n ≈ q ω⊕, a = (μ/n²)^{1/3}.
    let mut a = libm::cbrt(mu / (q * earth_rotation_rate * q * earth_rotation_rate));
    for _ in 0..60 {
        let p = a * (1.0 - eccentricity * eccentricity);
        let scale = j2 * (re / p) * (re / p);
        // n_nodal = n·C, Ω̇ = n·D
        let c = 1.0
            + 0.75
                * scale
                * (root_1_e2 * (3.0 * cos_i * cos_i - 1.0) + (5.0 * cos_i * cos_i - 1.0));
        let d = -1.5 * scale * cos_i;
        let n = q * earth_rotation_rate / (c + q * d);
        a = libm::cbrt(mu / (n * n));
    }
    a
}

/// The frozen-orbit eccentricity that balances the `J₂`/`J₃` secular drift of perigee, taken at
/// argument of perigee `ω = 90°`: `e_frozen ≈ −(J₃ / 2J₂)(Rₑ/a) sin i`.
///
/// Holding this `(e, ω = 90°)` keeps the perigee altitude nearly constant turn after turn — the
/// "frozen orbit" Earth-observation missions fly so the altitude over each latitude repeats. `j3` is
/// the (negative) third zonal harmonic; the result is small (`~10⁻³` in low orbit) and positive for a
/// prograde-or-retrograde orbit with the usual `J₃ < 0`.
#[must_use]
pub fn frozen_eccentricity(
    semi_major_axis: f64,
    inclination: Angle,
    re: f64,
    j2: f64,
    j3: f64,
) -> f64 {
    -(j3 / (2.0 * j2)) * (re / semi_major_axis) * libm::sin(inclination.radians())
}

/// A mission's conditions on the size and plane of a near-circular orbit, for
/// [`design_mean_orbit`]. Sun-synchronous and repeating together fix `a` and `i`; either alone
/// fixes one of them given the other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlaneAndSize {
    /// Sun-synchronous, and the ground track repeats after `revolutions` nodal periods in `days`
    /// nodal days, two coprime integers.
    SunSynchronousRepeat {
        /// Nodal periods in the cycle.
        revolutions: u32,
        /// Nodal days in the cycle.
        days: u32,
    },
    /// Sun-synchronous at the given mean semi-major axis, m.
    SunSynchronous {
        /// Mean semi-major axis, m.
        semi_major_axis: f64,
    },
    /// The ground track repeats, `revolutions` in `days` (coprime), at the given mean inclination.
    Repeat {
        /// Nodal periods in the cycle.
        revolutions: u32,
        /// Nodal days in the cycle.
        days: u32,
        /// Mean inclination, in `(0, π)`.
        inclination: Angle,
    },
    /// Neither: the mean semi-major axis and inclination as given.
    Given {
        /// Mean semi-major axis, m.
        semi_major_axis: f64,
        /// Mean inclination, in `(0, π)`.
        inclination: Angle,
    },
}

/// The mean eccentricity vector [`design_mean_orbit`] sets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EccentricityVector {
    /// Frozen: the theory's mean eccentricity vector does not turn, `ė = 0`, at
    /// `(eₓ, e_y) = (0, eps2/(1 − eps1))` — `ω = 90°`, or `270°` where `eps2 < 0`. The theory's
    /// closed form then holds `eₓ = 0` and moves `e_y` by `eps1·eps2`, `−1.6·10⁻⁸` at 700 km.
    Frozen,
    /// As given.
    Given {
        /// Mean eccentricity, in `[0, 0.1]`.
        eccentricity: f64,
        /// Mean argument of perigee.
        arg_perigee: Angle,
    },
}

/// The Earth [`design_mean_orbit`] designs in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZonalEarth {
    /// Gravitational parameter `μ`, m³/s².
    pub mu: f64,
    /// Reference radius `Rₑ` of the zonal field, m.
    pub re: f64,
    /// `J₂ … J₆`, un-normalised (`Jₙ = −Cₙ₀`); `J₂ > 0`.
    pub j: [f64; 5],
    /// Sidereal rotation rate `ω⊕`, rad/s.
    pub rotation_rate: f64,
}

/// An orbit [`design_mean_orbit`] found: **mean** elements on the Eckstein–Hechler theory
/// ([`crate::EcksteinHechler`]), and the secular rates they have there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanOrbitDesign {
    /// Mean semi-major axis, m.
    pub semi_major_axis: f64,
    /// Mean eccentricity.
    pub eccentricity: f64,
    /// Mean inclination.
    pub inclination: Angle,
    /// Mean argument of perigee.
    pub arg_perigee: Angle,
    /// `Ω̇`, rad/s.
    pub node_rate: f64,
    /// `α̇`, the mean argument of latitude's rate (the draconitic mean motion), rad/s.
    pub latitude_rate: f64,
}

/// Why [`design_mean_orbit`] found no orbit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum DesignError {
    /// A number is not finite, `μ`, `Rₑ`, `ω⊕`, `J₂` or a semi-major axis is not positive, an
    /// inclination is outside `(0, π)`, or an eccentricity is negative.
    BadInput,
    /// A repeat cycle has a zero, or its two counts share a factor: `(revolutions, days)` and
    /// `(k·revolutions, k·days)` are the same track, which the caller names by its coprime pair.
    BadRepeat {
        /// The revolutions given.
        revolutions: u32,
        /// The days given.
        days: u32,
    },
    /// The orbit is too high — its node too slow — for any inclination to turn the node with the
    /// mean Sun.
    NoSunSynchronousInclination {
        /// The mean semi-major axis it was asked at, or reached, m.
        semi_major_axis: f64,
    },
    /// The perigee radius `a(1 − e)` is not above `Rₑ`.
    BelowSurface {
        /// The perigee radius, m.
        perigee_radius: f64,
    },
    /// The orbit is where the Eckstein–Hechler theory does not hold: equatorial, critically
    /// inclined, or `e > 0.1`.
    OutsideTheory(EcksteinHechlerError),
    /// The fixed point did not settle in [`DESIGN_STEPS`] steps.
    NoConvergence,
}

impl core::fmt::Display for DesignError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadInput => f.write_str("a design input is not finite or outside its domain"),
            Self::BadRepeat { revolutions, days } => {
                write!(
                    f,
                    "a repeat of {revolutions} revolutions in {days} days is not a coprime pair of positive counts"
                )
            }
            Self::NoSunSynchronousInclination { semi_major_axis } => {
                write!(
                    f,
                    "no inclination is Sun-synchronous at a = {semi_major_axis} m"
                )
            }
            Self::BelowSurface { perigee_radius } => {
                write!(
                    f,
                    "the perigee radius {perigee_radius} m is not above the reference radius"
                )
            }
            Self::OutsideTheory(e) => write!(f, "outside the Eckstein-Hechler theory: {e}"),
            Self::NoConvergence => f.write_str("the design fixed point did not settle"),
        }
    }
}

impl core::error::Error for DesignError {}

/// Steps [`design_mean_orbit`]'s fixed point may take; it contracts by `O(J₂)` a step and settles
/// in under ten.
pub const DESIGN_STEPS: usize = 64;

/// The mean elements `(a, e, i, ω)` of a near-circular orbit that meets the mission's conditions,
/// on the **Eckstein–Hechler** mean theory: its secular rates of the node `Ω̇`, the latitude
/// argument `α̇` and the eccentricity vector, under `J₂…J₆` with the `J₂²` terms.
///
/// Sun-synchronous is `Ω̇ = n☉` ([`SUN_SYNCHRONOUS_NODE_RATE`]); a repeat of `N_p` revolutions in
/// `N_d` days is `α̇ = (N_p/N_d)·(ω⊕ − Ω̇)`; frozen is `ė = 0`. The rates do not depend on `e`, so
/// `(a, i)` is solved first, by the fixed points `cos i ← n☉·cos i/Ω̇(a, i)` and
/// `n₀ ← n₀·target/rate`, then `e` at `(a, i)`.
///
/// Why this theory: it is the one the tree verifies to second order in the rates a design reads.
/// `derivations/eckstein_hechler.mac` holds its node, latitude-argument and eccentricity-vector
/// rates against the second-order mean zonal Hamiltonian at `e = 0`, and its frozen point
/// `eps1`, `eps2` against the averaged first-order dynamics; it works in circular elements, which
/// a frozen `e ≈ 10⁻³` needs. Brouwer–Lyddane's long-period terms carry `1/e`; the DSST's zonal
/// mean rates are first order in each `Jₙ` and miss the `J₂²` node rate, 0.0066° of
/// Sun-synchronous inclination at 700 km (`derivations/orbit_design_eh.gp`).
///
/// # Errors
/// [`DesignError`]: every condition that has no orbit is refused by name, never answered.
pub fn design_mean_orbit(
    plane: PlaneAndSize,
    eccentricity: EccentricityVector,
    earth: &ZonalEarth,
) -> Result<MeanOrbitDesign, DesignError> {
    let field = Field::new(earth)?;
    let (a, i) = field.plane(plane)?;
    let r = field.rates(a, i)?;
    let (e, w) = match eccentricity {
        EccentricityVector::Frozen => {
            let ey = r.eps2 / (1.0 - r.eps1);
            let w = if ey < 0.0 { 1.5 } else { 0.5 } * core::f64::consts::PI;
            (ey.abs(), w)
        }
        EccentricityVector::Given {
            eccentricity,
            arg_perigee,
        } => {
            if !(eccentricity.is_finite()
                && eccentricity >= 0.0
                && arg_perigee.radians().is_finite())
            {
                return Err(DesignError::BadInput);
            }
            (eccentricity, arg_perigee.radians())
        }
    };
    // the theory's domain at the eccentricity the orbit now has
    secular_rates(a, e, i, field.mu, field.re, field.ck0).map_err(DesignError::OutsideTheory)?;
    let perigee_radius = a * (1.0 - e);
    if perigee_radius <= field.re {
        return Err(DesignError::BelowSurface { perigee_radius });
    }
    Ok(MeanOrbitDesign {
        semi_major_axis: a,
        eccentricity: e,
        inclination: Angle::from_radians(i),
        arg_perigee: Angle::from_radians(w),
        node_rate: r.node,
        latitude_rate: r.latitude,
    })
}

/// The checked [`ZonalEarth`] and the steps of [`design_mean_orbit`]'s fixed points.
struct Field {
    mu: f64,
    re: f64,
    j2: f64,
    ck0: [f64; 7],
    rotation_rate: f64,
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

impl Field {
    fn new(earth: &ZonalEarth) -> Result<Self, DesignError> {
        let ZonalEarth {
            mu,
            re,
            j,
            rotation_rate,
        } = *earth;
        if !(positive(mu)
            && positive(re)
            && positive(rotation_rate)
            && positive(j[0])
            && j.iter().all(|x| x.is_finite()))
        {
            return Err(DesignError::BadInput);
        }
        Ok(Self {
            mu,
            re,
            j2: j[0],
            ck0: [0.0, 0.0, -j[0], -j[1], -j[2], -j[3], -j[4]],
            rotation_rate,
        })
    }

    fn rates(&self, a: f64, i: f64) -> Result<SecularRates, DesignError> {
        secular_rates(a, 0.0, i, self.mu, self.re, self.ck0).map_err(DesignError::OutsideTheory)
    }

    fn mean_motion(&self, a: f64) -> f64 {
        libm::sqrt(self.mu / (a * a * a))
    }

    fn axis(&self, n: f64) -> f64 {
        libm::cbrt(self.mu / (n * n))
    }

    /// The first-order Sun-synchronous inclination, where the steps start.
    fn sso_start(&self, a: f64) -> Result<f64, DesignError> {
        let c = -SUN_SYNCHRONOUS_NODE_RATE
            / (1.5 * self.mean_motion(a) * self.j2 * (self.re / a) * (self.re / a));
        if c.abs() <= 1.0 {
            Ok(libm::acos(c))
        } else {
            Err(DesignError::NoSunSynchronousInclination { semi_major_axis: a })
        }
    }

    /// `Ω̇ = n☉` solved for `cos i` with the rest of `Ω̇/cos i` held.
    fn sso_step(&self, a: f64, i: f64) -> Result<f64, DesignError> {
        let c = SUN_SYNCHRONOUS_NODE_RATE * libm::cos(i) / self.rates(a, i)?.node;
        if c.is_finite() && c.abs() <= 1.0 {
            Ok(libm::acos(c))
        } else {
            Err(DesignError::NoSunSynchronousInclination { semi_major_axis: a })
        }
    }

    /// `α̇ = q·(ω⊕ − Ω̇)` solved for `n₀` with the rest of the rates over `n₀` held; `Ω̇` held at
    /// `node` where the orbit is Sun-synchronous.
    fn repeat_step(&self, a: f64, i: f64, q: f64, node: Option<f64>) -> Result<f64, DesignError> {
        let r = self.rates(a, i)?;
        let n = self.mean_motion(a);
        let next = match node {
            Some(node) => q * (self.rotation_rate - node) * n / r.latitude,
            None => q * self.rotation_rate * n / (r.latitude + q * r.node),
        };
        if positive(next) {
            Ok(self.axis(next))
        } else {
            Err(DesignError::NoConvergence)
        }
    }

    /// The mean `(a, i)` the plane-and-size condition fixes.
    fn plane(&self, plane: PlaneAndSize) -> Result<(f64, f64), DesignError> {
        let inclination_ok = |i: Angle| i.radians() > 0.0 && i.radians() < core::f64::consts::PI;
        // (a, i) → the next (a, i); the fixed point is settled when a step moves neither by more
        // than a few ulps
        let settle =
            |mut a: f64, mut i: f64, step: &dyn Fn(f64, f64) -> Result<(f64, f64), DesignError>| {
                for _ in 0..DESIGN_STEPS {
                    let (a1, i1) = step(a, i)?;
                    let still = (a1 - a).abs() <= 4.0 * f64::EPSILON * a1
                        && (i1 - i).abs() <= 4.0 * f64::EPSILON;
                    (a, i) = (a1, i1);
                    if still {
                        return Ok((a, i));
                    }
                }
                Err(DesignError::NoConvergence)
            };
        match plane {
            PlaneAndSize::SunSynchronousRepeat { revolutions, days } => {
                let q = repeat_ratio(revolutions, days)?;
                let a = self.axis(q * (self.rotation_rate - SUN_SYNCHRONOUS_NODE_RATE));
                settle(a, self.sso_start(a)?, &|a, i| {
                    let a1 = self.repeat_step(a, i, q, Some(SUN_SYNCHRONOUS_NODE_RATE))?;
                    Ok((a1, self.sso_step(a1, i)?))
                })
            }
            PlaneAndSize::SunSynchronous { semi_major_axis: a } => {
                if !positive(a) {
                    return Err(DesignError::BadInput);
                }
                settle(a, self.sso_start(a)?, &|a, i| Ok((a, self.sso_step(a, i)?)))
            }
            PlaneAndSize::Repeat {
                revolutions,
                days,
                inclination,
            } => {
                let q = repeat_ratio(revolutions, days)?;
                if !inclination_ok(inclination) {
                    return Err(DesignError::BadInput);
                }
                let a = self.axis(q * self.rotation_rate);
                settle(a, inclination.radians(), &|a, i| {
                    Ok((self.repeat_step(a, i, q, None)?, i))
                })
            }
            PlaneAndSize::Given {
                semi_major_axis,
                inclination,
            } => {
                if !(positive(semi_major_axis) && inclination_ok(inclination)) {
                    return Err(DesignError::BadInput);
                }
                Ok((semi_major_axis, inclination.radians()))
            }
        }
    }
}

/// `revolutions/days` for a coprime pair of positive counts.
fn repeat_ratio(revolutions: u32, days: u32) -> Result<f64, DesignError> {
    let (mut x, mut y) = (revolutions, days);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    if revolutions == 0 || days == 0 || x != 1 {
        return Err(DesignError::BadRepeat { revolutions, days });
    }
    Ok(f64::from(revolutions) / f64::from(days))
}

#[cfg(test)]
mod tests {
    // Goldens are kept at the precision the CAS produced them; they are not f64 literals typed
    // by hand, and truncating them would be discarding the oracle's digits.
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::excessive_precision)]
    use super::*;
    use crate::keplerian::KeplerianElements;

    // WGS 84 geometry and EGM96's zonals (derivations/binding_defaults.mac).
    const RE: f64 = 6_378_137.0;
    const MU: f64 = 3.986_004_418e14;
    const J2: f64 = 1.082_626_68e-3;
    const J3: f64 = -2.532_656_49e-6;
    const EARTH_RATE: f64 = 7.292_115_146_7e-5;

    #[test]
    fn sun_synchronous_low_orbit_is_near_ninety_eight_degrees() {
        let a = RE + 700_000.0;
        let i = sun_synchronous_inclination(a, 0.0, MU, RE, J2, SUN_SYNCHRONOUS_NODE_RATE)
            .expect("a Sun-synchronous inclination exists in low orbit");
        let deg = i.radians().to_degrees();
        assert!((97.5..98.7).contains(&deg), "i = {deg}°");
    }

    #[test]
    fn sun_synchronous_returns_none_when_the_orbit_is_too_high() {
        // A geosynchronous-radius orbit is far too slow for J2 to precess the node a full turn a year.
        assert!(
            sun_synchronous_inclination(42_164_000.0, 0.0, MU, RE, J2, SUN_SYNCHRONOUS_NODE_RATE)
                .is_none()
        );
    }

    #[test]
    fn repeat_ground_track_closes_the_resonance_it_solves() {
        // Landsat-8: 233 revolutions in 16 days, Sun-synchronous.
        let (revs, days) = (233u32, 16u32);
        let a = repeat_ground_track_sma(
            revs,
            days,
            0.0,
            Angle::from_radians(98.2_f64.to_radians()),
            MU,
            RE,
            J2,
            EARTH_RATE,
        );
        assert!((7.0e6..7.2e6).contains(&a), "a = {a}"); // ~705 km altitude
        // The solved a must satisfy Ṁ+ω̇ = (revs/days)(ω⊕ − Ω̇).
        let kep = KeplerianElements {
            semi_major_axis: a,
            eccentricity: 0.0,
            inclination: Angle::from_radians(98.2_f64.to_radians()),
            raan: Angle::from_radians(0.0),
            arg_periapsis: Angle::from_radians(0.0),
            true_anomaly: Angle::from_radians(0.0),
            mu: MU,
        };
        let lhs = kep.draconitic_mean_motion(RE, J2);
        let rhs =
            (f64::from(revs) / f64::from(days)) * (EARTH_RATE - kep.nodal_regression_rate(RE, J2));
        assert!(
            (lhs - rhs).abs() < 1e-11 * rhs,
            "resonance residual {}",
            lhs - rhs
        );
    }

    #[test]
    fn frozen_eccentricity_is_the_small_positive_j3_over_j2_value() {
        let a = RE + 700_000.0;
        let e = frozen_eccentricity(a, Angle::from_radians(98.0_f64.to_radians()), RE, J2, J3);
        assert!((0.8e-3..1.3e-3).contains(&e), "e_frozen = {e}");
    }

    fn at(a: f64, e: f64, i: Angle) -> KeplerianElements {
        KeplerianElements {
            semi_major_axis: a,
            eccentricity: e,
            inclination: i,
            raan: Angle::from_radians(0.0),
            arg_periapsis: Angle::from_radians(0.0),
            true_anomaly: Angle::from_radians(0.0),
            mu: MU,
        }
    }

    /// Every Sun-synchronous case above runs at `e = 0`, where the semi-latus rectum `p = a(1 − e²)`
    /// collapses to `a` and can be computed any way at all. At a real eccentricity it cannot: invert
    /// the node rate and read it back through `nodal_regression_rate`, whose closed form is derived
    /// independently in `derivations/j2_secular_rates.mac`.
    #[test]
    fn the_sun_synchronous_inclination_reproduces_the_node_rate_it_was_given() {
        for &e in &[0.0, 0.01, 0.2] {
            for &alt in &[600_000.0, 900_000.0] {
                let a = RE + alt;
                let i = sun_synchronous_inclination(a, e, MU, RE, J2, SUN_SYNCHRONOUS_NODE_RATE)
                    .expect("a Sun-synchronous inclination exists in low orbit");
                let got = at(a, e, i).nodal_regression_rate(RE, J2);
                let rel = (got - SUN_SYNCHRONOUS_NODE_RATE).abs() / SUN_SYNCHRONOUS_NODE_RATE;
                assert!(rel < 1e-14, "e={e}, alt={alt}: node rate off by {rel:.3e}");
            }
        }
    }

    /// The domain test is `|cos i| > 1`, not `≥`: the node rate an equatorial orbit delivers is the
    /// fastest J₂ can produce, and it is attainable — it must be answered, not refused. Unlike the
    /// float ties elsewhere in this crate the boundary is constructible, since `x/x` is exactly one
    /// for every finite non-zero `x`, so this is the edge of the stated domain and not a
    /// measure-zero coincidence.
    #[test]
    fn the_fastest_attainable_node_rate_is_inside_the_domain() {
        let (a, e) = (RE + 700_000.0, 0.1);
        let n = libm::sqrt(MU / (a * a * a));
        let p = a * (1.0 - e * e);
        let fastest = 1.5 * n * J2 * (RE / p) * (RE / p);

        let i = sun_synchronous_inclination(a, e, MU, RE, J2, -fastest)
            .expect("the equatorial orbit delivers exactly this node rate");
        assert!(
            i.radians() == 0.0,
            "the boundary solution is equatorial, not {}",
            i.degrees()
        );
        assert!(
            sun_synchronous_inclination(a, e, MU, RE, J2, -fastest * 1.000_000_1).is_none(),
            "no orbit regresses its node faster than the equatorial one"
        );
    }

    /// As above for the repeat-ground-track fixed point: at `e = 0` the `√(1−e²)` that weights the
    /// `Ṁ` correction against the `ω̇` one is exactly 1, and the resonance closes whatever it is.
    #[test]
    fn the_repeat_ground_track_closes_the_resonance_at_a_real_eccentricity() {
        let (revs, days) = (233u32, 16u32);
        let inc = Angle::from_radians(98.2_f64.to_radians());
        for &e in &[0.001, 0.05, 0.1] {
            let a = repeat_ground_track_sma(revs, days, e, inc, MU, RE, J2, EARTH_RATE);
            let kep = at(a, e, inc);
            let lhs = kep.draconitic_mean_motion(RE, J2);
            let rhs = (f64::from(revs) / f64::from(days))
                * (EARTH_RATE - kep.nodal_regression_rate(RE, J2));
            let rel = (lhs - rhs).abs() / rhs;
            assert!(rel < 1e-14, "e={e}: resonance residual {rel:.3e}");
        }
    }

    // e_frozen from derivations/j2_secular_rates.mac, which solves ω̇ = 0 at ω = 90° for the summed
    // J₂ + J₃ disturbing function; 40 significant digits. Columns: a (m), i (deg), e_frozen.
    const GOLDEN_FROZEN: [(f64, f64, f64); 4] = [
        (
            7_078_137.0,
            98.0,
            0.001_043_746_958_193_976_106_791_028_075_566_694_121_477,
        ),
        (
            7_078_137.0,
            30.0,
            0.000_527_002_228_558_357_235_359_871_792_904_343_856_050_5,
        ),
        (
            7_078_137.0,
            145.0,
            0.000_604_552_120_411_124_072_096_345_029_704_494_314_684_9,
        ),
        (
            26_560_000.0,
            63.4,
            0.000_251_157_285_032_199_728_785_912_718_754_494_068_118_5,
        ),
    ];

    /// (G2) The frozen eccentricity against the root of `ω̇ = 0` at `ω = 90°` that
    /// `derivations/j2_secular_rates.mac` solves for the summed `J₂ + J₃` disturbing function.
    ///
    /// The frozen eccentricity is asserted above only to lie in a band two hundred times wider than
    /// the value's own precision, which admits a 23 % error in the `Rₑ/a` factor and a 2 % one in
    /// `sin i`. The CAS derivation pins it instead.
    #[test]
    fn the_frozen_eccentricity_matches_the_solved_j2_j3_balance() {
        for (a, i_deg, want) in GOLDEN_FROZEN {
            let got = frozen_eccentricity(a, Angle::from_degrees(i_deg), RE, J2, J3);
            let rel = (got - want).abs() / want;
            assert!(rel < 5e-15, "a={a}, i={i_deg}°: e_frozen off by {rel:.3e}");
        }
    }

    // The repeat-ground-track semi-major axis as the root of `Ṁ + ω̇ = (revs/days)(ω⊕ − Ω̇)`, found by
    // bisection on the rates themselves in derivations/design_orbit.mac and by PARI's `solve` in
    // derivations/design_orbit.gp, agreeing to 1.5e-40. Columns: revs, days, e, i (rad), a (m).
    const GOLDEN_RGT: [(u32, u32, f64, f64, f64); 7] = [
        (
            233,
            16,
            0.0,
            1.713_867_187_5,
            7_077_740.718_304_228_457_322_960_926_755_511_792_865,
        ),
        (
            233,
            16,
            0.000_976_562_5,
            1.713_867_187_5,
            7_077_740.733_383_850_964_951_490_328_493_072_397_903,
        ),
        (
            233,
            16,
            0.0625,
            1.713_867_187_5,
            7_077_802.863_724_393_745_586_247_823_771_917_425_021,
        ),
        (
            233,
            16,
            0.125,
            1.713_867_187_5,
            7_077_993.951_498_357_218_928_617_346_359_076_227_893,
        ),
        (
            15,
            1,
            0.0,
            0.75,
            6_868_598.118_923_256_556_684_730_974_066_775_492_612,
        ),
        (
            43,
            3,
            0.0,
            1.700_195_312_5,
            7_151_347.576_037_380_331_300_768_835_620_952_423_845,
        ),
        (
            2,
            1,
            0.718_75,
            1.106_445_312_5,
            26_554_431.496_738_372_523_311_920_194_193_028_389_05,
        ),
    ];

    /// (G2) The repeat-ground-track solver returns the root of the resonance that defines it, solved
    /// at 40 digits by bisection on the `J₂` rates — not by the `n = qω⊕/(C + qD)` fixed point the
    /// solver iterates, which `derivations/design_orbit.mac` shows closes the same resonance.
    ///
    /// The bound is 4 ulps relative: the last step is `a = ∛(μ/n²)`, whose two roundings and one cube
    /// root are all that should be left once the fixed point has converged. Sun-synchronous Landsat
    /// at four eccentricities, a 15-revolution daily repeat, a 43-in-3, and a Molniya-like 2-per-day.
    #[test]
    fn the_repeat_ground_track_axis_is_the_root_of_the_resonance() {
        let mut worst = 0.0_f64;
        for (revs, days, e, i, want) in GOLDEN_RGT {
            let got = repeat_ground_track_sma(
                revs,
                days,
                e,
                Angle::from_radians(i),
                MU,
                RE,
                J2,
                EARTH_RATE,
            );
            let ulps = (got - want).abs() / (want * f64::EPSILON);
            assert!(
                ulps <= 4.0,
                "{revs}/{days}, e={e}: a = {got} is {ulps:.2} ulp from {want}"
            );
            worst = worst.max(ulps);
        }
        std::eprintln!("repeat ground track vs the 40-digit root: worst {worst:.2} ulp");
    }

    // acos(−Ω̇☉ / (3/2 n J₂ (Rₑ/p)²)) at 40 digits, design_orbit.mac and design_orbit.gp agreeing
    // to 2.2e-40, with Ω̇☉ = 2π/(365.2422 · 86400 s) exactly. Columns: altitude (m), e, i (rad).
    const GOLDEN_SSO: [(f64, f64, f64); 5] = [
        (
            300_000.0,
            0.0,
            1.687_244_913_105_786_831_811_427_295_084_030_264_679,
        ),
        (
            600_000.0,
            0.0,
            1.706_716_801_071_948_569_342_336_811_167_370_340_927,
        ),
        (
            600_000.0,
            0.007_812_5,
            1.706_700_106_810_268_414_267_368_064_116_952_871_387,
        ),
        (
            900_000.0,
            0.203_125,
            1.715_623_680_818_809_792_688_484_998_300_690_713_182,
        ),
        (
            5_000_000.0,
            0.0,
            2.418_979_587_254_147_953_576_282_926_677_113_868_961,
        ),
    ];

    /// (G2) The Sun-synchronous inclination is the root of `Ω̇(i) = Ω̇☉`, against the closed-form
    /// root at 40 digits.
    ///
    /// The bound is 8 ulps of `π` absolute: the root is `acos` of a quotient of a handful of
    /// roundings, `acos` amplifies the quotient's error by `1/sin i`, which is at most 1.5 here, and
    /// the rate constant itself is the double nearest `2π/(365.2422 · 86400)`.
    #[test]
    fn the_sun_synchronous_inclination_is_the_root_of_the_node_rate() {
        let mut worst = 0.0_f64;
        for (alt, e, want) in GOLDEN_SSO {
            let got =
                sun_synchronous_inclination(RE + alt, e, MU, RE, J2, SUN_SYNCHRONOUS_NODE_RATE)
                    .expect("each golden row has a Sun-synchronous inclination")
                    .radians();
            let ulps = (got - want).abs() / (core::f64::consts::PI * f64::EPSILON);
            assert!(
                ulps <= 8.0,
                "alt={alt}, e={e}: i = {got} is {ulps:.2} ulp of π from {want}"
            );
            worst = worst.max(ulps);
        }
        std::eprintln!(
            "Sun-synchronous inclination vs the 40-digit root: worst {worst:.2} ulp of π"
        );
    }

    /// (G3) The critical inclination is `acos(1/√5)`, where `derivations/design_orbit.mac` shows
    /// `ω̇ ∝ 5 cos²i − 1` vanishes, against its 40-digit value from `derivations/design_orbit.gp`,
    /// to 1 ulp.
    #[test]
    fn the_critical_inclination_is_acos_of_one_over_root_five() {
        let want = 1.107_148_717_794_090_503_017_065_460_178_537_040_070;
        let got = critical_inclination().radians();
        let ulps = (got - want).abs() / (want * f64::EPSILON);
        assert!(
            ulps <= 1.0,
            "critical inclination {got} is {ulps:.2} ulp from {want}"
        );
    }

    // ---- design_mean_orbit (plan 18 Ф31.H) ----

    /// EGM96's `J₄`, `J₅` (the bindings' defaults) and `J₆ = −√13·C̄₆₀`, `C̄₆₀ = −0.149957994714e-6`.
    const J4: f64 = -1.619_621_59e-6;
    const J5: f64 = -2.272_960_83e-7;
    const J6: f64 = 5.406_812_391_07e-7;

    fn earth() -> ZonalEarth {
        ZonalEarth {
            mu: MU,
            re: RE,
            j: [J2, J3, J4, J5, J6],
            rotation_rate: EARTH_RATE,
        }
    }

    /// `(a, e, i, ω)` of [`eh_cases`], by `derivations/orbit_design_eh.gp`: the conditions solved
    /// on the theory's rates by PARI's bracketing root finder at 50 digits, nearest doubles. Where
    /// `i` or `ω` is an input the row carries it, and the case reads it from there.
    #[expect(
        clippy::unreadable_literal,
        clippy::approx_constant,
        reason = "the second engine's rows verbatim, which the .gp finds by text; ω = π/2 is its \
                  frozen argument printed as a double"
    )]
    #[rustfmt::skip]
    const EH_ROWS: [(f64, f64, f64, f64); 6] = [
        (7.07773830590781e6, 1.1198316628135967e-3, 1.7139881762668108e0, 1.5707963267948966e0),
        (7.164273876253454e6, 1.1018016548796955e-3, 1.7202494411390115e0, 1.5707963267948966e0),
        (7.078137e6, 1.1197477305987717e-3, 1.7140165767693725e0, 1.5707963267948966e0),
        (6.7222907618263e6, 5e-4, 9.005898940290741e-1, 5.235987755982988e-1),
        (7.178137e6, 9.043316886267716e-4, 1.2217304763960306e0, 1.5707963267948966e0),
        (7.085054463546739e6, 6.765695322338665e-4, 6.981317007977318e-1, 1.5707963267948966e0),
    ];

    fn eh_cases() -> [(PlaneAndSize, EccentricityVector); 6] {
        let angle = Angle::from_radians;
        [
            (
                PlaneAndSize::SunSynchronousRepeat {
                    revolutions: 233,
                    days: 16,
                },
                EccentricityVector::Frozen,
            ),
            (
                PlaneAndSize::SunSynchronousRepeat {
                    revolutions: 143,
                    days: 10,
                },
                EccentricityVector::Frozen,
            ),
            (
                PlaneAndSize::SunSynchronous {
                    semi_major_axis: RE + 700e3,
                },
                EccentricityVector::Frozen,
            ),
            (
                PlaneAndSize::Repeat {
                    revolutions: 31,
                    days: 2,
                    inclination: angle(EH_ROWS[3].2),
                },
                EccentricityVector::Given {
                    eccentricity: 5e-4,
                    arg_perigee: angle(EH_ROWS[3].3),
                },
            ),
            (
                PlaneAndSize::Given {
                    semi_major_axis: RE + 800e3,
                    inclination: angle(EH_ROWS[4].2),
                },
                EccentricityVector::Frozen,
            ),
            (
                PlaneAndSize::Repeat {
                    revolutions: 43,
                    days: 3,
                    inclination: angle(EH_ROWS[5].2),
                },
                EccentricityVector::Frozen,
            ),
        ]
    }

    /// (G2) Each design is the second engine's root: Landsat 8's 233/16 and Sentinel-2's 143/10
    /// Sun-synchronous repeats, Sun-synchronous at 700 km, two repeats off it, and a given plane,
    /// frozen but for one.
    #[test]
    fn the_designs_are_the_second_engines_roots() {
        let (mut worst_a, mut worst_e, mut worst_i) = (0.0_f64, 0.0_f64, 0.0_f64);
        for ((plane, ecc), (a, e, i, w)) in eh_cases().into_iter().zip(EH_ROWS) {
            let d = design_mean_orbit(plane, ecc, &earth()).expect("each case has an orbit");
            worst_a = worst_a.max((d.semi_major_axis - a).abs() / a);
            worst_e = worst_e.max((d.eccentricity - e).abs() / e);
            worst_i = worst_i.max((d.inclination.radians() - i).abs());
            assert_eq!(d.arg_perigee.radians(), w, "{plane:?}");
        }
        // measured: a 1 ulp, i 1 ulp, e 5 ulp (eps2/(1 − eps1) after the rates' own rounding)
        assert!(
            worst_a <= 4.0 * f64::EPSILON
                && worst_e <= 16.0 * f64::EPSILON
                && worst_i <= 4.0 * f64::EPSILON,
            "a {worst_a:e}, e {worst_e:e}, i {worst_i:e}"
        );
    }

    /// (G2) The conditions hold on the theory's own rates at the answer: `Ω̇ = n☉`,
    /// `α̇ = (N_p/N_d)(ω⊕ − Ω̇)`, and the frozen eccentricity vector does not turn, where the
    /// theory's centre `(0, eps2)` would, by `eps1·eps2` (`−1.6·10⁻⁸` at 700 km).
    #[test]
    fn the_conditions_hold_on_the_theorys_rates() {
        let ck0 = [0.0, 0.0, -J2, -J3, -J4, -J5, -J6];
        for (plane, ecc) in eh_cases() {
            let d = design_mean_orbit(plane, ecc, &earth()).expect("each case has an orbit");
            let (a, i) = (d.semi_major_axis, d.inclination.radians());
            let r = crate::eckstein_hechler::secular_rates(a, d.eccentricity, i, MU, RE, ck0)
                .expect("inside the theory");
            assert_eq!((r.node, r.latitude), (d.node_rate, d.latitude_rate));
            let repeat = match plane {
                PlaneAndSize::SunSynchronousRepeat { revolutions, days }
                | PlaneAndSize::Repeat {
                    revolutions, days, ..
                } => Some(f64::from(revolutions) / f64::from(days)),
                _ => None,
            };
            if matches!(
                plane,
                PlaneAndSize::SunSynchronousRepeat { .. } | PlaneAndSize::SunSynchronous { .. }
            ) {
                assert!(
                    (r.node / SUN_SYNCHRONOUS_NODE_RATE - 1.0).abs() <= 4.0 * f64::EPSILON,
                    "{plane:?}"
                );
            }
            if let Some(q) = repeat {
                let closure = r.latitude / (q * (EARTH_RATE - r.node)) - 1.0;
                assert!(
                    closure.abs() <= 4.0 * f64::EPSILON,
                    "{plane:?}: {closure:e}"
                );
            }
            if ecc == EccentricityVector::Frozen {
                let ey = d.eccentricity * libm::sin(d.arg_perigee.radians());
                let (dx, dy) = r.eccentricity_rate(0.0, ey);
                let scale = (r.apsis * d.eccentricity).abs();
                assert!(
                    dx.abs() <= 4.0 * f64::EPSILON * scale && dy == 0.0,
                    "{plane:?}: {dx:e}"
                );
                let (cx, _) = r.eccentricity_rate(0.0, r.eps2);
                assert!(
                    cx.abs() >= 0.5 * (r.apsis * r.eps1 * r.eps2).abs(),
                    "{plane:?}: {cx:e}"
                );
            }
        }
    }

    /// The first-order helpers are the theory's leading terms: at 700 km `J₂²`, `J₄` and `J₆` move
    /// the Sun-synchronous inclination 0.018° (0.0066° of it `J₂²`, `orbit_design_eh.gp`), `J₅`
    /// moves the frozen eccentricity 7.3 % off `−(J₃/2J₂)(Rₑ/a) sin i` (the `J₂` ellipse `eps1`,
    /// `−1.4·10⁻⁵`, hardly at all), and Landsat 8's 233/16 axis is 17 m under the first-order one.
    #[test]
    fn the_first_order_helpers_are_the_theorys_leading_terms() {
        let a = RE + 700e3;
        let d = design_mean_orbit(
            PlaneAndSize::SunSynchronous { semi_major_axis: a },
            EccentricityVector::Frozen,
            &earth(),
        )
        .expect("700 km is Sun-synchronous");
        let first = sun_synchronous_inclination(a, 0.0, MU, RE, J2, SUN_SYNCHRONOUS_NODE_RATE)
            .expect("exists");
        let di = (d.inclination.radians() - first.radians()).to_degrees();
        assert!((0.017..0.019).contains(&di), "{di}°");
        let e1 = frozen_eccentricity(a, d.inclination, RE, J2, J3);
        let rel = d.eccentricity / e1 - 1.0;
        assert!((0.072..0.074).contains(&rel), "{rel}");
        let rgt = repeat_ground_track_sma(233, 16, 0.0, d.inclination, MU, RE, J2, EARTH_RATE);
        let landsat = design_mean_orbit(
            PlaneAndSize::SunSynchronousRepeat {
                revolutions: 233,
                days: 16,
            },
            EccentricityVector::Frozen,
            &earth(),
        )
        .expect("Landsat 8 has an orbit");
        let da = landsat.semi_major_axis - rgt;
        assert!((-18.0..-16.0).contains(&da), "{da} m");
    }

    #[test]
    fn malformed_conditions_are_refused_by_name() {
        let angle = Angle::from_radians;
        let frozen = EccentricityVector::Frozen;
        let run = |plane, ecc| design_mean_orbit(plane, ecc, &earth());
        let bad = DesignError::BadInput;
        for e in [
            ZonalEarth {
                mu: f64::NAN,
                ..earth()
            },
            ZonalEarth { re: 0.0, ..earth() },
            ZonalEarth {
                rotation_rate: -1.0,
                ..earth()
            },
            ZonalEarth {
                j: [0.0, J3, J4, J5, J6],
                ..earth()
            },
            ZonalEarth {
                j: [J2, f64::INFINITY, J4, J5, J6],
                ..earth()
            },
        ] {
            let plane = PlaneAndSize::SunSynchronous {
                semi_major_axis: RE + 700e3,
            };
            assert_eq!(design_mean_orbit(plane, frozen, &e), Err(bad));
        }
        assert_eq!(
            run(
                PlaneAndSize::SunSynchronous {
                    semi_major_axis: f64::NAN
                },
                frozen
            ),
            Err(bad)
        );
        assert_eq!(
            run(
                PlaneAndSize::Given {
                    semi_major_axis: -7e6,
                    inclination: angle(1.0)
                },
                frozen
            ),
            Err(bad)
        );
        for i in [0.0, core::f64::consts::PI, f64::NAN] {
            let plane = PlaneAndSize::Repeat {
                revolutions: 15,
                days: 1,
                inclination: angle(i),
            };
            assert_eq!(run(plane, frozen), Err(bad), "{i}");
        }
        let given = PlaneAndSize::Given {
            semi_major_axis: RE + 700e3,
            inclination: angle(1.7),
        };
        for (e, w) in [(-1e-3, 0.0), (f64::NAN, 0.0), (1e-3, f64::INFINITY)] {
            let ecc = EccentricityVector::Given {
                eccentricity: e,
                arg_perigee: angle(w),
            };
            assert_eq!(run(given, ecc), Err(bad), "{e}, {w}");
        }
        for (revolutions, days) in [(0, 1), (14, 0), (466, 32)] {
            assert_eq!(
                run(
                    PlaneAndSize::SunSynchronousRepeat { revolutions, days },
                    frozen
                ),
                Err(DesignError::BadRepeat { revolutions, days })
            );
        }
    }

    #[test]
    fn orbits_outside_the_physics_or_the_theory_are_refused_by_name() {
        let angle = Angle::from_radians;
        let frozen = EccentricityVector::Frozen;
        let run = |plane, ecc| design_mean_orbit(plane, ecc, &earth());
        // too high for J₂ to turn the node once a year: geosynchronous, and a one-a-day repeat
        assert_eq!(
            run(
                PlaneAndSize::SunSynchronous {
                    semi_major_axis: 42_164e3
                },
                frozen
            ),
            Err(DesignError::NoSunSynchronousInclination {
                semi_major_axis: 42_164e3
            })
        );
        assert!(matches!(
            run(
                PlaneAndSize::SunSynchronousRepeat {
                    revolutions: 1,
                    days: 1
                },
                frozen
            ),
            Err(DesignError::NoSunSynchronousInclination { .. })
        ));
        // where the theory does not hold: the Sun-synchronous axis whose inclination is critical
        // (9 813 467 m, orbit_design_eh.gp), a critical repeat, an equatorial one, e > 0.1
        assert!(matches!(
            run(
                PlaneAndSize::SunSynchronous {
                    semi_major_axis: 9_813_467.0
                },
                frozen
            ),
            Err(DesignError::OutsideTheory(
                EcksteinHechlerError::AlmostCriticallyInclined { .. }
            ))
        ));
        let critical = PlaneAndSize::Repeat {
            revolutions: 14,
            days: 1,
            inclination: critical_inclination(),
        };
        assert!(matches!(
            run(critical, frozen),
            Err(DesignError::OutsideTheory(
                EcksteinHechlerError::AlmostCriticallyInclined { .. }
            ))
        ));
        let equatorial = PlaneAndSize::Repeat {
            revolutions: 14,
            days: 1,
            inclination: angle(1e-6),
        };
        assert!(matches!(
            run(equatorial, frozen),
            Err(DesignError::OutsideTheory(
                EcksteinHechlerError::AlmostEquatorial { .. }
            ))
        ));
        let ecc = EccentricityVector::Given {
            eccentricity: 0.2,
            arg_perigee: angle(0.0),
        };
        assert!(matches!(
            run(
                PlaneAndSize::Given {
                    semi_major_axis: 2.0 * RE,
                    inclination: angle(1.7)
                },
                ecc
            ),
            Err(DesignError::OutsideTheory(
                EcksteinHechlerError::TooLargeEccentricity { .. }
            ))
        ));
        // below the surface: eighteen revolutions a day, and a perigee 300 km under the ground
        assert!(matches!(
            run(
                PlaneAndSize::Repeat {
                    revolutions: 18,
                    days: 1,
                    inclination: angle(1.7)
                },
                frozen
            ),
            Err(DesignError::BelowSurface { .. })
        ));
        let ecc = EccentricityVector::Given {
            eccentricity: 0.05,
            arg_perigee: angle(0.0),
        };
        assert!(matches!(
            run(
                PlaneAndSize::Given {
                    semi_major_axis: RE + 200e3,
                    inclination: angle(1.7)
                },
                ecc
            ),
            Err(DesignError::BelowSurface { .. })
        ));
    }
}
