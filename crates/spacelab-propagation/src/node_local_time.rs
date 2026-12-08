//! The local time of the ascending node, and how the Sun moves it (plan 18 Ф31.H).
//!
//! **The local time.** The mean local solar time at the ascending node is
//! `12 h + ψ/15°`, `ψ = Ω − L` the node's angle east of the fictitious mean Sun, whose right
//! ascension is the Sun's mean longitude `L` ([`AnalyticSun::mean_longitude`]). Both are on the
//! mean equator and equinox **of date**: [`local_time_of_node`] takes the plane as the J2000
//! `(Ω, i)` that [`crate::eclipse::CircularOrbit`] and the ephemerides use, finds its node on the
//! equator of date by the pole of date (`ephemeris::j2000_from_of_date`, as `eclipse.rs` does), and
//! measures `ψ` from the mean Sun there. On the J2000 equinox the node would be off by the
//! precession since 2000, `0.35°` or 1.4 min of local time in 2025. [`raan_for_local_time`] inverts
//! it.
//!
//! **The drift.** A Sun-synchronous orbit holds `ψ` only to first order. The Sun's quadrupole,
//! averaged over the circular orbit and over the year with the node following the mean Sun, turns
//! the inclination at
//!
//! `di/dt = K·sin 2ψ`, `K = (3 n☉² / 16 n)·sin i·(1 + cos ε)²`,
//!
//! `n` the mean motion, `n☉` the Sun's, `ε` the obliquity; the node answers through the `J₂` rate,
//! `ψ' = D·(i − i₀)` with `D = ∂Ω̇/∂i = (3/2)·n·J₂·(Rₑ/a)²·sin i`. So `ψ'' = D·K·sin 2ψ`: a pendulum
//! in `2ψ` whose stable points are `ψ = ±90°` (06:00 and 18:00, a dawn–dusk orbit) and whose
//! unstable point is `ψ = 0` (noon), so the local time drifts **away from noon**. Released at rest
//! from `ψ₀`, the first years are the parabola `ψ₀ + D·K·sin 2ψ₀·t²/2` ([`NodeDrift::parabola`]),
//! the next term `(DK)²·sin 4ψ₀·t⁴/24`. The whole motion ([`NodeDrift::pendulum`]) is, with
//! `χ = ψ − ψₛ` from the nearer stable point `ψₛ`, `u = √(2DK)·t`, `k = sin χ₀`, `k' = cos χ₀`,
//!
//! `χ(t) = atan2(k·cn(u | k²), k')`, `i − i₀ = −√(2DK)·k·k'·sn/dn / D`,
//!
//! the Jacobi functions by the arithmetic–geometric mean (Abramowitz & Stegun 16.4). It reaches the
//! stable point after the quarter period `K(k²)/√(2DK)` ([`NodeDrift::time_to_stable_point`]).
//!
//! At 700 km (`i = 98.188°`) the largest rate is `0.046133°` per year, at 09:00 or 15:00, and the
//! local time moves 36.1 min in three years there (36.3 by the parabola); 26.6 min at 10:30 (25.6 by
//! the parabola, which drops the `t⁴` term `sin 4ψ₀` keeps there); none at first order at 06:00,
//! 12:00 or 18:00. The pendulum's period at 700 km is 23.7 years.
//!
//! What the drift leaves out, and so what `tests/node_local_time.rs` states as the bound of its DSST
//! check: the Sun's own yearly node rate, the Moon's (which has no yearly inclination drift, the
//! node not being locked to it), the once- and twice-a-year terms of both and the Moon's month
//! terms, the first order of the Sun's eccentricity, and the `J₂²` terms of `D` and `n`, which are
//! relative `O(J₂)`. `i₀` is the Sun-synchronous inclination of the **mean**: an orbit set to it at
//! an instant carries the Sun's and the Moon's periodic terms there, up to `5·10⁻⁵` rad at 700 km,
//! and drifts linearly by `D` times that, 1.6 min in three years.
//!
//! Derived in `derivations/node_local_time.mac`: the orbit mean of the quadrupole, Lagrange's
//! equations on the circle, the yearly mean by two routes (integration, and three harmonics of
//! which only the constant survives), the Sun's and the Moon's yearly node rates, the eccentricity's
//! first order, the pair, its energy, its stable and unstable points, the series to `t¹⁰`, the
//! Jacobi solution (its residual, rate, energy and start), and the numbers at 700 km above, by
//! Maxima's own Jacobi functions at 40 digits. `derivations/node_local_time.gp`
//! recomputes the numbers at 50 digits and solves the pendulum by quadrature of its energy
//! integral, which shares nothing with the Jacobi functions; it writes the rows the tests hold the
//! code to.
//!
//! # Example
//!
//! [`raan_for_local_time`] inverts [`local_time_of_node`]: the node it returns for 10:30 reads
//! 10:30. A node under the mean Sun (`ψ = 0`) is at noon.
//!
//! ```
//! use spacelab_propagation::ephemeris::AnalyticSun;
//! use spacelab_propagation::node_local_time::{
//!     local_time_from_angle, local_time_of_node, raan_for_local_time,
//! };
//!
//! let sun = AnalyticSun { epoch_j2000_seconds: 26.0 * 365.25 * 86_400.0 }; // early 2026
//! let inc = 98.19_f64.to_radians();
//! let raan = raan_for_local_time(10.5, inc, sun, 0.0)?;
//! assert!((local_time_of_node(raan, inc, sun, 0.0)? - 10.5).abs() < 1e-10);
//! assert_eq!(local_time_from_angle(0.0), 12.0);
//! # Ok::<(), spacelab_propagation::node_local_time::NodeTimeError>(())
//! ```

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use libm::{asin, atan2, cos, fabs, round, sin, sqrt};

use crate::ephemeris::{AnalyticSun, j2000_from_of_date};

/// Seconds in a Julian century.
const JULIAN_CENTURY: f64 = 36_525.0 * 86_400.0;
/// Steps [`raan_for_local_time`] takes before it reports no convergence.
const RAAN_STEPS: usize = 32;
/// Halvings the arithmetic–geometric mean may take; from `k' = 10⁻³⁰⁸` it needs fewer than 20.
const AGM_STEPS: usize = 40;

/// Why a local time or a drift was not computed: input outside the model's domain is refused, never
/// answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NodeTimeError {
    /// The node is not finite, the inclination is outside `[0, π]`, or the plane is the equator of
    /// date and has no node.
    BadPlane,
    /// An instant, an angle or a local time is not finite.
    BadInput,
    /// An instant is more than a Julian century from J2000, where [`AnalyticSun`] was not measured.
    OutsideSunSpan,
    /// A drift amplitude or slope is not finite and positive, or the orbit given to
    /// [`NodeDrift::j2`] is outside its domain (`a`, `μ`, `Rₑ`, `J₂` not finite and positive, `i`
    /// not in `(0, π)`, `n☉` not finite and non-zero, `ε` not in `[0, π)`).
    BadDrift,
    /// [`raan_for_local_time`] did not settle: a plane so near the equator that its node of date
    /// moves faster than its J2000 node.
    NoConvergence,
}

impl core::fmt::Display for NodeTimeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::BadPlane => {
                "the node is not finite, the inclination is not in [0, pi], or the plane has no node"
            }
            Self::BadInput => "an instant, an angle or a local time is not finite",
            Self::OutsideSunSpan => "an instant is more than a Julian century from J2000",
            Self::BadDrift => "a drift parameter is outside its domain",
            Self::NoConvergence => "the node for the local time did not settle",
        })
    }
}

impl core::error::Error for NodeTimeError {}

/// `ψ = Ω − L`, the angle of the ascending node east of the mean Sun on the equator of date,
/// radians in `(−π, π]`, for the plane with J2000 node `raan` and inclination `inclination`
/// (radians) at `t` seconds past `sun`'s epoch (module docs).
///
/// # Errors
/// [`NodeTimeError::BadPlane`], [`NodeTimeError::BadInput`] for a `t` that is not finite, and
/// [`NodeTimeError::OutsideSunSpan`].
pub fn node_angle_from_mean_sun(
    raan: f64,
    inclination: f64,
    sun: AnalyticSun,
    t: f64,
) -> Result<f64, NodeTimeError> {
    if !(raan.is_finite() && (0.0..=PI).contains(&inclination)) {
        return Err(NodeTimeError::BadPlane);
    }
    if !(t.is_finite() && sun.epoch_j2000_seconds.is_finite()) {
        return Err(NodeTimeError::BadInput);
    }
    let tc = (sun.epoch_j2000_seconds + t) / JULIAN_CENTURY;
    if fabs(tc) > 1.0 {
        return Err(NodeTimeError::OutsideSunSpan);
    }
    let pole = j2000_from_of_date(tc, [0.0, 0.0, 1.0]);
    let (si, ci) = (sin(inclination), cos(inclination));
    let normal = [si * sin(raan), -si * cos(raan), ci];
    // pole × normal points along the ascending node on the equator of date.
    let node = cross(pole, normal);
    if dot(node, node) == 0.0 {
        return Err(NodeTimeError::BadPlane);
    }
    let l = sun.mean_longitude(t);
    let mean_sun = j2000_from_of_date(tc, [cos(l), sin(l), 0.0]);
    Ok(atan2(dot(pole, cross(mean_sun, node)), dot(mean_sun, node)))
}

/// The mean local solar time of the ascending node, hours in `[0, 24)`: `12 h + ψ/15°` with `ψ`
/// from [`node_angle_from_mean_sun`].
///
/// # Errors
/// As [`node_angle_from_mean_sun`].
pub fn local_time_of_node(
    raan: f64,
    inclination: f64,
    sun: AnalyticSun,
    t: f64,
) -> Result<f64, NodeTimeError> {
    node_angle_from_mean_sun(raan, inclination, sun, t).map(local_time_from_angle)
}

/// The local time, hours in `[0, 24)`, of a node at `psi` radians east of the mean Sun.
#[must_use]
pub fn local_time_from_angle(psi: f64) -> f64 {
    let hours = 12.0 + psi * (12.0 / PI);
    let wrapped = hours - 24.0 * libm::floor(hours / 24.0);
    // A tiny negative `hours` wraps to 24 exactly in floating point.
    if wrapped >= 24.0 { 0.0 } else { wrapped }
}

/// The angle east of the mean Sun, radians in `(−π, π]`, of a node at local time `hours`.
#[must_use]
pub fn angle_from_local_time(hours: f64) -> f64 {
    wrap((hours - 12.0) * (PI / 12.0))
}

/// The J2000 node, radians in `[0, 2π)`, of the plane of J2000 inclination `inclination` whose
/// ascending node has local time `hours` at `t` seconds past `sun`'s epoch: the fixed point of
/// `Ω ← Ω + (ψ_target − ψ(Ω))`, which moves by the precession's tilt of the node each step.
///
/// # Errors
/// [`NodeTimeError::BadInput`] for `hours` or `t` not finite, [`NodeTimeError::BadPlane`],
/// [`NodeTimeError::OutsideSunSpan`] and [`NodeTimeError::NoConvergence`].
pub fn raan_for_local_time(
    hours: f64,
    inclination: f64,
    sun: AnalyticSun,
    t: f64,
) -> Result<f64, NodeTimeError> {
    if !(hours.is_finite() && t.is_finite() && sun.epoch_j2000_seconds.is_finite()) {
        return Err(NodeTimeError::BadInput);
    }
    let target = angle_from_local_time(hours);
    // L is not reduced (166 rad in 2026), and a node that large has an ulp of 3e-14, above the
    // tolerance the steps must reach.
    let mut raan = wrap(sun.mean_longitude(t) + target);
    for _ in 0..RAAN_STEPS {
        let step = wrap(target - node_angle_from_mean_sun(raan, inclination, sun, t)?);
        raan += step;
        if fabs(step) <= 4.0 * f64::EPSILON * PI {
            let r = raan - TAU * libm::floor(raan / TAU);
            return Ok(if r >= TAU { 0.0 } else { r });
        }
    }
    Err(NodeTimeError::NoConvergence)
}

/// The secular motion of the node's local time under the Sun's tide (module docs): the yearly-mean
/// inclination rate `K·sin 2ψ` and the node's answer `D·(i − i₀)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeDrift {
    k: f64,
    d: f64,
}

/// Where the pendulum has carried the node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeState {
    /// `ψ`, radians east of the mean Sun, on the same turn as the `ψ₀` given.
    pub psi: f64,
    /// `i − i₀`, radians: how far the inclination has moved from the Sun-synchronous one.
    pub inclination_offset: f64,
}

impl NodeDrift {
    /// The drift with amplitude `K` (`inclination_rate_amplitude`, rad/s) and slope `D`
    /// (`node_rate_slope`, `∂Ω̇/∂i`, 1/s).
    ///
    /// # Errors
    /// [`NodeTimeError::BadDrift`] unless both are finite and positive.
    pub fn new(
        inclination_rate_amplitude: f64,
        node_rate_slope: f64,
    ) -> Result<Self, NodeTimeError> {
        let (k, d) = (inclination_rate_amplitude, node_rate_slope);
        if !(k.is_finite() && k > 0.0 && d.is_finite() && d > 0.0) {
            return Err(NodeTimeError::BadDrift);
        }
        Ok(Self { k, d })
    }

    /// The drift of a circular orbit of radius `semi_major_axis` and inclination `inclination`
    /// under `J₂` and the Sun: `n = √(μ/a³)`, `K = (3n☉²/16n)·sin i·(1 + cos ε)²`,
    /// `D = (3/2)·n·J₂·(Rₑ/a)²·sin i`, `n☉` the Sun's mean motion (the node rate the orbit holds)
    /// and `ε` the obliquity, radians.
    ///
    /// # Errors
    /// [`NodeTimeError::BadDrift`] outside the domain the enum names.
    pub fn j2(
        semi_major_axis: f64,
        inclination: f64,
        mu: f64,
        re: f64,
        j2: f64,
        sun_mean_motion: f64,
        obliquity: f64,
    ) -> Result<Self, NodeTimeError> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let inside = positive(semi_major_axis)
            && positive(mu)
            && positive(re)
            && positive(j2)
            && inclination > 0.0
            && inclination < PI
            && sun_mean_motion.is_finite()
            && sun_mean_motion != 0.0
            && (0.0..PI).contains(&obliquity);
        if !inside {
            return Err(NodeTimeError::BadDrift);
        }
        let a = semi_major_axis;
        let n = sqrt(mu / (a * a * a));
        let si = sin(inclination);
        let opc = 1.0 + cos(obliquity);
        let k = 3.0 * sun_mean_motion * sun_mean_motion / (16.0 * n) * si * opc * opc;
        let d = 1.5 * n * j2 * (re / a) * (re / a) * si;
        Self::new(k, d)
    }

    /// `K`, rad/s.
    #[must_use]
    pub fn inclination_rate_amplitude(&self) -> f64 {
        self.k
    }

    /// `D = ∂Ω̇/∂i`, 1/s.
    #[must_use]
    pub fn node_rate_slope(&self) -> f64 {
        self.d
    }

    /// The yearly-mean `di/dt = K·sin 2ψ`, rad/s, at `psi` radians east of the mean Sun.
    #[must_use]
    pub fn inclination_rate(&self, psi: f64) -> f64 {
        self.k * sin(2.0 * psi)
    }

    /// The first years from rest: `ψ₀ + D·K·sin 2ψ₀·t²/2`, radians, `t` seconds.
    #[must_use]
    pub fn parabola(&self, psi0: f64, t: f64) -> f64 {
        psi0 + 0.5 * self.d * self.k * sin(2.0 * psi0) * t * t
    }

    /// The node `t` seconds after it was at `psi0` with the Sun-synchronous inclination, by the
    /// pendulum's exact solution (module docs). `t` may be negative: the motion from rest is even
    /// in time.
    ///
    /// # Errors
    /// [`NodeTimeError::BadInput`] unless `psi0` and `t` are finite.
    pub fn pendulum(&self, psi0: f64, t: f64) -> Result<NodeState, NodeTimeError> {
        let start = Start::new(psi0)?;
        if !t.is_finite() {
            return Err(NodeTimeError::BadInput);
        }
        // Noon and midnight are the unstable equilibrium: the node stays. The Jacobi form would
        // say so too, `atan2(sech u, 0) = π/2`, until `sech u` underflows to zero.
        if start.kp == 0.0 {
            return Ok(NodeState {
                psi: psi0,
                inclination_offset: 0.0,
            });
        }
        let w0 = sqrt(2.0 * self.d * self.k);
        let (sn, cn, dn) = jacobi(w0 * t, start.k, start.kp);
        let chi = atan2(start.k * cn, start.kp);
        Ok(NodeState {
            psi: start.base + start.stable + chi,
            inclination_offset: -w0 * start.k * start.kp * sn / dn / self.d,
        })
    }

    /// The time from rest at `psi0` to the nearer stable local time, 06:00 or 18:00, seconds: a
    /// quarter of the pendulum's period, `K(k²)/√(2DK)`; infinite from noon or midnight.
    ///
    /// # Errors
    /// [`NodeTimeError::BadInput`] unless `psi0` is finite.
    pub fn time_to_stable_point(&self, psi0: f64) -> Result<f64, NodeTimeError> {
        let start = Start::new(psi0)?;
        if start.kp == 0.0 {
            return Ok(f64::INFINITY);
        }
        // K(m) = π / (2·AGM(1, k')).
        let (mut a, mut b) = (1.0_f64, start.kp);
        for _ in 0..AGM_STEPS {
            if a - b <= f64::EPSILON * a {
                break;
            }
            (a, b) = (0.5 * (a + b), sqrt(a * b));
        }
        Ok(PI / (a + b) / sqrt(2.0 * self.d * self.k))
    }
}

/// A start `ψ₀` as the pendulum sees it: `ψ₀ = base + ψₛ + χ₀`, `base` a multiple of `π`, `ψₛ`
/// the nearer stable point `±π/2`, and `χ₀` by `k = sin χ₀`, `k' = cos χ₀ ≥ 0`, both taken from
/// `r = ψ₀ − base` without a cancellation, so that `k' = 0` exactly at noon.
struct Start {
    base: f64,
    stable: f64,
    k: f64,
    kp: f64,
}

impl Start {
    fn new(psi0: f64) -> Result<Self, NodeTimeError> {
        if !psi0.is_finite() {
            return Err(NodeTimeError::BadInput);
        }
        let base = PI * round(psi0 / PI);
        let r = psi0 - base;
        // r ∈ [−π/2, 0]: χ₀ = r + π/2, k = cos r, k' = −sin r.
        // r ∈ (0, π/2]:  χ₀ = r − π/2, k = −cos r, k' = sin r.
        Ok(if r > 0.0 {
            Self {
                base,
                stable: FRAC_PI_2,
                k: -cos(r),
                kp: sin(r),
            }
        } else {
            Self {
                base,
                stable: -FRAC_PI_2,
                k: cos(r),
                kp: -sin(r),
            }
        })
    }
}

/// The Jacobi functions `(sn, cn, dn)` of `u` with modulus `k` and complementary modulus
/// `k' > 0` (`k² + k'² = 1`), by the descending Landen sequence of the arithmetic–geometric mean
/// (Abramowitz & Stegun 16.4.3). Next to `m = 1` its first `asin` is taken at `1 − 2k'`, which
/// amplifies the rounding by `1/(2√k')`: `10⁴` at `k' = 10⁻⁹`, a node `10⁻⁹` rad from noon.
#[expect(
    clippy::many_single_char_names,
    reason = "u, k, a, b, c and n are the names Abramowitz & Stegun 16.4 gives them"
)]
fn jacobi(u: f64, k: f64, kp: f64) -> (f64, f64, f64) {
    let mut a = [0.0_f64; AGM_STEPS + 1];
    let mut c = [0.0_f64; AGM_STEPS + 1];
    a[0] = 1.0;
    c[0] = fabs(k);
    let mut b = kp;
    let mut n = 0;
    while n < AGM_STEPS && fabs(c[n]) > f64::EPSILON * a[n] {
        a[n + 1] = 0.5 * (a[n] + b);
        c[n + 1] = 0.5 * (a[n] - b);
        b = sqrt(a[n] * b);
        n += 1;
    }
    if n == 0 {
        return (sin(u), cos(u), 1.0);
    }
    let mut phi = libm::ldexp(a[n] * u, i32::try_from(n).unwrap_or(i32::MAX));
    let mut above = phi;
    for j in (1..=n).rev() {
        above = phi;
        phi = 0.5 * (phi + asin(c[j] / a[j] * sin(phi)));
    }
    let (s, cphi) = (sin(phi), cos(phi));
    (s, cphi, cphi / cos(above - phi))
}

/// `x` reduced to `(−π, π]`.
fn wrap(x: f64) -> f64 {
    let r = x - TAU * round(x / TAU);
    if r <= -PI { r + TAU } else { r }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
