//! Launch and injection constraints (plan 18 Ф31.O): which inclinations a launch site reaches and
//! at what azimuth, where the node and its local time fall for a launch instant, and how the
//! injection errors move that local time and the lifetime.
//!
//! **The triangle.** A site at geocentric latitude `φ` lies on an orbit of inclination `i` where the
//! orbit's argument of latitude `u` has `sin u = sin φ / sin i`. The pole, the ascending node and the
//! site make a spherical triangle, right-angled at the foot of the site on the equator, and with
//! `c = ±√(sin(i − |φ|)·sin(i + |φ|))` (`+` on the northbound pass, `−` on the southbound one):
//!
//! * the **inertial azimuth** of the motion at the site, from north towards east, is
//!   `Az = atan2(cos i, c)`, so `sin Az = cos i / cos φ` and `cos Az = c / cos φ`;
//! * the site's right ascension minus the node's is `Δα = atan2(sin φ cos i, c)`;
//! * the site's argument of latitude is `u = atan2(sin φ, c)`.
//!
//! `c² = sin²i − sin²φ = cos²φ − cos²i`, and the product of the two sines is the form of it that does
//! not cancel at either tangency: `i − |φ|` is exact, and for `i ≥ π/2` the second factor is taken as
//! `sin(π − i − |φ|)` from `PI − i`, exact, and the tail `π − PI`, so a due-west launch onto
//! `i = π − |φ|` keeps its digits as a due-east one onto `i = |φ|` does. A polar orbit (`cos i = 0`) is
//! launched due north or due south from every latitude, and from the equator `i = 0` is due east.
//!
//! **Reach.** The orbit passes latitude `φ` exactly when `|sin φ| ≤ sin i`, which on
//! `i ∈ [0, π]`, `|φ| < π/2` is `|φ| ≤ i ≤ π − |φ|`: a site reaches no inclination below its latitude
//! by a direct ascent. This is a verdict, so it errs on the refusing side (rule 13): `i ≥ |φ|` is
//! decided exactly on the doubles given, and `i + |φ| ≤ π` exactly with `π` replaced by the double
//! below it, `PI`. Inclinations within `π − PI = 1.2e-16` rad of the retrograde edge are refused
//! though they are reachable; none that is unreachable is accepted. [`reachable_inclinations`]
//! returns the range the verdict accepts.
//!
//! **Which latitude.** The triangle is spherical about the geocentre, so `φ` is the **geocentric**
//! latitude of the point the orbit plane passes. The geodetic latitude is larger in magnitude, by up
//! to `0.19°` at 45°; passed in its place it narrows the reach and so errs on the refusing side too,
//! but it moves the azimuth and the node. The site stands for the injection point (a direct ascent);
//! a dog-leg or a downrange injection is a different triangle.
//!
//! **Which azimuth.** [`launch_azimuth`] returns the **inertial** azimuth, the one the triangle
//! defines: the inclination is fixed by the inertial velocity, and the identity holds for every
//! orbit speed. The vehicle's heading over the rotating ground also depends on the speed, because the
//! site moves east at `ω r cos φ`: [`ground_relative`] subtracts it, giving the ground-relative
//! azimuth `atan2(v sin Az − ω r cos φ, v cos Az)` and speed. Over the ground a prograde launch heads
//! further from due east than its inertial azimuth, and needs up to `ω r cos φ` less speed (465 m/s
//! at the equator).
//!
//! **The node and its local time.** At UT1 instant `t` the site's right ascension is
//! `GMST82(t) + λ` (`spacelab_fa::gmst82`, mean equator and equinox of date), so the node is
//! `Ω = GMST82(t) + λ − Δα`. GMST82 is, by its definition (Aoki et al. 1982), the right ascension of
//! the mean Sun plus the mean Sun's hour angle at Greenwich, `UT1 − 12 h`, so the mean local solar
//! time of the ascending node is `12 h + (Ω − α_☉)·12/π = 12 h + 24 h·f + (λ − Δα)·12/π`, `f` the UT1
//! day fraction from noon: the local time needs no sidereal angle and no Sun at all. The tree's Sun
//! ([`crate::ephemeris::AnalyticSun`], mean longitude `280.460° + 36000.771° T`) is a mean Sun within
//! `0.47 s` of time of that one over a Julian century either side of J2000
//! (`derivations/launch_injection.mac` §5). [`launch_plane`] returns `Ω`, the local time, and the
//! plane on the J2000 mean equator and equinox that [`crate::eclipse::beta_angle`] takes, the normal
//! rotated by the IAU 2006 precession (up to `0.35°` in the node in 2026). Neglected: nutation, which
//! moves the site's right ascension by up to `17.2″ cos ε` (1.1 s of local time); polar motion
//! (`0.5″`); and `ΔT` in the precession angles, which are evaluated at UT1 (69 s is `1e-4″`).
//!
//! **Dispersions.** Injection errors `(δa, δe, δi, δΩ)` in the mean elements move the node's local
//! time through the `J₂` node rate `Ω̇ = −³⁄₂ n J₂ (R/p)² cos i`: after `t` seconds the local time is
//! off by `(12/π)·(δΩ + t·(Ω̇_a δa + Ω̇_e δe + Ω̇_i δi))` hours, with `Ω̇_a = −7Ω̇/(2a)`,
//! `Ω̇_e = 4eΩ̇/(1 − e²)` and `Ω̇_i = ³⁄₂ n J₂ (R/p)² sin i` ([`local_time_map`]). At 700 km on the
//! Sun-synchronous inclination that is `−7.1` min per year for 10 km of `a` and `17.5` min per year
//! for `0.1°` of `i`. They move the lifetime of a circular orbit decaying through a static atmosphere,
//! `T(a₀) = ∫ da / (ρ(a) B √(µa))` from the re-entry radius up, by `δT = δa / (ρ(a₀) B √(µa₀))`,
//! `B = C_D S/m`, a derivative exact for any density profile ([`lifetime_map`]); the other three
//! columns are 0. Both maps are **first order**, and what they leave out is second order:
//! `(12/π)·t·½(Ω̇_aa δa² + Ω̇_ee δe² + Ω̇_ii δi² + 2Ω̇_ai δa δi + …)` with `Ω̇_aa = 63Ω̇/(4a²)`,
//! `Ω̇_ee = 4(1 + 5e²)Ω̇/(1 − e²)²`, `Ω̇_ii = −Ω̇`; and `½ T″ δa²` with `T″ = (1/H − 1/(2a₀))·T′` in an
//! exponential atmosphere of scale height `H`, a relative error of about `δa/(2H)` (4 % for 5 km at
//! `H = 60` km). At `e = 0` the `e` column is 0: the eccentricity vector enters only through `e²`, as
//! `2e²Ω̇` in the node rate and as a faster decay of the lifetime, which this map does not carry.
//! `tests/launch.rs` samples both maps against the exact node rate and the exact decay integral and
//! finds them within their sampling error once the stated second-order mean is added.
//!
//! Derived in `derivations/launch_injection.mac` (53 identities: the radicand, the site on the orbit
//! and its direction of motion, Napier's rules, the velocity over the ground, GMST82's mean Sun and
//! the tree's, the node rate's partials and Hessian, the lifetime's derivatives) and re-derived at
//! 60 digits in `derivations/launch_injection.gp`: the triangle by solving `sin u sin i = sin φ` on
//! each pass, reach on a grid, the velocity over the ground from 3-vectors, the partials by
//! numerical differentiation and the lifetime's by `intnum`; it writes the rows `tests/launch.rs`
//! holds the code to. Every value is **under H-libm, not outward-rounded**.
//!
//! # Example
//!
//! The spherical triangle's identities for a launch from latitude 28.5° onto 51.6°: the azimuth has
//! `sin Az = cos i / cos φ`, the site's argument of latitude has `sin u = sin φ / sin i`, and the
//! lowest reachable inclination is the latitude itself.
//!
//! ```
//! use spacelab_propagation::launch::{Pass, launch_geometry, reachable_inclinations};
//!
//! let (lat, inc) = (28.5_f64.to_radians(), 51.6_f64.to_radians());
//! let g = launch_geometry(lat, inc, Pass::Ascending)?;
//! assert!((g.azimuth.sin() * lat.cos() - inc.cos()).abs() < 1e-15);
//! assert!((g.argument_of_latitude.sin() * inc.sin() - lat.sin()).abs() < 1e-15);
//! assert_eq!(reachable_inclinations(lat)?[0], lat);
//! # Ok::<(), spacelab_propagation::launch::LaunchError>(())
//! ```

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use libm::{atan2, cos, hypot, sin, sqrt};
use spacelab_core::time::{Epoch, Ut1};

use crate::ephemeris::j2000_from_of_date;

/// Hours of local time per radian of hour angle.
const HOURS_PER_RADIAN: f64 = 12.0 / PI;
/// `π − PI`, the part of `π` beyond the double `PI`, to the nearest double: checked in
/// `derivations/launch_injection.gp`.
const PI_TAIL: f64 = 1.224_646_799_147_353_2e-16;

/// Why a launch quantity was not computed: input outside the model's domain is refused, never
/// answered.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum LaunchError {
    /// The latitude is not finite, or its magnitude exceeds `π/2`.
    BadLatitude,
    /// The latitude is `±FRAC_PI_2`, the double nearest the pole: every direction there is south,
    /// and the triangle has no azimuth and no node.
    AtPole,
    /// The longitude is not finite.
    BadLongitude,
    /// The inclination is not finite, or is outside `[0, π]`.
    BadInclination,
    /// No direct ascent from this latitude reaches the inclination: the range the verdict accepts is
    /// `[minimum, maximum]` (module docs).
    Unreachable {
        /// The least inclination reached, `|φ|`, radians.
        minimum: f64,
        /// The largest inclination the verdict accepts, `π − |φ|` rounded down, radians.
        maximum: f64,
    },
    /// The orbit is equatorial, `i = 0`: its node, and so the offset and the local time, are not
    /// defined.
    EquatorialOrbit,
    /// The azimuth, the radius, the speed or the Earth's rate is not finite, or the radius or the
    /// speed is not positive.
    BadGroundInput,
    /// The velocity over the ground is zero: it has no azimuth.
    NoGroundMotion,
    /// The semi-major axis is not finite and positive, the eccentricity not in `[0, 1)`, or the
    /// inclination not in `[0, π]`.
    BadOrbit,
    /// `µ` or the body's radius is not finite and positive, or `J₂` is not finite.
    BadField,
    /// The elapsed time is not finite.
    BadElapsed,
    /// The density or the ballistic coefficient is not finite and positive.
    BadDecay,
}

impl core::fmt::Display for LaunchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadLatitude => f.write_str("the latitude is not finite or exceeds pi/2"),
            Self::AtPole => f.write_str("the site is at a pole: no azimuth and no node"),
            Self::BadLongitude => f.write_str("the longitude is not finite"),
            Self::BadInclination => f.write_str("the inclination is not finite or not in [0, pi]"),
            Self::Unreachable { minimum, maximum } => write!(
                f,
                "no direct ascent reaches the inclination: the reachable range is [{minimum}, {maximum}] rad"
            ),
            Self::EquatorialOrbit => f.write_str("an equatorial orbit has no node"),
            Self::BadGroundInput => f.write_str(
                "the azimuth, radius, speed or Earth rate is not finite, or the radius or speed is not positive",
            ),
            Self::NoGroundMotion => f.write_str("the velocity over the ground is zero"),
            Self::BadOrbit => f.write_str(
                "the semi-major axis is not finite and positive, or the eccentricity or inclination is out of range",
            ),
            Self::BadField => f.write_str("mu or the radius is not finite and positive, or J2 is not finite"),
            Self::BadElapsed => f.write_str("the elapsed time is not finite"),
            Self::BadDecay => {
                f.write_str("the density or the ballistic coefficient is not finite and positive")
            }
        }
    }
}

impl core::error::Error for LaunchError {}

/// Which of the two passes of the orbit through the site's latitude the launch is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Northbound: the half of the orbit from the southernmost point through the ascending node to
    /// the northernmost, `cos u ≥ 0`.
    Ascending,
    /// Southbound: the other half, `cos u ≤ 0`.
    Descending,
}

/// The site on the orbit: the launch direction and where the site sits relative to the node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchGeometry {
    /// The inertial azimuth of the motion at the site, radians from north towards east, in `[0, 2π)`.
    pub azimuth: f64,
    /// The site's right ascension minus the ascending node's, radians in `(−π, π]`.
    pub node_offset: f64,
    /// The site's argument of latitude, radians in `(−π, π]`.
    pub argument_of_latitude: f64,
}

/// The motion over the rotating ground at the injection point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundRelative {
    /// The azimuth of the velocity relative to the ground, radians from north towards east, in
    /// `[0, 2π)`.
    pub azimuth: f64,
    /// The speed relative to the ground, m/s.
    pub speed: f64,
}

/// The orbit plane a launch at one instant puts the satellite in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchPlane {
    /// The ascending node's right ascension on the mean equator and equinox of date, radians in
    /// `[0, 2π)`.
    pub raan: f64,
    /// The mean local solar time of the ascending node, hours in `[0, 24)`.
    pub local_time: f64,
    /// The site's argument of latitude at the launch instant, radians in `(−π, π]`.
    pub argument_of_latitude: f64,
    /// The node on the J2000 mean equator and equinox, radians in `[0, 2π)`: the plane
    /// [`crate::eclipse::beta_angle`] takes.
    pub raan_j2000: f64,
    /// The inclination to the J2000 mean equator, radians in `[0, π]`.
    pub inclination_j2000: f64,
}

/// A mean orbit, for [`local_time_map`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanOrbit {
    /// Semi-major axis, m.
    pub semi_major_axis: f64,
    /// Eccentricity, in `[0, 1)`.
    pub eccentricity: f64,
    /// Inclination, radians in `[0, π]`.
    pub inclination: f64,
}

/// The central body's `J₂` field, for [`local_time_map`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct J2Field {
    /// Gravitational parameter `µ`, m³/s².
    pub mu: f64,
    /// Equatorial radius `R`, m.
    pub radius: f64,
    /// The second zonal harmonic `J₂` (positive for the Earth).
    pub j2: f64,
}

/// The inclinations a direct ascent from geocentric latitude `latitude` (radians) reaches,
/// `[|φ|, π − |φ|]`, the upper end the largest double the verdict accepts (module docs).
///
/// # Errors
/// [`LaunchError::BadLatitude`] and [`LaunchError::AtPole`].
pub fn reachable_inclinations(latitude: f64) -> Result<[f64; 2], LaunchError> {
    let abs_lat = check_latitude(latitude)?;
    Ok([abs_lat, retrograde_limit(abs_lat)])
}

/// The inertial launch azimuth onto inclination `inclination` from geocentric latitude `latitude`
/// on `pass` (radians): `atan2(cos i, ±√(sin(i − |φ|) sin(i + |φ|)))`, in `[0, 2π)`.
///
/// # Errors
/// [`LaunchError::BadLatitude`], [`LaunchError::AtPole`], [`LaunchError::BadInclination`] and
/// [`LaunchError::Unreachable`].
pub fn launch_azimuth(latitude: f64, inclination: f64, pass: Pass) -> Result<f64, LaunchError> {
    let c = radicand_root(latitude, inclination, pass)?;
    Ok(turn(atan2(cos(inclination), c)))
}

/// The inertial azimuth, the site's offset from the node in right ascension and its argument of
/// latitude, for inclination `inclination` from geocentric latitude `latitude` on `pass` (radians).
///
/// # Errors
/// As [`launch_azimuth`], and [`LaunchError::EquatorialOrbit`] for `i = 0`, where the node is not
/// defined.
pub fn launch_geometry(
    latitude: f64,
    inclination: f64,
    pass: Pass,
) -> Result<LaunchGeometry, LaunchError> {
    let c = radicand_root(latitude, inclination, pass)?;
    if inclination == 0.0 {
        return Err(LaunchError::EquatorialOrbit);
    }
    let sin_lat = sin(latitude);
    let cos_i = cos(inclination);
    Ok(LaunchGeometry {
        azimuth: turn(atan2(cos_i, c)),
        node_offset: atan2(sin_lat * cos_i, c),
        argument_of_latitude: atan2(sin_lat, c),
    })
}

/// The velocity over the ground of an injection at inertial azimuth `azimuth` and inertial speed
/// `speed` (m/s, horizontal), at geocentric latitude `latitude` and radius `radius` (m), the body
/// turning at `earth_rate` (rad/s) about its pole: `atan2(v sin Az − ω r cos φ, v cos Az)` and the
/// speed of that vector.
///
/// # Errors
/// [`LaunchError::BadLatitude`], [`LaunchError::AtPole`], [`LaunchError::BadGroundInput`] and
/// [`LaunchError::NoGroundMotion`].
pub fn ground_relative(
    azimuth: f64,
    speed: f64,
    latitude: f64,
    radius: f64,
    earth_rate: f64,
) -> Result<GroundRelative, LaunchError> {
    check_latitude(latitude)?;
    if !(azimuth.is_finite()
        && speed.is_finite()
        && speed > 0.0
        && radius.is_finite()
        && radius > 0.0
        && earth_rate.is_finite())
    {
        return Err(LaunchError::BadGroundInput);
    }
    let east = speed * sin(azimuth) - earth_rate * radius * cos(latitude);
    let north = speed * cos(azimuth);
    if east == 0.0 && north == 0.0 {
        return Err(LaunchError::NoGroundMotion);
    }
    Ok(GroundRelative {
        azimuth: turn(atan2(east, north)),
        speed: hypot(east, north),
    })
}

/// The orbit plane of a launch at UT1 instant `ut1` from the site at geocentric latitude `latitude`
/// and east longitude `longitude` onto inclination `inclination` on `pass` (radians): the node on
/// the mean equator and equinox of date, its mean local solar time, the site's argument of
/// latitude, and the plane on the J2000 mean equator and equinox (module docs).
///
/// # Errors
/// As [`launch_geometry`], and [`LaunchError::BadLongitude`].
pub fn launch_plane(
    ut1: Epoch<Ut1>,
    latitude: f64,
    longitude: f64,
    inclination: f64,
    pass: Pass,
) -> Result<LaunchPlane, LaunchError> {
    if !longitude.is_finite() {
        return Err(LaunchError::BadLongitude);
    }
    let geometry = launch_geometry(latitude, inclination, pass)?;
    let hour_angle = longitude - geometry.node_offset;
    let raan = turn(spacelab_fa::gmst82(ut1).radians() + hour_angle);
    let (_, day_fraction) = ut1.day_and_fraction();
    let hours = 12.0 + 24.0 * day_fraction + hour_angle * HOURS_PER_RADIAN;
    let local_time = hours - 24.0 * libm::floor(hours / 24.0);

    let (sin_i, cos_i) = (sin(inclination), cos(inclination));
    let normal = [sin_i * sin(raan), -sin_i * cos(raan), cos_i];
    let normal = j2000_from_of_date(ut1.julian_centuries(), normal);
    Ok(LaunchPlane {
        raan,
        // `hours` reduced into [0, 24): `floor` can leave exactly 24.0 when `hours` is just below a
        // multiple of 24 by less than its rounding.
        local_time: if local_time >= 24.0 { 0.0 } else { local_time },
        argument_of_latitude: geometry.argument_of_latitude,
        raan_j2000: turn(atan2(normal[0], -normal[1])),
        inclination_j2000: atan2(hypot(normal[0], normal[1]), normal[2]),
    })
}

/// The first-order map from injection errors `(δa [m], δe, δi [rad], δΩ [rad])` of the mean orbit
/// `orbit` to the error in the node's mean local time `elapsed` seconds later, hours:
/// `(12/π)·[t Ω̇_a, t Ω̇_e, t Ω̇_i, 1]` (module docs). The map is first order; the second-order terms
/// are in the module docs.
///
/// # Errors
/// [`LaunchError::BadOrbit`], [`LaunchError::BadField`] and [`LaunchError::BadElapsed`].
pub fn local_time_map(
    orbit: MeanOrbit,
    field: J2Field,
    elapsed: f64,
) -> Result<[f64; 4], LaunchError> {
    let MeanOrbit {
        semi_major_axis: axis,
        eccentricity: ecc,
        inclination: inc,
    } = orbit;
    if !(axis.is_finite() && axis > 0.0 && (0.0..1.0).contains(&ecc) && (0.0..=PI).contains(&inc)) {
        return Err(LaunchError::BadOrbit);
    }
    if !(field.mu.is_finite()
        && field.mu > 0.0
        && field.radius.is_finite()
        && field.radius > 0.0
        && field.j2.is_finite())
    {
        return Err(LaunchError::BadField);
    }
    if !elapsed.is_finite() {
        return Err(LaunchError::BadElapsed);
    }
    let mean_motion = sqrt(field.mu / (axis * axis * axis));
    let one_minus_e2 = (1.0 - ecc) * (1.0 + ecc);
    let r_over_p = field.radius / (axis * one_minus_e2);
    // Ω̇ = −factor·cos i, so ∂Ω̇/∂i = factor·sin i.
    let factor = 1.5 * mean_motion * field.j2 * r_over_p * r_over_p;
    let rate = -factor * cos(inc);
    let scale = HOURS_PER_RADIAN * elapsed;
    Ok([
        scale * (-3.5 * rate / axis),
        scale * (4.0 * ecc * rate / one_minus_e2),
        scale * (factor * sin(inc)),
        HOURS_PER_RADIAN,
    ])
}

/// The first-order map from injection errors `(δa [m], δe, δi [rad], δΩ [rad])` to the lifetime of
/// a circular orbit of semi-major axis `semi_major_axis` (m) decaying through a static atmosphere of
/// orbit-mean density `density` (kg/m³) at that radius, ballistic coefficient
/// `ballistic_coefficient` `B = C_D S/m` (m²/kg), gravitational parameter `mu` (m³/s²), seconds:
/// `[1/(ρ B √(µa)), 0, 0, 0]`, the reciprocal of the initial decay rate (module docs).
///
/// # Errors
/// [`LaunchError::BadOrbit`], [`LaunchError::BadField`] and [`LaunchError::BadDecay`].
pub fn lifetime_map(
    semi_major_axis: f64,
    density: f64,
    ballistic_coefficient: f64,
    mu: f64,
) -> Result<[f64; 4], LaunchError> {
    if !(semi_major_axis.is_finite() && semi_major_axis > 0.0) {
        return Err(LaunchError::BadOrbit);
    }
    if !(mu.is_finite() && mu > 0.0) {
        return Err(LaunchError::BadField);
    }
    if !(density.is_finite()
        && density > 0.0
        && ballistic_coefficient.is_finite()
        && ballistic_coefficient > 0.0)
    {
        return Err(LaunchError::BadDecay);
    }
    Ok([
        1.0 / (density * ballistic_coefficient * sqrt(mu * semi_major_axis)),
        0.0,
        0.0,
        0.0,
    ])
}

/// `|φ|`, after refusing a latitude that is not finite, beyond a pole, or at one.
fn check_latitude(latitude: f64) -> Result<f64, LaunchError> {
    let abs_lat = latitude.abs();
    if !abs_lat.is_finite() || abs_lat > FRAC_PI_2 {
        return Err(LaunchError::BadLatitude);
    }
    // Past the check above, `>=` is equality with the double nearest the pole.
    if abs_lat >= FRAC_PI_2 {
        return Err(LaunchError::AtPole);
    }
    Ok(abs_lat)
}

/// The signed root `c = ±√(sin(i − |φ|) sin(i + |φ|))` of the pass, after the latitude, the
/// inclination and the reach are checked.
fn radicand_root(latitude: f64, inclination: f64, pass: Pass) -> Result<f64, LaunchError> {
    let abs_lat = check_latitude(latitude)?;
    if !(0.0..=PI).contains(&inclination) {
        return Err(LaunchError::BadInclination);
    }
    if !within_reach(abs_lat, inclination) {
        return Err(LaunchError::Unreachable {
            minimum: abs_lat,
            maximum: retrograde_limit(abs_lat),
        });
    }
    // Both factors are non-negative here: `i − |φ|` is exact and in [0, π], and `π − i − |φ|` is at
    // least the tail once `i + |φ| ≤ PI`.
    let root = sqrt(sin(inclination - abs_lat) * sin_of_sum(inclination, abs_lat));
    Ok(match pass {
        Pass::Ascending => root,
        Pass::Descending => -root,
    })
}

/// `sin(i + |φ|)`. For `i ≥ π/2` it is `sin(π − i − |φ|)` with `PI − i` exact (Sterbenz) and, near the
/// retrograde tangency where `PI − i` and `|φ|` are within a factor of two, `(PI − i) − |φ|` exact
/// too, so the small sine near `i + |φ| = π` is not the sine of a rounded sum.
fn sin_of_sum(inclination: f64, abs_lat: f64) -> f64 {
    if inclination >= FRAC_PI_2 {
        sin((PI - inclination) - abs_lat + PI_TAIL)
    } else {
        sin(inclination + abs_lat)
    }
}

/// The verdict `|φ| ≤ i` and `i + |φ| ≤ PI`, each decided exactly on the doubles: the second by the
/// error-free sum, since the rounded sum can equal `PI` when the exact one exceeds it.
fn within_reach(abs_lat: f64, inclination: f64) -> bool {
    if inclination < abs_lat {
        return false;
    }
    let (sum, error) = two_sum(inclination, abs_lat);
    sum < PI || (sum <= PI && error <= 0.0)
}

/// The largest double `i` with `i + |φ| ≤ PI` exactly.
fn retrograde_limit(abs_lat: f64) -> f64 {
    let mut limit = PI - abs_lat;
    while !within_reach(abs_lat, limit) {
        limit = limit.next_down();
    }
    limit
}

/// Knuth's error-free sum: `a + b = s + e` exactly, `s` the rounded sum.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// An angle from `atan2`, in `(−π, π]`, as a direction in `[0, 2π)`.
fn turn(angle: f64) -> f64 {
    if angle < 0.0 { angle + TAU } else { angle }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a refused input in a test is a failed test"
    )]

    use super::*;

    /// (G4) The J2000 plane holds the site: the site's direction of date at the launch instant,
    /// rotated by the same precession, lies in the plane `launch_plane` returns on J2000, and the
    /// inclination moves by no more than the pole's precession `θ_A`. Over 2026 the node moves by up
    /// to the figure the module docs quote.
    #[test]
    fn the_j2000_plane_holds_the_site() {
        let mut state = 0x2000_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[expect(clippy::cast_precision_loss, reason = "53 bits, exact")]
            let x = (state >> 11) as f64 / (1_u64 << 53) as f64;
            x
        };
        let mut worst = [0.0_f64; 2];
        for _ in 0..4_000 {
            let days = uniform() * 36_525.0;
            let ut1 = Epoch::<Ut1>::from_days_since_j2000(days).unwrap();
            let lat = (uniform() - 0.5) * 2.8;
            let lon = (uniform() - 0.5) * TAU;
            let inc = lat.abs() + 1e-6 + uniform() * (PI - 2.0 * lat.abs() - 2e-6);
            let plane = launch_plane(ut1, lat, lon, inc, Pass::Descending).unwrap();
            let alpha = spacelab_fa::gmst82(ut1).radians() + lon;
            let site = [cos(lat) * cos(alpha), cos(lat) * sin(alpha), sin(lat)];
            let tc = ut1.julian_centuries();
            let site = j2000_from_of_date(tc, site);
            let (si, ci) = (sin(plane.inclination_j2000), cos(plane.inclination_j2000));
            let normal = [si * sin(plane.raan_j2000), -si * cos(plane.raan_j2000), ci];
            let off_plane = (normal[0] * site[0] + normal[1] * site[1] + normal[2] * site[2]).abs();
            // θ_A to first order, 2004.191903″ per Julian century, and a margin for its T² terms.
            let theta = (2004.2 / 3600.0) * (PI / 180.0) * tc * 1.001;
            worst[0] = worst[0].max(off_plane);
            worst[1] = worst[1].max((plane.inclination_j2000 - inc).abs() / theta);
        }
        assert!(
            worst[0] <= 3e-15,
            "the site is {:.2e} off the J2000 plane",
            worst[0]
        );
        assert!(
            worst[1] <= 1.0,
            "the inclination moved {:.3} of theta_A",
            worst[1]
        );

        // 2026-01-01 00:00 UT1, a sweep of nodes at 97.4°.
        let ut1 = Epoch::<Ut1>::from_days_since_j2000(9_496.5).unwrap();
        let mut shift = 0.0_f64;
        for k in 0..360 {
            let lon = f64::from(k) * (PI / 180.0);
            let plane = launch_plane(ut1, 0.6, lon, 97.4 * (PI / 180.0), Pass::Ascending).unwrap();
            let d = libm::remainder(plane.raan_j2000 - plane.raan, TAU).abs();
            shift = shift.max(d);
        }
        let degrees = shift * (180.0 / PI);
        assert!(
            (0.3..0.4).contains(&degrees),
            "the node moved {degrees:.4} deg"
        );
        std::println!(
            "J2000 plane: site off it {:.2e}; inclination within {:.3} theta_A; node shift in 2026 up to {degrees:.4} deg",
            worst[0],
            worst[1]
        );
    }

    /// The error-free sum and the verdict built on it: `PI + 2e-16` rounds to `PI` but is above it.
    #[test]
    fn the_verdict_reads_the_exact_sum() {
        assert_eq!(two_sum(PI, 2e-16), (PI, 2e-16));
        assert!(!within_reach(2e-16, PI));
        assert!(within_reach(0.0, PI));
        assert!(within_reach(0.5, PI - 0.5));
        assert!(!within_reach(0.5, 0.5_f64.next_down()));
        assert_eq!(retrograde_limit(2e-16), PI.next_down());
    }
}
