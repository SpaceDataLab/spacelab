//! Collision-risk exposure of a candidate orbit (plan 18 Ф31.M, decision D-54): the cumulative
//! probability from a flux table, the conjunction and manoeuvre workload from a spatial density,
//! and that spatial density from a catalogue.
//!
//! # The Poisson law
//!
//! Impacts on a cross-section `A` in a flux `F` (objects per unit area per unit time) arrive as a
//! Poisson process, so over a table of segments the expected number is the exposure
//! `λ = Σₖ Fₖ·A·Δtₖ` and the probability of at least one is `P = 1 − e^{−λ}`
//! ([`expected_impacts`], [`poisson_probability`], [`cumulative_collision_probability`]). A
//! segment is a time span at one flux, or one size bin of one span: the sum does not care. The
//! flux table is the caller's (D-54): this module ships no debris population model. `F` is the
//! flux through a cross-section, so `A` is the mean cross-sectional area; a table that counts
//! impacts per unit area of a randomly tumbling one-sided plate is a quarter of it for an isotropic
//! field, and must be scaled first.
//!
//! # The kinetic gas
//!
//! Objects of spatial density `ρ` crossing a target at mean relative speed `w` pass inside a
//! cross-section `σ` at the rate `ρ·σ·w` ([`encounter_rate`]): the number inside the cylinder the
//! cross-section sweeps. With `σ = πR²` for the combined hard-body radius it is the collision rate;
//! with the cross-section of a screening volume it is the conjunction workload. For circular orbits
//! whose normals are uniform on the sphere the field fills each shell uniformly and the mean
//! relative speed is `(4/π)·√(μ/r)` ([`isotropic_mean_relative_speed`]); for any other population
//! `w` is the caller's input.
//!
//! The manoeuvre workload is the rate of conjunctions whose probability reaches a threshold `Pₜ`.
//! For an isotropic Gaussian position error `σ_p` in the encounter plane and a hard-body disc of
//! radius `R`, the probability at miss distance `d` lies between the disc's area times the
//! Gaussian density at its farthest and at its nearest point, `y·e^{−(d+R)²/2σ_p²}` and
//! `y·e^{−max(d−R,0)²/2σ_p²}`, `y = R²/2σ_p²`. So with `d_c = σ_p·√(2 ln(y/Pₜ))`, every conjunction
//! with `Pc ≥ Pₜ` has `d ≤ R + d_c`, and every one with `d ≤ d_c − R` has `Pc ≥ Pₜ`
//! ([`pc_threshold_radii`]). Misses are uniform over the encounter plane in the kinetic gas, so the
//! manoeuvre rate lies between [`encounter_rate`] at `π·inner²` and at `π·outer²`: a bracket, not
//! an estimate, under those assumptions. A covariance far from isotropic is outside them.
//!
//! # The spatial density of a catalogue
//!
//! An orbit of perigee radius `q` and apogee radius `Q` spends the fraction
//! `F(r) = (E − √((r − q)(Q − r))/a)/π`, `E = atan2(√((r − q)(Q − r)), a − r)`, `a = (q + Q)/2`, of
//! its period below radius `r`: the mean anomaly of Kepler's equation at the eccentric anomaly `E`
//! where the radius is `r`, over `π` ([`radial_time_fraction`]). A circular orbit is a step. Summed
//! over a catalogue and divided by each shell's volume, `F(r_{k+1}) − F(r_k)` is the time-averaged
//! number density of each altitude bin ([`spatial_density`]): averaged over latitude and longitude,
//! and over the tracked population only.
//!
//! # Rounding
//!
//! A probability that is compared with a limit errs high (plan 18 rule 13): [`expected_impacts`]
//! and [`encounter_rate`] round every product and sum upward, and [`poisson_probability`] returns
//! the probability of the exposure it is given widened by `2⁻⁴⁹` relative, rounded up, and capped
//! at 1 — above the exact value if libm's `expm1` is within 8 ulp (not an H-libm row; the tests
//! measure it on their rows). [`pc_threshold_radii`] rounds its outer radius up and its inner one
//! down under H-libm's `log` row. The spatial density, the volume and the isotropic speed are
//! models fed by estimates and are rounded to nearest.
//!
//! # Gate
//!
//! `derivations/collision_exposure.mac` derives every form above (35 identities: the Poisson law and
//! its limits, the swept cylinder, the isotropic mean speed, the time density from the radial speed,
//! the fraction's limits, the Pc bounds); `derivations/collision_exposure.gp` recomputes each at 60
//! digits by routes that share none of these forms and writes the rows
//! `tests/collision_exposure.rs` holds this code to.

/// `1 + 2⁻⁴⁹`: the widening of [`poisson_probability`], 8 ulp or more of any probability.
const EXPM1_ALLOWANCE: f64 = 1.0 + 8.0 * f64::EPSILON;
/// `u = 2⁻⁵³`, the unit round-off.
const U: f64 = f64::EPSILON / 2.0;
/// `2⁻⁹⁶⁹`: below it a product's rounding error can itself underflow, and its sign is lost.
const TINY_PRODUCT: f64 = 2.0 * f64::MIN_POSITIVE / f64::EPSILON;

/// Why an exposure was not computed: an input outside the model is refused, never answered.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ExposureError {
    /// A segment's flux is negative or not finite.
    Flux {
        /// The segment's position in the table.
        index: usize,
        /// The flux given.
        value: f64,
    },
    /// A segment's duration is negative or not finite.
    Duration {
        /// The segment's position in the table.
        index: usize,
        /// The duration given.
        value: f64,
    },
    /// The exposure is negative or NaN.
    Exposure(f64),
    /// A cross-section is negative or not finite.
    CrossSection(f64),
    /// A spatial density is negative or not finite.
    Density(f64),
    /// A relative speed is negative or not finite.
    RelativeSpeed(f64),
    /// A radius or `μ` is not positive and finite.
    Orbit {
        /// The radius given.
        radius: f64,
        /// The gravitational parameter given.
        mu: f64,
    },
    /// A shell or bin is not `0 ≤ inner < outer`, both finite.
    Shell {
        /// The inner radius given.
        inner: f64,
        /// The outer radius given.
        outer: f64,
    },
    /// An orbit's apsides are not `0 < perigee ≤ apogee`, both finite.
    Apsides {
        /// The orbit's position in the catalogue (0 for a single orbit).
        index: usize,
        /// The perigee radius given.
        perigee: f64,
        /// The apogee radius given.
        apogee: f64,
    },
    /// The bin edges are fewer than two, or not strictly increasing, finite and non-negative.
    Edges,
    /// The output slice does not have one entry per bin.
    Output {
        /// The number of bins, one fewer than the edges.
        bins: usize,
        /// The length of the output slice.
        len: usize,
    },
    /// The hard-body radius or the position standard deviation is not positive and finite, or
    /// `R²/2σ²` is not a finite normal double.
    Encounter {
        /// The hard-body radius given.
        hard_body_radius: f64,
        /// The standard deviation given.
        sigma: f64,
    },
    /// The probability threshold is not in `(0, 1)`, or so small that `R²/(2σ²Pₜ)` overflows.
    Threshold(f64),
}

impl core::fmt::Display for ExposureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Flux { index, value } => {
                write!(f, "segment {index}: flux {value} is negative or not finite")
            }
            Self::Duration { index, value } => {
                write!(
                    f,
                    "segment {index}: duration {value} is negative or not finite"
                )
            }
            Self::Exposure(value) => write!(f, "exposure {value} is negative or NaN"),
            Self::CrossSection(value) => {
                write!(f, "cross-section {value} is negative or not finite")
            }
            Self::Density(value) => write!(f, "spatial density {value} is negative or not finite"),
            Self::RelativeSpeed(value) => {
                write!(f, "relative speed {value} is negative or not finite")
            }
            Self::Orbit { radius, mu } => {
                write!(f, "radius {radius} or mu {mu} is not positive and finite")
            }
            Self::Shell { inner, outer } => {
                write!(
                    f,
                    "shell [{inner}, {outer}) is not 0 <= inner < outer, both finite"
                )
            }
            Self::Apsides {
                index,
                perigee,
                apogee,
            } => write!(
                f,
                "orbit {index}: apsides ({perigee}, {apogee}) are not 0 < perigee <= apogee, both finite"
            ),
            Self::Edges => write!(
                f,
                "bin edges must be at least two, strictly increasing, finite and non-negative"
            ),
            Self::Output { bins, len } => {
                write!(f, "{bins} bins need an output of {bins} entries, not {len}")
            }
            Self::Encounter {
                hard_body_radius,
                sigma,
            } => write!(
                f,
                "hard-body radius {hard_body_radius} and sigma {sigma} must be positive and finite, with a finite ratio squared"
            ),
            Self::Threshold(value) => write!(f, "probability threshold {value} is not in (0, 1)"),
        }
    }
}

impl core::error::Error for ExposureError {}

/// One row of a flux table: a flux held for a duration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluxSegment {
    /// Flux through a cross-section, objects per m² per s.
    pub flux: f64,
    /// Time spent at this flux, s.
    pub duration: f64,
}

/// An orbit by its apsides, for the time it spends at each radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Apsides {
    /// Perigee radius, m.
    pub perigee: f64,
    /// Apogee radius, m.
    pub apogee: f64,
}

/// The miss distances that bound the conjunctions reaching a probability threshold
/// ([`pc_threshold_radii`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcRadii {
    /// Every conjunction with a miss distance at or below this reaches the threshold, m.
    pub inner: f64,
    /// No conjunction with a miss distance above this reaches the threshold, m.
    pub outer: f64,
}

/// `a·b` rounded up, for `a, b ≥ 0`: the error of the product is exact by a fused multiply-add
/// unless the product is so small that the error underflows, where one ulp is added regardless.
fn mul_up(a: f64, b: f64) -> f64 {
    let p = a * b;
    if libm::fma(a, b, -p) > 0.0 || (p < TINY_PRODUCT && a != 0.0 && b != 0.0) {
        p.next_up()
    } else {
        p
    }
}

/// `a + b` rounded up: Knuth's two-sum gives the rounding error exactly.
fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    if err > 0.0 { s.next_up() } else { s }
}

fn non_negative(x: f64) -> bool {
    x >= 0.0 && x.is_finite()
}

/// The expected number of impacts `Σₖ Fₖ·A·Δtₖ` on a cross-section `A` (m²) over a flux table,
/// every product and sum rounded upward.
///
/// An empty table is no exposure, 0. A sum beyond the largest double is `+∞`, which
/// [`poisson_probability`] takes to 1.
///
/// # Errors
///
/// [`ExposureError::Flux`] or [`ExposureError::Duration`] for a segment with a negative or
/// non-finite value, naming it; [`ExposureError::CrossSection`] for a negative or non-finite area.
pub fn expected_impacts(
    segments: &[FluxSegment],
    cross_section: f64,
) -> Result<f64, ExposureError> {
    if !non_negative(cross_section) {
        return Err(ExposureError::CrossSection(cross_section));
    }
    let mut lambda = 0.0;
    for (index, s) in segments.iter().enumerate() {
        if !non_negative(s.flux) {
            return Err(ExposureError::Flux {
                index,
                value: s.flux,
            });
        }
        if !non_negative(s.duration) {
            return Err(ExposureError::Duration {
                index,
                value: s.duration,
            });
        }
        lambda = add_up(lambda, mul_up(mul_up(s.flux, s.duration), cross_section));
    }
    Ok(lambda)
}

/// The probability of at least one event of a Poisson process of mean `exposure`, `1 − e^{−λ}`,
/// as `−expm1(−λ)` so that a small probability keeps its digits, widened upward (module docs).
///
/// Zero exposure is probability 0 exactly, and `+∞` is 1.
///
/// # Errors
///
/// [`ExposureError::Exposure`] for a negative or NaN exposure.
pub fn poisson_probability(exposure: f64) -> Result<f64, ExposureError> {
    if exposure.is_nan() || exposure < 0.0 {
        return Err(ExposureError::Exposure(exposure));
    }
    if exposure == 0.0 {
        return Ok(0.0);
    }
    let p = -libm::expm1(-exposure);
    Ok((p * EXPM1_ALLOWANCE).next_up().min(1.0))
}

/// The cumulative collision probability `1 − exp(−Σₖ Fₖ·A·Δtₖ)` of a cross-section `A` (m²) over a
/// flux table: [`expected_impacts`] then [`poisson_probability`], so it errs high.
///
/// # Errors
///
/// As [`expected_impacts`].
///
/// # Example
///
/// ```
/// use spacelab_estimation::exposure::{FluxSegment, cumulative_collision_probability};
/// // 1 m² for five Julian years in a flux of 3.4e-5 per m² per year.
/// let year = 3.155_76e7;
/// let table = [FluxSegment { flux: 3.4e-5 / year, duration: 5.0 * year }];
/// let p = cumulative_collision_probability(&table, 1.0)?;
/// assert!((p - 1.69986e-4).abs() < 1e-9 && p < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cumulative_collision_probability(
    segments: &[FluxSegment],
    cross_section: f64,
) -> Result<f64, ExposureError> {
    poisson_probability(expected_impacts(segments, cross_section)?)
}

/// The kinetic-gas encounter rate `ρ·σ·w` (s⁻¹) of a target among objects of spatial density `ρ`
/// (m⁻³) passing inside a cross-section `σ` (m²) at mean relative speed `w` (m/s), rounded upward.
///
/// `σ = πR²` for a combined hard-body radius `R` gives the collision rate, and the cross-section of
/// a screening volume the conjunction rate; times a duration, either is an expected count.
///
/// # Errors
///
/// [`ExposureError::Density`], [`ExposureError::CrossSection`] or
/// [`ExposureError::RelativeSpeed`] for a negative or non-finite input.
///
/// # Example
///
/// ```
/// use core::f64::consts::PI;
/// use spacelab_estimation::exposure::{encounter_rate, isotropic_mean_relative_speed};
/// // 1e-8 objects per km³ at 550 km, a 5 km screening sphere, one year.
/// let w = isotropic_mean_relative_speed(6_928_137.0, 3.986_004_418e14)?;
/// let per_second = encounter_rate(1e-17, PI * 5e3 * 5e3, w)?;
/// let per_year = per_second * 3.155_76e7;
/// assert!((per_year - 239.4).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn encounter_rate(
    density: f64,
    cross_section: f64,
    relative_speed: f64,
) -> Result<f64, ExposureError> {
    if !non_negative(density) {
        return Err(ExposureError::Density(density));
    }
    if !non_negative(cross_section) {
        return Err(ExposureError::CrossSection(cross_section));
    }
    if !non_negative(relative_speed) {
        return Err(ExposureError::RelativeSpeed(relative_speed));
    }
    Ok(mul_up(mul_up(density, cross_section), relative_speed))
}

/// The mean relative speed `(4/π)·√(μ/r)` (m/s) between circular orbits of radius `r` (m) about
/// `μ` (m³/s²) whose normals are uniform on the sphere: the mean of `2v|sin(ψ/2)|` over a uniform
/// heading difference `ψ`.
///
/// # Errors
///
/// [`ExposureError::Orbit`] unless `r` and `μ` are positive and finite.
pub fn isotropic_mean_relative_speed(radius: f64, mu: f64) -> Result<f64, ExposureError> {
    if !(radius > 0.0 && radius.is_finite() && mu > 0.0 && mu.is_finite()) {
        return Err(ExposureError::Orbit { radius, mu });
    }
    Ok(core::f64::consts::FRAC_2_PI * 2.0 * libm::sqrt(mu / radius))
}

/// The volume `(4π/3)(b − a)(a² + ab + b²)` (m³) of the shell between radii `a` and `b` (m), in the
/// factored form that keeps a thin shell's digits.
///
/// # Errors
///
/// [`ExposureError::Shell`] unless `0 ≤ a < b`, both finite.
pub fn shell_volume(inner: f64, outer: f64) -> Result<f64, ExposureError> {
    if !(inner >= 0.0 && outer > inner && outer.is_finite()) {
        return Err(ExposureError::Shell { inner, outer });
    }
    let (a, b) = (inner, outer);
    Ok(4.0 * core::f64::consts::FRAC_PI_3 * (b - a) * (a * a + a * b + b * b))
}

fn check_apsides(index: usize, orbit: Apsides) -> Result<(), ExposureError> {
    let (q, big_q) = (orbit.perigee, orbit.apogee);
    if q > 0.0 && big_q >= q && big_q.is_finite() {
        Ok(())
    } else {
        Err(ExposureError::Apsides {
            index,
            perigee: q,
            apogee: big_q,
        })
    }
}

/// The fraction of the period spent below radius `r`: 0 at or below perigee, 1 at or above apogee,
/// a step at `r = q` for a circular orbit.
fn fraction_below(q: f64, big_q: f64, r: f64) -> f64 {
    if r <= q {
        return 0.0;
    }
    if r >= big_q {
        return 1.0;
    }
    let a = 0.5 * q + 0.5 * big_q;
    let s = libm::sqrt(r - q) * libm::sqrt(big_q - r);
    (libm::atan2(s, a - r) - s / a) / core::f64::consts::PI
}

/// The fraction of its period an orbit of the given apsides spends at radii in `[lower, upper)`
/// (m), by Kepler's equation (module docs). A circular orbit spends all of it in the bin that holds
/// its radius and none elsewhere.
///
/// # Errors
///
/// [`ExposureError::Apsides`] unless `0 < perigee ≤ apogee`, both finite;
/// [`ExposureError::Shell`] unless `0 ≤ lower < upper`, both finite.
pub fn radial_time_fraction(orbit: Apsides, lower: f64, upper: f64) -> Result<f64, ExposureError> {
    check_apsides(0, orbit)?;
    if !(lower >= 0.0 && upper > lower && upper.is_finite()) {
        return Err(ExposureError::Shell {
            inner: lower,
            outer: upper,
        });
    }
    let (q, big_q) = (orbit.perigee, orbit.apogee);
    // F is non-decreasing; the difference of two roundings is not, by an ulp at most.
    Ok((fraction_below(q, big_q, upper) - fraction_below(q, big_q, lower)).max(0.0))
}

/// The time-averaged number density (m⁻³) of a catalogue in each radial bin `[edges[k],
/// edges[k+1])`, written to `density[k]`: each orbit's [`radial_time_fraction`] in the bin, summed,
/// over the bin's [`shell_volume`]. Returns the number of objects the bins hold on average, which
/// is below the catalogue's size by the time its orbits spend outside the edges.
///
/// # Errors
///
/// [`ExposureError::Edges`] for fewer than two edges or edges not strictly increasing, finite and
/// non-negative; [`ExposureError::Output`] unless `density` has one entry per bin;
/// [`ExposureError::Apsides`] for an orbit outside its domain, naming it. Nothing is written on an
/// error in the edges or the output; on an orbit's error, `density` holds partial sums.
pub fn spatial_density(
    orbits: &[Apsides],
    edges: &[f64],
    density: &mut [f64],
) -> Result<f64, ExposureError> {
    let increasing = edges.len() >= 2
        && edges[0] >= 0.0
        && edges[edges.len() - 1].is_finite()
        && edges.windows(2).all(|w| w[1] > w[0]);
    if !increasing {
        return Err(ExposureError::Edges);
    }
    let bins = edges.len() - 1;
    if density.len() != bins {
        return Err(ExposureError::Output {
            bins,
            len: density.len(),
        });
    }
    density.fill(0.0);
    for (index, &orbit) in orbits.iter().enumerate() {
        check_apsides(index, orbit)?;
        let (q, big_q) = (orbit.perigee, orbit.apogee);
        let mut below = fraction_below(q, big_q, edges[0]);
        for (k, &edge) in edges[1..].iter().enumerate() {
            let next = fraction_below(q, big_q, edge);
            density[k] += (next - below).max(0.0);
            below = next;
        }
    }
    let mut held = 0.0;
    for (k, d) in density.iter_mut().enumerate() {
        held += *d;
        *d /= shell_volume(edges[k], edges[k + 1])?;
    }
    Ok(held)
}

/// The miss distances `inner` and `outer` (m) between which the boundary of `{d : Pc(d) ≥ Pₜ}`
/// lies, for an isotropic Gaussian position error of standard deviation `sigma` (m) in the
/// encounter plane and a hard-body disc of radius `hard_body_radius` (m) (module docs):
/// `outer = R + d_c` rounded up, `inner = max(d_c − R, 0)` rounded down,
/// `d_c = σ√(2 ln(R²/(2σ²Pₜ)))`. When `Pₜ ≥ R²/2σ²` no conjunction reaches the threshold, and both
/// are 0.
///
/// # Errors
///
/// [`ExposureError::Encounter`] unless both lengths are positive and finite with `R²/2σ²` a finite
/// normal double; [`ExposureError::Threshold`] unless `0 < Pₜ < 1` with `R²/(2σ²Pₜ)` finite.
pub fn pc_threshold_radii(
    hard_body_radius: f64,
    sigma: f64,
    threshold: f64,
) -> Result<PcRadii, ExposureError> {
    let (r, s) = (hard_body_radius, sigma);
    let ratio = r / s;
    let y = 0.5 * ratio * ratio;
    if !(r > 0.0
        && r.is_finite()
        && s > 0.0
        && s.is_finite()
        && y >= f64::MIN_POSITIVE
        && y.is_finite())
    {
        return Err(ExposureError::Encounter {
            hard_body_radius: r,
            sigma: s,
        });
    }
    let z = y / threshold;
    if !(threshold > 0.0 && threshold < 1.0 && z.is_finite()) {
        return Err(ExposureError::Threshold(threshold));
    }
    // ln(y/Pt): the quotient carries three roundings and log 0.72 ulp of its result (H-libm), so
    // 8u(1 + |ln|) covers both with room for the arithmetic below.
    let log = libm::log(z);
    let slack = 8.0 * U * (1.0 + log.abs());
    let (log_lo, log_hi) = (log - slack, log + slack);
    if log_hi <= 0.0 {
        return Ok(PcRadii {
            inner: 0.0,
            outer: 0.0,
        });
    }
    let reach_hi = s * libm::sqrt(2.0 * log_hi);
    let outer = (r + reach_hi) * (1.0 + 8.0 * U);
    let inner = if log_lo > 0.0 {
        let reach_lo = s * libm::sqrt(2.0 * log_lo);
        ((reach_lo - r) - 8.0 * U * (reach_lo + r)).max(0.0)
    } else {
        0.0
    };
    Ok(PcRadii { inner, outer })
}
