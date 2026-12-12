//! Communications antenna: access is where the link budget closes.
//!
//! A ground-station or relay link is available when the received carrier-to-noise density exceeds
//! what the waveform needs — `C/N₀ ≥ C/N₀_req`, i.e. link margin `≥ 0`. As the satellite rises the
//! slant range shortens (free-space path loss drops) and the atmospheric slant path thins, so the
//! margin is **monotone increasing in elevation**. That monotonicity is the whole design: the
//! budget has a single break-even elevation `ε_link` where the margin crosses zero, and access is
//! exactly `ε ≥ ε_link`. So a [`CommsAntenna`] evaluates the budget once, at construction, to find
//! `ε_link`, and *is* an [`ElevationMask`] at it — inheriting the mask's exact, square-root-free
//! `g`, `covered` and derived rate bound rather than carrying a second, harder-to-bound switching
//! function.
//!
//! The slant range uses a reference altitude (a spherical `d(ε)`); for a near-circular orbit that
//! is the operating altitude. Eccentric orbits vary it, which shifts `ε_link` by the margin's slope
//! there — a documented approximation, not a hidden one.
//!
//! `derivations/comms_link_budget.mac` derives the slant range from the triangle, the sign of
//! `dd/dε` that makes the margin monotone (for `L_atm ≥ 0`), and the dB budget as the log of the
//! linear one; `derivations/comms_link_budget.gp` evaluates them at 120 digits for the gates in
//! `tests/comms_gates.rs`.
//!
//! # Data volume
//!
//! An adaptive-coding link carries the rate of the fastest waveform that closes. Given steps
//! `(R_k, C/N₀_k)` with both strictly increasing, [`step_elevations`] gives each step's break-even
//! elevation `ε_k` on one budget — non-decreasing in `k`, since the margin is monotone — and the
//! rate is the step function `R(ε) = R_k` on `[ε_k, ε_{k+1})`, 0 below `ε_1`. Over a span its
//! integral is `Σ_k (R_k − R_{k−1}) D_k` with `R_0 = 0`, `D_k` the time spent at or above `ε_k`:
//! Abel's summation of `Σ_k R_k (D_k − D_{k+1})`, the time spent in each band, since the set above
//! a higher elevation lies inside the set above a lower one. [`data_volume`] evaluates it on
//! enclosures of the `D_k`; the coefficients are positive, so the enclosure carries through.
//! `derivations/contact_volume.mac` derives the summation, the nesting and a circular pass's
//! closed form; `derivations/contact_volume.gp` re-derives the pass by root-finding at 60 digits
//! for the gate in `spacelab-coverage`'s `tests/contact_volume.rs`.

use crate::{AccessGeometry, Constraint, ElevationMask, OrbitBound, SensorError};

/// Speed of light, m/s, exact in the SI.
const C_LIGHT: f64 = 299_792_458.0;
/// `−10·log₁₀(k)` with the exact SI `k = 1.380649e−23 J/K`: the Boltzmann term of the C/N₀
/// equation, dBW/(K·Hz), at the 40 digits `derivations/comms_link_budget.mac` prints. The
/// customary `228.6` is this rounded to a tenth, 8.3e-4 dB high.
const BOLTZMANN_DB: f64 = 228.599_167_173_217_665_290_149_523_363_082_850_124_6;
/// WGS-84 equatorial radius, m — the reference sphere for the slant-range model.
const EARTH_RADIUS: f64 = 6_378_137.0;

/// A one-way communications link budget. All powers in dB; the constraint it produces is an
/// elevation mask at the elevation where the margin reaches zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommsBudget {
    /// Transmitter effective isotropic radiated power, dBW.
    pub eirp_dbw: f64,
    /// Receiver figure of merit `G/T`, dB/K.
    pub g_over_t_db: f64,
    /// Carrier frequency, Hz.
    pub frequency_hz: f64,
    /// Required carrier-to-noise density for the waveform, dBHz.
    pub required_cn0_dbhz: f64,
    /// Atmospheric loss at zenith, dB; scaled by `1/sin ε` along the slant path.
    pub zenith_atmo_db: f64,
    /// Reference altitude for the slant-range model, m.
    pub reference_altitude_m: f64,
    /// Hard elevation floor, rad: no link below it whatever the budget says (horizon obstruction).
    pub floor_elevation_rad: f64,
}

impl CommsBudget {
    /// Slant range to the satellite at elevation `eps`, m, on the reference sphere:
    /// `d = √((Rₑ+h)² − (Rₑ cos ε)²) − Rₑ sin ε`.
    #[must_use]
    pub fn slant_range(&self, eps: f64) -> f64 {
        let rs = EARTH_RADIUS + self.reference_altitude_m;
        let horizontal = EARTH_RADIUS * libm::cos(eps);
        libm::sqrt(rs * rs - horizontal * horizontal) - EARTH_RADIUS * libm::sin(eps)
    }

    /// Received `C/N₀` at elevation `eps`, dBHz:
    /// `EIRP + G/T − FSPL(d, f) − L_atm/sin ε − 10·log₁₀(k)`.
    #[must_use]
    pub fn cn0_dbhz(&self, eps: f64) -> f64 {
        let d = self.slant_range(eps);
        let fspl =
            20.0 * libm::log10(4.0 * core::f64::consts::PI * d * self.frequency_hz / C_LIGHT);
        let atmo = self.zenith_atmo_db / libm::sin(eps);
        self.eirp_dbw + self.g_over_t_db - fspl - atmo + BOLTZMANN_DB
    }

    /// Link margin at elevation `eps`, dB. Monotone increasing in `eps` on `(0, π/2]`.
    #[must_use]
    pub fn margin_db(&self, eps: f64) -> f64 {
        self.cn0_dbhz(eps) - self.required_cn0_dbhz
    }

    /// The lowest elevation at which the margin is non-negative, in `[floor, π/2]`, by bisection
    /// on the monotone margin. `None` if the link does not close even at zenith.
    #[must_use]
    pub fn break_even_elevation(&self) -> Option<f64> {
        let hi = core::f64::consts::FRAC_PI_2;
        let lo = self.floor_elevation_rad.max(1e-4); // sin ε must stay away from 0
        if self.margin_db(hi) < 0.0 {
            return None; // never closes, even overhead
        }
        if self.margin_db(lo) >= 0.0 {
            return Some(lo); // closes already at the floor
        }
        let (mut a, mut b) = (lo, hi);
        for _ in 0..60 {
            let m = f64::midpoint(a, b);
            if self.margin_db(m) >= 0.0 {
                b = m;
            } else {
                a = m;
            }
        }
        Some(b)
    }
}

/// A communications-antenna access constraint: the elevation mask the [`CommsBudget`] implies.
///
/// # Example
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use spacelab_sensors::{CommsAntenna, CommsBudget};
///
/// // An X-band LEO downlink (the module tests' budget).
/// let budget = CommsBudget {
///     eirp_dbw: 18.0,
///     g_over_t_db: 30.0,
///     frequency_hz: 8.2e9,
///     required_cn0_dbhz: 95.0,
///     zenith_atmo_db: 0.5,
///     reference_altitude_m: 7.0e5,
///     floor_elevation_rad: 5f64.to_radians(),
/// };
/// // Straight overhead the slant range is the altitude.
/// assert!((budget.slant_range(FRAC_PI_2) - 7.0e5).abs() < 1e-6);
/// // The antenna masks at the elevation where the margin crosses zero, its defining equation.
/// let eps = CommsAntenna::from_budget(&budget)?.break_even_elevation();
/// assert!((0.0..1e-9).contains(&budget.margin_db(eps)));
/// assert!(budget.margin_db(eps - 1e-6) < 0.0);
/// # Ok::<(), spacelab_sensors::SensorError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommsAntenna {
    mask: ElevationMask,
    break_even_rad: f64,
}

impl CommsAntenna {
    /// Build from a link budget: solve for the break-even elevation and mask there.
    ///
    /// # Errors
    ///
    /// [`SensorError::LinkNeverCloses`] if the margin is negative even at zenith;
    /// [`SensorError::ElevationOutOfRange`] if the resulting elevation is not inside `(-π/2, π/2)`.
    pub fn from_budget(budget: &CommsBudget) -> Result<Self, SensorError> {
        let eps = budget
            .break_even_elevation()
            .ok_or(SensorError::LinkNeverCloses)?;
        Ok(Self {
            mask: ElevationMask::new(eps)?,
            break_even_rad: eps,
        })
    }

    /// The break-even elevation, rad — the mask this antenna imposes.
    #[must_use]
    pub const fn break_even_elevation(self) -> f64 {
        self.break_even_rad
    }
}

impl Constraint for CommsAntenna {
    fn g(&self, geom: &AccessGeometry) -> f64 {
        self.mask.g(geom)
    }

    fn covered(&self, geom: &AccessGeometry) -> bool {
        self.mask.covered(geom)
    }

    fn max_rate(&self, orbit: &OrbitBound, frame_rate: f64) -> f64 {
        self.mask.max_rate(orbit, frame_rate)
    }
}

/// One step of an adaptive-coding rate table: the information rate a waveform carries and the
/// `C/N₀` it needs to close.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateStep {
    /// The rate, bit/s, finite and positive.
    pub rate_bps: f64,
    /// The `C/N₀` the waveform needs, dBHz, finite.
    pub required_cn0_dbhz: f64,
}

/// An interval `[lower, upper]` that holds a quantity, with the value computed for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Enclosure {
    /// The lower end.
    pub lower: f64,
    /// The computed value, between the ends.
    pub value: f64,
    /// The upper end.
    pub upper: f64,
}

/// Why a rate table, a budget or a volume was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ContactError {
    /// An input is not finite or lies outside its domain.
    OutOfDomain {
        /// The input, by the name of its field.
        quantity: &'static str,
        /// The step's or the duration's index for a per-step input, 0 for a budget field.
        index: usize,
        /// The value given.
        value: f64,
    },
    /// The rate table has no step.
    NoSteps,
    /// Step `index`'s rate or required `C/N₀` is not above step `index − 1`'s.
    NotIncreasing {
        /// `rate_bps` or `required_cn0_dbhz`.
        quantity: &'static str,
        /// The step that is not above its predecessor.
        index: usize,
    },
    /// The durations are not one per step.
    LengthMismatch {
        /// The steps given.
        steps: usize,
        /// The durations given.
        durations: usize,
    },
    /// The volume exceeds the largest finite double: each input is in its domain, but together
    /// they are too large.
    Overflow,
}

impl core::fmt::Display for ContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfDomain {
                quantity,
                index,
                value,
            } => write!(
                f,
                "{quantity} = {value} (index {index}) is outside its domain"
            ),
            Self::NoSteps => write!(f, "the rate table has no step"),
            Self::NotIncreasing { quantity, index } => {
                write!(
                    f,
                    "step {index}'s {quantity} is not above the step before it"
                )
            }
            Self::LengthMismatch { steps, durations } => {
                write!(f, "{durations} durations for {steps} steps")
            }
            Self::Overflow => write!(f, "the volume exceeds the largest finite double"),
        }
    }
}

impl core::error::Error for ContactError {}

const fn out_of_domain(quantity: &'static str, index: usize, value: f64) -> ContactError {
    ContactError::OutOfDomain {
        quantity,
        index,
        value,
    }
}

/// Check a rate table: at least one step, every rate finite and positive, every required `C/N₀`
/// finite, both strictly increasing from step to step.
///
/// # Errors
///
/// [`ContactError::NoSteps`], [`ContactError::OutOfDomain`] naming the first bad field, or
/// [`ContactError::NotIncreasing`] at the first step not above its predecessor.
pub fn check_rate_steps(steps: &[RateStep]) -> Result<(), ContactError> {
    if steps.is_empty() {
        return Err(ContactError::NoSteps);
    }
    for (k, s) in steps.iter().enumerate() {
        if !(s.rate_bps.is_finite() && s.rate_bps > 0.0) {
            return Err(out_of_domain("rate_bps", k, s.rate_bps));
        }
        if !s.required_cn0_dbhz.is_finite() {
            return Err(out_of_domain("required_cn0_dbhz", k, s.required_cn0_dbhz));
        }
    }
    for (k, pair) in steps.windows(2).enumerate() {
        let index = k + 1;
        if pair[1].rate_bps <= pair[0].rate_bps {
            return Err(ContactError::NotIncreasing {
                quantity: "rate_bps",
                index,
            });
        }
        if pair[1].required_cn0_dbhz <= pair[0].required_cn0_dbhz {
            return Err(ContactError::NotIncreasing {
                quantity: "required_cn0_dbhz",
                index,
            });
        }
    }
    Ok(())
}

impl CommsBudget {
    /// Check the budget's domain: every field finite, the frequency and the reference altitude
    /// positive, the zenith loss at least 0 (where the margin is monotone in elevation,
    /// `derivations/comms_link_budget.mac`), the floor inside `(−π/2, π/2)`.
    ///
    /// # Errors
    ///
    /// [`ContactError::OutOfDomain`] naming the first field outside its domain, index 0.
    pub fn check(&self) -> Result<(), ContactError> {
        let half = core::f64::consts::FRAC_PI_2;
        let fields = [
            ("eirp_dbw", self.eirp_dbw, self.eirp_dbw.is_finite()),
            (
                "g_over_t_db",
                self.g_over_t_db,
                self.g_over_t_db.is_finite(),
            ),
            (
                "frequency_hz",
                self.frequency_hz,
                self.frequency_hz.is_finite() && self.frequency_hz > 0.0,
            ),
            (
                "required_cn0_dbhz",
                self.required_cn0_dbhz,
                self.required_cn0_dbhz.is_finite(),
            ),
            (
                "zenith_atmo_db",
                self.zenith_atmo_db,
                self.zenith_atmo_db.is_finite() && self.zenith_atmo_db >= 0.0,
            ),
            (
                "reference_altitude_m",
                self.reference_altitude_m,
                self.reference_altitude_m.is_finite() && self.reference_altitude_m > 0.0,
            ),
            (
                "floor_elevation_rad",
                self.floor_elevation_rad,
                self.floor_elevation_rad > -half && self.floor_elevation_rad < half,
            ),
        ];
        match fields.into_iter().find(|f| !f.2) {
            Some((quantity, value, _)) => Err(out_of_domain(quantity, 0, value)),
            None => Ok(()),
        }
    }
}

/// Each step's break-even elevation on `budget`, in the steps' order: the budget's
/// [`CommsBudget::break_even_elevation`] with its required `C/N₀` replaced by the step's, `None`
/// for a step that does not close even at zenith.
///
/// The elevations are non-decreasing: the bisections start on one interval, and where two first
/// disagree the step that needs the higher `C/N₀` moves up from that midpoint and the other down;
/// a step that does not close is followed only by steps that do not close. Each is the closing end
/// of its bisection, where the computed margin is at least 0, so a window scanned at it is a window
/// in which that step closes.
///
/// # Errors
///
/// [`CommsBudget::check`]'s and [`check_rate_steps`]'s.
///
/// # Example
///
/// ```
/// use spacelab_sensors::CommsBudget;
/// use spacelab_sensors::comms::{RateStep, step_elevations};
///
/// let budget = CommsBudget {
///     eirp_dbw: 18.0,
///     g_over_t_db: 30.0,
///     frequency_hz: 8.2e9,
///     required_cn0_dbhz: 0.0, // replaced by each step's
///     zenith_atmo_db: 0.5,
///     reference_altitude_m: 7.0e5,
///     floor_elevation_rad: 5f64.to_radians(),
/// };
/// let steps = [
///     RateStep { rate_bps: 1e6, required_cn0_dbhz: 90.0 },
///     RateStep { rate_bps: 1e7, required_cn0_dbhz: 95.0 },
///     RateStep { rate_bps: 1e8, required_cn0_dbhz: 120.0 },
/// ];
/// let e: Vec<Option<f64>> = step_elevations(&budget, &steps)?.collect();
/// let (e1, e2) = (e[0].unwrap(), e[1].unwrap());
/// assert!(e1 < e2 && budget.cn0_dbhz(e2) >= 95.0);
/// // 120 dBHz is out of reach even overhead: that step never closes.
/// assert_eq!(e[2], None);
/// # Ok::<(), spacelab_sensors::comms::ContactError>(())
/// ```
pub fn step_elevations<'a>(
    budget: &CommsBudget,
    steps: &'a [RateStep],
) -> Result<impl Iterator<Item = Option<f64>> + 'a, ContactError> {
    budget.check()?;
    check_rate_steps(steps)?;
    let b = *budget;
    Ok(steps.iter().map(move |s| {
        CommsBudget {
            required_cn0_dbhz: s.required_cn0_dbhz,
            ..b
        }
        .break_even_elevation()
    }))
}

/// The data volume, bits, of a rate table over a span, from `durations_s[k]`, an enclosure of the
/// time the span spends at or above step `k`'s elevation, s: `Σ_k (R_k − R_{k−1}) D_k`, `R_0 = 0`,
/// on each end and on the value. A step that never closes has `D_k = 0`.
///
/// The coefficients are positive, so the ends enclose the volume whenever the durations' ends
/// enclose the durations; each difference, product and sum is rounded to nearest, not outward.
///
/// # Errors
///
/// [`check_rate_steps`]'s; [`ContactError::LengthMismatch`] unless there is one duration per
/// step; [`ContactError::OutOfDomain`] (`durations_s`, its index) for a duration whose ends are not
/// finite, whose value is negative, or whose ends do not hold its value;
/// [`ContactError::Overflow`] for a volume past the largest finite double.
///
/// # Example
///
/// ```
/// use spacelab_sensors::comms::{Enclosure, RateStep, data_volume};
///
/// let steps = [
///     RateStep { rate_bps: 1.0, required_cn0_dbhz: 60.0 },
///     RateStep { rate_bps: 3.0, required_cn0_dbhz: 65.0 },
///     RateStep { rate_bps: 6.0, required_cn0_dbhz: 70.0 },
/// ];
/// let d = |x: f64| Enclosure { lower: x - 0.5, value: x, upper: x + 0.5 };
/// let v = data_volume(&steps, &[d(10.0), d(4.0), d(1.0)])?;
/// // 6 s in the first band, 3 s in the second, 1 s in the third: 1·6 + 3·3 + 6·1 = 21.
/// assert_eq!(v.value, 21.0);
/// assert_eq!((v.lower, v.upper), (18.0, 24.0));
/// # Ok::<(), spacelab_sensors::comms::ContactError>(())
/// ```
pub fn data_volume(
    steps: &[RateStep],
    durations_s: &[Enclosure],
) -> Result<Enclosure, ContactError> {
    check_rate_steps(steps)?;
    if durations_s.len() != steps.len() {
        return Err(ContactError::LengthMismatch {
            steps: steps.len(),
            durations: durations_s.len(),
        });
    }
    let mut volume = Enclosure {
        lower: 0.0,
        value: 0.0,
        upper: 0.0,
    };
    let mut below = 0.0;
    for (k, (s, d)) in steps.iter().zip(durations_s).enumerate() {
        let ordered = d.lower <= d.value && d.value <= d.upper;
        if !(ordered && d.lower.is_finite() && d.upper.is_finite() && d.value >= 0.0) {
            return Err(out_of_domain("durations_s", k, d.value));
        }
        let step = s.rate_bps - below;
        volume.lower += step * d.lower;
        volume.value += step * d.value;
        volume.upper += step * d.upper;
        below = s.rate_bps;
    }
    if volume.lower.is_finite() && volume.value.is_finite() && volume.upper.is_finite() {
        Ok(volume)
    } else {
        Err(ContactError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    // An X-band LEO downlink: high-gain satellite EIRP, a mid-size ground station.
    fn x_band() -> CommsBudget {
        CommsBudget {
            eirp_dbw: 18.0,
            g_over_t_db: 30.0,
            frequency_hz: 8.2e9,
            // High enough that the link fails near the horizon and closes only higher up, so the
            // break-even elevation is a real crossing rather than the floor.
            required_cn0_dbhz: 95.0,
            zenith_atmo_db: 0.5,
            reference_altitude_m: 700e3,
            floor_elevation_rad: 5f64.to_radians(),
        }
    }

    #[test]
    fn margin_increases_with_elevation() {
        let b = x_band();
        let mut prev = f64::NEG_INFINITY;
        for deg in [5.0_f64, 10.0, 20.0, 40.0, 70.0, 89.0] {
            let m = b.margin_db(deg.to_radians());
            assert!(m > prev, "margin not monotone at {deg}°: {m} <= {prev}");
            prev = m;
        }
    }

    #[test]
    fn break_even_is_where_the_margin_crosses_zero() {
        let b = x_band();
        let eps = b.break_even_elevation().unwrap();
        assert!(
            b.margin_db(eps).abs() < 1e-3,
            "margin at break-even is {}",
            b.margin_db(eps)
        );
        assert!(
            b.margin_db(eps + 1e-3) > 0.0 && b.margin_db(eps - 1e-3) < 0.0,
            "not a sign change"
        );
    }

    #[test]
    fn a_stronger_link_lowers_the_required_elevation() {
        let weak = x_band();
        let strong = CommsBudget {
            eirp_dbw: 28.0,
            ..weak
        };
        let (ew, es) = (
            CommsAntenna::from_budget(&weak)
                .unwrap()
                .break_even_elevation(),
            CommsAntenna::from_budget(&strong)
                .unwrap()
                .break_even_elevation(),
        );
        assert!(
            es < ew,
            "10 dB more EIRP should lower the mask: {es} vs {ew}"
        );
    }

    #[test]
    fn a_hopeless_link_is_rejected() {
        let b = CommsBudget {
            eirp_dbw: -50.0,
            ..x_band()
        };
        assert_eq!(
            CommsAntenna::from_budget(&b),
            Err(SensorError::LinkNeverCloses)
        );
    }

    const fn step(rate_bps: f64, required_cn0_dbhz: f64) -> RateStep {
        RateStep {
            rate_bps,
            required_cn0_dbhz,
        }
    }

    const fn exact(x: f64) -> Enclosure {
        Enclosure {
            lower: x,
            value: x,
            upper: x,
        }
    }

    /// A step below the floor's `C/N0` (92 dBHz) closes at the floor; above it each step closes
    /// higher than the last, the margin at least 0 there; a step past the zenith's (108.5 dBHz)
    /// never closes, nor any after it.
    #[test]
    fn step_elevations_rise_with_the_threshold_and_stop_past_zenith() {
        let b = x_band();
        let zenith = b.cn0_dbhz(core::f64::consts::FRAC_PI_2);
        let steps = [
            step(1e5, 70.0),
            step(1e6, 95.0),
            step(1e7, 100.0),
            step(1e8, zenith - 1e-9),
            step(2e8, zenith + 1e-3),
            step(4e8, zenith + 10.0),
        ];
        let e: Vec<Option<f64>> = step_elevations(&b, &steps).unwrap().collect();
        assert_eq!(e[0], Some(b.floor_elevation_rad));
        for k in 1..4 {
            let (lo, hi) = (e[k - 1].unwrap(), e[k].unwrap());
            assert!(lo < hi, "step {k}: {hi} not above {lo}");
            assert!(b.cn0_dbhz(hi) >= steps[k].required_cn0_dbhz, "step {k}");
        }
        assert_eq!(&e[4..], &[None, None]);
    }

    #[test]
    fn a_bad_rate_table_is_refused_by_name() {
        let ok = [step(1e6, 80.0), step(2e6, 83.0)];
        assert_eq!(check_rate_steps(&ok), Ok(()));
        assert_eq!(check_rate_steps(&[]), Err(ContactError::NoSteps));
        let cases: [(&[RateStep], ContactError); 6] = [
            (&[step(0.0, 80.0)], out_of_domain("rate_bps", 0, 0.0)),
            (
                &[step(1e6, 80.0), step(f64::INFINITY, 90.0)],
                out_of_domain("rate_bps", 1, f64::INFINITY),
            ),
            (
                &[step(1e6, f64::NEG_INFINITY)],
                out_of_domain("required_cn0_dbhz", 0, f64::NEG_INFINITY),
            ),
            (
                &[step(1e6, 80.0), step(1e6, 83.0)],
                ContactError::NotIncreasing {
                    quantity: "rate_bps",
                    index: 1,
                },
            ),
            (
                &[step(1e6, 80.0), step(2e6, 83.0), step(3e6, 83.0)],
                ContactError::NotIncreasing {
                    quantity: "required_cn0_dbhz",
                    index: 2,
                },
            ),
            (
                &[step(2e6, 80.0), step(1e6, 83.0)],
                ContactError::NotIncreasing {
                    quantity: "rate_bps",
                    index: 1,
                },
            ),
        ];
        for (steps, want) in cases {
            assert_eq!(check_rate_steps(steps), Err(want));
            assert_eq!(step_elevations(&x_band(), steps).err(), Some(want));
            assert_eq!(
                data_volume(steps, &vec![exact(1.0); steps.len()]),
                Err(want)
            );
        }
    }

    #[test]
    fn a_budget_outside_its_domain_is_refused_by_name() {
        let ok = [step(1e6, 80.0), step(2e6, 83.0)];
        let half = core::f64::consts::FRAC_PI_2;
        let budgets = [
            (
                CommsBudget {
                    eirp_dbw: f64::NAN,
                    ..x_band()
                },
                "eirp_dbw",
            ),
            (
                CommsBudget {
                    g_over_t_db: f64::INFINITY,
                    ..x_band()
                },
                "g_over_t_db",
            ),
            (
                CommsBudget {
                    frequency_hz: 0.0,
                    ..x_band()
                },
                "frequency_hz",
            ),
            (
                CommsBudget {
                    required_cn0_dbhz: f64::NAN,
                    ..x_band()
                },
                "required_cn0_dbhz",
            ),
            (
                CommsBudget {
                    zenith_atmo_db: -0.1,
                    ..x_band()
                },
                "zenith_atmo_db",
            ),
            (
                CommsBudget {
                    reference_altitude_m: 0.0,
                    ..x_band()
                },
                "reference_altitude_m",
            ),
            (
                CommsBudget {
                    floor_elevation_rad: half,
                    ..x_band()
                },
                "floor_elevation_rad",
            ),
            (
                CommsBudget {
                    floor_elevation_rad: f64::NAN,
                    ..x_band()
                },
                "floor_elevation_rad",
            ),
        ];
        for (b, quantity) in budgets {
            assert!(
                matches!(b.check(), Err(ContactError::OutOfDomain { quantity: q, index: 0, .. }) if q == quantity),
                "{quantity}: {:?}",
                b.check()
            );
            assert!(step_elevations(&b, &ok).is_err(), "{quantity}");
        }
        assert_eq!(x_band().check(), Ok(()));
    }

    #[test]
    fn a_bad_duration_is_refused_by_its_index() {
        let steps = [step(1.0, 60.0), step(2.0, 70.0)];
        assert_eq!(
            data_volume(&steps, &[exact(1.0)]),
            Err(ContactError::LengthMismatch {
                steps: 2,
                durations: 1
            })
        );
        let bad = [
            Enclosure {
                lower: 0.0,
                value: -1.0,
                upper: 0.0,
            },
            Enclosure {
                lower: 2.0,
                value: 1.0,
                upper: 3.0,
            },
            Enclosure {
                lower: 0.0,
                value: 1.0,
                upper: 0.5,
            },
            Enclosure {
                lower: 0.0,
                value: f64::NAN,
                upper: 1.0,
            },
            Enclosure {
                lower: f64::NEG_INFINITY,
                value: 1.0,
                upper: 1.0,
            },
            Enclosure {
                lower: 0.0,
                value: 1.0,
                upper: f64::INFINITY,
            },
        ];
        for d in bad {
            assert!(
                matches!(
                    data_volume(&steps, &[exact(1.0), d]),
                    Err(ContactError::OutOfDomain {
                        quantity: "durations_s",
                        index: 1,
                        ..
                    })
                ),
                "{d:?}"
            );
        }
        let huge = [step(1.0, 60.0), step(f64::MAX, 70.0)];
        assert_eq!(
            data_volume(&huge, &[exact(1.0), exact(2.0)]),
            Err(ContactError::Overflow)
        );
    }

    /// Abel's summation on exact inputs: the volume of the bands, `Σ R_k (D_k − D_(k+1))`, is the
    /// volume of the differences of the rates; a step that never closes adds nothing.
    #[test]
    fn the_volume_is_the_rate_of_each_band_times_its_time() {
        let steps = [
            step(2.0, 60.0),
            step(5.0, 65.0),
            step(11.0, 70.0),
            step(13.0, 75.0),
        ];
        let d = [16.0, 8.0, 2.0, 0.0];
        let bands: f64 = (0..4)
            .map(|k| steps[k].rate_bps * (d[k] - d.get(k + 1).copied().unwrap_or(0.0)))
            .sum();
        let v = data_volume(&steps, &d.map(exact)).unwrap();
        assert_eq!(v, exact(bands));
        assert_eq!(bands, 2.0 * 8.0 + 5.0 * 6.0 + 11.0 * 2.0);
    }
}
