//! Design-time sensor calculators: what an optical imager or a SAR of given parameters will see from
//! a given altitude, in closed form (plan 18 Ф31.N).
//!
//! [`optical`] gives the ground sample distance and the swath, the modulation transfer function of
//! the optics, the detector, the smear and the jitter, the signal-to-noise ratio of a pixel, and
//! the NIIRS GIQE 5 predicts (`derivations/giqe5.mac`, `tests/giqe5_gates.rs`).
//! [`sar`] gives the resolutions, the noise-equivalent sigma zero and the pulse timing that bounds
//! the pulse repetition frequency. Each is a closed form derived in `derivations/optical_design.mac`
//! or `derivations/sar_design.mac` and recomputed by another route in the matching `.gp` file; the
//! gates are in `tests/design_gates.rs`.
//!
//! # The look geometry
//!
//! Both rest on one triangle: a satellite at `r_s = R + h` over a sphere of radius `R`, a line of
//! sight `η` off nadir in a plane through nadir. It meets the ground at incidence `θ`,
//! `sin θ = (r_s/R) sin η`, at the Earth-central angle `λ = θ − η`, after the slant range
//! `ρ = r_s cos η − R cos θ` (`derivations/sar_incidence.mac` for the incidence, `optical_design.mac`
//! (1) for the range). The range is evaluated as `h(2R + h)/(r_s cos η + R cos θ)`, the same number
//! without the cancellation at nadir. `R` is the caller's: the equatorial radius, a mean radius, or
//! the local radius of curvature in the plane of the look; an exact ellipsoid enters through
//! [`optical::ground_displacement`]. `spacelab-earthvision`'s `swath_geometry` solves the same
//! triangle; this crate does not depend on that one, so the twelve lines are here.
//!
//! # Finite answers
//!
//! On finite inputs every function answers with finite numbers or refuses by type. `R` and `h`
//! lie in `[2⁻⁵¹⁰, 2⁵¹⁰]` m, where no product of two lengths of the triangle overflows or
//! underflows. A product or quotient of independent inputs (the camera equation, the NESZ, the
//! cutoff, the Doppler bandwidth) is evaluated with its binary exponent held apart, which rounds
//! exactly as the plain expression wherever that stays in the normal range and overflows only where
//! the value itself does; such a value, or one that exceeds the largest double for any other
//! reason, is [`DesignError::Overflow`].

pub mod optical;
pub mod sar;

/// Speed of light in vacuum, m/s, exact in the SI (BIPM, *The International System of Units*, 9th
/// edition, 2019).
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// Planck constant, J s, exact in the SI (BIPM 2019).
pub const PLANCK: f64 = 6.626_070_15e-34;
/// Boltzmann constant, J/K, exact in the SI (BIPM 2019).
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Why a design quantity could not be computed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DesignError {
    /// An input is not finite or lies outside the domain its documentation states.
    OutOfDomain {
        /// The input, by the name of its parameter or field.
        quantity: &'static str,
        /// The value given.
        value: f64,
    },
    /// The line of sight misses the Earth, or grazes it where the quantity needs a crossing.
    BeyondLimb {
        /// The look angle off nadir, radians.
        look_angle: f64,
        /// The limb's look angle `asin(R/(R + h))`, radians.
        limb: f64,
    },
    /// Signal and noise are both zero, so their ratio has no value.
    NoSignalNoNoise,
    /// The quantity, by name, exceeds the largest finite double: each input is in its domain, but
    /// together they are too extreme.
    Overflow {
        /// The quantity, by the name of the function or field that returns it.
        quantity: &'static str,
    },
}

impl core::fmt::Display for DesignError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfDomain { quantity, value } => {
                write!(f, "{quantity} = {value} is outside its domain")
            }
            Self::BeyondLimb { look_angle, limb } => write!(
                f,
                "look angle {look_angle} rad does not cross the Earth inside the limb at {limb} rad"
            ),
            Self::NoSignalNoNoise => write!(f, "signal and noise are both zero"),
            Self::Overflow { quantity } => {
                write!(f, "{quantity} exceeds the largest finite double")
            }
        }
    }
}

impl core::error::Error for DesignError {}

/// `Ok(x)` when `x` is finite, else [`DesignError::Overflow`] naming `quantity`.
pub(crate) fn finite(quantity: &'static str, x: f64) -> Result<f64, DesignError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(DesignError::Overflow { quantity })
    }
}

/// A non-negative double as `m · 2^e`, `m` in `[1/2, 1)` or 0, so a chain of products and
/// quotients neither overflows nor underflows before [`Scaled::value`]. Each step rounds `m` as the
/// plain operation rounds its result, scaled by an exact power of two; wherever the plain chain
/// stays in the normal range the value is its value, to the bit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scaled {
    m: f64,
    e: i32,
}

impl Scaled {
    /// `x ≥ 0`, finite.
    pub(crate) fn of(x: f64) -> Self {
        let (m, e) = libm::frexp(x);
        Self { m, e }
    }

    /// `self · x`, `x ≥ 0` finite.
    pub(crate) fn times(self, x: f64) -> Self {
        self.times_scaled(Self::of(x))
    }

    /// `self · other`.
    pub(crate) fn times_scaled(self, other: Self) -> Self {
        let (m, e) = libm::frexp(self.m * other.m);
        Self {
            m,
            e: self.e + other.e + e,
        }
    }

    /// `self / other`, `other` positive.
    pub(crate) fn over(self, other: Self) -> Self {
        let (m, e) = libm::frexp(self.m / other.m);
        Self {
            m,
            e: self.e - other.e + e,
        }
    }

    /// The value: `+∞` exactly when it exceeds the largest double.
    pub(crate) fn value(self) -> f64 {
        libm::scalbn(self.m, self.e)
    }
}

/// The longest length the look geometry takes, `2⁵¹⁰` m: `h(2R + h)` stays below `2¹⁰²²`.
const LONGEST: f64 = f64::from_bits((1023 + 510) << 52);
/// The shortest, `2⁻⁵¹⁰` m: a product of two lengths stays normal.
const SHORTEST: f64 = f64::from_bits((1023 - 510) << 52);

/// `Ok(x)` when `x` is finite and positive.
pub(crate) fn positive(quantity: &'static str, x: f64) -> Result<f64, DesignError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(DesignError::OutOfDomain { quantity, value: x })
    }
}

/// `Ok(x)` when `x` is finite and not negative.
pub(crate) fn non_negative(quantity: &'static str, x: f64) -> Result<f64, DesignError> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(DesignError::OutOfDomain { quantity, value: x })
    }
}

/// `Ok(x)` when `x` is finite and inside `(lo, hi]`.
pub(crate) fn in_half_open(
    quantity: &'static str,
    x: f64,
    lo: f64,
    hi: f64,
) -> Result<f64, DesignError> {
    if x.is_finite() && x > lo && x <= hi {
        Ok(x)
    } else {
        Err(DesignError::OutOfDomain { quantity, value: x })
    }
}

/// Where a look `η` off nadir meets the sphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Look {
    /// `sin θ = (r_s/R) sin η`, signed as `η`.
    pub sin_incidence: f64,
    /// `cos θ ≥ 0`.
    pub cos_incidence: f64,
    /// `λ = θ − η`, radians, signed as `η`.
    pub central_angle: f64,
    /// `ρ`, metres.
    pub slant_range: f64,
}

/// `Ok(x)` when `x` is a length the look geometry takes: in `[2⁻⁵¹⁰, 2⁵¹⁰]` m.
fn length(quantity: &'static str, x: f64) -> Result<f64, DesignError> {
    if (SHORTEST..=LONGEST).contains(&x) {
        Ok(x)
    } else {
        Err(DesignError::OutOfDomain { quantity, value: x })
    }
}

/// The look geometry for `re` and `altitude` in `[2⁻⁵¹⁰, 2⁵¹⁰]` m and `|look_angle| < π/2`. With
/// `grazing` the tangent ray at the limb is accepted; without it, only rays that cross the surface.
pub(crate) fn look(
    re: f64,
    altitude: f64,
    look_angle: f64,
    grazing: bool,
) -> Result<Look, DesignError> {
    let re = length("re", re)?;
    let h = length("altitude", altitude)?;
    if !(look_angle.is_finite() && look_angle.abs() < core::f64::consts::FRAC_PI_2) {
        return Err(DesignError::OutOfDomain {
            quantity: "look_angle",
            value: look_angle,
        });
    }
    let rs = re + h;
    let (sin_eta, cos_eta) = libm::sincos(look_angle);
    let s = rs * sin_eta / re;
    let beyond = if grazing {
        s.abs() > 1.0
    } else {
        s.abs() >= 1.0
    };
    if beyond {
        return Err(DesignError::BeyondLimb {
            look_angle,
            limb: libm::asin(re / rs),
        });
    }
    let cos_theta = libm::sqrt((1.0 - s) * (1.0 + s));
    Ok(Look {
        sin_incidence: s,
        cos_incidence: cos_theta,
        central_angle: libm::atan2(s, cos_theta) - look_angle,
        slant_range: h * (2.0 * re + h) / (rs * cos_eta + re * cos_theta),
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn the_look_refuses_what_it_cannot_reach() {
        let re = 6_378_137.0;
        let limb = libm::asin(re / (re + 7.0e5));
        assert!(matches!(
            look(re, 7.0e5, limb + 1e-9, true),
            Err(DesignError::BeyondLimb { .. })
        ));
        assert!(look(re, 7.0e5, limb - 1e-9, false).is_ok());
        for (r, h, eta) in [
            (0.0, 7.0e5, 0.1),
            (re, -1.0, 0.1),
            (re, 7.0e5, f64::NAN),
            (re, f64::INFINITY, 0.1),
            (re, 7.0e5, 2.0),
        ] {
            assert!(matches!(
                look(r, h, eta, true),
                Err(DesignError::OutOfDomain { .. })
            ));
        }
    }

    /// A chain held apart from its exponent is the plain chain to the bit while that stays
    /// normal, and is finite past the plain chain's overflow and underflow.
    #[test]
    fn a_scaled_chain_is_the_plain_chain_where_that_is_normal() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // A double in [2^-60, 2^60): every binade as likely.
            f64::from_bits(((1023 - 60 + (state >> 32) % 120) << 52) | (state & ((1 << 52) - 1)))
        };
        let mut compared = 0;
        for _ in 0..20_000 {
            let f: [f64; 6] = core::array::from_fn(|_| next());
            let plain = f[0] * f[1] * f[2] / (f[3] * f[4] * f[5]);
            let scaled = Scaled::of(f[0])
                .times(f[1])
                .times(f[2])
                .over(Scaled::of(f[3]).times(f[4]).times(f[5]))
                .value();
            assert_eq!(scaled.to_bits(), plain.to_bits(), "{f:?}");
            compared += 1;
        }
        assert_eq!(compared, 20_000);
        let huge = Scaled::of(1e300).times(1e300).over(Scaled::of(1e300));
        assert_eq!(huge.value(), 1e300);
        let tiny = Scaled::of(1e-300).times(1e-300).over(Scaled::of(1e-300));
        assert_eq!(tiny.value(), 1e-300);
        assert_eq!(Scaled::of(1e300).times(1e300).value(), f64::INFINITY);
        // Rule 16: the bit comparison sees one rounding done in another order.
        let (a, b, c) = (0.1, 0.2, 0.3);
        assert_ne!(
            Scaled::of(a).times(b).times(c).value().to_bits(),
            (a * (b * c)).to_bits()
        );
    }

    #[test]
    fn the_look_is_odd_in_the_angle() {
        let a = look(6_378_137.0, 5.0e5, 0.4, false).unwrap();
        let b = look(6_378_137.0, 5.0e5, -0.4, false).unwrap();
        assert_eq!(a.sin_incidence, -b.sin_incidence);
        assert_eq!(a.central_angle, -b.central_angle);
        assert_eq!(a.slant_range, b.slant_range);
    }
}
