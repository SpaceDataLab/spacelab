//! Design-time sensor calculators: what an optical imager or a SAR of given parameters will see from
//! a given altitude, in closed form (plan 18 Ф31.N).
//!
//! [`optical`] gives the ground sample distance and the swath, the modulation transfer function of
//! the optics, the detector, the smear and the jitter, and the signal-to-noise ratio of a pixel.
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
        }
    }
}

impl core::error::Error for DesignError {}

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

/// The look geometry for `re > 0`, `altitude > 0` and `|look_angle| < π/2`. With `grazing` the
/// tangent ray at the limb is accepted; without it, only rays that cross the surface.
pub(crate) fn look(
    re: f64,
    altitude: f64,
    look_angle: f64,
    grazing: bool,
) -> Result<Look, DesignError> {
    let re = positive("re", re)?;
    let h = positive("altitude", altitude)?;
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

    #[test]
    fn the_look_is_odd_in_the_angle() {
        let a = look(6_378_137.0, 5.0e5, 0.4, false).unwrap();
        let b = look(6_378_137.0, 5.0e5, -0.4, false).unwrap();
        assert_eq!(a.sin_incidence, -b.sin_incidence);
        assert_eq!(a.central_angle, -b.central_angle);
        assert_eq!(a.slant_range, b.slant_range);
    }
}
