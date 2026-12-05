//! **spacelab-geomagnetism** — Earth's core magnetic field, and the coordinates built on it.
//!
//! [`igrf`] is the full degree/order-13 International Geomagnetic Reference Field; [`dipole`] is the
//! centred-dipole approximation to its first degree, and the magnetic latitude and magnetic local
//! time that empirical upper-atmosphere models are organized in.
//!
//! Two unrelated parts of this workspace need the geomagnetic field, and neither is about the other:
//! the higher-order ionospheric delay in `spacelab-gnss` needs the field vector along a signal path,
//! and the high-latitude thermospheric wind in `spacelab-propagation` needs magnetic coordinates,
//! because the auroral ion-drag jets are organized in magnetic local time and the dipole axis is
//! tilted about 11° from the rotation axis. This crate is the shared floor under both, so neither
//! has to depend on the other and the Gauss coefficients exist once.
//!
//! `no_std` + `libm`.
//!
//! # Example
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use spacelab_geomagnetism::{dipole::CentredDipole, igrf::field_geocentric};
//!
//! // Far from the Earth only degree 1 of IGRF-14 survives: the centred dipole, whose field on its
//! // own axis is 2M(a/r)³, with M = √(g₁⁰² + g₁¹² + h₁¹²).
//! let dipole = CentredDipole::at_year(2025.0);
//! let (lat, lon) = dipole.pole();
//! let b = field_geocentric(FRAC_PI_2 - lat, lon, 6_371.2e4, 2025.0); // r = 10⁴ a
//! let magnitude = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
//! let on_axis = 2.0 * dipole.moment_nt() * 1e-12; // (a/r)³ = 10⁻¹²
//! // Degree 2 is smaller by a/r = 10⁻⁴ times the ratio of its coefficients to M, which is below 1.
//! assert!((magnitude / on_axis - 1.0).abs() < 1e-4);
//! ```

#![cfg_attr(not(any(test, feature = "std")), no_std)]

pub mod dipole;
pub mod igrf;
pub(crate) mod igrf14_coeffs;

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
