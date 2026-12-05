//! Osculating Keplerian orbital elements.
//!
//! Everything else in the workspace propagates and estimates Cartesian state vectors, because that
//! is what the integrators and the automatic-differentiation Jacobians want. But the domain reasons
//! in elements: an orbit *is* its `(a, e, i, Ω, ω)`, a Sun-synchronous orbit is a statement about
//! `Ω̇`, a repeat ground track is a resonance between the nodal period and Earth's rotation. This
//! crate is the bridge — state vector to the elements that fit it, and back — so results can be
//! expressed and reasoned about in the language of the domain.
//!
//! See [`KeplerianElements`]. The osculating set is kept distinct from the mean elements an OMM
//! carries: those go through SGP4, never through here.
//!
//! # Example
//!
//! ```
//! use spacelab_core::Angle;
//! use spacelab_elements::KeplerianElements;
//!
//! let elements = KeplerianElements {
//!     semi_major_axis: 7.0e6,
//!     eccentricity: 0.1,
//!     inclination: Angle::from_degrees(51.6),
//!     raan: Angle::from_degrees(30.0),
//!     arg_periapsis: Angle::from_degrees(40.0),
//!     true_anomaly: Angle::from_degrees(60.0),
//!     mu: 3.986e14,
//! };
//! // Elements to a state vector and back is the identity.
//! let (r, v) = elements.to_state();
//! let back = KeplerianElements::from_state(r, v, elements.mu);
//! assert!((back.semi_major_axis / elements.semi_major_axis - 1.0).abs() < 1e-12);
//! assert!((back.eccentricity - elements.eccentricity).abs() < 1e-12);
//! for (got, want) in [
//!     (back.inclination, elements.inclination),
//!     (back.raan, elements.raan),
//!     (back.arg_periapsis, elements.arg_periapsis),
//!     (back.true_anomaly, elements.true_anomaly),
//! ] {
//!     assert!((got.radians() - want.radians()).abs() < 1e-12);
//! }
//! // Kepler's third law: T = 2π √(a³/μ).
//! let period = core::f64::consts::TAU * (7.0e6_f64.powi(3) / 3.986e14).sqrt();
//! assert!((elements.period() / period - 1.0).abs() < 1e-12);
//! ```

#![cfg_attr(not(test), no_std)]

pub mod brouwer_lyddane;
pub mod design;
pub mod eckstein_hechler;
pub mod keplerian;

pub use brouwer_lyddane::{BrouwerLyddane, BrouwerLyddaneError, MAX_CORRECTIONS};
pub use design::{
    DESIGN_STEPS, DesignError, EccentricityVector, MeanOrbitDesign, PlaneAndSize,
    SUN_SYNCHRONOUS_NODE_RATE, ZonalEarth, critical_inclination, design_mean_orbit,
    frozen_eccentricity, repeat_ground_track_sma, sun_synchronous_inclination,
};
pub use eckstein_hechler::{EcksteinHechler, EcksteinHechlerError};
pub use keplerian::KeplerianElements;

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
