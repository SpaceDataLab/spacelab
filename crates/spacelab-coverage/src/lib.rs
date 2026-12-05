//! Access-window detection.
//!
//! A constraint's coverage of a cell is a continuous scalar `g(t)`; an access window is the
//! interval where `g(t) ≥ 0`. This crate finds those intervals the way the architecture demands
//! and the way GMAT, Gpredict and PreviSat do not: bracket a sign change of `g` on a coarse grid
//! whose step is *derived* from a bound on `|dg/dt|`, then refine each root with a
//! bracket-preserving Brent to an abscissa tolerance in seconds.
//!
//! The coarse step is the guarantee against missing a short pass: if it is smaller than the
//! shortest possible access, no sign change can hide between samples. That bound comes from
//! `spacelab_sensors::Constraint::max_rate`, which is derived and falsification-tested, not fitted.
//!
//! # Example
//!
//! ```
//! use spacelab_core::Vec3;
//! use spacelab_coverage::access_windows;
//! use spacelab_sensors::{ElevationMask, OrbitBound};
//!
//! // A circular equatorial orbit of radius r passes straight over a cell on the equator at
//! // t_c = 3000 s; inertial frame, spherical Earth.
//! let (mu, re, r, t_c): (f64, f64, f64, f64) = (3.986e14, 6.378e6, 7.0e6, 3000.0);
//! let omega = (mu / (r * r * r)).sqrt();
//! let satellite_at = |t: f64| {
//!     let theta = omega * (t - t_c);
//!     Vec3::new(r * theta.cos(), r * theta.sin(), 0.0)
//! };
//! let eps = 10f64.to_radians();
//! let mask = ElevationMask::new(eps)?;
//! let orbit = OrbitBound { semi_major_axis: r, eccentricity: 0.0, mu };
//! let (cell, zenith) = (Vec3::new(re, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
//! let mut windows = Vec::new();
//! access_windows(&mask, &orbit, 0.0, cell, zenith, satellite_at, 0.0, 6000.0, 1e-9, |w| {
//!     windows.push(w)
//! });
//! // The pass is the arc within SMAD's footprint edge λ = acos(R cos ε / r) − ε of the cell.
//! let lambda = (re * eps.cos() / r).acos() - eps;
//! assert_eq!(windows.len(), 1);
//! assert!((windows[0].rise - (t_c - lambda / omega)).abs() < 1e-6);
//! assert!((windows[0].set - (t_c + lambda / omega)).abs() < 1e-6);
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(any(test, feature = "std")), no_std)]
#![allow(clippy::doc_markdown)] // program names and math notation, not identifiers

pub mod access;
#[cfg(any(feature = "std", test))]
pub mod combine;
pub mod detectors;
pub mod event;
pub mod fom;
pub mod metrics;
pub mod observability;
#[cfg(any(feature = "std", test))]
pub mod parallel;
pub mod photometry;
pub mod root;

pub use access::{Window, access_windows, windows};
#[cfg(any(feature = "std", test))]
pub use combine::{combined_metrics, merge_windows};
pub use detectors::{
    CircularFovDetector, EARTH_EQUATORIAL_RADIUS, EclipseDetector, EclipseKind, ElevationDetector,
    SUN_RADIUS,
};
pub use event::{Event, EventKind, ScanError, find_events, find_events_rate_bounded};
pub use fom::{ConstellationFom, constellation_fom};
pub use metrics::{CoverageMetrics, metrics};
pub use observability::{
    AirmassModel, ApparentAltitude, DarknessDetector, DiurnalArc, MoonSeparationDetector,
    Refraction, StandardAltitude, TrueAltitude, Twilight, diurnal_arc,
};
#[cfg(any(feature = "std", test))]
pub use parallel::revisit_map;
pub use photometry::{
    DetectabilityDetector, ObservationGeometry, OpticalSensor, PhaseFunction, SkyBackground,
    StandardMagnitude,
};
pub use root::{Bracket, RootError, brent};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
