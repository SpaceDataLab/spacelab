//! The WGS-84 ellipsoid.
//!
//! Converting a Cartesian position into latitude, longitude and height is the last
//! step of every ground track and the first step of every coverage calculation. It
//! is also a quartic equation, and the literature is full of ways to solve it.
//!
//! # Choice of algorithm, and why it lets us check ourselves
//!
//! We use **Vermeille's closed form**: an exact algebraic solution, no iteration,
//! no convergence criterion, the same number of operations for every point.
//!
//! ERFA uses **Fukushima's method**, which is iterative and accelerated by Halley's
//! rule. That is precisely the point. Two implementations of the *same* algorithm
//! agree because they were transcribed from each other. Two *different* algorithms
//! agreeing to `2.6×10⁻¹¹` rad — 0.17 mm on the surface — is evidence that both are
//! solving the equation they claim to solve.
//!
//! This is the first place in the project where the oracle is of a genuinely
//! different lineage. See `plans/04-validation-and-risks.md` §1.2.
//!
//! # Geodesics
//!
//! [`geodesic_inverse`] and [`geodesic_direct`] solve the two geodesic problems on the
//! same ellipsoid to round-off, from Karney's series; [`GeodesicLine`] gives many
//! points along one geodesic.
//!
//! # References
//!
//! Vermeille, H. (2002), *Direct transformation from geocentric coordinates to
//! geodetic coordinates*, Journal of Geodesy 76, 451–454.
//!
//! Karney, C. F. F. (2013), *Algorithms for geodesics*, Journal of Geodesy 87,
//! 43–55.
//!
//! # Example
//!
//! ```
//! use spacelab_core::{Angle, Length};
//! use spacelab_earth::{EQUATORIAL_RADIUS, FLATTENING, Geodetic, POLAR_RADIUS};
//! use spacelab_earth::{geodetic_to_itrf, itrf_to_geodetic};
//!
//! // WGS 84 defining constants (NGA TR8350.2): a = 6378137 m and 1/f = 298.257223563.
//! assert_eq!(EQUATORIAL_RADIUS, 6_378_137.0);
//! assert!((1.0 / FLATTENING - 298.257_223_563).abs() < 1e-12);
//! let at = |lat: f64, lon: f64, h: f64| Geodetic {
//!     latitude: Angle::from_degrees(lat),
//!     longitude: Angle::from_degrees(lon),
//!     height: Length::from_metres(h),
//! };
//! // The north pole lies on the axis at the semi-minor axis, b = a(1 − f).
//! let pole = geodetic_to_itrf(at(90.0, 0.0, 0.0)).vector;
//! assert!(pole.x.abs() < 1e-9 && (pole.z - POLAR_RADIUS).abs() < 1e-8);
//!
//! // Geodetic → ITRF → geodetic is the identity: a station at 45° N, 10° E, 500 m up.
//! let station = at(45.0, 10.0, 500.0);
//! let back = itrf_to_geodetic(geodetic_to_itrf(station))?;
//! assert!((back.latitude.radians() - station.latitude.radians()).abs() < 1e-15);
//! assert!((back.longitude.radians() - station.longitude.radians()).abs() < 1e-15);
//! assert!((back.height.metres() - 500.0).abs() < 1e-8); // a few ulps of 6.4e6 m
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]

mod geodesic;
mod geodesic_series;
mod wgs84;

pub use geodesic::{
    GeodesicDirect, GeodesicError, GeodesicInverse, GeodesicLine, SurfacePoint, geodesic_direct,
    geodesic_inverse, geodesic_inverse_into,
};
pub use wgs84::{
    EQUATORIAL_RADIUS, FLATTENING, Geodetic, GeodeticError, POLAR_RADIUS, geodetic_nadir,
    geodetic_to_itrf, itrf_to_geodetic, itrf_to_geodetic_into,
};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
