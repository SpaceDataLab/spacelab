//! Typed epochs, angles and units.
//!
//! The two most expensive bug classes in this domain are confusing time scales
//! (UTC / TT / UT1) and confusing reference frames (TEME / ITRF / GCRF). Both are
//! preventable at compile time. Nothing in this crate carries a bare `f64` that
//! means something.
//!
//! # Example
//!
//! ```
//! use spacelab_core::time::{tai_to_tt, tt_to_tai};
//! use spacelab_core::{Angle, Epoch, Tai, UtcDateTime};
//!
//! // J2000.0 is JD 2451545.0, which is MJD 51544.5: noon on 2000-01-01, the origin of every epoch.
//! let noon = UtcDateTime::new(2000, 1, 1, 12, 0, 0.0)?;
//! assert_eq!(noon.modified_julian_date(), 51_544.5); // 51544 + 43200/86400, exact in binary
//! assert_eq!(noon.naive_ns_since_j2000(), 0);
//!
//! // TT = TAI + 32.184 s exactly, by definition, so the conversion is integer and invertible.
//! let tai = Epoch::<Tai>::from_ns_since_j2000_i64(1_234_567_891_011);
//! let tt = tai_to_tt(tai);
//! assert_eq!(tt.ns_since_j2000() - tai.ns_since_j2000(), 32_184_000_000);
//! assert_eq!(tt_to_tai(tt), tai);
//!
//! // Degrees exist only at the boundary: 180° is π rad, and 1° is 3600″.
//! assert!((Angle::from_degrees(180.0).radians() - core::f64::consts::PI).abs() < 1e-15);
//! assert!((Angle::from_degrees(1.0).arcseconds() - 3600.0).abs() < 1e-12);
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]

pub mod calendar;
pub mod frame;
pub mod linalg;
pub mod time;

pub use calendar::{CalendarError, UtcDateTime};
pub use frame::{Itrs, ReferenceFrame};
pub use linalg::{Mat3, Vec3};
pub use time::{Epoch, Tai, Tdb, TimeScale, Tt, Ut1};

/// An angle, stored in radians.
///
/// Degrees exist only at the boundary, where a human reads or writes them.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Angle(f64);

impl Angle {
    /// Full turn, in radians.
    pub const TAU: f64 = core::f64::consts::TAU;

    /// Construct from radians.
    #[must_use]
    pub const fn from_radians(r: f64) -> Self {
        Self(r)
    }

    /// Construct from degrees.
    #[must_use]
    pub fn from_degrees(d: f64) -> Self {
        Self(d * (core::f64::consts::PI / 180.0))
    }

    /// The angle in radians.
    #[must_use]
    pub const fn radians(self) -> f64 {
        self.0
    }

    /// The angle in degrees.
    #[must_use]
    pub fn degrees(self) -> f64 {
        self.0 * (180.0 / core::f64::consts::PI)
    }

    /// Construct from seconds of arc.
    ///
    /// The unit Earth-orientation data arrives in, and the one in which
    /// milliarcseconds of pole wander are quoted.
    #[must_use]
    pub fn from_arcseconds(arcsec: f64) -> Self {
        Self(arcsec * (core::f64::consts::PI / (180.0 * 3600.0)))
    }

    /// The angle in seconds of arc.
    #[must_use]
    pub fn arcseconds(self) -> f64 {
        self.0 * ((180.0 * 3600.0) / core::f64::consts::PI)
    }
}

/// A length, stored in metres.
///
/// Kilometres exist only at the boundary. Mixing the two silently is a
/// three-order-of-magnitude error that looks plausible on a plot.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Length(f64);

impl Length {
    /// Construct from metres.
    #[must_use]
    pub const fn from_metres(m: f64) -> Self {
        Self(m)
    }

    /// Construct from kilometres.
    #[must_use]
    pub fn from_kilometres(km: f64) -> Self {
        Self(km * 1000.0)
    }

    /// The length in metres.
    #[must_use]
    pub const fn metres(self) -> f64 {
        self.0
    }

    /// The length in kilometres.
    #[must_use]
    pub fn kilometres(self) -> f64 {
        self.0 / 1000.0
    }
}

/// A NORAD catalog number.
///
/// A `u32` rather than a `u16`: the catalog has outgrown the five-digit range
/// that the legacy TLE format can express.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NoradId(u32);

impl NoradId {
    /// Construct from the raw catalog number.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// The raw catalog number.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
