//! Fundamental astronomy.
//!
//! # Provenance
//!
//! Every routine here is derived from published mathematics — the IERS
//! Conventions, the IAU resolutions, and the primary literature — and never
//! transcribed from another implementation's source. Each function names the
//! equation it implements.
//!
//! This is not only a licence rule. Transcribing a C implementation reproduces a
//! C API: out-parameters, integer status codes, reference frames tracked in the
//! programmer's head. The typed algebra that justifies this crate's existence is
//! reachable only by deriving from the mathematics.
//!
//! See `plans/07-symbolic-derivation.md`.
//!
//! # Example
//!
//! ```
//! use spacelab_core::UtcDateTime;
//! use spacelab_fa::{delta_at, tdb_to_tt, tt_to_tdb, utc_to_tt};
//!
//! // IERS Bulletin C: TAI − UTC = 37 s from 2017-01-01, and 32 s from 1999-01-01 to 2006-01-01.
//! assert_eq!(delta_at(UtcDateTime::from_date(2024, 3, 1)?)?, 37);
//!
//! // So 2000-01-01 12:00 UTC is TAI = J2000 + 32 s, and with TT = TAI + 32.184 s (exact by
//! // definition) TT is J2000.0 plus 64.184 s, to the nanosecond.
//! let tt = utc_to_tt(UtcDateTime::new(2000, 1, 1, 12, 0, 0.0)?)?;
//! assert_eq!(tt.ns_since_j2000(), 64_184_000_000);
//!
//! // TDB − TT is a periodic relativistic term below 2 ms, and the conversion inverts exactly.
//! let tdb = tt_to_tdb(tt).unwrap();
//! assert!((tdb.ns_since_j2000() - tt.ns_since_j2000()).abs() < 2_000_000);
//! assert_eq!(tdb_to_tt(tdb), Some(tt));
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]

pub mod cio;
mod cio_tables;
pub mod earth_rotation;
pub mod fundamental;
pub mod leap_seconds;
mod nut_tables;
pub mod nutation;
pub mod tdb;
mod tdb_tables;

pub use cio::{cio_locator_s, cip_xy, era};
pub use earth_rotation::{equinox_kinematic_1982, gmst82};
pub use leap_seconds::{
    LeapError, LeapTableStatus, delta_at, leap_table_status, tai_to_utc, utc_to_tai, utc_to_tt,
};
pub use nutation::{nutation_00a, nutation_06a};
pub use tdb::{tdb_minus_tt, tdb_to_tt, tt_to_tdb, utc_to_tdb};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
