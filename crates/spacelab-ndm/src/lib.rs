//! CCSDS Navigation Data Messages: the file formats every operator interface actually speaks.
//!
//! An orbit product nobody else can read is not a product. CCSDS 502.0-B-3 (orbit data) and
//! 508.0-B-1 (conjunction data) are what GMAT, Orekit, NEPTUNE and every operations centre exchange,
//! and this crate implements the three that carry work in and out of this workspace:
//!
//! | Message | Direction | What it is |
//! |---|---|---|
//! | [`Opm`] | read and write | one Cartesian state, with optional elements, covariance and planned manoeuvres |
//! | [`Oem`] | read and write | a segmented ephemeris — the operator handover format |
//! | [`Cdm`] | read | a conjunction screening: two states, two covariances, one TCA |
//!
//! ADM, TDM and OCM are deliberately absent. Nothing in this workspace consumes them yet, and OCM in
//! particular is a large standard whose cost is not worth paying before something asks.
//!
//! # Where the OMM is
//!
//! The fourth ODM, the Orbit Mean-Elements Message, lives in `spacelab-sgp4` rather than here,
//! because the element set it carries *is* an SGP4 input and travels with the propagator that reads
//! it. That splits the CCSDS family across two crates, which is a real cost; the alternative was to
//! make this crate depend on a propagator, which is a worse one.
//!
//! # Units, and the one place a round trip is not exact
//!
//! Everything a reader returns is SI: metres, metres per second, radians, kilograms, seconds. CCSDS
//! states positions in kilometres and angles in degrees, and both conversions happen at the parse.
//!
//! That has a consequence worth stating rather than discovering. `parse(write(parse(text)))` returns
//! the middle parse **bit for bit** in every field scaled by a power of ten — position, velocity,
//! covariance, `GM` — because those values came from a decimal file and `x / 1000 * 1000` is the
//! identity on a double that was itself produced by scaling a decimal. It does *not* for the
//! Keplerian angles, because `π / 180` is not a power of ten and the composition is a rounding, not
//! a bijection. The round-trip test asserts exactly that split: exact where exactness is available,
//! and a stated bound of a few ulp where it is not.
//!
//! # Errors name the keyword, never the text
//!
//! These parsers read third-party files that arrive over a network. [`NdmError`]
//! carries a `&'static str` keyword from this crate's own table and an integer line number, and
//! never the offending bytes — an error message is a place untrusted input ends up in a log.
//!
//! # Example
//!
//! ```
//! use spacelab_ndm::{parse_opm, write_opm};
//!
//! // CCSDS 502.0-B-3 annex G, figure G-1: a state-only OPM, in km and km/s.
//! let text = "CCSDS_OPM_VERS = 3.0
//! CREATION_DATE = 2022-11-06T09:23:57
//! ORIGINATOR = JAXA
//! OBJECT_NAME = OSPREY 5
//! OBJECT_ID = 1998-999A
//! CENTER_NAME = EARTH
//! REF_FRAME = ITRF2000
//! TIME_SYSTEM = UTC
//! EPOCH = 2022-12-18T14:28:15.1172
//! X = 6503.514000
//! Y = 1239.647000
//! Z = -717.490000
//! X_DOT = -0.873160
//! Y_DOT = 8.740420
//! Z_DOT = -4.191076
//! ";
//! let opm = parse_opm(text)?;
//! // The reader returns SI: 6503.514 km is 6 503 514 m, 8.740420 km/s is 8740.42 m/s.
//! assert!((opm.position[0] - 6_503_514.0).abs() < 1e-6);
//! assert!((opm.velocity[1] - 8_740.42).abs() < 1e-9);
//! // With no angles to convert, write → parse returns the message bit for bit.
//! assert_eq!(parse_opm(&write_opm(&opm))?, opm);
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod cdm;
pub mod kvn;
pub mod oem;
pub mod opm;

pub use cdm::{Cdm, CdmObject, parse_cdm};
pub use kvn::{COVARIANCE_ENTRIES, NdmError, symmetric_from_lower};
pub use oem::{EphemerisRecord, Oem, OemCovariance, OemMetadata, OemSegment, parse_oem, write_oem};
pub use opm::{Anomaly, Covariance, Keplerian, Maneuver, Opm, Spacecraft, parse_opm, write_opm};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
