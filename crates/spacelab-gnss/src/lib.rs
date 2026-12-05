//! **spacelab-gnss** — multi-constellation GNSS broadcast orbits, observations, geometry metrics and
//! RINEX parsing.
//!
//! The Keplerian constellations (GPS/Galileo/BeiDou/QZSS/NavIC) broadcast a
//! Keplerian-plus-corrections model turned into an Earth-fixed state by the IS-GPS-200 algorithm
//! ([`gps`]); GLONASS instead broadcasts a PZ-90 Cartesian state integrated numerically ([`glonass`]).
//! [`rinex`] reads either out of a RINEX 3 navigation file, [`almanac`] reads the coarse,
//! long-validity GPS almanac in both distributed formats, and [`dop()`] turns a set of satellite
//! positions into the dilution-of-precision geometry metrics.
//!
//! The measurement side starts at [`rinex_obs`], which reads a RINEX 3 observation file:
//! [`combinations`] forms the dual-frequency linear combinations from those observables,
//! [`cycle_slip`] cuts a carrier-phase arc where its integer ambiguity jumped, and [`lambda`] solves
//! the integer least-squares problem that fixes the ambiguity itself.
//!
//! This exceeds Orekit's `GNSSPropagator` reach: all six constellations plus the DOP metrics GNSS
//! engineers actually use. The orbit math is `no_std` + `libm`; the text parser needs `std`.
//!
//! # Example
//!
//! ```
//! use spacelab_gnss::{BroadcastEphemeris, EARTH_GM};
//!
//! // A circular GPS orbit with every harmonic correction zero: the IS-GPS-200 algorithm reduces
//! // to a circle of radius a, and since the Earth turns about z, z = a·sin i₀·sin(n·tk).
//! let eph = BroadcastEphemeris {
//!     sqrt_a: 5_153.6,
//!     i0: 55_f64.to_radians(),
//!     ..BroadcastEphemeris::default()
//! };
//! let a = eph.semi_major_axis();
//! let n = (EARTH_GM / (a * a * a)).sqrt();
//! for tk in [0.0, 1_800.0, 7_200.0] {
//!     let [x, y, z] = eph.position_ecef(tk);
//!     assert!(((x * x + y * y + z * z).sqrt() / a - 1.0).abs() < 1e-14);
//!     assert!((z - a * eph.i0.sin() * (n * tk).sin()).abs() < 1e-6);
//! }
//! ```

#![cfg_attr(not(any(test, feature = "std")), no_std)]

pub mod combinations;
pub mod dop;
pub mod glonass;
pub mod gps;
pub mod higher_order_iono;
pub mod models;
pub mod rtcm;

#[cfg(any(feature = "std", test))]
pub mod gpt3;

#[cfg(any(feature = "std", test))]
pub mod almanac;

#[cfg(any(feature = "std", test))]
pub mod cycle_slip;

#[cfg(any(feature = "std", test))]
pub mod lambda;

#[cfg(any(feature = "std", test))]
pub mod ntrip;

#[cfg(any(feature = "std", test))]
pub mod rinex;
#[cfg(any(feature = "std", test))]
pub mod rinex4;

#[cfg(any(feature = "std", test))]
pub mod sinex_bias;

#[cfg(any(feature = "std", test))]
pub mod rinex_obs;

#[cfg(any(feature = "std", test))]
pub mod sp3;

#[cfg(any(feature = "std", test))]
pub mod vmf_grid;

pub use combinations::{
    CombinationError, FrequencyPair, carrier_frequency, geometry_free, graphic,
};
pub use dop::{Dop, dop};
pub use glonass::{GlonassEphemeris, glonass_l1_frequency, glonass_l2_frequency};
pub use gps::{BroadcastEphemeris, EARTH_GM, EARTH_ROTATION_RATE, GnssSystem, kepler_solve};
pub use models::{
    KlobucharError, gmf_mapping, ionospheric_mapping_factor, klobuchar_iono_delay,
    klobuchar_reference_frequency, niell_mapping, obliquity_mapping,
    saastamoinen_zenith_hydrostatic, saastamoinen_zenith_wet, vmf1_mapping, vmf3_mapping,
};
pub use rtcm::{
    ClockCorrection, DecodeError, Frame, Message, OrbitCorrection, RtcmDecoder, SsrClockBlock,
    SsrOrbitBlock, StationReferencePoint, apply_orbit, crc24q, decode,
};

#[cfg(any(feature = "std", test))]
pub use gpt3::{Gpt3Result, gpt3};

#[cfg(any(feature = "std", test))]
pub use almanac::{AlmanacEntry, parse_sem, parse_yuma, resolve_week};

#[cfg(any(feature = "std", test))]
pub use cycle_slip::{DetectorError, GeometryFreeDetector, PolynomialFitDetector, SlipVerdict};

#[cfg(any(feature = "std", test))]
pub use lambda::{Candidate, LambdaError, Reduction};

#[cfg(any(feature = "std", test))]
pub use ntrip::{
    ConnectError, Credentials, NtripClient, NtripError, Response, Revision, SourceTable,
    SourceTableEntry,
};

#[cfg(any(feature = "std", test))]
pub use rinex::{parse_glonass_nav, parse_gps_nav, parse_nav};

#[cfg(any(feature = "std", test))]
pub use sinex_bias::{Bias, BiasKind, BiasSinex, BiasUnit, SinexEpoch};

#[cfg(any(feature = "std", test))]
pub use rinex_obs::{
    ObsCode, ObsEpoch, ObsHeader, ObsKind, Observation, RinexObs, RinexObsError, SatObservation,
};

#[cfg(any(feature = "std", test))]
pub use sp3::{Itrs, ReferenceFrame, SatId, Sp3, TimeSystem};

#[cfg(any(feature = "std", test))]
pub use vmf_grid::{VmfCoefficients, VmfGrid, VmfGridError, VmfModel};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
