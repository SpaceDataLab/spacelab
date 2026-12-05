//! **spacelab-slr** — satellite laser ranging, from the published normal point to a modelled range.
//!
//! An SLR normal point is the cleanest range measurement in orbit determination — millimetre
//! precision on a passive sphere — and it is only as good as the corrections applied to it. The
//! station files say which ones the publisher already removed; everything else is the modeller's.
//! This crate is the part that is not the orbit: [`crd`] reads the measurement, [`sinex`] the
//! station, [`troposphere`] the refraction the beam met on the way, [`displacement`] where the
//! station actually was at that instant rather than where its catalogue entry says, and [`range`]
//! turns the four into a modelled two-way flight time.
//!
//! The satellite ephemeris is deliberately *not* here: [`range::two_way_light_time`] takes the
//! orbit as a callback, so the same model serves a published product, a fitted arc, or a propagated
//! one without this crate depending on any of them.
//!
//! `no_std` + `libm` for the models; the two text parsers need `std`.
//!
//! # Example
//!
//! ```
//! use spacelab_slr::range::SPEED_OF_LIGHT;
//! use spacelab_slr::two_way_light_time;
//!
//! // A still station at the origin and a satellite receding along x from d0 at speed v. The up
//! // leg solves c·τ = d0 + v·τ, so τ = d0 / (c − v); with the station still, the down leg spans
//! // the same distance back.
//! let (d0, v) = (6.0e6, 7.0e3);
//! let station = |_t: f64| [0.0; 3];
//! let satellite = |t: f64| Some([d0 + v * t, 0.0, 0.0]);
//! let legs = two_way_light_time(0.0, station, satellite, 1e-15, 20).expect("converges");
//! let tau = d0 / (SPEED_OF_LIGHT - v);
//! assert!((legs.up_leg / tau - 1.0).abs() < 1e-14);
//! assert!((legs.down_leg / tau - 1.0).abs() < 1e-14);
//! // The published range is c·(τ_up + τ_down)/2.
//! assert!((legs.range / (SPEED_OF_LIGHT * tau) - 1.0).abs() < 1e-14);
//! ```

#![cfg_attr(not(any(test, feature = "std")), no_std)]

pub mod displacement;
pub mod loading;
mod loading_tables;
pub mod range;
pub mod troposphere;

#[cfg(any(feature = "std", test))]
pub mod blq;

#[cfg(any(feature = "std", test))]
pub mod crd;

#[cfg(any(feature = "std", test))]
pub mod dhf;

#[cfg(any(feature = "std", test))]
pub mod sinex;

pub use displacement::{pole_tide_displacement, solid_earth_tide_displacement};
pub use loading::{OceanLoading, ocean_loading_displacement, ocean_loading_topocentric};
pub use range::{TwoWayRange, shapiro_delay, two_way_light_time};
pub use troposphere::{
    ZenithDelay, fcul_a_mapping, mendes_pavlis_zenith_delay, water_vapour_pressure,
};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
