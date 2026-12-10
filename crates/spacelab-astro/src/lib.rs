//! Two-body and conic mission design — the transfer layer for cislunar and interplanetary flight.
//!
//! This is the first slice of the deep-space pillar: the *conic* primitives that need no ephemeris
//! and are verifiable against textbook cases. The high-fidelity propagation they seed lives in
//! `spacelab_propagation`; the planetary ephemerides
//! that turn a transfer into a dated launch window are Stage A (`anise`/DE440).
//!
//! * [`kepler`] — universal-variable two-body propagation (Stumpff formulation), the workhorse that
//!   advances a state by `Δt` for any conic (ellipse, parabola, hyperbola) through one branchless path.
//! * [`lambert`](mod@lambert) — the transfer arc between two positions in a given time, the core
//!   of injection and porkchop design.
//! * [`cr3bp`] — the circular restricted three-body problem: pseudo-potential, Jacobi constant, the
//!   five libration points, and the synodic equations of motion (Earth–Moon and Sun–Earth).
//!
//! Units are the caller's, consistent: state in (length, length/time), `mu` in length³/time². The
//! two-body functions are unit-agnostic; the CR3BP is nondimensional (separation and mean motion 1).
//!
//! # Example
//!
//! ```
//! use core::f64::consts::PI;
//! use spacelab_astro::propagate;
//! use spacelab_core::Vec3;
//!
//! // Periapsis of the ellipse a = 1, e = 1/2, μ = 1: r_p = a(1 − e), v_p = √(μ(1 + e)/r_p) = √3.
//! let (r0, v0) = (Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.0, 3f64.sqrt(), 0.0));
//! // Half a period 2π√(a³/μ) later it is at apoapsis r_a = a(1 + e) = 3/2, speed v_p·r_p/r_a.
//! let (r, v) = propagate(r0, v0, 1.0, PI)?;
//! assert!((r - Vec3::new(-1.5, 0.0, 0.0)).norm() < 1e-12);
//! assert!((v - Vec3::new(0.0, -3f64.sqrt() / 3.0, 0.0)).norm() < 1e-12);
//! // A whole period returns the state it started from.
//! let (r, v) = propagate(r0, v0, 1.0, 2.0 * PI)?;
//! assert!((r - r0).norm() < 1e-12 && (v - v0).norm() < 1e-12);
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub mod cr3bp;
pub mod cw;
pub mod edl;
pub mod iod;
pub mod kepler;
pub mod lambert;
pub mod lowthrust;
pub mod optimal;
pub mod patched;
pub mod periodic;
pub mod powered;
pub mod richardson;
pub mod synodic;
pub mod targeting;
pub mod transfer;

pub use cr3bp::Cr3bp;
pub use cw::{
    curvilinear_from_lvlh, cw_propagate, cw_propagate_curvilinear, lvlh_basis,
    lvlh_from_curvilinear, relative_lvlh_state,
};
pub use edl::{
    Atmosphere, EntryOutcome, EntryVehicle, GuidedEntry, fnpeg_bank_command, guided_entry,
    predicted_range, propagate_entry,
};
pub use iod::{
    IodError, Sighting, gauss, gibbs, gooding, herrick_gibbs, laplace, orbit_from_angles,
};
pub use kepler::{KeplerError, propagate};
pub use lambert::{LambertError, lambert, lambert_multirev};
pub use lowthrust::{EdelbaumError, Steering, edelbaum_delta_v, propagate_lowthrust};
pub use optimal::{MinEnergyTransfer, min_energy_transfer, optimal_control_at};
pub use patched::{BPlane, HyperbolicArc, b_plane, hyperbolic_arc, sphere_of_influence};
pub use periodic::{
    ManifoldSeed, PeriodicOrbit, halo_family, halo_orbit, lyapunov_orbit, monodromy,
    richardson_halo, stable_manifold_seed, unstable_manifold_seed,
};
pub use powered::{Landing, powered_descent, zem_zev};
pub use richardson::richardson_halo_guess;
pub use synodic::{inertial_to_synodic, synodic_to_inertial};
pub use targeting::{Control, DifferentialCorrector, Goal, TargeterError, TargeterReport, target};
pub use transfer::{Transfer, transfer};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
