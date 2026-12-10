//! Numerical ODE integration.
//!
//! SGP4 is analytic and needs no integrator; this crate is for what SGP4 cannot do — high-fidelity
//! force models, deep space, manoeuvres, orbit determination, attitude.
//!
//! Two rules govern everything here, and they come before any method:
//!
//! * **Coefficients are verified, never transcribed from memory.** Every Butcher tableau is checked
//!   against its order conditions in a computer algebra system (`derivations/dopri5_order.mac`) and
//!   against analytic-solution and convergence-order tests. A method claiming order 5 that is
//!   secretly order 4 is caught by reading the measured order off the numbers, not by hoping.
//! * **Dense output is the interface.** A propagator without a continuous interpolant forces the
//!   caller into the ring-buffer spline hack GMAT is stuck with. Every adaptive method carries its
//!   [`DenseOutput`], so [`spacelab_coverage::find_events`] can evaluate `g(t)` at any `t` inside a
//!   step without re-integrating.
//!
//! The state is a fixed-size `[f64; N]`: `[rx, ry, rz, vx, vy, vz]` for an orbit, a quaternion plus
//! body rate for attitude, `6·M` for `M` bodies. Const-generic `N` keeps it on the stack, `no_std`,
//! and friendly to the autovectoriser.
//!
//! # Example
//!
//! ```
//! use core::f64::consts::TAU;
//! use spacelab_propagation::Tolerance;
//! use spacelab_propagation::driver::{Controls, integrate_dop853};
//! use spacelab_propagation::forces::{Newtonian, Plain, PointMass};
//!
//! // A circular orbit of radius 7000 km closes after one period, 2π√(r³/μ).
//! let mu = 3.986_004_418e14; // m³/s², IERS Conventions 2010 Table 1.1
//! let r: f64 = 7.0e6;
//! let v = (mu / r).sqrt();
//! let period = TAU * (r * r * r / mu).sqrt();
//! let orbit = Plain(Newtonian(PointMass { mu }));
//! let controls = Controls::new(Tolerance::new(1e-12, 1e-12), 1e-6);
//! let start = [r, 0.0, 0.0, 0.0, v, 0.0];
//! let trajectory = integrate_dop853(&orbit, 0.0, &start, period, 60.0, controls).unwrap();
//! let end = trajectory.final_state();
//! assert!((end[0] - r).abs() < 1e-8 * r && end[1].abs() < 1e-8 * r);
//! assert!((end[4] - v).abs() < 1e-8 * v);
//! ```

#![cfg_attr(not(test), no_std)]

// The degree-120 geopotential coefficient tables are heap-allocated (a ~0.8 MB `GeoPotential` on the
// stack overflows a thread stack once a few nest); `alloc` provides the `Box` for that. A no_std
// consumer must therefore supply a global allocator.
extern crate alloc;

pub mod attitude;
pub mod attitude_law;
#[cfg(feature = "std")]
pub mod delta_v;
pub mod density_calibration;
pub mod density_data;
pub mod density_rom;
pub mod dop853;
#[cfg_attr(
    not(feature = "std"),
    expect(
        dead_code,
        reason = "the error and dense tables serve only the std driver's step"
    )
)]
pub(crate) mod dop853_consts;
pub mod dopri5;
pub mod drag_coefficient;
#[cfg(feature = "std")]
pub mod earth_radiation;
#[cfg(feature = "std")]
pub mod eclipse;
pub mod ephemeris;
mod float;
pub mod forces;
pub mod geopotential;
pub mod geopotential_coeffs;
pub mod harris_priester;
#[cfg(feature = "std")]
pub mod jacchia_bowman;
pub mod launch;
#[cfg(feature = "std")]
pub mod lifetime;
#[cfg(feature = "std")]
pub mod lifetime_drivers;
#[cfg(feature = "std")]
pub mod lifetime_screening;
pub mod lightcurve;
pub mod linalg;
pub mod lunar;
pub mod lunar_coeffs;
pub mod maneuver;
pub mod netcdf_classic;
pub mod node_local_time;
pub mod nrlmsise00;
pub mod ocean_tide;
pub mod ocean_tide_admittance;
pub mod ocean_tide_eot20;
pub mod ocean_tide_fes2004;
pub mod ocean_tide_fes2014;
pub mod ocean_tide_got;
#[cfg(feature = "std")]
pub mod power;
pub mod relativity;
pub mod rk4;
pub mod rkn1210;
pub(crate) mod rkn1210_consts;
pub mod sdtm;
// Not public API: Ф23.AA's candidate forms, read only by the lifetime worker's field files.
#[cfg(feature = "std")]
#[doc(hidden)]
pub mod sdtm_candidate;
pub mod shadow;
pub mod solid_tide;
pub mod space_weather;
pub mod spacecraft;
pub mod stt;
pub mod symplectic;
#[cfg(feature = "std")]
pub mod thermal;
mod tide_step2_tables;
pub mod time_variable_gravity;
pub mod tolerance;
pub mod torque;
pub mod variational;
pub mod wam_ipe;
pub mod wind_data;
pub mod wind_model;

#[cfg(feature = "std")]
extern crate std;
#[cfg(feature = "std")]
pub mod abm;
#[cfg(feature = "std")]
pub mod adams_nordsieck;
#[cfg(feature = "std")]
pub mod ark;
#[cfg(feature = "std")]
pub mod driver;
#[cfg(feature = "std")]
pub mod dsst;
#[cfg(feature = "std")]
pub mod gbs;
#[cfg(feature = "std")]
pub mod gj;
#[cfg(feature = "std")]
pub mod ias15;
#[cfg(feature = "std")]
pub mod ks;
#[cfg(feature = "std")]
pub mod mercurius;
#[cfg(feature = "std")]
pub mod mri;
#[cfg(feature = "std")]
pub mod radau;
#[cfg(feature = "std")]
pub mod rosenbrock;
#[cfg(feature = "std")]
pub mod saba;
#[cfg(feature = "std")]
pub mod taylor;
#[cfg(feature = "std")]
pub mod whfast;

pub use attitude_law::{
    AttitudeProvider, LocalOrbitalFrame, LofType, SpinStabilized, SunPointing, YawSteering,
};
// The reduced-order density model's own POD needs a symmetric eigensolver, and so does anything
// that has to read a spectrum — a graph Laplacian's, for one. Re-exported at the root rather than
// left behind `density_rom`, whose name says nothing about linear algebra, and rather than copied.
pub use density_rom::jacobi_symmetric;
pub use dop853::Dop853;
pub use dopri5::Dopri5;
pub use drag_coefficient::{
    FreeMolecularConditions, GasSurfaceConditions, Reemission, SentmanCoefficients, SurfaceModel,
    cll_panel, langmuir_coverage, sentman_panel, speed_ratio,
};
#[cfg(feature = "std")]
pub use dsst::{
    DsstAuxiliary, DsstError, DsstMeanPropagator, DsstSolarRadiationPressure, DsstTesseral,
    DsstThirdBody, DsstZonal,
};
#[cfg(feature = "std")]
pub use earth_radiation::{AngularResolution, KnockeEarthRadiation};
pub use geopotential::GeoPotential;
pub use harris_priester::{HarrisPriester, HarrisPriesterAtmosphere, harris_priester};
pub use maneuver::{
    AccelerationSignal, ConstantThrust, EmpiricalAcceleration, Frame, HarmonicSignal,
    ImpulsiveManeuver, PolynomialSignal,
};
pub use nrlmsise00::{
    Nrlmsise00Atmosphere, Nrlmsise00Error, Nrlmsise00Flags, Nrlmsise00Input, Nrlmsise00Output,
    gtd7, gtd7d,
};
pub use ocean_tide::OceanTide;
pub use relativity::{DeSitter, LenseThirring, Schwarzschild};
pub use solid_tide::{
    MeanPole, SolidEarthTide, ocean_pole_tide_corrections, pole_tide_corrections, step2_corrections,
};
pub use spacecraft::{
    BoxWing, Cannonball, DragModel, Facet, PanelDrag, PanelNormal, PanelSrp, RadiationModel,
};
pub use time_variable_gravity::{conventional_zonal_coefficients, secular_zonal_correction};
pub use tolerance::Tolerance;

/// The right-hand side of an ODE: writes `dy/dt` at `(t, y)` into `dydt`.
///
/// `t` is seconds from a reference epoch the caller tracks; the integrator never handles an
/// `Epoch<S>` in its hot loop, which keeps `i128` time arithmetic out of the derivative evaluation.
pub trait DynamicalSystem<const N: usize> {
    /// Evaluate the derivative. Called once per stage — this is the hot path.
    fn derivative(&self, t: f64, y: &[f64; N], dydt: &mut [f64; N]);
}

/// A continuous representation of the solution over one accepted step, so events and output need no
/// re-integration. Valid on `[t0, t0 + h]`; behaviour outside that is extrapolation and unspecified.
pub trait DenseOutput<const N: usize> {
    /// Interpolate the state at time `t`, writing it into `out`.
    fn eval(&self, t: f64, out: &mut [f64; N]);
}

/// The outcome of one trial step of an embedded method: the new state, the componentwise error
/// estimate, and the dense interpolant for the step just taken.
#[derive(Debug, Clone, Copy)]
pub struct StepTrial<const N: usize, D> {
    /// The proposed state at `t + h`.
    pub y_next: [f64; N],
    /// The embedded error estimate, componentwise. Its scaled norm decides acceptance.
    pub y_err: [f64; N],
    /// The interpolant for `[t, t + h]`.
    pub dense: D,
}

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
