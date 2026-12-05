//! Knocke Earth-reradiated radiation pressure — albedo (reflected sunlight) and thermal-IR emission —
//! a port of Orekit's `KnockeRediffusedForceModel` (Knocke, Ries & Tapley, "Earth Radiation Pressure
//! Effects on Satellites", 1988), with Lambert's cosine where Orekit has another (below).
//!
//! # Why
//!
//! [`crate::forces::SolarRadiationPressure`] and [`crate::spacecraft::PanelSrp`] model the *direct*
//! Sun→satellite flux. But the satellite also sees the Earth: the visible cap reradiates sunlight it
//! reflects (**albedo**) and the thermal infrared it emits (**IR**). For a LEO satellite this Earth
//! flux is of order `10⁻⁸ … 10⁻⁷ m/s²` — a Tier-1 accuracy term Orekit carries and a bare direct-SRP
//! model omits.
//!
//! # The model (Orekit `KnockeRediffusedForceModel`)
//!
//! The Earth is a sphere of radius `Rₑ`, divided into elementary areas over an **angular grid**. Each
//! area reradiates according to Lambert's law; the flux the satellite receives is the sum of the
//! elementary fluxes. The same spacecraft [`RadiationModel`] that turns the Sun's flux into an
//! acceleration turns this rediffused flux into one — so the absorption/specular/diffuse optics are
//! reused verbatim, only the flux source changes.
//!
//! * **Zonal albedo / emissivity.** With `φ` the geocentric latitude of an element,
//!   `a(φ,t) = A0 + A1(t)·P1(sinφ) + A2·P2(sinφ)` and `e(φ,t) = E0 + E1(t)·P1 + E2·P2`, where `P1`,
//!   `P2` are Legendre polynomials and the first-order coefficients carry an **annual** term
//!   `A1(t) = C0 + C1·cos(ωΔt) + C2·sin(ωΔt)` (likewise `E1`), `ω = 2π / Julian year`, `Δt` measured
//!   from Knocke's reference epoch 1981-12-22T00:00:00 UTC. Coefficients are Orekit's
//!   ([`A0`]…[`E2`]).
//! * **Solar flux at Earth.** `Φ = ES_COEFF · c / d²`, `d` the Earth–Sun distance in AU (JPL-SSD AU).
//! * **Elementary flux.** An element of area `dA` at position `p` (on the sphere) contributes only if
//!   the satellite is above its horizon, `cosα = p̂·(r − p)/|r − p| > 0`. Its outgoing irradiance is
//!   `a·Φ·cosθ☉ + e·Φ/4` (albedo weighted by the solar incidence `cosθ☉ ≥ 0`, IR unconditional),
//!   attenuated by the Lambert/inverse-square factor `dA·cosα / (π·|r−p|³)` and divided by `c`, along
//!   the element→satellite direction `r − p`.
//!
//!   Orekit 13.1.7 takes `cosα = p̂·r̂`, the geocentric angle, instead. That is not Lambert's law: on
//!   a uniform sphere it gives 1.97× the view factor `(R/r)²` at 500 km, and twice the exitance at
//!   the surface. `derivations/knocke_lambert.mac` integrates both cosines in closed form, and
//!   `a_polar_night_cap_matches_its_closed_form` holds the grid to each.
//! * **Grid.** A central spherical cap of half-angle `Δ` (the angular resolution) about the
//!   sub-satellite point, then concentric crowns of width `Δ` out to the visible horizon
//!   `acos(Rₑ/|r|)`, the last one cut at it, each sampled at `max(⌈2π/Δ⌉, 3)` equal azimuths. Three
//!   moments of the Lambert kernel are integrated exactly over the cap and over each crown: its view
//!   factor, its mean `cos γ` and its flux across `r̂` (`derivations/knocke_lambert.mac` (5)–(7)). The
//!   samples sit at the crown's mean `cos γ` and weight their exitance by the view factor along `r̂`
//!   and by the cross flux along their azimuth, so an exitance linear in the point sums to its exact
//!   flux to a rounding at any `Δ`. On Knocke's exitance at 500 km the flux is within 0.11 % and 0.01°
//!   of the n = 4000 grid at Δ = 5°, 0.48 % and 0.05° at 15°, 0.63 % and 0.08° at 30°, the worst
//!   of four Sun angles, on the terminator, where the albedo's cut is not linear.
//!
//!   Orekit 13.1.7 lumps the cap's whole area at its centre, places single elements at colatitudes
//!   `1.5Δ, 2.5Δ, …` while they lie below the horizon, and drops the strip beyond the last one. At
//!   Δ = 30° and 500 km its cap is 51× the exact flux. On the polar-night case below, its layout
//!   under Lambert's cosine gives 50× the closed form at Δ = 30°, where this grid is 5e-5 off. Its
//!   grid and cosine are kept for tests only, so the sum can still be compared with Orekit's element
//!   for element.
//!
//! # Automatic differentiation
//!
//! Written once over any [`Scalar`], so the Jacobian — and the STM — comes from AD like every other
//! force. The satellite position `r` carries the derivatives; the Sun position, the seasonal
//! coefficients (functions of time only), the crowns' edge angles and the azimuths are `f64`
//! constants, while the crowns' moments, the last crown's edge at the horizon and the samples'
//! colatitudes follow `r` and carry derivatives. The **discrete**
//! choices — how many crowns fit under the horizon, whether an element is visible/sunlit — are taken
//! from the `f64` value (Orekit's field path does the same, reading `getNorm().getReal()`): the
//! element count is a step function of position and the STM is not defined across a step, exactly as
//! the [`crate::forces::SolarRadiationPressure`] shadow gate.
//!
//! # Example
//!
//! 500 km over the north pole with the Sun beneath the south pole: polar night, so only Knocke's
//! IR emission reaches the satellite. Its exact flux is the closed-form integral of
//! `derivations/knocke_lambert.mac` (4), and the grid holds it to `10⁻³ Δ²` (the module test
//! `a_polar_night_cap_matches_its_closed_form`).
//!
//! ```
//! use core::f64::consts::TAU;
//! use spacelab_propagation::KnockeEarthRadiation;
//! use spacelab_propagation::earth_radiation::{AngularResolution, JPL_SSD_ASTRONOMICAL_UNIT};
//! use spacelab_propagation::ephemeris::Ephemeris;
//! use spacelab_propagation::spacecraft::Cannonball;
//!
//! # struct SunBelowSouthPole;
//! # impl Ephemeris for SunBelowSouthPole {
//! #     fn position(&self, _t: f64) -> [f64; 3] {
//! #         [0.0, 0.0, -JPL_SSD_ASTRONOMICAL_UNIT]
//! #     }
//! # }
//! let re = 6_378_136.46; // Orekit's Earth radius, the R of the derivation
//! let step = TAU / 72.0; // Δ = 5°
//! let knocke = KnockeEarthRadiation {
//!     model: Cannonball { mass: 1000.0, drag_coeff: 0.0, area: 10.0, cr: 1.5 },
//!     sun: SunBelowSouthPole, equatorial_radius: re,
//!     angular_resolution: AngularResolution::new(step).unwrap(),
//!     reference_epoch_offset: 0.0,
//!     attitude: |_t: f64| [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
//! };
//! let r = re + 500.0e3;
//! let flux = knocke.rediffused_flux(0.0, &[r * 1e-9, 0.0, r]);
//! let exact = 4.249_574_206_054_696e-7; // derivations/knocke_lambert.mac (4), 30 digits
//! assert!((flux[2] / exact - 1.0).abs() < 1e-3 * step * step);
//! ```

// The Knocke zonal model names its coefficients A0/A2/C0-2, E0/E2/K0-2 (the source's names) and the
// geometry speaks in single letters (r, p, φ, α, θ). These are the domain's names, not terse locals.
#![allow(clippy::many_single_char_names, clippy::similar_names)]

#[cfg(test)]
use core::f64::consts::PI;
use core::f64::consts::TAU;

use spacelab_autodiff::Scalar;

use crate::ephemeris::Ephemeris;
use crate::forces::Acceleration;
use crate::spacecraft::{RadiationModel, dot3, to_body, to_inertial, unit_sun_dir};

/// Earth-around-Sun pulsation `ω = 2π / Julian year`, rad/s — Orekit `EARTH_AROUND_SUN_PULSATION`.
pub const EARTH_AROUND_SUN_PULSATION: f64 = TAU / JULIAN_YEAR;
/// Julian year, s — Orekit `Constants.JULIAN_YEAR`.
pub const JULIAN_YEAR: f64 = 3.155_76e7;
/// Solar-irradiance coefficient, J/m³ — Orekit `KnockeRediffusedForceModel.ES_COEFF`.
pub const ES_COEFF: f64 = 4.560_6e-6;
/// Speed of light, m/s, exact in the SI.
pub const SPEED_OF_LIGHT: f64 = 2.997_924_58e8;
/// The JPL-SSD astronomical unit, m — Orekit `Constants.JPL_SSD_ASTRONOMICAL_UNIT`.
///
/// This is **not** the IAU-2012 AU of [`crate::ephemeris::ASTRONOMICAL_UNIT`] (`1.495978707e11`): the
/// two differ in the last digits, and Knocke's `Φ = ES_COEFF·c/d²` uses the JPL value. Using the IAU
/// AU here would shift the solar flux in its last figures away from Orekit.
pub const JPL_SSD_ASTRONOMICAL_UNIT: f64 = 1.495_978_706_91e11;

/// First albedo coefficient — Orekit `A0`.
pub const A0: f64 = 0.34;
/// Constant term of the annual albedo coefficient `A1(t)` — Orekit `C0`.
pub const C0: f64 = 0.0;
/// Cosine amplitude of the annual albedo coefficient `A1(t)` — Orekit `C1`.
pub const C1: f64 = 0.10;
/// Sine amplitude of the annual albedo coefficient `A1(t)` — Orekit `C2`.
pub const C2: f64 = 0.0;
/// Second-degree albedo coefficient — Orekit `A2`.
pub const A2: f64 = 0.29;

/// First emissivity coefficient — Orekit `E0`.
pub const E0: f64 = 0.68;
/// Constant term of the annual emissivity coefficient `E1(t)` — Orekit `K0`.
pub const K0: f64 = 0.0;
/// Cosine amplitude of the annual emissivity coefficient `E1(t)` — Orekit `K1`.
pub const K1: f64 = -0.07;
/// Sine amplitude of the annual emissivity coefficient `E1(t)` — Orekit `K2`.
pub const K2: f64 = 0.0;
/// Second-degree emissivity coefficient — Orekit `E2`.
pub const E2: f64 = -0.18;

/// The angular step `Δ` of the Knocke grid — the central-cap half-angle, the crown step, and the
/// azimuthal sector step.
///
/// A newtype rather than a bare `f64` because this value drives *control flow*, not magnitude. Both
/// grid loops advance by `+= Δ`, so `Δ ≤ 0` never advances and the sum never terminates, while
/// `Δ = NaN` makes `Δ < bound` false on the very first test and the force silently evaluates to
/// zero. Neither state is constructible here, and `Δ > 0.0` is already false for `NaN`.
///
/// Positivity is not enough, because `off += Δ` is f64 addition and not the real one: once
/// `Δ < ulp(off)/2` the accumulator stops moving, and the walk then re-evaluates the *same* element
/// until `step_bound` cuts it off — summing one contribution millions of times over rather than
/// integrating the grid the caller asked for. A wrong answer, not a slow one. So `new` also requires
/// that the largest value either walk reaches can still see the step: `τ + Δ > τ`, which puts the
/// floor at `ulp(τ)/2 = 4.44e-16` rad. Below it the type would be promising a grid the arithmetic
/// cannot represent; the azimuthal walk runs to `τ` and the crown walk only to `acos(Rₑ/‖r‖) ≤ π/2`,
/// so the one test covers both.
///
/// That floor is about representability, not cost. At `Δ = 4.44e-16` the grid still holds 2.0e32
/// elements, which no caller can pay for; `step_bound` is what keeps such a walk finite.
///
/// A step coarser than `1.5 Δ ≥ acos(Rₑ/‖r‖)` leaves no crown inside the visible cap and the flux is
/// legitimately zero — that is the model running out of resolution, not a malformed step, and Orekit
/// behaves the same way. At the other end the element count grows as `Δ⁻²`, so a step is bounded
/// below by what the caller is willing to pay, not by this type: the invariant here is that the
/// loops *terminate*, not that they terminate quickly.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct AngularResolution(f64);

impl AngularResolution {
    /// `None` unless `Δ` is finite and large enough that `off += Δ` still advances at `τ` — the
    /// exact condition under which both grid loops move and their bound comparisons are meaningful.
    #[must_use]
    pub fn new(step: f64) -> Option<Self> {
        (step.is_finite() && TAU + step > TAU).then_some(Self(step))
    }

    /// The step in radians.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Earth albedo + thermal-IR reradiated radiation pressure on a pluggable [`RadiationModel`], as an
/// inertial-frame [`Acceleration`] for a `Newtonian((…))` composition — Orekit's
/// `KnockeRediffusedForceModel`.
///
/// Mirrors [`crate::spacecraft::PanelSrp`]: it assembles a flux vector (here by summing the Earth
/// grid, not the direct Sun term), rotates it and the satellite→Sun direction into the body frame
/// with `attitude(t)` (inertial→body, `v_body = M·v_inertial`), evaluates the radiation model, and
/// rotates the result back. For an isotropic [`crate::spacecraft::Cannonball`] the model is
/// rotation-invariant and the attitude is immaterial.
pub struct KnockeEarthRadiation<M, R, E> {
    /// The spacecraft radiation model (the same one a direct-SRP force uses).
    pub model: M,
    /// The Sun's position over time (drives both the albedo geometry and the array-normal Sun
    /// direction).
    pub sun: E,
    /// Earth equatorial radius `Rₑ`, m.
    pub equatorial_radius: f64,
    /// Angular resolution `Δ` of the grid (the central-cap half-angle and the crown step).
    pub angular_resolution: AngularResolution,
    /// Seconds from Knocke's reference epoch (1981-12-22T00:00:00 UTC) to the propagation epoch: the
    /// seasonal term uses `Δt = reference_epoch_offset + t`. The caller computes this once at the
    /// boundary (`epoch.durationFrom(1981-12-22)`), keeping all time-scale machinery out of the crate.
    pub reference_epoch_offset: f64,
    /// Inertial→body attitude matrix at time `t` (`v_body = M·v_inertial`).
    pub attitude: R,
}

impl<M, R, E> Acceleration for KnockeEarthRadiation<M, R, E>
where
    M: RadiationModel,
    R: Fn(f64) -> [[f64; 3]; 3],
    E: Ephemeris,
{
    fn acceleration<S: Scalar>(&self, t: S, r: &[S; 3], _v: &[S; 3]) -> [S; 3] {
        let flux = self.rediffused_flux(t.value(), r);
        let m = (self.attitude)(t.value());
        let sun_dir = unit_sun_dir(&self.sun, t.value(), r);
        let a_body = self
            .model
            .radiation(&to_body(&m, &flux), &to_body(&m, &sun_dir));
        to_inertial(&m, &a_body)
    }
}

impl<M, R, E: Ephemeris> KnockeEarthRadiation<M, R, E> {
    /// The total rediffused (albedo + IR) flux vector at the satellite, in the inertial frame — the
    /// grid sum of Orekit's `KnockeRediffusedForceModel.acceleration` with each element weighted by
    /// its emission angle, before the spacecraft model is applied. Exposed for validation.
    #[must_use]
    pub fn rediffused_flux<S: Scalar>(&self, t: f64, r: &[S; 3]) -> [S; 3] {
        self.grid_sum(t, r, Grid::Lambert)
    }

    fn grid_sum<S: Scalar>(&self, t: f64, r: &[S; 3], grid: Grid) -> [S; 3] {
        let re = self.equatorial_radius;
        let ares = self.angular_resolution.get();

        // Sun geometry (position-independent → f64, lifted once).
        let sun_f = self.sun.position(t);
        if crate::ephemeris::is_absent(sun_f) {
            return [S::from_f64(0.0); 3];
        }
        let sun = [
            S::from_f64(sun_f[0]),
            S::from_f64(sun_f[1]),
            S::from_f64(sun_f[2]),
        ];
        let sun_norm = libm::sqrt(sun_f[0] * sun_f[0] + sun_f[1] * sun_f[1] + sun_f[2] * sun_f[2]);
        let earth_sun_au = sun_norm / JPL_SSD_ASTRONOMICAL_UNIT;
        let solar_flux = ES_COEFF * SPEED_OF_LIGHT / (earth_sun_au * earth_sun_au);

        // Annual (seasonal) first-order coefficients — functions of time alone.
        let delta_t = self.reference_epoch_offset + t;
        let phase = EARTH_AROUND_SUN_PULSATION * delta_t;
        let (sin_ph, cos_ph) = (libm::sin(phase), libm::cos(phase));
        let a1 = C0 + C1 * cos_ph + C2 * sin_ph;
        let e1 = K0 + K1 * cos_ph + K2 * sin_ph;

        let exitance =
            |center: &[S; 3]| knocke_exitance(center, &sun, sun_norm, solar_flux, a1, e1);
        match grid {
            Grid::Lambert => walk(re, ares, r, exitance),
            #[cfg(test)]
            Grid::Orekit => orekit_walk(re, ares, r, exitance),
        }
    }
}

/// The flux of the sphere of radius `re` seen from `r`, each point radiating `exitance(point)`
/// (already divided by `c`) by Lambert's law. The visible cap is cut into the central cap of
/// half-angle `Δ` and crowns of width `Δ` out to the horizon, the last one cut at it, and the Lambert
/// kernel's moments are integrated exactly over each ([`crown_moments`]). A crown is sampled at
/// `n = max(⌈2π/Δ⌉, 3)` equal azimuths, all at the colatitude of the kernel's mean, where `cos γ`
/// takes the crown's mean under the kernel. Each sample's exitance is weighted by the crown's view
/// factor over `n` along `r̂`, and by `2T/(n sin γ)` along its azimuth, `T` the crown's flux across
/// `r̂`. Any exitance linear in the point, `a + b·p̂`, then sums to its exact flux to a rounding at
/// any `Δ` (`derivations/knocke_lambert.mac` (7)); on any other exitance the error is its
/// curvature across a crown.
fn walk<S: Scalar, F: Fn(&[S; 3]) -> S>(re: f64, ares: f64, r: &[S; 3], exitance: F) -> [S; 3] {
    let zero = S::from_f64(0.0);
    let r_norm = dot3(r, r).sqrt();
    let inv_r_norm = r_norm.recip();
    let up = [r[0] * inv_r_norm, r[1] * inv_r_norm, r[2] * inv_r_norm];
    // east = (−rᵧ, rₓ, 0)/|·| and north = r̂ × east span the plane across `r`, where the azimuths lie.
    // east has no z component, so only its x and y are kept, and the products with its zero drop.
    let inv_east_norm = (r[0] * r[0] + r[1] * r[1]).sqrt().recip();
    let east = [-(r[1] * inv_east_norm), r[0] * inv_east_norm];
    let north = [
        -(up[2] * east[1]),
        up[2] * east[0],
        up[0] * east[1] - up[1] * east[0],
    ];

    // n = 2 cannot resolve a linear exitance across `r̂` (`knocke_lambert.mac` (7)).
    let sectors = libm::fmax(libm::ceil(TAU / ares), 3.0);
    let sector_step = TAU / sectors;
    let share = S::from_f64(sectors.recip());

    // Every bound is taken from the f64 value: the crown count is a step function of position (the
    // STM's shadow-gate analogue). An edge lies inside the visible cap while its height above the
    // horizon is positive, so the last crown is cut at the horizon and a satellite at or below the
    // surface sees no crown.
    let horizon = libm::acos(re / r_norm.value());
    let mut crowns_left = step_bound(0.0, horizon, ares);
    let mut flux = [zero; 3];
    let mut lower = 0.0;
    let mut inner = Edge::at(re, r_norm, lower);
    while inner.height.value() > 0.0 && crowns_left > 0 {
        crowns_left -= 1;
        let upper = lower + ares;
        let rim = Edge::at(re, r_norm, upper);
        let (outer, width) = if rim.height.value() > 0.0 {
            // s₂ − s₁ = 2rR(cos θ₁ − cos θ₂), without the cancellation of the difference.
            let chord =
                4.0 * re * libm::sin(0.5 * (lower + upper)) * libm::sin(0.5 * (upper - lower));
            (rim, S::from_f64(chord) * r_norm)
        } else {
            (Edge::horizon(re, r_norm), inner.height)
        };
        let moments = crown_moments(re, r_norm, &inner, &outer, width);

        // The sample colatitude γ: its versine 1 − cos γ is the kernel's mean over the crown.
        let versine = moments.versine / moments.view;
        let sin_gamma = (versine * (S::from_f64(2.0) - versine)).sqrt();
        let (rise, reach) = (
            S::from_f64(re) * (S::from_f64(1.0) - versine),
            S::from_f64(re) * sin_gamma,
        );
        let mut total = zero;
        let mut lateral = [zero; 3];
        let mut azimuth = 0.5 * sector_step;
        for _ in 0..sector_count(sectors) {
            let (sin_phi, cos_phi) = (
                S::from_f64(libm::sin(azimuth)),
                S::from_f64(libm::cos(azimuth)),
            );
            let toward = [
                east[0] * cos_phi + north[0] * sin_phi,
                east[1] * cos_phi + north[1] * sin_phi,
                north[2] * sin_phi,
            ];
            let center = [
                up[0] * rise + toward[0] * reach,
                up[1] * rise + toward[1] * reach,
                up[2] * rise + toward[2] * reach,
            ];
            let emitted = exitance(&center);
            total = total + emitted;
            lateral = [
                lateral[0] + toward[0] * emitted,
                lateral[1] + toward[1] * emitted,
                lateral[2] + toward[2] * emitted,
            ];
            azimuth += sector_step;
        }
        let along = moments.view * share * total;
        let across = S::from_f64(2.0) * moments.across * share / sin_gamma;
        flux = [
            flux[0] + up[0] * along + lateral[0] * across,
            flux[1] + up[1] * along + lateral[1] * across,
            flux[2] + up[2] * along + lateral[2] * across,
        ];
        inner = outer;
        lower = upper;
    }
    flux
}

/// A crown's edge: the circle at colatitude `θ` about the sub-satellite point, or the horizon. `s` is
/// the squared distance from the satellite to it, `r² + R² − 2rR cos θ`; `rise = s − (r − R)²` and
/// `height = r² − R² − s = 2R(r cos θ − R)` are its distances, in `s`, from the sub-satellite point
/// and from the horizon. Each is written so that it carries no cancellation.
struct Edge<S> {
    s: S,
    rise: S,
    height: S,
}

impl<S: Scalar> Edge<S> {
    fn at(re: f64, r_norm: S, colatitude: f64) -> Self {
        let half = libm::sin(0.5 * colatitude);
        let rise = S::from_f64(4.0 * re * half * half) * r_norm;
        let altitude = r_norm - S::from_f64(re);
        Self {
            s: altitude * altitude + rise,
            rise,
            height: S::from_f64(2.0 * re)
                * (r_norm * S::from_f64(libm::cos(colatitude)) - S::from_f64(re)),
        }
    }

    fn horizon(re: f64, r_norm: S) -> Self {
        let altitude = r_norm - S::from_f64(re);
        Self {
            s: altitude * (r_norm + S::from_f64(re)),
            rise: S::from_f64(2.0 * re) * altitude,
            height: S::from_f64(0.0),
        }
    }
}

/// The Lambert kernel's moments over one crown.
struct Moments<S> {
    /// The crown's view factor: its flux along `r̂` per unit exitance.
    view: S,
    /// The kernel's first moment in the versine `1 − cos γ`.
    versine: S,
    /// The flux across `r̂` per unit of the exitance `sin γ cos φ`, along `φ = 0`.
    across: S,
}

/// The moments of the crown from `inner` to `outer`, of `width` `D = s₂ − s₁`, in closed form
/// (`derivations/knocke_lambert.mac` (7)), with `A = r² − R²`, `d = r − R`, `L = ln(s₂/s₁)` and `h` the
/// edges' heights:
///
/// `V = D(A h₁ + s₁ h₂)/(4r² s₁ s₂)`,
/// `W = (A² L − D((s₁ + s₂)/2 + d²A²/(s₁ s₂) − d²))/(8r³R)`,
/// `T = −(A(3r² + R²) L + D((s₁ + s₂)/2 − (3r² + R²) − A³/(s₁ s₂)))/(16r³R)`.
///
/// On a crown narrower than its inner `s`, `L` and the rational parts cancel, by up to `(s₁/D)²` near
/// either end of the visible cap, where the integrands vanish. There the integrals are taken by
/// 12-point Gauss–Legendre in `s` instead: the integrands' one singularity, the double pole at `s = 0`,
/// lies at least three half-widths from the crown's middle, where the rule's error term is of order
/// `(3 + √8)⁻²⁴ = 4e-19`. On every crown of the grids from n = 3 to 40 000 and from 200 km to
/// 35 786 km, the moments are within 6e-14 of the closed form at 60 digits while the crown's outer
/// edge lies at least `0.05 (r² − R²)` inside the horizon in `s`, and within 2.5e-12 next to it, where
/// they inherit the conditioning of `r cos θ − R` at the crown's edges.
fn crown_moments<S: Scalar>(
    re: f64,
    r_norm: S,
    inner: &Edge<S>,
    outer: &Edge<S>,
    width: S,
) -> Moments<S> {
    let big_r = S::from_f64(re);
    let cap = (r_norm - big_r) * (r_norm + big_r);
    let rr = r_norm * r_norm;
    let rrr_r = rr * r_norm * big_r;
    if width.value() < inner.s.value() {
        let (points, weights) = crate::dsst::gaussian::Rule::P12.nodes_weights();
        let far = (r_norm + big_r) * (r_norm + big_r);
        let zero = S::from_f64(0.0);
        let (mut view, mut versine, mut across) = (zero, zero, zero);
        for (&node, &weight) in points.iter().zip(weights) {
            let s = inner.s + width * S::from_f64(0.5 * (1.0 + node));
            let rise = inner.rise + width * S::from_f64(0.5 * (1.0 + node));
            let height = outer.height + width * S::from_f64(0.5 * (1.0 - node));
            let kernel = S::from_f64(0.5 * weight) * height / (s * s);
            view = view + kernel * (cap + s);
            versine = versine + kernel * (cap + s) * rise;
            across = across + kernel * (far - s) * rise;
        }
        return Moments {
            view: width * view / (S::from_f64(4.0) * rr),
            versine: width * versine / (S::from_f64(8.0) * rrr_r),
            across: -(width * across) / (S::from_f64(16.0) * rrr_r),
        };
    }
    let log = (outer.s / inner.s).ln();
    let product = inner.s * outer.s;
    let mean = (inner.s + outer.s) * S::from_f64(0.5);
    let altitude = r_norm - big_r;
    let near = altitude * altitude;
    let spread = S::from_f64(3.0) * rr + S::from_f64(re * re);
    Moments {
        view: width * (cap * inner.height + inner.s * outer.height)
            / (S::from_f64(4.0) * rr * product),
        versine: (cap * cap * log - width * (mean + near * cap * cap / product - near))
            / (S::from_f64(8.0) * rrr_r),
        across: -(cap * spread * log + width * (mean - spread - cap * cap * cap / product))
            / (S::from_f64(16.0) * rrr_r),
    }
}

/// Orekit 13.1.7's grid, element for element: the cap lumped at its centre, then crowns at
/// colatitudes `1.5Δ, 2.5Δ, …` while their centres lie below the horizon, each swept in azimuth by
/// steps of `Δ`, with [`elementary_flux`]'s cosine.
#[cfg(test)]
fn orekit_walk<S: Scalar, F: Fn(&[S; 3]) -> S>(
    re: f64,
    ares: f64,
    r: &[S; 3],
    exitance: F,
) -> [S; 3] {
    let r_norm = dot3(r, r).sqrt();
    let inv_r_norm = r_norm.recip();
    let pg_scale = S::from_f64(re) * inv_r_norm;
    let projected = [r[0] * pg_scale, r[1] * pg_scale, r[2] * pg_scale];
    let q = (r[0] * r[0] + r[1] * r[1]).sqrt().recip();
    let east = [-(q * r[1]), q * r[0], S::from_f64(0.0)];

    let center_area = TAU * re * re * (1.0 - libm::cos(ares));
    let mut flux = elementary_flux(r, &projected, center_area, exitance(&projected));

    let cap_limit = libm::acos(re / r_norm.value());
    let re2 = re * re;
    let sector_bound = step_bound(0.5 * ares, TAU, ares);
    let mut crowns_left = step_bound(1.5 * ares, cap_limit, ares);
    let mut east_off = 1.5 * ares;
    while east_off < cap_limit && crowns_left > 0 {
        crowns_left -= 1;
        let first_center = rotate_vector(&east, east_off, &projected);
        let sector_area = re2 * 2.0 * ares * libm::sin(0.5 * ares) * libm::sin(east_off);
        let mut sectors_left = sector_bound;
        let mut radial_off = 0.5 * ares;
        while radial_off < TAU && sectors_left > 0 {
            sectors_left -= 1;
            let center = rotate_vector(&projected, radial_off, &first_center);
            let df = elementary_flux(r, &center, sector_area, exitance(&center));
            flux = [flux[0] + df[0], flux[1] + df[1], flux[2] + df[2]];
            radial_off += ares;
        }
        east_off += ares;
    }
    flux
}

/// `⌈2π/Δ⌉` as a count. The cast saturates, so a step too fine to pay for gives `usize::MAX`, a
/// walk that is finite though nobody waits for it, as [`step_bound`] allows.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn sector_count(sectors: f64) -> usize {
    sectors as usize
}

/// An upper bound on how many steps of `step` from `start` can stay strictly below `bound`.
///
/// The grid walks are `off += step` until `off < bound` fails, and `off > 0` is a termination proof
/// in ℝ, not in f64: once `step < ulp(off)/2` the sum stops advancing, so for `step ≲ bound·2⁻⁵³` it
/// plateaus below its bound and the walk never ends. [`AngularResolution`] now rejects those steps
/// at construction, which is the honest place for it, so this is a second line and not the only one:
/// it also bounds a walk whose step is representable but unpayable, where the `<` test would
/// eventually fire after 1e16 passes nobody is waiting for.
///
/// A bound, not a count: the walks keep their own `<` test, which stays authoritative because a
/// closed-form ratio and an accumulated sum disagree by an ulp on exactly the boundaries the grid is
/// pinned at. `+ 1` covers that disagreement in the safe direction. The `f64 → usize` cast
/// saturates, so an unreachable or NaN bound gives `0` and an unpayable one `usize::MAX`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn step_bound(start: f64, bound: f64, step: f64) -> usize {
    (libm::ceil((bound - start) / step) as usize).saturating_add(1)
}

/// Which grid sums the sphere.
#[derive(Clone, Copy)]
enum Grid {
    /// Lambert's law, each piece's kernel integrated exactly: [`walk`].
    Lambert,
    /// Orekit 13.1.7's grid and cosine, kept so the sum can still be compared with Orekit's
    /// element for element: [`orekit_walk`].
    #[cfg(test)]
    Orekit,
}

/// One element of Orekit 13.1.7's grid — a port of its `computeElementaryFlux` (the `double`
/// path). `sat` and `center` are inertial (satellite position and the element centre on the sphere),
/// `area` the element's area and `exitance` what it radiates, divided by `c`. The flux is
/// `area·cos α/(π |r − p|³)` times the exitance, along `r − p`, or zero if the satellite cannot see
/// the area. Orekit takes `cos α` between the element's normal and the satellite's geocentric
/// position, not the ray from the element: that is not Lambert's law.
#[cfg(test)]
fn elementary_flux<S: Scalar>(sat: &[S; 3], center: &[S; 3], area: f64, exitance: S) -> [S; 3] {
    let center_norm = dot3(center, center).sqrt();
    let rv = [sat[0] - center[0], sat[1] - center[1], sat[2] - center[2]];
    let rn = dot3(&rv, &rv).sqrt();
    let cos_alpha = dot3(center, sat) / (center_norm * dot3(sat, sat).sqrt());

    // Horizon gate on the value — a measure-zero boundary the STM is not defined across.
    if cos_alpha.value() <= 0.0 {
        return [S::from_f64(0.0); 3];
    }

    // Lambert/inverse-square projected area, along r = sat − center.
    let scale = S::from_f64(area) * cos_alpha / (S::from_f64(PI) * rn * rn * rn) * exitance;
    [rv[0] * scale, rv[1] * scale, rv[2] * scale]
}

/// Knocke's exitance at an element, divided by `c`: the albedo `a Φ cos θ☉` on the daylit side and
/// the infrared `e Φ/4` everywhere, with the zonal coefficients of the element's latitude. `sun` and
/// `sun_norm` are the inertial Sun, `solar_flux` `Φ` at Earth, `a1` and `e1` the annual coefficients.
fn knocke_exitance<S: Scalar>(
    center: &[S; 3],
    sun: &[S; 3],
    sun_norm: f64,
    solar_flux: f64,
    a1: f64,
    e1: f64,
) -> S {
    let center_norm = dot3(center, center).sqrt();

    // Latitude sinus: sinφ = sin(asin(z/|p|)) = z/|p| (the round-trip is exact to a rounding).
    let sin_phi = center[2] / center_norm;
    // Legendre P1(x) = x, P2(x) = 1.5·x² − 0.5.
    let p1 = sin_phi;
    let p2 = S::from_f64(1.5) * sin_phi * sin_phi - S::from_f64(0.5);
    let emissivity = S::from_f64(E0) + S::from_f64(e1) * p1 + S::from_f64(E2) * p2;

    // Albedo only on the daylit side (cosθ☉ > 0), taken from the value.
    let cos_sun = dot3(center, sun) / (center_norm * S::from_f64(sun_norm));
    let albedo = if cos_sun.value() > 0.0 {
        S::from_f64(A0) + S::from_f64(a1) * p1 + S::from_f64(A2) * p2
    } else {
        S::from_f64(0.0)
    };

    let sf = S::from_f64(solar_flux);
    let albedo_and_ir = albedo * sf * cos_sun + emissivity * sf * S::from_f64(0.25);
    albedo_and_ir / S::from_f64(SPEED_OF_LIGHT)
}

/// Rotate `u` about `axis` by `angle` (rad) — a verbatim port of Hipparchus
/// `Rotation(axis, angle, RotationConvention.VECTOR_OPERATOR).applyTo(u)`, the rotation Orekit's Knocke
/// grid uses to place ring/sector centres. The half-angle is negated for the `VECTOR_OPERATOR`
/// convention (a right-handed active rotation of the vector), and `axis` need not be unit — its norm
/// divides the quaternion vector part exactly as Hipparchus does.
///
/// `angle` is an `f64` grid constant; only `axis` and `u` (built from the satellite position) carry
/// derivatives, so the quaternion arithmetic threads the STM through.
#[must_use]
pub fn rotate_vector<S: Scalar>(axis: &[S; 3], angle: f64, u: &[S; 3]) -> [S; 3] {
    let half = -0.5 * angle; // VECTOR_OPERATOR convention
    rotate_by(
        axis,
        S::from_f64(libm::sin(half)),
        S::from_f64(libm::cos(half)),
        u,
    )
}

/// [`rotate_vector`] given the sine and cosine of its negated half-angle, so that the angle may
/// carry derivatives too.
fn rotate_by<S: Scalar>(axis: &[S; 3], sin_half: S, cos_half: S, u: &[S; 3]) -> [S; 3] {
    let norm = dot3(axis, axis).sqrt();
    let coeff = sin_half / norm;
    let q0 = cos_half;
    let q1 = coeff * axis[0];
    let q2 = coeff * axis[1];
    let q3 = coeff * axis[2];
    let (x, y, z) = (u[0], u[1], u[2]);
    let s = q1 * x + q2 * y + q3 * z;
    let two = S::from_f64(2.0);
    [
        two * (q0 * (x * q0 - (q2 * z - q3 * y)) + s * q1) - x,
        two * (q0 * (y * q0 - (q3 * x - q1 * z)) + s * q2) - y,
        two * (q0 * (z * q0 - (q1 * y - q2 * x)) + s * q3) - z,
    ]
}

#[cfg(test)]
mod tests {
    // Verbatim Orekit `%.17e` golden vectors (orekit_earth_radiation.csv) — full precision.
    #![allow(
        clippy::float_cmp,
        clippy::unreadable_literal,
        clippy::excessive_precision,
        clippy::unwrap_used
    )]
    use super::*;
    use crate::ephemeris::Ephemeris;
    use spacelab_testkit::nan_max;

    struct FixedBody([f64; 3]);
    impl Ephemeris for FixedBody {
        fn position(&self, _t: f64) -> [f64; 3] {
            self.0
        }
    }

    const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    // === Orekit 13 KnockeRediffusedForceModel golden fixtures (tools/orekit-oracle,
    // orekit_earth_radiation.csv). A cannonball IsotropicRadiationSingleCoefficient (cr, area, mass)
    // over a spherical Earth of radius AE at the given angular resolution; each case is one
    // acceleration(state, params) call at a (sat position, Sun position, epoch-offset) geometry. ===
    const AE: f64 = 6.37813646000000000e+06;
    const CR: f64 = 1.50000000000000000e+00;
    const AREA: f64 = 1.00000000000000000e+01;
    const MASS: f64 = 1.00000000000000000e+03;
    const ARES: f64 = 1.00000000000000000e-01;

    /// The grid step, as the type that carries its own invariant. Panicking is right in a fixture:
    /// a malformed step is a broken test, not a runtime condition to recover from.
    fn step(ares: f64) -> AngularResolution {
        AngularResolution::new(ares).unwrap()
    }

    /// `min{Δ : τ + Δ > τ}` — the smallest step either grid accumulator can still see, derived from
    /// the bit pattern rather than written out, so it stays right whatever `τ` rounds to.
    fn min_visible_step() -> f64 {
        let half_ulp = 2.0 * f64::EPSILON;
        f64::from_bits(half_ulp.to_bits() + 1)
    }

    fn model() -> crate::spacecraft::Cannonball {
        crate::spacecraft::Cannonball {
            mass: MASS,
            drag_coeff: 0.0,
            area: AREA,
            cr: CR,
        }
    }

    /// Per-component relative error against Orekit, reporting the actual max.
    fn relative_distance(label: &str, got: [f64; 3], want: [f64; 3]) -> f64 {
        let mut max_rel = 0.0_f64;
        for i in 0..3 {
            let rel = if want[i] == 0.0 {
                got[i].abs()
            } else {
                (got[i] - want[i]).abs() / want[i].abs()
            };
            max_rel = nan_max(max_rel, rel);
        }
        std::println!("{label}: max rel err {max_rel:.3e}");
        max_rel
    }

    fn orekit_distance(
        label: &str,
        sat: [f64; 3],
        sun: [f64; 3],
        offset: f64,
        want: [f64; 3],
    ) -> f64 {
        let force = KnockeEarthRadiation {
            model: model(),
            sun: FixedBody(sun),
            equatorial_radius: AE,
            angular_resolution: step(ARES),
            reference_epoch_offset: offset,
            attitude: |_t: f64| IDENTITY,
        };
        // Orekit's cosine, and the identity attitude `acceleration` would apply, so what is compared
        // is the grid, the rotations, the coefficients and the flux law Orekit and this port share.
        let flux = force.grid_sum(0.0, &sat, Grid::Orekit);
        let got = force
            .model
            .radiation(&flux, &unit_sun_dir(&force.sun, 0.0, &sat));
        relative_distance(label, got, want)
    }

    /// Lambert's cosine against a closed form, and Orekit's against its own. (G3)
    ///
    /// A satellite 500 km over the pole with the Sun beneath it sees a cap in polar night: no
    /// albedo, and an emissivity that depends on the element's colatitude alone. The flux is then a
    /// one-dimensional integral, and `derivations/knocke_lambert.mac` evaluates it exactly for both
    /// cosines: 4.2496e-7 under Lambert's law, 8.4738e-7 under Orekit's, a factor 1.994.
    ///
    /// With the kernel's moments exact and each crown sampled at its mean, a linear emissivity is
    /// summed exactly, and what remains is its `P2` term's curvature across a crown: the error stays
    /// under `0.001 Δ²` from Δ = 30° (n = 12, 4.6e-5) to n = 2000 (5.8e-9), where the ratio settles at
    /// 0.0006. Taking each crown at its middle colatitude, the grid stayed only under `0.12 Δ²`
    /// (8.0e-3 at n = 12, 5.6e-7 at n = 2000). Orekit's layout, lumped cap and midpoint crowns, gave 50×
    /// the closed form at n = 12 and was 1.6e-4 off at n = 2000. Under its own cosine the weight does
    /// not vanish at the horizon either, so that error stalls near 3e-4.
    #[test]
    fn a_polar_night_cap_matches_its_closed_form() {
        const LAMBERT: f64 = 4.249_574_206_054_696_1e-7;
        const OREKIT: f64 = 8.473_788_650_164_336_5e-7;
        let r = AE + 500.0e3;
        // A nanoradian off the pole, where the crown axis `east` is undefined.
        let sat = [r * libm::sin(1.0e-9), 0.0, r * libm::cos(1.0e-9)];
        let force = |n: f64| KnockeEarthRadiation {
            model: model(),
            sun: FixedBody([0.0, 0.0, -JPL_SSD_ASTRONOMICAL_UNIT]),
            equatorial_radius: AE,
            angular_resolution: step(TAU / n),
            reference_epoch_offset: 0.0,
            attitude: |_t: f64| IDENTITY,
        };
        let lambert = |n: f64| force(n).rediffused_flux(0.0, &sat)[2] / LAMBERT - 1.0;
        for n in [12.0, 24.0, 36.0, 72.0, 360.0, 600.0, 2000.0] {
            let error = lambert(n);
            let step = TAU / n;
            assert!(
                error.abs() < 0.001 * step * step,
                "n = {n}: Lambert's cosine is {error:.3e} from the closed form, {:.3}·Δ²",
                error.abs() / (step * step)
            );
        }
        let (coarse, fine) = (lambert(600.0).abs(), lambert(2000.0).abs());
        assert!(
            fine < 1e-8,
            "Lambert's cosine: {fine:.3e} from the closed form"
        );
        assert!(
            coarse / fine > 8.0,
            "Δ²-convergence would cut the error 11×, not {:.1}×",
            coarse / fine
        );
        let orekit = force(2000.0).grid_sum(0.0, &sat, Grid::Orekit)[2] / OREKIT - 1.0;
        assert!(
            orekit.abs() < 1e-3,
            "Orekit's cosine: {orekit:.3e} from its closed form"
        );
    }

    /// The central cap's view factor, the crown from the sub-satellite point to `Δ` or to the horizon,
    /// against its closed form `R² sin²Δ / d²` cut at the horizon (G3).
    ///
    /// `derivations/knocke_lambert.mac` (5) derives the form and prints these values at 30 digits.
    /// Orekit's lumped element is the form's `Δ²` term only: 1.054× the cap at Δ = 1°, 13.18× at 15°
    /// and 50.71× at 30°, 500 km over the sphere.
    #[test]
    fn the_central_cap_is_its_closed_form() {
        let cases = [
            (
                500.0e3,
                1.0,
                4.704_822_784_243_584_3e-2,
                1.053_532_762_841_186_2,
            ),
            (
                500.0e3,
                15.0,
                8.411_672_848_475_045_8e-1,
                13.183_191_479_249_774,
            ),
            (
                500.0e3,
                30.0,
                8.598_962_158_985_782_6e-1,
                50.705_377_393_507_759,
            ),
            (
                20_000.0e3,
                1.0,
                3.097_295_347_094_158_5e-5,
                1.000_204_289_367_456,
            ),
            (
                20_000.0e3,
                15.0,
                6.622_876_257_865_753_4e-3,
                1.046_492_957_747_678_1,
            ),
            (
                20_000.0e3,
                30.0,
                2.285_014_120_493_179_9e-2,
                1.192_590_063_102_543_7,
            ),
        ];
        for (height, degrees, exact, lumped_over) in cases {
            let half_angle = degrees * PI / 180.0;
            let r = AE + height;
            let center = Edge::at(AE, r, 0.0);
            let rim = Edge::at(AE, r, half_angle);
            let got = if rim.height > 0.0 {
                let width = 4.0 * AE * libm::sin(0.5 * half_angle).powi(2) * r;
                crown_moments(AE, r, &center, &rim, width).view
            } else {
                let width = center.height;
                crown_moments(AE, r, &center, &Edge::horizon(AE, r), width).view
            };
            assert!(
                (got / exact - 1.0).abs() < 1e-14,
                "{height} m, {degrees}°: {got:e} against {exact:e}"
            );
            // The cap's area over π h², with 1 − cos Δ written as 2 sin²(Δ/2): at 1° the difference
            // loses 7e-13 of its value.
            let half = libm::sin(0.5 * half_angle);
            let lumped = 4.0 * AE * AE * half * half / (height * height);
            assert!(
                (lumped / got / lumped_over - 1.0).abs() < 1e-13,
                "{height} m, {degrees}°: the lumped element is {:.6}× the cap",
                lumped / got
            );
        }
    }

    /// A thin crown keeps its moments to the last digits (G3): the crown from 40° to 40.01° at
    /// 35 786 km, `D/s₁ = 4.3e-5`, against `derivations/knocke_lambert.mac` (8) at 30 digits. The
    /// closed forms of `W` and `T` subtract two terms that agree in their leading digits there: in
    /// f64 they miss `W` by 8.5e-11 of itself, so the crown is taken by quadrature.
    #[test]
    fn a_thin_crown_keeps_its_digits() {
        let r = AE + 35_786.0e3;
        let (lower, upper) = (40.0 * PI / 180.0, 40.01 * PI / 180.0);
        let inner = Edge::at(AE, r, lower);
        let outer = Edge::at(AE, r, upper);
        let width =
            4.0 * AE * libm::sin(0.5 * (lower + upper)) * libm::sin(0.5 * (upper - lower)) * r;
        let moments = crown_moments(AE, r, &inner, &outer, width);
        for (name, got, exact) in [
            (
                "V",
                moments.view,
                4.458_672_327_583_450_623_321_563_076_65e-6,
            ),
            (
                "W",
                moments.versine,
                1.043_381_286_851_103_802_631_229_338_43e-6,
            ),
            (
                "T",
                moments.across,
                -1.576_288_032_987_454_844_618_466_404_6e-7,
            ),
        ] {
            assert!(
                (got / exact - 1.0).abs() < 1e-13,
                "{name}: {got:e} against {exact:e}"
            );
        }
    }

    /// The horizon edge is the edge at the horizon's colatitude `acos(R/r)`: `s = r² − R²`,
    /// `rise = 2R(r − R)` and `height = 0`, each written without the angle. `Edge::at` there leaves
    /// a height of rounding size, 2R times an ulp of `R`, so it is held against `s`.
    #[test]
    fn the_horizon_edge_is_the_edge_at_the_horizon() {
        for height in [500.0e3, 20_000.0e3, 1.0e9] {
            let r = AE + height;
            let at = Edge::at(AE, r, libm::acos(AE / r));
            let horizon = Edge::horizon(AE, r);
            assert!((horizon.s / at.s - 1.0).abs() < 1e-14, "{height} m: s");
            assert!(
                (horizon.rise / at.rise - 1.0).abs() < 1e-14,
                "{height} m: rise"
            );
            assert!(
                horizon.height == 0.0 && at.height.abs() < 1e-14 * at.s,
                "{height} m: height"
            );
        }
    }

    /// A uniform Lambertian sphere: the whole grid, central cap and crowns, against the view factor
    /// `(R/r)²` of `derivations/knocke_lambert.mac` (1), along `r̂` and across it (G3). The crowns'
    /// kernels telescope to the horizon's view factor and the evenly spaced sectors cancel across
    /// `r̂`, so the grid is exact to a rounding: 1.0e-14 at most here. Orekit's midpoint crowns,
    /// even behind the exact cap, missed by 4.1e-2 at 20 000 km and Δ = 30°, and by 2.2e-2 at 500 km
    /// and Δ = 15°, where the first crown's centre lies past the horizon and the strip beyond the cap
    /// is dropped.
    #[test]
    fn a_uniform_sphere_sums_to_its_view_factor() {
        for height in [500.0e3, 20_000.0e3] {
            let r = AE + height;
            let sat = [r * 0.6, r * 0.48, r * 0.64];
            let want = (AE / r) * (AE / r);
            for degrees in [1.0, 15.0, 30.0] {
                let flux = walk(AE, degrees * PI / 180.0, &sat, |_: &[f64; 3]| 1.0);
                let radial = dot3(&flux, &sat) / r;
                let across = [
                    flux[0] - radial * sat[0] / r,
                    flux[1] - radial * sat[1] / r,
                    flux[2] - radial * sat[2] / r,
                ];
                assert!(
                    (radial / want - 1.0).abs() < 1e-13,
                    "{height} m, {degrees}°: {:+.3e} along r̂",
                    radial / want - 1.0
                );
                assert!(
                    dot3(&across, &across).sqrt() < 1e-13 * want,
                    "{height} m, {degrees}°: {:.3e} across r̂",
                    dot3(&across, &across).sqrt() / want
                );
            }
        }
    }

    /// An exitance linear in the point, `α + p̂·b`, against the closed forms of
    /// `derivations/knocke_lambert.mac` (6) and (7) (G3). Along `r̂` its flux is `α(R/r)² + b_r X`, `X`
    /// the visible cap's first moment in `cos γ`; across `r̂` it is `T b_⊥`, `T` the flux (6) per unit
    /// of `sin γ cos φ`. A uniform sphere's flux lies along `r̂`, so only a varying exitance tests where
    /// the samples sit and which way they push.
    ///
    /// Each crown's moments are exact and its samples sit at the kernel's mean, so the grid is exact
    /// at every step: 6.0e-14 at most here, from Δ = π, a cap past the horizon taken at three samples,
    /// to n = 4000, where the rounding of 10⁶ samples adds up. The grid it replaced took each crown at
    /// its middle colatitude and the cap at its centre: across `r̂` it was 10 % short at Δ = 5° and
    /// 500 km, 86 % at 15° and empty at 30° (plans/17 F78).
    #[test]
    fn a_linear_exitance_is_summed_exactly() {
        // (height m, X and T at 30 digits).
        const CASES: [(f64, f64, f64); 2] = [
            (
                500.0e3,
                8.549_949_522_412_629_792e-1,
                -5.129_877_400_784_409_8e-2,
            ),
            (
                20_000.0e3,
                4.558_569_805_081_853_505e-2,
                -3.070_578_142_665_827_0e-3,
            ),
        ];
        let e = [0.0, 0.8, -0.6];
        let h = [-0.8, 0.36, 0.48];
        let (alpha, b_r, b_e, b_h) = (0.7, -0.3, 0.45, -0.25);
        for (height, first_moment, across) in CASES {
            let r = AE + height;
            let up = [0.6, 0.48, 0.64];
            let sat = up.map(|c| c * r);
            let b = [0, 1, 2].map(|i| b_r * up[i] + b_e * e[i] + b_h * h[i]);
            let along = alpha * (AE / r) * (AE / r) + b_r * first_moment;
            let want = [0, 1, 2].map(|i| along * up[i] + across * (b_e * e[i] + b_h * h[i]));
            for n in [2.0, 3.0, 12.0, 24.0, 72.0, 360.0, 2000.0, 4000.0] {
                let flux = walk(AE, TAU / n, &sat, |p: &[f64; 3]| {
                    alpha + dot3(p, &b) / dot3(p, p).sqrt()
                });
                let miss = [0, 1, 2].map(|i| flux[i] - want[i]);
                let error = (dot3(&miss, &miss) / dot3(&want, &want)).sqrt();
                assert!(
                    error < 1e-12,
                    "{height} m, n = {n}: {error:.3e} from the closed forms"
                );
            }
        }
    }

    /// An exitance carrying the azimuthal harmonic `sin³γ cos 3φ` across `r̂`, `α + β Re((p̂·(ê + iĥ))³)`:
    /// the harmonic integrates to nothing in any direction, so the flux is the uniform sphere's
    /// `α(R/r)²` along `r̂` (G3). The grid's `n` azimuths sum `cos 3φ` to zero along `r̂`, and
    /// `cos 2φ` and `cos 4φ` to zero across it, unless `n` divides 2, 3 or 4, so from n = 5 on the
    /// harmonic adds nothing to a rounding at every step, while a grid of three or four azimuths
    /// would keep it. This is what holds the azimuth count to `⌈2π/Δ⌉`: a linear exitance alone is
    /// summed exactly by any three.
    #[test]
    fn an_azimuthal_harmonic_the_grid_resolves_adds_nothing() {
        let e = [0.0, 0.8, -0.6];
        let h = [-0.8, 0.36, 0.48];
        let (alpha, beta) = (0.7, 0.4);
        for height in [500.0e3, 20_000.0e3] {
            let r = AE + height;
            let up = [0.6, 0.48, 0.64];
            let sat = up.map(|c| c * r);
            let along = alpha * (AE / r) * (AE / r);
            for n in [5.0, 12.0, 24.0, 72.0, 360.0, 2000.0] {
                let flux = walk(AE, TAU / n, &sat, |p: &[f64; 3]| {
                    let norm = dot3(p, p).sqrt();
                    let (x, y) = (dot3(p, &e) / norm, dot3(p, &h) / norm);
                    alpha + beta * (x * x * x - 3.0 * x * y * y)
                });
                let miss = [0, 1, 2].map(|i| flux[i] - along * up[i]);
                let error = dot3(&miss, &miss).sqrt() / along;
                assert!(
                    error < 1e-12,
                    "{height} m, n = {n}: {error:.3e} from α(R/r)²"
                );
            }
        }
    }

    /// The distance to Orekit's `KnockeRediffusedForceModel` under its own cosine, over four LEO
    /// geometries (satellite, Sun and epoch varied): the grid, the zonal and seasonal coefficients
    /// and the inverse-square flux the two share. The flux kernel and its exact sums decide
    /// (`derivations/knocke_lambert.mac`, the cap and crown tests above).
    #[test]
    #[ignore = "comparator: the distance to Orekit, not a verdict"]
    fn distance_to_orekit() {
        let distances = [
            orekit_distance(
                "leo_a",
                [
                    6.92813700000000000e+06,
                    5.00000000000000000e+05,
                    8.00000000000000000e+05,
                ],
                [
                    2.48130578062755620e+10,
                    -1.33033126695834660e+11,
                    -5.76679652360023650e+10,
                ],
                1.32624001700000000e+09,
                [
                    2.94015057576616260e-08,
                    3.84728234066039800e-09,
                    4.50453560245457400e-09,
                ],
            ),
            orekit_distance(
                "leo_b",
                [
                    -2.60000000000000000e+06,
                    6.10000000000000000e+06,
                    3.30000000000000000e+06,
                ],
                [
                    1.40582772297491300e+11,
                    4.76689008168298950e+10,
                    2.06631012656421000e+10,
                ],
                1.33488001700000000e+09,
                [
                    -8.52099195474536900e-09,
                    1.56764053717160820e-08,
                    8.95255158567258800e-09,
                ],
            ),
            orekit_distance(
                "leo_c",
                [
                    1.50000000000000000e+06,
                    -3.00000000000000000e+06,
                    6.40000000000000000e+06,
                ],
                [
                    -1.45301436606392820e+11,
                    3.68900047844084900e+10,
                    1.59920286764724850e+10,
                ],
                1.34784001700000000e+09,
                [
                    4.12691043963339500e-09,
                    -6.71916868774013900e-09,
                    1.53440573254043100e-08,
                ],
            ),
            orekit_distance(
                "leo_d",
                [
                    4.50000000000000000e+06,
                    4.50000000000000000e+06,
                    -3.20000000000000000e+06,
                ],
                [
                    9.52246165024761200e+10,
                    -1.03190795973850110e+11,
                    -4.47324028622748500e+10,
                ],
                1.32883201700000000e+09,
                [
                    1.62704842791831230e-08,
                    2.03964099811250900e-08,
                    -1.20168131068493200e-08,
                ],
            ),
        ];

        crate::dsst::comparison_row(
            "Knocke acceleration under Orekit's cosine, largest component",
            "relative",
            &distances,
        );
    }

    /// Earth radiation pushes the satellite *outward* — the reradiated flux comes from below, so the
    /// acceleration has a positive radial component `a·r̂ > 0` at any epoch/geometry. A model-level
    /// sanity independent of the golden numbers.
    #[test]
    fn earth_radiation_pushes_outward() {
        let sat = [6.9e6, 1.1e6, 2.3e6];
        let force = KnockeEarthRadiation {
            model: model(),
            sun: FixedBody([1.2e11, -0.8e11, -0.4e11]),
            equatorial_radius: AE,
            angular_resolution: step(ARES),
            reference_epoch_offset: 1.33e9,
            attitude: |_t: f64| IDENTITY,
        };
        let a = force.acceleration(0.0, &sat, &[0.0; 3]);
        let r_norm = (sat[0] * sat[0] + sat[1] * sat[1] + sat[2] * sat[2]).sqrt();
        let radial = (a[0] * sat[0] + a[1] * sat[1] + a[2] * sat[2]) / r_norm;
        assert!(
            radial > 0.0,
            "Earth radiation must push outward: a·r̂ = {radial:.3e}"
        );
        assert!(
            a[0].abs() + a[1].abs() + a[2].abs() > 0.0,
            "acceleration must be non-zero"
        );
    }

    /// The grid step is the one field whose value decides *control flow* rather than magnitude, and
    /// both hazards it used to carry are now unconstructible. `Δ ≤ 0` never advanced `east_off += Δ`
    /// and the sum ran forever — cargo-mutants found it by timing out on `+= → *=` and `+= → -=` at
    /// both loops, which is the same mutation surviving as a hang rather than as a wrong number.
    /// `Δ = NaN` was worse than a hang: `east_off < cap_limit` is false for a NaN left operand, so
    /// the grid was empty on the first test and the force returned exactly zero — a silently absent
    /// perturbation. `τ + Δ > τ` is already false for `NaN` and for every negative including `−0.0`,
    /// and `is_finite` removes `+∞`, so one test closes both — and a third hazard the campaign found
    /// after them, the step too small for the accumulator to see, which
    /// [`the_grid_walks_are_bounded_where_the_sum_stops_climbing`] takes apart on its own.
    #[test]
    fn only_a_finite_positive_grid_step_is_constructible() {
        for bad in [
            0.0,
            -0.0,
            -ARES,
            -PI,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                AngularResolution::new(bad).is_none(),
                "{bad:?} was accepted as a grid step"
            );
        }
        // The boundary of the domain, not a recommendation: the element count grows as Δ⁻².
        for good in [min_visible_step(), 1e-6, ARES, PI, f64::MAX] {
            assert_eq!(
                AngularResolution::new(good).map(AngularResolution::get),
                Some(good),
                "{good:?} was rejected as a grid step"
            );
        }
    }

    /// A positive step is not enough to make `off += Δ` reach its bound. Once `Δ < ulp(off)/2` the
    /// sum stops climbing: at `Δ = 1e-17` the azimuth accumulator plateaus at exactly `0.125`, well
    /// short of `2π`. That is worse than slow — the walk keeps re-evaluating the element at the
    /// plateau, so the flux it returns is one contribution counted [`step_bound`]-many times, and
    /// the `while radial_off < TAU` alone could not end it for any input, mutated or not.
    ///
    /// Two things answer it, and they answer different halves. `AngularResolution::new` refuses the
    /// step outright, which is where it belongs: `ULP_TAU_HALF` is the smallest one the accumulator
    /// can see, and every value below it is rejected while the boundary itself is kept. And
    /// [`step_bound`] still caps both walks, for the steps that *are* representable and still ask
    /// for more passes than anyone will wait through.
    #[test]
    #[allow(clippy::float_cmp)] // the plateau is bit-exact, which is the whole claim
    fn the_grid_walks_are_bounded_where_the_sum_stops_climbing() {
        let stuck = 1.0e-17;
        let plateau = 0.125;
        assert_eq!(
            plateau + stuck,
            plateau,
            "the accumulator can climb no further"
        );
        assert!(
            plateau < TAU,
            "and it plateaus below the bound it is chasing"
        );
        assert!(
            AngularResolution::new(stuck).is_none(),
            "so the constructor must not hand it out"
        );
        // The floor is exactly where the accumulator stops seeing the step, and it is one-sided.
        // `ulp(τ)/2` is `2·EPSILON`, but round-to-nearest-*even* takes that tie back down, so the
        // half-ulp itself leaves τ unmoved and the floor is the float one above it.
        let half_ulp = 2.0 * f64::EPSILON;
        assert_eq!(TAU + half_ulp, TAU, "the tie rounds down");
        assert!(
            TAU + min_visible_step() > TAU,
            "the float above it does not"
        );
        assert!(AngularResolution::new(min_visible_step()).is_some());
        assert!(AngularResolution::new(half_ulp).is_none());
        assert!(
            step_bound(0.5 * stuck, TAU, stuck) < usize::MAX,
            "and a walk that did start is still bounded"
        );

        // And the bound never truncates a walk the `<` test would have allowed.
        for &ares in &[ARES, 1e-3, 2.0 * PI / 28.5] {
            let (mut off, mut taken) = (0.5 * ares, 0usize);
            while off < TAU {
                off += ares;
                taken += 1;
            }
            assert!(
                taken <= step_bound(0.5 * ares, TAU, ares),
                "Δ = {ares}: {taken} steps"
            );
        }
    }

    /// The step that every other fixture uses reaches a non-empty grid: without this the tests above
    /// would all pass against a force that had quietly stopped summing anything.
    #[test]
    fn the_fixture_step_leaves_the_flux_non_zero() {
        let flux = flux_at(ARES, [6.9e6, 1.1e6, 2.3e6]);
        assert!(
            flux.iter().any(|c| *c != 0.0) && flux.iter().all(|c| c.is_finite()),
            "the fixture grid summed to nothing: {flux:?}"
        );
    }

    /// A Sun at the origin is [`crate::ephemeris::is_absent`]'s sentinel: no Sun, no rediffusion.
    ///
    /// The albedo half of the Knocke sum is driven by the solar flux at the Earth,
    /// `ES·c/(‖s‖/AU)²`, so an absent Sun divides by zero and the flux comes back `inf` — and the
    /// grid then carries that into every element. Returning zero is the contract; the grid is not
    /// entered at all.
    #[test]
    fn an_absent_sun_rediffuses_nothing() {
        let sat = [6.9e6, 1.1e6, 2.3e6];
        let flux = KnockeEarthRadiation {
            model: model(),
            sun: FixedBody([0.0; 3]),
            equatorial_radius: AE,
            angular_resolution: step(ARES),
            reference_epoch_offset: 1.33e9,
            attitude: |_t: f64| IDENTITY,
        }
        .rediffused_flux::<f64>(0.0, &sat);
        assert_eq!(flux, [0.0; 3], "absent Sun: {flux:?}");
    }

    fn at(offset: f64, t: f64, sat: [f64; 3]) -> [f64; 3] {
        KnockeEarthRadiation {
            model: model(),
            sun: FixedBody([1.2e11, -0.8e11, -0.4e11]),
            equatorial_radius: AE,
            angular_resolution: step(ARES),
            reference_epoch_offset: offset,
            attitude: |_t: f64| IDENTITY,
        }
        .rediffused_flux(t, &sat)
    }

    /// The seasonal phase reads `ω·(reference_epoch_offset + t)`, and every Orekit fixture calls at
    /// `t = 0`, where `offset + 0` and `offset − 0` are the same number and nothing distinguishes
    /// the two. Shifting the reference epoch and advancing the evaluation time must be the same
    /// thing, and a quarter of a year apart the season must actually have moved. (G4)
    #[test]
    fn only_the_sum_of_the_epoch_offset_and_the_elapsed_time_reaches_the_season() {
        let sat = [6.9e6, 1.1e6, 2.3e6];
        let quarter = 0.25 * JULIAN_YEAR;
        let split = at(1.33e9, quarter, sat);
        let summed = at(1.33e9 + quarter, 0.0, sat);
        for i in 0..3 {
            let miss = (split[i] - summed[i]).abs() / summed[i].abs();
            assert!(
                miss < 1e-14,
                "axis {i}: the split and summed epochs differ by {miss:.3e}"
            );
        }
        let unmoved = at(1.33e9, 0.0, sat);
        assert!(
            (0..3).any(|i| (split[i] - unmoved[i]).abs() > 1e-6 * unmoved[i].abs()),
            "a quarter year did not move the seasonal coefficients at all"
        );
    }

    /// Two of Knocke's four seasonal coefficients are `0.0` in the published table (`C2`, `K2`), so
    /// `+ C2·sin φ` contributes nothing whichever operator joins it — with one exception: at
    /// `φ = 0` a quotient is `0/0`, and `libm::sin(0.0)` is exactly `0.0`, so the exception is
    /// reachable by evaluating at the reference epoch itself. There the first-order coefficients
    /// take their pure cosine values `a₁ = C1` and `e₁ = K1`.
    #[test]
    fn the_season_is_finite_at_its_own_reference_epoch() {
        let flux = at(0.0, 0.0, [6.9e6, 1.1e6, 2.3e6]);
        assert!(
            flux.iter().all(|c| c.is_finite()),
            "the flux is not finite at phase zero: {flux:?}"
        );
        assert!(
            flux.iter().any(|c| *c != 0.0),
            "the flux vanished: {flux:?}"
        );
    }

    fn flux_at(ares: f64, sat: [f64; 3]) -> [f64; 3] {
        KnockeEarthRadiation {
            model: model(),
            sun: FixedBody([1.2e11, -0.8e11, -0.4e11]),
            equatorial_radius: AE,
            angular_resolution: step(ares),
            reference_epoch_offset: 1.33e9,
            attitude: |_t: f64| IDENTITY,
        }
        .rediffused_flux(0.0, &sat)
    }

    fn agree_to(label: &str, got: [f64; 3], want: [f64; 3], bar: f64) {
        for i in 0..3 {
            let miss = (got[i] - want[i]).abs() / want[i].abs();
            assert!(miss < bar, "{label}, axis {i}: {miss:.3e} relative");
        }
    }

    /// Both grid loops stop on a strict `<`, and a `<=` would add one more element — a whole extra
    /// crown at the horizon, or a duplicate of the first azimuthal sector. Neither boundary is
    /// approached by any fixture, so both ties have to be constructed.
    ///
    /// The horizon `acos(Rₑ/|r|)` lands exactly on the fifth crown offset at this radius, so one
    /// ulp of altitude either side of it must not change the crown count; a `<=` puts a crown
    /// between them. Under Lambert's cosine that crown weighs nothing: every element centred on the
    /// horizon emits at 90° to its normal, so this half now shows the horizon is where the weight
    /// vanishes and can no longer tell `<` from `<=`. The azimuth wraps exactly onto `2π` at
    /// `Δ = 2π/28.5` — where `<=` sweeps the zero sector twice — while one ulp more of `Δ` leaves
    /// the sector count where it was.
    #[test]
    fn the_grid_loops_stop_before_their_bounds_not_on_them() {
        let on_the_crown = [
            3_740_734.896_746_353_7,
            2_244_440.938_047_812_3,
            6_077_974.792_545_862_5,
        ];
        let below = on_the_crown.map(|c: f64| f64::from_bits(c.to_bits() - 1));
        // The fifth crown offset, accumulated the way the loop accumulates it — 1.5Δ then four
        // additions, which is not the same double as 5.5Δ.
        let mut fifth_crown = 1.5 * ARES;
        for _ in 0..4 {
            fifth_crown += ARES;
        }
        assert_eq!(
            libm::acos(AE / libm::sqrt(dot3(&on_the_crown, &on_the_crown))),
            fifth_crown,
            "the horizon no longer falls on a crown boundary; re-derive the radius"
        );
        agree_to(
            "horizon on a crown boundary",
            flux_at(ARES, on_the_crown),
            flux_at(ARES, below),
            1e-12,
        );

        let wrapping = f64::from_bits(0x3fcc_381e_af74_f83f); // 2π/28.5, to the bit
        let sat = [6.9e6, 1.1e6, 2.3e6];
        agree_to(
            "azimuth wrapping onto 2π",
            flux_at(wrapping, sat),
            flux_at(f64::from_bits(wrapping.to_bits() + 1), sat),
            1e-12,
        );
    }

    /// The force monomorphises under [`spacelab_autodiff::Dual`] (the STM path is real) and its AD
    /// Jacobian `∂a/∂r` matches central finite differences — the same AD every other force uses. A
    /// coarse grid keeps the dual evaluation cheap.
    #[test]
    fn ad_jacobian_matches_finite_differences() {
        use spacelab_autodiff::Dual;

        let sun = [1.1e11, -0.9e11, -0.4e11];
        let make = |ares: f64| KnockeEarthRadiation {
            model: model(),
            sun: FixedBody(sun),
            equatorial_radius: AE,
            angular_resolution: step(ares),
            reference_epoch_offset: 1.33e9,
            attitude: |_t: f64| IDENTITY,
        };
        let coarse = make(0.3);
        let sat = [6.9e6, 1.1e6, 2.3e6];

        let rd = [
            Dual::<3>::variable(sat[0], 0),
            Dual::<3>::variable(sat[1], 1),
            Dual::<3>::variable(sat[2], 2),
        ];
        let a = coarse.acceleration(
            Dual::<3>::constant(0.0),
            &rd,
            &[Dual::<3>::constant(0.0); 3],
        );
        let a_f64 = coarse.acceleration(0.0, &sat, &[0.0; 3]);
        // Bit equality: every `Dual` operation the walk uses rounds its value as f64 does.
        for i in 0..3 {
            assert!(
                a[i].value().to_bits() == a_f64[i].to_bits(),
                "value drift on axis {i}: {:e} relative",
                (a[i].value() - a_f64[i]) / a_f64[i]
            );
        }

        let h = 1.0; // 1 m about ~7300 km — the active-element set is stable across it
        for j in 0..3 {
            let mut rp = sat;
            let mut rm = sat;
            rp[j] += h;
            rm[j] -= h;
            let ap = coarse.acceleration(0.0, &rp, &[0.0; 3]);
            let am = coarse.acceleration(0.0, &rm, &[0.0; 3]);
            for i in 0..3 {
                let fd = (ap[i] - am[i]) / (2.0 * h);
                let ad = a[i].grad()[j];
                assert!(
                    (fd - ad).abs() <= 1e-5 * ad.abs() + 1e-20,
                    "∂a[{i}]/∂r[{j}]: AD {ad:.6e} vs FD {fd:.6e}"
                );
            }
        }
    }
}
