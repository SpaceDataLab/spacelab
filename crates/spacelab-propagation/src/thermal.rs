//! The thermal balance of one node with one flat radiator on a circular orbit: the plate's view
//! factor to the Earth at any tilt, the orbit-average equilibrium, its time constant, the
//! orbit-periodic temperature, and the radiator area a required temperature needs (plan 20 Ф34.E).
//!
//! **The class is "one node, no conduction".** The spacecraft is one isothermal node of heat
//! capacity `C = m c` that exchanges heat with space only through one flat plate of area `A`, one
//! or two faces, emittance `ε` (grey in the infrared, so it also absorbs the Earth's infrared with
//! `ε`) and solar absorptance `α`:
//!
//! `C dT/dt = Q_int + A q(t) − f ε σ A T⁴`,
//!
//! `f` the number of emitting faces, `Q_int` the heat dissipated inside, `q(t)` the flux the plate
//! absorbs per unit area. There is no gradient across the node, no conduction or radiation to
//! other nodes, no heat leak through the rest of the body and no view of the plate to the body.
//!
//! **The view factor** ([`plate_view_factor`]). A plate whose normal makes the angle `γ` with
//! nadir sees a sphere of angular radius `ρ` (`sin ρ = R/r`) with `F = (1/π)∫ max(0, n̂·ω̂) dΩ`
//! over the sphere's disc. By Nusselt's analogy that is the visible cap projected onto the plate's
//! plane, an ellipse meeting the unit circle, over `π`:
//!
//! * `cos γ ≥ sin ρ` (`γ ≤ π/2 − ρ`), the whole disc in front: `F = sin²ρ cos γ`;
//! * `cos γ ≤ −sin ρ` (`γ ≥ π/2 + ρ`), the whole disc behind: `F = 0`;
//! * between them the plate's plane cuts the disc: with `D = sin²ρ − cos²γ`,
//!   `F = (atan2(√D, cos ρ) − cos ρ √D + sin²ρ cos γ · atan2(√D, −cos ρ cos γ))/π`,
//!   which is `1/2 − asin(cos ρ/sin γ)/π + (sin²ρ cos γ · acos(−cot ρ cot γ) − cos ρ √D)/π` with
//!   each inverse cosine written without its cancellation at `D = 0`.
//!
//! `γ = 0` gives `sin²ρ`, `γ = π/2` gives `(ρ − sin ρ cos ρ)/π`, `γ = π` gives 0; `F` and its slope
//! are continuous at both boundaries, and `F(γ) − F(π − γ) = sin²ρ cos γ`, a two-faced plate's front
//! less its back. Away from the upper boundary the error is a few units in the last place of
//! `sin²ρ`; next to it `F ~ D^{3/2}` is a difference of terms of size `√D` and keeps an absolute,
//! not a relative, error.
//!
//! **The plate on the orbit.** The frame is [`crate::power`]'s: `u` the argument of latitude from
//! orbit noon, the shadow the arc `|u − π| < ε` about the anti-Sun point. The plate's normal is fixed
//! in RSW (`r̂`, `t̂ = ĥ × r̂`, `ĥ`), so its nadir angle `cos γ = −n̂_r` and its view factor are
//! constant over the revolution; a second face has the normal `−n̂`. A face absorbs per unit area
//!
//! `q = (α − η) S max(0, n̂·ŝ) [lit] + α a S F w(u) + ε E_IR F`,
//!
//! `S` the solar irradiance ([`crate::power::solar_irradiance`]), `η` the fraction of the sunlight
//! on the front face that its cells draw off as electricity (`A_eff/A` of
//! [`crate::power::SolarArray`]: that power leaves the plate as electricity, not heat; the back
//! face has none), `a` the albedo, `E_IR` the Earth's infrared exitance, both uniform over the
//! Earth ([`ECSS_ALBEDO`], [`ECSS_EARTH_INFRARED`]).
//!
//! **The albedo is bounded, not modelled.** A point of the visible cap (Earth-central half-angle
//! `λ = π/2 − ρ` about the sub-satellite point) is lit with the cosine of its solar zenith, which
//! lies between `cos(ψ + λ)` and `cos(max(0, ψ − λ))`, `cos ψ = cos β cos u` the sub-satellite
//! zenith's. So the albedo on the plate lies between `α a S F` times `max(0, cos(ψ + λ))` and times
//! `cos(max(0, ψ − λ))` (0 past `ψ = λ + π/2`): the weight `w`. The exact weight, the sunlit
//! crescent of the cap seen through the plate's cut, is not computed. At 550 km the bounds are
//! `1 − cos λ = 8 %` of the albedo apart over the sub-solar point, and wider towards the
//! terminator.
//!
//! **Enclosures** (rule 13). Every figure is an [`Enclosure`]: the lower end takes the lower albedo
//! weight and, with [`Shadow::Cones`], the penumbra as dark; the upper end the upper weight and the
//! umbra. The flux is monotone in both, and the temperature is monotone in the flux (the
//! comparison principle of a scalar ODE), so a **hot case reads the upper end** and a **cold case
//! the lower**. The ends are computed in round-to-nearest under H-libm, not outward-rounded
//! ([`ThermalBalance::LABEL`]); the periodic solution adds its integrator's error.
//!
//! **The node** ([`thermal_balance`]). Over a revolution the mean of `T⁴` is fixed by the mean
//! heat: the orbit-average equilibrium `T̄ = ((Q_int + A q̄)/(f ε σ A))^{1/4}`, `q̄` the flux's
//! orbit mean; the mean temperature is at most `T̄` (Jensen). Linearised about `T̄` the node relaxes
//! with `τ = C/(4 f ε σ A T̄³)`. Within the revolution the orbit-periodic solution is found by
//! shooting: `DOP853` over one revolution, cut at every kink of `q`, and Newton on
//! `T(2π) − T(0)` with the variational equation's `∂T(2π)/∂T(0) = exp(−∫ 4 f ε σ A T³/C dt) < 1`,
//! kept inside the bracket the comparison principle gives (the equilibria of the least and the
//! greatest flux). Convergence is checked: `|T(2π) − T(0)| ≤ 10⁻¹²` of the bracket's top, or
//! [`ThermalError::NoConvergence`]. The shooting's work is bounded: past 2²¹ integrator steps over
//! both ends it is refused with [`IntegrationError::StepLimit`].
//!
//! **A node far quicker than its orbit.** An explicit integrator needs about `P/(6τ)` steps per
//! revolution, so a node of a few joules per kelvin would take millions. Where the floor's time
//! constant `τ_floor = C/(4 f ε σ A T_floor³)` (the slowest relaxation the periodic solution
//! can have, `T_floor` the equilibrium of `q`'s least value) is below `P/2¹²`, the periodic
//! solution follows the equilibrium of the heat it receives and is enclosed without integrating:
//! `q` on a grid of `2¹⁶` points per revolution with its Lipschitz constant `Σ (sun R + albedo)`
//! (the albedo weight moves no faster than `u`, `sin²ψ − cos²β sin²u = sin²β`) bounds the extremes
//! from outside by the equilibria of `q`'s least and greatest values, and from inside by
//! comparison: on a window of `τ_floor ln((T⁺ − T⁻)/(ε T⁺))` whose heat is at least `k z⁴`, a node at
//! or above `T_floor` closes on `z` at least as fast as `exp(−t/τ_floor)`, because
//! `z⁴ − T⁴ − 4T³(z − T) = (z − T)²((z + T)² + 2T²) ≥ 0`. Each extreme is then an interval and the
//! enclosure takes its outer ends: about 0.01 K wide at the switch, the grid's Lipschitz margin
//! deeper in.
//!
//! **The radiator area** ([`radiator_area`]). The area at which the orbit-average equilibrium is the
//! required `T`, `A = Q_int/(f ε σ T⁴ − q̄)`, is the least a node of any capacity can do with:
//! the mean of `T⁴` cannot exceed the maximum's fourth power. The area with `q` replaced by an
//! upper bound of its maximum over the revolution keeps `T` at or below the required value at every
//! instant whatever the capacity: the required `T` is then a supersolution. [`radiator_area_at`] is
//! the area that balances one instant, the zero-capacity sizing of R1 (plan 20 §2.3).
//!
//! What the numbers rest on: one node, no conduction; a circular orbit, the Sun and the orbit plane
//! fixed over the revolution, a spherical Earth of uniform albedo and infrared exitance; a flat
//! plate fixed in RSW with grey, diffuse optics and no view to the body. Inertially fixed and
//! Sun-tracking radiators, whose nadir angle changes over the revolution, are not covered.
//!
//! Derived in `derivations/thermal_balance.mac` (55 identities: the cap's projection, the two
//! segment areas for either sign of `cos γ`, the `atan2` forms, the limits, the boundaries and the
//! slope, front less back, the albedo bounds' branch points, the node's equilibrium, time constant,
//! area and Newton step, the quasi-static enclosure's comparison bound, window and Lipschitz
//! constant, R1's five areas at 40 digits, and [`STEFAN_BOLTZMANN`] certified as the nearest
//! double), and in `derivations/thermal_balance.gp` by quadrature over the cap at 60 digits against
//! the closed form to 30 digits, which writes the rows `tests/thermal.rs` holds the code to (G2, G3,
//! G5), the quick node's cycle among them. The energy balance over one period closes in this
//! module's tests (G4); the shooting lies inside the quasi-static enclosure at the switch.
//!
//! # Example
//!
//! A nadir-facing plate at 550 km sees `sin²ρ` of the Earth; edge-on, `(ρ − sin ρ cos ρ)/π`.
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use spacelab_propagation::thermal::plate_view_factor;
//!
//! let rho = libm::asin(6_378_137.0 / 6_928_137.0);
//! let nadir = plate_view_factor(0.0, rho)?;
//! let edge_on = plate_view_factor(FRAC_PI_2, rho)?;
//! assert!((nadir - 0.847_529_362_006_001_2).abs() < 1e-15);
//! assert!((edge_on - 0.257_885_906_124_959_1).abs() < 1e-15);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use std::vec::Vec;

use libm::{acos, atan2, cos, sin, sqrt};

use crate::dop853::Dop853Dense;
use crate::driver::{Controls, IntegrationError, Trajectory, integrate_dop853};
use crate::dsst::gaussian::Rule;
use crate::eclipse::Enclosure;
use crate::power::{
    Harmonic, PanelAttitude, PowerError, Shadow, eclipse_half_angles, mean_cosine, solar_irradiance,
};
use crate::{DynamicalSystem, Tolerance};

/// The Stefan–Boltzmann constant `σ = 2π⁵k⁴/(15h³c²)`, W m⁻² K⁻⁴, exact since the 2019 SI fixed
/// `k`, `h` and `c` (CODATA 2018): the nearest double, certified in `derivations/thermal_balance.mac`.
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419_184_429_4e-8;

/// The Earth's average albedo, ECSS-E-ST-10-04C Rev.1 (2020-06-15): "average albedo of the Earth
/// is 0,3" (range 0.05–0.6).
pub const ECSS_ALBEDO: f64 = 0.3;

/// The Earth's average infrared exitance, W m⁻², ECSS-E-ST-10-04C Rev.1 (2020-06-15): "230 W m⁻²"
/// (range 150–350).
pub const ECSS_EARTH_INFRARED: f64 = 230.0;

/// Why a thermal figure was not computed: input outside the model's domain is refused, never
/// answered.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ThermalError {
    /// The nadir angle is not finite, or is outside `[0, π]`.
    BadNadirAngle,
    /// The angular radius is not finite, or is outside `(0, π/2)`.
    BadAngularRadius,
    /// The body's radius is not finite and positive, or the orbit radius is not above it.
    BadOrbit,
    /// The albedo is outside `[0, 1]`, or the Earth's infrared exitance is not finite and
    /// non-negative.
    BadEnvironment,
    /// The radiator: an emittance outside `(0, 1]`, an absorptance outside `[0, 1]`, or a
    /// drawn-off fraction outside `[0, absorptance]`.
    BadRadiator,
    /// The node: an area, capacity or period that is not finite and positive, or internal heat
    /// that is not finite and non-negative.
    BadNode,
    /// The node receives no heat at all, so its equilibrium is 0 K and its time constant infinite.
    NoHeat,
    /// The required temperature, or the internal heat to reject, is not finite and positive.
    BadRequirement,
    /// The argument of latitude is not finite.
    BadAnomaly,
    /// At the required temperature the plate absorbs at least what it emits (on the upper end of
    /// the flux), so no area holds it.
    NoArea,
    /// The shooting for the orbit-periodic solution did not meet its tolerance.
    NoConvergence,
    /// The integrator refused a revolution.
    Integration(IntegrationError),
    /// The power module refused the geometry, the Sun's distance or the normal.
    Power(PowerError),
}

impl core::fmt::Display for ThermalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadNadirAngle => f.write_str("the nadir angle is not finite or not in [0, pi]"),
            Self::BadAngularRadius => {
                f.write_str("the angular radius is not finite or not in (0, pi/2)")
            }
            Self::BadOrbit => f.write_str("the orbit radius is not above a positive body radius"),
            Self::BadEnvironment => {
                f.write_str("the albedo or the Earth's infrared is outside its domain")
            }
            Self::BadRadiator => f.write_str("a radiator parameter is outside its domain"),
            Self::BadNode => f.write_str("a node parameter is outside its domain"),
            Self::NoHeat => f.write_str("the node receives no heat"),
            Self::BadRequirement => f.write_str(
                "the required temperature or the heat to reject is not finite and positive",
            ),
            Self::BadAnomaly => f.write_str("the argument of latitude is not finite"),
            Self::NoArea => f.write_str(
                "the plate absorbs at least what it emits: no area holds the temperature",
            ),
            Self::NoConvergence => f.write_str("the orbit-periodic temperature did not converge"),
            Self::Integration(e) => write!(f, "integration: {e:?}"),
            Self::Power(e) => write!(f, "power: {e}"),
        }
    }
}

impl core::error::Error for ThermalError {}

impl From<PowerError> for ThermalError {
    fn from(e: PowerError) -> Self {
        Self::Power(e)
    }
}

impl From<IntegrationError> for ThermalError {
    fn from(e: IntegrationError) -> Self {
        Self::Integration(e)
    }
}

/// The view factor of a flat plate to a sphere (module docs): `nadir_angle` `γ` between the plate's
/// normal and the direction to the sphere's centre, `angular_radius` `ρ` the sphere's, both in
/// radians. Dimensionless, in `[0, sin²ρ]`.
///
/// # Errors
/// [`ThermalError::BadNadirAngle`] and [`ThermalError::BadAngularRadius`].
pub fn plate_view_factor(nadir_angle: f64, angular_radius: f64) -> Result<f64, ThermalError> {
    if !(nadir_angle.is_finite() && (0.0..=PI).contains(&nadir_angle)) {
        return Err(ThermalError::BadNadirAngle);
    }
    if !(angular_radius.is_finite() && angular_radius > 0.0 && angular_radius < FRAC_PI_2) {
        return Err(ThermalError::BadAngularRadius);
    }
    Ok(view_factor(
        cos(nadir_angle),
        sin(angular_radius),
        cos(angular_radius),
    ))
}

/// The view factor from `cos γ`, `sin ρ` and `cos ρ` (module docs).
fn view_factor(cos_gamma: f64, sin_rho: f64, cos_rho: f64) -> f64 {
    if cos_gamma >= sin_rho {
        return sin_rho * sin_rho * cos_gamma;
    }
    if cos_gamma <= -sin_rho {
        return 0.0;
    }
    let root = sqrt((sin_rho - cos_gamma) * (sin_rho + cos_gamma));
    let cut = atan2(root, cos_rho) - cos_rho * root
        + sin_rho * sin_rho * cos_gamma * atan2(root, -cos_rho * cos_gamma);
    // Next to γ = π/2 + ρ the value is a few ulp of √D below terms of size √D, and a rounding can
    // take it below 0, which no view factor is.
    (cut / PI).max(0.0)
}

/// The albedo weight's bounds `(max(0, cos(ψ + λ)), cos(max(0, ψ − λ)))`, the second 0 past
/// `ψ = λ + π/2`, from `cos ψ` and `cos λ = sin ρ`, `sin λ = cos ρ` (module docs).
fn albedo_weights(cos_psi: f64, sin_rho: f64, cos_rho: f64) -> (f64, f64) {
    let sin_psi = sqrt(((1.0 - cos_psi) * (1.0 + cos_psi)).max(0.0));
    let upper = if cos_psi >= sin_rho {
        1.0
    } else if cos_psi <= -cos_rho {
        0.0
    } else {
        cos_psi * sin_rho + sin_psi * cos_rho
    };
    let lower = if cos_psi > cos_rho {
        (cos_psi * sin_rho - sin_psi * cos_rho).max(0.0)
    } else {
        0.0
    };
    (lower, upper)
}

/// The orbit means `(1/2π) ∫ w du` of the two albedo weights, by 48-point Gauss–Legendre between
/// the branch points, graded towards `u = 0` and `u = π`, where `sin ψ = √(sin²β + cos²β sin²u)`
/// has its complex zeros a distance `|β|` away.
fn mean_albedo_weights(beta: f64, sin_rho: f64, cos_rho: f64) -> (f64, f64) {
    let cos_beta = cos(beta);
    let mut cuts = Vec::from([0.0, PI]);
    for level in [sin_rho, -cos_rho, cos_rho] {
        if level.abs() < cos_beta {
            cuts.push(acos(level / cos_beta));
        }
    }
    let mut grade = beta.abs();
    while grade > 0.0 && grade < FRAC_PI_2 {
        cuts.extend([grade, PI - grade]);
        grade *= 2.0;
    }
    cuts.sort_by(f64::total_cmp);
    let (x, w) = Rule::P48.nodes_weights();
    let (mut lower, mut upper) = (0.0, 0.0);
    for pair in cuts.windows(2) {
        let (mid, half) = (0.5 * (pair[0] + pair[1]), 0.5 * (pair[1] - pair[0]));
        if half > 0.0 {
            for (xi, wi) in x.iter().zip(w) {
                let (lo, hi) = albedo_weights(cos_beta * cos(mid + half * xi), sin_rho, cos_rho);
                lower += half * wi * lo;
                upper += half * wi * hi;
            }
        }
    }
    (lower / PI, upper / PI)
}

/// How many faces of the plate radiate and absorb.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Faces {
    /// The front face only; the back is insulated.
    One,
    /// Both faces, the back's normal `−n̂`, with the same optics.
    Two,
}

/// The radiator plate (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Radiator {
    /// The front face's normal in RSW (`r̂` zenith, `t̂ = ĥ × r̂`, `ĥ`); any non-zero length.
    pub normal: [f64; 3],
    /// One or two faces.
    pub faces: Faces,
    /// The infrared emittance `ε`, in `(0, 1]`, also the infrared absorptance.
    pub emittance: f64,
    /// The solar absorptance `α`, in `[0, 1]`.
    pub absorptance: f64,
    /// The fraction `η` of the sunlight on the front face drawn off as electricity, in `[0, α]`:
    /// `effective_area/area` of [`crate::power::SolarArray`] for a plate that carries the array's
    /// cells, 0 for a bare radiator.
    pub drawn_off: f64,
}

/// Where the plate is and what it sees (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exposure {
    /// The orbit radius, metres.
    pub orbit_radius: f64,
    /// The Earth's radius, metres.
    pub body_radius: f64,
    /// The Sun's distance, metres: it sets the irradiance, and the cones.
    pub sun_distance: f64,
    /// The β angle, radians.
    pub beta: f64,
    /// The shadow model.
    pub shadow: Shadow,
    /// The Earth's albedo `a`, in `[0, 1]`.
    pub albedo: f64,
    /// The Earth's infrared exitance `E_IR`, W m⁻².
    pub earth_infrared: f64,
    /// The plate.
    pub radiator: Radiator,
}

/// The node (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    /// The plate's area `A`, m² (of one face).
    pub area: f64,
    /// The heat capacity `C = m c`, J K⁻¹.
    pub capacity: f64,
    /// The heat dissipated inside, W: for a node that turns all its electrical load into heat,
    /// [`crate::power::PowerInput::load`].
    pub internal_heat: f64,
    /// One revolution of the argument of latitude, seconds.
    pub period: f64,
}

/// Which end of an enclosure a computation takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Lower,
    Upper,
}

/// One face's coefficients.
#[derive(Clone, Copy, Debug)]
struct Face {
    harmonic: Harmonic,
    normal: [f64; 3],
    /// `(α − η) S`, W m⁻².
    sun: f64,
    /// `α a S F`, W m⁻².
    albedo: f64,
    /// `ε E_IR F`, W m⁻².
    infrared: f64,
}

/// An exposure checked against its domain, reduced to the coefficients of `q(u)`.
#[derive(Clone, Debug)]
struct Loads {
    faces: Vec<Face>,
    beta: f64,
    cos_beta: f64,
    sin_rho: f64,
    cos_rho: f64,
    half_angle: Enclosure,
    emittance: f64,
}

impl Loads {
    fn new(exposure: &Exposure) -> Result<Self, ThermalError> {
        let (radius, body) = (exposure.orbit_radius, exposure.body_radius);
        if !(body.is_finite() && body > 0.0 && radius.is_finite() && radius > body) {
            return Err(ThermalError::BadOrbit);
        }
        if !((0.0..=1.0).contains(&exposure.albedo)
            && exposure.earth_infrared.is_finite()
            && exposure.earth_infrared >= 0.0)
        {
            return Err(ThermalError::BadEnvironment);
        }
        let plate = exposure.radiator;
        if !(plate.emittance > 0.0
            && plate.emittance <= 1.0
            && (0.0..=1.0).contains(&plate.absorptance)
            && (0.0..=plate.absorptance).contains(&plate.drawn_off))
        {
            return Err(ThermalError::BadRadiator);
        }
        let irradiance = solar_irradiance(exposure.sun_distance)?;
        let half_angle = eclipse_half_angles(
            radius,
            body,
            exposure.sun_distance,
            exposure.beta,
            exposure.shadow,
        )?;
        let sin_rho = body / radius;
        let cos_rho = sqrt((radius - body) * (radius + body)) / radius;
        let front = plate.normal;
        let back = [-front[0], -front[1], -front[2]];
        let normals: &[[f64; 3]] = match plate.faces {
            Faces::One => &[front],
            Faces::Two => &[front, back],
        };
        let mut faces = Vec::with_capacity(normals.len());
        for (index, &normal) in normals.iter().enumerate() {
            let harmonic = Harmonic::new(PanelAttitude::OrbitFixed { normal }, exposure.beta)?;
            let length =
                sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
            let view = view_factor(-normal[0] / length, sin_rho, cos_rho);
            let drawn = if index == 0 { plate.drawn_off } else { 0.0 };
            faces.push(Face {
                harmonic,
                normal,
                sun: (plate.absorptance - drawn) * irradiance,
                albedo: plate.absorptance * exposure.albedo * irradiance * view,
                infrared: plate.emittance * exposure.earth_infrared * view,
            });
        }
        Ok(Self {
            faces,
            beta: exposure.beta,
            cos_beta: cos(exposure.beta),
            sin_rho,
            cos_rho,
            half_angle,
            emittance: plate.emittance,
        })
    }

    /// `f ε σ`, W m⁻² K⁻⁴.
    fn emission(&self) -> f64 {
        let faces = if self.faces.len() == 2 { 2.0 } else { 1.0 };
        faces * self.emittance * STEFAN_BOLTZMANN
    }

    /// The shadow's half-angle at `end`: the penumbra is dark at the lower end.
    const fn half(&self, end: End) -> f64 {
        match end {
            End::Lower => self.half_angle.upper,
            End::Upper => self.half_angle.lower,
        }
    }

    /// Whether `u` is outside the shadow at `end`.
    fn is_lit(&self, u: f64, end: End) -> bool {
        (u.rem_euclid(TAU) - PI).abs() >= self.half(end)
    }

    /// `q(u)`, W m⁻² of plate, at `end`.
    fn flux(&self, u: f64, end: End) -> f64 {
        self.flux_lit(u, end, self.is_lit(u, end))
    }

    /// `q(u)` with the shadow's verdict given: on a piece between two breakpoints it is the
    /// piece's, also at its ends, where the shadow's edge is.
    fn flux_lit(&self, u: f64, end: End, lit: bool) -> f64 {
        let (lower, upper) = albedo_weights(self.cos_beta * cos(u), self.sin_rho, self.cos_rho);
        let weight = match end {
            End::Lower => lower,
            End::Upper => upper,
        };
        self.faces
            .iter()
            .map(|f| {
                let sun = if lit { f.sun * f.harmonic.at(u) } else { 0.0 };
                sun + f.albedo * weight + f.infrared
            })
            .sum()
    }

    /// The orbit mean of `q`, W m⁻², at `end`: [`mean_cosine`] for the Sun, the weights' means for
    /// the albedo.
    fn mean_flux(&self, end: End) -> Result<f64, ThermalError> {
        let (lower, upper) = mean_albedo_weights(self.beta, self.sin_rho, self.cos_rho);
        let weight = match end {
            End::Lower => lower,
            End::Upper => upper,
        };
        let mut total = 0.0;
        for f in &self.faces {
            let attitude = PanelAttitude::OrbitFixed { normal: f.normal };
            let cosine = mean_cosine(attitude, self.beta, self.half(end))?;
            total += f.sun * cosine + f.albedo * weight + f.infrared;
        }
        Ok(total)
    }

    /// A lower bound of `q` over the revolution: the infrared alone.
    fn least_flux(&self) -> f64 {
        self.faces.iter().map(|f| f.infrared).sum()
    }

    /// An upper bound of `q` over the revolution: each face's greatest cosine on the umbra's lit
    /// arc, plus the greatest albedo weight (at `u = 0`), plus the infrared.
    fn greatest_flux(&self) -> f64 {
        let lit = PI - self.half_angle.lower;
        let (_, weight) = albedo_weights(self.cos_beta, self.sin_rho, self.cos_rho);
        self.faces
            .iter()
            .map(|f| {
                let peak = (f.harmonic.phi + PI).rem_euclid(TAU) - PI;
                let mut cosine = f.harmonic.at(lit).max(f.harmonic.at(-lit));
                if peak.abs() <= lit {
                    cosine = cosine.max(f.harmonic.at(peak));
                }
                f.sun * cosine + f.albedo * weight + f.infrared
            })
            .sum()
    }

    /// The kinks and jumps of `q` on `[−π, π]` at `end`, ascending, both ends included: the
    /// shadow's edges, the zeros of each face's cosine, and the albedo weight's branch points.
    fn breakpoints(&self, end: End) -> Vec<f64> {
        let mut cuts = Vec::from([-PI, PI]);
        let half = self.half(end);
        if half > 0.0 && half < PI {
            cuts.extend([PI - half, half - PI]);
        }
        for f in &self.faces {
            let Harmonic { r, phi, c } = f.harmonic;
            if r > c.abs() {
                let gamma = atan2(sqrt((r - c) * (r + c)), -c);
                for zero in [phi - gamma, phi + gamma] {
                    cuts.push((zero + PI).rem_euclid(TAU) - PI);
                }
            }
        }
        for level in [self.sin_rho, -self.cos_rho, self.cos_rho] {
            if level.abs() < self.cos_beta {
                let u = acos(level / self.cos_beta);
                cuts.extend([u, -u]);
            }
        }
        cuts.retain(|u| (-PI..=PI).contains(u));
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| *a - *b <= 1e-12);
        if let Some(last) = cuts.last_mut() {
            *last = PI;
        }
        cuts
    }
}

/// The flux the plate absorbs at argument of latitude `u` (radians from orbit noon), W per m² of
/// plate, summed over its faces: an [`Enclosure`] (module docs).
///
/// # Errors
/// [`ThermalError::BadAnomaly`] and every refusal of the exposure.
pub fn absorbed_flux(exposure: &Exposure, u: f64) -> Result<Enclosure, ThermalError> {
    let loads = Loads::new(exposure)?;
    if !u.is_finite() {
        return Err(ThermalError::BadAnomaly);
    }
    Ok(Enclosure {
        lower: loads.flux(u, End::Lower),
        upper: loads.flux(u, End::Upper),
    })
}

/// The orbit mean of [`absorbed_flux`], W per m² of plate: an [`Enclosure`].
///
/// # Errors
/// Every refusal of the exposure.
pub fn mean_absorbed_flux(exposure: &Exposure) -> Result<Enclosure, ThermalError> {
    let loads = Loads::new(exposure)?;
    Ok(Enclosure {
        lower: loads.mean_flux(End::Lower)?,
        upper: loads.mean_flux(End::Upper)?,
    })
}

/// The radiator area for a required temperature (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiatorArea {
    /// The area, m², at which the orbit-average equilibrium is the required temperature: the least
    /// any node can do with, and enough as its capacity grows without bound. The **upper** end is
    /// the safe side.
    pub orbit_average: Enclosure,
    /// An area, m², that holds the temperature at or below the required one at every instant,
    /// whatever the capacity; `None` when the bound on the greatest flux leaves no finite area.
    pub sufficient: Option<f64>,
}

/// `T⁴` once the requirement is in its domain.
fn check_requirement(internal_heat: f64, temperature: f64) -> Result<f64, ThermalError> {
    if !(internal_heat.is_finite()
        && internal_heat > 0.0
        && temperature.is_finite()
        && temperature > 0.0)
    {
        return Err(ThermalError::BadRequirement);
    }
    let t2 = temperature * temperature;
    Ok(t2 * t2)
}

/// `Q_int/(f ε σ T⁴ − q)`, or `None` when the denominator is not positive.
fn area_for(internal_heat: f64, emitted: f64, absorbed: f64) -> Option<f64> {
    let net = emitted - absorbed;
    (net > 0.0).then(|| internal_heat / net)
}

/// The radiator area that rejects `internal_heat` (W) at `required_temperature` (K) (module docs).
///
/// # Errors
/// [`ThermalError::BadRequirement`], [`ThermalError::NoArea`] when the upper end of the mean flux
/// leaves no finite area, and every refusal of the exposure.
pub fn radiator_area(
    exposure: &Exposure,
    internal_heat: f64,
    required_temperature: f64,
) -> Result<RadiatorArea, ThermalError> {
    let loads = Loads::new(exposure)?;
    let t4 = check_requirement(internal_heat, required_temperature)?;
    let emitted = loads.emission() * t4;
    let lower = area_for(internal_heat, emitted, loads.mean_flux(End::Lower)?);
    let upper = area_for(internal_heat, emitted, loads.mean_flux(End::Upper)?);
    let (Some(lower), Some(upper)) = (lower, upper) else {
        return Err(ThermalError::NoArea);
    };
    Ok(RadiatorArea {
        orbit_average: Enclosure { lower, upper },
        sufficient: area_for(internal_heat, emitted, loads.greatest_flux()),
    })
}

/// The area, m², that balances `internal_heat` at `required_temperature` with the flux of one
/// instant `u`: the zero-capacity sizing. The **upper** end is the safe side.
///
/// # Errors
/// [`ThermalError::BadRequirement`], [`ThermalError::BadAnomaly`], [`ThermalError::NoArea`] when
/// the upper end of the flux leaves no finite area, and every refusal of the exposure.
pub fn radiator_area_at(
    exposure: &Exposure,
    internal_heat: f64,
    required_temperature: f64,
    u: f64,
) -> Result<Enclosure, ThermalError> {
    let loads = Loads::new(exposure)?;
    let t4 = check_requirement(internal_heat, required_temperature)?;
    if !u.is_finite() {
        return Err(ThermalError::BadAnomaly);
    }
    let emitted = loads.emission() * t4;
    let lower = area_for(internal_heat, emitted, loads.flux(u, End::Lower));
    let upper = area_for(internal_heat, emitted, loads.flux(u, End::Upper));
    let (Some(lower), Some(upper)) = (lower, upper) else {
        return Err(ThermalError::NoArea);
    };
    Ok(Enclosure { lower, upper })
}

/// The node's balance over one revolution (module docs). Each figure is an [`Enclosure`]; a hot
/// case reads the upper end, a cold case the lower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalBalance {
    /// The orbit mean of the absorbed flux, W per m² of plate.
    pub mean_absorbed_flux: Enclosure,
    /// The orbit-average equilibrium temperature `T̄`, K.
    pub equilibrium: Enclosure,
    /// The time constant `C/(4 f ε σ A T̄³)` about `T̄`, s: the lower end belongs to the upper `T̄`.
    pub time_constant: Enclosure,
    /// The least temperature of the orbit-periodic solution, K.
    pub minimum: Enclosure,
    /// The greatest temperature of the orbit-periodic solution, K.
    pub maximum: Enclosure,
    /// The shooting's iterations, the greater of the two ends'; 0 at an end the quasi-static
    /// enclosure answered.
    pub iterations: u32,
}

impl ThermalBalance {
    /// What the values rest on: the `libm` elementary functions within their measured error
    /// (H-libm), round-to-nearest arithmetic rather than outward rounding, and for the periodic
    /// solution the integrator's tolerance.
    pub const LABEL: &'static str = "under H-libm, not outward-rounded";
}

/// The shooting's tolerance on `|T(2π) − T(0)|`, relative to the bracket's top.
const PERIODIC_TOLERANCE: f64 = 1e-12;
/// The integrator's relative tolerance, and its absolute one relative to the bracket's top.
const INTEGRATOR_TOLERANCE: f64 = 1e-15;
/// The shooting's iteration cap: Newton inside a bisected bracket needs far fewer.
const MAX_ITERATIONS: u32 = 64;
/// The longest piece the integrator is handed, radians of `u`: on a heavy node `DOP853`'s error
/// estimate lets the step grow to a fifth of a revolution, where its truncation, not its rounding,
/// sets the energy balance.
const LONGEST_PIECE: f64 = TAU / 128.0;
/// The quasi-static enclosure's grid, points per revolution.
const QUASI_STATIC_GRID: f64 = 65_536.0;
/// The least `P/τ_floor` at which the quasi-static enclosure answers. Measured on a tilted plate in
/// `Cones`: the enclosure is 0.013 K wide at `2¹²` and 0.16 K at `2¹⁰`, where `DOP853`, an explicit
/// method, takes about `P/(6τ)` steps per revolution and 38 revolutions to the shooting's tolerance
/// (its rounding noise is above it): 0.86 M steps over both ends at `2¹²`, 5.7 M at `2¹⁶`.
const QUASI_STATIC_SWITCH: f64 = 4_096.0;
/// The most steps, accepted and rejected, the shooting may take over both ends of one balance:
/// 2.4 times the cost of the measured node at the switch.
const STEP_BUDGET: u32 = 1 << 21;

/// The node's ODE in `u`, with its variational equation: `y = [T, ∂T/∂T(−π)]`.
#[derive(Clone, Copy)]
struct NodeOde<'a> {
    loads: &'a Loads,
    end: End,
    area: f64,
    internal_heat: f64,
    /// `f ε σ A`, W K⁻⁴.
    k: f64,
    /// `P/(2π C)`: `dT/du = scale · (heat in − heat out)`.
    scale: f64,
    /// The shadow's verdict on the piece being integrated.
    lit: bool,
}

impl<'a> NodeOde<'a> {
    fn new(loads: &'a Loads, end: End, node: &Node) -> Self {
        Self {
            loads,
            end,
            area: node.area,
            internal_heat: node.internal_heat,
            k: loads.emission() * node.area,
            scale: node.period / (TAU * node.capacity),
            lit: true,
        }
    }

    /// The same ODE on the piece `[a, b]` between two breakpoints, lit or not throughout.
    fn on(self, a: f64, b: f64) -> Self {
        Self {
            lit: self.loads.is_lit(0.5 * (a + b), self.end),
            ..self
        }
    }

    fn rate(&self, u: f64, t: f64) -> f64 {
        let t2 = t * t;
        let q = self.loads.flux_lit(u, self.end, self.lit);
        self.scale * (self.area * q + self.internal_heat - self.k * t2 * t2)
    }
}

impl DynamicalSystem<2> for NodeOde<'_> {
    fn derivative(&self, u: f64, y: &[f64; 2], dydt: &mut [f64; 2]) {
        dydt[0] = self.rate(u, y[0]);
        dydt[1] = -self.scale * 4.0 * self.k * y[0] * y[0] * y[0] * y[1];
    }
}

type Piece = Trajectory<2, Dop853Dense<2>>;

/// The orbit-periodic solution at one end: the temperature at `u = −π` and the revolution's pieces.
struct Periodic {
    start: f64,
    iterations: u32,
    pieces: Vec<Piece>,
}

/// One revolution from `start`, its steps charged to `spent`: past [`STEP_BUDGET`] the revolution
/// is refused with [`IntegrationError::StepLimit`] counting the whole balance's steps.
fn one_revolution(
    ode: &NodeOde<'_>,
    cuts: &[f64],
    start: f64,
    controls: Controls,
    spent: &mut u32,
) -> Result<Vec<Piece>, ThermalError> {
    let mut y = [start, 1.0];
    let mut pieces = Vec::with_capacity(cuts.len());
    for pair in cuts.windows(2) {
        let guess = 0.125 * (pair[1] - pair[0]);
        let on_piece = ode.on(pair[0], pair[1]);
        let left = STEP_BUDGET - *spent;
        let limited = controls.with_max_steps(controls.max_steps.min(left));
        let piece = integrate_dop853(&on_piece, pair[0], &y, pair[1], guess, limited).map_err(
            |e| match e {
                IntegrationError::StepLimit { steps } if left <= controls.max_steps => {
                    IntegrationError::StepLimit {
                        steps: f64::from(*spent) + steps,
                    }
                }
                other => other,
            },
        )?;
        let (accepted, rejected) = piece.step_counts();
        *spent += accepted + rejected;
        y = piece.final_state();
        pieces.push(piece);
    }
    Ok(pieces)
}

fn periodic(
    ode: &NodeOde<'_>,
    lowest: f64,
    highest: f64,
    spent: &mut u32,
) -> Result<Periodic, ThermalError> {
    let mut cuts = Vec::new();
    for pair in ode.loads.breakpoints(ode.end).windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let parts = libm::ceil((b - a) / LONGEST_PIECE).max(1.0);
        let mut j = 0.0;
        while j < parts {
            cuts.push(a + (b - a) * j / parts);
            j += 1.0;
        }
    }
    cuts.push(PI);
    let tolerance = Tolerance::new(INTEGRATOR_TOLERANCE * highest, INTEGRATOR_TOLERANCE);
    let controls = Controls::new(tolerance, 1e-14);
    let (mut lo, mut hi) = (lowest, highest);
    let heat = ode.internal_heat + ode.area * ode.loads.mean_flux(ode.end)?;
    let mut t0 = sqrt(sqrt(heat / ode.k)).clamp(lo, hi);
    for iteration in 1..=MAX_ITERATIONS {
        let pieces = one_revolution(ode, &cuts, t0, controls, spent)?;
        let [end, slope] = pieces.last().map_or([t0, 1.0], Trajectory::final_state);
        let gap = end - t0;
        if gap.abs() <= PERIODIC_TOLERANCE * highest {
            return Ok(Periodic {
                start: t0,
                iterations: iteration,
                pieces,
            });
        }
        if gap > 0.0 {
            lo = t0;
        } else {
            hi = t0;
        }
        let newton = t0 - gap / (slope - 1.0);
        t0 = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
    }
    Err(ThermalError::NoConvergence)
}

/// The least and greatest temperature over the revolution: every step's ends, and wherever the
/// rate changes sign inside a step, its zero found by bisection on the dense output.
fn extremes(ode: &NodeOde<'_>, solution: &Periodic) -> (f64, f64) {
    let (mut least, mut greatest) = (solution.start, solution.start);
    for piece in &solution.pieces {
        let (mut a, finish) = piece.span();
        let ode = ode.on(a, finish);
        for &b in piece.step_ends() {
            let (ta, tb) = (piece.eval(a)[0], piece.eval(b)[0]);
            least = least.min(ta).min(tb);
            greatest = greatest.max(ta).max(tb);
            let rising = |u: f64| ode.rate(u, piece.eval(u)[0]) > 0.0;
            let (mut lo, mut hi) = (a, b);
            if rising(lo) != rising(hi) {
                let at_lo = rising(lo);
                loop {
                    let mid = 0.5 * (lo + hi);
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    if rising(mid) == at_lo {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let t = piece.eval(lo)[0];
                least = least.min(t);
                greatest = greatest.max(t);
            }
            a = b;
        }
    }
    (least, greatest)
}

/// The orbit-periodic solution's extremes at `end` from the equilibria it follows, for a node far
/// quicker than its orbit (module docs): `[outer minimum, inner minimum, inner maximum, outer
/// maximum]`, the least temperature between the first two and the greatest between the last two.
/// `None` where the node is not quick enough, `P/τ_floor < 2¹²`, or nothing holds it above 0 K.
///
/// `q` is sampled on a grid of step `h ≤ 2π/2¹⁶` on every piece between two breakpoints, where it
/// is Lipschitz in `u` with `L = Σ (sun R + albedo)`, so `q` lies within `L h/2` of the grid's
/// extremes on a piece. The outer bounds are the equilibria of `q`'s least and greatest values: the
/// periodic solution lies between them (comparison). The inner bounds: on a window of `Δt =
/// τ_floor ln((T⁺ − T⁻)/(ε T⁺))` before a grid point whose heat is at least `k z⁴`, a node at or
/// above `T⁻` climbs towards `z` at least as fast as `exp(−t/τ_floor)` (`z⁴ − T⁴ ≥ 4T³(z − T)`), so it
/// ends within `(z − T⁻) ε T⁺/(T⁺ − T⁻)` of `z`; mirrored for the minimum.
fn quasi_static(loads: &Loads, end: End, node: &Node, k: f64, ceiling: f64) -> Option<[f64; 4]> {
    let quick = |t: f64| node.period * 4.0 * k * t * t * t / node.capacity >= QUASI_STATIC_SWITCH;
    if !quick(ceiling) {
        return None;
    }
    let equilibrium = |q: f64| {
        let q = q.clamp(loads.least_flux(), loads.greatest_flux());
        sqrt(sqrt((node.internal_heat + node.area * q) / k))
    };
    let lipschitz: f64 = loads
        .faces
        .iter()
        .map(|f| f.sun * f.harmonic.r + f.albedo)
        .sum();
    let mut grids = Vec::new();
    let (mut least, mut greatest) = (f64::INFINITY, f64::NEG_INFINITY);
    for pair in loads.breakpoints(end).windows(2) {
        let (from, to) = (pair[0], pair[1]);
        if to <= from {
            continue;
        }
        let lit = loads.is_lit(0.5 * (from + to), end);
        let steps = libm::ceil((to - from) * QUASI_STATIC_GRID / TAU).max(1.0);
        let step = (to - from) / steps;
        let mut flux = Vec::new();
        let mut done = 0.0;
        while done <= steps {
            flux.push(loads.flux_lit(from + (to - from) * done / steps, end, lit));
            done += 1.0;
        }
        let margin = 0.5 * lipschitz * step;
        for &x in &flux {
            least = least.min(x - margin);
            greatest = greatest.max(x + margin);
        }
        grids.push((flux, step, margin));
    }
    let (floor, top) = (equilibrium(least), equilibrium(greatest));
    if !(floor > 0.0 && quick(floor)) {
        return None;
    }
    let tau = node.capacity / (4.0 * k * floor * floor * floor);
    let residue = f64::EPSILON * top;
    let (window, decay) = if top - floor > residue {
        let c = libm::log((top - floor) / residue);
        (c * tau * TAU / node.period, residue / (top - floor))
    } else {
        (0.0, 1.0)
    };
    let (mut low, mut high) = (top, floor);
    for (flux, step, margin) in &grids {
        let (mut reach, mut covered) = (0, 0.0);
        while covered < window && reach < flux.len() {
            covered += step;
            reach += 1;
        }
        for index in reach..flux.len() {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &x in &flux[index - reach..=index] {
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let z = equilibrium(lo - margin);
            high = high.max(z - (z - floor) * decay);
            let a = equilibrium(hi + margin);
            low = low.min(a + (top - a) * decay);
        }
    }
    Some([floor, low, high, top])
}

/// The node's [`ThermalBalance`] (module docs).
///
/// # Errors
/// [`ThermalError::BadNode`], [`ThermalError::NoHeat`], [`ThermalError::NoConvergence`],
/// [`ThermalError::Integration`] (with [`IntegrationError::StepLimit`] once the shooting passes
/// its budget of 2²¹ steps) and every refusal of the exposure.
pub fn thermal_balance(exposure: &Exposure, node: &Node) -> Result<ThermalBalance, ThermalError> {
    let loads = Loads::new(exposure)?;
    let Node {
        area,
        capacity,
        internal_heat,
        period,
    } = *node;
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if !(positive(area)
        && positive(capacity)
        && positive(period)
        && internal_heat.is_finite()
        && internal_heat >= 0.0)
    {
        return Err(ThermalError::BadNode);
    }
    let k = loads.emission() * area;
    let mean = Enclosure {
        lower: loads.mean_flux(End::Lower)?,
        upper: loads.mean_flux(End::Upper)?,
    };
    if internal_heat + area * mean.lower <= 0.0 {
        return Err(ThermalError::NoHeat);
    }
    let fourth_root = |heat: f64| sqrt(sqrt(heat / k));
    let floor = fourth_root(internal_heat + area * loads.least_flux());
    let ceiling = fourth_root(internal_heat + area * loads.greatest_flux());
    let (cold, hot) = (
        fourth_root(internal_heat + area * mean.lower),
        fourth_root(internal_heat + area * mean.upper),
    );
    let tau = |t: f64| capacity / (4.0 * k * t * t * t);
    let mut ends = [[0.0; 4]; 2];
    let mut iterations = 0;
    let mut spent = 0;
    for (slot, end) in ends.iter_mut().zip([End::Lower, End::Upper]) {
        *slot = if let Some(bounds) = quasi_static(&loads, end, node, k, ceiling) {
            bounds
        } else {
            let ode = NodeOde::new(&loads, end, node);
            let solution = periodic(&ode, floor, ceiling, &mut spent)?;
            iterations = iterations.max(solution.iterations);
            let (least, greatest) = extremes(&ode, &solution);
            [least, least, greatest, greatest]
        };
    }
    Ok(ThermalBalance {
        mean_absorbed_flux: mean,
        equilibrium: Enclosure {
            lower: cold,
            upper: hot,
        },
        time_constant: Enclosure {
            lower: tau(hot),
            upper: tau(cold),
        },
        minimum: Enclosure {
            lower: ends[0][0],
            upper: ends[1][1],
        },
        maximum: Enclosure {
            lower: ends[0][2],
            upper: ends[1][3],
        },
        iterations,
    })
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]
mod tests {
    //! G4: one revolution's energy on the orbit-periodic solution. The heat in, `P (Q_int + A q̄)`
    //! with `q̄` from [`mean_cosine`]'s closed form and the albedo weight's mean, less the heat out,
    //! `∫ f ε σ A T⁴ dt` by 48-point Gauss–Legendre on every step of the solution's dense output,
    //! less `C (T(2π) − T(0))`, is a rounding: each of the `N` steps rounds the state `T` once,
    //! which moves the energy by `C u T`, so the allowance is `4u N (1 + C T_max/E_in)` of `E_in`.

    use super::*;

    fn exposure(normal: [f64; 3], faces: Faces, beta: f64, shadow: Shadow) -> Exposure {
        Exposure {
            orbit_radius: 6_928_137.0,
            body_radius: 6_378_137.0,
            sun_distance: 1.471e11,
            beta,
            shadow,
            albedo: ECSS_ALBEDO,
            earth_infrared: ECSS_EARTH_INFRARED,
            radiator: Radiator {
                normal,
                faces,
                emittance: 0.85,
                absorptance: 0.25,
                drawn_off: 0.05,
            },
        }
    }

    /// `(E_in − E_out − C ΔT)/E_in` over one revolution of `solution`, with the heat in from
    /// `mean_in`, W per m² of plate, and the rounding allowance of the module docs.
    fn energy_residual(
        ode: &NodeOde<'_>,
        solution: &Periodic,
        mean_in: f64,
        node: &Node,
    ) -> (f64, f64) {
        let (x, w) = Rule::P48.nodes_weights();
        let (mut out, mut steps, mut hottest) = (0.0, 0.0, 0.0_f64);
        for piece in &solution.pieces {
            let (mut a, _) = piece.span();
            for &b in piece.step_ends() {
                let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
                for (xi, wi) in x.iter().zip(w) {
                    let t = piece.eval(mid + half * xi)[0];
                    out += half * wi * ode.k * t * t * t * t;
                    hottest = hottest.max(t);
                }
                steps += 1.0;
                a = b;
            }
        }
        out *= node.period / TAU;
        let end = solution.pieces.last().expect("a revolution").final_state()[0];
        let heat_in = node.period * (node.internal_heat + node.area * mean_in);
        let residual = (heat_in - out - node.capacity * (end - solution.start)) / heat_in;
        let u = f64::EPSILON / 2.0;
        let allowance = 4.0 * u * steps * (1.0 + node.capacity * hottest / heat_in);
        (residual, allowance)
    }

    fn cases() -> Vec<(Exposure, Node)> {
        let mut out = Vec::new();
        for (normal, faces) in [
            ([-1.0, 0.0, 0.0], Faces::One),
            ([0.0, 1.0, 0.0], Faces::Two),
            ([0.4, -0.5, 0.7], Faces::One),
            ([0.0, 0.0, 1.0], Faces::Two),
        ] {
            for (beta, shadow) in [
                (0.0, Shadow::Cylinder),
                (0.45, Shadow::Cones),
                (-1.2, Shadow::Cylinder),
            ] {
                for capacity in [2.0e3, 2.0e5] {
                    out.push((
                        exposure(normal, faces, beta, shadow),
                        Node {
                            area: 1.3,
                            capacity,
                            internal_heat: 250.0,
                            period: 5739.0,
                        },
                    ));
                }
            }
        }
        out
    }

    fn solve<'a>(node: &Node, end: End, loads: &'a Loads) -> (NodeOde<'a>, Periodic) {
        let ode = NodeOde::new(loads, end, node);
        let root = |q: f64| sqrt(sqrt((node.internal_heat + node.area * q) / ode.k));
        let (floor, ceiling) = (root(loads.least_flux()), root(loads.greatest_flux()));
        let solution = periodic(&ode, floor, ceiling, &mut 0).expect("converges");
        (ode, solution)
    }

    /// G4: the energy over one period closes on every case, both ends.
    #[test]
    fn one_revolution_balances_its_energy() {
        let (mut worst, mut share) = (0.0_f64, 0.0_f64);
        let mut most = 0;
        for (e, node) in cases() {
            let loads = Loads::new(&e).expect("in domain");
            for end in [End::Lower, End::Upper] {
                let (ode, solution) = solve(&node, end, &loads);
                let mean = loads.mean_flux(end).expect("in domain");
                let (residual, allowance) = energy_residual(&ode, &solution, mean, &node);
                worst = worst.max(residual.abs());
                share = share.max(residual.abs() / allowance);
                most = most.max(solution.iterations);
            }
        }
        assert!(share <= 1.0, "{share}");
        std::eprintln!(
            "G4 energy: worst relative residual {worst:e}, {share:.3} of its allowance, at most {most} shootings"
        );
    }

    /// Rule 16: the energy check fails when the heat in is the other end's.
    #[test]
    fn the_energy_check_fails_on_the_wrong_heat() {
        let mut caught = 0;
        let all = cases();
        for (e, node) in &all {
            let loads = Loads::new(e).expect("in domain");
            let (ode, solution) = solve(node, End::Lower, &loads);
            let wrong = loads.mean_flux(End::Upper).expect("in domain");
            let (residual, allowance) = energy_residual(&ode, &solution, wrong, node);
            if residual.abs() > allowance {
                caught += 1;
            }
        }
        assert_eq!(caught, all.len());
    }

    /// The quasi-static enclosure holds the shooting's extremes on a node just quick enough for it,
    /// on a tilted plate whose flux has slope and a penumbra; the other end's enclosure does not
    /// (rule 16: the check sees a wrong enclosure).
    #[test]
    fn the_shooting_lies_inside_the_quasi_static_enclosure() {
        let e = exposure([0.4, -0.5, 0.7], Faces::One, 0.45, Shadow::Cones);
        let loads = Loads::new(&e).expect("in domain");
        let quick = Node {
            area: 1.3,
            capacity: 1e-6,
            internal_heat: 250.0,
            period: 5739.0,
        };
        let k = loads.emission() * quick.area;
        let ceiling = sqrt(sqrt(
            (quick.internal_heat + quick.area * loads.greatest_flux()) / k,
        ));
        let inside = |b: [f64; 4], (least, greatest): (f64, f64)| {
            let slack = 1e-9;
            b[0] <= least + slack
                && least <= b[1] + slack
                && b[2] <= greatest + slack
                && greatest <= b[3] + slack
        };
        let mut caught = 0;
        for (end, other) in [(End::Lower, End::Upper), (End::Upper, End::Lower)] {
            let floor = quasi_static(&loads, end, &quick, k, ceiling).expect("quick")[0];
            let node = Node {
                capacity: quick.period * 4.0 * k * floor * floor * floor
                    / (QUASI_STATIC_SWITCH * 1.01),
                ..quick
            };
            let bounds = quasi_static(&loads, end, &node, k, ceiling).expect("just quick enough");
            let (ode, solution) = solve(&node, end, &loads);
            let extremes = extremes(&ode, &solution);
            assert!(
                inside(bounds, extremes),
                "{end:?}: {bounds:?} against {extremes:?}"
            );
            std::eprintln!(
                "{end:?}: minimum in [{}, {}], maximum in [{}, {}], shooting {extremes:?}",
                bounds[0],
                bounds[1],
                bounds[2],
                bounds[3]
            );
            let wrong = quasi_static(&loads, other, &node, k, ceiling).expect("quick");
            if !inside(wrong, extremes) {
                caught += 1;
            }
        }
        assert_eq!(caught, 2);
    }

    /// The shooting's fixed point is the one plain iteration of the revolution map reaches.
    #[test]
    fn newton_agrees_with_the_plain_iteration() {
        let e = exposure([-1.0, 0.0, 0.0], Faces::One, 0.45, Shadow::Cones);
        let node = Node {
            area: 1.3,
            capacity: 2.0e3,
            internal_heat: 250.0,
            period: 5739.0,
        };
        let loads = Loads::new(&e).expect("in domain");
        let (ode, solution) = solve(&node, End::Upper, &loads);
        let cuts = loads.breakpoints(End::Upper);
        let controls = Controls::new(Tolerance::new(1e-11, 1e-13), 1e-14);
        let mut t = 250.0;
        for _ in 0..40 {
            let pieces = one_revolution(&ode, &cuts, t, controls, &mut 0).expect("integrates");
            t = pieces.last().expect("a revolution").final_state()[0];
        }
        assert!(
            (t - solution.start).abs() < 1e-8,
            "{t} against {}",
            solution.start
        );
    }

    /// Every kink of the flux is a breakpoint: between two neighbours the flux is smooth, so its
    /// second difference on a fine grid stays small.
    #[test]
    fn the_breakpoints_cut_every_kink() {
        for (e, _) in cases() {
            let loads = Loads::new(&e).expect("in domain");
            for end in [End::Lower, End::Upper] {
                let cuts = loads.breakpoints(end);
                for pair in cuts.windows(2) {
                    let (a, b) = (pair[0], pair[1]);
                    let h = (b - a) / 400.0;
                    let q = |j: u32| loads.flux(a + h * f64::from(j), end);
                    for j in 2..399 {
                        let second = (q(j + 1) - 2.0 * q(j) + q(j - 1)).abs();
                        assert!(
                            second < 2e-3 * (q(j).abs() + 1.0),
                            "{e:?} at {}",
                            a + h * f64::from(j)
                        );
                    }
                }
            }
        }
    }
}
