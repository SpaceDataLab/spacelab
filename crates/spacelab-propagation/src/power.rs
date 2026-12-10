//! The orbit-average power of a flat solar panel on a circular orbit, and the battery's energy
//! balance and depth of discharge over one revolution (plan 18 Ф31.K).
//!
//! **The frame of one revolution.** `p̂` is the Sun's projection on the orbit plane, `ĥ` the orbit
//! normal of [`crate::eclipse`], `q̂ = ĥ × p̂`. The Sun is `ŝ = (cos β, 0, sin β)` and the satellite is
//! at `r̂(u) = (cos u, sin u, 0)`, `u` the argument of latitude from `p̂` ("orbit noon"), moving
//! along `t̂ = ĥ × r̂`. Over one revolution the plane and the Sun are held fixed. The shadow is the
//! arc `|u − π| < ε` about the anti-Sun point, so the lit arc is `|u| ≤ π − ε`.
//!
//! **Attitude laws** ([`PanelAttitude`]). A flat panel with unit normal `n̂` makes the incidence
//! cosine `n̂·ŝ`; it is clipped at 0 (no generation from the back), and every law gives it as
//! `R cos(u − φ) + C` with `R ≥ 0`:
//!
//! * (a) [`PanelAttitude::OrbitFixed`]: `n̂` fixed in RSW (`r̂`, `t̂`, `ĥ`) — zenith `(1, 0, 0)`,
//!   nadir `(−1, 0, 0)`, the orbit normal `(0, 0, 1)` or any other; `R = cos β·√(n_r² + n_s²)`,
//!   `φ = atan2(−n_s, n_r)`, `C = n_w sin β`.
//! * (b) [`PanelAttitude::SingleAxisTracking`]: the panel turns about `ĥ` to put its normal on
//!   `p̂`, the best it can do in the orbit plane: `n̂·ŝ = cos β` throughout the lit arc.
//! * (c) [`PanelAttitude::TwoAxisTracking`]: `n̂ = ŝ`, `n̂·ŝ = 1`.
//! * (d) a body-fixed panel. On a nadir-pointing body ([`PanelAttitude::NadirBodyFixed`]) the body
//!   axes are [`crate::attitude_law::LofType::Lvlh`]'s, `ẑ = −r̂`, `ŷ = −ĥ`, `x̂ = t̂`, so a body
//!   normal `(b_x, b_y, b_z)` is (a) with `(−b_z, b_x, −b_y)`. On an inertially fixed body
//!   ([`PanelAttitude::InertiallyFixed`]) the normal is given in (`p̂`, `q̂`, `ĥ`):
//!   `n̂·ŝ = n_p cos β + n_h sin β`, constant over the revolution.
//!
//! **The orbit average** ([`mean_cosine`]) is `(1/2π) ∫ max(0, R cos(u − φ) + C) du` over the lit
//! arc: the antiderivative `R sin(u − φ) + C u` over the arcs `|u − φ| < γ`, `cos γ = −C/R`, where
//! the cosine is positive, intersected with the lit arc. Each piece is taken as
//! `2R cos(m − φ) sin w + 2C w`, `m` its midpoint and `w` its half-width, which does not cancel on a
//! short piece. The closed forms this reduces to, with `ε` the half-angle of the shadow:
//! zenith `cos β/π` (while `ε ≤ π/2`, which the cylinder always gives), nadir
//! `cos β (1 − sin ε)/π`, the orbit normal `max(0, sin β)(π − ε)/π`, along-track
//! `cos β (1 + cos ε)/2π`, one-axis `cos β (π − ε)/π`, two-axis `(π − ε)/π`, inertial
//! `max(0, n_p cos β + n_h sin β)(π − ε)/π`. A zenith panel tilted by `τ` towards `ĥ` changes branch
//! where the zero of its cosine meets the shadow, `cos ε = tan τ tan β`; with the cylinder that is
//! `sin β = cos β*·cot τ`, 25.70° for `τ = 45°` at 700 km.
//!
//! **The shadow** ([`eclipse_half_angles`]). The closed forms take a sharp shadow of half-angle `ε`.
//! The cylinder gives one, `ε = π·f` from [`crate::eclipse::eclipse_fraction`]. The cones give two,
//! the umbra's and the penumbra's from [`crate::eclipse::conical_eclipse`]: the Sun's disc is partly
//! hidden between them, and every quantity here is monotone in `ε` (darkening an arc only removes
//! array power), so the value with the partial penumbra lies between the two sharp-shadow values.
//! That is the [`Enclosure`] [`power_budget`] returns; with the cylinder its ends coincide.
//!
//! **The array** ([`SolarArray`]). The electrical power is `P = S(d)·A_eff·max(0, n̂·ŝ)` in sunlight,
//! `S(d) = S☉·(1 au/d)²` ([`solar_irradiance`], `d` the Sun's distance, e.g. `|AnalyticSun::position|`)
//! and `A_eff = A·η·(1 − δ)^L·(1 + κ ΔT)`: the area, the conversion efficiency, a loss `δ` per year
//! for `L` years, and a linear temperature coefficient `κ` (per kelvin, negative for every cell in
//! use) at `ΔT` from the rating temperature.
//!
//! **The battery** ([`Battery`]). The load `P_L` is constant over the revolution. Where the array
//! gives more than the load, the surplus charges the battery through `η_c`; where it gives less, the
//! deficit comes out of it through `η_d`. Over one revolution of period `T`:
//! `S = ∫ max(0, P − P_L)`, the same kernel with `C − P_L/(S(d)·A_eff)`; the deficit
//! `D = P_L T − E_A + S`, `E_A = ∫ P`, since `x = max(0, x) − max(0, −x)`; the **margin**
//! `η_c S − D/η_d` is the battery's net gain over the revolution: **positive means the array
//! restores more than the load took**, negative means it runs down. With no deficit in sunlight
//! (`D = P_L T_e`) the margin is `η_c` times the textbook balance `E_A − P_L T_s − P_L T_e/(η_c η_d)`.
//! The **depth of discharge** is `D/(η_d C)`, `C` the capacity: the energy drawn per revolution, an
//! upper bound on the drawdown between any two instants of a periodic revolution, and the eclipse's
//! `P_L T_e/(η_d C)` when no deficit falls in sunlight. Above 1 the battery cannot carry the load.
//!
//! What the numbers rest on: a circular orbit, one flat panel, no shadowing of the panel by the body,
//! no albedo or Earth infrared on the panel, the Sun and the plane fixed over the revolution, a
//! spherical body, a constant load. Every value is **under H-libm, not outward-rounded**
//! ([`PowerBudget::LABEL`]).
//!
//! Derived in `derivations/power_budget.mac` (48 identities: the frame, the LVLH body axes, the
//! harmonic form, the kernel and its branches, the cylinder's `ε ≤ β* < π/2`, each closed form by
//! integration and by the kernel, the tilted panel's branch, the energy identities, the quoted
//! numbers), and at 60 digits in `derivations/power_budget.gp` by integration with the zeros of the
//! cosine found by `solve` instead of the closed forms; it writes the rows `tests/power.rs` holds the
//! code to (G2, G4).
//!
//! # Example
//!
//! A two-axis tracking panel at 700 km and `β = 0` is lit for `1 − β*/π` of the revolution; a zenith
//! panel averages `cos β/π` whatever the shadow.
//!
//! ```
//! use core::f64::consts::PI;
//! use spacelab_propagation::eclipse::eclipse_fraction;
//! use spacelab_propagation::power::{PanelAttitude, mean_cosine};
//!
//! let (r, body) = (6_378_137.0 + 700_000.0, 6_378_137.0);
//! let half_angle = PI * eclipse_fraction(r, body, 0.0)?;
//! let tracking = mean_cosine(PanelAttitude::TwoAxisTracking, 0.0, half_angle)?;
//! assert!((tracking - (1.0 - half_angle / PI)).abs() < 1e-15);
//! let zenith = PanelAttitude::OrbitFixed { normal: [1.0, 0.0, 0.0] };
//! assert!((mean_cosine(zenith, 0.3, half_angle)? - 0.3_f64.cos() / PI).abs() < 1e-15);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use libm::{atan2, cos, exp, log1p, sin, sqrt};

use crate::eclipse::{EclipseError, Enclosure, conical_eclipse, eclipse_fraction};
use crate::ephemeris::ASTRONOMICAL_UNIT;

/// The nominal total solar irradiance at 1 au, W m⁻²: `S☉ᴺ` of IAU 2015 Resolution B3, exact by
/// definition, the cycle-23 mean of the measured irradiance (1361 ± 1 W m⁻² at 2σ), which varies by
/// about 0.08 % over a solar cycle.
pub const SOLAR_IRRADIANCE_1AU: f64 = 1361.0;

/// Why a power figure was not computed: input outside the model's domain is refused, never answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PowerError {
    /// β is not finite, or is outside `[−π/2, π/2]`.
    BadBeta,
    /// The shadow's half-angle is not finite, or is outside `[0, π]`.
    BadHalfAngle,
    /// The argument of latitude is not finite.
    BadAnomaly,
    /// A panel normal is not finite, or is zero.
    BadNormal,
    /// The array: an area that is not finite and positive, an efficiency outside `(0, 1]`, a loss
    /// per year outside `[0, 1)`, years not finite and non-negative, a temperature term that is not
    /// finite, or `1 + κ ΔT ≤ 0`.
    BadArray,
    /// The load is not finite and non-negative.
    BadLoad,
    /// The battery: a capacity that is not finite and positive, or an efficiency outside `(0, 1]`.
    BadBattery,
    /// The period is not finite and positive.
    BadPeriod,
    /// The Sun's distance is not finite and positive.
    BadSunDistance,
    /// The eclipse geometry refused its input.
    Eclipse(EclipseError),
}

impl core::fmt::Display for PowerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadBeta => f.write_str("beta is not finite or not in [-pi/2, pi/2]"),
            Self::BadHalfAngle => {
                f.write_str("the shadow's half-angle is not finite or not in [0, pi]")
            }
            Self::BadAnomaly => f.write_str("the argument of latitude is not finite"),
            Self::BadNormal => f.write_str("a panel normal is not finite or is zero"),
            Self::BadArray => f.write_str("a solar array parameter is outside its domain"),
            Self::BadLoad => f.write_str("the load is not finite and non-negative"),
            Self::BadBattery => f.write_str("a battery parameter is outside its domain"),
            Self::BadPeriod => f.write_str("the period is not finite and positive"),
            Self::BadSunDistance => f.write_str("the Sun's distance is not finite and positive"),
            Self::Eclipse(e) => write!(f, "eclipse: {e}"),
        }
    }
}

impl core::error::Error for PowerError {}

impl From<EclipseError> for PowerError {
    fn from(e: EclipseError) -> Self {
        Self::Eclipse(e)
    }
}

/// How a flat panel's normal moves over a revolution (module docs). A normal may have any non-zero
/// length; it is normalised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PanelAttitude {
    /// (a) Fixed in RSW: components along `r̂` (zenith), `t̂ = ĥ × r̂` (along-track) and `ĥ`.
    OrbitFixed {
        /// The normal in RSW.
        normal: [f64; 3],
    },
    /// (b) Turned about the orbit normal to face the Sun's projection on the orbit plane.
    SingleAxisTracking,
    /// (c) Facing the Sun.
    TwoAxisTracking,
    /// (d) Fixed on a nadir-pointing body, in the body axes of
    /// [`crate::attitude_law::LofType::Lvlh`]: `ẑ` nadir, `ŷ = −ĥ`, `x̂ = t̂`.
    NadirBodyFixed {
        /// The normal in the body axes.
        normal: [f64; 3],
    },
    /// (d) Fixed on an inertially fixed body, given in (`p̂`, `q̂`, `ĥ`): `p̂` the Sun's projection on
    /// the orbit plane, `q̂ = ĥ × p̂`.
    InertiallyFixed {
        /// The normal in (`p̂`, `q̂`, `ĥ`).
        normal: [f64; 3],
    },
}

/// The incidence cosine `R cos(u − φ) + C`, `R ≥ 0`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Harmonic {
    pub(crate) r: f64,
    pub(crate) phi: f64,
    pub(crate) c: f64,
}

impl Harmonic {
    pub(crate) fn new(attitude: PanelAttitude, beta: f64) -> Result<Self, PowerError> {
        if !(beta.is_finite() && beta.abs() <= FRAC_PI_2) {
            return Err(PowerError::BadBeta);
        }
        let (sb, cb) = (sin(beta), cos(beta));
        Ok(match attitude {
            PanelAttitude::OrbitFixed { normal } => Self::orbit_fixed(unit(normal)?, sb, cb),
            PanelAttitude::NadirBodyFixed { normal } => {
                let [x, y, z] = unit(normal)?;
                Self::orbit_fixed([-z, x, -y], sb, cb)
            }
            PanelAttitude::SingleAxisTracking => Self::constant(cb),
            PanelAttitude::TwoAxisTracking => Self::constant(1.0),
            PanelAttitude::InertiallyFixed { normal } => {
                let [np, _, nh] = unit(normal)?;
                Self::constant(np * cb + nh * sb)
            }
        })
    }

    fn orbit_fixed([nr, ns, nw]: [f64; 3], sb: f64, cb: f64) -> Self {
        Self {
            r: cb * sqrt(nr * nr + ns * ns),
            phi: atan2(-ns, nr),
            c: nw * sb,
        }
    }

    const fn constant(c: f64) -> Self {
        Self {
            r: 0.0,
            phi: 0.0,
            c,
        }
    }

    pub(crate) fn at(self, u: f64) -> f64 {
        (self.r * cos(u - self.phi) + self.c).max(0.0)
    }

    /// `∫ max(0, R cos(u − φ) + C − offset) du` over `|u| ≤ a`, `a ∈ [0, π]`.
    fn lit_integral(self, offset: f64, a: f64) -> f64 {
        let (r, c) = (self.r, self.c - offset);
        if c >= r {
            return 2.0 * r * cos(self.phi) * sin(a) + 2.0 * a * c;
        }
        if c <= -r {
            return 0.0;
        }
        // r > |c|: the cosine is positive on |u − φ| < γ, cos γ = −c/r.
        let gamma = atan2(sqrt((r - c) * (r + c)), -c);
        let mut total = 0.0;
        for k in [-1.0, 0.0, 1.0] {
            let centre = self.phi + k * TAU;
            let lo = (centre - gamma).max(-a);
            let hi = (centre + gamma).min(a);
            if hi > lo {
                let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                total += 2.0 * r * cos(mid - centre) * sin(half) + 2.0 * c * half;
            }
        }
        total.max(0.0)
    }
}

fn unit(v: [f64; 3]) -> Result<[f64; 3], PowerError> {
    let n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if !(n.is_finite() && n > 0.0) {
        return Err(PowerError::BadNormal);
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

fn check_half_angle(half_angle: f64) -> Result<f64, PowerError> {
    if half_angle.is_finite() && (0.0..=PI).contains(&half_angle) {
        Ok(PI - half_angle)
    } else {
        Err(PowerError::BadHalfAngle)
    }
}

/// The clipped incidence cosine `max(0, n̂·ŝ)` at argument of latitude `u` from orbit noon, zero in
/// the shadow `|u − π| < half_angle` (module docs). Radians throughout.
///
/// # Errors
/// [`PowerError::BadBeta`], [`PowerError::BadHalfAngle`], [`PowerError::BadAnomaly`] and
/// [`PowerError::BadNormal`].
pub fn illuminated_cosine(
    attitude: PanelAttitude,
    beta: f64,
    half_angle: f64,
    u: f64,
) -> Result<f64, PowerError> {
    let h = Harmonic::new(attitude, beta)?;
    check_half_angle(half_angle)?;
    if !u.is_finite() {
        return Err(PowerError::BadAnomaly);
    }
    let from_anti_sun = (u.rem_euclid(TAU) - PI).abs();
    Ok(if from_anti_sun < half_angle {
        0.0
    } else {
        h.at(u)
    })
}

/// The orbit average of the clipped incidence cosine over one revolution, zero in the shadow of
/// half-angle `half_angle` about the anti-Sun point: dimensionless, in `[0, 1]` (module docs).
/// Times the irradiance and the area it is the mean power a panel receives.
///
/// # Errors
/// [`PowerError::BadBeta`], [`PowerError::BadHalfAngle`] and [`PowerError::BadNormal`].
pub fn mean_cosine(attitude: PanelAttitude, beta: f64, half_angle: f64) -> Result<f64, PowerError> {
    let h = Harmonic::new(attitude, beta)?;
    let a = check_half_angle(half_angle)?;
    Ok(h.lit_integral(0.0, a) / TAU)
}

/// `S☉·(1 au/d)²`, W m⁻², the irradiance at the Sun's distance `sun_distance` (metres; e.g. the
/// length of `AnalyticSun::position`).
///
/// # Errors
/// [`PowerError::BadSunDistance`].
pub fn solar_irradiance(sun_distance: f64) -> Result<f64, PowerError> {
    if !(sun_distance.is_finite() && sun_distance > 0.0) {
        return Err(PowerError::BadSunDistance);
    }
    let ratio = ASTRONOMICAL_UNIT / sun_distance;
    Ok(SOLAR_IRRADIANCE_1AU * ratio * ratio)
}

/// Which shadow the half-angle of the eclipse comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shadow {
    /// The cylinder of the body's radius: one sharp edge.
    Cylinder,
    /// The umbra and the penumbra cones: the half-angle is an enclosure.
    Cones,
}

/// The half-angle of the eclipse arc about the anti-Sun point, radians: the cylinder's at both ends,
/// or the umbra's (`lower`) and the penumbra's (`upper`). The arguments are those of
/// [`crate::eclipse::conical_eclipse`]; the cylinder does not read `sun_distance`.
///
/// # Errors
/// [`PowerError::Eclipse`] with the eclipse module's refusal.
pub fn eclipse_half_angles(
    orbit_radius: f64,
    body_radius: f64,
    sun_distance: f64,
    beta: f64,
    shadow: Shadow,
) -> Result<Enclosure, PowerError> {
    Ok(match shadow {
        Shadow::Cylinder => {
            let e = PI * eclipse_fraction(orbit_radius, body_radius, beta)?;
            Enclosure { lower: e, upper: e }
        }
        Shadow::Cones => {
            let c = conical_eclipse(orbit_radius, body_radius, sun_distance, beta)?;
            Enclosure {
                lower: PI * c.umbra,
                upper: PI * c.penumbra,
            }
        }
    })
}

/// A flat solar array (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolarArray {
    /// The cell area, m².
    pub area: f64,
    /// The conversion efficiency at the rating temperature, in `(0, 1]`.
    pub efficiency: f64,
    /// The fraction of power lost per year, in `[0, 1)`.
    pub loss_per_year: f64,
    /// The years in orbit, `≥ 0`.
    pub years: f64,
    /// The temperature coefficient of power `κ`, per kelvin (negative for every cell in use).
    pub temperature_coefficient: f64,
    /// The operating temperature less the rating temperature, kelvin.
    pub temperature_offset: f64,
}

impl SolarArray {
    /// `A·η·(1 − δ)^L·(1 + κ ΔT)`, m²: the area that, times the irradiance and the incidence
    /// cosine, gives the electrical power. `(1 − δ)^L` is `exp(L·log1p(−δ))`.
    ///
    /// # Errors
    /// [`PowerError::BadArray`].
    pub fn effective_area(&self) -> Result<f64, PowerError> {
        let thermal = 1.0 + self.temperature_coefficient * self.temperature_offset;
        let ok = self.area.is_finite()
            && self.area > 0.0
            && self.efficiency > 0.0
            && self.efficiency <= 1.0
            && (0.0..1.0).contains(&self.loss_per_year)
            && self.years.is_finite()
            && self.years >= 0.0
            && thermal.is_finite()
            && thermal > 0.0;
        if !ok {
            return Err(PowerError::BadArray);
        }
        let aged = exp(self.years * log1p(-self.loss_per_year));
        Ok(self.area * self.efficiency * aged * thermal)
    }
}

/// The battery: usable capacity and the two conversion efficiencies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Battery {
    /// The usable capacity, joules (3600 per watt-hour).
    pub capacity: f64,
    /// The fraction of the array's surplus that is stored, in `(0, 1]`.
    pub charge_efficiency: f64,
    /// The fraction of the stored energy drawn that reaches the load, in `(0, 1]`.
    pub discharge_efficiency: f64,
}

/// What [`power_budget`] needs: the orbit and the Sun, the panel, the load and the battery.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerInput {
    /// The orbit radius, metres.
    pub orbit_radius: f64,
    /// The body's radius, metres.
    pub body_radius: f64,
    /// The Sun's distance, metres: it sets the irradiance, and the cones.
    pub sun_distance: f64,
    /// The β angle, radians.
    pub beta: f64,
    /// One revolution of the argument of latitude, seconds.
    pub period: f64,
    /// The shadow model.
    pub shadow: Shadow,
    /// The panel's attitude law.
    pub attitude: PanelAttitude,
    /// The array.
    pub array: SolarArray,
    /// The constant load, watts.
    pub load: f64,
    /// The battery.
    pub battery: Battery,
}

/// One revolution's power figures (module docs). Each is an [`Enclosure`]: with [`Shadow::Cones`]
/// one end takes the umbra and the other the penumbra as a sharp shadow, the side of each stated
/// below; with [`Shadow::Cylinder`] the ends coincide.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerBudget {
    /// The shadow's half-angle about the anti-Sun point, radians: umbra to penumbra.
    pub eclipse_half_angle: Enclosure,
    /// The time in shadow per revolution, seconds: umbra to penumbra.
    pub eclipse_duration: Enclosure,
    /// The orbit-average incidence cosine ([`mean_cosine`]): the lower end has the penumbra dark.
    pub mean_cosine: Enclosure,
    /// The array's mean electrical power over the revolution, watts.
    pub mean_array_power: Enclosure,
    /// The array's energy over one revolution, joules.
    pub array_energy: Enclosure,
    /// The battery's net gain over one revolution, `η_c S − D/η_d`, joules: positive when the array
    /// restores more than the load took. The **lower** end is the safe side for an accept.
    pub margin: Enclosure,
    /// The energy drawn from the battery per revolution over its capacity, `D/(η_d C)`. The
    /// **upper** end is the safe side; above 1 the battery cannot carry the load.
    pub depth_of_discharge: Enclosure,
}

impl PowerBudget {
    /// What the values rest on: the `libm` elementary functions within their measured error
    /// (H-libm), and round-to-nearest arithmetic rather than outward rounding.
    pub const LABEL: &'static str = "under H-libm, not outward-rounded";
}

/// One revolution's figures at one sharp shadow.
struct Revolution {
    mean_cosine: f64,
    array_energy: f64,
    margin: f64,
    depth_of_discharge: f64,
}

/// The [`PowerBudget`] of one revolution (module docs).
///
/// # Errors
/// Every [`PowerError`]: each field of `input` is checked against its domain.
pub fn power_budget(input: &PowerInput) -> Result<PowerBudget, PowerError> {
    let h = Harmonic::new(input.attitude, input.beta)?;
    let irradiance = solar_irradiance(input.sun_distance)?;
    let k = irradiance * input.array.effective_area()?;
    let (load, battery, period) = (input.load, input.battery, input.period);
    if !(load.is_finite() && load >= 0.0) {
        return Err(PowerError::BadLoad);
    }
    let efficiency = |e: f64| e > 0.0 && e <= 1.0;
    if !(battery.capacity.is_finite()
        && battery.capacity > 0.0
        && efficiency(battery.charge_efficiency)
        && efficiency(battery.discharge_efficiency))
    {
        return Err(PowerError::BadBattery);
    }
    if !(period.is_finite() && period > 0.0) {
        return Err(PowerError::BadPeriod);
    }
    let half = eclipse_half_angles(
        input.orbit_radius,
        input.body_radius,
        input.sun_distance,
        input.beta,
        input.shadow,
    )?;
    let revolution = |half_angle: f64| {
        let a = PI - half_angle;
        let mean_cosine = h.lit_integral(0.0, a) / TAU;
        let array_energy = k * period * mean_cosine;
        let surplus = k * period * h.lit_integral(load / k, a) / TAU;
        let deficit = (load * period - array_energy + surplus).max(0.0);
        Revolution {
            mean_cosine,
            array_energy,
            margin: battery.charge_efficiency * surplus - deficit / battery.discharge_efficiency,
            depth_of_discharge: deficit / (battery.discharge_efficiency * battery.capacity),
        }
    };
    let (light, dark) = (revolution(half.lower), revolution(half.upper));
    let span = |lo: f64, hi: f64| Enclosure {
        lower: lo,
        upper: hi,
    };
    Ok(PowerBudget {
        eclipse_half_angle: half,
        eclipse_duration: span(half.lower / PI * period, half.upper / PI * period),
        mean_cosine: span(dark.mean_cosine, light.mean_cosine),
        mean_array_power: span(k * dark.mean_cosine, k * light.mean_cosine),
        array_energy: span(dark.array_energy, light.array_energy),
        margin: span(dark.margin, light.margin),
        depth_of_discharge: span(light.depth_of_discharge, dark.depth_of_discharge),
    })
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::many_single_char_names,
    reason = "a refused input in a test is a failed test; f, g, x, w, h are the quadrature's names"
)]
mod tests {
    //! G4: one revolution's energy, by Gauss–Legendre quadrature of the shipped instantaneous
    //! power between its kinks, which bisection finds on the shipped function, against the orbit
    //! average times the period.

    use super::*;
    use crate::dsst::gaussian::Rule;

    /// The zero of `f` on `[lo, hi]`, where `f(lo)` and `f(hi)` differ in sign, to the last double.
    fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
        let positive_at_lo = f(lo) > 0.0;
        loop {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                return mid;
            }
            if (f(mid) > 0.0) == positive_at_lo {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    /// `∫ f` over one revolution, cut at every kink: the shadow's edges and the zeros of `g` and
    /// of `g − level`, found by bisection on a 4096-cell scan of their signs.
    fn quadrature(
        f: impl Fn(f64) -> f64,
        g: impl Fn(f64) -> f64,
        level: f64,
        edges: &[f64],
    ) -> f64 {
        let (lo, hi) = (-PI, PI);
        let mut cuts = vec![lo, hi];
        cuts.extend_from_slice(edges);
        let cells = 4096;
        for j in 0..cells {
            let a = lo + (hi - lo) * f64::from(j) / f64::from(cells);
            let b = lo + (hi - lo) * f64::from(j + 1) / f64::from(cells);
            for shift in [0.0, level] {
                let s = |u: f64| g(u) - shift;
                if (s(a) > 0.0) != (s(b) > 0.0) {
                    cuts.push(bisect(s, a, b));
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        let (x, w) = Rule::P48.nodes_weights();
        cuts.windows(2)
            .map(|s| {
                let (m, h) = (0.5 * (s[0] + s[1]), 0.5 * (s[1] - s[0]));
                h * x
                    .iter()
                    .zip(w)
                    .map(|(xi, wi)| wi * f(m + h * xi))
                    .sum::<f64>()
            })
            .sum()
    }

    const ATTITUDES: [PanelAttitude; 7] = [
        PanelAttitude::OrbitFixed {
            normal: [1.0, 0.0, 0.0],
        },
        PanelAttitude::OrbitFixed {
            normal: [-1.0, 0.0, 0.0],
        },
        PanelAttitude::OrbitFixed {
            normal: [0.3, -0.8, 0.5],
        },
        PanelAttitude::NadirBodyFixed {
            normal: [0.2, -0.6, -0.7],
        },
        PanelAttitude::SingleAxisTracking,
        PanelAttitude::TwoAxisTracking,
        PanelAttitude::InertiallyFixed {
            normal: [0.6, 0.1, -0.4],
        },
    ];

    /// G4: the energy of one revolution by quadrature of the instantaneous cosine equals the orbit
    /// average times the period, and the array's energy less the load's equals the surplus less
    /// the deficit, each by quadrature of the instantaneous power.
    #[test]
    fn one_revolution_closes_to_rounding() {
        let mut worst_mean = 0.0_f64;
        let mut worst_balance = 0.0_f64;
        for attitude in ATTITUDES {
            for beta in [-1.2, -0.4, 0.0, 0.25, 0.9, 1.5] {
                for half_angle in [0.0, 0.4, 1.1, 2.0] {
                    let h = Harmonic::new(attitude, beta).expect("in domain");
                    let cosine = |u: f64| {
                        illuminated_cosine(attitude, beta, half_angle, u).expect("in domain")
                    };
                    let raw = |u: f64| h.r * cos(u - h.phi) + h.c;
                    let edges = [PI - half_angle, half_angle - PI];
                    let by_quadrature = quadrature(cosine, raw, 0.0, &edges) / TAU;
                    let closed = mean_cosine(attitude, beta, half_angle).expect("in domain");
                    worst_mean = worst_mean.max((by_quadrature - closed).abs());

                    // k = 1, load 0.3: the surplus and the deficit integrated directly.
                    let load = 0.3;
                    let surplus = quadrature(|u| (cosine(u) - load).max(0.0), raw, load, &edges);
                    let deficit = quadrature(|u| (load - cosine(u)).max(0.0), raw, load, &edges);
                    let array = TAU * closed;
                    worst_balance =
                        worst_balance.max((array - load * TAU - (surplus - deficit)).abs());
                    let shipped = h.lit_integral(load, PI - half_angle);
                    worst_balance = worst_balance.max((shipped - surplus).abs());
                }
            }
        }
        assert!(
            worst_mean < 4e-15,
            "mean cosine against quadrature: {worst_mean:e}"
        );
        assert!(worst_balance < 2e-14, "energy balance: {worst_balance:e}");
        std::eprintln!("G4: mean cosine {worst_mean:e}, energy balance {worst_balance:e}");
    }
}
