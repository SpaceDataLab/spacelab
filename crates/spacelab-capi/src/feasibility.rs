//! The feasibility layer through the C ABI (Ф31.G, Ф31.J–N, Ф34.E): the eclipse statistics, the
//! power and thermal budgets, the Δv items, the lifetime screening, the collision exposure and the
//! sensor design calculators. The header's section "Mission feasibility" is the contract.
//!
//! Each entry point is its Rust function and nothing else: the arguments are checked for being
//! finite (`SL_ERR_INVALID_ARGUMENT`), a tag outside its enum is refused the same way, and every
//! refusal of the library is `SL_ERR_DOMAIN`, except a computation that broke down
//! (`SL_ERR_COMPUTE`). `tests/feasibility.rs` holds every answer to the Rust API's bits.
//!
//! ```
//! use spacelab_capi::{SL_ERR_DOMAIN, SL_OK, sl_critical_beta, sl_eclipse_fraction};
//!
//! // From one Earth radius up the shadow cylinder hides a sixth of the orbit at β = 0, and no
//! // eclipse is left above β* = asin(R / r) = 30°.
//! let (r, body) = (2.0 * 6.4e6, 6.4e6);
//! let (mut fraction, mut beta_star) = (0.0, 0.0);
//! // SAFETY: each out-pointer is a live local.
//! unsafe {
//!     assert_eq!(sl_eclipse_fraction(r, body, 0.0, &mut fraction), SL_OK);
//!     assert_eq!(sl_critical_beta(r, body, &mut beta_star), SL_OK);
//!     assert_eq!(sl_eclipse_fraction(body, r, 0.0, &mut fraction), SL_ERR_DOMAIN);
//! }
//! assert!((fraction - 1.0 / 6.0).abs() < 1e-15);
//! assert!((beta_star - core::f64::consts::FRAC_PI_6).abs() < 1e-15);
//! ```

use core::ffi::c_char;
use core::fmt::Display;

use spacelab_astro::lowthrust::edelbaum_delta_v;
use spacelab_core::Vec3;
use spacelab_estimation::exposure::{
    Apsides, ExposureError, FluxSegment, cumulative_collision_probability, encounter_rate,
    expected_impacts, isotropic_mean_relative_speed, pc_threshold_radii, poisson_probability,
    radial_time_fraction, shell_volume, spatial_density,
};
use spacelab_propagation::delta_v::{
    DeltaV, DeltaVBudget, DeltaVRate, avoidance_allowance, circular_node_rate, deorbit,
    drag_makeup, hohmann, inclination_correction, phasing, plane_spread_by_drift_orbit,
    plane_spread_by_time, semi_major_axis_correction,
};
use spacelab_propagation::eclipse::{
    CircularOrbit, Enclosure, beta_angle, beta_at, conical_eclipse, critical_beta,
    eclipse_fraction, eclipse_seasons,
};
use spacelab_propagation::ephemeris::AnalyticSun;
use spacelab_propagation::forces::ExponentialAtmosphere;
use spacelab_propagation::launch::J2Field;
use spacelab_propagation::lifetime_screening::{
    LifetimeInterval, RULES, Rule, RuleStatus, ScreeningError, ScreeningVerdict, SemiAnalyticModel,
    Undetermined, assessment_percentile, king_hele_rates, screen, semi_analytic_lifetime,
};
use spacelab_propagation::power::{
    Battery, PanelAttitude, PowerInput, Shadow, SolarArray, eclipse_half_angles,
    illuminated_cosine, mean_cosine, power_budget, solar_irradiance,
};
use spacelab_propagation::thermal::{
    Exposure, Faces, Node, Radiator, ThermalError, absorbed_flux, mean_absorbed_flux,
    plate_view_factor, radiator_area, radiator_area_at, thermal_balance,
};
use spacelab_sensors::design::optical::{
    DetectorNoise, MtfChain, Radiometry, box_mtf, diffraction_cutoff, diffraction_mtf, giqe5_niirs,
    giqe5_weighted_gsd, giqe5_weighted_rer, ground_displacement, ground_sample_distance,
    imaging_snr, jitter_mtf, signal_electrons, swath,
};
use spacelab_sensors::design::sar::{
    PulseTiming, SarRadar, Snr, Timing, azimuth_resolution, distributed_target_snr,
    doppler_bandwidth, ground_range_resolution, nesz, slant_range_resolution,
};

use super::{
    SL_ERR_BUFFER_TOO_SMALL, SL_ERR_COMPUTE, SL_ERR_DOMAIN, SL_ERR_INVALID_ARGUMENT, SL_OK,
    SlExponentialAtmosphere, SlLifetime, SlVec3, SlWindow, check_finite, copy_to_c_buffer, fail,
    guard, lifetime_out,
};

// ── Tags ──────────────────────────────────────────────────────────────────────────────────────

/// `sl_panel_attitude`.
pub(crate) const PANEL_ORBIT_FIXED: i32 = 0;
pub(crate) const PANEL_SINGLE_AXIS_TRACKING: i32 = 1;
pub(crate) const PANEL_TWO_AXIS_TRACKING: i32 = 2;
pub(crate) const PANEL_NADIR_BODY_FIXED: i32 = 3;
pub(crate) const PANEL_INERTIALLY_FIXED: i32 = 4;
/// `sl_shadow`.
pub(crate) const SHADOW_CYLINDER: i32 = 0;
pub(crate) const SHADOW_CONES: i32 = 1;
/// `sl_delta_v_kind`.
pub(crate) const DELTA_V_IMPULSE: i32 = 0;
pub(crate) const DELTA_V_RATE: i32 = 1;
/// `sl_rule_status`.
pub(crate) const RULE_IN_FORCE: i32 = 0;
pub(crate) const RULE_GUIDELINE: i32 = 1;
pub(crate) const RULE_PROPOSED: i32 = 2;
/// `sl_rule_text`.
pub(crate) const RULE_NAME: i32 = 0;
pub(crate) const RULE_DOCUMENT: i32 = 1;
pub(crate) const RULE_CLAUSE: i32 = 2;
pub(crate) const RULE_DATE: i32 = 3;
pub(crate) const RULE_COUNTED_FROM: i32 = 4;
/// `sl_screening_verdict`.
pub(crate) const SCREEN_PASS: i32 = 0;
pub(crate) const SCREEN_FAIL: i32 = 1;
pub(crate) const SCREEN_STRADDLES: i32 = 2;
pub(crate) const SCREEN_NO_LIMIT: i32 = 3;
/// `sl_timing_kind`.
pub(crate) const TIMING_CLEAR: i32 = 0;
pub(crate) const TIMING_TRANSMIT_IN_WINDOW: i32 = 1;
pub(crate) const TIMING_NADIR_IN_WINDOW: i32 = 2;

// ── Types ─────────────────────────────────────────────────────────────────────────────────────

/// `sl_enclosure`: a value known to lie between two ends.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlEnclosure {
    /// The lower end.
    pub lower: f64,
    /// The upper end.
    pub upper: f64,
}

/// `sl_eclipse_cones`: the eclipse of a circular orbit in the umbra and penumbra cones.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlEclipseCones {
    /// Fraction of each revolution with the whole Sun hidden.
    pub umbra: f64,
    /// Fraction with some of the Sun hidden, the umbra included.
    pub penumbra: f64,
    /// Orbit mean of the hidden part of the Sun's disc.
    pub mean_shadow: f64,
    /// `φ_u`, rad.
    pub umbra_onset_rad: f64,
    /// `φ_p`, rad.
    pub penumbra_onset_rad: f64,
}

/// `sl_circular_orbit`: a circular orbit whose plane turns about the pole of date.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlCircularOrbit {
    /// Orbit radius, m.
    pub radius_m: f64,
    /// Inclination on the J2000 mean equator, rad.
    pub inclination_rad: f64,
    /// Node at the Sun's epoch, rad.
    pub raan_rad: f64,
    /// Node rate, rad/s.
    pub node_rate_rad_s: f64,
    /// One revolution of the argument of latitude, s.
    pub period_s: f64,
}

/// `sl_eclipse_summary`: the counts and extremes of `sl_eclipse_seasons`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlEclipseSummary {
    /// Eclipse seasons, the first windows written.
    pub seasons: usize,
    /// Full-sun intervals, the windows after them.
    pub full_sun: usize,
    /// The least `|β|` of the window, rad.
    pub least_beta_rad: SlEnclosure,
    /// The longest eclipse, s.
    pub longest_eclipse_s: SlEnclosure,
}

/// `sl_panel`: an attitude law and, for the fixed laws, the panel's normal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPanel {
    /// An `sl_panel_attitude`.
    pub law: i32,
    /// The normal in the law's axes; ignored by the two tracking laws.
    pub normal: SlVec3,
}

/// `sl_solar_array`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlSolarArray {
    /// Cell area, m².
    pub area_m2: f64,
    /// Conversion efficiency at the rating temperature.
    pub efficiency: f64,
    /// Fraction of power lost per year.
    pub loss_per_year: f64,
    /// Years in orbit.
    pub years: f64,
    /// Temperature coefficient of power, 1/K.
    pub temperature_coefficient: f64,
    /// Operating less rating temperature, K.
    pub temperature_offset_k: f64,
}

/// `sl_battery`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlBattery {
    /// Usable capacity, J.
    pub capacity_j: f64,
    /// Fraction of the surplus stored.
    pub charge_efficiency: f64,
    /// Fraction of the drawn energy that reaches the load.
    pub discharge_efficiency: f64,
}

/// `sl_power_input`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPowerInput {
    /// Orbit radius, m.
    pub orbit_radius_m: f64,
    /// Body radius, m.
    pub body_radius_m: f64,
    /// Sun distance, m.
    pub sun_distance_m: f64,
    /// β angle, rad.
    pub beta_rad: f64,
    /// Period, s.
    pub period_s: f64,
    /// An `sl_shadow`.
    pub shadow: i32,
    /// The panel.
    pub panel: SlPanel,
    /// The array.
    pub array: SlSolarArray,
    /// Constant load, W.
    pub load_w: f64,
    /// The battery.
    pub battery: SlBattery,
}

/// `sl_power_figures`: one revolution's power figures, each an enclosure.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPowerFigures {
    /// Shadow half-angle, rad.
    pub eclipse_half_angle_rad: SlEnclosure,
    /// Time in shadow per revolution, s.
    pub eclipse_duration_s: SlEnclosure,
    /// Orbit-average incidence cosine.
    pub mean_cosine: SlEnclosure,
    /// Mean array power, W.
    pub mean_array_power_w: SlEnclosure,
    /// Array energy per revolution, J.
    pub array_energy_j: SlEnclosure,
    /// Battery net gain per revolution, J.
    pub margin_j: SlEnclosure,
    /// Depth of discharge.
    pub depth_of_discharge: SlEnclosure,
}

/// `sl_radiator`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlRadiator {
    /// Front face normal in RSW.
    pub normal: SlVec3,
    /// 1 or 2 faces.
    pub faces: u32,
    /// Infrared emittance.
    pub emittance: f64,
    /// Solar absorptance.
    pub absorptance: f64,
    /// Fraction of the sunlight drawn off as electricity.
    pub drawn_off: f64,
}

/// `sl_thermal_exposure`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlThermalExposure {
    /// Orbit radius, m.
    pub orbit_radius_m: f64,
    /// Earth radius, m.
    pub body_radius_m: f64,
    /// Sun distance, m.
    pub sun_distance_m: f64,
    /// β angle, rad.
    pub beta_rad: f64,
    /// An `sl_shadow`.
    pub shadow: i32,
    /// Earth albedo.
    pub albedo: f64,
    /// Earth infrared exitance, W/m².
    pub earth_infrared_w_m2: f64,
    /// The plate.
    pub radiator: SlRadiator,
}

/// `sl_thermal_node`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlThermalNode {
    /// Plate area, m².
    pub area_m2: f64,
    /// Heat capacity, J/K.
    pub capacity_j_k: f64,
    /// Internal heat, W.
    pub internal_heat_w: f64,
    /// Period, s.
    pub period_s: f64,
}

/// `sl_radiator_sizing`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlRadiatorSizing {
    /// Area at which the orbit-average equilibrium is the required temperature, m².
    pub orbit_average_m2: SlEnclosure,
    /// Whether `sufficient_m2` holds an area.
    pub has_sufficient: bool,
    /// An area that holds the temperature at every instant, m²; 0 when there is none.
    pub sufficient_m2: f64,
}

/// `sl_thermal_figures`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlThermalFigures {
    /// Orbit-mean absorbed flux, W/m².
    pub mean_absorbed_flux_w_m2: SlEnclosure,
    /// Orbit-average equilibrium, K.
    pub equilibrium_k: SlEnclosure,
    /// Time constant, s.
    pub time_constant_s: SlEnclosure,
    /// Least periodic temperature, K.
    pub minimum_k: SlEnclosure,
    /// Greatest periodic temperature, K.
    pub maximum_k: SlEnclosure,
    /// Shooting iterations.
    pub iterations: u32,
}

/// `sl_hohmann_transfer`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlHohmannTransfer {
    /// Burn at the starting radius, m/s.
    pub first_mps: f64,
    /// Burn at the final radius, m/s.
    pub second_mps: f64,
    /// Transfer time, s.
    pub time_s: f64,
}

/// `sl_j2_field`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlJ2Field {
    /// Gravitational parameter, m³/s².
    pub mu: f64,
    /// Equatorial radius, m.
    pub radius_m: f64,
    /// `J₂`.
    pub j2: f64,
}

/// `sl_plane_spread`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPlaneSpread {
    /// Drift orbit semi-major axis, m.
    pub drift_axis_m: f64,
    /// Hohmann pair there and back, m/s.
    pub delta_v_mps: f64,
    /// Time on the drift orbit, s.
    pub time_s: f64,
}

/// `sl_phasing_orbit`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPhasingOrbit {
    /// Phasing orbit semi-major axis, m.
    pub semi_major_axis_m: f64,
    /// Its apsis opposite the burn, m.
    pub other_apsis_m: f64,
    /// Both burns, m/s.
    pub delta_v_mps: f64,
    /// Time on the phasing orbit, s.
    pub time_s: f64,
}

/// `sl_delta_v_item`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlDeltaVItem {
    /// An `sl_delta_v_kind`.
    pub kind: i32,
    /// m/s for an impulse, m/s per Julian year for a rate.
    pub value: f64,
    /// Seconds a rate is spent over; ignored for an impulse.
    pub seconds: f64,
    /// Relative margin.
    pub margin: f64,
}

/// `sl_king_hele`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlKingHele {
    /// `⟨da/dt⟩`, m/s.
    pub semi_major_axis_rate: f64,
    /// `⟨de/dt⟩`, 1/s.
    pub eccentricity_rate: f64,
    /// Relative truncation bound on the first.
    pub semi_major_axis_bound: f64,
    /// Relative truncation bound on the second.
    pub eccentricity_bound: f64,
}

/// `sl_lifetime_rule_limit`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlLifetimeRuleLimit {
    /// An `sl_rule_status`.
    pub status: i32,
    /// Whether the text sets a number.
    pub has_limit: bool,
    /// The limit in years; 0 when there is none.
    pub limit_years: u32,
}

/// `sl_flux_segment`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlFluxSegment {
    /// Flux, objects per m² per s.
    pub flux: f64,
    /// Time at this flux, s.
    pub duration_s: f64,
}

/// `sl_apsides`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlApsides {
    /// Perigee radius, m.
    pub perigee_m: f64,
    /// Apogee radius, m.
    pub apogee_m: f64,
}

/// `sl_pc_radii`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPcRadii {
    /// Every miss at or below it reaches the threshold, m.
    pub inner_m: f64,
    /// No miss above it reaches the threshold, m.
    pub outer_m: f64,
}

/// `sl_ground_sample`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlGroundSample {
    /// Across the track, m.
    pub cross_track_m: f64,
    /// Along the track, m.
    pub along_track_m: f64,
    /// Slant range, m.
    pub slant_range_m: f64,
    /// Incidence, rad.
    pub incidence_rad: f64,
}

/// `sl_swath_edges`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlSwathEdges {
    /// Signed ground arc to the edge at `η₀ − α`, m.
    pub lower_edge_m: f64,
    /// Signed ground arc to the edge at `η₀ + α`, m.
    pub upper_edge_m: f64,
    /// Their difference, m.
    pub width_m: f64,
}

/// `sl_mtf_chain`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlMtfChain {
    /// Diffraction cutoff, cycles/m.
    pub cutoff: f64,
    /// Detector footprint, m.
    pub detector_width_m: f64,
    /// Linear smear, m.
    pub smear_length_m: f64,
    /// Jitter standard deviation, m.
    pub jitter_sigma_m: f64,
}

/// `sl_radiometry`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlRadiometry {
    /// Band radiance, W m⁻² sr⁻¹.
    pub radiance: f64,
    /// Effective wavelength, m.
    pub wavelength_m: f64,
    /// Focal ratio.
    pub f_number: f64,
    /// Pixel side, m.
    pub pixel_pitch_m: f64,
    /// Optics transmission.
    pub transmission: f64,
    /// Quantum efficiency.
    pub quantum_efficiency: f64,
    /// Integration time, s.
    pub integration_time_s: f64,
}

/// `sl_detector_noise`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlDetectorNoise {
    /// Dark current, e⁻/s.
    pub dark_current: f64,
    /// Read noise, e⁻ rms.
    pub read_noise: f64,
}

/// `sl_pixel_snr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPixelSnr {
    /// Signal electrons.
    pub signal: f64,
    /// Noise electrons rms.
    pub noise: f64,
    /// Their ratio.
    pub snr: f64,
}

/// `sl_sar_radar`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlSarRadar {
    /// Average transmitted power, W.
    pub average_power_w: f64,
    /// One-way gain, linear.
    pub antenna_gain: f64,
    /// Wavelength, m.
    pub wavelength_m: f64,
    /// Chirp bandwidth, Hz.
    pub bandwidth_hz: f64,
    /// System noise temperature, K.
    pub system_temperature_k: f64,
    /// Losses, linear.
    pub losses: f64,
    /// Platform speed, m/s.
    pub platform_speed_mps: f64,
}

/// `sl_sar_snr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlSarSnr {
    /// No noise and a positive signal.
    pub noise_free: bool,
    /// The ratio, linear; 0 when `noise_free`.
    pub ratio: f64,
}

/// `sl_pulse_geometry`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPulseGeometry {
    /// Sphere radius, m.
    pub re_m: f64,
    /// Altitude, m.
    pub altitude_m: f64,
    /// Near look, rad.
    pub near_look_rad: f64,
    /// Far look, rad.
    pub far_look_rad: f64,
    /// Pulse length, s.
    pub pulse_length_s: f64,
    /// Nadir return length, s.
    pub nadir_length_s: f64,
}

/// `sl_prf_band`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlPrfBand {
    /// Whether the band exists; both ends 0 when it does not.
    pub exists: bool,
    /// Lower end, Hz.
    pub lower_hz: f64,
    /// Upper end, Hz.
    pub upper_hz: f64,
}

/// `sl_pulse_verdict`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlPulseVerdict {
    /// An `sl_timing_kind`.
    pub kind: i32,
    /// Pulses in flight, or pulses back; 0 for a transmit in the window.
    pub pulses: u32,
}

// ── Preconditions and refusals ────────────────────────────────────────────────────────────────

/// Every named argument must be finite.
fn finite(who: &str, args: &[(&str, f64)]) -> Result<(), i32> {
    args.iter()
        .try_for_each(|&(name, value)| check_finite(who, name, value))
}

/// A library refusal of well-formed numbers: `SL_ERR_DOMAIN`, with the library's words.
fn domain(who: &str) -> impl Fn(&dyn Display) -> i32 + '_ {
    move |e| fail(SL_ERR_DOMAIN, format!("{who}: {e}"))
}

/// The library's refusal as its status: a computation that broke down is `SL_ERR_COMPUTE`, every
/// other refusal `SL_ERR_DOMAIN`.
fn thermal_refusal(who: &str, e: &ThermalError) -> i32 {
    let status = match e {
        ThermalError::NoConvergence | ThermalError::Integration(_) => SL_ERR_COMPUTE,
        _ => SL_ERR_DOMAIN,
    };
    fail(status, format!("{who}: {e}"))
}

/// As [`thermal_refusal`], for the screening.
fn screening_refusal(who: &str, e: &ScreeningError) -> i32 {
    let status = match e {
        ScreeningError::Integration(_) => SL_ERR_COMPUTE,
        _ => SL_ERR_DOMAIN,
    };
    fail(status, format!("{who}: {e}"))
}

fn exposure_refusal(who: &str, e: &ExposureError) -> i32 {
    fail(SL_ERR_DOMAIN, format!("{who}: {e}"))
}

fn tag_refusal(who: &str, name: &str, tag: impl Display) -> i32 {
    fail(
        SL_ERR_INVALID_ARGUMENT,
        format!("{who}: {name} is {tag}, which is not one of its enumerators"),
    )
}

fn enclosure(e: Enclosure) -> SlEnclosure {
    SlEnclosure {
        lower: e.lower,
        upper: e.upper,
    }
}

fn three(v: SlVec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn shadow_of(who: &str, tag: i32) -> Result<Shadow, i32> {
    match tag {
        SHADOW_CYLINDER => Ok(Shadow::Cylinder),
        SHADOW_CONES => Ok(Shadow::Cones),
        other => Err(tag_refusal(who, "shadow", other)),
    }
}

/// The attitude law, its normal checked finite where the law reads it.
fn attitude_of(who: &str, panel: SlPanel) -> Result<PanelAttitude, i32> {
    let normal = three(panel.normal);
    let fixed = |name| {
        finite(
            who,
            &[(name, normal[0]), (name, normal[1]), (name, normal[2])],
        )
    };
    match panel.law {
        PANEL_ORBIT_FIXED => fixed("normal").map(|()| PanelAttitude::OrbitFixed { normal }),
        PANEL_SINGLE_AXIS_TRACKING => Ok(PanelAttitude::SingleAxisTracking),
        PANEL_TWO_AXIS_TRACKING => Ok(PanelAttitude::TwoAxisTracking),
        PANEL_NADIR_BODY_FIXED => {
            fixed("normal").map(|()| PanelAttitude::NadirBodyFixed { normal })
        }
        PANEL_INERTIALLY_FIXED => {
            fixed("normal").map(|()| PanelAttitude::InertiallyFixed { normal })
        }
        other => Err(tag_refusal(who, "panel.law", other)),
    }
}

fn solar_array_of(who: &str, a: SlSolarArray) -> Result<SolarArray, i32> {
    finite(
        who,
        &[
            ("array.area_m2", a.area_m2),
            ("array.efficiency", a.efficiency),
            ("array.loss_per_year", a.loss_per_year),
            ("array.years", a.years),
            ("array.temperature_coefficient", a.temperature_coefficient),
            ("array.temperature_offset_k", a.temperature_offset_k),
        ],
    )?;
    Ok(SolarArray {
        area: a.area_m2,
        efficiency: a.efficiency,
        loss_per_year: a.loss_per_year,
        years: a.years,
        temperature_coefficient: a.temperature_coefficient,
        temperature_offset: a.temperature_offset_k,
    })
}

fn exposure_of(who: &str, e: SlThermalExposure) -> Result<Exposure, i32> {
    let r = e.radiator;
    finite(
        who,
        &[
            ("orbit_radius_m", e.orbit_radius_m),
            ("body_radius_m", e.body_radius_m),
            ("sun_distance_m", e.sun_distance_m),
            ("beta_rad", e.beta_rad),
            ("albedo", e.albedo),
            ("earth_infrared_w_m2", e.earth_infrared_w_m2),
            ("radiator.normal.x", r.normal.x),
            ("radiator.normal.y", r.normal.y),
            ("radiator.normal.z", r.normal.z),
            ("radiator.emittance", r.emittance),
            ("radiator.absorptance", r.absorptance),
            ("radiator.drawn_off", r.drawn_off),
        ],
    )?;
    let faces = match r.faces {
        1 => Faces::One,
        2 => Faces::Two,
        other => return Err(tag_refusal(who, "radiator.faces", other)),
    };
    Ok(Exposure {
        orbit_radius: e.orbit_radius_m,
        body_radius: e.body_radius_m,
        sun_distance: e.sun_distance_m,
        beta: e.beta_rad,
        shadow: shadow_of(who, e.shadow)?,
        albedo: e.albedo,
        earth_infrared: e.earth_infrared_w_m2,
        radiator: Radiator {
            normal: three(r.normal),
            faces,
            emittance: r.emittance,
            absorptance: r.absorptance,
            drawn_off: r.drawn_off,
        },
    })
}

fn circular_orbit_of(who: &str, o: SlCircularOrbit) -> Result<CircularOrbit, i32> {
    finite(
        who,
        &[
            ("orbit.radius_m", o.radius_m),
            ("orbit.inclination_rad", o.inclination_rad),
            ("orbit.raan_rad", o.raan_rad),
            ("orbit.node_rate_rad_s", o.node_rate_rad_s),
            ("orbit.period_s", o.period_s),
        ],
    )?;
    Ok(CircularOrbit {
        radius: o.radius_m,
        inclination: o.inclination_rad,
        raan: o.raan_rad,
        node_rate: o.node_rate_rad_s,
        period: o.period_s,
    })
}

fn j2_field_of(who: &str, f: SlJ2Field) -> Result<J2Field, i32> {
    finite(
        who,
        &[
            ("field.mu", f.mu),
            ("field.radius_m", f.radius_m),
            ("field.j2", f.j2),
        ],
    )?;
    Ok(J2Field {
        mu: f.mu,
        radius: f.radius_m,
        j2: f.j2,
    })
}

fn radiometry_of(who: &str, r: SlRadiometry) -> Result<Radiometry, i32> {
    finite(
        who,
        &[
            ("radiance", r.radiance),
            ("wavelength_m", r.wavelength_m),
            ("f_number", r.f_number),
            ("pixel_pitch_m", r.pixel_pitch_m),
            ("transmission", r.transmission),
            ("quantum_efficiency", r.quantum_efficiency),
            ("integration_time_s", r.integration_time_s),
        ],
    )?;
    Ok(Radiometry {
        radiance: r.radiance,
        wavelength: r.wavelength_m,
        f_number: r.f_number,
        pixel_pitch: r.pixel_pitch_m,
        transmission: r.transmission,
        quantum_efficiency: r.quantum_efficiency,
        integration_time: r.integration_time_s,
    })
}

fn pulse_timing_of(who: &str, g: SlPulseGeometry) -> Result<PulseTiming, i32> {
    finite(
        who,
        &[
            ("re_m", g.re_m),
            ("altitude_m", g.altitude_m),
            ("near_look_rad", g.near_look_rad),
            ("far_look_rad", g.far_look_rad),
            ("pulse_length_s", g.pulse_length_s),
            ("nadir_length_s", g.nadir_length_s),
        ],
    )?;
    PulseTiming::new(
        g.re_m,
        g.altitude_m,
        g.near_look_rad,
        g.far_look_rad,
        g.pulse_length_s,
        g.nadir_length_s,
    )
    .map_err(|e| domain(who)(&e))
}

fn band_of(band: Option<(f64, f64)>) -> SlPrfBand {
    band.map_or(
        SlPrfBand {
            exists: false,
            lower_hz: 0.0,
            upper_hz: 0.0,
        },
        |(lower_hz, upper_hz)| SlPrfBand {
            exists: true,
            lower_hz,
            upper_hz,
        },
    )
}

/// The Δv budget of `items`, in order, stopping at the first refusal.
fn budget_of(who: &str, items: &[SlDeltaVItem]) -> Result<f64, i32> {
    let mut budget = DeltaVBudget::new();
    for (i, item) in items.iter().enumerate() {
        let name = format!("items[{i}]");
        finite(
            who,
            &[
                (&format!("{name}.value"), item.value),
                (&format!("{name}.seconds"), item.seconds),
                (&format!("{name}.margin"), item.margin),
            ],
        )?;
        let added = match item.kind {
            DELTA_V_IMPULSE => {
                DeltaV::from_metres_per_second(item.value).and_then(|d| budget.add(d, item.margin))
            }
            DELTA_V_RATE => DeltaVRate::from_metres_per_second_per_year(item.value)
                .and_then(|r| budget.add_rate(r, item.seconds, item.margin)),
            other => return Err(tag_refusal(who, &format!("{name}.kind"), other)),
        };
        added.map_err(|e| fail(SL_ERR_DOMAIN, format!("{who}: {name}: {e}")))?;
    }
    Ok(budget.total().metres_per_second())
}

fn rule_at(who: &str, rule: u32) -> Result<&'static Rule, i32> {
    usize::try_from(rule)
        .ok()
        .and_then(|i| RULES.get(i))
        .ok_or_else(|| {
            fail(
                SL_ERR_INVALID_ARGUMENT,
                format!("{who}: rule is {rule}, and there are {} rules", RULES.len()),
            )
        })
}

fn rule_text_of(rule: &Rule, field: i32) -> Option<&'static str> {
    match field {
        RULE_NAME => Some(rule.name),
        RULE_DOCUMENT => Some(rule.document),
        RULE_CLAUSE => Some(rule.clause),
        RULE_DATE => Some(rule.date),
        RULE_COUNTED_FROM => Some(rule.counted_from),
        _ => None,
    }
}

fn verdict_tag(v: ScreeningVerdict) -> i32 {
    match v {
        ScreeningVerdict::Pass => SCREEN_PASS,
        ScreeningVerdict::Fail => SCREEN_FAIL,
        ScreeningVerdict::Undetermined(Undetermined::NoLimit) => SCREEN_NO_LIMIT,
        // `screen` answers only these four; the sweep's two reasons belong to `screen_ensemble`.
        ScreeningVerdict::Undetermined(_) => SCREEN_STRADDLES,
    }
}

/// Read one `T` from a caller's pointer.
///
/// # Safety
/// `p` is null or points at one initialised `T`.
unsafe fn read<T: Copy>(who: &str, name: &str, p: *const T) -> Result<T, i32> {
    if p.is_null() {
        return Err(fail(
            SL_ERR_INVALID_ARGUMENT,
            format!("{who}: {name} is a null pointer"),
        ));
    }
    // SAFETY: checked non-null; the caller states it points at one initialised `T`.
    Ok(unsafe { *p })
}

/// Borrow `n` elements; a null pointer is accepted only for `n == 0`.
///
/// # Safety
/// `p` is null or readable for `n` elements.
unsafe fn read_slice<'a, T>(who: &str, name: &str, p: *const T, n: usize) -> Result<&'a [T], i32> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(fail(
            SL_ERR_INVALID_ARGUMENT,
            format!("{who}: {name} is a null pointer for {n} elements"),
        ));
    }
    // SAFETY: checked non-null; the caller states it is readable for `n` elements.
    Ok(unsafe { core::slice::from_raw_parts(p, n) })
}

/// Run `body` and write its answer through `out`; a null `out` is refused before `body` runs, and a
/// refusal writes nothing.
///
/// # Safety
/// `out` is null or writable for one `T`.
unsafe fn answer<T>(who: &str, out: *mut T, body: impl FnOnce() -> Result<T, i32>) -> i32 {
    if out.is_null() {
        return fail(SL_ERR_INVALID_ARGUMENT, format!("{who}: null out pointer"));
    }
    match body() {
        Ok(value) => {
            // SAFETY: checked non-null; the caller states it is writable for one `T`.
            unsafe { out.write(value) };
            SL_OK
        }
        Err(status) => status,
    }
}

// ── Eclipse (Ф31.G) ───────────────────────────────────────────────────────────────────────────

/// The β angle of a plane for the Sun at `sun`. See the header.
///
/// # Safety
/// `sun` points at one `sl_vec3`; `out_rad` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_beta_angle(
    raan_rad: f64,
    inclination_rad: f64,
    sun: *const SlVec3,
    out_rad: *mut f64,
) -> i32 {
    const WHO: &str = "sl_beta_angle";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_rad, || {
            let s = read(WHO, "sun", sun)?;
            finite(
                WHO,
                &[
                    ("raan_rad", raan_rad),
                    ("inclination_rad", inclination_rad),
                    ("sun.x", s.x),
                    ("sun.y", s.y),
                    ("sun.z", s.z),
                ],
            )?;
            beta_angle(raan_rad, inclination_rad, three(s)).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// `β* = asin(R/r)`. See the header.
///
/// # Safety
/// `out_rad` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_critical_beta(
    orbit_radius_m: f64,
    body_radius_m: f64,
    out_rad: *mut f64,
) -> i32 {
    const WHO: &str = "sl_critical_beta";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_rad, || {
            finite(
                WHO,
                &[
                    ("orbit_radius_m", orbit_radius_m),
                    ("body_radius_m", body_radius_m),
                ],
            )?;
            critical_beta(orbit_radius_m, body_radius_m).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The cylinder's eclipse fraction. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_eclipse_fraction(
    orbit_radius_m: f64,
    body_radius_m: f64,
    beta_rad: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_eclipse_fraction";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("orbit_radius_m", orbit_radius_m),
                    ("body_radius_m", body_radius_m),
                    ("beta_rad", beta_rad),
                ],
            )?;
            eclipse_fraction(orbit_radius_m, body_radius_m, beta_rad).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The eclipse in the umbra and penumbra cones. See the header.
///
/// # Safety
/// `out` is writable for one `sl_eclipse_cones`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_conical_eclipse(
    orbit_radius_m: f64,
    body_radius_m: f64,
    sun_distance_m: f64,
    beta_rad: f64,
    out: *mut SlEclipseCones,
) -> i32 {
    const WHO: &str = "sl_conical_eclipse";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("orbit_radius_m", orbit_radius_m),
                    ("body_radius_m", body_radius_m),
                    ("sun_distance_m", sun_distance_m),
                    ("beta_rad", beta_rad),
                ],
            )?;
            conical_eclipse(orbit_radius_m, body_radius_m, sun_distance_m, beta_rad)
                .map(|c| SlEclipseCones {
                    umbra: c.umbra,
                    penumbra: c.penumbra,
                    mean_shadow: c.mean_shadow,
                    umbra_onset_rad: c.umbra_onset,
                    penumbra_onset_rad: c.penumbra_onset,
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// β of a turning plane at `t_s` past the Sun's epoch. See the header.
///
/// # Safety
/// `orbit` points at one `sl_circular_orbit`; `out_rad` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_beta_at(
    orbit: *const SlCircularOrbit,
    sun_epoch_j2000_s: f64,
    t_s: f64,
    out_rad: *mut f64,
) -> i32 {
    const WHO: &str = "sl_beta_at";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_rad, || {
            let o = circular_orbit_of(WHO, read(WHO, "orbit", orbit)?)?;
            finite(
                WHO,
                &[("sun_epoch_j2000_s", sun_epoch_j2000_s), ("t_s", t_s)],
            )?;
            let sun = AnalyticSun {
                epoch_j2000_seconds: sun_epoch_j2000_s,
            };
            beta_at(&o, sun, t_s).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The eclipse seasons, the full-sun intervals and the longest eclipse. See the header.
///
/// # Safety
/// `orbit` points at one `sl_circular_orbit`; `summary` is writable for one
/// `sl_eclipse_summary`; `out` is null or writable for `cap` windows; `out_len` is writable for one
/// `size_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_eclipse_seasons(
    orbit: *const SlCircularOrbit,
    body_radius_m: f64,
    sun_epoch_j2000_s: f64,
    t0_s: f64,
    t1_s: f64,
    tol_s: f64,
    summary: *mut SlEclipseSummary,
    out: *mut SlWindow,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    const WHO: &str = "sl_eclipse_seasons";
    guard(|| {
        if summary.is_null() || out_len.is_null() {
            return fail(SL_ERR_INVALID_ARGUMENT, format!("{WHO}: null out pointer"));
        }
        let computed = (|| {
            // SAFETY: the caller states `orbit` is null or points at one initialised struct.
            let o = circular_orbit_of(WHO, unsafe { read(WHO, "orbit", orbit) }?)?;
            finite(
                WHO,
                &[
                    ("body_radius_m", body_radius_m),
                    ("sun_epoch_j2000_s", sun_epoch_j2000_s),
                    ("t0_s", t0_s),
                    ("t1_s", t1_s),
                    ("tol_s", tol_s),
                ],
            )?;
            let sun = AnalyticSun {
                epoch_j2000_seconds: sun_epoch_j2000_s,
            };
            eclipse_seasons(&o, body_radius_m, sun, t0_s, t1_s, tol_s).map_err(|e| domain(WHO)(&e))
        })();
        let s = match computed {
            Ok(s) => s,
            Err(status) => return status,
        };
        let windows: Vec<SlWindow> = s
            .seasons
            .iter()
            .chain(&s.full_sun)
            .map(|w| SlWindow {
                rise_s: w.rise,
                set_s: w.set,
            })
            .collect();
        // SAFETY: checked non-null; the length is what a short buffer reports.
        unsafe { *out_len = windows.len() };
        if !out.is_null() && cap < windows.len() {
            return fail(
                SL_ERR_BUFFER_TOO_SMALL,
                format!(
                    "{WHO}: buffer holds {cap} windows, the result needs {}",
                    windows.len()
                ),
            );
        }
        if !out.is_null() {
            // SAFETY: `out` is writable for `cap >= windows.len()` windows.
            unsafe { core::ptr::copy_nonoverlapping(windows.as_ptr(), out, windows.len()) };
        }
        // SAFETY: checked non-null; written last, once the call has succeeded.
        unsafe {
            *summary = SlEclipseSummary {
                seasons: s.seasons.len(),
                full_sun: s.full_sun.len(),
                least_beta_rad: enclosure(s.least_beta),
                longest_eclipse_s: enclosure(s.longest_eclipse),
            };
        }
        SL_OK
    })
}

// ── Power (Ф31.K) ─────────────────────────────────────────────────────────────────────────────

/// The clipped incidence cosine at one instant. See the header.
///
/// # Safety
/// `panel` points at one `sl_panel`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_illuminated_cosine(
    panel: *const SlPanel,
    beta_rad: f64,
    half_angle_rad: f64,
    u_rad: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_illuminated_cosine";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let attitude = attitude_of(WHO, read(WHO, "panel", panel)?)?;
            finite(
                WHO,
                &[
                    ("beta_rad", beta_rad),
                    ("half_angle_rad", half_angle_rad),
                    ("u_rad", u_rad),
                ],
            )?;
            illuminated_cosine(attitude, beta_rad, half_angle_rad, u_rad)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The orbit average of the clipped incidence cosine. See the header.
///
/// # Safety
/// `panel` points at one `sl_panel`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_mean_cosine(
    panel: *const SlPanel,
    beta_rad: f64,
    half_angle_rad: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_mean_cosine";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let attitude = attitude_of(WHO, read(WHO, "panel", panel)?)?;
            finite(
                WHO,
                &[("beta_rad", beta_rad), ("half_angle_rad", half_angle_rad)],
            )?;
            mean_cosine(attitude, beta_rad, half_angle_rad).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The solar irradiance at a distance. See the header.
///
/// # Safety
/// `out_w_m2` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_solar_irradiance(sun_distance_m: f64, out_w_m2: *mut f64) -> i32 {
    const WHO: &str = "sl_solar_irradiance";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_w_m2, || {
            finite(WHO, &[("sun_distance_m", sun_distance_m)])?;
            solar_irradiance(sun_distance_m).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The shadow's half-angle, umbra to penumbra. See the header.
///
/// # Safety
/// `out_rad` is writable for one `sl_enclosure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_eclipse_half_angles(
    orbit_radius_m: f64,
    body_radius_m: f64,
    sun_distance_m: f64,
    beta_rad: f64,
    shadow: i32,
    out_rad: *mut SlEnclosure,
) -> i32 {
    const WHO: &str = "sl_eclipse_half_angles";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_rad, || {
            let shadow = shadow_of(WHO, shadow)?;
            finite(
                WHO,
                &[
                    ("orbit_radius_m", orbit_radius_m),
                    ("body_radius_m", body_radius_m),
                    ("sun_distance_m", sun_distance_m),
                    ("beta_rad", beta_rad),
                ],
            )?;
            eclipse_half_angles(
                orbit_radius_m,
                body_radius_m,
                sun_distance_m,
                beta_rad,
                shadow,
            )
            .map(enclosure)
            .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The array's effective area. See the header.
///
/// # Safety
/// `array` points at one `sl_solar_array`; `out_m2` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_solar_array_effective_area(
    array: *const SlSolarArray,
    out_m2: *mut f64,
) -> i32 {
    const WHO: &str = "sl_solar_array_effective_area";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_m2, || {
            solar_array_of(WHO, read(WHO, "array", array)?)?
                .effective_area()
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// One revolution's power budget. See the header.
///
/// # Safety
/// `input` points at one `sl_power_input`; `out` is writable for one `sl_power_figures`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_power_budget(
    input: *const SlPowerInput,
    out: *mut SlPowerFigures,
) -> i32 {
    const WHO: &str = "sl_power_budget";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let p = read(WHO, "input", input)?;
            finite(
                WHO,
                &[
                    ("orbit_radius_m", p.orbit_radius_m),
                    ("body_radius_m", p.body_radius_m),
                    ("sun_distance_m", p.sun_distance_m),
                    ("beta_rad", p.beta_rad),
                    ("period_s", p.period_s),
                    ("load_w", p.load_w),
                    ("battery.capacity_j", p.battery.capacity_j),
                    ("battery.charge_efficiency", p.battery.charge_efficiency),
                    (
                        "battery.discharge_efficiency",
                        p.battery.discharge_efficiency,
                    ),
                ],
            )?;
            let input = PowerInput {
                orbit_radius: p.orbit_radius_m,
                body_radius: p.body_radius_m,
                sun_distance: p.sun_distance_m,
                beta: p.beta_rad,
                period: p.period_s,
                shadow: shadow_of(WHO, p.shadow)?,
                attitude: attitude_of(WHO, p.panel)?,
                array: solar_array_of(WHO, p.array)?,
                load: p.load_w,
                battery: Battery {
                    capacity: p.battery.capacity_j,
                    charge_efficiency: p.battery.charge_efficiency,
                    discharge_efficiency: p.battery.discharge_efficiency,
                },
            };
            power_budget(&input)
                .map(|b| SlPowerFigures {
                    eclipse_half_angle_rad: enclosure(b.eclipse_half_angle),
                    eclipse_duration_s: enclosure(b.eclipse_duration),
                    mean_cosine: enclosure(b.mean_cosine),
                    mean_array_power_w: enclosure(b.mean_array_power),
                    array_energy_j: enclosure(b.array_energy),
                    margin_j: enclosure(b.margin),
                    depth_of_discharge: enclosure(b.depth_of_discharge),
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

// ── Thermal (Ф34.E) ───────────────────────────────────────────────────────────────────────────

/// The view factor of a flat plate to a sphere. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_plate_view_factor(
    nadir_angle_rad: f64,
    angular_radius_rad: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_plate_view_factor";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("nadir_angle_rad", nadir_angle_rad),
                    ("angular_radius_rad", angular_radius_rad),
                ],
            )?;
            plate_view_factor(nadir_angle_rad, angular_radius_rad)
                .map_err(|e| thermal_refusal(WHO, &e))
        })
    })
}

/// The flux the plate absorbs at one instant. See the header.
///
/// # Safety
/// `exposure` points at one `sl_thermal_exposure`; `out_w_m2` is writable for one `sl_enclosure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_absorbed_flux(
    exposure: *const SlThermalExposure,
    u_rad: f64,
    out_w_m2: *mut SlEnclosure,
) -> i32 {
    const WHO: &str = "sl_absorbed_flux";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_w_m2, || {
            let e = exposure_of(WHO, read(WHO, "exposure", exposure)?)?;
            finite(WHO, &[("u_rad", u_rad)])?;
            absorbed_flux(&e, u_rad)
                .map(enclosure)
                .map_err(|e| thermal_refusal(WHO, &e))
        })
    })
}

/// The orbit mean of the absorbed flux. See the header.
///
/// # Safety
/// `exposure` points at one `sl_thermal_exposure`; `out_w_m2` is writable for one `sl_enclosure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_mean_absorbed_flux(
    exposure: *const SlThermalExposure,
    out_w_m2: *mut SlEnclosure,
) -> i32 {
    const WHO: &str = "sl_mean_absorbed_flux";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_w_m2, || {
            let e = exposure_of(WHO, read(WHO, "exposure", exposure)?)?;
            mean_absorbed_flux(&e)
                .map(enclosure)
                .map_err(|e| thermal_refusal(WHO, &e))
        })
    })
}

/// The radiator area for a required temperature. See the header.
///
/// # Safety
/// `exposure` points at one `sl_thermal_exposure`; `out` is writable for one
/// `sl_radiator_sizing`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_radiator_area(
    exposure: *const SlThermalExposure,
    internal_heat_w: f64,
    required_temperature_k: f64,
    out: *mut SlRadiatorSizing,
) -> i32 {
    const WHO: &str = "sl_radiator_area";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let e = exposure_of(WHO, read(WHO, "exposure", exposure)?)?;
            finite(
                WHO,
                &[
                    ("internal_heat_w", internal_heat_w),
                    ("required_temperature_k", required_temperature_k),
                ],
            )?;
            radiator_area(&e, internal_heat_w, required_temperature_k)
                .map(|a| SlRadiatorSizing {
                    orbit_average_m2: enclosure(a.orbit_average),
                    has_sufficient: a.sufficient.is_some(),
                    sufficient_m2: a.sufficient.unwrap_or(0.0),
                })
                .map_err(|e| thermal_refusal(WHO, &e))
        })
    })
}

/// The area that balances one instant. See the header.
///
/// # Safety
/// `exposure` points at one `sl_thermal_exposure`; `out_m2` is writable for one `sl_enclosure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_radiator_area_at(
    exposure: *const SlThermalExposure,
    internal_heat_w: f64,
    required_temperature_k: f64,
    u_rad: f64,
    out_m2: *mut SlEnclosure,
) -> i32 {
    const WHO: &str = "sl_radiator_area_at";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_m2, || {
            let e = exposure_of(WHO, read(WHO, "exposure", exposure)?)?;
            finite(
                WHO,
                &[
                    ("internal_heat_w", internal_heat_w),
                    ("required_temperature_k", required_temperature_k),
                    ("u_rad", u_rad),
                ],
            )?;
            radiator_area_at(&e, internal_heat_w, required_temperature_k, u_rad)
                .map(enclosure)
                .map_err(|e| thermal_refusal(WHO, &e))
        })
    })
}

/// The node's balance over one revolution. See the header.
///
/// # Safety
/// `exposure` points at one `sl_thermal_exposure` and `node` at one `sl_thermal_node`; `out` is
/// writable for one `sl_thermal_figures`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_thermal_balance(
    exposure: *const SlThermalExposure,
    node: *const SlThermalNode,
    out: *mut SlThermalFigures,
) -> i32 {
    const WHO: &str = "sl_thermal_balance";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let e = exposure_of(WHO, read(WHO, "exposure", exposure)?)?;
            let n = read(WHO, "node", node)?;
            finite(
                WHO,
                &[
                    ("node.area_m2", n.area_m2),
                    ("node.capacity_j_k", n.capacity_j_k),
                    ("node.internal_heat_w", n.internal_heat_w),
                    ("node.period_s", n.period_s),
                ],
            )?;
            let node = Node {
                area: n.area_m2,
                capacity: n.capacity_j_k,
                internal_heat: n.internal_heat_w,
                period: n.period_s,
            };
            thermal_balance(&e, &node)
                .map(|b| SlThermalFigures {
                    mean_absorbed_flux_w_m2: enclosure(b.mean_absorbed_flux),
                    equilibrium_k: enclosure(b.equilibrium),
                    time_constant_s: enclosure(b.time_constant),
                    minimum_k: enclosure(b.minimum),
                    maximum_k: enclosure(b.maximum),
                    iterations: b.iterations,
                })
                .map_err(|e| thermal_refusal(WHO, &e))
        })
    })
}

// ── Δv (Ф31.L) ────────────────────────────────────────────────────────────────────────────────

/// The Hohmann transfer between two circles. See the header.
///
/// # Safety
/// `out` is writable for one `sl_hohmann_transfer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_hohmann(
    r1_m: f64,
    r2_m: f64,
    mu: f64,
    out: *mut SlHohmannTransfer,
) -> i32 {
    const WHO: &str = "sl_hohmann";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(WHO, &[("r1_m", r1_m), ("r2_m", r2_m), ("mu", mu)])?;
            hohmann(r1_m, r2_m, mu)
                .map(|h| SlHohmannTransfer {
                    first_mps: h.first.metres_per_second(),
                    second_mps: h.second.metres_per_second(),
                    time_s: h.time,
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The injection correction of a semi-major axis. See the header.
///
/// # Safety
/// `out_mps` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_semi_major_axis_correction(
    semi_major_axis_m: f64,
    delta_a_m: f64,
    mu: f64,
    out_mps: *mut f64,
) -> i32 {
    const WHO: &str = "sl_semi_major_axis_correction";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_mps, || {
            finite(
                WHO,
                &[
                    ("semi_major_axis_m", semi_major_axis_m),
                    ("delta_a_m", delta_a_m),
                    ("mu", mu),
                ],
            )?;
            semi_major_axis_correction(semi_major_axis_m, delta_a_m, mu)
                .map(DeltaV::metres_per_second)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The plane change at the node. See the header.
///
/// # Safety
/// `out_mps` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_inclination_correction(
    semi_major_axis_m: f64,
    delta_i_rad: f64,
    mu: f64,
    out_mps: *mut f64,
) -> i32 {
    const WHO: &str = "sl_inclination_correction";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_mps, || {
            finite(
                WHO,
                &[
                    ("semi_major_axis_m", semi_major_axis_m),
                    ("delta_i_rad", delta_i_rad),
                    ("mu", mu),
                ],
            )?;
            inclination_correction(semi_major_axis_m, delta_i_rad, mu)
                .map(DeltaV::metres_per_second)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The first-order `J₂` node rate of a circular orbit. See the header.
///
/// # Safety
/// `field` points at one `sl_j2_field`; `out_rad_s` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_circular_node_rate(
    semi_major_axis_m: f64,
    inclination_rad: f64,
    field: *const SlJ2Field,
    out_rad_s: *mut f64,
) -> i32 {
    const WHO: &str = "sl_circular_node_rate";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_rad_s, || {
            let field = j2_field_of(WHO, read(WHO, "field", field)?)?;
            finite(
                WHO,
                &[
                    ("semi_major_axis_m", semi_major_axis_m),
                    ("inclination_rad", inclination_rad),
                ],
            )?;
            circular_node_rate(semi_major_axis_m, inclination_rad, field)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

fn plane_spread_out(p: spacelab_propagation::delta_v::PlaneSpread) -> SlPlaneSpread {
    SlPlaneSpread {
        drift_axis_m: p.drift_axis,
        delta_v_mps: p.delta_v.metres_per_second(),
        time_s: p.time,
    }
}

/// The drift orbit that opens a node difference in a given time. See the header.
///
/// # Safety
/// `field` points at one `sl_j2_field`; `out` is writable for one `sl_plane_spread`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_plane_spread_by_time(
    initial_axis_m: f64,
    inclination_rad: f64,
    delta_raan_rad: f64,
    time_s: f64,
    field: *const SlJ2Field,
    floor_radius_m: f64,
    out: *mut SlPlaneSpread,
) -> i32 {
    const WHO: &str = "sl_plane_spread_by_time";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let field = j2_field_of(WHO, read(WHO, "field", field)?)?;
            finite(
                WHO,
                &[
                    ("initial_axis_m", initial_axis_m),
                    ("inclination_rad", inclination_rad),
                    ("delta_raan_rad", delta_raan_rad),
                    ("time_s", time_s),
                    ("floor_radius_m", floor_radius_m),
                ],
            )?;
            plane_spread_by_time(
                initial_axis_m,
                inclination_rad,
                delta_raan_rad,
                time_s,
                field,
                floor_radius_m,
            )
            .map(plane_spread_out)
            .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The time a given drift orbit takes to open a node difference. See the header.
///
/// # Safety
/// `field` points at one `sl_j2_field`; `out` is writable for one `sl_plane_spread`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_plane_spread_by_drift_orbit(
    initial_axis_m: f64,
    inclination_rad: f64,
    delta_raan_rad: f64,
    drift_axis_m: f64,
    field: *const SlJ2Field,
    floor_radius_m: f64,
    out: *mut SlPlaneSpread,
) -> i32 {
    const WHO: &str = "sl_plane_spread_by_drift_orbit";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let field = j2_field_of(WHO, read(WHO, "field", field)?)?;
            finite(
                WHO,
                &[
                    ("initial_axis_m", initial_axis_m),
                    ("inclination_rad", inclination_rad),
                    ("delta_raan_rad", delta_raan_rad),
                    ("drift_axis_m", drift_axis_m),
                    ("floor_radius_m", floor_radius_m),
                ],
            )?;
            plane_spread_by_drift_orbit(
                initial_axis_m,
                inclination_rad,
                delta_raan_rad,
                drift_axis_m,
                field,
                floor_radius_m,
            )
            .map(plane_spread_out)
            .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The phasing orbit for a phase change in whole revolutions. See the header.
///
/// # Safety
/// `out` is writable for one `sl_phasing_orbit`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_phasing(
    axis_m: f64,
    phase_rad: f64,
    revolutions: u32,
    mu: f64,
    floor_radius_m: f64,
    out: *mut SlPhasingOrbit,
) -> i32 {
    const WHO: &str = "sl_phasing";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("axis_m", axis_m),
                    ("phase_rad", phase_rad),
                    ("mu", mu),
                    ("floor_radius_m", floor_radius_m),
                ],
            )?;
            phasing(axis_m, phase_rad, revolutions, mu, floor_radius_m)
                .map(|p| SlPhasingOrbit {
                    semi_major_axis_m: p.semi_major_axis,
                    other_apsis_m: p.other_apsis,
                    delta_v_mps: p.delta_v.metres_per_second(),
                    time_s: p.time,
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The Δv rate that holds an orbit against drag, m/s per Julian year. See the header.
///
/// # Safety
/// `out_mps_per_year` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_drag_makeup(
    semi_major_axis_m: f64,
    density: f64,
    ballistic_coefficient: f64,
    mu: f64,
    out_mps_per_year: *mut f64,
) -> i32 {
    const WHO: &str = "sl_drag_makeup";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_mps_per_year, || {
            finite(
                WHO,
                &[
                    ("semi_major_axis_m", semi_major_axis_m),
                    ("density", density),
                    ("ballistic_coefficient", ballistic_coefficient),
                    ("mu", mu),
                ],
            )?;
            drag_makeup(semi_major_axis_m, density, ballistic_coefficient, mu)
                .map(DeltaVRate::metres_per_second_per_year)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// A collision-avoidance allowance, m/s per Julian year. See the header.
///
/// # Safety
/// `out_mps_per_year` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_avoidance_allowance(
    manoeuvres_per_year: f64,
    per_manoeuvre_mps: f64,
    out_mps_per_year: *mut f64,
) -> i32 {
    const WHO: &str = "sl_avoidance_allowance";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_mps_per_year, || {
            finite(
                WHO,
                &[
                    ("manoeuvres_per_year", manoeuvres_per_year),
                    ("per_manoeuvre_mps", per_manoeuvre_mps),
                ],
            )?;
            DeltaV::from_metres_per_second(per_manoeuvre_mps)
                .and_then(|d| avoidance_allowance(manoeuvres_per_year, d))
                .map(DeltaVRate::metres_per_second_per_year)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The de-orbit burn to a perigee radius. See the header.
///
/// # Safety
/// `out_mps` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_deorbit(
    axis_m: f64,
    perigee_radius_m: f64,
    mu: f64,
    out_mps: *mut f64,
) -> i32 {
    const WHO: &str = "sl_deorbit";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_mps, || {
            finite(
                WHO,
                &[
                    ("axis_m", axis_m),
                    ("perigee_radius_m", perigee_radius_m),
                    ("mu", mu),
                ],
            )?;
            deorbit(axis_m, perigee_radius_m, mu)
                .map(DeltaV::metres_per_second)
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The Δv budget of a list of items, rounded up. See the header.
///
/// # Safety
/// `items` is null with `n == 0`, or readable for `n` items; `out_total_mps` is writable for one
/// double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_delta_v_budget(
    items: *const SlDeltaVItem,
    n: usize,
    out_total_mps: *mut f64,
) -> i32 {
    const WHO: &str = "sl_delta_v_budget";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_total_mps, || {
            budget_of(WHO, read_slice(WHO, "items", items, n)?)
        })
    })
}

/// Edelbaum's low-thrust spiral. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_edelbaum_delta_v(
    v0: f64,
    v1: f64,
    plane_change_rad: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_edelbaum_delta_v";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("v0", v0),
                    ("v1", v1),
                    ("plane_change_rad", plane_change_rad),
                ],
            )?;
            edelbaum_delta_v(v0, v1, plane_change_rad).map_err(|e| domain(WHO)(&e))
        })
    })
}

// ── Lifetime screening (Ф31.J) ────────────────────────────────────────────────────────────────

/// King-Hele's orbit-averaged decay rates. See the header.
///
/// # Safety
/// `out` is writable for one `sl_king_hele`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_king_hele_rates(
    semi_major_axis_m: f64,
    eccentricity: f64,
    perigee_density: f64,
    scale_height_m: f64,
    ballistic_coefficient: f64,
    mu: f64,
    out: *mut SlKingHele,
) -> i32 {
    const WHO: &str = "sl_king_hele_rates";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("semi_major_axis_m", semi_major_axis_m),
                    ("eccentricity", eccentricity),
                    ("perigee_density", perigee_density),
                    ("scale_height_m", scale_height_m),
                    ("ballistic_coefficient", ballistic_coefficient),
                    ("mu", mu),
                ],
            )?;
            king_hele_rates(
                semi_major_axis_m,
                eccentricity,
                perigee_density,
                scale_height_m,
                ballistic_coefficient,
                mu,
            )
            .map(|k| SlKingHele {
                semi_major_axis_rate: k.semi_major_axis,
                eccentricity_rate: k.eccentricity,
                semi_major_axis_bound: k.semi_major_axis_bound,
                eccentricity_bound: k.eccentricity_bound,
            })
            .map_err(|e| screening_refusal(WHO, &e))
        })
    })
}

/// The re-entry under King-Hele's averaged equations. See the header.
///
/// # Safety
/// `atmosphere` points at one `sl_exponential_atmosphere`; `out` is writable for one
/// `sl_lifetime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_semi_analytic_lifetime(
    atmosphere: *const SlExponentialAtmosphere,
    mu: f64,
    body_radius_m: f64,
    reentry_altitude_m: f64,
    semi_major_axis_m: f64,
    eccentricity: f64,
    horizon_s: f64,
    tolerance_s: f64,
    out: *mut SlLifetime,
) -> i32 {
    const WHO: &str = "sl_semi_analytic_lifetime";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let a = read(WHO, "atmosphere", atmosphere)?;
            finite(
                WHO,
                &[
                    ("atmosphere.ballistic_coefficient", a.ballistic_coefficient),
                    ("atmosphere.reference_density", a.reference_density),
                    ("atmosphere.reference_altitude_m", a.reference_altitude_m),
                    ("atmosphere.scale_height_m", a.scale_height_m),
                    ("atmosphere.earth_radius_m", a.earth_radius_m),
                    ("mu", mu),
                    ("body_radius_m", body_radius_m),
                    ("reentry_altitude_m", reentry_altitude_m),
                    ("semi_major_axis_m", semi_major_axis_m),
                    ("eccentricity", eccentricity),
                    ("horizon_s", horizon_s),
                    ("tolerance_s", tolerance_s),
                ],
            )?;
            let model = SemiAnalyticModel {
                ballistic_coefficient: a.ballistic_coefficient,
                mu,
                body_radius: body_radius_m,
                reentry_altitude: reentry_altitude_m,
            };
            let air = ExponentialAtmosphere {
                reference_density: a.reference_density,
                reference_altitude: a.reference_altitude_m,
                scale_height: a.scale_height_m,
                earth_radius: a.earth_radius_m,
            };
            semi_analytic_lifetime(
                &model,
                &air,
                semi_major_axis_m,
                eccentricity,
                horizon_s,
                tolerance_s,
            )
            .map(lifetime_out)
            .map_err(|e| screening_refusal(WHO, &e))
        })
    })
}

/// How many lifetime rules the library holds.
#[unsafe(no_mangle)]
pub extern "C" fn sl_lifetime_rule_count() -> usize {
    RULES.len()
}

/// One rule's status and limit. See the header.
///
/// # Safety
/// `out` is writable for one `sl_lifetime_rule_limit`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_lifetime_rule(rule: u32, out: *mut SlLifetimeRuleLimit) -> i32 {
    const WHO: &str = "sl_lifetime_rule";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let r = rule_at(WHO, rule)?;
            Ok(SlLifetimeRuleLimit {
                status: match r.status {
                    RuleStatus::InForce => RULE_IN_FORCE,
                    RuleStatus::Guideline => RULE_GUIDELINE,
                    RuleStatus::Proposed => RULE_PROPOSED,
                },
                has_limit: r.limit_years.is_some(),
                limit_years: r.limit_years.unwrap_or(0),
            })
        })
    })
}

/// One text of a rule as a C string; 0 for a rule or a field that does not exist. See the header.
///
/// # Safety
/// `buf` is null, or writable for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_lifetime_rule_text(
    rule: u32,
    field: i32,
    buf: *mut c_char,
    cap: usize,
) -> usize {
    let text = usize::try_from(rule)
        .ok()
        .and_then(|i| RULES.get(i))
        .and_then(|r| rule_text_of(r, field));
    text.map_or(0, |t| copy_to_c_buffer(t, buf, cap))
}

/// Judge a lifetime window against a rule by its conservative end. See the header.
///
/// # Safety
/// `out` is writable for one `sl_screening_verdict`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_screen_lifetime(
    rule: u32,
    lower_s: f64,
    upper_s: f64,
    out: *mut i32,
) -> i32 {
    const WHO: &str = "sl_screen_lifetime";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let r = rule_at(WHO, rule)?;
            finite(WHO, &[("lower_s", lower_s)])?;
            // The upper end of a censored window is infinite, and that is a value.
            if upper_s.is_nan() {
                return Err(fail(
                    SL_ERR_INVALID_ARGUMENT,
                    format!("{WHO}: upper_s is NaN"),
                ));
            }
            LifetimeInterval::new(lower_s, upper_s)
                .map(|w| verdict_tag(screen(r, &w)))
                .map_err(|e| screening_refusal(WHO, &e))
        })
    })
}

/// Ф23.F's conformal window. See the header.
///
/// # Safety
/// `out_s` is writable for one `sl_enclosure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_conformal_lifetime_window(
    point_s: f64,
    radius: f64,
    out_s: *mut SlEnclosure,
) -> i32 {
    const WHO: &str = "sl_conformal_lifetime_window";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_s, || {
            finite(WHO, &[("point_s", point_s), ("radius", radius)])?;
            LifetimeInterval::conformal(point_s, radius)
                .map(|w| SlEnclosure {
                    lower: w.lower(),
                    upper: w.upper(),
                })
                .map_err(|e| screening_refusal(WHO, &e))
        })
    })
}

/// The window of a lifetime known only to exceed a horizon. See the header.
///
/// # Safety
/// `out_s` is writable for one `sl_enclosure`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_censored_lifetime_window(
    horizon_s: f64,
    radius: f64,
    out_s: *mut SlEnclosure,
) -> i32 {
    const WHO: &str = "sl_censored_lifetime_window";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_s, || {
            finite(WHO, &[("horizon_s", horizon_s), ("radius", radius)])?;
            LifetimeInterval::censored(horizon_s, radius)
                .map(|w| SlEnclosure {
                    lower: w.lower(),
                    upper: w.upper(),
                })
                .map_err(|e| screening_refusal(WHO, &e))
        })
    })
}

/// The percentile ESSB-ST-U-007 6.2 g asks of a sweep. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_assessment_percentile(
    eccentricity_at_end_of_life: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_assessment_percentile";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[("eccentricity_at_end_of_life", eccentricity_at_end_of_life)],
            )?;
            assessment_percentile(eccentricity_at_end_of_life)
                .map_err(|e| screening_refusal(WHO, &e))
        })
    })
}

// ── Collision exposure (Ф31.M) ────────────────────────────────────────────────────────────────

fn segments_of(s: &[SlFluxSegment]) -> Vec<FluxSegment> {
    s.iter()
        .map(|x| FluxSegment {
            flux: x.flux,
            duration: x.duration_s,
        })
        .collect()
}

fn finite_segments(who: &str, s: &[SlFluxSegment], cross_section_m2: f64) -> Result<(), i32> {
    for (i, x) in s.iter().enumerate() {
        finite(
            who,
            &[
                (&format!("segments[{i}].flux"), x.flux),
                (&format!("segments[{i}].duration_s"), x.duration_s),
            ],
        )?;
    }
    finite(who, &[("cross_section_m2", cross_section_m2)])
}

/// The expected number of impacts over a flux table, rounded up. See the header.
///
/// # Safety
/// `segments` is null with `n == 0`, or readable for `n`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_expected_impacts(
    segments: *const SlFluxSegment,
    n: usize,
    cross_section_m2: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_expected_impacts";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let s = read_slice(WHO, "segments", segments, n)?;
            finite_segments(WHO, s, cross_section_m2)?;
            expected_impacts(&segments_of(s), cross_section_m2)
                .map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// `1 − e^{−λ}`, widened upward. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_poisson_probability(exposure: f64, out: *mut f64) -> i32 {
    const WHO: &str = "sl_poisson_probability";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            // An unbounded exposure is a value, probability 1; only NaN is not a number.
            if exposure.is_nan() {
                return Err(fail(
                    SL_ERR_INVALID_ARGUMENT,
                    format!("{WHO}: exposure is NaN"),
                ));
            }
            poisson_probability(exposure).map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// The cumulative collision probability over a flux table. See the header.
///
/// # Safety
/// As `sl_expected_impacts`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_cumulative_collision_probability(
    segments: *const SlFluxSegment,
    n: usize,
    cross_section_m2: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_cumulative_collision_probability";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let s = read_slice(WHO, "segments", segments, n)?;
            finite_segments(WHO, s, cross_section_m2)?;
            cumulative_collision_probability(&segments_of(s), cross_section_m2)
                .map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// The kinetic-gas encounter rate, rounded up. See the header.
///
/// # Safety
/// `out_per_s` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_encounter_rate(
    density_per_m3: f64,
    cross_section_m2: f64,
    relative_speed_mps: f64,
    out_per_s: *mut f64,
) -> i32 {
    const WHO: &str = "sl_encounter_rate";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_per_s, || {
            finite(
                WHO,
                &[
                    ("density_per_m3", density_per_m3),
                    ("cross_section_m2", cross_section_m2),
                    ("relative_speed_mps", relative_speed_mps),
                ],
            )?;
            encounter_rate(density_per_m3, cross_section_m2, relative_speed_mps)
                .map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// `(4/π)·√(μ/r)`. See the header.
///
/// # Safety
/// `out_mps` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_isotropic_mean_relative_speed(
    radius_m: f64,
    mu: f64,
    out_mps: *mut f64,
) -> i32 {
    const WHO: &str = "sl_isotropic_mean_relative_speed";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_mps, || {
            finite(WHO, &[("radius_m", radius_m), ("mu", mu)])?;
            isotropic_mean_relative_speed(radius_m, mu).map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// The volume of a spherical shell. See the header.
///
/// # Safety
/// `out_m3` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_shell_volume(inner_m: f64, outer_m: f64, out_m3: *mut f64) -> i32 {
    const WHO: &str = "sl_shell_volume";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out_m3, || {
            finite(WHO, &[("inner_m", inner_m), ("outer_m", outer_m)])?;
            shell_volume(inner_m, outer_m).map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// The fraction of a period spent in a radial bin. See the header.
///
/// # Safety
/// `orbit` points at one `sl_apsides`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_radial_time_fraction(
    orbit: *const SlApsides,
    lower_m: f64,
    upper_m: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_radial_time_fraction";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let o = read(WHO, "orbit", orbit)?;
            finite(
                WHO,
                &[
                    ("orbit.perigee_m", o.perigee_m),
                    ("orbit.apogee_m", o.apogee_m),
                    ("lower_m", lower_m),
                    ("upper_m", upper_m),
                ],
            )?;
            let apsides = Apsides {
                perigee: o.perigee_m,
                apogee: o.apogee_m,
            };
            radial_time_fraction(apsides, lower_m, upper_m).map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

/// The time-averaged number density of a catalogue in radial bins. See the header.
///
/// # Safety
/// `orbits` is null with `n_orbits == 0` or readable for `n_orbits`; `edges` is null with
/// `n_edges == 0` or readable for `n_edges`; `out_density` is writable for `n_edges − 1` doubles
/// when `n_edges ≥ 2`; `out_held` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_spatial_density(
    orbits: *const SlApsides,
    n_orbits: usize,
    edges: *const f64,
    n_edges: usize,
    out_density: *mut f64,
    out_held: *mut f64,
) -> i32 {
    const WHO: &str = "sl_spatial_density";
    guard(|| {
        if out_held.is_null() || (n_edges >= 2 && out_density.is_null()) {
            return fail(SL_ERR_INVALID_ARGUMENT, format!("{WHO}: null out pointer"));
        }
        let computed = (|| {
            // SAFETY: the caller states each is null with a zero count or readable for its count.
            let (o, e) = unsafe {
                (
                    read_slice(WHO, "orbits", orbits, n_orbits)?,
                    read_slice(WHO, "edges", edges, n_edges)?,
                )
            };
            for (i, x) in o.iter().enumerate() {
                finite(
                    WHO,
                    &[
                        (&format!("orbits[{i}].perigee_m"), x.perigee_m),
                        (&format!("orbits[{i}].apogee_m"), x.apogee_m),
                    ],
                )?;
            }
            for (i, &x) in e.iter().enumerate() {
                finite(WHO, &[(&format!("edges[{i}]"), x)])?;
            }
            let apsides: Vec<Apsides> = o
                .iter()
                .map(|x| Apsides {
                    perigee: x.perigee_m,
                    apogee: x.apogee_m,
                })
                .collect();
            let mut density = vec![0.0; n_edges.saturating_sub(1)];
            let held = spatial_density(&apsides, e, &mut density)
                .map_err(|err| exposure_refusal(WHO, &err))?;
            Ok((density, held))
        })();
        match computed {
            Ok((density, held)) => {
                // SAFETY: written only now that every orbit is answered; the caller states
                // `out_density` is writable for `n_edges − 1 = density.len()` doubles.
                unsafe {
                    if !density.is_empty() {
                        core::ptr::copy_nonoverlapping(
                            density.as_ptr(),
                            out_density,
                            density.len(),
                        );
                    }
                    *out_held = held;
                }
                SL_OK
            }
            Err(status) => status,
        }
    })
}

/// The miss distances that bound the conjunctions reaching a threshold. See the header.
///
/// # Safety
/// `out` is writable for one `sl_pc_radii`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_pc_threshold_radii(
    hard_body_radius_m: f64,
    sigma_m: f64,
    threshold: f64,
    out: *mut SlPcRadii,
) -> i32 {
    const WHO: &str = "sl_pc_threshold_radii";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("hard_body_radius_m", hard_body_radius_m),
                    ("sigma_m", sigma_m),
                    ("threshold", threshold),
                ],
            )?;
            pc_threshold_radii(hard_body_radius_m, sigma_m, threshold)
                .map(|p| SlPcRadii {
                    inner_m: p.inner,
                    outer_m: p.outer,
                })
                .map_err(|e| exposure_refusal(WHO, &e))
        })
    })
}

// ── Sensor design (Ф31.N) ─────────────────────────────────────────────────────────────────────

/// The ground sample distance of a pixel. See the header.
///
/// # Safety
/// `out` is writable for one `sl_ground_sample`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_ground_sample_distance(
    re_m: f64,
    altitude_m: f64,
    look_angle_rad: f64,
    ifov_rad: f64,
    out: *mut SlGroundSample,
) -> i32 {
    const WHO: &str = "sl_ground_sample_distance";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("re_m", re_m),
                    ("altitude_m", altitude_m),
                    ("look_angle_rad", look_angle_rad),
                    ("ifov_rad", ifov_rad),
                ],
            )?;
            ground_sample_distance(re_m, altitude_m, look_angle_rad, ifov_rad)
                .map(|g| SlGroundSample {
                    cross_track_m: g.cross_track,
                    along_track_m: g.along_track,
                    slant_range_m: g.slant_range,
                    incidence_rad: g.incidence,
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// How far the ground point moves when the line of sight changes. See the header.
///
/// # Safety
/// `line_of_sight`, `normal` and `offset` each point at one `sl_vec3`; `out` is writable for one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_ground_displacement(
    line_of_sight: *const SlVec3,
    normal: *const SlVec3,
    slant_range_m: f64,
    offset: *const SlVec3,
    out: *mut SlVec3,
) -> i32 {
    const WHO: &str = "sl_ground_displacement";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let los = read(WHO, "line_of_sight", line_of_sight)?;
            let n = read(WHO, "normal", normal)?;
            let d = read(WHO, "offset", offset)?;
            finite(
                WHO,
                &[
                    ("line_of_sight.x", los.x),
                    ("line_of_sight.y", los.y),
                    ("line_of_sight.z", los.z),
                    ("normal.x", n.x),
                    ("normal.y", n.y),
                    ("normal.z", n.z),
                    ("slant_range_m", slant_range_m),
                    ("offset.x", d.x),
                    ("offset.y", d.y),
                    ("offset.z", d.z),
                ],
            )?;
            let v = |a: SlVec3| Vec3::new(a.x, a.y, a.z);
            ground_displacement(v(los), v(n), slant_range_m, v(d))
                .map(|g| SlVec3 {
                    x: g.x,
                    y: g.y,
                    z: g.z,
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The swath of an optical field of view. See the header.
///
/// # Safety
/// `out` is writable for one `sl_swath_edges`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_optical_swath(
    re_m: f64,
    altitude_m: f64,
    boresight_look_angle_rad: f64,
    half_field_of_view_rad: f64,
    out: *mut SlSwathEdges,
) -> i32 {
    const WHO: &str = "sl_optical_swath";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(
                WHO,
                &[
                    ("re_m", re_m),
                    ("altitude_m", altitude_m),
                    ("boresight_look_angle_rad", boresight_look_angle_rad),
                    ("half_field_of_view_rad", half_field_of_view_rad),
                ],
            )?;
            swath(
                re_m,
                altitude_m,
                boresight_look_angle_rad,
                half_field_of_view_rad,
            )
            .map(|s| SlSwathEdges {
                lower_edge_m: s.lower_edge,
                upper_edge_m: s.upper_edge,
                width_m: s.width,
            })
            .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// A function of two finite doubles that returns one, refused as `SL_ERR_DOMAIN`.
///
/// # Safety
/// `out` is writable for one double.
unsafe fn design_scalar<E: Display>(
    who: &str,
    args: &[(&str, f64)],
    out: *mut f64,
    f: impl FnOnce() -> Result<f64, E>,
) -> i32 {
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(who, out, || {
            finite(who, args)?;
            f().map_err(|e| domain(who)(&e))
        })
    })
}

/// The diffraction cutoff of a clear circular pupil, cycles/m. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_diffraction_cutoff(
    wavelength_m: f64,
    f_number: f64,
    out: *mut f64,
) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_diffraction_cutoff",
            &[("wavelength_m", wavelength_m), ("f_number", f_number)],
            out,
            || diffraction_cutoff(wavelength_m, f_number),
        )
    }
}

/// The diffraction MTF. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_diffraction_mtf(frequency: f64, cutoff: f64, out: *mut f64) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_diffraction_mtf",
            &[("frequency", frequency), ("cutoff", cutoff)],
            out,
            || diffraction_mtf(frequency, cutoff),
        )
    }
}

/// The MTF of a box. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_box_mtf(frequency: f64, width_m: f64, out: *mut f64) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_box_mtf",
            &[("frequency", frequency), ("width_m", width_m)],
            out,
            || box_mtf(frequency, width_m),
        )
    }
}

/// The MTF of random jitter. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_jitter_mtf(frequency: f64, sigma_m: f64, out: *mut f64) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_jitter_mtf",
            &[("frequency", frequency), ("sigma_m", sigma_m)],
            out,
            || jitter_mtf(frequency, sigma_m),
        )
    }
}

/// The system MTF of a chain. See the header.
///
/// # Safety
/// `chain` points at one `sl_mtf_chain`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_system_mtf(
    chain: *const SlMtfChain,
    frequency: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_system_mtf";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let c = read(WHO, "chain", chain)?;
            finite(
                WHO,
                &[
                    ("chain.cutoff", c.cutoff),
                    ("chain.detector_width_m", c.detector_width_m),
                    ("chain.smear_length_m", c.smear_length_m),
                    ("chain.jitter_sigma_m", c.jitter_sigma_m),
                    ("frequency", frequency),
                ],
            )?;
            MtfChain {
                cutoff: c.cutoff,
                detector_width: c.detector_width_m,
                smear_length: c.smear_length_m,
                jitter_sigma: c.jitter_sigma_m,
            }
            .mtf(frequency)
            .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The signal electrons of an axial pixel. See the header.
///
/// # Safety
/// `radiometry` points at one `sl_radiometry`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_signal_electrons(
    radiometry: *const SlRadiometry,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_signal_electrons";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let r = radiometry_of(WHO, read(WHO, "radiometry", radiometry)?)?;
            signal_electrons(&r).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The signal-to-noise ratio of an axial pixel. See the header.
///
/// # Safety
/// `radiometry` and `noise` each point at one struct; `out` is writable for one `sl_pixel_snr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_imaging_snr(
    radiometry: *const SlRadiometry,
    noise: *const SlDetectorNoise,
    out: *mut SlPixelSnr,
) -> i32 {
    const WHO: &str = "sl_imaging_snr";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let r = radiometry_of(WHO, read(WHO, "radiometry", radiometry)?)?;
            let n = read(WHO, "noise", noise)?;
            finite(
                WHO,
                &[
                    ("noise.dark_current", n.dark_current),
                    ("noise.read_noise", n.read_noise),
                ],
            )?;
            let noise = DetectorNoise {
                dark_current: n.dark_current,
                read_noise: n.read_noise,
            };
            imaging_snr(&r, &noise)
                .map(|s| SlPixelSnr {
                    signal: s.signal,
                    noise: s.noise,
                    snr: s.snr,
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// GIQE 5's weighted GSD. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_giqe5_weighted_gsd(gsd: f64, elevation_rad: f64, out: *mut f64) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_giqe5_weighted_gsd",
            &[("gsd", gsd), ("elevation_rad", elevation_rad)],
            out,
            || giqe5_weighted_gsd(gsd, elevation_rad),
        )
    }
}

/// GIQE 5's weighted RER. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_giqe5_weighted_rer(
    cross_scan_rer: f64,
    along_scan_rer: f64,
    out: *mut f64,
) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_giqe5_weighted_rer",
            &[
                ("cross_scan_rer", cross_scan_rer),
                ("along_scan_rer", along_scan_rer),
            ],
            out,
            || giqe5_weighted_rer(cross_scan_rer, along_scan_rer),
        )
    }
}

/// GIQE 5's predicted NIIRS. See the header.
///
/// # Safety
/// `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_giqe5_niirs(
    gsd_m: f64,
    elevation_rad: f64,
    rer: f64,
    snr: f64,
    out: *mut f64,
) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_giqe5_niirs",
            &[
                ("gsd_m", gsd_m),
                ("elevation_rad", elevation_rad),
                ("rer", rer),
                ("snr", snr),
            ],
            out,
            || giqe5_niirs(gsd_m, elevation_rad, rer, snr),
        )
    }
}

/// The slant-range resolution `c/(2B)`. See the header.
///
/// # Safety
/// `out_m` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_slant_range_resolution(bandwidth_hz: f64, out_m: *mut f64) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_slant_range_resolution",
            &[("bandwidth_hz", bandwidth_hz)],
            out_m,
            || slant_range_resolution(bandwidth_hz),
        )
    }
}

/// The ground-range resolution. See the header.
///
/// # Safety
/// `out_m` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_ground_range_resolution(
    re_m: f64,
    altitude_m: f64,
    look_angle_rad: f64,
    bandwidth_hz: f64,
    out_m: *mut f64,
) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_ground_range_resolution",
            &[
                ("re_m", re_m),
                ("altitude_m", altitude_m),
                ("look_angle_rad", look_angle_rad),
                ("bandwidth_hz", bandwidth_hz),
            ],
            out_m,
            || ground_range_resolution(re_m, altitude_m, look_angle_rad, bandwidth_hz),
        )
    }
}

/// The Doppler bandwidth of a beam. See the header.
///
/// # Safety
/// `out_hz` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_doppler_bandwidth(
    platform_speed_mps: f64,
    wavelength_m: f64,
    beamwidth_rad: f64,
    out_hz: *mut f64,
) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_doppler_bandwidth",
            &[
                ("platform_speed_mps", platform_speed_mps),
                ("wavelength_m", wavelength_m),
                ("beamwidth_rad", beamwidth_rad),
            ],
            out_hz,
            || doppler_bandwidth(platform_speed_mps, wavelength_m, beamwidth_rad),
        )
    }
}

/// The stripmap azimuth resolution. See the header.
///
/// # Safety
/// `out_m` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_azimuth_resolution(
    re_m: f64,
    altitude_m: f64,
    look_angle_rad: f64,
    wavelength_m: f64,
    antenna_length_m: f64,
    out_m: *mut f64,
) -> i32 {
    // SAFETY: `out` is as this function's `# Safety` states.
    unsafe {
        design_scalar(
            "sl_azimuth_resolution",
            &[
                ("re_m", re_m),
                ("altitude_m", altitude_m),
                ("look_angle_rad", look_angle_rad),
                ("wavelength_m", wavelength_m),
                ("antenna_length_m", antenna_length_m),
            ],
            out_m,
            || {
                azimuth_resolution(
                    re_m,
                    altitude_m,
                    look_angle_rad,
                    wavelength_m,
                    antenna_length_m,
                )
            },
        )
    }
}

/// The noise-equivalent sigma zero, linear. See the header.
///
/// # Safety
/// `radar` points at one `sl_sar_radar`; `out` is writable for one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_nesz(
    radar: *const SlSarRadar,
    re_m: f64,
    altitude_m: f64,
    look_angle_rad: f64,
    out: *mut f64,
) -> i32 {
    const WHO: &str = "sl_nesz";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let r = read(WHO, "radar", radar)?;
            finite(
                WHO,
                &[
                    ("radar.average_power_w", r.average_power_w),
                    ("radar.antenna_gain", r.antenna_gain),
                    ("radar.wavelength_m", r.wavelength_m),
                    ("radar.bandwidth_hz", r.bandwidth_hz),
                    ("radar.system_temperature_k", r.system_temperature_k),
                    ("radar.losses", r.losses),
                    ("radar.platform_speed_mps", r.platform_speed_mps),
                    ("re_m", re_m),
                    ("altitude_m", altitude_m),
                    ("look_angle_rad", look_angle_rad),
                ],
            )?;
            let radar = SarRadar {
                average_power: r.average_power_w,
                antenna_gain: r.antenna_gain,
                wavelength: r.wavelength_m,
                bandwidth: r.bandwidth_hz,
                system_temperature: r.system_temperature_k,
                losses: r.losses,
                platform_speed: r.platform_speed_mps,
            };
            nesz(&radar, re_m, altitude_m, look_angle_rad).map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The image SNR of a distributed target. See the header.
///
/// # Safety
/// `out` is writable for one `sl_sar_snr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_distributed_target_snr(
    sigma0: f64,
    nesz_linear: f64,
    out: *mut SlSarSnr,
) -> i32 {
    const WHO: &str = "sl_distributed_target_snr";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            finite(WHO, &[("sigma0", sigma0), ("nesz_linear", nesz_linear)])?;
            distributed_target_snr(sigma0, nesz_linear)
                .map(|s| match s {
                    Snr::Finite(ratio) => SlSarSnr {
                        noise_free: false,
                        ratio,
                    },
                    Snr::NoiseFree => SlSarSnr {
                        noise_free: true,
                        ratio: 0.0,
                    },
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}

/// The echo's start, end of reception and nadir echo, seconds. See the header.
///
/// # Safety
/// `geometry` points at one `sl_pulse_geometry`; `out` is writable for three doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_pulse_timing_times(
    geometry: *const SlPulseGeometry,
    out: *mut [f64; 3],
) -> i32 {
    const WHO: &str = "sl_pulse_timing_times";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let (a, b, c) = pulse_timing_of(WHO, read(WHO, "geometry", geometry)?)?.times();
            Ok([a, b, c])
        })
    })
}

/// The PRF band that puts the echo between two pulses. See the header.
///
/// # Safety
/// `geometry` points at one `sl_pulse_geometry`; `out` is writable for one `sl_prf_band`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_pulse_echo_band(
    geometry: *const SlPulseGeometry,
    pulses_in_flight: u32,
    out: *mut SlPrfBand,
) -> i32 {
    const WHO: &str = "sl_pulse_echo_band";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let p = pulse_timing_of(WHO, read(WHO, "geometry", geometry)?)?;
            Ok(band_of(p.echo_band(pulses_in_flight)))
        })
    })
}

/// The PRF band at which an earlier nadir echo meets the echo window. See the header.
///
/// # Safety
/// `geometry` points at one `sl_pulse_geometry`; `out` is writable for one `sl_prf_band`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_pulse_nadir_band(
    geometry: *const SlPulseGeometry,
    pulses_back: u32,
    out: *mut SlPrfBand,
) -> i32 {
    const WHO: &str = "sl_pulse_nadir_band";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let p = pulse_timing_of(WHO, read(WHO, "geometry", geometry)?)?;
            Ok(band_of(p.nadir_band(pulses_back)))
        })
    })
}

/// Where the echo falls at a PRF. See the header.
///
/// # Safety
/// `geometry` points at one `sl_pulse_geometry`; `out` is writable for one `sl_pulse_verdict`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sl_pulse_timing_at(
    geometry: *const SlPulseGeometry,
    prf_hz: f64,
    out: *mut SlPulseVerdict,
) -> i32 {
    const WHO: &str = "sl_pulse_timing_at";
    // SAFETY: the pointers are as this function's `# Safety` states.
    guard(|| unsafe {
        answer(WHO, out, || {
            let p = pulse_timing_of(WHO, read(WHO, "geometry", geometry)?)?;
            finite(WHO, &[("prf_hz", prf_hz)])?;
            p.timing(prf_hz)
                .map(|t| match t {
                    Timing::Clear { pulses_in_flight } => SlPulseVerdict {
                        kind: TIMING_CLEAR,
                        pulses: pulses_in_flight,
                    },
                    Timing::TransmitInWindow => SlPulseVerdict {
                        kind: TIMING_TRANSMIT_IN_WINDOW,
                        pulses: 0,
                    },
                    Timing::NadirInWindow { pulses_back } => SlPulseVerdict {
                        kind: TIMING_NADIR_IN_WINDOW,
                        pulses: pulses_back,
                    },
                })
                .map_err(|e| domain(WHO)(&e))
        })
    })
}
