//! The typed scenario: every section the file can hold, in the file's own units.
//!
//! Each number is stored as the file writes it — kilometres, degrees, seconds, `km³/s²` — and is
//! turned into SI only by the runner. That is what makes the reader and the writer inverse to the
//! bit: a degree read into radians and written back is two roundings, and `parse ∘ write` would
//! then be the identity only to an ulp or two (the `spacelab-ndm` round trip pays exactly that on
//! the OPM's angles). The accessors that return SI live on the runner's side.
//!
//! [`Scenario::validate`] states every domain and cross-section rule once. The reader calls it on
//! what it built and reports a refusal at the line of the offending keyword; the runner calls it on
//! whatever it is handed, so a scenario built in code meets the same rules as one read from a file.
//! The rules are gated, with the reader, in `tests/round_trip.rs`.

use spacelab_constellation::RepeatTrack;
use spacelab_core::UtcDateTime;

/// The version keyword a scenario file opens with.
pub const VERSION_KEYWORD: &str = "SCENARIO_VERS";

/// The format version this crate reads and writes.
pub const FORMAT_VERSION: &str = "1.0";

/// The most satellites a scenario may hold, explicit and generated together.
///
/// A bound rather than a convenience: a Walker section of a few bytes can ask for `2³²` satellites,
/// and the reader would otherwise allocate their names before it could refuse anything. The k-fold
/// coverage output is `O(m² log m)` in the satellites, so ten thousand is also about where it stops
/// being a design-time computation.
pub const MAX_SATELLITES: usize = 10_000;

/// The most ground-track samples a scenario may ask for, over all satellites and all
/// `GROUND_TRACK`, `BETA_ANGLE` and `POWER_BUDGET` outputs together (a β series and a power
/// budget's β scan are sampled at a ground track's instants).
///
/// A bound for the same reason as [`MAX_SATELLITES`]: a step of a microsecond over a day is a few
/// bytes of file and `10¹¹` samples of memory. A million samples is ten thousand satellites at a
/// hundred points each, or one satellite sampled every second for eleven days.
pub const MAX_TRACK_SAMPLES: usize = 1_000_000;

/// A mission-feasibility study: what is flown, what looks at what, and what is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    /// `COMMENT` lines of the header, in order.
    pub comments: Vec<String>,
    /// The study's title, free text on one line.
    pub name: String,
    /// The start of the study, a calendar label read on [`Scenario::time_system`].
    pub epoch: UtcDateTime,
    /// The time scale [`Scenario::epoch`] is a label on.
    pub time_system: TimeSystem,
    /// The length of the study from [`Scenario::epoch`], seconds.
    pub duration_s: f64,
    /// How the orbits move.
    pub force_model: ForceModel,
    /// Where the Earth's orientation comes from.
    pub earth_orientation: EarthOrientation,
    /// Satellites given by their osculating elements.
    pub orbits: Vec<Orbit>,
    /// Constellations given by a Walker generator.
    pub walkers: Vec<WalkerShell>,
    /// Payload sensors. Every satellite carries every sensor in this version of the format.
    pub sensors: Vec<Sensor>,
    /// Ground stations: the points a satellite talks to.
    pub stations: Vec<GroundPoint>,
    /// Ground targets: the points a satellite looks at.
    pub targets: Vec<GroundPoint>,
    /// Areas on the ground.
    pub zones: Vec<Zone>,
    /// The items of a Δv budget, in the order the budget sums them.
    pub delta_v_items: Vec<DeltaVItem>,
    /// What the study is asked to compute, in the order the results report it.
    pub outputs: Vec<Output>,
}

/// The time scale the epoch label is read on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TimeSystem {
    /// Coordinated Universal Time; a `23:59:60` label names a leap second.
    Utc,
    /// International Atomic Time.
    Tai,
    /// Terrestrial Time, `TAI + 32.184 s` exactly.
    Tt,
}

impl TimeSystem {
    /// The CCSDS `TIME_SYSTEM` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Utc => "UTC",
            Self::Tai => "TAI",
            Self::Tt => "TT",
        }
    }
}

/// How the orbits move, and the field constants that motion takes. The constants are the file's:
/// a study states the `GM` it was run with rather than inheriting one from the library.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ForceModel {
    /// Kepler's two-body motion.
    TwoBody {
        /// The gravitational parameter, `km³/s²`.
        gm_km3_s2: f64,
    },
    /// The first-order secular `J2` rates of the node, the perigee and the mean anomaly
    /// (`KeplerianElements::nodal_regression_rate` and its two siblings), with no periodic term:
    /// the elements of the file are read as mean elements.
    J2Secular {
        /// The gravitational parameter, `km³/s²`.
        gm_km3_s2: f64,
        /// The unnormalised second zonal coefficient `J2`, dimensionless.
        j2: f64,
        /// The reference radius `J2` is stated at, km.
        reference_radius_km: f64,
    },
}

impl ForceModel {
    /// The `FORCE_MODEL` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::TwoBody { .. } => "TWO_BODY",
            Self::J2Secular { .. } => "J2_SECULAR",
        }
    }

    /// The gravitational parameter, `km³/s²`.
    #[must_use]
    pub const fn gm_km3_s2(self) -> f64 {
        match self {
            Self::TwoBody { gm_km3_s2 } | Self::J2Secular { gm_km3_s2, .. } => gm_km3_s2,
        }
    }
}

/// Where the Earth's orientation comes from. A declaration, as `spacelab::EopSource` is: computing
/// without Earth-orientation data is something a study says, not something it forgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EarthOrientation {
    /// No data: `UT1 = UTC`, `xp = yp = 0`, `LOD = 0` (`spacelab::EopSource::NoEop`).
    None,
    /// An IERS `finals2000A` series the caller supplies with the run (`crate::Inputs::eop`),
    /// interpolated to each instant (`spacelab::EopSource::Series`). The scenario names the format,
    /// not the file; the results record names the file by its SHA-256.
    IersFinals2000A,
}

impl EarthOrientation {
    /// The `EARTH_ORIENTATION` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::IersFinals2000A => "IERS_FINALS2000A",
        }
    }
}

/// One satellite, by its osculating Keplerian elements in GCRF at the epoch (OPM keywords).
#[derive(Debug, Clone, PartialEq)]
pub struct Orbit {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// The satellite's name.
    pub name: String,
    /// `a`, km.
    pub semi_major_axis_km: f64,
    /// `e`, in `[0, 1)`.
    pub eccentricity: f64,
    /// `i`, degrees, in `[0, 180]`.
    pub inclination_deg: f64,
    /// `Ω`, degrees.
    pub raan_deg: f64,
    /// `ω`, degrees.
    pub arg_of_pericenter_deg: f64,
    /// `ν`, degrees.
    pub true_anomaly_deg: f64,
}

/// The node spread of a Walker pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WalkerPattern {
    /// The planes span 360° of right ascension.
    Delta,
    /// The planes span 180°.
    Star,
}

impl WalkerPattern {
    /// The `PATTERN` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Delta => "DELTA",
            Self::Star => "STAR",
        }
    }
}

/// A Walker constellation `i: T/P/F` of circular orbits (`spacelab_constellation::Walker`).
///
/// Its satellites are named `<name>-<plane>-<slot>`, both counted from 1, plane-major, in the order
/// the generator emits them.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkerShell {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// The constellation's name, the prefix of its satellites' names.
    pub name: String,
    /// Delta or Star.
    pub pattern: WalkerPattern,
    /// `P`, at least 1.
    pub planes: u32,
    /// `S = T / P`, at least 1.
    pub per_plane: u32,
    /// `F`, in `[0, P)`.
    pub phasing: u32,
    /// The orbits' common radius, km.
    pub semi_major_axis_km: f64,
    /// The common inclination, degrees, in `[0, 180]`.
    pub inclination_deg: f64,
}

/// A payload sensor about the geocentric nadir.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensor {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// The sensor's name.
    pub name: String,
    /// Its field of view.
    pub fov: FieldOfView,
    /// The lowest elevation at which a ground point counts as seen, degrees, in `[0, 90)`; absent
    /// means the horizon.
    pub min_elevation_deg: Option<f64>,
}

/// A sensor's field of view about the geocentric nadir.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum FieldOfView {
    /// A circular cone.
    Cone {
        /// The cone's half-angle, degrees, in `(0, 90]`.
        half_angle_deg: f64,
    },
    /// A rectangular pyramid, its sides across and along the track.
    Rectangle {
        /// Half-angle across the track, degrees, in `(0, 90)`.
        cross_track_half_angle_deg: f64,
        /// Half-angle along the track, degrees, in `(0, 90)`.
        along_track_half_angle_deg: f64,
    },
}

impl FieldOfView {
    /// The `FOV` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Cone { .. } => "CONE",
            Self::Rectangle { .. } => "RECTANGLE",
        }
    }
}

/// A point on the WGS-84 ellipsoid with an elevation mask: a station or a target.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundPoint {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// The point's name.
    pub name: String,
    /// Geodetic latitude, degrees, in `[−90, 90]`.
    pub latitude_deg: f64,
    /// Longitude, degrees east.
    pub longitude_deg: f64,
    /// Height above the ellipsoid, km.
    pub height_km: f64,
    /// The mask above the geodetic horizon, degrees, strictly inside `(−90, 90)`.
    pub elevation_mask_deg: f64,
}

/// Which points of a zone must see the satellite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ZoneAccess {
    /// Some point of the zone.
    Any,
    /// Every point of the zone.
    All,
}

impl ZoneAccess {
    /// The `ACCESS` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Any => "ANY",
            Self::All => "ALL",
        }
    }
}

/// A polygon on the WGS-84 ellipsoid with geodesic edges, its interior on the left of each directed
/// edge (`spacelab::zone::Zone`).
#[derive(Debug, Clone, PartialEq)]
pub struct Zone {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// The zone's name.
    pub name: String,
    /// Which of its points must see the satellite.
    pub access: ZoneAccess,
    /// The mask, degrees, in `(−90, 90]`.
    pub elevation_mask_deg: f64,
    /// The vertices, `(latitude, longitude)` in degrees, in order; at least three.
    pub vertices_deg: Vec<(f64, f64)>,
}

/// One requested output, with the `COMMENT` lines of its section.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// What is asked for.
    pub request: Request,
}

/// What an output section asks for.
///
/// The runner computes orbits, access windows, k-fold coverage, zone access, ground tracks, the
/// minimum separation inside each Walker shell, the beta angle, the eclipse statistics, the power
/// budget, the thermal balance, the Δv budget, the optical and SAR design figures, the collision
/// exposure, the lifetime screening, the contact plan and the long-run coverage. An output the
/// format admits and the runner cannot compute for its inputs (a rectangular field of view where a
/// cap footprint is needed) is reported as not yet supported.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Request {
    /// Every satellite's elements at the epoch, in SI, and its period.
    Orbits,
    /// The windows in which each satellite stands above the mask of each station and each target.
    AccessWindows {
        /// The edge tolerance, seconds, positive.
        tolerance_s: f64,
    },
    /// The area of the sphere covered at least `k` times by the satellites' footprints at the epoch,
    /// for every `k`.
    KfoldCoverage {
        /// The sensor whose field of view and minimum elevation make each footprint.
        sensor: String,
    },
    /// The windows in which each satellite is in access to each zone, as the zone's
    /// [`ZoneAccess`] and mask state (`spacelab::access::ZoneConstraint`).
    ZoneAccess {
        /// The edge tolerance, seconds, positive.
        tolerance_s: f64,
    },
    /// Each satellite's geodetic latitude, longitude and height on WGS 84 at `0, step, 2·step, …`
    /// seconds past the epoch, and at the end of the study.
    GroundTrack {
        /// The sampling step, seconds, positive.
        step_s: f64,
    },
    /// Each satellite's long-run coverage statistics over each station and each target
    /// (`spacelab_constellation::long_run_coverage`): the fraction of time covered, the passes per
    /// revolution, the mean pass and the mean gap, over all time or over one repeat cycle.
    LongRunCoverage(LongRunCoverage),
    /// Each satellite's beta angle, the Sun's elevation above its orbit plane
    /// (`spacelab_propagation::eclipse::beta_at`), at the instants of a ground track of the same
    /// step.
    BetaAngle {
        /// The sampling step, seconds, positive.
        step_s: f64,
    },
    /// Each satellite's eclipse at the epoch, in the cylinder and in the two cones of the Earth and
    /// the Sun, and its eclipse seasons over the study (`spacelab_propagation::eclipse`).
    Eclipse {
        /// The season-edge tolerance, seconds, positive.
        tolerance_s: f64,
    },
    /// The minimum distance over all time between two satellites of each Walker shell
    /// (`spacelab_constellation::walker_min_separation`).
    MinimumSeparation,
    /// Each satellite's windows over each station at the lowest rate step that closes, and the data
    /// volume of an adaptive-coding link whose rate rises with elevation
    /// (`spacelab_sensors::comms::data_volume`).
    ContactPlan(ContactPlan),
    /// An object's lifetime over a sweep of start epochs through a cycle, screened against the
    /// disposal rules (`spacelab_propagation::lifetime_screening`): a screening, never a
    /// certificate.
    Lifetime(LifetimeScreening),
    /// Each satellite's power budget over one revolution
    /// (`spacelab_propagation::power::power_budget`) at the epoch and at the worst of a ground
    /// track's instants.
    PowerBudget(PowerBudget),
    /// The Δv budget of the scenario's items ([`Scenario::delta_v_items`],
    /// `spacelab_propagation::delta_v`), each with its margin, and their total.
    DeltaVBudget {
        /// The Δv the budget must fit in, m/s, at least 0; absent asks for no verdict.
        capacity_m_s: Option<f64>,
    },
    /// The cumulative collision probability of a flux table, and each satellite's conjunction and
    /// manoeuvre workload from the catalogue (`spacelab_estimation::exposure`).
    CollisionRisk(CollisionRisk),
    /// Each satellite's one-node thermal balance over one revolution in a hot and a cold case
    /// (`spacelab_propagation::thermal::thermal_balance`).
    ThermalBalance(ThermalBalance),
    /// An optical imager's design figures (`spacelab_sensors::design::optical`): the MTF chain and
    /// the pixel's SNR, and each satellite's ground sample distance and swath.
    OpticalDesign(OpticalDesign),
    /// A SAR's design figures (`spacelab_sensors::design::sar`): the slant-range resolution, and
    /// each satellite's resolutions, NESZ, target SNR and pulse timing.
    SarDesign(SarDesign),
}

impl Request {
    /// The `TYPE` value of the output section.
    #[must_use]
    pub const fn keyword(&self) -> &'static str {
        match self {
            Self::Orbits => "ORBITS",
            Self::AccessWindows { .. } => "ACCESS_WINDOWS",
            Self::KfoldCoverage { .. } => "KFOLD_COVERAGE",
            Self::ZoneAccess { .. } => "ZONE_ACCESS",
            Self::GroundTrack { .. } => "GROUND_TRACK",
            Self::LongRunCoverage(_) => "LONG_RUN_COVERAGE",
            Self::BetaAngle { .. } => "BETA_ANGLE",
            Self::Eclipse { .. } => "ECLIPSE",
            Self::MinimumSeparation => "MINIMUM_SEPARATION",
            Self::ContactPlan(_) => "CONTACT_PLAN",
            Self::Lifetime(_) => "LIFETIME",
            Self::PowerBudget(_) => "POWER_BUDGET",
            Self::DeltaVBudget { .. } => "DELTA_V_BUDGET",
            Self::CollisionRisk(_) => "COLLISION_RISK",
            Self::ThermalBalance(_) => "THERMAL_BALANCE",
            Self::OpticalDesign(_) => "OPTICAL_DESIGN",
            Self::SarDesign(_) => "SAR_DESIGN",
        }
    }

    /// The parameterless request named `text`, or `None`.
    pub(crate) fn bare(text: &str) -> Option<Self> {
        [Self::Orbits, Self::MinimumSeparation]
            .into_iter()
            .find(|r| r.keyword() == text)
    }
}

/// Which shadow an output takes a revolution's eclipse from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Shadow {
    /// The cylinder of the Earth's radius: one sharp edge.
    Cylinder,
    /// The umbra and the penumbra cones of the Earth and the Sun: each figure an enclosure.
    Cones,
}

impl Shadow {
    /// The `SHADOW` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Cylinder => "CYLINDER",
            Self::Cones => "CONES",
        }
    }
}

/// How a power budget's flat panel moves over a revolution
/// (`spacelab_propagation::power::PanelAttitude`). A normal has any non-zero length.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PanelAttitude {
    /// Fixed in RSW: the normal's components along the zenith, the along-track direction and the
    /// orbit normal.
    OrbitFixed {
        /// The normal in RSW.
        normal: [f64; 3],
    },
    /// Turned about the orbit normal to face the Sun's projection on the orbit plane.
    SingleAxis,
    /// Facing the Sun.
    TwoAxis,
    /// Fixed on a nadir-pointing body, in the LVLH body axes: `z` nadir, `y` against the orbit
    /// normal, `x` along track.
    NadirBodyFixed {
        /// The normal in the body axes.
        normal: [f64; 3],
    },
    /// Fixed on an inertially fixed body, given along the Sun's projection on the orbit plane, the
    /// orbit normal crossed with it, and the orbit normal.
    Inertial {
        /// The normal in that frame.
        normal: [f64; 3],
    },
}

impl PanelAttitude {
    /// The `ATTITUDE` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::OrbitFixed { .. } => "ORBIT_FIXED",
            Self::SingleAxis => "SINGLE_AXIS",
            Self::TwoAxis => "TWO_AXIS",
            Self::NadirBodyFixed { .. } => "NADIR_BODY_FIXED",
            Self::Inertial { .. } => "INERTIAL",
        }
    }

    /// The panel's normal, for the laws that fix one.
    #[must_use]
    pub const fn normal(self) -> Option<[f64; 3]> {
        match self {
            Self::OrbitFixed { normal }
            | Self::NadirBodyFixed { normal }
            | Self::Inertial { normal } => Some(normal),
            Self::SingleAxis | Self::TwoAxis => None,
        }
    }
}

/// What a `POWER_BUDGET` output asks for: the panel, the array, the load, the battery and the step
/// of the β scan, in the file's units (`spacelab_propagation::power`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerBudget {
    /// The shadow model.
    pub shadow: Shadow,
    /// The panel's attitude law.
    pub attitude: PanelAttitude,
    /// The cell area, m², positive.
    pub array_area_m2: f64,
    /// The conversion efficiency at the rating temperature, in `(0, 1]`.
    pub efficiency: f64,
    /// The fraction of power lost per year, in `[0, 1)`.
    pub loss_per_year: f64,
    /// The years in orbit, at least 0.
    pub years: f64,
    /// The temperature coefficient of power, per kelvin.
    pub temperature_coefficient_per_k: f64,
    /// The operating temperature less the rating temperature, K.
    pub temperature_offset_k: f64,
    /// The constant load, W, at least 0.
    pub load_w: f64,
    /// The battery's usable capacity, W·h, positive.
    pub capacity_wh: f64,
    /// The fraction of the array's surplus that is stored, in `(0, 1]`.
    pub charge_efficiency: f64,
    /// The fraction of the stored energy drawn that reaches the load, in `(0, 1]`.
    pub discharge_efficiency: f64,
    /// The step of the β scan, seconds, positive.
    pub step_s: f64,
}

impl PowerBudget {
    /// The first keyword, in the table's order, whose value is outside its own domain. A domain that
    /// joins two keywords (`1 + κ ΔT > 0`) is the library's, refused at run time.
    fn breach(&self) -> Option<&'static str> {
        let unit_interval = |x: f64| x > 0.0 && x <= 1.0;
        let checks = [
            (
                self.attitude.normal().is_none_or(is_direction),
                "PANEL_NORMAL",
            ),
            (
                self.array_area_m2.is_finite() && self.array_area_m2 > 0.0,
                "ARRAY_AREA",
            ),
            (unit_interval(self.efficiency), "EFFICIENCY"),
            ((0.0..1.0).contains(&self.loss_per_year), "LOSS_PER_YEAR"),
            (self.years.is_finite() && self.years >= 0.0, "YEARS"),
            (
                self.temperature_coefficient_per_k.is_finite(),
                "TEMPERATURE_COEFFICIENT",
            ),
            (self.temperature_offset_k.is_finite(), "TEMPERATURE_OFFSET"),
            (self.load_w.is_finite() && self.load_w >= 0.0, "LOAD"),
            (
                self.capacity_wh.is_finite() && self.capacity_wh > 0.0,
                "CAPACITY",
            ),
            (unit_interval(self.charge_efficiency), "CHARGE_EFFICIENCY"),
            (
                unit_interval(self.discharge_efficiency),
                "DISCHARGE_EFFICIENCY",
            ),
            (self.step_s.is_finite() && self.step_s > 0.0, "STEP"),
        ];
        checks
            .into_iter()
            .find(|(ok, _)| !ok)
            .map(|(_, keyword)| keyword)
    }
}

/// How many faces of a radiator radiate and absorb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Faces {
    /// The front face only; the back is insulated.
    One,
    /// Both faces, the back's normal the front's reversed, with the same optics.
    Two,
}

impl Faces {
    /// The `FACES` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::One => "ONE",
            Self::Two => "TWO",
        }
    }
}

/// One environment case of a thermal balance, in the file's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalCase {
    /// The Earth's albedo, in `[0, 1]`.
    pub albedo: f64,
    /// The Earth's infrared exitance, W/m², at least 0.
    pub earth_infrared_w_m2: f64,
    /// The β angle, degrees, in `[−90, 90]`.
    pub beta_deg: f64,
    /// The Sun's distance, km, positive.
    pub sun_distance_km: f64,
}

impl ThermalCase {
    /// The first of this case's `keywords` (albedo, infrared, β, Sun's distance) outside its domain.
    fn breach(&self, keywords: [&'static str; 4]) -> Option<&'static str> {
        let checks = [
            ((0.0..=1.0).contains(&self.albedo), keywords[0]),
            (
                self.earth_infrared_w_m2.is_finite() && self.earth_infrared_w_m2 >= 0.0,
                keywords[1],
            ),
            (within(self.beta_deg, -90.0, 90.0), keywords[2]),
            (
                self.sun_distance_km.is_finite() && self.sun_distance_km > 0.0,
                keywords[3],
            ),
        ];
        checks.into_iter().find(|(ok, _)| !ok).map(|(_, k)| k)
    }
}

/// What a `THERMAL_BALANCE` output asks for: the radiator, the node and the two environment cases,
/// in the file's units (`spacelab_propagation::thermal`). The orbit's radius and revolution are
/// each satellite's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalBalance {
    /// The front face's normal in RSW: zenith, along track, orbit normal.
    pub radiator_normal: [f64; 3],
    /// One or two faces.
    pub faces: Faces,
    /// The infrared emittance, also the infrared absorptance, in `(0, 1]`.
    pub emittance: f64,
    /// The solar absorptance, in `[0, 1]`.
    pub absorptance: f64,
    /// The fraction of the sunlight on the front face drawn off as electricity, in `[0, 1]`; the
    /// library holds it at or below the absorptance.
    pub drawn_off: f64,
    /// The radiator's area of one face, m², positive.
    pub radiator_area_m2: f64,
    /// The node's heat capacity, J/K, positive.
    pub heat_capacity_j_k: f64,
    /// The heat dissipated inside, W, at least 0.
    pub internal_heat_w: f64,
    /// The shadow model.
    pub shadow: Shadow,
    /// The hot case.
    pub hot: ThermalCase,
    /// The cold case.
    pub cold: ThermalCase,
}

impl ThermalBalance {
    /// The first keyword, in the table's order, whose value is outside its own domain. A domain that
    /// joins two keywords (the drawn-off fraction at most the absorptance) is the library's,
    /// refused at run time.
    fn breach(&self) -> Option<&'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let checks = [
            (is_direction(self.radiator_normal), "RADIATOR_NORMAL"),
            (self.emittance > 0.0 && self.emittance <= 1.0, "EMITTANCE"),
            ((0.0..=1.0).contains(&self.absorptance), "ABSORPTANCE"),
            ((0.0..=1.0).contains(&self.drawn_off), "DRAWN_OFF"),
            (positive(self.radiator_area_m2), "RADIATOR_AREA"),
            (positive(self.heat_capacity_j_k), "HEAT_CAPACITY"),
            (
                self.internal_heat_w.is_finite() && self.internal_heat_w >= 0.0,
                "INTERNAL_HEAT",
            ),
        ];
        checks
            .into_iter()
            .find(|(ok, _)| !ok)
            .map(|(_, k)| k)
            .or_else(|| {
                self.hot.breach([
                    "HOT_ALBEDO",
                    "HOT_EARTH_INFRARED",
                    "HOT_BETA",
                    "HOT_SUN_DISTANCE",
                ])
            })
            .or_else(|| {
                self.cold.breach([
                    "COLD_ALBEDO",
                    "COLD_EARTH_INFRARED",
                    "COLD_BETA",
                    "COLD_SUN_DISTANCE",
                ])
            })
    }
}

/// What an `OPTICAL_DESIGN` output asks for: the imager's look, optics, detector and scene, in the
/// file's units (`spacelab_sensors::design::optical`). The altitude is each satellite's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpticalDesign {
    /// The boresight's look off nadir in the plane of nadir, degrees, signed, inside `(−90, 90)`.
    pub look_angle_deg: f64,
    /// The field of view's half-angle across the track, degrees, in `(0, 90)`.
    pub half_field_of_view_deg: f64,
    /// The focal length, mm, positive.
    pub focal_length_mm: f64,
    /// The pixel pitch, µm, positive; the pixel's angular size is the pitch over the focal length.
    pub pixel_pitch_um: f64,
    /// The focal ratio, positive.
    pub f_number: f64,
    /// The band's effective wavelength, nm, positive.
    pub wavelength_nm: f64,
    /// The detector's sensitive width, µm, at least 0.
    pub detector_width_um: f64,
    /// The image's linear smear during the integration, µm, at least 0.
    pub smear_length_um: f64,
    /// The line-of-sight jitter's standard deviation in the focal plane, µm, at least 0.
    pub jitter_sigma_um: f64,
    /// The spatial frequency in the focal plane at which the MTF is stated, cycles per mm, at
    /// least 0.
    pub frequency_per_mm: f64,
    /// The scene's band radiance, W m⁻² sr⁻¹, at least 0.
    pub radiance_w_m2_sr: f64,
    /// The optics' transmission, in `(0, 1]`.
    pub transmission: f64,
    /// The detector's quantum efficiency, in `(0, 1]`.
    pub quantum_efficiency: f64,
    /// The integration time, s, positive.
    pub integration_time_s: f64,
    /// The dark current, electrons per second, at least 0.
    pub dark_current_per_s: f64,
    /// The read noise, electrons rms, at least 0.
    pub read_noise: f64,
}

impl OpticalDesign {
    /// The request's numbers, keyword and value in the file's unit, in the order the file writes
    /// them.
    #[must_use]
    pub(crate) const fn parameters(&self) -> [(&'static str, f64); 16] {
        [
            ("LOOK_ANGLE", self.look_angle_deg),
            ("HALF_FIELD_OF_VIEW", self.half_field_of_view_deg),
            ("FOCAL_LENGTH", self.focal_length_mm),
            ("PIXEL_PITCH", self.pixel_pitch_um),
            ("F_NUMBER", self.f_number),
            ("WAVELENGTH", self.wavelength_nm),
            ("DETECTOR_WIDTH", self.detector_width_um),
            ("SMEAR_LENGTH", self.smear_length_um),
            ("JITTER_SIGMA", self.jitter_sigma_um),
            ("FREQUENCY", self.frequency_per_mm),
            ("RADIANCE", self.radiance_w_m2_sr),
            ("TRANSMISSION", self.transmission),
            ("QUANTUM_EFFICIENCY", self.quantum_efficiency),
            ("INTEGRATION_TIME", self.integration_time_s),
            ("DARK_CURRENT", self.dark_current_per_s),
            ("READ_NOISE", self.read_noise),
        ]
    }

    /// The first keyword, in the file's order, whose value is outside its own domain. A domain
    /// that joins two keywords (a swath edge past 90°, a radiance, dark current and read noise all
    /// zero) or a value the unit conversion takes out of range is the library's, refused at run
    /// time.
    fn breach(&self) -> Option<&'static str> {
        first_breach(&self.parameters(), |keyword, x| match keyword {
            "LOOK_ANGLE" => x.is_finite() && x.abs() < 90.0,
            "HALF_FIELD_OF_VIEW" => x > 0.0 && x < 90.0,
            "TRANSMISSION" | "QUANTUM_EFFICIENCY" => x > 0.0 && x <= 1.0,
            "DETECTOR_WIDTH" | "SMEAR_LENGTH" | "JITTER_SIGMA" | "FREQUENCY" | "RADIANCE"
            | "DARK_CURRENT" | "READ_NOISE" => x.is_finite() && x >= 0.0,
            _ => x.is_finite() && x > 0.0,
        })
    }
}

/// What a `SAR_DESIGN` output asks for: the radar, its look and its swath, in the file's units
/// (`spacelab_sensors::design::sar`). The altitude and the platform's speed are each satellite's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarDesign {
    /// The look off nadir of the cell the resolutions and the NESZ are stated at, degrees, signed,
    /// not 0 and inside `(−90, 90)`.
    pub look_angle_deg: f64,
    /// The wavelength, m, positive.
    pub wavelength_m: f64,
    /// The chirp (and receiver) bandwidth, Hz, positive.
    pub bandwidth_hz: f64,
    /// The antenna's length along the track, m, positive; the beam is the wavelength over it.
    pub antenna_length_m: f64,
    /// The average transmitted power, W, positive.
    pub average_power_w: f64,
    /// The one-way antenna gain towards the cell, linear, positive.
    pub antenna_gain: f64,
    /// The system noise temperature, K, at least 0.
    pub system_temperature_k: f64,
    /// The product of all losses, linear, at least 1.
    pub losses: f64,
    /// The distributed target's backscatter `σ⁰`, linear, at least 0.
    pub sigma0: f64,
    /// The swath's near look off nadir, degrees, in `[0, 90)`.
    pub near_look_angle_deg: f64,
    /// The swath's far look off nadir, degrees, in `(0, 90)`; the library holds it above the near.
    pub far_look_angle_deg: f64,
    /// The pulse's length, s, positive.
    pub pulse_length_s: f64,
    /// How long the nadir return lasts from its leading edge, s, at least 0.
    pub nadir_length_s: f64,
    /// The pulse repetition frequency, Hz, positive.
    pub prf_hz: f64,
}

impl SarDesign {
    /// The request's numbers, keyword and value in the file's unit, in the order the file writes
    /// them.
    #[must_use]
    pub(crate) const fn parameters(&self) -> [(&'static str, f64); 14] {
        [
            ("LOOK_ANGLE", self.look_angle_deg),
            ("WAVELENGTH", self.wavelength_m),
            ("BANDWIDTH", self.bandwidth_hz),
            ("ANTENNA_LENGTH", self.antenna_length_m),
            ("AVERAGE_POWER", self.average_power_w),
            ("ANTENNA_GAIN", self.antenna_gain),
            ("SYSTEM_TEMPERATURE", self.system_temperature_k),
            ("LOSSES", self.losses),
            ("SIGMA0", self.sigma0),
            ("NEAR_LOOK_ANGLE", self.near_look_angle_deg),
            ("FAR_LOOK_ANGLE", self.far_look_angle_deg),
            ("PULSE_LENGTH", self.pulse_length_s),
            ("NADIR_LENGTH", self.nadir_length_s),
            ("PRF", self.prf_hz),
        ]
    }

    /// The first keyword, in the file's order, whose value is outside its own domain. A domain
    /// that joins two keywords (the near look below the far, a beam no wider than π, a target and
    /// a noise not both zero) is the library's, refused at run time.
    fn breach(&self) -> Option<&'static str> {
        first_breach(&self.parameters(), |keyword, x| match keyword {
            "LOOK_ANGLE" => x.is_finite() && x != 0.0 && x.abs() < 90.0,
            "NEAR_LOOK_ANGLE" => (0.0..90.0).contains(&x),
            "FAR_LOOK_ANGLE" => x > 0.0 && x < 90.0,
            "LOSSES" => x.is_finite() && x >= 1.0,
            "SYSTEM_TEMPERATURE" | "SIGMA0" | "NADIR_LENGTH" => x.is_finite() && x >= 0.0,
            _ => x.is_finite() && x > 0.0,
        })
    }
}

/// What a `COLLISION_RISK` output asks for, in the file's units (`spacelab_estimation::exposure`):
/// a flux table and the cross-section it falls on, the probability the exposure is held below, and
/// each satellite's shell, hard body and position error for its workload from the catalogue.
#[derive(Debug, Clone, PartialEq)]
pub struct CollisionRisk {
    /// How long each segment of the flux table lasts, s, positive.
    pub segment_duration_s: f64,
    /// Each segment's flux through a cross-section, per m² per s, at least 0; one or more, in the
    /// file's order.
    pub fluxes_per_m2_s: Vec<f64>,
    /// The cross-section the flux falls on, m², positive.
    pub cross_section_m2: f64,
    /// The probability the cumulative collision probability is compared with, in `(0, 1)`.
    pub probability_limit: f64,
    /// The half-width of the shell about each satellite's radius, km, positive.
    pub shell_half_width_km: f64,
    /// The combined hard-body radius, m, positive.
    pub hard_body_radius_m: f64,
    /// The position error's standard deviation in the encounter plane, m, positive.
    pub position_sigma_m: f64,
    /// The conjunction probability that calls for a manoeuvre, in `(0, 1)`.
    pub pc_threshold: f64,
}

impl CollisionRisk {
    /// The first keyword, in the file's order, whose value is outside its own domain: a flux at
    /// least 0 and at least one of them, the two probabilities in `(0, 1)`, every other number
    /// positive. A domain that joins two keywords (a shell wider than the orbit's radius, a hard
    /// body so small against the error that `R²/2σ²` underflows) is the library's, refused at run
    /// time. With the keyword, which of its lines: the first flux out of its domain.
    fn breach(&self) -> Option<(&'static str, usize)> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let probability = |x: f64| x > 0.0 && x < 1.0;
        let bad_flux = self
            .fluxes_per_m2_s
            .iter()
            .position(|&f| !(f.is_finite() && f >= 0.0));
        [
            (
                positive(self.segment_duration_s),
                "FLUX_SEGMENT_DURATION",
                0,
            ),
            (
                !self.fluxes_per_m2_s.is_empty() && bad_flux.is_none(),
                "FLUX",
                bad_flux.unwrap_or(0),
            ),
            (positive(self.cross_section_m2), "CROSS_SECTION", 0),
            (probability(self.probability_limit), "PROBABILITY_LIMIT", 0),
            (positive(self.shell_half_width_km), "SHELL_HALF_WIDTH", 0),
            (positive(self.hard_body_radius_m), "HARD_BODY_RADIUS", 0),
            (positive(self.position_sigma_m), "POSITION_SIGMA", 0),
            (probability(self.pc_threshold), "PC_THRESHOLD", 0),
        ]
        .into_iter()
        .find(|(ok, _, _)| !ok)
        .map(|(_, keyword, occurrence)| (keyword, occurrence))
    }
}

/// One `RATE` line of a `CONTACT_PLAN`: a waveform's rate and the `C/N₀` it needs to close.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactRate {
    /// The information rate, bit/s, positive.
    pub rate_bps: f64,
    /// The `C/N₀` the waveform needs, dBHz, finite.
    pub required_cn0_dbhz: f64,
}

/// What a `CONTACT_PLAN` output asks for, in the file's units: a one-way link budget
/// (`spacelab_sensors::CommsBudget`) whose reference altitude is each satellite's and whose floor is
/// each station's mask, the edge tolerance of the scans, and the rate table of an adaptive-coding
/// link.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactPlan {
    /// The edge tolerance, seconds, positive.
    pub tolerance_s: f64,
    /// The satellite's effective isotropic radiated power, dBW, finite.
    pub eirp_dbw: f64,
    /// The station's figure of merit `G/T`, dB/K, finite.
    pub g_over_t_db_k: f64,
    /// The carrier frequency, Hz, positive.
    pub frequency_hz: f64,
    /// The atmospheric loss at zenith, dB, at least 0: the user's figure (no loss model is run),
    /// taken along the slant path as this over `sin ε`.
    pub zenith_loss_db: f64,
    /// One step per `RATE` line, `RATE = <bit/s> <dBHz>`, in the file's order: one or more, both
    /// columns strictly increasing.
    pub rates: Vec<ContactRate>,
}

impl ContactPlan {
    /// The first keyword, in the file's order, whose value is outside its own domain: the
    /// tolerance and the frequency positive, the EIRP and `G/T` finite, the zenith loss at least 0
    /// (where the margin is monotone in elevation), at least one `RATE`, each rate positive and
    /// each `C/N₀` finite, both above the line before. With the keyword, which of its lines: the
    /// first `RATE` out of its domain or not above the one before it. A domain that joins a
    /// satellite and the request (an orbit at or below the reference sphere) is refused at run
    /// time.
    fn breach(&self) -> Option<(&'static str, usize)> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let bad_rate = self.rates.iter().enumerate().position(|(j, r)| {
            let own = positive(r.rate_bps) && r.required_cn0_dbhz.is_finite();
            let above = j == 0 || {
                let before = self.rates[j - 1];
                r.rate_bps > before.rate_bps && r.required_cn0_dbhz > before.required_cn0_dbhz
            };
            !(own && above)
        });
        [
            (positive(self.tolerance_s), "TOLERANCE", 0),
            (self.eirp_dbw.is_finite(), "EIRP", 0),
            (self.g_over_t_db_k.is_finite(), "G_OVER_T", 0),
            (positive(self.frequency_hz), "FREQUENCY", 0),
            (
                self.zenith_loss_db.is_finite() && self.zenith_loss_db >= 0.0,
                "ZENITH_ATMOSPHERIC_LOSS",
                0,
            ),
            (
                !self.rates.is_empty() && bad_rate.is_none(),
                "RATE",
                bad_rate.unwrap_or(0),
            ),
        ]
        .into_iter()
        .find(|(ok, _, _)| !ok)
        .map(|(_, keyword, occurrence)| (keyword, occurrence))
    }
}

/// A repeat track's cycle: `Np` revolutions of the argument of latitude in `Nd` days of the node,
/// `REPEAT = <Np> <Nd>` (`spacelab_constellation::RepeatTrack`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepeatCycle {
    /// `Np`, at least 1.
    pub revolutions: u32,
    /// `Nd`, at least 1 and coprime with `Np`.
    pub days: u32,
}

/// What a `LONG_RUN_COVERAGE` output asks for: the sensor whose cone, if any, narrows each
/// ground point's footprint, and the repeat cycle, if any, the orbits are taken to close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LongRunCoverage {
    /// The sensor whose cone and minimum elevation narrow the footprint of each ground point's
    /// mask; absent, the mask alone makes it.
    pub sensor: Option<String>,
    /// The cycle every satellite is taken to repeat; absent, the rates are declared
    /// incommensurate and the statistics are long-run limits.
    pub repeat: Option<RepeatCycle>,
}

/// The atmosphere a `LIFETIME` output decays through.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LifetimeAtmosphere {
    /// NRLMSISE-00 on the run's measured space-weather history.
    Nrlmsise00,
    /// SDTM-1 inside its decay envelope and NRLMSISE-00 outside it, on the run's measured
    /// space-weather history.
    Sdtm1,
    /// A non-rotating exponential atmosphere whose level follows a sine cycle of period `CYCLE`:
    /// `ρ₀ (1 + A sin(2π(t₀ + t)/P)) exp(−(r − R − h₀)/H)`, `t₀` the start's offset from
    /// `FIRST_START`, `R` WGS 84's equatorial radius. A test atmosphere: it reads no data file.
    ExponentialCycle {
        /// `ρ₀`, the density at the reference altitude at the cycle's mean level, kg/m³, positive.
        reference_density_kg_m3: f64,
        /// `h₀`, the reference altitude above `R`, km, finite.
        reference_altitude_km: f64,
        /// `H`, the scale height, km, positive.
        scale_height_km: f64,
        /// `A`, the cycle's relative amplitude, in `[0, 1)`.
        cycle_amplitude: f64,
    },
}

impl LifetimeAtmosphere {
    /// The `ATMOSPHERE` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Nrlmsise00 => "NRLMSISE00",
            Self::Sdtm1 => "SDTM1",
            Self::ExponentialCycle { .. } => "EXPONENTIAL_CYCLE",
        }
    }

    /// Whether the atmosphere reads the run's space-weather history.
    #[must_use]
    pub const fn reads_space_weather(self) -> bool {
        matches!(self, Self::Nrlmsise00 | Self::Sdtm1)
    }
}

/// What a `LIFETIME` output under `NRLMSISE00` or `SDTM1` puts in place of the measured history
/// (`FORECAST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LifetimeForecast {
    /// `ANALOG_CYCLES`: every start is forecast from the history's last observed day by one member
    /// per earlier solar cycle the history names, aligned on the cycle minima and its flux scaled
    /// to meet the present one (`spacelab_propagation::lifetime_drivers::Scenario::Analog`), with
    /// the indices of that day held as the baseline (`Scenario::Persistence`).
    AnalogCycles,
}

impl LifetimeForecast {
    /// The `FORECAST` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::AnalogCycles => "ANALOG_CYCLES",
        }
    }
}

/// A lifetime rule a `LIFETIME` output screens against
/// (`spacelab_propagation::lifetime_screening::RULES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LifetimeRule {
    /// ESA ESSB-ST-U-007 5.4.2.3 a.1: under 5 years.
    EsaLeoClearance,
    /// ESA ESSB-ST-U-007 5.4.2.3 b.3: under 25 years from the first crossing.
    EsaLeoCrossing,
    /// IADC-02-01 Rev. 4 5.3.2: at most 25 years.
    IadcLeoDisposal,
    /// 47 CFR 25.283(e): at most 5 years after the end of the mission.
    FccFiveYear,
    /// The EU Space Act proposal, Annex V 3.4.2: no number in the text.
    EuSpaceActLeo,
}

impl LifetimeRule {
    /// Every rule, in the library's order.
    pub const ALL: [Self; 5] = [
        Self::EsaLeoClearance,
        Self::EsaLeoCrossing,
        Self::IadcLeoDisposal,
        Self::FccFiveYear,
        Self::EuSpaceActLeo,
    ];

    /// The `RULE` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::EsaLeoClearance => "ESA_LEO_CLEARANCE",
            Self::EsaLeoCrossing => "ESA_LEO_CROSSING",
            Self::IadcLeoDisposal => "IADC_LEO_DISPOSAL",
            Self::FccFiveYear => "FCC_FIVE_YEAR",
            Self::EuSpaceActLeo => "EU_SPACE_ACT_LEO",
        }
    }
}

/// What a `LIFETIME` output asks for, in the file's units
/// (`spacelab_propagation::lifetime_screening`): an object's mean elements and drag, the atmosphere
/// it decays through, a sweep of start epochs through a cycle, and the rules its lifetime is
/// screened against.
#[derive(Debug, Clone, PartialEq)]
pub struct LifetimeScreening {
    /// The mean semi-major axis, km, positive.
    pub mean_semi_major_axis_km: f64,
    /// The mean eccentricity, in `[0, 1)`; also the end-of-life eccentricity the percentile is
    /// read for.
    pub mean_eccentricity: f64,
    /// The mean inclination, degrees, in `[0, 180)`.
    pub mean_inclination_deg: f64,
    /// The mean right ascension of the ascending node, degrees, finite.
    pub mean_raan_deg: f64,
    /// The mean argument of pericentre, degrees, finite.
    pub mean_arg_of_pericenter_deg: f64,
    /// The mean anomaly, degrees, finite.
    pub mean_anomaly_deg: f64,
    /// The drag coefficient `Cd`, positive.
    pub drag_coefficient: f64,
    /// The area-to-mass ratio `S/m`, m²/kg, positive.
    pub area_to_mass_m2_kg: f64,
    /// The atmosphere.
    pub atmosphere: LifetimeAtmosphere,
    /// What the atmosphere reads in place of the measured history, or `None` to read the measured
    /// history and refuse a start whose span leaves it. Only for an atmosphere that reads the space
    /// weather.
    pub forecast: Option<LifetimeForecast>,
    /// The sweep's first start epoch, a UTC label that is not a leap second.
    pub first_start: UtcDateTime,
    /// How many starts the sweep spreads evenly over one cycle, at least 1.
    pub starts: u32,
    /// The cycle the starts move through, s, positive.
    pub cycle_s: f64,
    /// How long each start is propagated, s, positive.
    pub horizon_s: f64,
    /// The scan's chunk, s, positive.
    pub chunk_s: f64,
    /// The bisection tolerance of each re-entry epoch, s, positive.
    pub tolerance_s: f64,
    /// The split-conformal radius `r` of the window `[T e^{−r}, T e^{r}]`, in `ln`, at least 0.
    pub conformal_radius: f64,
    /// Where the radius comes from, free text.
    pub conformal_source: String,
    /// The rules to screen against: one or more, none twice, in the file's order.
    pub rules: Vec<LifetimeRule>,
}

impl LifetimeScreening {
    /// The first keyword, in the file's order, whose value is outside its own domain, with the
    /// rule it breaks and which of its lines (the second of a repeated rule). A domain that joins
    /// two keywords (a horizon of more chunks than a scan takes) is the library's, refused at run
    /// time.
    fn breach(&self) -> Option<(&'static str, usize, Rule)> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let unit = |x: f64| (0.0..1.0).contains(&x);
        let mut checks = vec![
            (
                positive(self.mean_semi_major_axis_km),
                "MEAN_SEMI_MAJOR_AXIS",
            ),
            (unit(self.mean_eccentricity), "MEAN_ECCENTRICITY"),
            (
                (0.0..180.0).contains(&self.mean_inclination_deg),
                "MEAN_INCLINATION",
            ),
            (self.mean_raan_deg.is_finite(), "MEAN_RA_OF_ASC_NODE"),
            (
                self.mean_arg_of_pericenter_deg.is_finite(),
                "MEAN_ARG_OF_PERICENTER",
            ),
            (self.mean_anomaly_deg.is_finite(), "MEAN_ANOMALY"),
            (positive(self.drag_coefficient), "DRAG_COEFFICIENT"),
            (positive(self.area_to_mass_m2_kg), "AREA_TO_MASS"),
        ];
        if let LifetimeAtmosphere::ExponentialCycle {
            reference_density_kg_m3,
            reference_altitude_km,
            scale_height_km,
            cycle_amplitude,
        } = self.atmosphere
        {
            checks.extend([
                (positive(reference_density_kg_m3), "REFERENCE_DENSITY"),
                (reference_altitude_km.is_finite(), "REFERENCE_ALTITUDE"),
                (positive(scale_height_km), "SCALE_HEIGHT"),
                (unit(cycle_amplitude), "CYCLE_AMPLITUDE"),
            ]);
        }
        checks.extend([
            (
                self.forecast.is_none() || self.atmosphere.reads_space_weather(),
                "FORECAST",
            ),
            (!self.first_start.is_leap_second_label(), "FIRST_START"),
            (self.starts > 0, "STARTS"),
            (positive(self.cycle_s), "CYCLE"),
            (positive(self.horizon_s), "HORIZON"),
            (positive(self.chunk_s), "CHUNK"),
            (positive(self.tolerance_s), "TOLERANCE"),
            (
                self.conformal_radius.is_finite() && self.conformal_radius >= 0.0,
                "CONFORMAL_RADIUS",
            ),
        ]);
        if let Some((_, keyword)) = checks.into_iter().find(|(ok, _)| !ok) {
            return Some((keyword, 0, Rule::Domain));
        }
        if self.conformal_source.is_empty() || !is_line_text(&self.conformal_source) {
            return Some(("CONFORMAL_SOURCE", 0, Rule::Text));
        }
        let repeated = self
            .rules
            .iter()
            .enumerate()
            .position(|(k, r)| self.rules[..k].contains(r));
        (self.rules.is_empty() || repeated.is_some())
            .then(|| ("RULE", repeated.unwrap_or(0), Rule::Domain))
    }
}

/// The first keyword of `parameters` whose value `ok` refuses.
fn first_breach(
    parameters: &[(&'static str, f64)],
    ok: impl Fn(&str, f64) -> bool,
) -> Option<&'static str> {
    parameters
        .iter()
        .find(|&&(keyword, x)| !ok(keyword, x))
        .map(|&(keyword, _)| keyword)
}

/// What a Δv item is, with its parameters in the file's units (`spacelab_propagation::delta_v`,
/// and `spacelab_astro::lowthrust::edelbaum_delta_v` for [`DeltaVKind::Edelbaum`]). Radii and
/// semi-major axes are km, angles degrees, times seconds, speeds m/s.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DeltaVKind {
    /// The two burns between circles of radii `from` and `to` (`hohmann`).
    Hohmann {
        /// The starting radius, km.
        from_radius_km: f64,
        /// The final radius, km.
        to_radius_km: f64,
    },
    /// The Hohmann pair from a circle of radius `a` to `a + δa` (`semi_major_axis_correction`).
    SemiMajorAxisCorrection {
        /// `a`, km.
        semi_major_axis_km: f64,
        /// `δa`, km, either sign.
        delta_semi_major_axis_km: f64,
    },
    /// A plane change `δi` at the node of a circle of radius `a` (`inclination_correction`).
    InclinationCorrection {
        /// `a`, km.
        semi_major_axis_km: f64,
        /// `δi`, degrees, either sign.
        delta_inclination_deg: f64,
    },
    /// The drift orbit that opens a node difference in a given time (`plane_spread_by_time`).
    PlaneSpreadByTime {
        /// `a₀`, the injection orbit's radius, km.
        semi_major_axis_km: f64,
        /// The inclination held, degrees, in `[0, 180]`.
        inclination_deg: f64,
        /// `ΔΩ`, degrees, east positive.
        delta_raan_deg: f64,
        /// The time on the drift orbit, s.
        drift_time_s: f64,
        /// The lowest radius a drift orbit may take, km.
        floor_radius_km: f64,
    },
    /// The time a given drift orbit takes to open a node difference
    /// (`plane_spread_by_drift_orbit`).
    PlaneSpreadByDriftOrbit {
        /// `a₀`, km.
        semi_major_axis_km: f64,
        /// The inclination held, degrees, in `[0, 180]`.
        inclination_deg: f64,
        /// `ΔΩ`, degrees, east positive.
        delta_raan_deg: f64,
        /// The drift orbit's radius, km.
        drift_semi_major_axis_km: f64,
        /// The lowest radius a drift orbit may take, km.
        floor_radius_km: f64,
    },
    /// A phase change along a circle in a number of revolutions of a phasing orbit (`phasing`).
    Phasing {
        /// The circle's radius, km.
        semi_major_axis_km: f64,
        /// The phase change, degrees of argument of latitude, positive ahead.
        phase_deg: f64,
        /// The revolutions on the phasing orbit, at least 1.
        revolutions: u32,
        /// The lowest radius the phasing orbit may reach, km.
        floor_radius_km: f64,
    },
    /// Holding a circle against drag for a duration (`drag_makeup`).
    DragMakeup {
        /// The circle's radius, km.
        semi_major_axis_km: f64,
        /// The atmospheric density, kg/m³.
        density_kg_m3: f64,
        /// `B = C_D·S/m`, m²/kg.
        ballistic_coefficient_m2_kg: f64,
        /// How long the orbit is held, s.
        duration_s: f64,
    },
    /// A collision-avoidance allowance over a duration (`avoidance_allowance`).
    Avoidance {
        /// Manoeuvres per Julian year, at least 0.
        manoeuvres_per_year: f64,
        /// The Δv of one manoeuvre, m/s, at least 0.
        per_manoeuvre_m_s: f64,
        /// The duration the allowance covers, s.
        duration_s: f64,
    },
    /// The retrograde burn that lowers a circle's perigee (`deorbit`).
    Deorbit {
        /// The circle's radius, km.
        semi_major_axis_km: f64,
        /// The target perigee radius, km.
        perigee_radius_km: f64,
    },
    /// Edelbaum's low-thrust spiral between circles with a plane change.
    Edelbaum {
        /// The starting radius, km.
        from_radius_km: f64,
        /// The final radius, km.
        to_radius_km: f64,
        /// The plane change, degrees, either sign.
        delta_inclination_deg: f64,
    },
    /// A Δv magnitude stated directly.
    Impulse {
        /// The magnitude, m/s, at least 0.
        delta_v_m_s: f64,
    },
}

impl DeltaVKind {
    /// The `ITEM` value.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Hohmann { .. } => "HOHMANN",
            Self::SemiMajorAxisCorrection { .. } => "SEMI_MAJOR_AXIS_CORRECTION",
            Self::InclinationCorrection { .. } => "INCLINATION_CORRECTION",
            Self::PlaneSpreadByTime { .. } => "PLANE_SPREAD_BY_TIME",
            Self::PlaneSpreadByDriftOrbit { .. } => "PLANE_SPREAD_BY_DRIFT_ORBIT",
            Self::Phasing { .. } => "PHASING",
            Self::DragMakeup { .. } => "DRAG_MAKEUP",
            Self::Avoidance { .. } => "AVOIDANCE",
            Self::Deorbit { .. } => "DEORBIT",
            Self::Edelbaum { .. } => "EDELBAUM",
            Self::Impulse { .. } => "IMPULSE",
        }
    }

    /// The item's parameters, keyword and value in the file's unit, in the order the file writes
    /// them (`crate::read::DELTA_V_ITEMS`); a count as its exact double.
    #[must_use]
    pub(crate) fn parameters(self) -> Vec<(&'static str, f64)> {
        match self {
            Self::Hohmann {
                from_radius_km,
                to_radius_km,
            } => vec![("FROM_RADIUS", from_radius_km), ("TO_RADIUS", to_radius_km)],
            Self::SemiMajorAxisCorrection {
                semi_major_axis_km,
                delta_semi_major_axis_km,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("DELTA_SEMI_MAJOR_AXIS", delta_semi_major_axis_km),
            ],
            Self::InclinationCorrection {
                semi_major_axis_km,
                delta_inclination_deg,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("DELTA_INCLINATION", delta_inclination_deg),
            ],
            Self::PlaneSpreadByTime {
                semi_major_axis_km,
                inclination_deg,
                delta_raan_deg,
                drift_time_s,
                floor_radius_km,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("INCLINATION", inclination_deg),
                ("DELTA_RA_OF_ASC_NODE", delta_raan_deg),
                ("DRIFT_TIME", drift_time_s),
                ("FLOOR_RADIUS", floor_radius_km),
            ],
            Self::PlaneSpreadByDriftOrbit {
                semi_major_axis_km,
                inclination_deg,
                delta_raan_deg,
                drift_semi_major_axis_km,
                floor_radius_km,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("INCLINATION", inclination_deg),
                ("DELTA_RA_OF_ASC_NODE", delta_raan_deg),
                ("DRIFT_SEMI_MAJOR_AXIS", drift_semi_major_axis_km),
                ("FLOOR_RADIUS", floor_radius_km),
            ],
            Self::Phasing {
                semi_major_axis_km,
                phase_deg,
                revolutions,
                floor_radius_km,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("PHASE", phase_deg),
                ("REVOLUTIONS", f64::from(revolutions)),
                ("FLOOR_RADIUS", floor_radius_km),
            ],
            Self::DragMakeup {
                semi_major_axis_km,
                density_kg_m3,
                ballistic_coefficient_m2_kg,
                duration_s,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("DENSITY", density_kg_m3),
                ("BALLISTIC_COEFFICIENT", ballistic_coefficient_m2_kg),
                ("DURATION", duration_s),
            ],
            Self::Avoidance {
                manoeuvres_per_year,
                per_manoeuvre_m_s,
                duration_s,
            } => vec![
                ("MANOEUVRES_PER_YEAR", manoeuvres_per_year),
                ("PER_MANOEUVRE", per_manoeuvre_m_s),
                ("DURATION", duration_s),
            ],
            Self::Deorbit {
                semi_major_axis_km,
                perigee_radius_km,
            } => vec![
                ("SEMI_MAJOR_AXIS", semi_major_axis_km),
                ("PERIGEE_RADIUS", perigee_radius_km),
            ],
            Self::Edelbaum {
                from_radius_km,
                to_radius_km,
                delta_inclination_deg,
            } => vec![
                ("FROM_RADIUS", from_radius_km),
                ("TO_RADIUS", to_radius_km),
                ("DELTA_INCLINATION", delta_inclination_deg),
            ],
            Self::Impulse { delta_v_m_s } => vec![("DELTA_V", delta_v_m_s)],
        }
    }
}

/// One item of a Δv budget: a named [`DeltaVKind`] and its relative margin.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaVItem {
    /// `COMMENT` lines of the section.
    pub comments: Vec<String>,
    /// The item's name, unique among the items.
    pub name: String,
    /// What the item is.
    pub kind: DeltaVKind,
    /// The relative margin, at least 0: the item enters the total as `(1 + margin)·Δv`.
    pub margin: f64,
}

impl DeltaVItem {
    /// The first keyword, in the file's order, whose value is outside its own domain: a signed
    /// difference or a phase finite, an inclination in `[0, 180]`, a count of manoeuvres, a Δv and
    /// the margin at least 0, the revolutions at least 1, and every other number positive. A
    /// domain that joins two keywords (a perigee at most the orbit, a floor at most `a₀`, a plane
    /// change the library takes) is the library's, refused at run time.
    fn breach(&self) -> Option<&'static str> {
        let ok = |keyword: &str, x: f64| match keyword {
            "DELTA_SEMI_MAJOR_AXIS" | "DELTA_INCLINATION" | "DELTA_RA_OF_ASC_NODE" | "PHASE" => {
                x.is_finite()
            }
            "INCLINATION" => within(x, 0.0, 180.0),
            "MANOEUVRES_PER_YEAR" | "PER_MANOEUVRE" | "DELTA_V" => x.is_finite() && x >= 0.0,
            "REVOLUTIONS" => x >= 1.0,
            _ => x.is_finite() && x > 0.0,
        };
        self.kind
            .parameters()
            .into_iter()
            .find(|&(keyword, x)| !ok(keyword, x))
            .map(|(keyword, _)| keyword)
            .or_else(|| (!(self.margin.is_finite() && self.margin >= 0.0)).then_some("MARGIN"))
    }
}

/// A direction as the file states one: finite and not zero. Its length is the library's to take.
fn is_direction(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0)
}

/// The section kinds, by the keyword their block opens with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Section {
    /// The keywords outside any block.
    Header,
    /// `ORBIT_START` … `ORBIT_STOP`.
    Orbit,
    /// `WALKER_START` … `WALKER_STOP`.
    Walker,
    /// `SENSOR_START` … `SENSOR_STOP`.
    Sensor,
    /// `STATION_START` … `STATION_STOP`.
    Station,
    /// `TARGET_START` … `TARGET_STOP`.
    Target,
    /// `ZONE_START` … `ZONE_STOP`.
    Zone,
    /// `DELTA_V_START` … `DELTA_V_STOP`: one item of the Δv budget.
    DeltaV,
    /// `OUTPUT_START` … `OUTPUT_STOP`.
    Output,
}

impl Section {
    /// The block's name, the stem of its `_START` and `_STOP` markers; `HEADER` for the header.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Header => "HEADER",
            Self::Orbit => "ORBIT",
            Self::Walker => "WALKER",
            Self::Sensor => "SENSOR",
            Self::Station => "STATION",
            Self::Target => "TARGET",
            Self::Zone => "ZONE",
            Self::DeltaV => "DELTA_V",
            Self::Output => "OUTPUT",
        }
    }

    pub(crate) const BLOCKS: [Self; 8] = [
        Self::Orbit,
        Self::Walker,
        Self::Sensor,
        Self::Station,
        Self::Target,
        Self::Zone,
        Self::DeltaV,
        Self::Output,
    ];
}

/// Where [`Scenario::validate`] found a rule broken: the section, its index among the sections of
/// its kind (0 for the header), the keyword whose value breaks it, and which of that keyword's
/// lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Breach {
    /// The section kind.
    pub section: Section,
    /// The index among the sections of that kind, counting from 0.
    pub index: usize,
    /// The keyword whose value breaks the rule.
    pub keyword: &'static str,
    /// Which of the keyword's lines in the section, counting from 0: the offending one of a
    /// keyword that repeats (`COMMENT`, `VERTEX`, `FLUX`, `RULE`, `RATE`), 0 for any other.
    pub occurrence: usize,
    /// Which rule.
    pub rule: Rule,
}

/// The kinds of rule [`Scenario::validate`] checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rule {
    /// The value is outside the keyword's domain.
    Domain,
    /// A name is not an identifier: one to 64 of `A–Z a–z 0–9 _ . + -`.
    Name,
    /// Free text holds a line break, a control character, surrounding white space, or ends with
    /// `]` (which a KVN reader takes for a unit annotation).
    Text,
    /// Two sections that share a name space carry the same name.
    DuplicateName,
    /// A reference names no section of the kind it refers to.
    UnknownReference,
}

/// Names are identifiers so that a results line can hold several of them separated by spaces.
fn is_identifier(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
}

/// Free text survives a KVN line unchanged: the scanner trims it and strips a trailing `[...]`.
fn is_line_text(text: &str) -> bool {
    text.trim() == text && !text.ends_with(']') && !text.chars().any(char::is_control)
}

fn within(x: f64, lo: f64, hi: f64) -> bool {
    (lo..=hi).contains(&x)
}

impl Scenario {
    /// The names every satellite is reported under: the orbits in order, then each Walker
    /// constellation's `<name>-<plane>-<slot>`, plane-major.
    #[must_use]
    pub fn satellite_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.orbits.iter().map(|o| o.name.clone()).collect();
        for w in &self.walkers {
            for plane in 1..=w.planes {
                for slot in 1..=w.per_plane {
                    names.push(format!("{}-{plane}-{slot}", w.name));
                }
            }
        }
        names
    }

    /// Check every domain and cross-section rule.
    ///
    /// # Errors
    ///
    /// The first [`Breach`] in file order: the header, then each section kind in the order the
    /// writer emits them, then the names and references across sections.
    ///
    /// ```
    /// use spacelab_scenario::{Breach, Rule, Section, parse_scenario};
    ///
    /// let mut s = parse_scenario(
    ///     "SCENARIO_VERS = 1.0
    /// NAME = Read, then changed in code
    /// EPOCH = 2026-01-01T00:00:00
    /// TIME_SYSTEM = UTC
    /// DURATION = 60 [s]
    /// FORCE_MODEL = TWO_BODY
    /// GM = 398600.4418 [km**3/s**2]
    /// EARTH_ORIENTATION = NONE
    /// ",
    /// )?;
    /// assert_eq!(s.validate(), Ok(()));
    /// s.duration_s = -60.0;
    /// let breach = Breach {
    ///     section: Section::Header,
    ///     index: 0,
    ///     keyword: "DURATION",
    ///     occurrence: 0,
    ///     rule: Rule::Domain,
    /// };
    /// assert_eq!(s.validate(), Err(breach));
    /// Ok::<(), spacelab_scenario::ScenarioError>(())
    /// ```
    #[allow(
        clippy::too_many_lines,
        reason = "one clause per keyword: a table of domains, not logic"
    )]
    pub fn validate(&self) -> Result<(), Breach> {
        let breach_at = |section, index, keyword, occurrence, rule| {
            Err(Breach {
                section,
                index,
                keyword,
                occurrence,
                rule,
            })
        };
        let breach = |section, index, keyword, rule| breach_at(section, index, keyword, 0, rule);
        let header = Section::Header;
        if let Some(j) = self.comments.iter().position(|c| !is_line_text(c)) {
            return breach_at(header, 0, "COMMENT", j, Rule::Text);
        }
        if !is_line_text(&self.name) || self.name.is_empty() {
            return breach(header, 0, "NAME", Rule::Text);
        }
        if self.time_system != TimeSystem::Utc && self.epoch.is_leap_second_label() {
            return breach(header, 0, "EPOCH", Rule::Domain);
        }
        if !(self.duration_s.is_finite() && self.duration_s > 0.0) {
            return breach(header, 0, "DURATION", Rule::Domain);
        }
        let gm = self.force_model.gm_km3_s2();
        if !(gm.is_finite() && gm > 0.0) {
            return breach(header, 0, "GM", Rule::Domain);
        }
        if let ForceModel::J2Secular {
            j2,
            reference_radius_km,
            ..
        } = self.force_model
        {
            if !j2.is_finite() {
                return breach(header, 0, "J2", Rule::Domain);
            }
            if !(reference_radius_km.is_finite() && reference_radius_km > 0.0) {
                return breach(header, 0, "J2_REFERENCE_RADIUS", Rule::Domain);
            }
        }

        let comments = |section, index, list: &[String]| {
            list.iter()
                .position(|c| !is_line_text(c))
                .map_or(Ok(()), |j| {
                    breach_at(section, index, "COMMENT", j, Rule::Text)
                })
        };
        let name = |section, index, text: &str| {
            if is_identifier(text) {
                Ok(())
            } else {
                breach(section, index, "NAME", Rule::Name)
            }
        };

        for (k, o) in self.orbits.iter().enumerate() {
            let s = Section::Orbit;
            comments(s, k, &o.comments)?;
            name(s, k, &o.name)?;
            if !(o.semi_major_axis_km.is_finite() && o.semi_major_axis_km > 0.0) {
                return breach(s, k, "SEMI_MAJOR_AXIS", Rule::Domain);
            }
            if !(o.eccentricity >= 0.0 && o.eccentricity < 1.0) {
                return breach(s, k, "ECCENTRICITY", Rule::Domain);
            }
            if !within(o.inclination_deg, 0.0, 180.0) {
                return breach(s, k, "INCLINATION", Rule::Domain);
            }
            for (value, keyword) in [
                (o.raan_deg, "RA_OF_ASC_NODE"),
                (o.arg_of_pericenter_deg, "ARG_OF_PERICENTER"),
                (o.true_anomaly_deg, "TRUE_ANOMALY"),
            ] {
                if !value.is_finite() {
                    return breach(s, k, keyword, Rule::Domain);
                }
            }
        }
        if self.orbits.len() > MAX_SATELLITES {
            return breach(Section::Orbit, MAX_SATELLITES, "NAME", Rule::Domain);
        }
        let mut satellites = self.orbits.len();
        for (k, w) in self.walkers.iter().enumerate() {
            let s = Section::Walker;
            comments(s, k, &w.comments)?;
            name(s, k, &w.name)?;
            if w.planes == 0 {
                return breach(s, k, "PLANES", Rule::Domain);
            }
            satellites = satellites.saturating_add(
                usize::try_from(u64::from(w.planes) * u64::from(w.per_plane)).unwrap_or(usize::MAX),
            );
            if w.per_plane == 0 || satellites > MAX_SATELLITES {
                return breach(s, k, "PER_PLANE", Rule::Domain);
            }
            if w.phasing >= w.planes {
                return breach(s, k, "PHASING", Rule::Domain);
            }
            if !(w.semi_major_axis_km.is_finite() && w.semi_major_axis_km > 0.0) {
                return breach(s, k, "SEMI_MAJOR_AXIS", Rule::Domain);
            }
            if !within(w.inclination_deg, 0.0, 180.0) {
                return breach(s, k, "INCLINATION", Rule::Domain);
            }
        }
        for (k, sensor) in self.sensors.iter().enumerate() {
            let s = Section::Sensor;
            comments(s, k, &sensor.comments)?;
            name(s, k, &sensor.name)?;
            match sensor.fov {
                FieldOfView::Cone { half_angle_deg } => {
                    if !(half_angle_deg > 0.0 && half_angle_deg <= 90.0) {
                        return breach(s, k, "HALF_ANGLE", Rule::Domain);
                    }
                }
                FieldOfView::Rectangle {
                    cross_track_half_angle_deg,
                    along_track_half_angle_deg,
                } => {
                    if !(cross_track_half_angle_deg > 0.0 && cross_track_half_angle_deg < 90.0) {
                        return breach(s, k, "CROSS_TRACK_HALF_ANGLE", Rule::Domain);
                    }
                    if !(along_track_half_angle_deg > 0.0 && along_track_half_angle_deg < 90.0) {
                        return breach(s, k, "ALONG_TRACK_HALF_ANGLE", Rule::Domain);
                    }
                }
            }
            if let Some(e) = sensor.min_elevation_deg
                && !(0.0..90.0).contains(&e)
            {
                return breach(s, k, "MIN_ELEVATION", Rule::Domain);
            }
        }
        for (section, points) in [
            (Section::Station, &self.stations),
            (Section::Target, &self.targets),
        ] {
            for (k, p) in points.iter().enumerate() {
                comments(section, k, &p.comments)?;
                name(section, k, &p.name)?;
                if !within(p.latitude_deg, -90.0, 90.0) {
                    return breach(section, k, "LATITUDE", Rule::Domain);
                }
                if !p.longitude_deg.is_finite() {
                    return breach(section, k, "LONGITUDE", Rule::Domain);
                }
                if !p.height_km.is_finite() {
                    return breach(section, k, "HEIGHT", Rule::Domain);
                }
                if !(p.elevation_mask_deg > -90.0 && p.elevation_mask_deg < 90.0) {
                    return breach(section, k, "ELEVATION_MASK", Rule::Domain);
                }
            }
        }
        for (k, z) in self.zones.iter().enumerate() {
            let s = Section::Zone;
            comments(s, k, &z.comments)?;
            name(s, k, &z.name)?;
            if !(z.elevation_mask_deg > -90.0 && z.elevation_mask_deg <= 90.0) {
                return breach(s, k, "ELEVATION_MASK", Rule::Domain);
            }
            if z.vertices_deg.len() < 3 {
                return breach(s, k, "VERTEX", Rule::Domain);
            }
            if let Some(j) = z
                .vertices_deg
                .iter()
                .position(|&(lat, lon)| !(within(lat, -90.0, 90.0) && lon.is_finite()))
            {
                return breach_at(s, k, "VERTEX", j, Rule::Domain);
            }
        }
        for (k, item) in self.delta_v_items.iter().enumerate() {
            let s = Section::DeltaV;
            comments(s, k, &item.comments)?;
            name(s, k, &item.name)?;
            if let Some(keyword) = item.breach() {
                return breach(s, k, keyword, Rule::Domain);
            }
        }
        for (k, out) in self.outputs.iter().enumerate() {
            let s = Section::Output;
            comments(s, k, &out.comments)?;
            match &out.request {
                Request::AccessWindows { tolerance_s }
                | Request::ZoneAccess { tolerance_s }
                | Request::Eclipse { tolerance_s }
                    if !(tolerance_s.is_finite() && *tolerance_s > 0.0) =>
                {
                    return breach(s, k, "TOLERANCE", Rule::Domain);
                }
                Request::KfoldCoverage { sensor }
                    if !self.sensors.iter().any(|x| &x.name == sensor) =>
                {
                    return breach(s, k, "SENSOR", Rule::UnknownReference);
                }
                Request::LongRunCoverage(l) => {
                    if let Some(sensor) = &l.sensor
                        && !self.sensors.iter().any(|x| &x.name == sensor)
                    {
                        return breach(s, k, "SENSOR", Rule::UnknownReference);
                    }
                    if let Some(r) = l.repeat
                        && RepeatTrack::new(r.revolutions, r.days).is_err()
                    {
                        return breach(s, k, "REPEAT", Rule::Domain);
                    }
                }
                Request::GroundTrack { step_s } | Request::BetaAngle { step_s }
                    if !(step_s.is_finite() && *step_s > 0.0) =>
                {
                    return breach(s, k, "STEP", Rule::Domain);
                }
                Request::PowerBudget(p) => {
                    if let Some(keyword) = p.breach() {
                        return breach(s, k, keyword, Rule::Domain);
                    }
                }
                Request::ThermalBalance(t) => {
                    if let Some(keyword) = t.breach() {
                        return breach(s, k, keyword, Rule::Domain);
                    }
                }
                Request::OpticalDesign(o) => {
                    if let Some(keyword) = o.breach() {
                        return breach(s, k, keyword, Rule::Domain);
                    }
                }
                Request::SarDesign(d) => {
                    if let Some(keyword) = d.breach() {
                        return breach(s, k, keyword, Rule::Domain);
                    }
                }
                Request::CollisionRisk(c) => {
                    if let Some((keyword, occurrence)) = c.breach() {
                        return breach_at(s, k, keyword, occurrence, Rule::Domain);
                    }
                }
                Request::ContactPlan(c) => {
                    if let Some((keyword, occurrence)) = c.breach() {
                        return breach_at(s, k, keyword, occurrence, Rule::Domain);
                    }
                }
                Request::Lifetime(l) => {
                    if let Some((keyword, occurrence, rule)) = l.breach() {
                        return breach_at(s, k, keyword, occurrence, rule);
                    }
                }
                Request::DeltaVBudget {
                    capacity_m_s: Some(c),
                } if !(c.is_finite() && *c >= 0.0) => {
                    return breach(s, k, "CAPACITY", Rule::Domain);
                }
                _ => {}
            }
        }
        // Counted in f64: the product of two large counts must not wrap before it is compared.
        #[expect(
            clippy::cast_precision_loss,
            reason = "a count past 2^53 is far past the bound either way, and the bound is exact"
        )]
        let (satellites, bound) = (satellites as f64, MAX_TRACK_SAMPLES as f64);
        let mut samples = 0.0;
        for (k, out) in self.outputs.iter().enumerate() {
            if let Request::GroundTrack { step_s }
            | Request::BetaAngle { step_s }
            | Request::PowerBudget(PowerBudget { step_s, .. }) = out.request
            {
                samples += satellites * ((self.duration_s / step_s).floor() + 2.0);
                if samples > bound {
                    return breach(Section::Output, k, "STEP", Rule::Domain);
                }
            }
        }

        self.names_are_unique()
    }

    /// Satellites (explicit and generated) share one name space; so do the ground points (stations
    /// and targets), since an access window names its pair by them. Walker constellations, sensors,
    /// zones and Δv items each have their own.
    fn names_are_unique(&self) -> Result<(), Breach> {
        fn first_repeat<'a>(names: impl Iterator<Item = &'a str>) -> Option<usize> {
            let mut seen: Vec<&str> = Vec::new();
            for (k, n) in names.enumerate() {
                if seen.contains(&n) {
                    return Some(k);
                }
                seen.push(n);
            }
            None
        }
        let duplicate = |section, index| Breach {
            section,
            index,
            keyword: "NAME",
            occurrence: 0,
            rule: Rule::DuplicateName,
        };
        let satellites = self.satellite_names();
        if let Some(k) = first_repeat(satellites.iter().map(String::as_str)) {
            // A generated name that repeats is charged to its constellation's section.
            if k < self.orbits.len() {
                return Err(duplicate(Section::Orbit, k));
            }
            let mut rest = k - self.orbits.len();
            for (w_index, w) in self.walkers.iter().enumerate() {
                // `validate` has capped every product at `MAX_SATELLITES` before this runs.
                let count = usize::try_from(w.planes * w.per_plane).unwrap_or(usize::MAX);
                if rest < count {
                    return Err(duplicate(Section::Walker, w_index));
                }
                rest -= count;
            }
        }
        if let Some(k) = first_repeat(self.walkers.iter().map(|w| w.name.as_str())) {
            return Err(duplicate(Section::Walker, k));
        }
        if let Some(k) = first_repeat(self.sensors.iter().map(|s| s.name.as_str())) {
            return Err(duplicate(Section::Sensor, k));
        }
        let ground = self
            .stations
            .iter()
            .chain(&self.targets)
            .map(|p| p.name.as_str());
        if let Some(k) = first_repeat(ground) {
            return Err(if k < self.stations.len() {
                duplicate(Section::Station, k)
            } else {
                duplicate(Section::Target, k - self.stations.len())
            });
        }
        if let Some(k) = first_repeat(self.zones.iter().map(|z| z.name.as_str())) {
            return Err(duplicate(Section::Zone, k));
        }
        if let Some(k) = first_repeat(self.delta_v_items.iter().map(|d| d.name.as_str())) {
            return Err(duplicate(Section::DeltaV, k));
        }
        Ok(())
    }
}
