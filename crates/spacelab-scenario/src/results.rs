//! What a run returns: every number with its kind, every output with the evidence behind it, and
//! the record of what produced them (plan 20 Ф34.H).
//!
//! **Kinds** (plan 18 §6.3: "each number says what it is"). [`Kind::Exact`] is a closed form or a
//! finite exact procedure evaluated in binary64: no truncation and no sampling, so its only error is
//! rounding, under H-libm and not bounded here. [`Kind::Enclosure`] is an interval that holds the
//! value under H-libm, its ends outward-rounded unless the output's assumptions say they are rounded
//! to nearest. [`Kind::Sampled`] is a value a scan located, within a stated distance of a zero of the
//! function it scanned. [`Kind::Estimate`] is a computed value with no error bound at its inputs:
//! the tolerance beside it is the one its output's assumptions state and its gates meet, not a
//! bound.
//!
//! **The record.** The SHA-256 of the scenario's canonical text ([`crate::write_scenario`]); the
//! library, its version and its source revision ([`Revision`], from `build.rs`); the epoch on UTC;
//! the leap-second table's dates; the Earth orientation source; the integrator ([`Integrator`]);
//! and each data file the run read ([`InputRecord`]: role, format, SHA-256, the days it covers and
//! the last day its producer marks observed). The force model and every constant the run used are
//! in the scenario, so its digest covers them; data built into the library (the leap-second table,
//! the IAU 2006/2000A series, WGS 84) is named by the revision. A record is provenance, not proof:
//! it says what to re-run, [`Record::check`] says whether a scenario and its files are the ones it
//! names, and re-running them gives the same bytes (`tests/run.rs`).
//!
//! **Evidence.** Each output carries one [`EvidenceClass`], its gates, its assumptions and the rows
//! of `docs/limitations.md` in force, and every number of the output has that class: one output is
//! one chain of computation under one set of gates. A class on every number line would repeat the
//! same word on each; a chain that mixed classes would state its weakest, or be split into two
//! outputs. The type carries it: [`Status::Done`] and [`Status::Refused`] hold their [`Evidence`]
//! beside their numbers, and the writer reaches numbers only through them, each a [`Value`] with
//! its [`Kind`].
//!
//! **Design, against W3C PROV-DM / PROV-O and RO-Crate 1.2.** Taken: PROV's three roles — the
//! scenario and each data file are entities the run *used*, the results are the entity it
//! *generated*, and the library is the software agent named by version and revision (RO-Crate's
//! `CreateAction` with its `object`, `result` and `instrument`, a `SoftwareApplication` with its
//! `version`); the scenario plays PROV's *plan*. A file is named by the SHA-256 of its bytes, not
//! its path, which RO-Crate leaves to `BagIt` manifests. Left out: wall-clock start and end times
//! (PROV `startedAtTime`, RO-Crate's required `endTime`) and access dates (`sdDatePublished`), which
//! would break byte-identical re-runs — the record carries the data's own last observed day
//! instead; the person or organisation (`wasAttributedTo`, `agent`), which no number depends on;
//! derivation chains per number (`wasDerivedFrom`), which the gates stand for; bundles; and the
//! JSON-LD or RDF serialisation, which would need `serde` in the core (D-44) — the record is KVN
//! like the scenario, and an export can map it later.
//!
//! The text form, [`write_results`], is KVN like the scenario. A line that carries a number carries
//! its kind on the same line, `KEY = [labels…] value KIND [kind parameters] [unit]`, so a reader can
//! refuse a number without one. Every number goes through `core`'s float formatting
//! ([`crate::format_real`]), never a platform `printf`.

use core::fmt::Write as _;

use spacelab_core::UtcDateTime;
use spacelab_ndm::kvn;

use crate::model::{EarthOrientation, LifetimeRule, Request};
use crate::write::format_real;

/// The version keyword a results file opens with.
pub const RESULTS_VERSION_KEYWORD: &str = "SCENARIO_RESULTS_VERS";

/// What a number is.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Kind {
    /// A closed form or a finite exact procedure in binary64; its error is rounding alone.
    Exact,
    /// `[lower, upper]` holds the value under H-libm, its ends outward-rounded unless the output's
    /// assumptions say they are rounded to nearest.
    Enclosure {
        /// The lower end.
        lower: f64,
        /// The upper end.
        upper: f64,
    },
    /// Located by a scan, within `error` of a zero of the function the scan evaluated.
    Sampled {
        /// The distance bound, in the number's own unit.
        error: f64,
    },
    /// A computed value with no error bound at these inputs; `tolerance` is the one the output's
    /// assumptions state and the gates meet, not a bound.
    Estimate {
        /// The stated tolerance, in the number's own unit.
        tolerance: f64,
    },
}

/// A number and its kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Value {
    /// The number, rounded to nearest.
    pub value: f64,
    /// What it is.
    pub kind: Kind,
}

impl Value {
    pub(crate) const fn exact(value: f64) -> Self {
        Self {
            value,
            kind: Kind::Exact,
        }
    }
}

/// How an output's numbers are known to be right (plan 20 Ф34.H's evidence class).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvidenceClass {
    /// Decided by a mathematical gate: an identity, a defining equation, an exact value.
    MathematicalGate,
    /// Compared with another code only.
    ComparatorOnly,
    /// Fitted to data.
    Fit,
}

impl EvidenceClass {
    /// The results-file word.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::MathematicalGate => "MATHEMATICAL_GATE",
            Self::ComparatorOnly => "COMPARATOR_ONLY",
            Self::Fit => "FIT",
        }
    }
}

/// What stands behind an output: its evidence class, the gates a reader can re-run, the model
/// assumptions in force, and the rows of `docs/limitations.md` that bound it.
///
/// Every number of an output has its output's class: an output's numbers come from one chain of
/// computation under one set of gates, and a chain that mixed classes would state its weakest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Evidence {
    /// The class.
    pub class: EvidenceClass,
    /// The derivations and gate tests, by path in the repository.
    pub gates: &'static [&'static str],
    /// The model assumptions the numbers hold under, one sentence each.
    pub assumptions: &'static [&'static str],
    /// The rows of `docs/limitations.md` in force, each `docs/limitations.md#<id>` with the row's
    /// `<a id>` anchor.
    pub limitations: &'static [&'static str],
}

/// The library's source revision: the commit it was built from, or unknown (`build.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Revision {
    /// A git commit.
    Git {
        /// Its SHA-1, 40 lower-case hex digits.
        sha1: &'static str,
        /// Whether the workspace's sources differed from it when the build script last ran.
        modified: bool,
    },
    /// Neither a `cargo package` archive's `.cargo_vcs_info.json` nor a git checkout named one.
    Unknown,
}

impl Revision {
    /// The revision this library was built from.
    #[must_use]
    pub fn of_this_build() -> Self {
        let sha1 = env!("SPACELAB_SCENARIO_GIT_SHA1");
        match (sha1.is_empty(), env!("SPACELAB_SCENARIO_GIT_TREE")) {
            (false, "clean") => Self::Git {
                sha1,
                modified: false,
            },
            (false, "modified") => Self::Git {
                sha1,
                modified: true,
            },
            _ => Self::Unknown,
        }
    }
}

/// How the run moved the satellites: the settings of its integrator, or why it has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Integrator {
    /// Nothing was integrated numerically.
    None {
        /// Why, one sentence.
        reason: &'static str,
    },
}

/// A data file the run read (PROV's *used*): its role, its format, its digest, and the days it
/// covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputRecord {
    /// What the run used it for.
    pub role: &'static str,
    /// Its format.
    pub format: &'static str,
    /// SHA-256 of its bytes, as supplied.
    pub sha256: [u8; 32],
    /// Its first tabulated day, `(year, month, day)`.
    pub first_day: (i32, u8, u8),
    /// Its last tabulated day, predictions included.
    pub last_day: (i32, u8, u8),
    /// The last day its producer marks as observed rather than predicted; `None` if no day is.
    pub last_observed_day: Option<(i32, u8, u8)>,
}

/// The record of what produced a study (plan 20 Ф34.H).
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// SHA-256 of the scenario's canonical text.
    pub scenario_sha256: [u8; 32],
    /// The crate that ran it.
    pub library: &'static str,
    /// Its version.
    pub library_version: &'static str,
    /// Its source revision.
    pub library_revision: Revision,
    /// The scenario's epoch as a UTC label: the origin of every time in the results.
    pub epoch_utc: UtcDateTime,
    /// The leap-second table the run read: the day the IERS list was last updated, and the day it
    /// expires, `(year, month, day)`.
    pub leap_seconds: ((i32, u8, u8), (i32, u8, u8)),
    /// The Earth orientation source.
    pub earth_orientation: EarthOrientation,
    /// How the satellites were moved.
    pub integrator: Integrator,
    /// The data files the run read, in a fixed order; empty when it read none.
    pub inputs: Vec<InputRecord>,
}

/// One satellite's elements at the epoch, in SI.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteElements {
    /// Its name.
    pub name: String,
    /// `a`, m.
    pub semi_major_axis_m: Value,
    /// `e`.
    pub eccentricity: Value,
    /// `i`, rad.
    pub inclination_rad: Value,
    /// `Ω`, rad.
    pub raan_rad: Value,
    /// `ω`, rad.
    pub arg_of_pericenter_rad: Value,
    /// `ν`, rad.
    pub true_anomaly_rad: Value,
    /// The Keplerian period `2π/n`, s.
    pub period_s: Value,
}

/// Whether a ground point is a station or a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroundRole {
    /// A station.
    Station,
    /// A target.
    Target,
}

impl GroundRole {
    /// The results-file word.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Station => "STATION",
            Self::Target => "TARGET",
        }
    }
}

/// One window, an access window or an eclipse season or full-sun interval: seconds past the epoch
/// on the naive UTC coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowValue {
    /// When the satellite rises above the mask (the window opens), or the start of the study.
    pub rise_s: Value,
    /// When it sets below the mask (the window closes), or the end of the study.
    pub set_s: Value,
}

/// The access windows of one satellite over one ground point.
#[derive(Debug, Clone, PartialEq)]
pub struct PairWindows {
    /// The satellite's name.
    pub satellite: String,
    /// Station or target.
    pub role: GroundRole,
    /// The ground point's name.
    pub ground: String,
    /// The windows, in time order.
    pub windows: Vec<WindowValue>,
}

/// One window of a contact plan: a window at the lowest rate step that closes, and the data the
/// link carries in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactWindow {
    /// When the satellite rises above the lowest closing step's elevation, or the start of the
    /// study.
    pub rise_s: Value,
    /// When it sets below that elevation, or the end of the study.
    pub set_s: Value,
    /// The bits the link carries in this window, `Σ_k (R_k − R_{k−1}) D_k` over the time `D_k`
    /// inside it at or above each closing step's elevation (`spacelab_sensors::comms::data_volume`).
    pub volume_bits: Value,
}

/// The contact plan of one satellite over one station.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactPair {
    /// The satellite's name.
    pub satellite: String,
    /// The station's name.
    pub station: String,
    /// The elevation at which each rate step closes, rad, one per step that closes, in the
    /// request's order: the steps that close are the first ones, since the required `C/N₀` rises
    /// with the step and the margin with the elevation. The later steps never close.
    pub step_elevations_rad: Vec<Value>,
    /// The time at or above each closing step's elevation over the study, s, one per closing step.
    pub step_durations_s: Vec<Value>,
    /// The windows at the lowest closing step, in time order; none if no step closes.
    pub windows: Vec<ContactWindow>,
    /// The bits the link carries over the study.
    pub volume_bits: Value,
    /// The bits per day: the volume times `86400 / span`.
    pub volume_per_day_bits: Value,
}

/// One repeat cycle's figures of a long-run pair (`REPEAT` given).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongRunCycle {
    /// The ground point's longitude east of the track's ascending node at the start of the
    /// revolution the epoch falls in, rad: the library's ground offset, which matters modulo one
    /// slot `2π/Np`.
    pub ground_offset_rad: Value,
    /// The passes over one cycle of `Np` revolutions.
    pub passes_per_cycle: Value,
}

/// The long-run coverage statistics of one satellite over one ground point
/// (`spacelab_constellation::long_run_coverage`), with the inputs the runner gave the library.
#[derive(Debug, Clone, PartialEq)]
pub struct LongRunPair {
    /// The satellite's name.
    pub satellite: String,
    /// Station or target.
    pub role: GroundRole,
    /// The ground point's name.
    pub ground: String,
    /// The orbit plane's inclination to the ITRF equator at the epoch, rad.
    pub inclination_rad: Value,
    /// The ground point's geocentric latitude, rad.
    pub latitude_rad: Value,
    /// The footprint's Earth-central half-angle, rad.
    pub footprint_rad: Value,
    /// `κ = (ω⊕ − Ω̇)/u̇`, the node's westward drift against the Earth per radian of the argument of
    /// latitude.
    pub rate_ratio: Value,
    /// The draconitic period `2π/u̇`, s: one revolution of the argument of latitude.
    pub period_s: Value,
    /// The repeat cycle's figures, when the request names one.
    pub cycle: Option<LongRunCycle>,
    /// The fraction of time the ground point is covered.
    pub coverage: Value,
    /// Passes (entries into coverage) per revolution.
    pub passes_per_revolution: Value,
    /// The mean pass, revolutions; `None` without passes.
    pub mean_pass_rev: Option<Value>,
    /// The mean pass, s; `None` without passes.
    pub mean_pass_s: Option<Value>,
    /// The mean gap, revolutions; `None` without passes.
    pub mean_gap_rev: Option<Value>,
    /// The mean gap, s; `None` without passes.
    pub mean_gap_s: Option<Value>,
}

/// The access windows of one satellite to one zone.
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneWindows {
    /// The satellite's name.
    pub satellite: String,
    /// The zone's name.
    pub zone: String,
    /// The windows, in time order.
    pub windows: Vec<WindowValue>,
}

/// The minimum over all time of the distance between two satellites of one Walker shell.
#[derive(Debug, Clone, PartialEq)]
pub struct ShellSeparation {
    /// The shell's name.
    pub shell: String,
    /// The least angle between two position vectors, rad. The value is the enclosure's midpoint.
    pub angle_rad: Value,
    /// The least chord at the shell's radius, m. The value is the enclosure's midpoint.
    pub chord_m: Value,
    /// A plane offset whose pairs reach the minimum: 0 is two satellites of one plane.
    pub plane_offset: u32,
}

/// One satellite's footprint at the epoch: a cap on the sphere of radius WGS 84's `a`.
#[derive(Debug, Clone, PartialEq)]
pub struct Footprint {
    /// The satellite's name.
    pub satellite: String,
    /// The cap's Earth-central half-angle, rad.
    pub half_angle_rad: Value,
    /// The satellite's ITRF position at the epoch, `[x, y, z]` in m. The cap's centre is its
    /// direction; the k-fold areas do not depend on the frame, a rotation of the sphere.
    pub position_itrf_m: [Value; 3],
}

/// The k-fold coverage of the sphere by the footprints at the epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct KfoldCoverage {
    /// The sensor whose footprints these are.
    pub sensor: String,
    /// Each satellite's footprint, in satellite order.
    pub footprints: Vec<Footprint>,
    /// `at_least[k − 1]`: the area covered by at least `k` footprints, sr, for `k = 1 … n`.
    pub at_least_sr: Vec<Value>,
}

/// One sample of a ground track: geodetic coordinates on WGS 84.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackSample {
    /// Seconds past the epoch on the naive UTC coordinate.
    pub t_s: Value,
    /// Geodetic latitude, rad, in `[−π/2, π/2]`.
    pub latitude_rad: Value,
    /// Longitude, rad, in `[−π, π]`.
    pub longitude_rad: Value,
    /// Height above the ellipsoid, m.
    pub height_m: Value,
}

/// One satellite's ground track.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundTrack {
    /// The satellite's name.
    pub satellite: String,
    /// The samples, in time order.
    pub samples: Vec<TrackSample>,
}

/// One sample of a satellite's beta angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetaSample {
    /// Seconds past the epoch on the naive UTC coordinate.
    pub t_s: Value,
    /// β, rad, in `[−π/2, π/2]`: positive on the side of the orbit normal.
    pub beta_rad: Value,
}

/// One satellite's beta angle over the study.
#[derive(Debug, Clone, PartialEq)]
pub struct BetaTrack {
    /// The satellite's name.
    pub satellite: String,
    /// The samples, in time order.
    pub samples: Vec<BetaSample>,
}

/// One satellite's eclipse: at the epoch, and its seasons over the study.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteEclipse {
    /// The satellite's name.
    pub satellite: String,
    /// `β* = asin(R/r)`, rad: at and above it the cylinder casts no shadow on the orbit.
    pub critical_beta_rad: Value,
    /// β at the epoch, rad.
    pub beta_rad: Value,
    /// The fraction of a revolution in the cylinder's shadow at the epoch's β.
    pub fraction: Value,
    /// That fraction of a revolution, s.
    pub duration_s: Value,
    /// The fraction of a revolution in the umbra, the whole Sun hidden.
    pub umbra: Value,
    /// The fraction in the penumbra, some of the Sun hidden, the umbra included.
    pub penumbra: Value,
    /// The orbit mean of the hidden part of the Sun's disc, between the umbra and the penumbra.
    pub mean_shadow: Value,
    /// The intervals with `|β| ≤ β*`, on which every revolution has an eclipse, in time order.
    pub seasons: Vec<WindowValue>,
    /// The intervals between them: full sun on every revolution.
    pub full_sun: Vec<WindowValue>,
    /// The least `|β|` over the study, rad.
    pub least_beta_rad: Value,
    /// The longest eclipse over the study, s: the cylinder's at the least `|β|`.
    pub longest_eclipse_s: Value,
}

/// One revolution's power figures (`spacelab_propagation::power::PowerBudget`), each an
/// [`Kind::Enclosure`] whose ends take the umbra and the penumbra as sharp shadows (they coincide
/// under the cylinder), and whose value is its safe end for a budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RevolutionPower {
    /// The shadow's half-angle about the anti-Sun point, rad; the value is the upper end.
    pub eclipse_half_angle_rad: Value,
    /// The time in shadow per revolution, s; the value is the upper end.
    pub eclipse_duration_s: Value,
    /// The orbit-average incidence cosine; the value is the lower end.
    pub mean_cosine: Value,
    /// The array's mean electrical power over the revolution, W; the value is the lower end.
    pub mean_array_power_w: Value,
    /// The array's energy over the revolution, J; the value is the lower end.
    pub array_energy_j: Value,
    /// The battery's net gain over the revolution, J, positive when the array restores more than
    /// the load took; the value is the lower end.
    pub margin_j: Value,
    /// The energy drawn per revolution over the capacity; above 1 the battery cannot carry the
    /// load. The value is the upper end.
    pub depth_of_discharge: Value,
}

/// One satellite's power budget: at the epoch, a floor of its margin over the study, and at the worst
/// instant of the β scan.
#[derive(Debug, Clone, PartialEq)]
pub struct SatellitePower {
    /// The satellite's name.
    pub satellite: String,
    /// One turn of the argument of latitude, s: the revolution of every budget.
    pub period_s: Value,
    /// β at the epoch, rad.
    pub beta_rad: Value,
    /// The Sun's distance at the epoch, m.
    pub sun_distance_m: Value,
    /// The budget at the epoch.
    pub epoch: RevolutionPower,
    /// How many instants the β scan sampled: a ground track's, `0, step, …` and the end.
    pub samples: usize,
    /// Every β of the study is within this of a sampled β, rad: the rate bound of β times half
    /// the longest gap between samples.
    pub beta_net_radius_rad: Value,
    /// Every Sun's distance of the study is within this of the same sample's, m: the rate bound of
    /// the distance times that half gap.
    pub sun_distance_net_radius_m: Value,
    /// At or below the margin's lower end at every instant of the study, J: the least over the
    /// samples of `spacelab_propagation::power::margin_floor` on the two nets.
    pub study_margin_floor_j: Value,
    /// The worst sample's time, seconds past the epoch on the naive UTC coordinate: the least
    /// lower end of the margin, the first of equals.
    pub worst_t_s: Value,
    /// β at the worst sample, rad.
    pub worst_beta_rad: Value,
    /// The Sun's distance at the worst sample, m.
    pub worst_sun_distance_m: Value,
    /// The budget at the worst sample.
    pub worst: RevolutionPower,
}

/// One environment case of a thermal balance
/// (`spacelab_propagation::thermal::ThermalBalance`), each figure an [`Kind::Enclosure`] whose
/// lower end takes the lower albedo weight and the penumbra as dark, the upper end the upper weight
/// and the umbra. The value is the end the case reads: the upper end in the hot case and the lower
/// in the cold, except the time constant, whose value is the end belonging to that equilibrium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalCaseResult {
    /// The orbit mean of the flux the plate absorbs, W per m² of plate.
    pub mean_absorbed_flux_w_m2: Value,
    /// The orbit-average equilibrium temperature, K.
    pub equilibrium_k: Value,
    /// The node's time constant about the equilibrium, s; its lower end belongs to the upper
    /// equilibrium.
    pub time_constant_s: Value,
    /// The least temperature of the orbit-periodic solution, K.
    pub minimum_k: Value,
    /// The greatest temperature of the orbit-periodic solution, K.
    pub maximum_k: Value,
    /// The shooting's iterations, the greater of the two ends'.
    pub iterations: u32,
}

/// One satellite's thermal balance in the hot and the cold case.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteThermal {
    /// The satellite's name.
    pub satellite: String,
    /// One turn of the argument of latitude, s: the revolution of both cases.
    pub period_s: Value,
    /// The hot case.
    pub hot: ThermalCaseResult,
    /// The cold case.
    pub cold: ThermalCaseResult,
}

/// What an item of a Δv budget gives beside its Δv, by its kind.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DeltaVDetail {
    /// Nothing beside the Δv: an axis or a plane correction, a de-orbit burn, an impulse.
    None,
    /// A Hohmann transfer's two burns and its time.
    Hohmann {
        /// The burn at the starting radius, m/s.
        first_burn_m_s: Value,
        /// The burn at the final radius, m/s.
        second_burn_m_s: Value,
        /// Half the transfer ellipse's period, s.
        transfer_time_s: Value,
    },
    /// A plane-spreading drift.
    PlaneSpread {
        /// The drift orbit's semi-major axis, m.
        drift_semi_major_axis_m: Value,
        /// The time on the drift orbit, s.
        drift_time_s: Value,
    },
    /// A phasing orbit.
    Phasing {
        /// Its semi-major axis, m.
        semi_major_axis_m: Value,
        /// Its apsis opposite the burn point, m.
        other_apsis_m: Value,
        /// The time on it, its revolutions' periods, s.
        time_s: Value,
    },
    /// A Δv spent per unit time, over the item's duration.
    Rate {
        /// The rate, m/s per second.
        rate_m_s2: Value,
    },
    /// Edelbaum's spiral: the two circular speeds `√(µ/r)`.
    Edelbaum {
        /// The circular speed at the starting radius, m/s.
        from_speed_m_s: Value,
        /// The circular speed at the final radius, m/s.
        to_speed_m_s: Value,
    },
}

/// One item of a Δv budget.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaVItemResult {
    /// The item's name.
    pub name: String,
    /// Its `ITEM` keyword.
    pub item: &'static str,
    /// Its Δv before the margin, m/s.
    pub delta_v_m_s: Value,
    /// Its relative margin, as the scenario states it.
    pub margin: Value,
    /// What the item gives beside its Δv.
    pub detail: DeltaVDetail,
}

/// A Δv budget: each item, the total, and whether the total fits the capacity.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaVBudgetResult {
    /// The items, in the scenario's order.
    pub items: Vec<DeltaVItemResult>,
    /// `Σ (1 + margin)·Δv`, m/s, every sum and product rounded upward.
    pub total_m_s: Value,
    /// Whether the total is within the request's capacity; `None` when it states none.
    pub fits: Option<bool>,
}

/// An optical imager's design figures (`spacelab_sensors::design::optical`), each
/// [`Kind::Exact`]: those every satellite shares, then each satellite's.
#[derive(Debug, Clone, PartialEq)]
pub struct OpticalDesignResult {
    /// The pixel's angular size, the pitch over the focal length, rad.
    pub ifov_rad: Value,
    /// The diffraction cutoff `1/(λN)` in the focal plane, cycles per metre.
    pub cutoff_per_m: Value,
    /// The clear circular pupil's MTF at the request's frequency.
    pub mtf_diffraction: Value,
    /// The detector's box MTF.
    pub mtf_detector: Value,
    /// The linear smear's box MTF.
    pub mtf_smear: Value,
    /// The jitter's MTF.
    pub mtf_jitter: Value,
    /// The system MTF, `MtfChain::mtf`: the product of the four.
    pub mtf: Value,
    /// The axial pixel's signal, electrons.
    pub signal_electrons: Value,
    /// Its noise, electrons rms.
    pub noise_electrons: Value,
    /// The signal over the noise.
    pub snr: Value,
    /// One entry per satellite, in satellite order.
    pub satellites: Vec<SatelliteOptical>,
}

/// One satellite's optical figures at its altitude.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteOptical {
    /// The satellite's name.
    pub satellite: String,
    /// `a − R`, `R` WGS 84's equatorial radius, m.
    pub altitude_m: Value,
    /// The ground sample distance across the track at the boresight, m.
    pub gsd_cross_track_m: Value,
    /// The ground sample distance along the track at the boresight, m.
    pub gsd_along_track_m: Value,
    /// The slant range at the boresight, m.
    pub slant_range_m: Value,
    /// The incidence at the boresight's ground point, rad.
    pub incidence_rad: Value,
    /// The signed ground arc from the sub-satellite point to the swath's lower edge, m.
    pub swath_lower_edge_m: Value,
    /// The signed ground arc to its upper edge, m.
    pub swath_upper_edge_m: Value,
    /// The swath's width, m.
    pub swath_width_m: Value,
}

/// A SAR's design figures (`spacelab_sensors::design::sar`), each [`Kind::Exact`]: the
/// slant-range resolution every satellite shares, then each satellite's.
#[derive(Debug, Clone, PartialEq)]
pub struct SarDesignResult {
    /// `c/(2B)`, m.
    pub slant_range_resolution_m: Value,
    /// One entry per satellite, in satellite order.
    pub satellites: Vec<SatelliteSar>,
}

/// One satellite's SAR figures at its altitude and speed.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteSar {
    /// The satellite's name.
    pub satellite: String,
    /// `a − R`, `R` WGS 84's equatorial radius, m.
    pub altitude_m: Value,
    /// The circular speed `√(GM/a)`, m/s.
    pub platform_speed_m_s: Value,
    /// The ground-range resolution at the request's look, m.
    pub ground_range_resolution_m: Value,
    /// The stripmap azimuth resolution, m.
    pub azimuth_resolution_m: Value,
    /// The Doppler bandwidth of the beam `λ/L_a`, Hz.
    pub doppler_bandwidth_hz: Value,
    /// The noise-equivalent sigma zero, linear.
    pub nesz: Value,
    /// `σ⁰/NESZ`, linear; `None` when there is no noise and the ratio is unbounded.
    pub target_snr: Option<Value>,
    /// The swath's echo onset `t_n` after the pulse's leading edge, s.
    pub echo_onset_s: Value,
    /// The end of the echo's reception `t_f + τ`, s.
    pub reception_close_s: Value,
    /// The nadir echo's onset `t_h`, s.
    pub nadir_onset_s: Value,
    /// Where the echo falls in the pulse train at the request's PRF.
    pub timing: SarTiming,
}

/// Where a swath's echo falls in the pulse train (`spacelab_sensors::design::sar::Timing`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum SarTiming {
    /// Between two pulses and clear of every nadir echo.
    Clear {
        /// Pulses transmitted between a pulse and the start of its echo.
        pulses_in_flight: u32,
        /// The PRFs, Hz, at which the echo falls between the same two pulses
        /// (`PulseTiming::echo_band`); `None` if the library gives no band.
        prf_band_hz: Option<(Value, Value)>,
    },
    /// A transmitted pulse falls inside the echo window.
    TransmitInWindow,
    /// The nadir echo of the pulse `pulses_back` pulses before the echo's own falls inside it.
    NadirInWindow {
        /// How many pulses before the echo's own pulse.
        pulses_back: u32,
    },
}

/// A collision exposure (`spacelab_estimation::exposure`): the flux table's cumulative probability
/// and its verdict, the miss distance that reaches the manoeuvre threshold, and each satellite's
/// workload from the catalogue.
#[derive(Debug, Clone, PartialEq)]
pub struct CollisionRiskResult {
    /// The expected number of impacts `Σ F·A·Δt`, every product and sum rounded upward.
    pub expected_impacts: Value,
    /// `1 − e^{−λ}` of that exposure, widened upward: it errs high.
    pub probability: Value,
    /// Whether the probability is below the request's limit.
    pub below_limit: bool,
    /// Where the boundary of the miss distances whose conjunction probability reaches the
    /// threshold lies, m: an enclosure whose value is its upper end.
    pub miss_distance_m: Value,
    /// The element sets the catalogue holds.
    pub catalogue_objects: usize,
    /// One entry per satellite, in satellite order.
    pub satellites: Vec<SatelliteCollision>,
}

/// One satellite's shell of the catalogue and its workload there.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteCollision {
    /// The satellite's name.
    pub satellite: String,
    /// The shell's inner radius `a − w`, m.
    pub shell_inner_m: Value,
    /// Its outer radius `a + w`, m.
    pub shell_outer_m: Value,
    /// The catalogue's objects the shell holds on average.
    pub objects_in_shell: Value,
    /// Their time-averaged number density in the shell, per m³.
    pub spatial_density_per_m3: Value,
    /// The isotropic mean relative speed `(4/π)√(GM/a)`, m/s.
    pub relative_speed_m_s: Value,
    /// The encounter rate at the hard body's cross-section `πR²`, per s, rounded upward.
    pub collision_rate_per_s: Value,
    /// The rate of conjunctions that reach the manoeuvre threshold, per s: an enclosure of the
    /// encounter rates at the miss distance's two ends, whose value is its upper end.
    pub manoeuvre_rate_per_s: Value,
}

/// A lifetime screening (`spacelab_propagation::lifetime_screening`): the sweep's starts, what
/// became of each member, and each rule's window and verdict. A screening, never a certificate
/// (D-48).
#[derive(Debug, Clone, PartialEq)]
pub struct LifetimeResult {
    /// The forecast the members ran under, `None` for the measured history or the test atmosphere.
    pub forecast: Option<LifetimeForecastResult>,
    /// Each start's offset from `FIRST_START`, s, in the sweep's order.
    pub start_offsets_s: Vec<Value>,
    /// The re-entry epochs of the members that re-entered, s from each one's own start, ascending:
    /// each a bisection root within the request's tolerance. One member per start, or under a
    /// forecast one per start and past cycle.
    pub lifetimes_s: Vec<Value>,
    /// The members still up at the horizon.
    pub survivors: usize,
    /// The members whose propagation broke down above the re-entry altitude.
    pub unresolved: usize,
    /// One screening per rule, in the request's order.
    pub screenings: Vec<RuleScreening>,
}

/// The analog-cycle forecast a lifetime screening ran under (`FORECAST = ANALOG_CYCLES`): where it
/// stands, the past cycles its members are drawn from, and the persistence baseline.
#[derive(Debug, Clone, PartialEq)]
pub struct LifetimeForecastResult {
    /// The history's last observed day, 00:00 UTC, s from the study's epoch: the present the
    /// forecast stands on.
    pub present_s: Value,
    /// The e-folding time of each analog's flux ratio, s.
    pub relaxation_s: Value,
    /// The past cycles the members are drawn from, oldest first.
    pub cycles: Vec<AnalogCycle>,
    /// The persistence baseline's re-entry epochs, s from each start, ascending: each a bisection
    /// root within the request's tolerance.
    pub persistence_lifetimes_s: Vec<Value>,
    /// The persistence members still up at the horizon.
    pub persistence_survivors: usize,
    /// The persistence members whose propagation broke down above the re-entry altitude.
    pub persistence_unresolved: usize,
}

/// One past solar cycle of an analog-cycle forecast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalogCycle {
    /// The cycle's minimum, 00:00 UTC of its day, s from the study's epoch.
    pub minimum_s: Value,
    /// How far back its members read the history: the history's last minimum less this one, s.
    pub shift_s: Value,
    /// The 81-day trailing flux mean at the present over the one `shift_s` before it.
    pub ratio: Value,
}

/// One rule's screening of a sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuleScreening {
    /// The rule.
    pub rule: LifetimeRule,
    /// The percentile of ESSB-ST-U-007 6.2 g read for the end-of-life eccentricity, a fraction.
    pub percentile: Value,
    /// The conformal window around that percentile.
    pub window: LifetimeWindow,
    /// The verdict.
    pub verdict: ScreeningVerdict,
}

/// The conformal window of a screening.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LifetimeWindow {
    /// `[T e^{−r}, T e^{r}]`, s: an enclosure whose value is the percentile's lifetime `T`.
    Bounded(Value),
    /// `T e^{−r}` and `T e^{r}`, s, with `T` the percentile's lifetime over the members of a
    /// forecast: each end sampled, because `T` is one member of a sample of past cycles.
    Sampled {
        /// The lower end, s.
        lower_s: Value,
        /// The upper end, s.
        upper_s: Value,
    },
    /// The percentile lies past the horizon: the lifetime exceeds it, and the window is
    /// `[horizon·e^{−r}, ∞)`; its lower end, s.
    Censored {
        /// The window's lower end, s.
        lower_s: Value,
    },
    /// The sweep does not determine the percentile: no window.
    None,
}

/// What a lifetime window says against one rule. A screening, never a certificate (D-48).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScreeningVerdict {
    /// The whole window is under the limit.
    Pass,
    /// The whole window is over the limit.
    Fail,
    /// The window holds the limit, or the limit's own spread of a leap day a year.
    Straddles,
    /// The rule's text sets no number.
    NoLimit,
    /// A member's propagation broke down, so the percentile is not known.
    UnresolvedMembers,
    /// The sweep has no members.
    EmptySweep,
}

impl ScreeningVerdict {
    /// The results-file word: every one says it is a screening.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Pass => "SCREENING_PASS",
            Self::Fail => "SCREENING_FAIL",
            Self::Straddles => "SCREENING_UNDETERMINED_STRADDLES",
            Self::NoLimit => "SCREENING_UNDETERMINED_NO_LIMIT",
            Self::UnresolvedMembers => "SCREENING_UNDETERMINED_UNRESOLVED_MEMBERS",
            Self::EmptySweep => "SCREENING_UNDETERMINED_EMPTY_SWEEP",
        }
    }
}

/// An output's numbers.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Payload {
    /// [`Request::Orbits`].
    Orbits(Vec<SatelliteElements>),
    /// [`Request::AccessWindows`].
    AccessWindows(Vec<PairWindows>),
    /// [`Request::KfoldCoverage`].
    KfoldCoverage(KfoldCoverage),
    /// [`Request::ZoneAccess`].
    ZoneAccess(Vec<ZoneWindows>),
    /// [`Request::MinimumSeparation`]: one entry per Walker shell, in the scenario's order.
    MinimumSeparation(Vec<ShellSeparation>),
    /// [`Request::GroundTrack`]: one track per satellite, in satellite order.
    GroundTrack(Vec<GroundTrack>),
    /// [`Request::BetaAngle`]: one series per satellite, in satellite order.
    BetaAngle(Vec<BetaTrack>),
    /// [`Request::Eclipse`]: one entry per satellite, in satellite order.
    Eclipse(Vec<SatelliteEclipse>),
    /// [`Request::PowerBudget`]: one entry per satellite, in satellite order.
    PowerBudget(Vec<SatellitePower>),
    /// [`Request::ThermalBalance`]: one entry per satellite, in satellite order.
    ThermalBalance(Vec<SatelliteThermal>),
    /// [`Request::DeltaVBudget`].
    DeltaVBudget(DeltaVBudgetResult),
    /// [`Request::OpticalDesign`], boxed: its shared figures make it the largest payload.
    OpticalDesign(Box<OpticalDesignResult>),
    /// [`Request::SarDesign`].
    SarDesign(SarDesignResult),
    /// [`Request::CollisionRisk`].
    CollisionRisk(CollisionRiskResult),
    /// [`Request::ContactPlan`]: one entry per satellite and station, satellite by satellite.
    ContactPlan(Vec<ContactPair>),
    /// [`Request::LongRunCoverage`]: one entry per satellite and ground point, satellite by
    /// satellite, the stations before the targets.
    LongRunCoverage(Vec<LongRunPair>),
    /// [`Request::Lifetime`].
    Lifetime(LifetimeResult),
}

/// Why an output was refused at run time. A refused output has no numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Refusal {
    /// The leap-second table or the calendar cannot place an instant of the study.
    Time {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// The celestial-pole series does not cover an instant of the study.
    Frame {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// The Earth orientation series does not cover an instant of the study, or has a hole there.
    EarthOrientation {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// A footprint is not a cap smaller than the sphere: the satellite is not above the reference
    /// sphere.
    Footprint {
        /// The satellite's index in the study's order.
        satellite: usize,
    },
    /// The zone's geometry is refused (`spacelab::zone::Zone::new`): an edge whose geodesic is not
    /// unique, or edges that cross.
    Zone {
        /// The zone's index in the scenario's order.
        zone: usize,
    },
    /// At an instant of a zone scan the satellite is not above the ellipsoid, where a zone's
    /// elevation has more than its two extremes; or, on a ground track, it is so near the
    /// geocentre that it has no geodetic coordinates.
    BelowSurface {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// A Walker shell has fewer than two satellites, so no pair to separate.
    NoPair {
        /// The shell's index in the scenario's order.
        walker: usize,
    },
    /// An output that needs a circular orbit met a satellite with `e > 0`; `e = 0` is circular, as
    /// every Walker satellite is.
    NotCircular {
        /// The satellite's index in the study's order.
        satellite: usize,
    },
    /// An instant of the study is more than a Julian century from J2000, where the analytic Sun
    /// (`spacelab_propagation::ephemeris::AnalyticSun`) was not measured.
    SunSpan {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// The library refused an input as outside its domain.
    Domain {
        /// The satellite's, or the item's, index in the output's order.
        index: usize,
        /// What was refused: the library error's name in upper case, e.g. `BAD_RADIUS`.
        quantity: &'static str,
    },
    /// An iteration of the library did not meet its tolerance, or its integrator gave up.
    NoConvergence {
        /// The satellite's, or the item's, index in the output's order.
        index: usize,
    },
    /// A line of sight misses the Earth, or grazes it where the figure needs a crossing.
    BeyondLimb {
        /// The satellite's index in the study's order.
        satellite: usize,
        /// The look off nadir, rad.
        look_angle_rad: f64,
        /// The limb's look off nadir from that satellite, `asin(R/a)`, rad.
        limb_rad: f64,
    },
    /// Signal and noise are both zero, so their ratio has no value.
    NoSignal,
    /// The measured space-weather history does not cover an instant a decay would read.
    SpaceWeather {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// No past solar cycle the space-weather history names places every start's span, shifted to
    /// the same phase, inside the measured history: a forecast has no member to draw.
    NoAnalogCycle {
        /// The sweep's first start, seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
}

impl Refusal {
    /// The refusal's keyword, as the results text, the exports and the report write it: one
    /// spelling for every writer, so none depends on `Debug`.
    #[must_use]
    pub const fn keyword(&self) -> &'static str {
        match self {
            Self::Time { .. } => "TIME",
            Self::Frame { .. } => "FRAME",
            Self::EarthOrientation { .. } => "EARTH_ORIENTATION",
            Self::Footprint { .. } => "FOOTPRINT",
            Self::Zone { .. } => "ZONE",
            Self::BelowSurface { .. } => "BELOW_SURFACE",
            Self::NoPair { .. } => "NO_PAIR",
            Self::NotCircular { .. } => "NOT_CIRCULAR",
            Self::SunSpan { .. } => "SUN_SPAN",
            Self::Domain { .. } => "DOMAIN",
            Self::NoConvergence { .. } => "NO_CONVERGENCE",
            Self::BeyondLimb { .. } => "BEYOND_LIMB",
            Self::NoSignal => "NO_SIGNAL",
            Self::SpaceWeather { .. } => "SPACE_WEATHER",
            Self::NoAnalogCycle { .. } => "NO_ANALOG_CYCLE",
        }
    }
}

/// What became of one requested output.
///
/// A variant that carries numbers carries their [`Evidence`] beside them, so a number without an
/// evidence class cannot be built, let alone written.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Status {
    /// Computed.
    Done {
        /// The evidence behind the numbers.
        evidence: Evidence,
        /// The numbers.
        payload: Payload,
    },
    /// The format admits it and this version of the runner does not compute it. No numbers.
    NotYetSupported {
        /// What is missing, one sentence.
        reason: &'static str,
    },
    /// Computed and refused.
    Refused {
        /// The evidence behind the computation that refused.
        evidence: Evidence,
        /// Why, and where.
        refusal: Refusal,
    },
}

/// One requested output and what became of it.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputResult {
    /// The request, as the scenario states it.
    pub request: Request,
    /// What became of it.
    pub status: Status,
}

/// A study's results.
#[derive(Debug, Clone, PartialEq)]
pub struct Study {
    /// What produced them.
    pub record: Record,
    /// One per requested output, in the scenario's order.
    pub outputs: Vec<OutputResult>,
}

struct Out(String);

impl Out {
    fn line(&mut self, keyword: &str, value: &str) {
        // Writing into a String is infallible.
        let _ = writeln!(self.0, "{keyword} = {value}");
    }

    /// `KEYWORD = [labels] value KIND [parameters] [unit]`.
    fn value(&mut self, keyword: &str, labels: &str, v: Value, unit: Option<&str>) {
        let mut text = String::new();
        if !labels.is_empty() {
            text.push_str(labels);
            text.push(' ');
        }
        text.push_str(&format_real(v.value));
        match v.kind {
            Kind::Exact => text.push_str(" EXACT"),
            Kind::Enclosure { lower, upper } => {
                let _ = write!(
                    text,
                    " ENCLOSURE {} {}",
                    format_real(lower),
                    format_real(upper)
                );
            }
            Kind::Sampled { error } => {
                let _ = write!(text, " SAMPLED {}", format_real(error));
            }
            Kind::Estimate { tolerance } => {
                let _ = write!(text, " ESTIMATE {}", format_real(tolerance));
            }
        }
        if let Some(u) = unit {
            let _ = write!(text, " [{u}]");
        }
        self.line(keyword, &text);
    }
}

fn date((y, m, d): (i32, u8, u8)) -> String {
    format!("{y:04}-{m:02}-{d:02}")
}

/// The results as text: a header holding the [`Record`], then one block per output.
///
/// ```
/// use spacelab_scenario::{parse_scenario, run, write_results};
///
/// let scenario = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = One orbit
/// EPOCH = 2026-01-01T00:00:00
/// TIME_SYSTEM = UTC
/// DURATION = 60 [s]
/// FORCE_MODEL = TWO_BODY
/// GM = 398600.4418 [km**3/s**2]
/// EARTH_ORIENTATION = NONE
///
/// ORBIT_START
/// NAME = SAT-A
/// SEMI_MAJOR_AXIS = 7000 [km]
/// ECCENTRICITY = 0
/// INCLINATION = 0 [deg]
/// RA_OF_ASC_NODE = 0 [deg]
/// ARG_OF_PERICENTER = 0 [deg]
/// TRUE_ANOMALY = 0 [deg]
/// ORBIT_STOP
///
/// OUTPUT_START
/// TYPE = ORBITS
/// OUTPUT_STOP
/// ",
/// )?;
/// let text = write_results(&run(&scenario)?);
/// assert!(text.starts_with("SCENARIO_RESULTS_VERS = 1.0\nSCENARIO_SHA256 = "));
/// // Each number carries its kind and its unit on its own line.
/// assert!(text.contains("\nSEMI_MAJOR_AXIS = 7000000 EXACT [m]\n"));
/// Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub fn write_results(study: &Study) -> String {
    let mut out = Out(String::new());
    let r = &study.record;
    out.line(RESULTS_VERSION_KEYWORD, crate::model::FORMAT_VERSION);
    out.line("SCENARIO_SHA256", &crate::digest::hex(&r.scenario_sha256));
    out.line("LIBRARY", r.library);
    out.line("LIBRARY_VERSION", r.library_version);
    match r.library_revision {
        Revision::Git { sha1, modified } => {
            out.line("LIBRARY_REVISION", sha1);
            out.line("LIBRARY_TREE", if modified { "MODIFIED" } else { "CLEAN" });
        }
        Revision::Unknown => {
            out.line("LIBRARY_REVISION", "UNKNOWN");
            out.line("LIBRARY_TREE", "UNKNOWN");
        }
    }
    let mut epoch = String::new();
    kvn::write_epoch(&mut epoch, r.epoch_utc);
    out.line("EPOCH_UTC", &epoch);
    out.line("LEAP_SECONDS_UPDATED", &date(r.leap_seconds.0));
    out.line("LEAP_SECONDS_EXPIRES", &date(r.leap_seconds.1));
    out.line("EARTH_ORIENTATION", r.earth_orientation.keyword());
    match r.integrator {
        Integrator::None { reason } => {
            out.line("INTEGRATOR", "NONE");
            out.line("INTEGRATOR_REASON", reason);
        }
    }
    for i in &r.inputs {
        out.0.push_str("\nINPUT_START\n");
        out.line("ROLE", i.role);
        out.line("FORMAT", i.format);
        out.line("SHA256", &crate::digest::hex(&i.sha256));
        out.line("FIRST_DAY", &date(i.first_day));
        out.line("LAST_DAY", &date(i.last_day));
        out.line(
            "LAST_OBSERVED_DAY",
            &i.last_observed_day.map_or_else(|| "NONE".to_owned(), date),
        );
        out.0.push_str("INPUT_STOP\n");
    }

    for o in &study.outputs {
        out.0.push_str("\nOUTPUT_START\n");
        out.line("TYPE", o.request.keyword());
        match &o.status {
            Status::NotYetSupported { reason } => {
                out.line("STATUS", "NOT_YET_SUPPORTED");
                out.line("REASON", reason);
            }
            Status::Refused { evidence, refusal } => {
                evidence_lines(&mut out, evidence);
                out.line("STATUS", "REFUSED");
                out.line("REASON", refusal.keyword());
                match *refusal {
                    Refusal::Time { at_s }
                    | Refusal::Frame { at_s }
                    | Refusal::EarthOrientation { at_s }
                    | Refusal::BelowSurface { at_s }
                    | Refusal::SunSpan { at_s }
                    | Refusal::SpaceWeather { at_s }
                    | Refusal::NoAnalogCycle { at_s } => {
                        out.value("AT", "", Value::exact(at_s), Some("s"));
                    }
                    Refusal::Footprint { satellite } | Refusal::NotCircular { satellite } => {
                        out.line("SATELLITE_INDEX", &satellite.to_string());
                    }
                    Refusal::Zone { zone } => out.line("ZONE_INDEX", &zone.to_string()),
                    Refusal::NoPair { walker } => out.line("WALKER_INDEX", &walker.to_string()),
                    Refusal::Domain { index, quantity } => {
                        out.line("INDEX", &index.to_string());
                        out.line("QUANTITY", quantity);
                    }
                    Refusal::NoConvergence { index } => out.line("INDEX", &index.to_string()),
                    Refusal::BeyondLimb {
                        satellite,
                        look_angle_rad,
                        limb_rad,
                    } => {
                        out.line("SATELLITE_INDEX", &satellite.to_string());
                        out.value("LOOK_ANGLE", "", Value::exact(look_angle_rad), Some("rad"));
                        out.value("LIMB", "", Value::exact(limb_rad), Some("rad"));
                    }
                    Refusal::NoSignal => {}
                }
            }
            Status::Done { evidence, payload } => {
                evidence_lines(&mut out, evidence);
                out.line("STATUS", "DONE");
                payload_lines(&mut out, payload);
            }
        }
        out.0.push_str("OUTPUT_STOP\n");
    }
    out.0
}

fn evidence_lines(out: &mut Out, e: &Evidence) {
    out.line("EVIDENCE", e.class.keyword());
    for g in e.gates {
        out.line("GATE", g);
    }
    for a in e.assumptions {
        out.line("ASSUMPTION", a);
    }
    for l in e.limitations {
        out.line("LIMITATION", l);
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per payload: a table of keywords, not logic"
)]
fn payload_lines(out: &mut Out, payload: &Payload) {
    match payload {
        Payload::Orbits(satellites) => {
            for s in satellites {
                out.line("SATELLITE", &s.name);
                out.value("SEMI_MAJOR_AXIS", "", s.semi_major_axis_m, Some("m"));
                out.value("ECCENTRICITY", "", s.eccentricity, None);
                out.value("INCLINATION", "", s.inclination_rad, Some("rad"));
                out.value("RA_OF_ASC_NODE", "", s.raan_rad, Some("rad"));
                out.value(
                    "ARG_OF_PERICENTER",
                    "",
                    s.arg_of_pericenter_rad,
                    Some("rad"),
                );
                out.value("TRUE_ANOMALY", "", s.true_anomaly_rad, Some("rad"));
                out.value("PERIOD", "", s.period_s, Some("s"));
            }
        }
        Payload::AccessWindows(pairs) => {
            for p in pairs {
                out.line(
                    "PAIR",
                    &format!("{} {} {}", p.satellite, p.role.keyword(), p.ground),
                );
                window_lines(out, WINDOW_KEYS, &p.windows);
            }
        }
        Payload::ZoneAccess(pairs) => {
            for p in pairs {
                out.line("PAIR", &format!("{} ZONE {}", p.satellite, p.zone));
                window_lines(out, WINDOW_KEYS, &p.windows);
            }
        }
        Payload::MinimumSeparation(shells) => {
            for s in shells {
                out.line("SHELL", &s.shell);
                out.value("MIN_ANGLE", "", s.angle_rad, Some("rad"));
                out.value("MIN_CHORD", "", s.chord_m, Some("m"));
                out.value(
                    "PLANE_OFFSET",
                    "",
                    Value::exact(f64::from(s.plane_offset)),
                    None,
                );
            }
        }
        Payload::GroundTrack(tracks) => {
            for track in tracks {
                out.line("SATELLITE", &track.satellite);
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a sample count is far below 2^53"
                )]
                let count = track.samples.len() as f64;
                out.value("SAMPLE_COUNT", "", Value::exact(count), None);
                for s in &track.samples {
                    out.value("TIME", "", s.t_s, Some("s"));
                    out.value("LATITUDE", "", s.latitude_rad, Some("rad"));
                    out.value("LONGITUDE", "", s.longitude_rad, Some("rad"));
                    out.value("HEIGHT", "", s.height_m, Some("m"));
                }
            }
        }
        Payload::BetaAngle(tracks) => {
            for track in tracks {
                out.line("SATELLITE", &track.satellite);
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a sample count is far below 2^53"
                )]
                let count = track.samples.len() as f64;
                out.value("SAMPLE_COUNT", "", Value::exact(count), None);
                for s in &track.samples {
                    out.value("TIME", "", s.t_s, Some("s"));
                    out.value("BETA", "", s.beta_rad, Some("rad"));
                }
            }
        }
        Payload::Eclipse(satellites) => {
            for e in satellites {
                eclipse_lines(out, e);
            }
        }
        Payload::PowerBudget(satellites) => {
            for p in satellites {
                power_lines(out, p);
            }
        }
        Payload::ThermalBalance(satellites) => {
            for t in satellites {
                out.line("SATELLITE", &t.satellite);
                out.value("PERIOD", "", t.period_s, Some("s"));
                thermal_case_lines(out, "HOT_", &t.hot);
                thermal_case_lines(out, "COLD_", &t.cold);
            }
        }
        Payload::DeltaVBudget(b) => delta_v_lines(out, b),
        Payload::OpticalDesign(d) => optical_lines(out, d),
        Payload::SarDesign(d) => sar_lines(out, d),
        Payload::CollisionRisk(c) => collision_lines(out, c),
        Payload::ContactPlan(pairs) => contact_lines(out, pairs),
        Payload::LongRunCoverage(pairs) => long_run_lines(out, pairs),
        Payload::Lifetime(l) => lifetime_lines(out, l),
        Payload::KfoldCoverage(k) => {
            out.line("SENSOR", &k.sensor);
            for f in &k.footprints {
                out.value("FOOTPRINT", &f.satellite, f.half_angle_rad, Some("rad"));
                for (keyword, v) in ["POSITION_X", "POSITION_Y", "POSITION_Z"]
                    .into_iter()
                    .zip(f.position_itrf_m)
                {
                    out.value(keyword, &f.satellite, v, Some("m"));
                }
            }
            for (i, v) in k.at_least_sr.iter().enumerate() {
                out.value("AREA_AT_LEAST", &(i + 1).to_string(), *v, Some("sr"));
            }
        }
    }
}

/// One satellite's eclipse lines: the values at the epoch, then its seasons and full-sun intervals,
/// then the least β and the longest eclipse over the study.
fn eclipse_lines(out: &mut Out, e: &SatelliteEclipse) {
    out.line("SATELLITE", &e.satellite);
    out.value("CRITICAL_BETA", "", e.critical_beta_rad, Some("rad"));
    out.value("BETA", "", e.beta_rad, Some("rad"));
    out.value("FRACTION", "", e.fraction, None);
    out.value("DURATION", "", e.duration_s, Some("s"));
    out.value("UMBRA", "", e.umbra, None);
    out.value("PENUMBRA", "", e.penumbra, None);
    out.value("MEAN_SHADOW", "", e.mean_shadow, None);
    window_lines(
        out,
        ["SEASON_COUNT", "SEASON_START", "SEASON_END"],
        &e.seasons,
    );
    window_lines(
        out,
        ["FULL_SUN_COUNT", "FULL_SUN_START", "FULL_SUN_END"],
        &e.full_sun,
    );
    out.value("LEAST_BETA", "", e.least_beta_rad, Some("rad"));
    out.value("LONGEST_ECLIPSE", "", e.longest_eclipse_s, Some("s"));
}

/// One satellite's power lines: the revolution, the budget at the epoch, then the β scan, the floor
/// of the margin over the study and the budget at the scan's worst sample.
fn power_lines(out: &mut Out, p: &SatellitePower) {
    out.line("SATELLITE", &p.satellite);
    out.value("PERIOD", "", p.period_s, Some("s"));
    out.value("BETA", "", p.beta_rad, Some("rad"));
    out.value("SUN_DISTANCE", "", p.sun_distance_m, Some("m"));
    revolution_lines(out, "", &p.epoch);
    #[allow(
        clippy::cast_precision_loss,
        reason = "a sample count is far below 2^53"
    )]
    let count = p.samples as f64;
    out.value("SAMPLE_COUNT", "", Value::exact(count), None);
    out.value("BETA_NET_RADIUS", "", p.beta_net_radius_rad, Some("rad"));
    out.value(
        "SUN_DISTANCE_NET_RADIUS",
        "",
        p.sun_distance_net_radius_m,
        Some("m"),
    );
    out.value("STUDY_MARGIN_FLOOR", "", p.study_margin_floor_j, Some("J"));
    out.value("WORST_TIME", "", p.worst_t_s, Some("s"));
    out.value("WORST_BETA", "", p.worst_beta_rad, Some("rad"));
    out.value("WORST_SUN_DISTANCE", "", p.worst_sun_distance_m, Some("m"));
    revolution_lines(out, "WORST_", &p.worst);
}

/// A revolution's seven power figures, each keyword after `prefix`.
fn revolution_lines(out: &mut Out, prefix: &str, r: &RevolutionPower) {
    for (keyword, v, unit) in [
        ("ECLIPSE_HALF_ANGLE", r.eclipse_half_angle_rad, Some("rad")),
        ("ECLIPSE_DURATION", r.eclipse_duration_s, Some("s")),
        ("MEAN_COSINE", r.mean_cosine, None),
        ("MEAN_ARRAY_POWER", r.mean_array_power_w, Some("W")),
        ("ARRAY_ENERGY", r.array_energy_j, Some("J")),
        ("MARGIN", r.margin_j, Some("J")),
        ("DEPTH_OF_DISCHARGE", r.depth_of_discharge, None),
    ] {
        out.value(&format!("{prefix}{keyword}"), "", v, unit);
    }
}

/// A thermal case's figures, each keyword after `prefix`.
fn thermal_case_lines(out: &mut Out, prefix: &str, c: &ThermalCaseResult) {
    for (keyword, v, unit) in [
        (
            "MEAN_ABSORBED_FLUX",
            c.mean_absorbed_flux_w_m2,
            Some("W/m**2"),
        ),
        ("EQUILIBRIUM", c.equilibrium_k, Some("K")),
        ("TIME_CONSTANT", c.time_constant_s, Some("s")),
        ("MINIMUM", c.minimum_k, Some("K")),
        ("MAXIMUM", c.maximum_k, Some("K")),
    ] {
        out.value(&format!("{prefix}{keyword}"), "", v, unit);
    }
    out.value(
        &format!("{prefix}ITERATIONS"),
        "",
        Value::exact(f64::from(c.iterations)),
        None,
    );
}

/// A Δv budget's lines: each item's name and kind, its Δv, its margin and its detail, then the
/// total and, when a capacity is given, the verdict.
fn delta_v_lines(out: &mut Out, b: &DeltaVBudgetResult) {
    for item in &b.items {
        out.line("ITEM", &format!("{} {}", item.name, item.item));
        out.value("DELTA_V", "", item.delta_v_m_s, Some("m/s"));
        out.value("MARGIN", "", item.margin, None);
        let detail: &[(&str, Value, Option<&str>)] = match item.detail {
            DeltaVDetail::None => &[],
            DeltaVDetail::Hohmann {
                first_burn_m_s,
                second_burn_m_s,
                transfer_time_s,
            } => &[
                ("FIRST_BURN", first_burn_m_s, Some("m/s")),
                ("SECOND_BURN", second_burn_m_s, Some("m/s")),
                ("TRANSFER_TIME", transfer_time_s, Some("s")),
            ],
            DeltaVDetail::PlaneSpread {
                drift_semi_major_axis_m,
                drift_time_s,
            } => &[
                ("DRIFT_SEMI_MAJOR_AXIS", drift_semi_major_axis_m, Some("m")),
                ("DRIFT_TIME", drift_time_s, Some("s")),
            ],
            DeltaVDetail::Phasing {
                semi_major_axis_m,
                other_apsis_m,
                time_s,
            } => &[
                ("PHASING_SEMI_MAJOR_AXIS", semi_major_axis_m, Some("m")),
                ("OTHER_APSIS", other_apsis_m, Some("m")),
                ("PHASING_TIME", time_s, Some("s")),
            ],
            DeltaVDetail::Rate { rate_m_s2 } => &[("RATE", rate_m_s2, Some("m/s**2"))],
            DeltaVDetail::Edelbaum {
                from_speed_m_s,
                to_speed_m_s,
            } => &[
                ("FROM_SPEED", from_speed_m_s, Some("m/s")),
                ("TO_SPEED", to_speed_m_s, Some("m/s")),
            ],
        };
        for &(keyword, v, unit) in detail {
            out.value(keyword, "", v, unit);
        }
    }
    out.value("TOTAL", "", b.total_m_s, Some("m/s"));
    if let Some(fits) = b.fits {
        out.line("FITS", if fits { "YES" } else { "NO" });
    }
}

/// A collision exposure's lines: the flux table's exposure, probability and verdict, the miss
/// distance, the catalogue's size, then each satellite's shell and rates.
fn collision_lines(out: &mut Out, c: &CollisionRiskResult) {
    out.value("EXPECTED_IMPACTS", "", c.expected_impacts, None);
    out.value("PROBABILITY", "", c.probability, None);
    out.line("VERDICT", if c.below_limit { "BELOW" } else { "NOT_BELOW" });
    out.value("MISS_DISTANCE", "", c.miss_distance_m, Some("m"));
    #[expect(
        clippy::cast_precision_loss,
        reason = "a catalogue's size is far below 2^53"
    )]
    let count = c.catalogue_objects as f64;
    out.value("CATALOGUE_OBJECTS", "", Value::exact(count), None);
    for x in &c.satellites {
        out.line("SATELLITE", &x.satellite);
        for (keyword, v, unit) in [
            ("SHELL_INNER", x.shell_inner_m, Some("m")),
            ("SHELL_OUTER", x.shell_outer_m, Some("m")),
            ("OBJECTS_IN_SHELL", x.objects_in_shell, None),
            ("SPATIAL_DENSITY", x.spatial_density_per_m3, Some("1/m**3")),
            ("RELATIVE_SPEED", x.relative_speed_m_s, Some("m/s")),
            ("COLLISION_RATE", x.collision_rate_per_s, Some("1/s")),
            ("MANOEUVRE_RATE", x.manoeuvre_rate_per_s, Some("1/s")),
        ] {
            out.value(keyword, "", v, unit);
        }
    }
}

/// A contact plan's lines: per pair the closing steps' count, each step's elevation and time above
/// it labelled by its place in the rate table from 1, the windows with their volumes, and the totals.
fn contact_lines(out: &mut Out, pairs: &[ContactPair]) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "step and window counts are far below 2^53"
    )]
    let count = |n: usize| Value::exact(n as f64);
    for p in pairs {
        out.line("PAIR", &format!("{} STATION {}", p.satellite, p.station));
        out.value(
            "CLOSING_STEPS",
            "",
            count(p.step_elevations_rad.len()),
            None,
        );
        for (k, v) in p.step_elevations_rad.iter().enumerate() {
            out.value("STEP_ELEVATION", &(k + 1).to_string(), *v, Some("rad"));
        }
        for (k, v) in p.step_durations_s.iter().enumerate() {
            out.value("STEP_DURATION", &(k + 1).to_string(), *v, Some("s"));
        }
        out.value("WINDOW_COUNT", "", count(p.windows.len()), None);
        for w in &p.windows {
            out.value("RISE", "", w.rise_s, Some("s"));
            out.value("SET", "", w.set_s, Some("s"));
            out.value("WINDOW_VOLUME", "", w.volume_bits, Some("bit"));
        }
        out.value("VOLUME", "", p.volume_bits, Some("bit"));
        out.value("VOLUME_PER_DAY", "", p.volume_per_day_bits, Some("bit/d"));
    }
}

/// A long-run pair's lines: the library's inputs, the cycle's offset and passes under `REPEAT`,
/// then the statistics; a mean without passes is the word `NO_PASSES`.
fn long_run_lines(out: &mut Out, pairs: &[LongRunPair]) {
    for p in pairs {
        out.line(
            "PAIR",
            &format!("{} {} {}", p.satellite, p.role.keyword(), p.ground),
        );
        out.value("INCLINATION", "", p.inclination_rad, Some("rad"));
        out.value("LATITUDE", "", p.latitude_rad, Some("rad"));
        out.value("FOOTPRINT", "", p.footprint_rad, Some("rad"));
        out.value("RATE_RATIO", "", p.rate_ratio, None);
        out.value("PERIOD", "", p.period_s, Some("s"));
        if let Some(c) = &p.cycle {
            out.value("GROUND_OFFSET", "", c.ground_offset_rad, Some("rad"));
            out.value("PASSES_PER_CYCLE", "", c.passes_per_cycle, None);
        }
        out.value("COVERAGE", "", p.coverage, None);
        out.value("PASSES_PER_REVOLUTION", "", p.passes_per_revolution, None);
        for (keyword, v, unit) in [
            ("MEAN_PASS", p.mean_pass_rev, "rev"),
            ("MEAN_PASS_TIME", p.mean_pass_s, "s"),
            ("MEAN_GAP", p.mean_gap_rev, "rev"),
            ("MEAN_GAP_TIME", p.mean_gap_s, "s"),
        ] {
            match v {
                Some(v) => out.value(keyword, "", v, Some(unit)),
                None => out.line(keyword, "NO_PASSES"),
            }
        }
    }
}

/// A lifetime screening's lines: under a forecast its present, relaxation and past cycles first,
/// then the starts, the members' lifetimes and counts, under a forecast the persistence baseline's,
/// then each rule's percentile, window and verdict. A censored window writes its lower end under a
/// `CENSORED` label: its upper end is infinite, and the format has no infinity. A forecast's window
/// writes both ends, each sampled. A percentile the sweep does not determine has no window line.
fn lifetime_lines(out: &mut Out, l: &LifetimeResult) {
    #[expect(
        clippy::cast_precision_loss,
        reason = "member counts are far below 2^53"
    )]
    let count = |n: usize| Value::exact(n as f64);
    if let Some(f) = &l.forecast {
        out.line("FORECAST", "ANALOG_CYCLES");
        out.value("PRESENT", "", f.present_s, Some("s"));
        out.value("RELAXATION", "", f.relaxation_s, Some("s"));
        out.value("ANALOG_CYCLES", "", count(f.cycles.len()), None);
        for c in &f.cycles {
            out.value("CYCLE_MINIMUM", "", c.minimum_s, Some("s"));
            out.value("ANALOG_SHIFT", "", c.shift_s, Some("s"));
            out.value("ANALOG_RATIO", "", c.ratio, None);
        }
    }
    let members = l.lifetimes_s.len() + l.survivors + l.unresolved;
    out.value("MEMBERS", "", count(members), None);
    for v in &l.start_offsets_s {
        out.value("START_OFFSET", "", *v, Some("s"));
    }
    for v in &l.lifetimes_s {
        out.value("LIFETIME", "", *v, Some("s"));
    }
    out.value("SURVIVORS", "", count(l.survivors), None);
    out.value("UNRESOLVED", "", count(l.unresolved), None);
    if let Some(f) = &l.forecast {
        for v in &f.persistence_lifetimes_s {
            out.value("PERSISTENCE_LIFETIME", "", *v, Some("s"));
        }
        out.value(
            "PERSISTENCE_SURVIVORS",
            "",
            count(f.persistence_survivors),
            None,
        );
        out.value(
            "PERSISTENCE_UNRESOLVED",
            "",
            count(f.persistence_unresolved),
            None,
        );
    }
    for s in &l.screenings {
        out.line("RULE", s.rule.keyword());
        out.value("PERCENTILE", "", s.percentile, None);
        match s.window {
            LifetimeWindow::Bounded(v) => out.value("WINDOW", "", v, Some("s")),
            LifetimeWindow::Sampled { lower_s, upper_s } => {
                out.value("WINDOW_LOWER", "", lower_s, Some("s"));
                out.value("WINDOW_UPPER", "", upper_s, Some("s"));
            }
            LifetimeWindow::Censored { lower_s } => {
                out.value("WINDOW_LOWER", "CENSORED", lower_s, Some("s"));
            }
            LifetimeWindow::None => {}
        }
        out.line("VERDICT", s.verdict.keyword());
    }
}

fn optical_lines(out: &mut Out, d: &OpticalDesignResult) {
    for (keyword, v, unit) in [
        ("IFOV", d.ifov_rad, Some("rad")),
        ("CUTOFF", d.cutoff_per_m, Some("1/m")),
        ("MTF_DIFFRACTION", d.mtf_diffraction, None),
        ("MTF_DETECTOR", d.mtf_detector, None),
        ("MTF_SMEAR", d.mtf_smear, None),
        ("MTF_JITTER", d.mtf_jitter, None),
        ("MTF", d.mtf, None),
        ("SIGNAL", d.signal_electrons, None),
        ("NOISE", d.noise_electrons, None),
        ("SNR", d.snr, None),
    ] {
        out.value(keyword, "", v, unit);
    }
    for x in &d.satellites {
        out.line("SATELLITE", &x.satellite);
        for (keyword, v, unit) in [
            ("ALTITUDE", x.altitude_m, Some("m")),
            ("GSD_CROSS_TRACK", x.gsd_cross_track_m, Some("m")),
            ("GSD_ALONG_TRACK", x.gsd_along_track_m, Some("m")),
            ("SLANT_RANGE", x.slant_range_m, Some("m")),
            ("INCIDENCE", x.incidence_rad, Some("rad")),
            ("SWATH_LOWER_EDGE", x.swath_lower_edge_m, Some("m")),
            ("SWATH_UPPER_EDGE", x.swath_upper_edge_m, Some("m")),
            ("SWATH_WIDTH", x.swath_width_m, Some("m")),
        ] {
            out.value(keyword, "", v, unit);
        }
    }
}

fn sar_lines(out: &mut Out, d: &SarDesignResult) {
    out.value(
        "SLANT_RANGE_RESOLUTION",
        "",
        d.slant_range_resolution_m,
        Some("m"),
    );
    for x in &d.satellites {
        out.line("SATELLITE", &x.satellite);
        for (keyword, v, unit) in [
            ("ALTITUDE", x.altitude_m, Some("m")),
            ("PLATFORM_SPEED", x.platform_speed_m_s, Some("m/s")),
            (
                "GROUND_RANGE_RESOLUTION",
                x.ground_range_resolution_m,
                Some("m"),
            ),
            ("AZIMUTH_RESOLUTION", x.azimuth_resolution_m, Some("m")),
            ("DOPPLER_BANDWIDTH", x.doppler_bandwidth_hz, Some("Hz")),
            ("NESZ", x.nesz, None),
        ] {
            out.value(keyword, "", v, unit);
        }
        match x.target_snr {
            Some(v) => out.value("TARGET_SNR", "", v, None),
            None => out.line("TARGET_SNR", "NOISE_FREE"),
        }
        out.value("ECHO_ONSET", "", x.echo_onset_s, Some("s"));
        out.value("RECEPTION_CLOSE", "", x.reception_close_s, Some("s"));
        out.value("NADIR_ONSET", "", x.nadir_onset_s, Some("s"));
        match x.timing {
            SarTiming::Clear {
                pulses_in_flight,
                prf_band_hz,
            } => {
                out.line("TIMING", "CLEAR");
                out.value(
                    "PULSES_IN_FLIGHT",
                    "",
                    Value::exact(f64::from(pulses_in_flight)),
                    None,
                );
                if let Some((low, high)) = prf_band_hz {
                    out.value("PRF_BAND_LOW", "", low, Some("Hz"));
                    out.value("PRF_BAND_HIGH", "", high, Some("Hz"));
                }
            }
            SarTiming::TransmitInWindow => out.line("TIMING", "TRANSMIT_IN_WINDOW"),
            SarTiming::NadirInWindow { pulses_back } => {
                out.line("TIMING", "NADIR_IN_WINDOW");
                out.value(
                    "PULSES_BACK",
                    "",
                    Value::exact(f64::from(pulses_back)),
                    None,
                );
            }
        }
    }
}

/// The keywords of an access or zone pair's windows: the count, each rise, each set.
const WINDOW_KEYS: [&str; 3] = ["WINDOW_COUNT", "RISE", "SET"];

/// `windows` under `[count, start, end]` keywords.
fn window_lines(out: &mut Out, [count_key, start, end]: [&str; 3], windows: &[WindowValue]) {
    #[allow(
        clippy::cast_precision_loss,
        reason = "a window count is far below 2^53"
    )]
    let count = windows.len() as f64;
    out.value(count_key, "", Value::exact(count), None);
    for w in windows {
        out.value(start, "", w.rise_s, Some("s"));
        out.value(end, "", w.set_s, Some("s"));
    }
}
