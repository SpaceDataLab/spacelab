//! Mission-feasibility scenarios: a study file, its reader and writer, and a deterministic runner
//! whose every number says what it is.
//!
//! A [`Scenario`] holds what a feasibility study needs: the epoch and its time scale, orbits by
//! their elements or by a Walker generator, sensors and their fields of view, stations, targets and
//! zones, the force-model level, and the outputs asked for. Its file is a key = value profile read
//! by the workspace's CCSDS KVN scanner (`spacelab_ndm::kvn`, decision D-44): no new dependency and
//! no new grammar. [`parse_scenario`] and [`write_scenario`] are inverse to the bit on every valid
//! scenario (G1, `tests/round_trip.rs`).
//!
//! [`run`] returns a [`Study`]: one result per requested output, each number a [`Value`] with its
//! [`Kind`] — exact, an enclosure, sampled with its error, or an estimate with its tolerance — and
//! a [`Record`] of what produced it: the scenario's SHA-256, the library's version and source revision, the leap-second table,
//! the Earth orientation source and the SHA-256 of its series ([`run_with`]) and of any other data
//! file ([`run_with_data`]), the integrator, and
//! per output the evidence class, gates, assumptions and `docs/limitations.md` rows in force. [`write_results`] gives the same bytes for the same scenario on every run;
//! no platform number formatting is on that path (`tests/run.rs`). Outputs the format admits and
//! the runner does not compute yet come back as [`Status::NotYetSupported`], not as a panic.
//!
//! [`to_geojson`] and [`to_czml`] export a study for maps and globes (Ф31.P): zones, ground points,
//! ground tracks and footprints as RFC 7946 features, access and zone windows as CZML availability,
//! every number with its kind and every instant an ISO 8601 UTC label that reads back to its bits
//! (`tests/exports.rs`). OEM stays the ephemeris format.
//!
//! [`to_html`] and [`to_tex`] write the study's report (Ф31.Q): one self-contained HTML file and one
//! LaTeX file, with the whole record, a ground-track map and a window timeline drawn by hand, and
//! every output with its status, its evidence and its numbers, each with its kind
//! (`tests/report.rs`).
//!
//! # Example
//!
//! ```
//! use spacelab_scenario::{Kind, Payload, Status, parse_scenario, run, write_scenario};
//!
//! let text = "SCENARIO_VERS = 1.0
//! NAME = One satellite over Svalbard
//! EPOCH = 2026-03-20T00:00:00
//! TIME_SYSTEM = UTC
//! DURATION = 7200 [s]
//! FORCE_MODEL = TWO_BODY
//! GM = 398600.4418 [km**3/s**2]
//! EARTH_ORIENTATION = NONE
//!
//! ORBIT_START
//! NAME = SAT-A
//! SEMI_MAJOR_AXIS = 7078.137 [km]
//! ECCENTRICITY = 0
//! INCLINATION = 98 [deg]
//! RA_OF_ASC_NODE = 0 [deg]
//! ARG_OF_PERICENTER = 0 [deg]
//! TRUE_ANOMALY = 0 [deg]
//! ORBIT_STOP
//!
//! STATION_START
//! NAME = SVALBARD
//! LATITUDE = 78.23 [deg]
//! LONGITUDE = 15.39 [deg]
//! HEIGHT = 0.5 [km]
//! ELEVATION_MASK = 5 [deg]
//! STATION_STOP
//!
//! OUTPUT_START
//! TYPE = ACCESS_WINDOWS
//! TOLERANCE = 0.001 [s]
//! OUTPUT_STOP
//! ";
//! let scenario = parse_scenario(text)?;
//! // The file is canonical, so writing the scenario back gives the same bytes.
//! assert_eq!(write_scenario(&scenario), text);
//!
//! let study = run(&scenario)?;
//! let Status::Done { payload: Payload::AccessWindows(pairs), .. } = &study.outputs[0].status else {
//!     panic!("the access windows were not computed");
//! };
//! // A polar orbit passes over a station at 78° N within two hours, and each edge is a scan's
//! // root, sampled within the tolerance plus the floating-point floor.
//! assert!(!pairs[0].windows.is_empty());
//! for w in &pairs[0].windows {
//!     assert!(matches!(w.rise_s.kind, Kind::Sampled { error } if error < 0.0011));
//! }
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod digest;
mod error;
mod export;
mod model;
mod read;
mod report;
mod results;
mod run;
mod write;

pub use digest::{hex, sha256};
pub use error::ScenarioError;
pub use export::{ExportError, FOOTPRINT_VERTICES, ZONE_EDGE_SPACING_M, to_czml, to_geojson};
pub use model::{
    Breach, CollisionRisk, ContactPlan, ContactRate, DeltaVItem, DeltaVKind, EarthOrientation,
    FORMAT_VERSION, Faces, FieldOfView, ForceModel, GroundPoint, LifetimeAtmosphere,
    LifetimeForecast, LifetimeRule, LifetimeScreening, LongRunCoverage, MAX_SATELLITES,
    MAX_TRACK_SAMPLES, OpticalDesign, Orbit, Output, PanelAttitude, PowerBudget, RepeatCycle,
    Request, Rule, SarDesign, Scenario, Section, Sensor, Shadow, ThermalBalance, ThermalCase,
    TimeSystem, VERSION_KEYWORD, WalkerPattern, WalkerShell, Zone, ZoneAccess,
};
pub use read::parse_scenario;
pub use report::{to_html, to_tex};
pub use results::{
    AnalogCycle, BetaSample, BetaTrack, CollisionRiskResult, ContactPair, ContactWindow,
    DeltaVBudgetResult, DeltaVDetail, DeltaVItemResult, Evidence, EvidenceClass, Footprint,
    GroundRole, GroundTrack, InputRecord, Integrator, KfoldCoverage, Kind, LifetimeForecastResult,
    LifetimeResult, LifetimeWindow, LongRunCycle, LongRunPair, OpticalDesignResult, OutputResult,
    PairWindows, Payload, RESULTS_VERSION_KEYWORD, Record, Refusal, Revision, RevolutionPower,
    RuleScreening, SarDesignResult, SarTiming, SatelliteCollision, SatelliteEclipse,
    SatelliteElements, SatelliteOptical, SatellitePower, SatelliteSar, SatelliteThermal,
    ScreeningVerdict, ShellSeparation, Status, Study, ThermalCaseResult, TrackSample, Value,
    WindowValue, ZoneWindows, write_results,
};
pub use run::{
    DataFiles, InputError, Inputs, RATE_MARGIN, RecordMismatch, RunError, run, run_with,
    run_with_data,
};
pub use write::{format_real, write_scenario};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
