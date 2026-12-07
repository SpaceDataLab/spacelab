//! What a run returns: every number with its kind, every output with the evidence behind it, and
//! the record of what produced them (plan 20 Ф34.H).
//!
//! **Kinds** (plan 18 §6.3: "each number says what it is"). [`Kind::Exact`] is a closed form or a
//! finite exact procedure evaluated in binary64: no truncation and no sampling, so its only error is
//! rounding, under H-libm and not bounded here. [`Kind::Enclosure`] is an interval that holds the
//! value, outward-rounded under H-libm. [`Kind::Sampled`] is a value a scan located, within a stated
//! distance of a zero of the function it scanned.
//!
//! **The record.** The SHA-256 of the scenario's canonical text ([`crate::write_scenario`]), the
//! library and its version, the epoch on UTC, the leap-second table's identity, and the Earth
//! orientation source. The force model and every constant the run used are in the scenario, so the
//! digest covers them. A record is provenance, not proof: it says what to re-run, and re-running it
//! gives the same bytes (`tests/run.rs`).
//!
//! The text form, [`write_results`], is KVN like the scenario. A line that carries a number carries
//! its kind on the same line, `KEY = [labels…] value KIND [kind parameters] [unit]`, so a reader can
//! refuse a number without one. Every number goes through `core`'s float formatting
//! ([`crate::format_real`]), never a platform `printf`.

use core::fmt::Write as _;

use spacelab_core::UtcDateTime;
use spacelab_ndm::kvn;

use crate::model::{EarthOrientation, Request};
use crate::write::format_real;

/// The version keyword a results file opens with.
pub const RESULTS_VERSION_KEYWORD: &str = "SCENARIO_RESULTS_VERS";

/// What a number is.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Kind {
    /// A closed form or a finite exact procedure in binary64; its error is rounding alone.
    Exact,
    /// `[lower, upper]` holds the value, outward-rounded under H-libm.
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

/// What stands behind an output: its evidence class, the gates a reader can re-run, and the model
/// assumptions in force.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Evidence {
    /// The class.
    pub class: EvidenceClass,
    /// The derivations and gate tests, by path in the repository.
    pub gates: &'static [&'static str],
    /// The model assumptions the numbers hold under, one sentence each.
    pub assumptions: &'static [&'static str],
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
    /// The scenario's epoch as a UTC label: the origin of every time in the results.
    pub epoch_utc: UtcDateTime,
    /// The leap-second table the run read: the day the IERS list was last updated, and the day it
    /// expires, `(year, month, day)`.
    pub leap_seconds: ((i32, u8, u8), (i32, u8, u8)),
    /// The Earth orientation source.
    pub earth_orientation: EarthOrientation,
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

/// One access window: seconds past the epoch on the naive UTC coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowValue {
    /// When the satellite rises above the mask, or the start of the study.
    pub rise_s: Value,
    /// When it sets below the mask, or the end of the study.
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

/// The k-fold coverage of the sphere by the footprints at the epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct KfoldCoverage {
    /// The sensor whose footprints these are.
    pub sensor: String,
    /// Each satellite's footprint, the Earth-central half-angle in rad, in satellite order.
    pub footprints_rad: Vec<(String, Value)>,
    /// `at_least[k − 1]`: the area covered by at least `k` footprints, sr, for `k = 1 … n`.
    pub at_least_sr: Vec<Value>,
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
    /// A footprint is not a cap smaller than the sphere: the satellite is not above the reference
    /// sphere.
    Footprint {
        /// The satellite's index in the study's order.
        satellite: usize,
    },
}

/// What became of one requested output.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Status {
    /// Computed.
    Done(Payload),
    /// The format admits it and this version of the runner does not compute it.
    NotYetSupported {
        /// What is missing, one sentence.
        reason: &'static str,
    },
    /// Computed and refused.
    Refused(Refusal),
}

/// One requested output and what became of it.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputResult {
    /// The request, as the scenario states it.
    pub request: Request,
    /// The evidence behind it; `None` for an output that was not computed.
    pub evidence: Option<Evidence>,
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
    let mut epoch = String::new();
    kvn::write_epoch(&mut epoch, r.epoch_utc);
    out.line("EPOCH_UTC", &epoch);
    out.line("LEAP_SECONDS_UPDATED", &date(r.leap_seconds.0));
    out.line("LEAP_SECONDS_EXPIRES", &date(r.leap_seconds.1));
    out.line("EARTH_ORIENTATION", r.earth_orientation.keyword());

    for o in &study.outputs {
        out.0.push_str("\nOUTPUT_START\n");
        out.line("TYPE", o.request.keyword());
        if let Some(e) = o.evidence {
            out.line("EVIDENCE", e.class.keyword());
            for g in e.gates {
                out.line("GATE", g);
            }
            for a in e.assumptions {
                out.line("ASSUMPTION", a);
            }
        }
        match &o.status {
            Status::NotYetSupported { reason } => {
                out.line("STATUS", "NOT_YET_SUPPORTED");
                out.line("REASON", reason);
            }
            Status::Refused(refusal) => {
                out.line("STATUS", "REFUSED");
                match *refusal {
                    Refusal::Time { at_s } => {
                        out.line("REASON", "TIME");
                        out.value("AT", "", Value::exact(at_s), Some("s"));
                    }
                    Refusal::Frame { at_s } => {
                        out.line("REASON", "FRAME");
                        out.value("AT", "", Value::exact(at_s), Some("s"));
                    }
                    Refusal::Footprint { satellite } => {
                        out.line("REASON", "FOOTPRINT");
                        out.line("SATELLITE_INDEX", &satellite.to_string());
                    }
                }
            }
            Status::Done(payload) => {
                out.line("STATUS", "DONE");
                payload_lines(&mut out, payload);
            }
        }
        out.0.push_str("OUTPUT_STOP\n");
    }
    out.0
}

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
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a window count is far below 2^53"
                )]
                let count = p.windows.len() as f64;
                out.value("WINDOW_COUNT", "", Value::exact(count), None);
                for w in &p.windows {
                    out.value("RISE", "", w.rise_s, Some("s"));
                    out.value("SET", "", w.set_s, Some("s"));
                }
            }
        }
        Payload::KfoldCoverage(k) => {
            out.line("SENSOR", &k.sensor);
            for (name, v) in &k.footprints_rad {
                out.value("FOOTPRINT", name, *v, Some("rad"));
            }
            for (i, v) in k.at_least_sr.iter().enumerate() {
                out.value("AREA_AT_LEAST", &(i + 1).to_string(), *v, Some("sr"));
            }
        }
    }
}
