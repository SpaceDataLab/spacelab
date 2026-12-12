//! The reader: a scenario file through the workspace's KVN scanner (`spacelab_ndm::kvn::scan`).
//!
//! The grammar is the NDM one — `KEYWORD = VALUE [UNIT]`, `COMMENT` lines, bare block markers — and
//! the file opens with `SCENARIO_VERS = 1.0`. Keywords outside any block form the header; each block
//! `X_START` … `X_STOP` is one section. Each section has a fixed table of keywords, every keyword at
//! most once except the repeatable ones (`REPEATABLE`), and a keyword the table does not hold is
//! refused rather than skipped: a mistyped `INCLINATON` read as absent is a satellite on the equator.
//! An output section's table is its `TYPE`'s (`REQUESTS`): a keyword of another `TYPE` is
//! `Inapplicable` at its line, and a stated unit is checked against the one the chosen `TYPE` gives
//! the keyword, since two `TYPE`s may give one keyword different units.
//!
//! A malformed file is a [`ScenarioError`] naming the line and the keyword, and no input the tests
//! draw makes the reader panic (`tests/round_trip.rs`); a bounded Kani proof of that did not settle
//! (`docs/verification.md` §1.6). `parse_scenario ∘ write_scenario` is the identity on every valid
//! [`Scenario`] (G1, `tests/round_trip.rs`).

use spacelab_ndm::NdmError;
use spacelab_ndm::kvn::{self, Item};

use crate::error::ScenarioError;
use crate::model::{
    Breach, CollisionRisk, ContactPlan, ContactRate, DeltaVItem, DeltaVKind, EarthOrientation,
    FORMAT_VERSION, Faces, FieldOfView, ForceModel, GroundPoint, LifetimeAtmosphere,
    LifetimeForecast, LifetimeRule, LifetimeScreening, LongRunCoverage, OpticalDesign, Orbit,
    Output, PanelAttitude, PowerBudget, RepeatCycle, Request, SarDesign, Scenario, Section, Sensor,
    Shadow, ThermalBalance, ThermalCase, TimeSystem, VERSION_KEYWORD, WalkerPattern, WalkerShell,
    Zone, ZoneAccess,
};

/// A keyword of a section's table and the unit the format gives it.
#[derive(Clone, Copy)]
pub(crate) struct Field {
    pub(crate) keyword: &'static str,
    pub(crate) unit: Option<&'static str>,
}

const fn field(keyword: &'static str, unit: Option<&'static str>) -> Field {
    Field { keyword, unit }
}

pub(crate) const KM: Option<&str> = Some("km");
pub(crate) const DEG: Option<&str> = Some("deg");
pub(crate) const S: Option<&str> = Some("s");
pub(crate) const GM_UNIT: Option<&str> = Some("km**3/s**2");
pub(crate) const M2: Option<&str> = Some("m**2");
pub(crate) const PER_K: Option<&str> = Some("1/K");
pub(crate) const K: Option<&str> = Some("K");
pub(crate) const W: Option<&str> = Some("W");
pub(crate) const WH: Option<&str> = Some("W*h");
pub(crate) const J_PER_K: Option<&str> = Some("J/K");
pub(crate) const W_PER_M2: Option<&str> = Some("W/m**2");
pub(crate) const M_PER_S: Option<&str> = Some("m/s");
pub(crate) const KG_PER_M3: Option<&str> = Some("kg/m**3");
pub(crate) const M2_PER_KG: Option<&str> = Some("m**2/kg");
pub(crate) const M: Option<&str> = Some("m");
pub(crate) const MM: Option<&str> = Some("mm");
pub(crate) const UM: Option<&str> = Some("um");
pub(crate) const NM: Option<&str> = Some("nm");
pub(crate) const PER_MM: Option<&str> = Some("1/mm");
pub(crate) const PER_S: Option<&str> = Some("1/s");
pub(crate) const HZ: Option<&str> = Some("Hz");
pub(crate) const W_PER_M2_SR: Option<&str> = Some("W/m**2/sr");
pub(crate) const PER_M2_S: Option<&str> = Some("1/(m**2*s)");
pub(crate) const DBW: Option<&str> = Some("dBW");
pub(crate) const DB_PER_K: Option<&str> = Some("dB/K");
pub(crate) const DB: Option<&str> = Some("dB");

pub(crate) const HEADER: &[Field] = &[
    field("NAME", None),
    field("EPOCH", None),
    field("TIME_SYSTEM", None),
    field("DURATION", S),
    field("FORCE_MODEL", None),
    field("GM", GM_UNIT),
    field("J2", None),
    field("J2_REFERENCE_RADIUS", KM),
    field("EARTH_ORIENTATION", None),
];

pub(crate) const ORBIT: &[Field] = &[
    field("NAME", None),
    field("SEMI_MAJOR_AXIS", KM),
    field("ECCENTRICITY", None),
    field("INCLINATION", DEG),
    field("RA_OF_ASC_NODE", DEG),
    field("ARG_OF_PERICENTER", DEG),
    field("TRUE_ANOMALY", DEG),
];

pub(crate) const WALKER: &[Field] = &[
    field("NAME", None),
    field("PATTERN", None),
    field("PLANES", None),
    field("PER_PLANE", None),
    field("PHASING", None),
    field("SEMI_MAJOR_AXIS", KM),
    field("INCLINATION", DEG),
];

pub(crate) const SENSOR: &[Field] = &[
    field("NAME", None),
    field("FOV", None),
    field("HALF_ANGLE", DEG),
    field("CROSS_TRACK_HALF_ANGLE", DEG),
    field("ALONG_TRACK_HALF_ANGLE", DEG),
    field("MIN_ELEVATION", DEG),
];

pub(crate) const GROUND: &[Field] = &[
    field("NAME", None),
    field("LATITUDE", DEG),
    field("LONGITUDE", DEG),
    field("HEIGHT", KM),
    field("ELEVATION_MASK", DEG),
];

pub(crate) const ZONE: &[Field] = &[
    field("NAME", None),
    field("ACCESS", None),
    field("ELEVATION_MASK", DEG),
    field("VERTEX", DEG),
];

/// The keywords of a Δv item, each with one unit whatever the `ITEM`; which an item takes is its
/// `ITEM`'s row of [`DELTA_V_ITEMS`].
pub(crate) const DELTA_V: &[Field] = &[
    field("NAME", None),
    field("ITEM", None),
    field("FROM_RADIUS", KM),
    field("TO_RADIUS", KM),
    field("SEMI_MAJOR_AXIS", KM),
    field("DELTA_SEMI_MAJOR_AXIS", KM),
    field("INCLINATION", DEG),
    field("DELTA_INCLINATION", DEG),
    field("DELTA_RA_OF_ASC_NODE", DEG),
    field("DRIFT_TIME", S),
    field("DRIFT_SEMI_MAJOR_AXIS", KM),
    field("FLOOR_RADIUS", KM),
    field("PHASE", DEG),
    field("REVOLUTIONS", None),
    field("DENSITY", KG_PER_M3),
    field("BALLISTIC_COEFFICIENT", M2_PER_KG),
    field("MANOEUVRES_PER_YEAR", None),
    field("PER_MANOEUVRE", M_PER_S),
    field("DURATION", S),
    field("PERIGEE_RADIUS", KM),
    field("DELTA_V", M_PER_S),
    field("MARGIN", None),
];

/// The unit the format gives a Δv item's keyword.
pub(crate) fn delta_v_unit(keyword: &str) -> Option<&'static str> {
    DELTA_V
        .iter()
        .find(|f| f.keyword == keyword)
        .and_then(|f| f.unit)
}

/// The parameters each `ITEM` takes beside `NAME`, `ITEM` and `MARGIN`, all required, in the order
/// the file writes them.
pub(crate) const DELTA_V_ITEMS: &[(&str, &[&str])] = &[
    ("HOHMANN", &["FROM_RADIUS", "TO_RADIUS"]),
    (
        "SEMI_MAJOR_AXIS_CORRECTION",
        &["SEMI_MAJOR_AXIS", "DELTA_SEMI_MAJOR_AXIS"],
    ),
    (
        "INCLINATION_CORRECTION",
        &["SEMI_MAJOR_AXIS", "DELTA_INCLINATION"],
    ),
    (
        "PLANE_SPREAD_BY_TIME",
        &[
            "SEMI_MAJOR_AXIS",
            "INCLINATION",
            "DELTA_RA_OF_ASC_NODE",
            "DRIFT_TIME",
            "FLOOR_RADIUS",
        ],
    ),
    (
        "PLANE_SPREAD_BY_DRIFT_ORBIT",
        &[
            "SEMI_MAJOR_AXIS",
            "INCLINATION",
            "DELTA_RA_OF_ASC_NODE",
            "DRIFT_SEMI_MAJOR_AXIS",
            "FLOOR_RADIUS",
        ],
    ),
    (
        "PHASING",
        &["SEMI_MAJOR_AXIS", "PHASE", "REVOLUTIONS", "FLOOR_RADIUS"],
    ),
    (
        "DRAG_MAKEUP",
        &[
            "SEMI_MAJOR_AXIS",
            "DENSITY",
            "BALLISTIC_COEFFICIENT",
            "DURATION",
        ],
    ),
    (
        "AVOIDANCE",
        &["MANOEUVRES_PER_YEAR", "PER_MANOEUVRE", "DURATION"],
    ),
    ("DEORBIT", &["SEMI_MAJOR_AXIS", "PERIGEE_RADIUS"]),
    (
        "EDELBAUM",
        &["FROM_RADIUS", "TO_RADIUS", "DELTA_INCLINATION"],
    ),
    ("IMPULSE", &["DELTA_V"]),
];

/// The keyword every output section names its request by.
const TYPE: Field = field("TYPE", None);

/// The keywords an output section takes beside `TYPE`, by its `TYPE`, each with the unit the format
/// gives it in that request. A keyword a request requires is read with `Raw::real` and its siblings,
/// which refuse it missing; an optional one with `Raw::get`.
pub(crate) const REQUESTS: &[(&str, &[Field])] = &[
    ("ORBITS", &[]),
    ("ACCESS_WINDOWS", &[field("TOLERANCE", S)]),
    ("KFOLD_COVERAGE", &[field("SENSOR", None)]),
    ("ZONE_ACCESS", &[field("TOLERANCE", S)]),
    ("GROUND_TRACK", &[field("STEP", S)]),
    (
        "LONG_RUN_COVERAGE",
        &[field("SENSOR", None), field("REPEAT", None)],
    ),
    ("BETA_ANGLE", &[field("STEP", S)]),
    ("ECLIPSE", &[field("TOLERANCE", S)]),
    ("MINIMUM_SEPARATION", &[]),
    (
        "CONTACT_PLAN",
        &[
            field("TOLERANCE", S),
            field("EIRP", DBW),
            field("G_OVER_T", DB_PER_K),
            field("FREQUENCY", HZ),
            field("ZENITH_ATMOSPHERIC_LOSS", DB),
            field("RATE", None),
        ],
    ),
    (
        "LIFETIME",
        &[
            field("MEAN_SEMI_MAJOR_AXIS", KM),
            field("MEAN_ECCENTRICITY", None),
            field("MEAN_INCLINATION", DEG),
            field("MEAN_RA_OF_ASC_NODE", DEG),
            field("MEAN_ARG_OF_PERICENTER", DEG),
            field("MEAN_ANOMALY", DEG),
            field("DRAG_COEFFICIENT", None),
            field("AREA_TO_MASS", M2_PER_KG),
            field("ATMOSPHERE", None),
            field("REFERENCE_DENSITY", KG_PER_M3),
            field("REFERENCE_ALTITUDE", KM),
            field("SCALE_HEIGHT", KM),
            field("CYCLE_AMPLITUDE", None),
            field("FORECAST", None),
            field("FIRST_START", None),
            field("STARTS", None),
            field("CYCLE", S),
            field("HORIZON", S),
            field("CHUNK", S),
            field("TOLERANCE", S),
            field("CONFORMAL_RADIUS", None),
            field("CONFORMAL_SOURCE", None),
            field("RULE", None),
        ],
    ),
    (
        "POWER_BUDGET",
        &[
            field("SHADOW", None),
            field("ATTITUDE", None),
            field("PANEL_NORMAL", None),
            field("ARRAY_AREA", M2),
            field("EFFICIENCY", None),
            field("LOSS_PER_YEAR", None),
            field("YEARS", None),
            field("TEMPERATURE_COEFFICIENT", PER_K),
            field("TEMPERATURE_OFFSET", K),
            field("LOAD", W),
            field("CAPACITY", WH),
            field("CHARGE_EFFICIENCY", None),
            field("DISCHARGE_EFFICIENCY", None),
            field("STEP", S),
        ],
    ),
    (
        "THERMAL_BALANCE",
        &[
            field("RADIATOR_NORMAL", None),
            field("FACES", None),
            field("EMITTANCE", None),
            field("ABSORPTANCE", None),
            field("DRAWN_OFF", None),
            field("RADIATOR_AREA", M2),
            field("HEAT_CAPACITY", J_PER_K),
            field("INTERNAL_HEAT", W),
            field("SHADOW", None),
            field("HOT_ALBEDO", None),
            field("HOT_EARTH_INFRARED", W_PER_M2),
            field("HOT_BETA", DEG),
            field("HOT_SUN_DISTANCE", KM),
            field("COLD_ALBEDO", None),
            field("COLD_EARTH_INFRARED", W_PER_M2),
            field("COLD_BETA", DEG),
            field("COLD_SUN_DISTANCE", KM),
        ],
    ),
    ("DELTA_V_BUDGET", &[field("CAPACITY", M_PER_S)]),
    (
        "COLLISION_RISK",
        &[
            field("FLUX_SEGMENT_DURATION", S),
            field("FLUX", PER_M2_S),
            field("CROSS_SECTION", M2),
            field("PROBABILITY_LIMIT", None),
            field("SHELL_HALF_WIDTH", KM),
            field("HARD_BODY_RADIUS", M),
            field("POSITION_SIGMA", M),
            field("PC_THRESHOLD", None),
        ],
    ),
    (
        "OPTICAL_DESIGN",
        &[
            field("LOOK_ANGLE", DEG),
            field("HALF_FIELD_OF_VIEW", DEG),
            field("FOCAL_LENGTH", MM),
            field("PIXEL_PITCH", UM),
            field("F_NUMBER", None),
            field("WAVELENGTH", NM),
            field("DETECTOR_WIDTH", UM),
            field("SMEAR_LENGTH", UM),
            field("JITTER_SIGMA", UM),
            field("FREQUENCY", PER_MM),
            field("RADIANCE", W_PER_M2_SR),
            field("TRANSMISSION", None),
            field("QUANTUM_EFFICIENCY", None),
            field("INTEGRATION_TIME", S),
            field("DARK_CURRENT", PER_S),
            field("READ_NOISE", None),
        ],
    ),
    (
        "SAR_DESIGN",
        &[
            field("LOOK_ANGLE", DEG),
            field("WAVELENGTH", M),
            field("BANDWIDTH", HZ),
            field("ANTENNA_LENGTH", M),
            field("AVERAGE_POWER", W),
            field("ANTENNA_GAIN", None),
            field("SYSTEM_TEMPERATURE", K),
            field("LOSSES", None),
            field("SIGMA0", None),
            field("NEAR_LOOK_ANGLE", DEG),
            field("FAR_LOOK_ANGLE", DEG),
            field("PULSE_LENGTH", S),
            field("NADIR_LENGTH", S),
            field("PRF", HZ),
        ],
    ),
];

/// The unit `kind`'s table gives `keyword`; `None` for a keyword it gives none, or does not take.
pub(crate) fn request_unit(kind: &str, keyword: &str) -> Option<&'static str> {
    REQUESTS
        .iter()
        .find(|(word, _)| *word == kind)
        .and_then(|(_, fields)| fields.iter().find(|f| f.keyword == keyword))
        .and_then(|f| f.unit)
}

/// The keywords a section may repeat, each line one more value.
pub(crate) const REPEATABLE: &[&str] = &["VERTEX", "FLUX", "RULE", "RATE"];

/// The keyword `key` names in `section`, with its unit; for an output section, any `TYPE`'s
/// keyword, whose unit `request` checks once the `TYPE` is known.
fn field_of(section: Section, key: &str) -> Option<Field> {
    let table = match section {
        Section::Header => HEADER,
        Section::Orbit => ORBIT,
        Section::Walker => WALKER,
        Section::Sensor => SENSOR,
        Section::Station | Section::Target => GROUND,
        Section::Zone => ZONE,
        Section::DeltaV => DELTA_V,
        Section::Output => {
            return core::iter::once(&TYPE)
                .chain(REQUESTS.iter().flat_map(|(_, fields)| fields.iter()))
                .find(|f| f.keyword == key)
                .copied();
        }
    };
    table.iter().find(|f| f.keyword == key).copied()
}

/// One section as read: its keywords with their lines, values and stated units, in file order.
struct Raw<'a> {
    section: Section,
    start: usize,
    end: usize,
    comments: Vec<String>,
    /// The line of each comment, in order.
    comment_lines: Vec<usize>,
    entries: Vec<(&'static str, usize, &'a str, Option<&'a str>)>,
}

impl<'a> Raw<'a> {
    fn new(section: Section, start: usize) -> Self {
        Self {
            section,
            start,
            end: start,
            comments: Vec::new(),
            comment_lines: Vec::new(),
            entries: Vec::new(),
        }
    }

    /// Record `key = value`, refusing a keyword outside the table, a repeat, or a wrong unit; an
    /// output section's units wait for its `TYPE` (`request`).
    fn set(
        &mut self,
        line: usize,
        key: &str,
        value: &'a str,
        raw: &'a str,
    ) -> Result<(), ScenarioError> {
        let Some(f) = field_of(self.section, key) else {
            return Err(ScenarioError::UnknownKeyword {
                line,
                section: self.section,
            });
        };
        if !REPEATABLE.contains(&f.keyword) && self.entries.iter().any(|e| e.0 == f.keyword) {
            return Err(ScenarioError::DuplicateKeyword {
                line,
                keyword: f.keyword,
            });
        }
        let unit = stated_unit(raw);
        if self.section != Section::Output
            && let Some(stated) = unit
            && Some(stated) != f.unit
        {
            return Err(ScenarioError::WrongUnit {
                line,
                keyword: f.keyword,
            });
        }
        self.entries.push((f.keyword, line, value, unit));
        Ok(())
    }

    fn get(&self, keyword: &'static str) -> Option<(usize, &'a str)> {
        self.entries
            .iter()
            .find(|e| e.0 == keyword)
            .map(|e| (e.1, e.2))
    }

    fn require(&self, keyword: &'static str) -> Result<(usize, &'a str), ScenarioError> {
        self.get(keyword).ok_or(ScenarioError::MissingKeyword {
            line: self.end,
            keyword,
        })
    }

    /// Refuse `keyword` if present: another keyword's value rules it out.
    fn forbid(&self, keyword: &'static str) -> Result<(), ScenarioError> {
        match self.get(keyword) {
            Some((line, _)) => Err(ScenarioError::Inapplicable { line, keyword }),
            None => Ok(()),
        }
    }

    fn real(&self, keyword: &'static str) -> Result<f64, ScenarioError> {
        let (line, text) = self.require(keyword)?;
        real(line, keyword, text)
    }

    /// Three numbers on one line, `x y z`.
    fn triple(&self, keyword: &'static str) -> Result<[f64; 3], ScenarioError> {
        let (line, text) = self.require(keyword)?;
        let mut parts = text.split_whitespace();
        let (Some(x), Some(y), Some(z), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(ScenarioError::MalformedValue { line, keyword });
        };
        Ok([
            real(line, keyword, x)?,
            real(line, keyword, y)?,
            real(line, keyword, z)?,
        ])
    }

    fn count(&self, keyword: &'static str) -> Result<u32, ScenarioError> {
        let (line, text) = self.require(keyword)?;
        text.parse()
            .map_err(|_| ScenarioError::MalformedValue { line, keyword })
    }

    fn text(&self, keyword: &'static str) -> Result<String, ScenarioError> {
        Ok(self.require(keyword)?.1.to_owned())
    }

    /// The value of `keyword`, which must be one of `words`.
    fn word<T: Copy>(
        &self,
        keyword: &'static str,
        words: &[(&str, T)],
    ) -> Result<T, ScenarioError> {
        let (line, text) = self.require(keyword)?;
        words
            .iter()
            .find(|(w, _)| *w == text)
            .map(|(_, v)| *v)
            .ok_or(ScenarioError::MalformedValue { line, keyword })
    }

    /// The line of the `occurrence`-th `keyword` (or comment) in this section, counting from 0, or
    /// of its opening marker.
    fn line_of(&self, keyword: &str, occurrence: usize) -> usize {
        let found = if keyword == "COMMENT" {
            self.comment_lines.get(occurrence).copied()
        } else {
            self.entries
                .iter()
                .filter(|e| e.0 == keyword)
                .nth(occurrence)
                .map(|e| e.1)
        };
        found.unwrap_or(self.start)
    }
}

/// A finite number, or the keyword's [`ScenarioError::MalformedValue`].
fn real(line: usize, keyword: &'static str, text: &str) -> Result<f64, ScenarioError> {
    text.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or(ScenarioError::MalformedValue { line, keyword })
}

/// The unit annotation a raw line states, if any: the text inside a trailing `[...]` of its value,
/// found as `spacelab_ndm::kvn` finds it to strip it.
fn stated_unit(raw: &str) -> Option<&str> {
    let value = raw.split_once('=')?.1.trim();
    let open = value.rfind('[')?;
    value
        .ends_with(']')
        .then(|| value[open + 1..value.len() - 1].trim())
}

/// Read a scenario file.
///
/// # Errors
///
/// A [`ScenarioError`] naming the line and the keyword at fault; see its variants.
///
/// ```
/// use spacelab_scenario::{TimeSystem, parse_scenario};
///
/// let s = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = Nothing flown, nothing asked
/// EPOCH = 2026-01-01T00:00:00
/// TIME_SYSTEM = TAI
/// DURATION = 1 [s]
/// FORCE_MODEL = TWO_BODY
/// GM = 398600.4418 [km**3/s**2]
/// EARTH_ORIENTATION = NONE
/// ",
/// )?;
/// assert_eq!(s.time_system, TimeSystem::Tai);
/// assert!(s.orbits.is_empty() && s.outputs.is_empty());
/// Ok::<(), spacelab_scenario::ScenarioError>(())
/// ```
pub fn parse_scenario(text: &str) -> Result<Scenario, ScenarioError> {
    let lines: Vec<&str> = text.lines().collect();
    let mut items = kvn::scan(text);

    match items.next() {
        Some(Item::Pair { line, key, value }) if key == VERSION_KEYWORD => {
            if value != FORMAT_VERSION {
                return Err(ScenarioError::UnsupportedVersion { line });
            }
        }
        _ => return Err(ScenarioError::NotAScenario),
    }

    let mut header = Raw::new(Section::Header, 1);
    let mut sections: Vec<Raw<'_>> = Vec::new();
    let mut open: Option<Raw<'_>> = None;

    for item in items {
        match item {
            Item::Comment { line, text } => {
                let raw = open.as_mut().unwrap_or(&mut header);
                raw.comments.push(text.to_owned());
                raw.comment_lines.push(line);
                raw.end = line;
            }
            Item::Pair { line, key, value } => {
                let raw = open.as_mut().unwrap_or(&mut header);
                raw.set(line, key, value, lines.get(line - 1).copied().unwrap_or(""))?;
                raw.end = line;
            }
            Item::Bare { line, text } => {
                header.end = line;
                if let Some(section) = marker(text, "_START") {
                    if let Some(inner) = open.as_ref() {
                        return Err(ScenarioError::UnbalancedBlock {
                            line,
                            section: inner.section,
                        });
                    }
                    open = Some(Raw::new(section, line));
                } else if let Some(section) = marker(text, "_STOP") {
                    match open.take() {
                        Some(mut raw) if raw.section == section => {
                            raw.end = line;
                            sections.push(raw);
                        }
                        _ => return Err(ScenarioError::UnbalancedBlock { line, section }),
                    }
                } else {
                    return Err(ScenarioError::StrayLine { line });
                }
            }
            // `Item` is non-exhaustive: a line shape the scanner may learn later is not one this
            // format has, so it is refused where it stands.
            _ => {
                return Err(ScenarioError::StrayLine {
                    line: header.end + 1,
                });
            }
        }
    }
    if let Some(raw) = open {
        return Err(ScenarioError::UnbalancedBlock {
            line: lines.len(),
            section: raw.section,
        });
    }
    header.end = lines.len();

    let scenario = build(&header, &sections)?;
    scenario
        .validate()
        .map_err(|breach| locate(breach, &header, &sections))?;
    Ok(scenario)
}

/// The section a block marker opens or closes, or `None`.
fn marker(text: &str, suffix: &str) -> Option<Section> {
    let stem = text.strip_suffix(suffix)?;
    Section::BLOCKS.into_iter().find(|s| s.keyword() == stem)
}

/// The line a [`Breach`] of [`Scenario::validate`] points at.
fn locate(breach: Breach, header: &Raw<'_>, sections: &[Raw<'_>]) -> ScenarioError {
    let raw = if breach.section == Section::Header {
        Some(header)
    } else {
        sections
            .iter()
            .filter(|r| r.section == breach.section)
            .nth(breach.index)
    };
    ScenarioError::Invalid {
        line: raw.map_or(1, |r| r.line_of(breach.keyword, breach.occurrence)),
        keyword: breach.keyword,
        rule: breach.rule,
    }
}

/// The scenario the header describes, with no section yet.
fn from_header(header: &Raw<'_>) -> Result<Scenario, ScenarioError> {
    let (epoch_line, epoch_text) = header.require("EPOCH")?;
    let epoch = kvn::epoch(epoch_line, "EPOCH", epoch_text).map_err(|e| match e {
        NdmError::MalformedEpoch { line, keyword } => {
            ScenarioError::MalformedEpoch { line, keyword }
        }
        _ => ScenarioError::MalformedEpoch {
            line: epoch_line,
            keyword: "EPOCH",
        },
    })?;
    let force_model = match header.require("FORCE_MODEL")? {
        (_, "TWO_BODY") => {
            header.forbid("J2")?;
            header.forbid("J2_REFERENCE_RADIUS")?;
            ForceModel::TwoBody {
                gm_km3_s2: header.real("GM")?,
            }
        }
        (_, "J2_SECULAR") => ForceModel::J2Secular {
            gm_km3_s2: header.real("GM")?,
            j2: header.real("J2")?,
            reference_radius_km: header.real("J2_REFERENCE_RADIUS")?,
        },
        (line, _) => {
            return Err(ScenarioError::MalformedValue {
                line,
                keyword: "FORCE_MODEL",
            });
        }
    };
    Ok(Scenario {
        comments: header.comments.clone(),
        name: header.text("NAME")?,
        epoch,
        time_system: header.word(
            "TIME_SYSTEM",
            &[
                ("UTC", TimeSystem::Utc),
                ("TAI", TimeSystem::Tai),
                ("TT", TimeSystem::Tt),
            ],
        )?,
        duration_s: header.real("DURATION")?,
        force_model,
        earth_orientation: header.word(
            "EARTH_ORIENTATION",
            &[
                ("NONE", EarthOrientation::None),
                ("IERS_FINALS2000A", EarthOrientation::IersFinals2000A),
            ],
        )?,
        orbits: Vec::new(),
        walkers: Vec::new(),
        sensors: Vec::new(),
        stations: Vec::new(),
        targets: Vec::new(),
        zones: Vec::new(),
        delta_v_items: Vec::new(),
        outputs: Vec::new(),
    })
}

fn build(header: &Raw<'_>, sections: &[Raw<'_>]) -> Result<Scenario, ScenarioError> {
    let mut scenario = from_header(header)?;
    for raw in sections {
        let comments = raw.comments.clone();
        match raw.section {
            Section::Orbit => scenario.orbits.push(Orbit {
                comments,
                name: raw.text("NAME")?,
                semi_major_axis_km: raw.real("SEMI_MAJOR_AXIS")?,
                eccentricity: raw.real("ECCENTRICITY")?,
                inclination_deg: raw.real("INCLINATION")?,
                raan_deg: raw.real("RA_OF_ASC_NODE")?,
                arg_of_pericenter_deg: raw.real("ARG_OF_PERICENTER")?,
                true_anomaly_deg: raw.real("TRUE_ANOMALY")?,
            }),
            Section::Walker => scenario.walkers.push(WalkerShell {
                comments,
                name: raw.text("NAME")?,
                pattern: raw.word(
                    "PATTERN",
                    &[
                        ("DELTA", WalkerPattern::Delta),
                        ("STAR", WalkerPattern::Star),
                    ],
                )?,
                planes: raw.count("PLANES")?,
                per_plane: raw.count("PER_PLANE")?,
                phasing: raw.count("PHASING")?,
                semi_major_axis_km: raw.real("SEMI_MAJOR_AXIS")?,
                inclination_deg: raw.real("INCLINATION")?,
            }),
            Section::Sensor => scenario.sensors.push(sensor(raw, comments)?),
            Section::Station | Section::Target => {
                let point = GroundPoint {
                    comments,
                    name: raw.text("NAME")?,
                    latitude_deg: raw.real("LATITUDE")?,
                    longitude_deg: raw.real("LONGITUDE")?,
                    height_km: raw.real("HEIGHT")?,
                    elevation_mask_deg: raw.real("ELEVATION_MASK")?,
                };
                if raw.section == Section::Station {
                    scenario.stations.push(point);
                } else {
                    scenario.targets.push(point);
                }
            }
            Section::Zone => scenario.zones.push(zone(raw, comments)?),
            Section::DeltaV => scenario.delta_v_items.push(delta_v_item(raw, comments)?),
            Section::Output => scenario.outputs.push(Output {
                comments,
                request: request(raw)?,
            }),
            Section::Header => {}
        }
    }
    Ok(scenario)
}

fn sensor(raw: &Raw<'_>, comments: Vec<String>) -> Result<Sensor, ScenarioError> {
    let fov = match raw.require("FOV")? {
        (_, "CONE") => {
            raw.forbid("CROSS_TRACK_HALF_ANGLE")?;
            raw.forbid("ALONG_TRACK_HALF_ANGLE")?;
            FieldOfView::Cone {
                half_angle_deg: raw.real("HALF_ANGLE")?,
            }
        }
        (_, "RECTANGLE") => {
            raw.forbid("HALF_ANGLE")?;
            FieldOfView::Rectangle {
                cross_track_half_angle_deg: raw.real("CROSS_TRACK_HALF_ANGLE")?,
                along_track_half_angle_deg: raw.real("ALONG_TRACK_HALF_ANGLE")?,
            }
        }
        (line, _) => {
            return Err(ScenarioError::MalformedValue {
                line,
                keyword: "FOV",
            });
        }
    };
    let min_elevation_deg = match raw.get("MIN_ELEVATION") {
        Some((line, text)) => Some(real(line, "MIN_ELEVATION", text)?),
        None => None,
    };
    Ok(Sensor {
        comments,
        name: raw.text("NAME")?,
        fov,
        min_elevation_deg,
    })
}

fn zone(raw: &Raw<'_>, comments: Vec<String>) -> Result<Zone, ScenarioError> {
    let mut vertices_deg = Vec::new();
    for &(keyword, line, text, _) in &raw.entries {
        if keyword != "VERTEX" {
            continue;
        }
        let mut parts = text.split_whitespace();
        let (Some(lat), Some(lon), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(ScenarioError::MalformedValue { line, keyword });
        };
        vertices_deg.push((real(line, keyword, lat)?, real(line, keyword, lon)?));
    }
    Ok(Zone {
        comments,
        name: raw.text("NAME")?,
        access: raw.word(
            "ACCESS",
            &[("ANY", ZoneAccess::Any), ("ALL", ZoneAccess::All)],
        )?,
        elevation_mask_deg: raw.real("ELEVATION_MASK")?,
        vertices_deg,
    })
}

/// A Δv item: its keywords are its `ITEM`'s row and the three every item takes, before any value
/// is read; each parameter is required.
fn delta_v_item(raw: &Raw<'_>, comments: Vec<String>) -> Result<DeltaVItem, ScenarioError> {
    let (line, item) = raw.require("ITEM")?;
    let Some(&(_, parameters)) = DELTA_V_ITEMS.iter().find(|(word, _)| *word == item) else {
        return Err(ScenarioError::MalformedValue {
            line,
            keyword: "ITEM",
        });
    };
    for &(keyword, line, _, _) in &raw.entries {
        if !["NAME", "ITEM", "MARGIN"].contains(&keyword) && !parameters.contains(&keyword) {
            return Err(ScenarioError::Inapplicable { line, keyword });
        }
    }
    let r = |keyword| raw.real(keyword);
    let kind = match item {
        "HOHMANN" => DeltaVKind::Hohmann {
            from_radius_km: r("FROM_RADIUS")?,
            to_radius_km: r("TO_RADIUS")?,
        },
        "SEMI_MAJOR_AXIS_CORRECTION" => DeltaVKind::SemiMajorAxisCorrection {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            delta_semi_major_axis_km: r("DELTA_SEMI_MAJOR_AXIS")?,
        },
        "INCLINATION_CORRECTION" => DeltaVKind::InclinationCorrection {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            delta_inclination_deg: r("DELTA_INCLINATION")?,
        },
        "PLANE_SPREAD_BY_TIME" => DeltaVKind::PlaneSpreadByTime {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            inclination_deg: r("INCLINATION")?,
            delta_raan_deg: r("DELTA_RA_OF_ASC_NODE")?,
            drift_time_s: r("DRIFT_TIME")?,
            floor_radius_km: r("FLOOR_RADIUS")?,
        },
        "PLANE_SPREAD_BY_DRIFT_ORBIT" => DeltaVKind::PlaneSpreadByDriftOrbit {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            inclination_deg: r("INCLINATION")?,
            delta_raan_deg: r("DELTA_RA_OF_ASC_NODE")?,
            drift_semi_major_axis_km: r("DRIFT_SEMI_MAJOR_AXIS")?,
            floor_radius_km: r("FLOOR_RADIUS")?,
        },
        "PHASING" => DeltaVKind::Phasing {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            phase_deg: r("PHASE")?,
            revolutions: raw.count("REVOLUTIONS")?,
            floor_radius_km: r("FLOOR_RADIUS")?,
        },
        "DRAG_MAKEUP" => DeltaVKind::DragMakeup {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            density_kg_m3: r("DENSITY")?,
            ballistic_coefficient_m2_kg: r("BALLISTIC_COEFFICIENT")?,
            duration_s: r("DURATION")?,
        },
        "AVOIDANCE" => DeltaVKind::Avoidance {
            manoeuvres_per_year: r("MANOEUVRES_PER_YEAR")?,
            per_manoeuvre_m_s: r("PER_MANOEUVRE")?,
            duration_s: r("DURATION")?,
        },
        "DEORBIT" => DeltaVKind::Deorbit {
            semi_major_axis_km: r("SEMI_MAJOR_AXIS")?,
            perigee_radius_km: r("PERIGEE_RADIUS")?,
        },
        "EDELBAUM" => DeltaVKind::Edelbaum {
            from_radius_km: r("FROM_RADIUS")?,
            to_radius_km: r("TO_RADIUS")?,
            delta_inclination_deg: r("DELTA_INCLINATION")?,
        },
        // `IMPULSE`, the table's last row: `ITEM` was found in the table above.
        _ => DeltaVKind::Impulse {
            delta_v_m_s: r("DELTA_V")?,
        },
    };
    Ok(DeltaVItem {
        comments,
        name: raw.text("NAME")?,
        kind,
        margin: r("MARGIN")?,
    })
}

/// The request an output section states. Its keywords are its `TYPE`'s table, each with that
/// table's unit, before any value is read.
fn request(raw: &Raw<'_>) -> Result<Request, ScenarioError> {
    let (line, kind) = raw.require("TYPE")?;
    let Some(&(_, fields)) = REQUESTS.iter().find(|(word, _)| *word == kind) else {
        return Err(ScenarioError::MalformedValue {
            line,
            keyword: "TYPE",
        });
    };
    for &(keyword, line, _, stated) in &raw.entries {
        let Some(f) = core::iter::once(&TYPE)
            .chain(fields)
            .find(|f| f.keyword == keyword)
        else {
            return Err(ScenarioError::Inapplicable { line, keyword });
        };
        if stated.is_some() && stated != f.unit {
            return Err(ScenarioError::WrongUnit { line, keyword });
        }
    }
    Ok(match kind {
        "ACCESS_WINDOWS" => Request::AccessWindows {
            tolerance_s: raw.real("TOLERANCE")?,
        },
        "ZONE_ACCESS" => Request::ZoneAccess {
            tolerance_s: raw.real("TOLERANCE")?,
        },
        "KFOLD_COVERAGE" => Request::KfoldCoverage {
            sensor: raw.text("SENSOR")?,
        },
        "GROUND_TRACK" => Request::GroundTrack {
            step_s: raw.real("STEP")?,
        },
        "BETA_ANGLE" => Request::BetaAngle {
            step_s: raw.real("STEP")?,
        },
        "ECLIPSE" => Request::Eclipse {
            tolerance_s: raw.real("TOLERANCE")?,
        },
        "POWER_BUDGET" => Request::PowerBudget(power_budget(raw)?),
        "THERMAL_BALANCE" => Request::ThermalBalance(thermal_balance(raw)?),
        "OPTICAL_DESIGN" => Request::OpticalDesign(optical_design(raw)?),
        "SAR_DESIGN" => Request::SarDesign(sar_design(raw)?),
        "COLLISION_RISK" => Request::CollisionRisk(collision_risk(raw)?),
        "CONTACT_PLAN" => Request::ContactPlan(contact_plan(raw)?),
        "LONG_RUN_COVERAGE" => Request::LongRunCoverage(long_run(raw)?),
        "LIFETIME" => Request::Lifetime(lifetime(raw)?),
        "DELTA_V_BUDGET" => Request::DeltaVBudget {
            capacity_m_s: match raw.get("CAPACITY") {
                Some((line, text)) => Some(real(line, "CAPACITY", text)?),
                None => None,
            },
        },
        other => Request::bare(other).ok_or(ScenarioError::MalformedValue {
            line,
            keyword: "TYPE",
        })?,
    })
}

fn shadow(raw: &Raw<'_>) -> Result<Shadow, ScenarioError> {
    raw.word(
        "SHADOW",
        &[("CYLINDER", Shadow::Cylinder), ("CONES", Shadow::Cones)],
    )
}

/// A `POWER_BUDGET` request: `PANEL_NORMAL` is required by the laws that fix a normal and refused
/// by the others.
fn power_budget(raw: &Raw<'_>) -> Result<PowerBudget, ScenarioError> {
    let (line, law) = raw.require("ATTITUDE")?;
    let normal = || raw.triple("PANEL_NORMAL");
    let attitude = match law {
        "ORBIT_FIXED" => PanelAttitude::OrbitFixed { normal: normal()? },
        "NADIR_BODY_FIXED" => PanelAttitude::NadirBodyFixed { normal: normal()? },
        "INERTIAL" => PanelAttitude::Inertial { normal: normal()? },
        "SINGLE_AXIS" | "TWO_AXIS" => {
            raw.forbid("PANEL_NORMAL")?;
            if law == "SINGLE_AXIS" {
                PanelAttitude::SingleAxis
            } else {
                PanelAttitude::TwoAxis
            }
        }
        _ => {
            return Err(ScenarioError::MalformedValue {
                line,
                keyword: "ATTITUDE",
            });
        }
    };
    Ok(PowerBudget {
        shadow: shadow(raw)?,
        attitude,
        array_area_m2: raw.real("ARRAY_AREA")?,
        efficiency: raw.real("EFFICIENCY")?,
        loss_per_year: raw.real("LOSS_PER_YEAR")?,
        years: raw.real("YEARS")?,
        temperature_coefficient_per_k: raw.real("TEMPERATURE_COEFFICIENT")?,
        temperature_offset_k: raw.real("TEMPERATURE_OFFSET")?,
        load_w: raw.real("LOAD")?,
        capacity_wh: raw.real("CAPACITY")?,
        charge_efficiency: raw.real("CHARGE_EFFICIENCY")?,
        discharge_efficiency: raw.real("DISCHARGE_EFFICIENCY")?,
        step_s: raw.real("STEP")?,
    })
}

/// An `OPTICAL_DESIGN` request, every keyword required.
fn optical_design(raw: &Raw<'_>) -> Result<OpticalDesign, ScenarioError> {
    let r = |keyword| raw.real(keyword);
    Ok(OpticalDesign {
        look_angle_deg: r("LOOK_ANGLE")?,
        half_field_of_view_deg: r("HALF_FIELD_OF_VIEW")?,
        focal_length_mm: r("FOCAL_LENGTH")?,
        pixel_pitch_um: r("PIXEL_PITCH")?,
        f_number: r("F_NUMBER")?,
        wavelength_nm: r("WAVELENGTH")?,
        detector_width_um: r("DETECTOR_WIDTH")?,
        smear_length_um: r("SMEAR_LENGTH")?,
        jitter_sigma_um: r("JITTER_SIGMA")?,
        frequency_per_mm: r("FREQUENCY")?,
        radiance_w_m2_sr: r("RADIANCE")?,
        transmission: r("TRANSMISSION")?,
        quantum_efficiency: r("QUANTUM_EFFICIENCY")?,
        integration_time_s: r("INTEGRATION_TIME")?,
        dark_current_per_s: r("DARK_CURRENT")?,
        read_noise: r("READ_NOISE")?,
    })
}

/// A `SAR_DESIGN` request, every keyword required.
fn sar_design(raw: &Raw<'_>) -> Result<SarDesign, ScenarioError> {
    let r = |keyword| raw.real(keyword);
    Ok(SarDesign {
        look_angle_deg: r("LOOK_ANGLE")?,
        wavelength_m: r("WAVELENGTH")?,
        bandwidth_hz: r("BANDWIDTH")?,
        antenna_length_m: r("ANTENNA_LENGTH")?,
        average_power_w: r("AVERAGE_POWER")?,
        antenna_gain: r("ANTENNA_GAIN")?,
        system_temperature_k: r("SYSTEM_TEMPERATURE")?,
        losses: r("LOSSES")?,
        sigma0: r("SIGMA0")?,
        near_look_angle_deg: r("NEAR_LOOK_ANGLE")?,
        far_look_angle_deg: r("FAR_LOOK_ANGLE")?,
        pulse_length_s: r("PULSE_LENGTH")?,
        nadir_length_s: r("NADIR_LENGTH")?,
        prf_hz: r("PRF")?,
    })
}

/// A `COLLISION_RISK` request: every keyword required, `FLUX` once per segment of the table, in
/// the file's order.
fn collision_risk(raw: &Raw<'_>) -> Result<CollisionRisk, ScenarioError> {
    raw.require("FLUX")?;
    let mut fluxes_per_m2_s = Vec::new();
    for &(keyword, line, text, _) in &raw.entries {
        if keyword == "FLUX" {
            fluxes_per_m2_s.push(real(line, keyword, text)?);
        }
    }
    let r = |keyword| raw.real(keyword);
    Ok(CollisionRisk {
        segment_duration_s: r("FLUX_SEGMENT_DURATION")?,
        fluxes_per_m2_s,
        cross_section_m2: r("CROSS_SECTION")?,
        probability_limit: r("PROBABILITY_LIMIT")?,
        shell_half_width_km: r("SHELL_HALF_WIDTH")?,
        hard_body_radius_m: r("HARD_BODY_RADIUS")?,
        position_sigma_m: r("POSITION_SIGMA")?,
        pc_threshold: r("PC_THRESHOLD")?,
    })
}

/// A `CONTACT_PLAN` request: every keyword required, `RATE = <bit/s> <dBHz>` once per step of the
/// rate table, in the file's order.
fn contact_plan(raw: &Raw<'_>) -> Result<ContactPlan, ScenarioError> {
    raw.require("RATE")?;
    let mut rates = Vec::new();
    for &(keyword, line, text, _) in &raw.entries {
        if keyword != "RATE" {
            continue;
        }
        let mut parts = text.split_whitespace();
        let (Some(rate), Some(cn0), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(ScenarioError::MalformedValue { line, keyword });
        };
        rates.push(ContactRate {
            rate_bps: real(line, keyword, rate)?,
            required_cn0_dbhz: real(line, keyword, cn0)?,
        });
    }
    let r = |keyword| raw.real(keyword);
    Ok(ContactPlan {
        tolerance_s: r("TOLERANCE")?,
        eirp_dbw: r("EIRP")?,
        g_over_t_db_k: r("G_OVER_T")?,
        frequency_hz: r("FREQUENCY")?,
        zenith_loss_db: r("ZENITH_ATMOSPHERIC_LOSS")?,
        rates,
    })
}

/// A `LONG_RUN_COVERAGE` request: both keywords optional, `REPEAT = <Np> <Nd>` two unsigned
/// integers.
fn long_run(raw: &Raw<'_>) -> Result<LongRunCoverage, ScenarioError> {
    let repeat = match raw.get("REPEAT") {
        Some((line, text)) => {
            let keyword = "REPEAT";
            let mut parts = text.split_whitespace();
            let (Some(np), Some(nd), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(ScenarioError::MalformedValue { line, keyword });
            };
            let count = |t: &str| {
                t.parse::<u32>()
                    .map_err(|_| ScenarioError::MalformedValue { line, keyword })
            };
            Some(RepeatCycle {
                revolutions: count(np)?,
                days: count(nd)?,
            })
        }
        None => None,
    };
    Ok(LongRunCoverage {
        sensor: raw.get("SENSOR").map(|(_, text)| text.to_owned()),
        repeat,
    })
}

/// The cycle atmosphere's keywords, required by `EXPONENTIAL_CYCLE` and refused by the others.
const CYCLE_ATMOSPHERE: [&str; 4] = [
    "REFERENCE_DENSITY",
    "REFERENCE_ALTITUDE",
    "SCALE_HEIGHT",
    "CYCLE_AMPLITUDE",
];

/// A `LIFETIME` request: the cycle atmosphere's four numbers are required by `EXPONENTIAL_CYCLE`
/// and refused by the atmospheres that read the space weather, `FORECAST` optional for those and
/// refused by `EXPONENTIAL_CYCLE`; `RULE` once per rule, in the file's order.
fn lifetime(raw: &Raw<'_>) -> Result<LifetimeScreening, ScenarioError> {
    let r = |keyword| raw.real(keyword);
    let elements = [
        r("MEAN_SEMI_MAJOR_AXIS")?,
        r("MEAN_ECCENTRICITY")?,
        r("MEAN_INCLINATION")?,
        r("MEAN_RA_OF_ASC_NODE")?,
        r("MEAN_ARG_OF_PERICENTER")?,
        r("MEAN_ANOMALY")?,
    ];
    let (drag_coefficient, area_to_mass_m2_kg) = (r("DRAG_COEFFICIENT")?, r("AREA_TO_MASS")?);
    let (line, model) = raw.require("ATMOSPHERE")?;
    let atmosphere = match model {
        "NRLMSISE00" | "SDTM1" => {
            for keyword in CYCLE_ATMOSPHERE {
                raw.forbid(keyword)?;
            }
            if model == "SDTM1" {
                LifetimeAtmosphere::Sdtm1
            } else {
                LifetimeAtmosphere::Nrlmsise00
            }
        }
        "EXPONENTIAL_CYCLE" => {
            raw.forbid("FORECAST")?;
            LifetimeAtmosphere::ExponentialCycle {
                reference_density_kg_m3: r("REFERENCE_DENSITY")?,
                reference_altitude_km: r("REFERENCE_ALTITUDE")?,
                scale_height_km: r("SCALE_HEIGHT")?,
                cycle_amplitude: r("CYCLE_AMPLITUDE")?,
            }
        }
        _ => {
            return Err(ScenarioError::MalformedValue {
                line,
                keyword: "ATMOSPHERE",
            });
        }
    };
    let forecast = match raw.get("FORECAST") {
        None => None,
        Some((_, "ANALOG_CYCLES")) => Some(LifetimeForecast::AnalogCycles),
        Some((line, _)) => {
            return Err(ScenarioError::MalformedValue {
                line,
                keyword: "FORECAST",
            });
        }
    };
    let (start_line, start_text) = raw.require("FIRST_START")?;
    let first_start = kvn::epoch(start_line, "FIRST_START", start_text).map_err(|_| {
        ScenarioError::MalformedEpoch {
            line: start_line,
            keyword: "FIRST_START",
        }
    })?;
    let starts = raw.count("STARTS")?;
    let times = [r("CYCLE")?, r("HORIZON")?, r("CHUNK")?, r("TOLERANCE")?];
    let (conformal_radius, conformal_source) =
        (r("CONFORMAL_RADIUS")?, raw.text("CONFORMAL_SOURCE")?);
    raw.require("RULE")?;
    let mut rules = Vec::new();
    for &(keyword, line, text, _) in &raw.entries {
        if keyword == "RULE" {
            let rule = LifetimeRule::ALL
                .into_iter()
                .find(|rule| rule.keyword() == text)
                .ok_or(ScenarioError::MalformedValue { line, keyword })?;
            rules.push(rule);
        }
    }
    let [a, e, i, raan, argp, mean_anomaly] = elements;
    let [cycle_s, horizon_s, chunk_s, tolerance_s] = times;
    Ok(LifetimeScreening {
        mean_semi_major_axis_km: a,
        mean_eccentricity: e,
        mean_inclination_deg: i,
        mean_raan_deg: raan,
        mean_arg_of_pericenter_deg: argp,
        mean_anomaly_deg: mean_anomaly,
        drag_coefficient,
        area_to_mass_m2_kg,
        atmosphere,
        forecast,
        first_start,
        starts,
        cycle_s,
        horizon_s,
        chunk_s,
        tolerance_s,
        conformal_radius,
        conformal_source,
        rules,
    })
}

/// A `THERMAL_BALANCE` request: the radiator, the node and the hot and the cold case.
fn thermal_balance(raw: &Raw<'_>) -> Result<ThermalBalance, ScenarioError> {
    let case = |[albedo, infrared, beta, distance]: [&'static str; 4]| {
        Ok::<_, ScenarioError>(ThermalCase {
            albedo: raw.real(albedo)?,
            earth_infrared_w_m2: raw.real(infrared)?,
            beta_deg: raw.real(beta)?,
            sun_distance_km: raw.real(distance)?,
        })
    };
    Ok(ThermalBalance {
        radiator_normal: raw.triple("RADIATOR_NORMAL")?,
        faces: raw.word("FACES", &[("ONE", Faces::One), ("TWO", Faces::Two)])?,
        emittance: raw.real("EMITTANCE")?,
        absorptance: raw.real("ABSORPTANCE")?,
        drawn_off: raw.real("DRAWN_OFF")?,
        radiator_area_m2: raw.real("RADIATOR_AREA")?,
        heat_capacity_j_k: raw.real("HEAT_CAPACITY")?,
        internal_heat_w: raw.real("INTERNAL_HEAT")?,
        shadow: shadow(raw)?,
        hot: case([
            "HOT_ALBEDO",
            "HOT_EARTH_INFRARED",
            "HOT_BETA",
            "HOT_SUN_DISTANCE",
        ])?,
        cold: case([
            "COLD_ALBEDO",
            "COLD_EARTH_INFRARED",
            "COLD_BETA",
            "COLD_SUN_DISTANCE",
        ])?,
    })
}
