//! Exports of a study for maps and globes: GeoJSON ([`to_geojson`], RFC 7946) and CZML
//! ([`to_czml`], Cesium's scene format). OEM stays the ephemeris format (`spacelab_ndm`); these
//! carry what a map or a timeline draws.
//!
//! **Input.** A [`Scenario`] and the [`Study`] its run returned. The study holds every computed
//! number with its [`Kind`] and its output's [`Evidence`]; the scenario holds the inputs a map also
//! draws: zones, stations and targets. The study's record names the scenario by the SHA-256 of its
//! canonical text, and an export of a scenario with another study is refused
//! ([`ExportError::ScenarioMismatch`]).
//!
//! **Numbers.** A number from the study is written with its kind: in GeoJSON a property object
//! `{"value": v, "kind": "EXACT"}`, with `"lower"` and `"upper"` for an `ENCLOSURE`, `"error"` for
//! a `SAMPLED` value and `"tolerance"` for an `ESTIMATE`; in CZML a custom number property and a
//! `_kind` string property beside it (and `_error`, `_tolerance`, `_lower`, `_upper`). A geometry's coordinates are a drawing of numbers that its
//! feature's properties or its packet's custom properties carry with their kinds. Every number goes
//! through [`crate::format_real`], the shortest decimal that reads back to the same double, so
//! reading a file back gives each number to the bit (G1, `tests/exports.rs`). A number that is not
//! finite has no JSON form and is refused ([`ExportError::NotFinite`]).
//!
//! **Time.** CZML's times are ISO 8601 UTC labels, and the study's times are seconds past the epoch
//! on the naive UTC coordinate, on which every day is 86 400 s long (`crate::run`). An instant `t`
//! is written as the label `t` seconds after the epoch's on that coordinate, its seconds field
//! carrying every digit of `t`'s shortest decimal: the label is the instant the runner computed, and
//! reading it back gives `t` to the bit. A label is never `23:59:60`, since the naive coordinate
//! skips the leap second, and a span across a leap second keeps the labels of its ends: a reader
//! that counts SI seconds between them counts the leap second, which the study's own seconds leave
//! out. CZML's epoch-plus-seconds form is not used: its seconds are elapsed seconds, and they would
//! be one short after each leap second inside the study.
//!
//! **Geometry** (`geometry.rs`). RFC 7946 §3.1.1: positions are `[longitude, latitude]` in degrees
//! on WGS 84, and the line between two positions is straight in them. §3.1.6: "A linear ring MUST
//! follow the right-hand rule with respect to the area it bounds, i.e., exterior rings are
//! counterclockwise, and holes are clockwise", in the longitude–latitude plane, and its first and
//! last positions are identical. §3.1.9: a geometry that crosses the antimeridian is cut in two.
//! A ground track is its samples, cut where a segment drawn the shorter way round meets ±180°. A
//! zone is its geodesic edges, each sampled at most [`ZONE_EDGE_SPACING_M`] apart. A footprint is
//! the [`FOOTPRINT_VERTICES`]-gon inscribed in its cap. A region round one pole is closed along that
//! pole's parallel ±90°; one that holds both poles is the whole map with a clockwise hole. Each
//! limit of the drawing is a row of `docs/limitations.md` (`lim-export-drawing`).
//!
//! **What maps where.** GeoJSON: zones as polygons, stations and targets as points, ground tracks
//! as lines, footprints as polygons, and the k-fold areas as a feature without geometry. CZML: a
//! document packet with the study's clock and record; one packet per output with its status and
//! evidence; per ground-track satellite a packet with its position samples; per access and zone
//! pair a packet whose `availability` is its windows; stations and targets as positions. Orbits, the
//! minimum separation, the beta angle, the eclipse statistics, the power budget, the thermal
//! balance, the Δv budget, the optical and SAR design figures, the collision exposure and the
//! lifetime screening have no place on a map and stay in the results file and the report; their output packet carries their
//! status and evidence.

// GeoJSON and CZML are format names in prose, not code identifiers.
#![allow(clippy::doc_markdown)]

mod czml;
mod geojson;
pub(crate) mod geometry;

use core::fmt;
use core::fmt::Write as _;

use spacelab_core::UtcDateTime;

use crate::model::Scenario;
use crate::results::{Evidence, Kind, Record, Revision, Status, Study, Value};
use crate::write::format_real;

pub use czml::to_czml;
pub use geojson::to_geojson;
pub(crate) use geojson::zone_boundary;

/// The vertices of a footprint's drawn polygon. The great-circle chord between two neighbours dips
/// inside the cap by at most `atan((1 − cos(π/N)) / (2 √cos(π/N)))`, `1.903 883·10⁻⁵` rad or 121.43 m
/// on WGS 84's `a` at `N = 360`, whatever the cap's size (`derivations/footprint_ngon_sag.mac`).
pub const FOOTPRINT_VERTICES: usize = 360;

/// The longest gap, metres along the geodesic, between two drawn points of a zone's edge.
pub const ZONE_EDGE_SPACING_M: f64 = 50_000.0;

/// The row of `docs/limitations.md` that bounds every drawing of an export.
pub(crate) const EXPORT_LIMITATION: &str = "docs/limitations.md#lim-export-drawing";

/// Why a study cannot be exported.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ExportError {
    /// The study's record names another scenario: its SHA-256 is not the scenario's.
    ScenarioMismatch,
    /// A zone has no drawing: its geometry is refused (`spacelab::zone::Zone::new`), or it holds
    /// both poles and its complement crosses the antimeridian.
    Zone {
        /// The zone's index in the scenario's order.
        zone: usize,
    },
    /// A footprint has no drawing: its satellite's position has no direction.
    Footprint {
        /// The footprint's index in its output.
        index: usize,
    },
    /// An instant has no ISO 8601 label: negative, not finite, or outside the years 0000–9999.
    Time {
        /// Seconds past the epoch on the naive UTC coordinate.
        at_s: f64,
    },
    /// A number to write is not finite: JSON has no form for it.
    NotFinite,
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScenarioMismatch => write!(f, "the study's record names another scenario"),
            Self::Zone { zone } => write!(f, "zone #{zone} has no drawing"),
            Self::Footprint { index } => write!(f, "footprint #{index} has no drawing"),
            Self::Time { at_s } => write!(f, "{at_s} s past the epoch has no ISO 8601 label"),
            Self::NotFinite => write!(f, "a number to write is not finite"),
        }
    }
}

impl core::error::Error for ExportError {}

/// A JSON value as the exports build it, written by [`Json::write`] with no whitespace.
#[derive(Debug, Clone)]
pub(crate) enum Json {
    Null,
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub(crate) fn str(s: impl Into<String>) -> Self {
        Self::Str(s.into())
    }

    pub(crate) fn obj<const N: usize>(members: [(&str, Self); N]) -> Self {
        Self::Obj(
            members
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
        )
    }

    /// Append a member to an object; a no-op on anything else.
    pub(crate) fn push(&mut self, key: impl Into<String>, value: Self) {
        if let Self::Obj(m) = self {
            m.push((key.into(), value));
        }
    }

    pub(crate) fn write(&self, out: &mut String) -> Result<(), ExportError> {
        match self {
            Self::Null => out.push_str("null"),
            Self::Num(x) => {
                if !x.is_finite() {
                    return Err(ExportError::NotFinite);
                }
                out.push_str(&format_real(*x));
            }
            Self::Str(s) => string(out, s),
            Self::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write(out)?;
                }
                out.push(']');
            }
            Self::Obj(members) => {
                out.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    string(out, k);
                    out.push(':');
                    v.write(out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

/// A JSON string: `"` and `\` escaped, and every control character as `\u00XX`.
fn string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A JSON array of values, one per line, inside `head` … `tail`: what both formats are, a list of
/// features or of packets.
pub(crate) fn lines(head: &str, items: &[Json], tail: &str) -> Result<String, ExportError> {
    let mut out = String::from(head);
    for (i, item) in items.iter().enumerate() {
        out.push_str(if i == 0 { "\n" } else { ",\n" });
        item.write(&mut out)?;
    }
    out.push('\n');
    out.push_str(tail);
    out.push('\n');
    Ok(out)
}

/// The word a kind is written as.
pub(crate) const fn kind_word(kind: Kind) -> &'static str {
    match kind {
        Kind::Exact => "EXACT",
        Kind::Enclosure { .. } => "ENCLOSURE",
        Kind::Sampled { .. } => "SAMPLED",
        Kind::Estimate { .. } => "ESTIMATE",
    }
}

/// A number and its kind, as a GeoJSON property object.
pub(crate) fn value(v: Value) -> Json {
    let mut o = Json::obj([
        ("value", Json::Num(v.value)),
        ("kind", Json::str(kind_word(v.kind))),
    ]);
    match v.kind {
        Kind::Exact => {}
        Kind::Enclosure { lower, upper } => {
            o.push("lower", Json::Num(lower));
            o.push("upper", Json::Num(upper));
        }
        Kind::Sampled { error } => o.push("error", Json::Num(error)),
        Kind::Estimate { tolerance } => o.push("tolerance", Json::Num(tolerance)),
    }
    o
}

/// An exact input number: a scenario value, or a fixed constant of the drawing.
pub(crate) const fn exact(x: f64) -> Value {
    Value {
        value: x,
        kind: Kind::Exact,
    }
}

pub(crate) fn evidence(e: &Evidence) -> Json {
    let list = |items: &[&str]| Json::Arr(items.iter().map(|s| Json::str(*s)).collect());
    Json::obj([
        ("class", Json::str(e.class.keyword())),
        ("gates", list(e.gates)),
        ("assumptions", list(e.assumptions)),
        ("limitations", list(e.limitations)),
    ])
}

/// The id of the `k`-th output (from 0) in both formats: `output/<k + 1>`.
pub(crate) fn output_id(k: usize) -> String {
    format!("output/{}", k + 1)
}

/// The record and what became of each output, as text fields in a fixed order.
pub(crate) fn record_fields(
    record: &Record,
    study: &Study,
    epoch_ns: i128,
) -> Result<Vec<(String, String)>, ExportError> {
    let date = |(y, m, d): (i32, u8, u8)| format!("{y:04}-{m:02}-{d:02}");
    let (revision, tree) = match record.library_revision {
        Revision::Git { sha1, modified } => (sha1, if modified { "MODIFIED" } else { "CLEAN" }),
        Revision::Unknown => ("UNKNOWN", "UNKNOWN"),
    };
    let mut f: Vec<(String, String)> = vec![
        (
            "scenario_sha256".into(),
            crate::digest::hex(&record.scenario_sha256),
        ),
        ("library".into(), record.library.into()),
        ("library_version".into(), record.library_version.into()),
        ("library_revision".into(), revision.into()),
        ("library_tree".into(), tree.into()),
        ("epoch_utc".into(), label(epoch_ns, 0.0)?),
        ("leap_seconds_updated".into(), date(record.leap_seconds.0)),
        ("leap_seconds_expires".into(), date(record.leap_seconds.1)),
        (
            "earth_orientation".into(),
            record.earth_orientation.keyword().into(),
        ),
    ];
    for (i, input) in record.inputs.iter().enumerate() {
        let p = format!("input_{}_", i + 1);
        f.push((format!("{p}role"), input.role.into()));
        f.push((format!("{p}format"), input.format.into()));
        f.push((format!("{p}sha256"), crate::digest::hex(&input.sha256)));
        f.push((format!("{p}first_day"), date(input.first_day)));
        f.push((format!("{p}last_day"), date(input.last_day)));
        f.push((
            format!("{p}last_observed_day"),
            input.last_observed_day.map_or_else(|| "NONE".into(), date),
        ));
    }
    for (k, o) in study.outputs.iter().enumerate() {
        let status = match &o.status {
            Status::Done { .. } => "DONE".to_owned(),
            Status::Refused { refusal, .. } => format!("REFUSED {}", refusal.keyword()),
            Status::NotYetSupported { reason } => format!("NOT_YET_SUPPORTED {reason}"),
        };
        f.push((output_id(k), format!("{} {status}", o.request.keyword())));
    }
    f.push(("export_limitation".into(), EXPORT_LIMITATION.into()));
    Ok(f)
}

/// The study's origin on the naive UTC coordinate, once the study is known to be the scenario's.
pub(crate) fn origin(scenario: &Scenario, study: &Study) -> Result<i128, ExportError> {
    let digest = crate::digest::sha256(crate::write_scenario(scenario).as_bytes());
    if digest != study.record.scenario_sha256 {
        return Err(ExportError::ScenarioMismatch);
    }
    Ok(study.record.epoch_utc.naive_ns_since_j2000())
}

/// The ISO 8601 UTC label of the instant `t` seconds past `epoch_ns` on the naive UTC coordinate.
///
/// The seconds field holds every digit of `t`'s shortest decimal (the module docs), so parsing the
/// label and subtracting the epoch on the same coordinate gives `t` to the bit.
pub(crate) fn label(epoch_ns: i128, t: f64) -> Result<String, ExportError> {
    let refused = ExportError::Time { at_s: t };
    if !(t.is_finite() && t >= 0.0) {
        return Err(refused);
    }
    // `Display` of an `f64` is its shortest round-trip decimal, never with an exponent.
    let text = format!("{}", t.abs());
    let (whole, fraction) = text.split_once('.').unwrap_or((&text, ""));
    let whole: i128 = whole.parse().map_err(|_| refused)?;
    let (nine, tail) = fraction.split_at(fraction.len().min(9));
    let nine: i128 = format!("{nine:0<9}").parse().map_err(|_| refused)?;
    let ns = whole
        .checked_mul(1_000_000_000)
        .and_then(|w| w.checked_add(nine))
        .and_then(|w| w.checked_add(epoch_ns))
        .ok_or(refused)?;
    let at = UtcDateTime::from_naive_ns_since_j2000(ns, false).ok_or(refused)?;
    if !(0..=9999).contains(&at.year()) {
        return Err(refused);
    }
    let minute = UtcDateTime::new(at.year(), at.month(), at.day(), at.hour(), at.minute(), 0.0)
        .map_err(|_| refused)?
        .naive_ns_since_j2000();
    let within = ns - minute;
    let (second, nanos) = (within / 1_000_000_000, within % 1_000_000_000);
    let mut digits = format!("{nanos:09}{tail}");
    while digits.ends_with('0') {
        digits.pop();
    }
    let mut out = format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{second:02}",
        at.year(),
        at.month(),
        at.day(),
        at.hour(),
        at.minute()
    );
    if !digits.is_empty() {
        out.push('.');
        out.push_str(&digits);
    }
    out.push('Z');
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{ExportError, Json, label, value};
    use crate::results::{Kind, Value};
    use spacelab_core::UtcDateTime;

    /// An estimate is written with its word and its tolerance, not as a sampled value's error.
    #[test]
    fn an_estimate_carries_its_tolerance() {
        let mut out = String::new();
        value(Value {
            value: 0.25,
            kind: Kind::Estimate { tolerance: 1e-3 },
        })
        .write(&mut out)
        .unwrap();
        assert_eq!(out, r#"{"value":0.25,"kind":"ESTIMATE","tolerance":0.001}"#);
    }

    #[test]
    fn a_label_carries_every_digit_of_the_offset() {
        let e = UtcDateTime::new(2026, 3, 20, 0, 0, 0.0)
            .unwrap()
            .naive_ns_since_j2000();
        assert_eq!(label(e, 0.0).unwrap(), "2026-03-20T00:00:00Z");
        assert_eq!(label(e, -0.0).unwrap(), "2026-03-20T00:00:00Z");
        assert_eq!(label(e, 61.5).unwrap(), "2026-03-20T00:01:01.5Z");
        assert_eq!(
            label(e, 357.257_161_617_992_9).unwrap(),
            "2026-03-20T00:05:57.2571616179929Z"
        );
        assert_eq!(
            label(e, 1e-12).unwrap(),
            "2026-03-20T00:00:00.000000000001Z"
        );
        for t in [-1.0, f64::NAN, f64::INFINITY, 1e300] {
            assert!(matches!(label(e, t), Err(ExportError::Time { .. })));
        }
    }

    #[test]
    fn a_string_is_escaped_and_a_non_finite_number_refused() {
        let mut out = String::new();
        Json::str("a \"b\" \\ \u{1}").write(&mut out).unwrap();
        assert_eq!(out, r#""a \"b\" \\ \u0001""#);
        assert_eq!(
            Json::Num(f64::NAN).write(&mut String::new()),
            Err(ExportError::NotFinite)
        );
    }
}
