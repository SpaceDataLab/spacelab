//! The CZML export: a JSON array of packets, one per line, the document packet first. Its numbers
//! and labels read back to the bit and its packets keep their rules in `tests/exports.rs`.

// GeoJSON and CZML are format names in prose, not code identifiers.
#![allow(clippy::doc_markdown)]

use super::{ExportError, Json, exact, kind_word, label, lines, origin, output_id, record_fields};
use crate::model::{GroundPoint, Scenario};
use crate::results::{Evidence, GroundTrack, Kind, Payload, Status, Study, Value, WindowValue};

/// The study as CZML: the document packet with the study's clock and record, one packet per output,
/// the ground-track and access packets under their output's, then the stations and targets (the
/// module docs of `crate::export`).
///
/// These are the rules the packets keep, and `tests/exports.rs` checks them on every file it
/// writes: the document packet, id `"document"` and version `"1.0"`, comes first; every id is
/// unique; every time is an ISO 8601 UTC label (`YYYY-MM-DDThh:mm:ss[.f]Z`); every interval is
/// `start/stop` with `start ≤ stop`, inside the document's clock, and an availability's intervals
/// are in time order and disjoint; time-tagged samples are in increasing time. A number the study
/// carries is a custom property beside its kind.
///
/// # Errors
///
/// [`ExportError::ScenarioMismatch`] if the study is not `scenario`'s, [`ExportError::Time`] for an
/// instant with no ISO 8601 label, and [`ExportError::NotFinite`] for a number JSON cannot hold.
///
/// ```
/// use spacelab_scenario::{parse_scenario, run, to_czml};
///
/// let scenario = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = One satellite over Svalbard
/// EPOCH = 2026-03-20T00:00:00
/// TIME_SYSTEM = UTC
/// DURATION = 7200 [s]
/// FORCE_MODEL = TWO_BODY
/// GM = 398600.4418 [km**3/s**2]
/// EARTH_ORIENTATION = NONE
///
/// ORBIT_START
/// NAME = SAT-A
/// SEMI_MAJOR_AXIS = 7078.137 [km]
/// ECCENTRICITY = 0
/// INCLINATION = 98 [deg]
/// RA_OF_ASC_NODE = 0 [deg]
/// ARG_OF_PERICENTER = 0 [deg]
/// TRUE_ANOMALY = 0 [deg]
/// ORBIT_STOP
///
/// STATION_START
/// NAME = SVALBARD
/// LATITUDE = 78.23 [deg]
/// LONGITUDE = 15.39 [deg]
/// HEIGHT = 0.5 [km]
/// ELEVATION_MASK = 5 [deg]
/// STATION_STOP
///
/// OUTPUT_START
/// TYPE = ACCESS_WINDOWS
/// TOLERANCE = 0.001 [s]
/// OUTPUT_STOP
/// ",
/// )?;
/// let text = to_czml(&scenario, &run(&scenario)?)?;
/// // The document packet first, with the study's clock.
/// assert!(text.starts_with(
///     "[\n{\"id\":\"document\",\"name\":\"One satellite over Svalbard\",\"version\":\"1.0\",\
/// \"clock\":{\"interval\":\"2026-03-20T00:00:00Z/2026-03-20T02:00:00Z\""
/// ));
/// // The pair's windows are its availability; each edge carries its kind.
/// assert!(text.contains("{\"id\":\"output/1/SAT-A/STATION/SVALBARD\",\"parent\":\"output/1\""));
/// assert!(text.contains("\"rise_s_kind\":[{\"interval\":\"2026-03-20T00:"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_czml(scenario: &Scenario, study: &Study) -> Result<String, ExportError> {
    let epoch_ns = origin(scenario, study)?;
    let at = |t: f64| label(epoch_ns, t);
    let (start, stop) = (at(0.0)?, at(scenario.duration_s)?);
    let mut record = Json::Obj(Vec::new());
    for (k, v) in record_fields(&study.record, study, epoch_ns)? {
        record.push(k, string(v));
    }
    let mut packets = vec![Json::obj([
        ("id", Json::str("document")),
        ("name", Json::str(&scenario.name)),
        ("version", Json::str("1.0")),
        (
            "clock",
            Json::obj([
                ("interval", Json::Str(format!("{start}/{stop}"))),
                ("currentTime", Json::str(&start)),
            ]),
        ),
        ("properties", record),
    ])];
    for (k, o) in study.outputs.iter().enumerate() {
        let id = output_id(k);
        let mut properties = Json::obj([("type", string(o.request.keyword()))]);
        match &o.status {
            Status::Done { evidence, .. } => {
                properties.push("status", string("DONE"));
                evidence_properties(&mut properties, evidence);
            }
            Status::Refused { evidence, refusal } => {
                properties.push("status", string("REFUSED"));
                properties.push("reason", string(refusal.keyword()));
                evidence_properties(&mut properties, evidence);
            }
            Status::NotYetSupported { reason } => {
                properties.push("status", string("NOT_YET_SUPPORTED"));
                properties.push("reason", string(*reason));
            }
        }
        packets.push(Json::obj([
            ("id", Json::str(&id)),
            ("name", Json::str(o.request.keyword())),
            ("properties", properties),
        ]));
        let Status::Done { payload, .. } = &o.status else {
            continue;
        };
        match payload {
            Payload::GroundTrack(tracks) => {
                for t in tracks {
                    packets.push(track(&id, t, &at)?);
                }
            }
            Payload::AccessWindows(pairs) => {
                for p in pairs {
                    let pair = [p.satellite.as_str(), p.role.keyword(), p.ground.as_str()];
                    packets.push(windows(&id, pair, &p.windows, &at)?);
                }
            }
            Payload::ZoneAccess(pairs) => {
                for p in pairs {
                    let pair = [p.satellite.as_str(), "ZONE", p.zone.as_str()];
                    packets.push(windows(&id, pair, &p.windows, &at)?);
                }
            }
            _ => {}
        }
    }
    for p in &scenario.stations {
        packets.push(ground("station", p));
    }
    for p in &scenario.targets {
        packets.push(ground("target", p));
    }
    lines("[", &packets, "]")
}

fn string(s: impl Into<String>) -> Json {
    Json::obj([("string", Json::Str(s.into()))])
}

fn number(x: f64) -> Json {
    Json::obj([("number", Json::Num(x))])
}

fn evidence_properties(properties: &mut Json, e: &Evidence) {
    properties.push("evidence", string(e.class.keyword()));
    for (word, items) in [
        ("gate", e.gates),
        ("assumption", e.assumptions),
        ("limitation", e.limitations),
    ] {
        for (i, item) in items.iter().enumerate() {
            properties.push(format!("{word}_{}", i + 1), string(*item));
        }
    }
}

/// A sequence of numbers, each tagged by its instant's label, as custom properties: `name` the
/// sampled numbers, `name_kind` one interval-tagged kind per number, and `name_error`,
/// `name_lower`, `name_upper` the kind parameters of the numbers that have them.
fn sequence(properties: &mut Json, name: &str, tagged: &[(String, Value)]) {
    if tagged.is_empty() {
        return;
    }
    let mut numbers = Vec::with_capacity(2 * tagged.len());
    let mut kinds = Vec::with_capacity(tagged.len());
    let (mut error, mut tolerance) = (Vec::new(), Vec::new());
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    for (when, v) in tagged {
        numbers.push(Json::str(when));
        numbers.push(Json::Num(v.value));
        kinds.push(Json::obj([
            ("interval", Json::Str(format!("{when}/{when}"))),
            ("string", Json::str(kind_word(v.kind))),
        ]));
        match v.kind {
            Kind::Exact => {}
            Kind::Sampled { error: e } => error.extend([Json::str(when), Json::Num(e)]),
            Kind::Estimate { tolerance: t } => tolerance.extend([Json::str(when), Json::Num(t)]),
            Kind::Enclosure { lower: l, upper: u } => {
                lower.extend([Json::str(when), Json::Num(l)]);
                upper.extend([Json::str(when), Json::Num(u)]);
            }
        }
    }
    properties.push(name, Json::obj([("number", Json::Arr(numbers))]));
    properties.push(format!("{name}_kind"), Json::Arr(kinds));
    for (suffix, list) in [
        ("error", error),
        ("tolerance", tolerance),
        ("lower", lower),
        ("upper", upper),
    ] {
        if !list.is_empty() {
            properties.push(
                format!("{name}_{suffix}"),
                Json::obj([("number", Json::Arr(list))]),
            );
        }
    }
}

fn track(
    parent: &str,
    t: &GroundTrack,
    at: &impl Fn(f64) -> Result<String, ExportError>,
) -> Result<Json, ExportError> {
    let mut positions = Vec::with_capacity(4 * t.samples.len());
    let mut labels = Vec::with_capacity(t.samples.len());
    for s in &t.samples {
        let when = at(s.t_s.value)?;
        positions.extend([
            Json::str(&when),
            Json::Num(s.longitude_rad.value.to_degrees()),
            Json::Num(s.latitude_rad.value.to_degrees()),
            Json::Num(s.height_m.value),
        ]);
        labels.push(when);
    }
    let tag = |f: fn(&crate::results::TrackSample) -> Value| -> Vec<(String, Value)> {
        labels
            .iter()
            .cloned()
            .zip(t.samples.iter().map(f))
            .collect()
    };
    let mut properties = Json::obj([("satellite", string(&t.satellite))]);
    sequence(&mut properties, "t_s", &tag(|s| s.t_s));
    sequence(&mut properties, "latitude_rad", &tag(|s| s.latitude_rad));
    sequence(&mut properties, "longitude_rad", &tag(|s| s.longitude_rad));
    sequence(&mut properties, "height_m", &tag(|s| s.height_m));
    let mut packet = Json::obj([
        ("id", Json::Str(format!("{parent}/{}", t.satellite))),
        ("parent", Json::str(parent)),
        ("name", Json::str(&t.satellite)),
    ]);
    if let (Some(first), Some(last)) = (labels.first(), labels.last()) {
        packet.push("availability", Json::Str(format!("{first}/{last}")));
    }
    packet.push(
        "position",
        Json::obj([("cartographicDegrees", Json::Arr(positions))]),
    );
    packet.push("properties", properties);
    Ok(packet)
}

/// A pair's windows as its availability, and their edges with their kinds. `pair` is the
/// satellite, the ground point's role (`STATION`, `TARGET` or `ZONE`) and its name.
fn windows(
    parent: &str,
    pair: [&str; 3],
    w: &[WindowValue],
    at: &impl Fn(f64) -> Result<String, ExportError>,
) -> Result<Json, ExportError> {
    let mut intervals = Vec::with_capacity(w.len());
    let (mut rise, mut set) = (Vec::with_capacity(w.len()), Vec::with_capacity(w.len()));
    for x in w {
        let (r, s) = (at(x.rise_s.value)?, at(x.set_s.value)?);
        intervals.push(Json::Str(format!("{r}/{s}")));
        rise.push((r, x.rise_s));
        set.push((s, x.set_s));
    }
    let [satellite, role, ground] = pair;
    let mut properties = Json::obj([
        ("satellite", string(satellite)),
        ("role", string(role)),
        ("ground", string(ground)),
    ]);
    sequence(&mut properties, "rise_s", &rise);
    sequence(&mut properties, "set_s", &set);
    Ok(Json::obj([
        ("id", Json::Str(format!("{parent}/{}", pair.join("/")))),
        ("parent", Json::str(parent)),
        ("name", Json::Str(pair.join(" "))),
        ("availability", Json::Arr(intervals)),
        ("properties", properties),
    ]))
}

fn ground(role: &str, p: &GroundPoint) -> Json {
    let height_m = p.height_km * 1000.0;
    let mut properties = Json::Obj(Vec::new());
    for (key, v) in [
        ("latitude_deg", p.latitude_deg),
        ("longitude_deg", p.longitude_deg),
        ("height_m", height_m),
        ("elevation_mask_deg", p.elevation_mask_deg),
    ] {
        properties.push(key, number(v));
        properties.push(format!("{key}_kind"), string(kind_word(exact(v).kind)));
    }
    Json::obj([
        ("id", Json::Str(format!("{role}/{}", p.name))),
        ("name", Json::str(&p.name)),
        (
            "position",
            Json::obj([(
                "cartographicDegrees",
                Json::Arr(vec![
                    Json::Num(p.longitude_deg),
                    Json::Num(p.latitude_deg),
                    Json::Num(height_m),
                ]),
            )]),
        ),
        ("properties", properties),
    ])
}
