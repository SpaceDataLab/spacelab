//! The GeoJSON export (RFC 7946): one `FeatureCollection`, one feature per line. Its numbers read
//! back to the bit and its rings keep the RFC's rules in `tests/exports.rs`.

// GeoJSON and CZML are format names in prose, not code identifiers.
#![allow(clippy::doc_markdown)]
#![allow(
    clippy::many_single_char_names,
    reason = "x, y, z and a, b are the coordinates and the ends of an edge"
)]

use spacelab::zone::Zone as ZoneGeometry;
use spacelab_core::{Angle, Length, Vec3};
use spacelab_earth::{GeodesicLine, SurfacePoint, geodesic_inverse};

use super::geometry::{self, LonLat, Polygon, Undrawable};
use super::{
    ExportError, FOOTPRINT_VERTICES, Json, ZONE_EDGE_SPACING_M, evidence, exact, lines, origin,
    output_id, record_fields, value,
};
use crate::model::{GroundPoint, Scenario, Zone};
use crate::results::{Evidence, GroundTrack, KfoldCoverage, Payload, Status, Study, Value};

/// The study as a GeoJSON `FeatureCollection`: zones, stations, targets, ground tracks, footprints
/// and the k-fold areas (the module docs of `crate::export`).
///
/// The record of the run, and what became of each output, are the collection's foreign member
/// `"spacelab"` (RFC 7946 §6.1). The text is the same bytes for the same study on every run.
///
/// # Errors
///
/// [`ExportError::ScenarioMismatch`] if the study is not `scenario`'s, [`ExportError::Zone`] or
/// [`ExportError::Footprint`] for a region with no drawing, [`ExportError::Time`] for an epoch with
/// no ISO 8601 label, and [`ExportError::NotFinite`] for a number JSON cannot hold.
///
/// ```
/// use spacelab_scenario::{parse_scenario, run, to_geojson};
///
/// let scenario = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = One track
/// EPOCH = 2026-01-01T00:00:00
/// TIME_SYSTEM = UTC
/// DURATION = 600 [s]
/// FORCE_MODEL = TWO_BODY
/// GM = 398600.4418 [km**3/s**2]
/// EARTH_ORIENTATION = NONE
///
/// ORBIT_START
/// NAME = SAT-A
/// SEMI_MAJOR_AXIS = 7000 [km]
/// ECCENTRICITY = 0
/// INCLINATION = 98 [deg]
/// RA_OF_ASC_NODE = 0 [deg]
/// ARG_OF_PERICENTER = 0 [deg]
/// TRUE_ANOMALY = 0 [deg]
/// ORBIT_STOP
///
/// OUTPUT_START
/// TYPE = GROUND_TRACK
/// STEP = 60 [s]
/// OUTPUT_STOP
/// ",
/// )?;
/// let text = to_geojson(&scenario, &run(&scenario)?)?;
/// assert!(text.starts_with("{\"type\":\"FeatureCollection\""));
/// // The track is one feature; its samples' times carry their kind.
/// assert_eq!(text.matches("\"layer\":\"ground_track\"").count(), 1);
/// assert!(text.contains("\"t_s\":[{\"value\":0,\"kind\":\"EXACT\"},{\"value\":60,"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_geojson(scenario: &Scenario, study: &Study) -> Result<String, ExportError> {
    let epoch_ns = origin(scenario, study)?;
    let record = Json::Obj(
        record_fields(&study.record, study, epoch_ns)?
            .into_iter()
            .map(|(k, v)| (k, Json::Str(v)))
            .collect(),
    );
    let mut features = Vec::new();
    for (k, z) in scenario.zones.iter().enumerate() {
        features.push(zone(k, z)?);
    }
    for p in &scenario.stations {
        features.push(ground("station", p));
    }
    for p in &scenario.targets {
        features.push(ground("target", p));
    }
    for (k, o) in study.outputs.iter().enumerate() {
        let Status::Done { evidence, payload } = &o.status else {
            continue;
        };
        match payload {
            Payload::GroundTrack(tracks) => {
                for t in tracks {
                    features.push(track(k, evidence, t));
                }
            }
            Payload::KfoldCoverage(c) => footprints(k, evidence, c, &mut features)?,
            _ => {}
        }
    }
    let mut head = String::from("{\"type\":\"FeatureCollection\",\"spacelab\":");
    record.write(&mut head)?;
    head.push_str(",\"features\":[");
    lines(&head, &features, "]}")
}

fn feature(geometry: Json, properties: Json) -> Json {
    Json::obj([
        ("type", Json::str("Feature")),
        ("geometry", geometry),
        ("properties", properties),
    ])
}

fn position(p: LonLat) -> Json {
    Json::Arr(vec![Json::Num(p[0]), Json::Num(p[1])])
}

fn ring(r: &[LonLat]) -> Json {
    Json::Arr(r.iter().copied().map(position).collect())
}

fn polygons(p: &[Polygon]) -> Json {
    let one = |poly: &Polygon| Json::Arr(poly.iter().map(|r| ring(r)).collect());
    match p {
        [single] => Json::obj([("type", Json::str("Polygon")), ("coordinates", one(single))]),
        _ => Json::obj([
            ("type", Json::str("MultiPolygon")),
            ("coordinates", Json::Arr(p.iter().map(one).collect())),
        ]),
    }
}

fn values(v: impl Iterator<Item = Value>) -> Json {
    Json::Arr(v.map(value).collect())
}

/// A zone's boundary: its vertices as given, and between each two the points of their geodesic at
/// most [`ZONE_EDGE_SPACING_M`] apart.
pub(crate) fn zone_boundary(z: &Zone) -> Option<Vec<LonLat>> {
    let points: Vec<SurfacePoint> = z
        .vertices_deg
        .iter()
        .map(|&(lat, lon)| SurfacePoint {
            latitude: Angle::from_degrees(lat),
            longitude: Angle::from_degrees(lon),
        })
        .collect();
    // The runner's own refusal: an edge whose geodesic is not unique, or edges that cross.
    ZoneGeometry::new(&points).ok()?;
    let mut out = Vec::new();
    for (i, &(lat, lon)) in z.vertices_deg.iter().enumerate() {
        out.push([lon, lat]);
        let (a, b) = (points[i], points[(i + 1) % points.len()]);
        let inverse = geodesic_inverse(a, b).ok()?;
        let length = inverse.distance.metres();
        let parts = (length / ZONE_EDGE_SPACING_M).ceil();
        if parts > 1.0 {
            let line = GeodesicLine::new(a, inverse.azimuth1).ok()?;
            let mut j = 1.0;
            while j < parts {
                let p = line
                    .position(Length::from_metres(length * (j / parts)))
                    .ok()?
                    .point;
                out.push([p.longitude.degrees(), p.latitude.degrees()]);
                j += 1.0;
            }
        }
    }
    Some(out)
}

fn zone(k: usize, z: &Zone) -> Result<Json, ExportError> {
    let refused = ExportError::Zone { zone: k };
    let boundary = zone_boundary(z).ok_or(refused)?;
    let drawn = geometry::region(&boundary).map_err(|_: Undrawable| refused)?;
    Ok(feature(
        polygons(&drawn),
        Json::obj([
            ("layer", Json::str("zone")),
            ("name", Json::str(&z.name)),
            ("access", Json::str(z.access.keyword())),
            ("elevation_mask_deg", value(exact(z.elevation_mask_deg))),
            ("edges", Json::str("GEODESIC")),
            ("edge_spacing_m", value(exact(ZONE_EDGE_SPACING_M))),
        ]),
    ))
}

fn ground(layer: &str, p: &GroundPoint) -> Json {
    feature(
        Json::obj([
            ("type", Json::str("Point")),
            ("coordinates", position([p.longitude_deg, p.latitude_deg])),
        ]),
        Json::obj([
            ("layer", Json::str(layer)),
            ("name", Json::str(&p.name)),
            ("latitude_deg", value(exact(p.latitude_deg))),
            ("longitude_deg", value(exact(p.longitude_deg))),
            ("height_km", value(exact(p.height_km))),
            ("elevation_mask_deg", value(exact(p.elevation_mask_deg))),
        ]),
    )
}

fn track(k: usize, e: &Evidence, t: &GroundTrack) -> Json {
    let points: Vec<LonLat> = t
        .samples
        .iter()
        .map(|s| {
            [
                s.longitude_rad.value.to_degrees(),
                s.latitude_rad.value.to_degrees(),
            ]
        })
        .collect();
    let parts = geometry::polyline(&points);
    let geometry = match parts.as_slice() {
        [] => Json::Null,
        [one] => Json::obj([
            ("type", Json::str("LineString")),
            ("coordinates", ring(one)),
        ]),
        many => Json::obj([
            ("type", Json::str("MultiLineString")),
            (
                "coordinates",
                Json::Arr(many.iter().map(|p| ring(p)).collect()),
            ),
        ]),
    };
    let s = &t.samples;
    feature(
        geometry,
        Json::obj([
            ("layer", Json::str("ground_track")),
            ("output", Json::str(output_id(k))),
            ("satellite", Json::str(&t.satellite)),
            ("evidence", evidence(e)),
            ("t_s", values(s.iter().map(|x| x.t_s))),
            ("latitude_rad", values(s.iter().map(|x| x.latitude_rad))),
            ("longitude_rad", values(s.iter().map(|x| x.longitude_rad))),
            ("height_m", values(s.iter().map(|x| x.height_m))),
        ]),
    )
}

fn footprints(
    k: usize,
    e: &Evidence,
    c: &KfoldCoverage,
    features: &mut Vec<Json>,
) -> Result<(), ExportError> {
    for (i, f) in c.footprints.iter().enumerate() {
        let refused = ExportError::Footprint { index: i };
        let [x, y, z] = f.position_itrf_m.map(|v| v.value);
        let boundary = geometry::cap_boundary(
            Vec3::new(x, y, z),
            f.half_angle_rad.value,
            FOOTPRINT_VERTICES,
        )
        .ok_or(refused)?;
        let drawn = geometry::region(&boundary).map_err(|_| refused)?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "a vertex count is far below 2^53"
        )]
        let vertices = FOOTPRINT_VERTICES as f64;
        features.push(feature(
            polygons(&drawn),
            Json::obj([
                ("layer", Json::str("footprint")),
                ("output", Json::str(output_id(k))),
                ("sensor", Json::str(&c.sensor)),
                ("satellite", Json::str(&f.satellite)),
                ("evidence", evidence(e)),
                ("half_angle_rad", value(f.half_angle_rad)),
                ("position_itrf_m", values(f.position_itrf_m.into_iter())),
                ("boundary_vertices", value(exact(vertices))),
            ]),
        ));
    }
    features.push(feature(
        Json::Null,
        Json::obj([
            ("layer", Json::str("kfold_coverage")),
            ("output", Json::str(output_id(k))),
            ("sensor", Json::str(&c.sensor)),
            ("evidence", evidence(e)),
            ("area_at_least_sr", values(c.at_least_sr.iter().copied())),
        ]),
    ));
    Ok(())
}
