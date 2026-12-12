//! The GeoJSON and CZML exports (plan 18 Ф31.P).
//!
//! **G1.** Every number the study carries reads back from both files to its bits, with its kind:
//! the track samples, the footprints, the k-fold areas, the window edges, and every instant through
//! its ISO 8601 label. The scenario's zone vertices and ground points read back to the bits the
//! scenario holds. The reader is `export_support`, a minimal JSON reader of the test tree.
//!
//! **S2.** The files keep RFC 7946's structural rules — `[lon, lat]` in range, rings closed, the
//! exterior counter-clockwise and holes clockwise, nothing across the antimeridian unsplit — and the
//! CZML rules `to_czml` states, on the pinned scenario and on random ones; each checker is shown
//! failing on a planted defect (rule 16). The pinned scenario's files are byte-identical run to run
//! and to `tests/golden/export_run.geojson` and `.czml`.
//!
//! **Time.** A span across a leap second, built from the library's own leap-second table, keeps
//! its labels: none is `23:59:60`, each reads back to the study's seconds, and the SI seconds
//! between two labels across the leap are one more than the study's.
//!
//! **Footprints** (T3 (3)). Each drawn vertex is at the cap's angular radius from its centre, and
//! each great-circle chord between neighbours dips inside the cap by the closed form of
//! `derivations/footprint_ngon_sag.mac`, never more than its maximum.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::type_complexity,
    reason = "test code: GeoJSON and CZML are format names, and the checks read best whole"
)]

mod export_support;

use export_support::{J, czml_problems, geojson_problems, parse, seconds_past};
use proptest::prelude::*;
use spacelab_core::{Angle, Length, UtcDateTime, Vec3};
use spacelab_earth::{Geodetic, SurfacePoint, geodesic_direct, geodetic_to_itrf};
use spacelab_fa::{delta_at, utc_to_tai};
use spacelab_scenario::{
    ExportError, FOOTPRINT_VERTICES, FieldOfView, ForceModel, Kind, Orbit, Output, Payload,
    Request, Scenario, Sensor, Status, Study, TimeSystem, Value, Zone, ZoneAccess, parse_scenario,
    run, to_czml, to_geojson,
};

const EXPORT_RUN: &str = include_str!("golden/export_run.scn");
const EXPORT_GEOJSON: &str = include_str!("golden/export_run.geojson");
const EXPORT_CZML: &str = include_str!("golden/export_run.czml");

// ── Helpers ─────────────────────────────────────────────────────────────────────────────────────

/// The text with the value of every `key` member replaced by `*`: the build's revision, which a
/// golden cannot pin.
fn masked(text: &str) -> String {
    let mut out = text.to_owned();
    for key in ["\"library_revision\":", "\"library_tree\":"] {
        let mut from = 0;
        while let Some(at) = out[from..].find(key) {
            let start = from + at + key.len();
            // The value is `"…"` (GeoJSON) or `{"string":"…"}` (CZML): mask the first string.
            let open = start
                + out[start..].find(":\"").map_or_else(
                    || out[start..].find('"').unwrap(),
                    |i| {
                        if out[start..].starts_with('{') {
                            i + 1
                        } else {
                            0
                        }
                    },
                );
            let close = open + 1 + out[open + 1..].find('"').unwrap();
            out.replace_range(open + 1..close, "*");
            from = open + 2;
        }
    }
    out
}

fn assert_pinned(text: &str, golden: &str, name: &str) {
    let text = masked(text);
    if text != golden {
        let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &text).unwrap();
        panic!("the export differs from tests/golden/{name}; this run's is in {path}");
    }
}

fn pinned() -> (Scenario, Study) {
    let s = parse_scenario(EXPORT_RUN).unwrap();
    let study = run(&s).unwrap();
    (s, study)
}

fn epoch_ns(study: &Study) -> i128 {
    study.record.epoch_utc.naive_ns_since_j2000()
}

fn bits(j: Option<&J>) -> Option<u64> {
    j.and_then(J::num).map(f64::to_bits)
}

/// A GeoJSON value object holds `v` to the bit, with its kind and the kind's parameters.
fn same_value(j: &J, v: Value) -> bool {
    let kind = j.get("kind").and_then(J::str);
    let value = bits(j.get("value")) == Some(v.value.to_bits());
    value
        && match v.kind {
            Kind::Exact => kind == Some("EXACT"),
            Kind::Sampled { error } => {
                kind == Some("SAMPLED") && bits(j.get("error")) == Some(error.to_bits())
            }
            Kind::Estimate { tolerance } => {
                kind == Some("ESTIMATE") && bits(j.get("tolerance")) == Some(tolerance.to_bits())
            }
            Kind::Enclosure { lower, upper } => {
                kind == Some("ENCLOSURE")
                    && bits(j.get("lower")) == Some(lower.to_bits())
                    && bits(j.get("upper")) == Some(upper.to_bits())
            }
            _ => false,
        }
}

fn same_values(j: Option<&J>, vs: impl IntoIterator<Item = Value>) -> bool {
    let a = j.map_or(&[][..], J::arr);
    let vs: Vec<Value> = vs.into_iter().collect();
    a.len() == vs.len() && a.iter().zip(vs).all(|(j, v)| same_value(j, v))
}

fn features<'a>(doc: &'a J, layer: &str) -> Vec<&'a J> {
    doc.get("features")
        .unwrap()
        .arr()
        .iter()
        .filter(|f| {
            f.get("properties")
                .and_then(|p| p.get("layer"))
                .and_then(J::str)
                == Some(layer)
        })
        .collect()
}

fn property<'a>(f: &'a J, key: &str) -> Option<&'a J> {
    f.get("properties").and_then(|p| p.get(key))
}

/// Every position of a line or polygon geometry, in file order.
fn all_positions(g: &J) -> Vec<[f64; 2]> {
    fn walk(v: &J, out: &mut Vec<[f64; 2]>) {
        let a = v.arr();
        if a.len() >= 2 && a.iter().all(|x| x.num().is_some()) {
            out.push([a[0].num().unwrap(), a[1].num().unwrap()]);
        } else {
            for x in a {
                walk(x, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(g.get("coordinates").unwrap_or(&J::Null), &mut out);
    out
}

/// `want` occurs in `got` in order, each to the bit; every point of `got` between them is on the
/// antimeridian (where a cut adds it).
fn in_order_with_cuts(got: &[[f64; 2]], want: &[[f64; 2]]) -> bool {
    let mut w = want.iter().peekable();
    for g in got {
        match w.peek() {
            Some(x) if x[0].to_bits() == g[0].to_bits() && x[1].to_bits() == g[1].to_bits() => {
                w.next();
            }
            _ if g[0].abs() == 180.0 => {}
            _ => return false,
        }
    }
    w.next().is_none()
}

/// Every number the study carries, in both files, read back to its bits (G1). Returns what failed.
fn read_back(scenario: &Scenario, study: &Study, geo: &J, czml: &J) -> Vec<String> {
    let mut bad = Vec::new();
    let e = epoch_ns(study);
    let packets = czml.arr();
    let packet = |id: &str| {
        packets
            .iter()
            .find(|p| p.get("id").and_then(J::str) == Some(id))
    };
    // A CZML sequence: the sampled numbers, their labels and their kinds.
    let czml_sequence = |p: &J, name: &str, vs: &[Value], ts: &[f64]| -> bool {
        let props = p.get("properties").unwrap();
        let n = props
            .get(name)
            .and_then(|x| x.get("number"))
            .map_or(&[][..], J::arr);
        let kinds = props.get(&format!("{name}_kind")).map_or(&[][..], J::arr);
        n.len() == 2 * vs.len()
            && kinds.len() == vs.len()
            && n.chunks(2)
                .zip(vs)
                .zip(ts)
                .zip(kinds)
                .all(|(((c, v), t), k)| {
                    let label = c[0].str().unwrap();
                    seconds_past(e, label).map(f64::to_bits) == Some(t.to_bits())
                        && bits(c.get(1)) == Some(v.value.to_bits())
                        && k.get("string").and_then(J::str)
                            == Some(match v.kind {
                                Kind::Exact => "EXACT",
                                Kind::Sampled { .. } => "SAMPLED",
                                Kind::Estimate { .. } => "ESTIMATE",
                                _ => "ENCLOSURE",
                            })
                })
    };
    for (k, o) in study.outputs.iter().enumerate() {
        let Status::Done { payload, .. } = &o.status else {
            continue;
        };
        let id = format!("output/{}", k + 1);
        match payload {
            Payload::GroundTrack(tracks) => {
                let drawn = features(geo, "ground_track");
                for t in tracks {
                    let s = &t.samples;
                    let Some(f) = drawn
                        .iter()
                        .find(|f| property(f, "satellite").and_then(J::str) == Some(&t.satellite))
                    else {
                        bad.push(format!("no GeoJSON track for {}", t.satellite));
                        continue;
                    };
                    let ok = same_values(property(f, "t_s"), s.iter().map(|x| x.t_s))
                        && same_values(
                            property(f, "latitude_rad"),
                            s.iter().map(|x| x.latitude_rad),
                        )
                        && same_values(
                            property(f, "longitude_rad"),
                            s.iter().map(|x| x.longitude_rad),
                        )
                        && same_values(property(f, "height_m"), s.iter().map(|x| x.height_m));
                    let want: Vec<[f64; 2]> = s
                        .iter()
                        .map(|x| {
                            [
                                x.longitude_rad.value.to_degrees(),
                                x.latitude_rad.value.to_degrees(),
                            ]
                        })
                        .collect();
                    if !ok || !in_order_with_cuts(&all_positions(f.get("geometry").unwrap()), &want)
                    {
                        bad.push(format!("GeoJSON track {}", t.satellite));
                    }
                    let p = packet(&format!("{id}/{}", t.satellite)).unwrap();
                    let ts: Vec<f64> = s.iter().map(|x| x.t_s.value).collect();
                    let pos = p
                        .get("position")
                        .unwrap()
                        .get("cartographicDegrees")
                        .unwrap()
                        .arr();
                    let positions_ok = pos.chunks(4).zip(s).all(|(c, x)| {
                        seconds_past(e, c[0].str().unwrap()).map(f64::to_bits)
                            == Some(x.t_s.value.to_bits())
                            && bits(c.get(1)) == Some(x.longitude_rad.value.to_degrees().to_bits())
                            && bits(c.get(2)) == Some(x.latitude_rad.value.to_degrees().to_bits())
                            && bits(c.get(3)) == Some(x.height_m.value.to_bits())
                    }) && pos.len() == 4 * s.len();
                    let seq = |name, f: fn(&spacelab_scenario::TrackSample) -> Value| {
                        czml_sequence(p, name, &s.iter().map(f).collect::<Vec<_>>(), &ts)
                    };
                    if !(positions_ok
                        && seq("t_s", |x| x.t_s)
                        && seq("latitude_rad", |x| x.latitude_rad)
                        && seq("longitude_rad", |x| x.longitude_rad)
                        && seq("height_m", |x| x.height_m))
                    {
                        bad.push(format!("CZML track {}", t.satellite));
                    }
                }
            }
            Payload::KfoldCoverage(c) => {
                let drawn = features(geo, "footprint");
                for fp in &c.footprints {
                    let ok = drawn.iter().any(|f| {
                        property(f, "satellite").and_then(J::str) == Some(&fp.satellite)
                            && property(f, "half_angle_rad")
                                .is_some_and(|j| same_value(j, fp.half_angle_rad))
                            && same_values(property(f, "position_itrf_m"), fp.position_itrf_m)
                    });
                    if !ok {
                        bad.push(format!("footprint {}", fp.satellite));
                    }
                }
                let areas = features(geo, "kfold_coverage");
                if !areas.iter().any(|f| {
                    same_values(
                        property(f, "area_at_least_sr"),
                        c.at_least_sr.iter().copied(),
                    )
                }) {
                    bad.push("k-fold areas".into());
                }
            }
            Payload::AccessWindows(pairs) => {
                for p in pairs {
                    let pid = format!("{id}/{}/{}/{}", p.satellite, p.role.keyword(), p.ground);
                    windows_back(e, packet(&pid), &p.windows, &czml_sequence, &mut bad, &pid);
                }
            }
            Payload::ZoneAccess(pairs) => {
                for p in pairs {
                    let pid = format!("{id}/{}/ZONE/{}", p.satellite, p.zone);
                    windows_back(e, packet(&pid), &p.windows, &czml_sequence, &mut bad, &pid);
                }
            }
            _ => {}
        }
    }
    let zones = features(geo, "zone");
    for z in &scenario.zones {
        let want: Vec<[f64; 2]> = z
            .vertices_deg
            .iter()
            .map(|&(lat, lon)| [lon, lat])
            .collect();
        let found = zones.iter().any(|f| {
            property(f, "name").and_then(J::str) == Some(&z.name)
                && property(f, "elevation_mask_deg").is_some_and(|j| {
                    same_value(
                        j,
                        Value {
                            value: z.elevation_mask_deg,
                            kind: Kind::Exact,
                        },
                    )
                })
                && {
                    let got = all_positions(f.get("geometry").unwrap());
                    want.iter().all(|w| {
                        got.iter().any(|g| {
                            g[0].to_bits() == w[0].to_bits() && g[1].to_bits() == w[1].to_bits()
                        })
                    })
                }
        });
        if !found {
            bad.push(format!("zone {}", z.name));
        }
    }
    for (layer, points) in [
        ("station", &scenario.stations),
        ("target", &scenario.targets),
    ] {
        let drawn = features(geo, layer);
        for p in points {
            let ok = drawn.iter().any(|f| {
                let c = f.get("geometry").unwrap().get("coordinates").unwrap().arr();
                property(f, "name").and_then(J::str) == Some(&p.name)
                    && bits(c.first()) == Some(p.longitude_deg.to_bits())
                    && bits(c.get(1)) == Some(p.latitude_deg.to_bits())
            });
            let cz = packet(&format!("{layer}/{}", p.name))
                .and_then(|q| q.get("position"))
                .and_then(|q| q.get("cartographicDegrees"));
            let cz_ok = cz.is_some_and(|c| {
                let c = c.arr();
                bits(c.first()) == Some(p.longitude_deg.to_bits())
                    && bits(c.get(1)) == Some(p.latitude_deg.to_bits())
            });
            if !(ok && cz_ok) {
                bad.push(format!("{layer} {}", p.name));
            }
        }
    }
    bad
}

fn windows_back(
    e: i128,
    p: Option<&J>,
    w: &[spacelab_scenario::WindowValue],
    seq: &dyn Fn(&J, &str, &[Value], &[f64]) -> bool,
    bad: &mut Vec<String>,
    id: &str,
) {
    let Some(p) = p else {
        bad.push(format!("no packet {id}"));
        return;
    };
    let rise: Vec<Value> = w.iter().map(|x| x.rise_s).collect();
    let set: Vec<Value> = w.iter().map(|x| x.set_s).collect();
    let rt: Vec<f64> = rise.iter().map(|v| v.value).collect();
    let st: Vec<f64> = set.iter().map(|v| v.value).collect();
    let avail = p.get("availability").unwrap().arr();
    let avail_ok = avail.len() == w.len()
        && avail.iter().zip(w).all(|(a, x)| {
            let (r, s) = a.str().unwrap().split_once('/').unwrap();
            seconds_past(e, r).map(f64::to_bits) == Some(x.rise_s.value.to_bits())
                && seconds_past(e, s).map(f64::to_bits) == Some(x.set_s.value.to_bits())
        });
    let error_ok = |name: &str, vs: &[Value]| {
        let got = p
            .get("properties")
            .unwrap()
            .get(name)
            .and_then(|x| x.get("number"))
            .map_or(&[][..], J::arr);
        let want: Vec<u64> = vs
            .iter()
            .filter_map(|v| match v.kind {
                Kind::Sampled { error } => Some(error.to_bits()),
                _ => None,
            })
            .collect();
        got.len() == 2 * want.len()
            && got
                .chunks(2)
                .zip(&want)
                .all(|(c, w)| bits(c.get(1)) == Some(*w))
    };
    if !(avail_ok
        && (w.is_empty() || (seq(p, "rise_s", &rise, &rt) && seq(p, "set_s", &set, &st)))
        && error_ok("rise_s_error", &rise)
        && error_ok("set_s_error", &set))
    {
        bad.push(format!("windows {id}"));
    }
}

// ── The pinned scenario ─────────────────────────────────────────────────────────────────────────

/// The pinned scenario's files are the same bytes run to run and the goldens' (S2).
#[test]
fn the_export_scenario_gives_the_same_bytes() {
    let (s, study) = pinned();
    let (geo, czml) = (
        to_geojson(&s, &study).unwrap(),
        to_czml(&s, &study).unwrap(),
    );
    let again = run(&s).unwrap();
    assert_eq!(geo, to_geojson(&s, &again).unwrap());
    assert_eq!(czml, to_czml(&s, &again).unwrap());
    assert_pinned(&geo, EXPORT_GEOJSON, "export_run.geojson");
    assert_pinned(&czml, EXPORT_CZML, "export_run.czml");
}

/// Every number read back to its bits (G1), and the files' rules kept (S2), on the pinned
/// scenario, with the counts of what was read back.
#[test]
fn the_pinned_files_read_back_and_keep_their_rules() {
    let (s, study) = pinned();
    let geo = parse(&to_geojson(&s, &study).unwrap()).unwrap();
    let czml = parse(&to_czml(&s, &study).unwrap()).unwrap();
    assert_eq!(geojson_problems(&geo), Vec::<String>::new());
    assert_eq!(czml_problems(&czml), Vec::<String>::new());
    assert_eq!(read_back(&s, &study, &geo, &czml), Vec::<String>::new());
    // What the scenario puts in each file: 2 zones, 2 stations, 3 tracks, 3 footprints and one
    // k-fold feature; the document, 5 outputs, 6 zone pairs, 6 access pairs, 3 tracks, 2 stations.
    assert_eq!(geo.get("features").unwrap().arr().len(), 2 + 2 + 3 + 3 + 1);
    assert_eq!(czml.arr().len(), 1 + 5 + 6 + 6 + 3 + 2);
    // The pass crosses the zone: its windows are in the availability, and a track sample is 60 s.
    let pass = czml
        .arr()
        .iter()
        .find(|p| p.get("id").and_then(J::str) == Some("output/1/PASS/ZONE/CYPRUS-ANY"))
        .unwrap();
    assert_eq!(pass.get("availability").unwrap().arr().len(), 1);
}

#[test]
fn a_study_of_another_scenario_is_refused() {
    let (mut s, study) = pinned();
    s.duration_s += 1.0;
    assert_eq!(to_geojson(&s, &study), Err(ExportError::ScenarioMismatch));
    assert_eq!(to_czml(&s, &study), Err(ExportError::ScenarioMismatch));
}

// ── Rule 16: each checker fails on a planted defect ─────────────────────────────────────────────

fn zone_ring(doc: &mut J) -> &mut Vec<J> {
    let f = doc.get_mut("features").unwrap().arr_mut();
    let zone = f
        .iter_mut()
        .find(|x| {
            x.get("properties")
                .and_then(|p| p.get("layer"))
                .and_then(J::str)
                == Some("zone")
        })
        .unwrap();
    let g = zone.get_mut("geometry").unwrap();
    assert_eq!(g.get("type").and_then(J::str), Some("Polygon"));
    g.get_mut("coordinates").unwrap().arr_mut()[0].arr_mut()
}

fn has(problems: &[String], what: &str) -> bool {
    problems.iter().any(|p| p.contains(what))
}

/// Each GeoJSON check, and the read-back (G1), fails on a defect planted for it (rule 16).
#[test]
fn the_geojson_checks_fail_on_planted_defects() {
    let (s, study) = pinned();
    let clean = parse(&to_geojson(&s, &study).unwrap()).unwrap();
    let czml = parse(&to_czml(&s, &study).unwrap()).unwrap();
    assert_eq!(geojson_problems(&clean), Vec::<String>::new());

    let mut reversed = clean.clone();
    zone_ring(&mut reversed).reverse();
    assert!(has(&geojson_problems(&reversed), "not counter-clockwise"));

    let mut unclosed = clean.clone();
    zone_ring(&mut unclosed).pop();
    assert!(has(&geojson_problems(&unclosed), "not closed"));

    // Singapore's longitude, 103.82°, is no latitude; and any swap moves a point off its source.
    let mut swapped = clean.clone();
    for f in swapped.get_mut("features").unwrap().arr_mut() {
        if let Some(g) = f.get_mut("geometry")
            && g.get("type").and_then(J::str) == Some("Point")
        {
            g.get_mut("coordinates").unwrap().arr_mut().reverse();
        }
    }
    assert!(has(
        &geojson_problems(&swapped),
        "is not [lon, lat] in range"
    ));
    assert!(has(
        &read_back(&s, &study, &swapped, &czml),
        "station LIMASSOL"
    ));

    let mut across = clean.clone();
    for f in across.get_mut("features").unwrap().arr_mut() {
        if let Some(g) = f.get_mut("geometry")
            && g.get("type").and_then(J::str) == Some("LineString")
        {
            let c = g.get_mut("coordinates").unwrap().arr_mut();
            c.push(J::Arr(vec![J::Num(179.0), J::Num(0.0)]));
            c.push(J::Arr(vec![J::Num(-179.0), J::Num(0.0)]));
        }
    }
    assert!(has(
        &geojson_problems(&across),
        "crosses the antimeridian unsplit"
    ));

    let mut kindless = clean.clone();
    let f = kindless.get_mut("features").unwrap().arr_mut();
    let station = f
        .iter_mut()
        .find(|x| property(x, "layer").and_then(J::str) == Some("station"))
        .unwrap();
    let J::Obj(m) = station
        .get_mut("properties")
        .unwrap()
        .get_mut("height_km")
        .unwrap()
    else {
        panic!()
    };
    m.retain(|(k, _)| k != "kind");
    assert!(has(
        &geojson_problems(&kindless),
        "a number without its kind"
    ));

    // A bit moved in one number is not read back.
    let mut moved = clean.clone();
    let f = moved.get_mut("features").unwrap().arr_mut();
    let track = f
        .iter_mut()
        .find(|x| property(x, "layer").and_then(J::str) == Some("ground_track"))
        .unwrap();
    let t = track
        .get_mut("properties")
        .unwrap()
        .get_mut("t_s")
        .unwrap()
        .arr_mut()[1]
        .get_mut("value")
        .unwrap();
    *t = J::Num(f64::from_bits(t.num().unwrap().to_bits() + 1));
    assert!(has(&read_back(&s, &study, &moved, &czml), "GeoJSON track"));
}

/// Each CZML check, and the read-back (G1), fails on a defect planted for it (rule 16).
#[test]
fn the_czml_checks_fail_on_planted_defects() {
    let (s, study) = pinned();
    let geo = parse(&to_geojson(&s, &study).unwrap()).unwrap();
    let clean = parse(&to_czml(&s, &study).unwrap()).unwrap();
    assert_eq!(czml_problems(&clean), Vec::<String>::new());
    let find = |doc: &mut J, id: &str| -> usize {
        doc.arr()
            .iter()
            .position(|p| p.get("id").and_then(J::str) == Some(id))
            .unwrap()
    };

    let mut repeated = clean.clone();
    let copy = repeated.arr()[2].clone();
    repeated.arr_mut().push(copy);
    assert!(has(&czml_problems(&repeated), "repeats"));

    let mut second = clean.clone();
    second.arr_mut().swap(0, 1);
    assert!(has(
        &czml_problems(&second),
        "the first packet is not the document packet"
    ));

    let mut backwards = clean.clone();
    let k = find(&mut backwards, "output/1/PASS/ZONE/CYPRUS-ANY");
    let a = &mut backwards.arr_mut()[k]
        .get_mut("availability")
        .unwrap()
        .arr_mut()[0];
    let (r, s2) = a
        .str()
        .unwrap()
        .split_once('/')
        .map(|(r, s)| (r.to_owned(), s.to_owned()))
        .unwrap();
    *a = J::Str(format!("{s2}/{r}"));
    assert!(has(&czml_problems(&backwards), "ends before it starts"));

    let mut unordered = clean.clone();
    let k = find(&mut unordered, "output/1/PASS/ZONE/CYPRUS-ANY");
    let avail = unordered.arr_mut()[k]
        .get_mut("availability")
        .unwrap()
        .arr_mut();
    let one = avail[0].clone();
    avail.insert(0, one);
    assert!(has(
        &czml_problems(&unordered),
        "is not after the interval before it"
    ));

    let mut shuffled = clean.clone();
    let k = find(&mut shuffled, "output/4/PASS");
    let pos = shuffled.arr_mut()[k]
        .get_mut("position")
        .unwrap()
        .get_mut("cartographicDegrees")
        .unwrap()
        .arr_mut();
    let first: Vec<J> = pos.drain(0..4).collect();
    pos.splice(4..4, first);
    assert!(has(
        &czml_problems(&shuffled),
        "samples not in increasing time"
    ));

    let mut kindless = clean.clone();
    let k = find(&mut kindless, "output/4/PASS");
    let J::Obj(m) = kindless.arr_mut()[k].get_mut("properties").unwrap() else {
        panic!()
    };
    m.retain(|(key, _)| key != "t_s_kind");
    assert!(has(&czml_problems(&kindless), "a number without its kind"));

    let mut leap = clean.clone();
    let k = find(&mut leap, "output/1/PASS/ZONE/CYPRUS-ANY");
    let a = &mut leap.arr_mut()[k].get_mut("availability").unwrap().arr_mut()[0];
    *a = J::Str("2026-03-20T00:05:60Z/2026-03-20T00:06:00Z".into());
    assert!(has(&czml_problems(&leap), "is not an interval of labels"));

    let mut moved = clean.clone();
    let k = find(&mut moved, "output/1/PASS/ZONE/CYPRUS-ANY");
    let a = &mut moved.arr_mut()[k]
        .get_mut("availability")
        .unwrap()
        .arr_mut()[0];
    // The window moved to the study's start: a label that reads back to other bits.
    let stop = a.str().unwrap().split_once('/').unwrap().1.to_owned();
    *a = J::Str(format!("2026-03-20T00:00:00Z/{stop}"));
    assert!(has(
        &read_back(&s, &study, &geo, &moved),
        "windows output/1/PASS/ZONE/CYPRUS-ANY"
    ));
}

// ── Time across a leap second ───────────────────────────────────────────────────────────────────

/// The last leap second of the library's table: the first day on which `TAI − UTC` steps.
fn last_leap_day() -> (i32, u8, u8) {
    let mut found = None;
    for year in 1972..=2030 {
        for (month, day) in [(1, 1), (7, 1)] {
            let today = UtcDateTime::from_date(year, month, day).unwrap();
            let (py, pm, pd) = if month == 1 {
                (year - 1, 12, 31)
            } else {
                (year, 6, 30)
            };
            if year == 1972 && month == 1 {
                continue;
            }
            let yesterday = UtcDateTime::from_date(py, pm, pd).unwrap();
            if delta_at(today).unwrap() != delta_at(yesterday).unwrap() {
                found = Some((year, month, day));
            }
        }
    }
    found.unwrap()
}

fn one_satellite(epoch: UtcDateTime, duration_s: f64, outputs: Vec<Request>) -> Scenario {
    Scenario {
        comments: Vec::new(),
        name: "Export".into(),
        epoch,
        time_system: TimeSystem::Utc,
        duration_s,
        force_model: ForceModel::TwoBody {
            gm_km3_s2: 398_600.441_8,
        },
        earth_orientation: spacelab_scenario::EarthOrientation::None,
        orbits: vec![orbit("SAT-A", 7000.0, 0.0, 98.0, 0.0, 0.0, 0.0)],
        walkers: Vec::new(),
        sensors: Vec::new(),
        stations: Vec::new(),
        targets: Vec::new(),
        zones: Vec::new(),
        delta_v_items: Vec::new(),
        outputs: outputs
            .into_iter()
            .map(|request| Output {
                comments: Vec::new(),
                request,
            })
            .collect(),
    }
}

fn orbit(name: &str, a: f64, e: f64, i: f64, raan: f64, argp: f64, nu: f64) -> Orbit {
    Orbit {
        comments: Vec::new(),
        name: name.into(),
        semi_major_axis_km: a,
        eccentricity: e,
        inclination_deg: i,
        raan_deg: raan,
        arg_of_pericenter_deg: argp,
        true_anomaly_deg: nu,
    }
}

/// A track sampled every 30 s from two minutes before the table's last leap second: its labels
/// skip `23:59:60`, read back to the study's seconds, and span one SI second more than those (G3).
#[test]
fn a_span_across_a_leap_second_keeps_its_labels() {
    let (y, m, d) = last_leap_day();
    assert_eq!(
        (y, m, d),
        (2017, 1, 1),
        "the table's last leap second is the end of 2016"
    );
    let midnight = UtcDateTime::from_date(y, m, d)
        .unwrap()
        .naive_ns_since_j2000();
    let epoch = UtcDateTime::from_naive_ns_since_j2000(midnight - 120_000_000_000, false).unwrap();
    let s = one_satellite(epoch, 240.0, vec![Request::GroundTrack { step_s: 30.0 }]);
    let study = run(&s).unwrap();
    let czml = parse(&to_czml(&s, &study).unwrap()).unwrap();
    assert_eq!(czml_problems(&czml), Vec::<String>::new());
    assert_eq!(
        read_back(
            &s,
            &study,
            &parse(&to_geojson(&s, &study).unwrap()).unwrap(),
            &czml
        ),
        Vec::<String>::new()
    );
    let p = czml
        .arr()
        .iter()
        .find(|p| p.get("id").and_then(J::str) == Some("output/1/SAT-A"))
        .unwrap();
    let labels: Vec<&str> = p
        .get("position")
        .unwrap()
        .get("cartographicDegrees")
        .unwrap()
        .arr()
        .chunks(4)
        .map(|c| c[0].str().unwrap())
        .collect();
    assert_eq!(
        labels,
        [
            "2016-12-31T23:58:00Z",
            "2016-12-31T23:58:30Z",
            "2016-12-31T23:59:00Z",
            "2016-12-31T23:59:30Z",
            "2017-01-01T00:00:00Z",
            "2017-01-01T00:00:30Z",
            "2017-01-01T00:01:00Z",
            "2017-01-01T00:01:30Z",
            "2017-01-01T00:02:00Z",
        ]
    );
    // Between 23:59:30 and 00:00:30 the study counts 60 s; the labels hold 61 SI seconds.
    let tai = |l: &str| {
        let (ns, _) = export_support::label(l).unwrap();
        let utc = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
        utc_to_tai(utc).unwrap().ns_since_j2000()
    };
    assert_eq!(tai(labels[5]) - tai(labels[3]), 61_000_000_000);
    let e = epoch_ns(&study);
    assert_eq!(
        seconds_past(e, labels[5]).unwrap() - seconds_past(e, labels[3]).unwrap(),
        60.0
    );
}

// ── Footprints against the closed form (T3 (3)) ─────────────────────────────────────────────────

/// The chord's dip for a cap of radius `theta` drawn with `n` vertices, and its maximum over
/// `theta`: `derivations/footprint_ngon_sag.mac` (1) and (3).
fn sag(theta: f64, n: usize) -> (f64, f64) {
    let c = (core::f64::consts::PI / n as f64).cos();
    (
        theta - (theta.tan() * c).atan(),
        ((1.0 - c) / (2.0 * c.sqrt())).atan(),
    )
}

fn direction(lon_deg: f64, lat_deg: f64) -> Vec3 {
    let p = geodetic_to_itrf(Geodetic {
        latitude: Angle::from_degrees(lat_deg),
        longitude: Angle::from_degrees(lon_deg),
        height: Length::from_metres(0.0),
    })
    .vector;
    p.scale(1.0 / p.norm())
}

fn angle(a: Vec3, b: Vec3) -> f64 {
    a.cross(b).norm().atan2(a.dot(b))
}

// ── Random scenarios (S2, G1) ───────────────────────────────────────────────────────────────────

prop_compose! {
    fn random_orbit(k: usize)(
        perigee in 6700.0..20000.0_f64,
        e in 0.0..0.3_f64,
        i in 0.0..180.0_f64,
        raan in -180.0..540.0_f64,
        argp in 0.0..360.0_f64,
        nu in 0.0..360.0_f64,
    ) -> Orbit {
        orbit(&format!("S{k}"), perigee / (1.0 - e), e, i, raan, argp, nu)
    }
}

prop_compose! {
    /// A regular polygon about a random centre, its vertices on geodesics from it, counter-clockwise
    /// seen from outside; reversed, the complement.
    fn random_zone(k: usize)(
        lat in -89.0..89.0_f64,
        lon in -180.0..180.0_f64,
        radius_km in 10.0..4000.0_f64,
        n in 3_usize..8,
        turn in 0.0..360.0_f64,
        reversed in any::<bool>(),
    ) -> Zone {
        let centre = SurfacePoint { latitude: Angle::from_degrees(lat), longitude: Angle::from_degrees(lon) };
        let mut vertices_deg: Vec<(f64, f64)> = (0..n)
            .map(|j| {
                let azimuth = turn - 360.0 * j as f64 / n as f64;
                let p = geodesic_direct(centre, Angle::from_degrees(azimuth), Length::from_kilometres(radius_km)).unwrap().point;
                (p.latitude.degrees(), p.longitude.degrees())
            })
            .collect();
        if reversed {
            vertices_deg.reverse();
        }
        // A reversed zone is named with an `R`: it holds both poles.
        let name = format!("Z{k}{}", if reversed { "R" } else { "" });
        Zone { comments: Vec::new(), name, access: ZoneAccess::Any, elevation_mask_deg: 0.0, vertices_deg }
    }
}

prop_compose! {
    fn random_scenario()(
        orbits in (random_orbit(1), random_orbit(2), random_orbit(3)),
        zones in (random_zone(1), random_zone(2)),
        half_angle in 1.0..89.0_f64,
        min_elevation in 0.0..30.0_f64,
        duration in 600.0..12000.0_f64,
        step in 20.0..400.0_f64,
        epoch_s in 0_u32..86_400,
    ) -> Scenario {
        let epoch = UtcDateTime::from_naive_ns_since_j2000(
            UtcDateTime::from_date(2026, 3, 20).unwrap().naive_ns_since_j2000() + i128::from(epoch_s) * 1_000_000_000,
            false,
        ).unwrap();
        let mut s = one_satellite(epoch, duration, vec![
            Request::GroundTrack { step_s: step },
            Request::KfoldCoverage { sensor: "CAM".into() },
        ]);
        s.orbits = vec![orbits.0, orbits.1, orbits.2];
        s.sensors = vec![Sensor {
            comments: Vec::new(),
            name: "CAM".into(),
            fov: FieldOfView::Cone { half_angle_deg: half_angle },
            min_elevation_deg: Some(min_elevation),
        }];
        s.zones = vec![zones.0, zones.1];
        s
    }
}

proptest! {
    // Each case runs a three-satellite study with its tracks through the full CIO chain, unoptimised.
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// (G1) and (S2) over random studies: tracks across the antimeridian and over the poles, footprints
    /// round a pole and across the antimeridian, zones small and large and their complements. A zone
    /// the export refuses is one whose complement crosses the antimeridian, typed; the run then
    /// leaves it out and exports the rest.
    #[test]
    fn random_studies_export_by_the_rules(mut s in random_scenario()) {
        // Only a reversed polygon, which holds both poles, may be refused; it is left out and the
        // rest exported.
        while let Err(ExportError::Zone { zone }) = to_geojson(&s, &run(&s).unwrap()) {
            prop_assert!(s.zones[zone].name.ends_with('R'), "{:?}", s.zones[zone]);
            s.zones.remove(zone);
        }
        let study = run(&s).unwrap();
        let geo = parse(&to_geojson(&s, &study).unwrap()).unwrap();
        let czml = parse(&to_czml(&s, &study).unwrap()).unwrap();
        prop_assert_eq!(geojson_problems(&geo), Vec::<String>::new());
        prop_assert_eq!(czml_problems(&czml), Vec::<String>::new());
        prop_assert_eq!(read_back(&s, &study, &geo, &czml), Vec::<String>::new());
    }

    /// Each footprint vertex is at the cap's radius from its centre, and each great-circle chord
    /// dips inside by the closed form, never more than its maximum (G3, `footprint_ngon_sag.mac`).
    #[test]
    fn footprint_vertices_are_on_the_cap_and_chords_dip_by_the_closed_form(mut s in random_scenario()) {
        s.zones.clear();
        let study = run(&s).unwrap();
        let Status::Done { payload: Payload::KfoldCoverage(c), .. } = &study.outputs[1].status else {
            return Err(TestCaseError::fail("no coverage"));
        };
        let geo = parse(&to_geojson(&s, &study).unwrap()).unwrap();
        for (f, fp) in features(&geo, "footprint").iter().zip(&c.footprints) {
            let [x, y, z] = fp.position_itrf_m.map(|v| v.value);
            let u = Vec3::new(x, y, z).scale(1.0 / Vec3::new(x, y, z).norm());
            let theta = fp.half_angle_rad.value;
            let (dip, max) = sag(theta, FOOTPRINT_VERTICES);
            prop_assert!(dip <= max * (1.0 + 1e-9));
            // The boundary vertices are the drawn points off the antimeridian and off the poles.
            let on_cap: Vec<Vec3> = all_positions(f.get("geometry").unwrap())
                .into_iter()
                .filter(|p| p[0].abs() != 180.0 && p[1].abs() != 90.0)
                .map(|p| direction(p[0], p[1]))
                .collect();
            prop_assert!(on_cap.len() >= FOOTPRINT_VERTICES - 2);
            for v in &on_cap {
                prop_assert!((angle(u, *v) - theta).abs() < 1e-11, "{} {}", angle(u, *v), theta);
            }
            // Two neighbours on the boundary are this far apart; a ring's closing repeat, or the two
            // ends of a cut, are not.
            let neighbours = 2.0 * (theta.sin() * (core::f64::consts::PI / FOOTPRINT_VERTICES as f64).sin()).asin();
            let mut chords = 0;
            for w in on_cap.windows(2) {
                let gap = angle(w[0], w[1]);
                if (gap - neighbours).abs() < 1e-6 * neighbours {
                    chords += 1;
                    let mid = w[0] + w[1];
                    let depth = theta - angle(u, mid.scale(1.0 / mid.norm()));
                    prop_assert!((depth - dip).abs() < 1e-11 + 1e-6 * dip, "{depth} {dip}");
                }
            }
            prop_assert!(chords >= FOOTPRINT_VERTICES - 4, "{chords}");
        }
    }

}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// Every instant's label reads back to its bits, from epochs with fractional seconds and near
    /// the table's leap seconds.
    #[test]
    fn every_label_reads_back_to_its_seconds(
        epoch_ns in 0_i128..(40_i128 * 365 * 86_400 * 1_000_000_000),
        t in (1_u64..0x4170_0000_0000_0000).prop_map(f64::from_bits),
    ) {
        let epoch = UtcDateTime::from_naive_ns_since_j2000(epoch_ns - 788_918_400_000_000_000, false).unwrap();
        let mut s = one_satellite(epoch, t, vec![Request::AccessWindows { tolerance_s: 1.0 }]);
        s.stations.clear();
        let study = run(&s).unwrap();
        let czml = parse(&to_czml(&s, &study).unwrap()).unwrap();
        let interval = czml.arr()[0].get("clock").unwrap().get("interval").unwrap().str().unwrap().to_owned();
        let (start, stop) = interval.split_once('/').unwrap();
        let e = epoch_ns_of(&study);
        prop_assert_eq!(seconds_past(e, start).unwrap().to_bits(), 0.0_f64.to_bits());
        prop_assert_eq!(seconds_past(e, stop).unwrap().to_bits(), t.to_bits());
    }
}

fn epoch_ns_of(study: &Study) -> i128 {
    epoch_ns(study)
}
