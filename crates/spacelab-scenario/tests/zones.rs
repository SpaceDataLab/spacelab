//! Zone access and the minimum separation inside a Walker shell, composed right.
//!
//! The gates: G1 — set identities that hold whatever the orbit: a zone that is the whole Earth but a
//! small hole the satellite's view cannot fit in is in `ANY` access for the whole study and never in
//! `ALL` access; a zone cut in two along a geodesic is in `ANY` access exactly when one of its halves
//! is, and in `ALL` access exactly when both are; a zone in `ANY` access holds the access of each of
//! its points, and in `ALL` access is held by it. G2 — every zone-access edge is a sign change of
//! the zone's function, recomputed from the library's primitives rather than the runner's closure.
//! G3 — a shell of one plane keeps its satellites `2a sin(π/S)` apart. S2 — a dense scan finds no
//! instant in access outside a window, and the results text of a pinned scenario is byte-identical
//! run to run and to `tests/golden/zone_run.results`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use spacelab::access::ZoneConstraint;
use spacelab::zone::Zone;
use spacelab::{EopSource, earth_orientation_at};
use spacelab_core::{Angle, UtcDateTime, Vec3};
use spacelab_earth::SurfacePoint;
use spacelab_elements::KeplerianElements;
use spacelab_fa::utc_to_tai;
use spacelab_frames::{Gcrf, Position, gcrf_to_itrf};
use spacelab_scenario::{
    ForceModel, GroundPoint, Kind, Output, Payload, Refusal, Request, Scenario, Status, Study,
    WindowValue, ZoneAccess, parse_scenario, run, write_results, write_scenario,
};

const ZONE_RUN: &str = include_str!("golden/zone_run.scn");
const ZONE_RESULTS: &str = include_str!("golden/zone_run.results");

/// The satellites of a two-body scenario by name, their elements rebuilt from the file by hand.
fn flown(s: &Scenario) -> Vec<(String, KeplerianElements)> {
    assert!(matches!(s.force_model, ForceModel::TwoBody { .. }));
    let mu = s.force_model.gm_km3_s2() * 1e9;
    let mut out = Vec::new();
    for o in &s.orbits {
        out.push(KeplerianElements {
            semi_major_axis: o.semi_major_axis_km * 1000.0,
            eccentricity: o.eccentricity,
            inclination: Angle::from_degrees(o.inclination_deg),
            raan: Angle::from_degrees(o.raan_deg),
            arg_periapsis: Angle::from_degrees(o.arg_of_pericenter_deg),
            true_anomaly: Angle::from_degrees(o.true_anomaly_deg),
            mu,
        });
    }
    for w in &s.walkers {
        spacelab_constellation::Walker {
            pattern: match w.pattern {
                spacelab_scenario::WalkerPattern::Delta => {
                    spacelab_constellation::WalkerPattern::Delta
                }
                _ => spacelab_constellation::WalkerPattern::Star,
            },
            inclination: Angle::from_degrees(w.inclination_deg),
            planes: w.planes,
            per_plane: w.per_plane,
            phasing: w.phasing,
            semi_major_axis: w.semi_major_axis_km * 1000.0,
            mu,
        }
        .generate(|e| out.push(e));
    }
    s.satellite_names().into_iter().zip(out).collect()
}

/// The ITRF position `t` seconds past `start` on the naive UTC clock: two-body `propagate` over the
/// TAI seconds, then the CIO chain with no Earth orientation data.
fn itrf(elements: &KeplerianElements, start: UtcDateTime, t: f64) -> Vec3 {
    let ns = start.naive_ns_since_j2000() + (t * 1e9).round() as i128;
    let label = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
    let dt = (utc_to_tai(label).unwrap().ns_since_j2000()
        - utc_to_tai(start).unwrap().ns_since_j2000()) as f64
        / 1e9;
    let o = earth_orientation_at(label, EopSource::NoEop)
        .unwrap()
        .orientation;
    let zero = Angle::from_radians(0.0);
    gcrf_to_itrf(o.ut1, o.tt, o.xp, o.yp, zero, zero, o.lod_seconds)
        .unwrap()
        .position(Position::<Gcrf>::new(elements.propagate(dt).to_state().0))
        .vector
}

fn zone(z: &spacelab_scenario::Zone) -> Zone {
    let vertices: Vec<SurfacePoint> = z
        .vertices_deg
        .iter()
        .map(|&(lat, lon)| SurfacePoint {
            latitude: Angle::from_degrees(lat),
            longitude: Angle::from_degrees(lon),
        })
        .collect();
    Zone::new(&vertices).unwrap()
}

fn points(access: ZoneAccess) -> spacelab::access::ZoneAccess {
    match access {
        ZoneAccess::Any => spacelab::access::ZoneAccess::Any,
        _ => spacelab::access::ZoneAccess::All,
    }
}

fn zone_section(
    name: &str,
    access: ZoneAccess,
    mask: f64,
    v: &[(f64, f64)],
) -> spacelab_scenario::Zone {
    spacelab_scenario::Zone {
        comments: Vec::new(),
        name: name.into(),
        access,
        elevation_mask_deg: mask,
        vertices_deg: v.to_vec(),
    }
}

/// `(satellite, zone, windows)` of the study's zone-access output.
fn zone_pairs(study: &Study) -> Vec<(String, String, Vec<WindowValue>)> {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::ZoneAccess(p),
                ..
            } => Some(
                p.iter()
                    .map(|z| (z.satellite.clone(), z.zone.clone(), z.windows.clone()))
                    .collect(),
            ),
            _ => None,
        })
        .expect("a zone-access output")
}

fn windows_of<'a>(
    pairs: &'a [(String, String, Vec<WindowValue>)],
    sat: &str,
    zone: &str,
) -> &'a [WindowValue] {
    &pairs
        .iter()
        .find(|p| p.0 == sat && p.1 == zone)
        .expect("the pair")
        .2
}

/// The error of a window's located edge; an edge cut at the study's start or end is `EXACT`.
fn error_of(w: &WindowValue) -> f64 {
    match (w.rise_s.kind, w.set_s.kind) {
        (Kind::Sampled { error }, _) | (_, Kind::Sampled { error }) => error,
        _ => panic!("a window cut at both ends has no located edge: {w:?}"),
    }
}

/// The pinned scenario with only its zone output and without its Walker pair, for the tests that
/// recompute: one satellite that rises over Cyprus a few minutes into the study.
fn zone_scenario() -> Scenario {
    let mut s = parse_scenario(ZONE_RUN).unwrap();
    s.walkers.clear();
    s.outputs
        .retain(|o| matches!(o.request, Request::ZoneAccess { .. }));
    s
}

/// Every zone-access edge strictly inside the study is a sign change of `ZoneConstraint::g` within
/// its stated error, rising at a rise and falling at a set, recomputed from the primitives (G2).
#[test]
fn every_zone_edge_is_a_root_of_the_zone_function() {
    let s = zone_scenario();
    let study = run(&s).unwrap();
    let sats = flown(&s);
    let start = study.record.epoch_utc;
    let mut checked = 0;
    for (sat, name, windows) in zone_pairs(&study) {
        let elements = &sats.iter().find(|x| x.0 == sat).unwrap().1;
        let section = s.zones.iter().find(|z| z.name == name).unwrap();
        let z = zone(section);
        let c = ZoneConstraint::new(
            &z,
            points(section.access),
            section.elevation_mask_deg.to_radians(),
        )
        .unwrap();
        let g = |t: f64| c.g(itrf(elements, start, t)).unwrap();
        for w in &windows {
            for (edge, rising) in [(w.rise_s, true), (w.set_s, false)] {
                let at = edge.value;
                let end = if rising { 0.0 } else { s.duration_s };
                let Kind::Sampled { error } = edge.kind else {
                    // Cut at the study's own end, where the window holds: not a root.
                    assert!(
                        edge.kind == Kind::Exact && at == end && g(at) >= 0.0,
                        "{edge:?}"
                    );
                    continue;
                };
                assert!(at != end || g(at) < 0.0, "a cut edge is EXACT: {edge:?}");
                let (before, after) = (g(at - error), g(at + error));
                assert!(
                    if rising {
                        before <= 0.0 && after >= 0.0
                    } else {
                        before >= 0.0 && after <= 0.0
                    },
                    "{sat} over {name} at {at}: g = {before}, {after}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 3, "only {checked} edges");
}

/// The samples every `step` seconds at which the zone's function is positive and no window holds
/// the instant (S2).
fn missed(s: &Scenario, study: &Study, step: f64) -> usize {
    let sats = flown(s);
    let start = study.record.epoch_utc;
    let mut missed = 0;
    for (sat, name, windows) in zone_pairs(study) {
        let elements = &sats.iter().find(|x| x.0 == sat).unwrap().1;
        let section = s.zones.iter().find(|z| z.name == name).unwrap();
        let z = zone(section);
        let c = ZoneConstraint::new(
            &z,
            points(section.access),
            section.elevation_mask_deg.to_radians(),
        )
        .unwrap();
        let mut t = 0.0;
        while t <= s.duration_s {
            let inside = windows
                .iter()
                .any(|w| t >= w.rise_s.value - 1e-2 && t <= w.set_s.value + 1e-2);
            if !inside && c.g(itrf(elements, start, t)).unwrap() > 0.0 {
                missed += 1;
            }
            t += step;
        }
    }
    missed
}

/// A 20 s scan finds no instant in zone access outside a window, and the same checker catches a
/// window deleted from the results (S2; rule 16).
#[test]
fn a_dense_scan_finds_no_zone_access_outside_a_window() {
    let s = zone_scenario();
    let mut study = run(&s).unwrap();
    assert_eq!(missed(&s, &study, 20.0), 0);
    let Status::Done {
        payload: Payload::ZoneAccess(pairs),
        ..
    } = &mut study.outputs[0].status
    else {
        panic!("zone access not computed");
    };
    let pair = pairs.iter_mut().find(|p| !p.windows.is_empty()).unwrap();
    pair.windows.remove(0);
    assert!(missed(&s, &study, 20.0) > 0);
}

/// The pinned scenario gives the same results bytes on every run, through a write and a re-read of
/// the scenario too, and the bytes are the pinned file's (S2 on this platform; Ф32.C runs it on the
/// others).
#[test]
fn the_zone_scenario_gives_the_same_bytes() {
    let s = parse_scenario(ZONE_RUN).unwrap();
    let first = write_results(&run(&s).unwrap());
    let again = write_results(&run(&parse_scenario(&write_scenario(&s)).unwrap()).unwrap());
    assert_eq!(first, again);
    let first = masked(&first);
    if first != ZONE_RESULTS {
        let path = format!("{}/zone_run.results", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &first).unwrap();
        panic!("the results differ from tests/golden/zone_run.results; this run's are in {path}");
    }
}

/// The results text with the two lines that name the build masked, as `tests/run.rs` masks them:
/// the revision moves with every commit.
fn masked(text: &str) -> String {
    text.lines()
        .map(|l| {
            if l.starts_with("LIBRARY_REVISION = ") {
                "LIBRARY_REVISION = *".to_owned()
            } else if l.starts_with("LIBRARY_TREE = ") {
                "LIBRARY_TREE = *".to_owned()
            } else {
                l.to_owned()
            }
        })
        .map(|l| l + "\n")
        .collect()
}

/// Every number in the pinned outputs carries exactly one kind, and every window edge is SAMPLED but
/// one cut at the study's start or end, which is EXACT; every cited limitation is an anchor of `docs/limitations.md` and every gate a file.
#[test]
fn every_zone_number_carries_its_kind_and_every_citation_exists() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/limitations.md")).unwrap();
    let span = parse_scenario(ZONE_RUN).unwrap().duration_s;
    let (mut numeric, mut cited, mut inside) = (0, 0, false);
    for line in ZONE_RESULTS.lines() {
        match line {
            "OUTPUT_START" => inside = true,
            "OUTPUT_STOP" => inside = false,
            _ => {}
        }
        let Some((key, value)) = line.split_once(" = ") else {
            continue;
        };
        if !inside {
            continue;
        }
        match key {
            "LIMITATION" => {
                let (path, id) = value.split_once('#').unwrap();
                assert_eq!(path, "docs/limitations.md");
                assert_eq!(
                    doc.matches(&format!("<a id=\"{id}\"></a>")).count(),
                    1,
                    "{id}"
                );
                cited += 1;
                continue;
            }
            "GATE" => {
                assert!(root.join(value).is_file(), "{value}");
                continue;
            }
            "TYPE" | "EVIDENCE" | "ASSUMPTION" | "STATUS" | "PAIR" | "SHELL" => continue,
            _ => {}
        }
        let tokens: Vec<&str> = value.split_whitespace().collect();
        assert!(tokens.iter().any(|t| t.parse::<f64>().is_ok()), "{line}");
        numeric += 1;
        let kinds: Vec<&&str> = tokens
            .iter()
            .filter(|t| ["EXACT", "ENCLOSURE", "SAMPLED", "ESTIMATE"].contains(t))
            .collect();
        assert_eq!(kinds.len(), 1, "{line}");
        if matches!(key, "RISE" | "SET") {
            let t: f64 = tokens[0].parse().unwrap();
            let cut = (key == "RISE" && t == 0.0) || (key == "SET" && t == span);
            assert_eq!(*kinds[0], if cut { "EXACT" } else { "SAMPLED" }, "{line}");
        }
    }
    assert_eq!((numeric, cited), (17, 6));
}

/// The one satellite over zones built in code.
fn over(zones: Vec<spacelab_scenario::Zone>) -> (Scenario, Study) {
    let mut s = zone_scenario();
    s.zones = zones;
    let study = run(&s).unwrap();
    (s, study)
}

/// A zone that is the whole Earth but a 1° hole near the north pole, past the 53° the orbit's
/// ground track reaches: some point of it sees the satellite at 20° throughout, since the cap seen
/// at 20° from 700 km (12° of arc) cannot fit in the hole; at 90° its nadir is in it throughout; and
/// not every point of it ever sees the satellite, since the far side never does (G1).
#[test]
fn the_world_but_a_hole_is_in_any_access_always_and_in_all_access_never() {
    // The hole counter-clockwise seen from outside; reversed, the zone is its complement.
    let hole = [(85.0, 0.0), (85.0, 1.0), (86.0, 0.5)];
    let world: Vec<(f64, f64)> = hole.iter().rev().copied().collect();
    let (s, study) = over(vec![
        zone_section("ANY-20", ZoneAccess::Any, 20.0, &world),
        zone_section("ANY-90", ZoneAccess::Any, 90.0, &world),
        zone_section("ALL-0", ZoneAccess::All, 0.0, &world),
    ]);
    let pairs = zone_pairs(&study);
    for name in ["ANY-20", "ANY-90"] {
        let w = windows_of(&pairs, "PASS", name);
        assert_eq!(w.len(), 1, "{name}: {w:?}");
        assert_eq!((w[0].rise_s.value, w[0].set_s.value), (0.0, s.duration_s));
        // Both ends are the study's own, cut there: no root was located.
        assert_eq!(
            (w[0].rise_s.kind, w[0].set_s.kind),
            (Kind::Exact, Kind::Exact),
            "{name}"
        );
    }
    assert_eq!(windows_of(&pairs, "PASS", "ALL-0"), []);
}

/// Each window of a sorted list, with every pair of windows that overlap or come within `gap`
/// merged into one.
fn merged(mut w: Vec<(f64, f64)>, gap: f64) -> Vec<(f64, f64)> {
    w.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (r, s) in w {
        match out.last_mut() {
            Some(last) if r <= last.1 + gap => last.1 = last.1.max(s),
            _ => out.push((r, s)),
        }
    }
    out
}

/// The windows of `a` and `b`, intersected.
fn intersected(a: &[(f64, f64)], b: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(r1, s1) in a {
        for &(r2, s2) in b {
            let (r, s) = (r1.max(r2), s1.min(s2));
            if r < s {
                out.push((r, s));
            }
        }
    }
    out
}

fn spans(w: &[WindowValue]) -> Vec<(f64, f64)> {
    w.iter().map(|w| (w.rise_s.value, w.set_s.value)).collect()
}

/// Whether two window lists are the same within `tol` at every edge.
fn same(a: &[(f64, f64)], b: &[(f64, f64)], tol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x.0 - y.0).abs() <= tol && (x.1 - y.1).abs() <= tol)
}

/// A hexagon over the eastern Mediterranean, cut along the meridian geodesic at 33.5° E into two
/// quadrilaterals, the cut's ends being vertices of the hexagon so that the halves' union is the
/// hexagon exactly. `ANY` of the hexagon is the union of `ANY` of the halves, and `ALL` the
/// intersection, each edge within the two edges' errors (G1); a half's windows left out of the
/// union break it (rule 16).
#[test]
fn a_zone_cut_in_two_is_the_union_of_its_halves() {
    let whole = [
        (33.0, 31.0),
        (33.0, 33.5),
        (33.0, 36.0),
        (36.5, 36.0),
        (36.5, 33.5),
        (36.5, 31.0),
    ];
    let west = [(33.0, 31.0), (33.0, 33.5), (36.5, 33.5), (36.5, 31.0)];
    let east = [(33.0, 33.5), (33.0, 36.0), (36.5, 36.0), (36.5, 33.5)];
    let mut zones = Vec::new();
    for (access, tag, mask) in [
        (ZoneAccess::Any, "ANY", 20.0),
        (ZoneAccess::All, "ALL", 5.0),
    ] {
        zones.push(zone_section(&format!("WHOLE-{tag}"), access, mask, &whole));
        zones.push(zone_section(&format!("WEST-{tag}"), access, mask, &west));
        zones.push(zone_section(&format!("EAST-{tag}"), access, mask, &east));
    }
    let (_, study) = over(zones);
    let pairs = zone_pairs(&study);
    let get = |name: &str| windows_of(&pairs, "PASS", name);
    let error = error_of(&get("WHOLE-ANY")[0]);
    let tol = 2.0 * error;

    let whole_any = spans(get("WHOLE-ANY"));
    let union = merged(
        [spans(get("WEST-ANY")), spans(get("EAST-ANY"))].concat(),
        tol,
    );
    assert_ne!(whole_any, Vec::<(f64, f64)>::new());
    assert!(same(&whole_any, &union, tol), "{whole_any:?}\n{union:?}");
    assert!(!same(&whole_any, &spans(get("WEST-ANY")), tol));

    let whole_all = spans(get("WHOLE-ALL"));
    let both = intersected(&spans(get("WEST-ALL")), &spans(get("EAST-ALL")));
    assert_ne!(whole_all, Vec::<(f64, f64)>::new());
    assert!(same(&whole_all, &both, tol), "{whole_all:?}\n{both:?}");
}

/// Whether every window of `inner` lies inside a window of `outer`, within `tol` at each edge.
fn inside(inner: &[(f64, f64)], outer: &[(f64, f64)], tol: f64) -> bool {
    inner
        .iter()
        .all(|&(r, s)| outer.iter().any(|&(o, p)| o - tol <= r && s <= p + tol))
}

/// A station at each vertex of a zone, at the zone's mask: some point of the zone then sees the
/// satellite whenever the station does, so the `ANY` windows hold the station's; every point does
/// only when the station does, so the station's windows hold the `ALL` windows (G1). Deleting an
/// `ANY` window breaks the first containment (rule 16).
#[test]
fn a_zone_holds_the_access_of_its_points_and_is_held_by_it() {
    let corners = [(33.0, 31.0), (33.0, 36.0), (36.5, 36.0), (36.5, 31.0)];
    let mut s = zone_scenario();
    s.zones = vec![
        zone_section("ANY", ZoneAccess::Any, 20.0, &corners),
        zone_section("ALL", ZoneAccess::All, 20.0, &corners),
    ];
    s.stations = corners
        .iter()
        .enumerate()
        .map(|(k, &(lat, lon))| GroundPoint {
            comments: Vec::new(),
            name: format!("V{k}"),
            latitude_deg: lat,
            longitude_deg: lon,
            height_km: 0.0,
            elevation_mask_deg: 20.0,
        })
        .collect();
    s.outputs.push(Output {
        comments: Vec::new(),
        request: Request::AccessWindows { tolerance_s: 1e-3 },
    });
    let study = run(&s).unwrap();
    let zones = zone_pairs(&study);
    let Status::Done {
        payload: Payload::AccessWindows(stations),
        ..
    } = &study.outputs[1].status
    else {
        panic!("station access not computed");
    };
    let mut any = spans(windows_of(&zones, "PASS", "ANY"));
    let all = spans(windows_of(&zones, "PASS", "ALL"));
    let tol = 2.0 * error_of(&windows_of(&zones, "PASS", "ANY")[0]);
    let mut seen = 0;
    for p in stations {
        let st = spans(&p.windows);
        seen += st.len();
        assert!(
            inside(&st, &any, tol),
            "{}: {st:?} not in {any:?}",
            p.ground
        );
        assert!(
            inside(&all, &st, tol),
            "{}: {all:?} not in {st:?}",
            p.ground
        );
    }
    assert!(
        seen > 0 && !all.is_empty(),
        "{seen} station windows, {all:?}"
    );
    any.remove(0);
    assert!(
        stations
            .iter()
            .any(|p| !inside(&spans(&p.windows), &any, tol))
    );
}

/// A zone whose edges cross is refused by the geometry, and the output says which zone.
#[test]
fn a_crossed_zone_refuses_the_output() {
    let bowtie = [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)];
    let ok = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
    let (_, study) = over(vec![
        zone_section("OK", ZoneAccess::Any, 0.0, &ok),
        zone_section("BOWTIE", ZoneAccess::Any, 0.0, &bowtie),
    ]);
    assert!(matches!(
        study.outputs[0].status,
        Status::Refused {
            refusal: Refusal::Zone { zone: 1 },
            ..
        }
    ));
}

/// The minimum separation of the pinned scenario's shell is the library's, and a shell of one plane
/// keeps its `S` satellites `2a sin(π/S)` apart, the angle `2π/S` (G3); polar planes 180° apart are
/// one plane flown both ways, and their satellites meet (the enclosure's lower end is 0); one
/// satellite has no pair, which refuses the output.
#[test]
fn the_minimum_separation_is_the_closed_form() {
    let mut s = parse_scenario(ZONE_RUN).unwrap();
    s.outputs
        .retain(|o| o.request == Request::MinimumSeparation);
    s.zones.clear();
    let separation = |s: &Scenario| match run(s).unwrap().outputs[0].status.clone() {
        Status::Done {
            payload: Payload::MinimumSeparation(v),
            ..
        } => v,
        other => panic!("{other:?}"),
    };
    let w = &s.walkers[0];
    let library = spacelab_constellation::walker_min_separation(&spacelab_constellation::Walker {
        pattern: spacelab_constellation::WalkerPattern::Delta,
        inclination: Angle::from_degrees(w.inclination_deg),
        planes: w.planes,
        per_plane: w.per_plane,
        phasing: w.phasing,
        semi_major_axis: w.semi_major_axis_km * 1000.0,
        mu: s.force_model.gm_km3_s2() * 1e9,
    })
    .unwrap();
    let got = &separation(&s)[0];
    assert_eq!(got.shell, "W");
    assert_eq!(
        got.chord_m.kind,
        Kind::Enclosure {
            lower: library.chord_lower,
            upper: library.chord_upper
        }
    );
    assert_eq!(got.plane_offset, library.plane_offset);
    // Two planes half a turn apart, one satellite each, in phase: they pass the line of nodes'
    // crossing points `π − 2i` apart (`sin(ψ/2) = cos i`), the chord `2a cos i`.
    let (incl, radius) = (
        w.inclination_deg.to_radians(),
        w.semi_major_axis_km * 1000.0,
    );
    for (v, exact) in [
        (got.angle_rad, core::f64::consts::PI - 2.0 * incl),
        (got.chord_m, 2.0 * radius * incl.cos()),
    ] {
        let Kind::Enclosure { lower, upper } = v.kind else {
            panic!("an enclosure");
        };
        assert!(
            (lower - exact * 1e-15..=upper + exact * 1e-15).contains(&exact),
            "{exact} outside [{lower}, {upper}]"
        );
    }

    for per_plane in [2, 3, 6, 7] {
        s.walkers[0].planes = 1;
        s.walkers[0].per_plane = per_plane;
        s.walkers[0].phasing = 0;
        let a = s.walkers[0].semi_major_axis_km * 1000.0;
        let n = f64::from(per_plane);
        let got = &separation(&s)[0];
        let chord = 2.0 * a * (core::f64::consts::PI / n).sin();
        let angle = 2.0 * core::f64::consts::PI / n;
        for (v, exact) in [(got.chord_m, chord), (got.angle_rad, angle)] {
            let Kind::Enclosure { lower, upper } = v.kind else {
                panic!("an enclosure");
            };
            assert!(lower <= v.value && v.value <= upper);
            assert!(
                (lower - exact * 1e-12..=upper + exact * 1e-12).contains(&exact),
                "S = {per_plane}: {exact} outside [{lower}, {upper}]"
            );
        }
    }

    s.walkers[0].inclination_deg = 90.0;
    s.walkers[0].planes = 2;
    s.walkers[0].per_plane = 2;
    let met = &separation(&s)[0];
    assert!(matches!(met.chord_m.kind, Kind::Enclosure { lower, .. } if lower == 0.0));

    s.walkers[0].planes = 1;
    s.walkers[0].per_plane = 1;
    assert!(matches!(
        run(&s).unwrap().outputs[0].status,
        Status::Refused {
            refusal: Refusal::NoPair { walker: 0 },
            ..
        }
    ));
}

/// The `J2` secular rates turn every node and every argument of latitude of a circular shell at
/// common rates, so they leave its minimum separation as two-body motion has it.
#[test]
fn the_minimum_separation_is_the_same_under_secular_j2() {
    let mut s = parse_scenario(ZONE_RUN).unwrap();
    s.outputs
        .retain(|o| o.request == Request::MinimumSeparation);
    s.zones.clear();
    let two_body = run(&s).unwrap().outputs[0].status.clone();
    s.force_model = ForceModel::J2Secular {
        gm_km3_s2: s.force_model.gm_km3_s2(),
        j2: 1e-3,
        reference_radius_km: 6378.0,
    };
    assert_eq!(run(&s).unwrap().outputs[0].status, two_body);
}
