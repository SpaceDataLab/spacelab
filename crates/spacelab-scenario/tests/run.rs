//! The runner, composed right: window edges on the defining equation, footprints on theirs, the
//! epoch on its time scale, and the same bytes from the same scenario.
//!
//! The gates: G2 — every access-window edge is a sign change of the elevation constraint, recomputed
//! from the library's primitives rather than the runner's closure, and every k-fold footprint edge
//! sees the satellite at the sensor's limit; G3 — the TT epoch's UTC label and the area of one cap;
//! S2 — a dense scan finds no instant in access outside a window, and the results text of a pinned
//! scenario is byte-identical run to run and to `tests/golden/small_run.results`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use spacelab::access::{Station, elevation_mask};
use spacelab::{EopSource, earth_orientation_at};
use spacelab_core::{Angle, UtcDateTime, Vec3};
use spacelab_elements::KeplerianElements;
use spacelab_fa::utc_to_tai;
use spacelab_frames::{Gcrf, Position, gcrf_to_itrf};
use spacelab_scenario::{
    FieldOfView, GroundPoint, Kind, Output, Payload, Request, Scenario, Status, Study, Value,
    parse_scenario, run, sha256, write_results, write_scenario,
};

const SMALL: &str = include_str!("golden/small_run.scn");
const SMALL_RESULTS: &str = include_str!("golden/small_run.results");
const J2_TT: &str = include_str!("golden/j2_tt.scn");

/// The scenario without its access output, for the tests that do not need the scan's cost.
fn without_access(text: &str) -> Scenario {
    let mut s = parse_scenario(text).unwrap();
    s.outputs
        .retain(|o| !matches!(o.request, Request::AccessWindows { .. }));
    s
}

fn access(study: &Study) -> &[spacelab_scenario::PairWindows] {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done(Payload::AccessWindows(p)) => Some(p.as_slice()),
            _ => None,
        })
        .expect("an access output")
}

/// The satellite's ITRF position `t` seconds past `start` on the naive UTC clock, composed here
/// from the primitives: two-body `propagate` or the secular rates, TAI seconds, and the CIO chain
/// with no Earth orientation data.
fn itrf(
    elements: &KeplerianElements,
    rates: Option<(f64, f64, f64)>,
    start: UtcDateTime,
    t: f64,
) -> Vec3 {
    let ns = start.naive_ns_since_j2000() + (t * 1e9).round() as i128;
    let label = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
    let dt = (utc_to_tai(label).unwrap().ns_since_j2000()
        - utc_to_tai(start).unwrap().ns_since_j2000()) as f64
        / 1e9;
    let r = match rates {
        None => elements.propagate(dt).to_state().0,
        Some((node, perigee, mean)) => {
            KeplerianElements {
                raan: Angle::from_radians(elements.raan.radians() + node * dt),
                arg_periapsis: Angle::from_radians(elements.arg_periapsis.radians() + perigee * dt),
                ..*elements
            }
            .at_mean_anomaly(Angle::from_radians(
                elements.mean_anomaly().radians() + mean * dt,
            ))
            .to_state()
            .0
        }
    };
    let o = earth_orientation_at(label, EopSource::NoEop)
        .unwrap()
        .orientation;
    let zero = Angle::from_radians(0.0);
    gcrf_to_itrf(o.ut1, o.tt, o.xp, o.yp, zero, zero, o.lod_seconds)
        .unwrap()
        .position(Position::<Gcrf>::new(r))
        .vector
}

fn station(p: &GroundPoint) -> (Station, spacelab_sensors::ElevationMask) {
    (
        Station::geodetic(
            Angle::from_degrees(p.latitude_deg).radians(),
            Angle::from_degrees(p.longitude_deg).radians(),
            p.height_km * 1000.0,
        )
        .unwrap(),
        elevation_mask(Angle::from_degrees(p.elevation_mask_deg).radians()).unwrap(),
    )
}

/// The elements and rates the runner flies, rebuilt from the scenario by hand.
/// A satellite as the test flies it: its name, its elements, and its secular rates under `J2`.
type Flown = (String, KeplerianElements, Option<(f64, f64, f64)>);

fn flown(s: &Scenario) -> Vec<Flown> {
    let mu = s.force_model.gm_km3_s2() * 1e9;
    let mut out = Vec::new();
    let names = s.satellite_names();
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
    let rates = |e: &KeplerianElements| match s.force_model {
        spacelab_scenario::ForceModel::J2Secular {
            j2,
            reference_radius_km,
            ..
        } => {
            let re = reference_radius_km * 1000.0;
            Some((
                e.nodal_regression_rate(re, j2),
                e.apsidal_precession_rate(re, j2),
                e.anomalistic_mean_motion(re, j2),
            ))
        }
        _ => None,
    };
    names
        .into_iter()
        .zip(out)
        .map(|(n, e)| {
            let r = rates(&e);
            (n, e, r)
        })
        .collect()
}

/// Every edge strictly inside the study is a sign change of `g` within the error its kind states,
/// rising at a rise and falling at a set (G2); the elevation there is the mask to within the
/// distance the error allows.
fn edges_are_roots(s: &Scenario, study: &Study) -> usize {
    let sats = flown(s);
    let ground: Vec<&GroundPoint> = s.stations.iter().chain(&s.targets).collect();
    let start = study.record.epoch_utc;
    let mut checked = 0;
    for pair in access(study) {
        let (_, elements, rates) = sats.iter().find(|x| x.0 == pair.satellite).unwrap();
        let point = ground.iter().find(|p| p.name == pair.ground).unwrap();
        let (st, mask) = station(point);
        let g = |t: f64| st.g(&mask, itrf(elements, *rates, start, t));
        for w in &pair.windows {
            for (edge, rising) in [(w.rise_s, true), (w.set_s, false)] {
                let Kind::Sampled { error } = edge.kind else {
                    panic!("an edge is sampled");
                };
                let t = edge.value;
                if t <= 0.0 || t >= s.duration_s {
                    continue; // clamped to the study, not a root
                }
                let (before, after) = (g(t - error), g(t + error));
                assert!(
                    if rising {
                        before <= 0.0 && after >= 0.0
                    } else {
                        before >= 0.0 && after <= 0.0
                    },
                    "{} over {} at {t}: g = {before}, {after}",
                    pair.satellite,
                    pair.ground
                );
                let r = itrf(elements, *rates, start, t);
                let elev = spacelab_sensors::elevation::elevation(r, st.position(), st.zenith());
                assert!(
                    (elev - point.elevation_mask_deg.to_radians()).abs() < 1e-4,
                    "{elev}"
                );
                checked += 1;
            }
        }
    }
    checked
}

/// The access edges of the pinned scenario are roots of the elevation constraint (G2).
#[test]
fn every_access_edge_is_a_root_of_the_elevation_constraint() {
    let s = parse_scenario(SMALL).unwrap();
    let study = run(&s).unwrap();
    let checked = edges_are_roots(&s, &study);
    assert!(checked >= 8, "only {checked} edges");
}

/// The same under the secular `J2` rates, whose rate bound adds the node's and the perigee's
/// drift (G2), on a TT epoch.
#[test]
fn every_access_edge_is_a_root_under_the_secular_j2_rates() {
    let mut s = parse_scenario(J2_TT).unwrap();
    s.duration_s = 3.0 * 3600.0;
    s.stations = parse_scenario(SMALL).unwrap().stations;
    s.outputs.push(Output {
        comments: Vec::new(),
        request: Request::AccessWindows { tolerance_s: 1e-3 },
    });
    let study = run(&s).unwrap();
    assert!(edges_are_roots(&s, &study) >= 4);
}

/// The dense-scan checker: the samples every `step` seconds at which `g > 0` and no window holds
/// the instant (S2).
fn missed(s: &Scenario, study: &Study, step: f64) -> usize {
    let sats = flown(s);
    let ground: Vec<&GroundPoint> = s.stations.iter().chain(&s.targets).collect();
    let start = study.record.epoch_utc;
    let mut missed = 0;
    for pair in access(study) {
        let (_, elements, rates) = sats.iter().find(|x| x.0 == pair.satellite).unwrap();
        let point = ground.iter().find(|p| p.name == pair.ground).unwrap();
        let (st, mask) = station(point);
        let mut t = 0.0;
        while t <= s.duration_s {
            let inside = pair
                .windows
                .iter()
                .any(|w| t >= w.rise_s.value - 1e-2 && t <= w.set_s.value + 1e-2);
            if !inside && st.g(&mask, itrf(elements, *rates, start, t)) > 0.0 {
                missed += 1;
            }
            t += step;
        }
    }
    missed
}

/// A 20 s scan finds no instant in access outside a window, and the same checker catches a window
/// deleted from the results (S2; rule 16, the checker fails on a planted defect).
#[test]
fn a_dense_scan_finds_no_access_outside_a_window() {
    let s = parse_scenario(SMALL).unwrap();
    let mut study = run(&s).unwrap();
    assert_eq!(missed(&s, &study, 20.0), 0);
    let pairs = study
        .outputs
        .iter_mut()
        .find_map(|o| match &mut o.status {
            Status::Done(Payload::AccessWindows(p)) => Some(p),
            _ => None,
        })
        .unwrap();
    let pair = pairs.iter_mut().find(|p| !p.windows.is_empty()).unwrap();
    pair.windows.remove(0);
    assert!(missed(&s, &study, 20.0) > 0);
}

/// The same scenario gives the same results bytes on every run, through a write and a re-read of
/// the scenario too, and the bytes are the pinned file's (S2 on this platform; Ф32.C runs the same
/// test on the others).
#[test]
fn the_same_scenario_gives_the_same_bytes() {
    let s = parse_scenario(SMALL).unwrap();
    let first = write_results(&run(&s).unwrap());
    let again = write_results(&run(&parse_scenario(&write_scenario(&s)).unwrap()).unwrap());
    assert_eq!(first, again);
    if first != SMALL_RESULTS {
        let path = format!("{}/small_run.results", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &first).unwrap();
        panic!("the results differ from tests/golden/small_run.results; this run's are in {path}");
    }
}

/// Plan 20 Ф34.H: the record names the scenario by its digest, and one changed byte of the scenario
/// changes the digest and the results text.
#[test]
fn the_record_names_the_scenario_and_a_changed_byte_changes_it() {
    let s = without_access(SMALL);
    let study = run(&s).unwrap();
    assert_eq!(
        study.record.scenario_sha256,
        sha256(write_scenario(&s).as_bytes())
    );
    assert_eq!(study.record.library, "spacelab-scenario");
    assert_eq!(study.record.library_version, env!("CARGO_PKG_VERSION"));
    let changed = without_access(&SMALL.replace("HEIGHT = 0.5", "HEIGHT = 0.6"));
    let other = run(&changed).unwrap();
    assert_ne!(other.record.scenario_sha256, study.record.scenario_sha256);
    assert_ne!(write_results(&other), write_results(&study));
}

/// Every number in the results text carries its kind on its own line.
#[test]
fn every_number_in_the_results_carries_its_kind() {
    let text = write_results(&run(&parse_scenario(SMALL).unwrap()).unwrap());
    let kinds = ["EXACT", "ENCLOSURE", "SAMPLED"];
    let mut numeric = 0;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(" = ") else {
            continue;
        };
        if matches!(
            key,
            "SCENARIO_RESULTS_VERS"
                | "LIBRARY_VERSION"
                | "SCENARIO_SHA256"
                | "EPOCH_UTC"
                | "LEAP_SECONDS_UPDATED"
                | "LEAP_SECONDS_EXPIRES"
                | "GATE"
                | "ASSUMPTION"
                | "PAIR"
                | "SATELLITE"
                | "SATELLITE_INDEX"
                | "SENSOR"
        ) {
            continue;
        }
        let tokens: Vec<&str> = value.split_whitespace().collect();
        if tokens.iter().any(|t| t.parse::<f64>().is_ok()) {
            numeric += 1;
            assert_eq!(
                tokens.iter().filter(|t| kinds.contains(t)).count(),
                1,
                "{line}"
            );
        }
    }
    assert!(numeric > 20, "{numeric}");
}

/// Outputs the format admits and the runner does not compute are typed, not a panic.
#[test]
fn an_output_not_computed_yet_says_so() {
    let study = run(&without_access(SMALL)).unwrap();
    let last = study.outputs.last().unwrap();
    assert_eq!(last.request, Request::Lifetime);
    assert!(matches!(last.status, Status::NotYetSupported { .. }));
    let mut s = without_access(SMALL);
    s.sensors[0].fov = FieldOfView::Rectangle {
        cross_track_half_angle_deg: 10.0,
        along_track_half_angle_deg: 1.0,
    };
    let study = run(&s).unwrap();
    assert_eq!(study.outputs[1].request.keyword(), "KFOLD_COVERAGE");
    assert!(matches!(
        study.outputs[1].status,
        Status::NotYetSupported { .. }
    ));
}

/// A TT label is read on TT: 2026-06-21T12:00:32.184 TT is 32.184 s and TAI − UTC = 37 s before it
/// on UTC, 11:59:23 exactly (G3).
#[test]
fn a_tt_epoch_is_placed_on_utc_exactly() {
    let study = run(&parse_scenario(J2_TT).unwrap()).unwrap();
    assert_eq!(
        study.record.epoch_utc,
        UtcDateTime::new(2026, 6, 21, 11, 59, 23.0).unwrap()
    );
}

fn one_satellite(half_angle_deg: f64, min_elevation_deg: Option<f64>) -> (f64, Value, f64) {
    let mut s = without_access(SMALL);
    s.walkers.clear();
    s.sensors[0].fov = FieldOfView::Cone { half_angle_deg };
    s.sensors[0].min_elevation_deg = min_elevation_deg;
    let study = run(&s).unwrap();
    let Status::Done(Payload::KfoldCoverage(k)) = &study.outputs[1].status else {
        panic!("k-fold not computed");
    };
    assert_eq!(k.at_least_sr.len(), 1);
    let r = flown(&s)[0].1.to_state().0.norm();
    (k.footprints_rad[0].1.value, k.at_least_sr[0], r)
}

/// One cap: the area is `2π(1 − cos λ)` inside its enclosure (G3), and the footprint's edge sees the
/// satellite at the sensor's limit — the minimum elevation where the mask binds, the cone's
/// half-angle off nadir where the cone does (G2).
#[test]
fn one_footprint_is_the_cap_its_sensor_sees() {
    let re = spacelab_earth::EQUATORIAL_RADIUS;
    for (half, mask) in [(90.0, Some(10.0)), (20.0, None), (45.0, Some(10.0))] {
        let (lambda, area, r) = one_satellite(half, mask);
        let cap = 2.0 * core::f64::consts::PI * (1.0 - lambda.cos());
        assert!((area.value - cap).abs() < 1e-12, "{} vs {cap}", area.value);
        let Kind::Enclosure { lower, upper } = area.kind else {
            panic!("an enclosure")
        };
        assert!(lower <= area.value && area.value <= upper && upper - lower < 1e-9);
        // The edge point and the line of sight from it, in the satellite's plane.
        let sat = Vec3::new(r, 0.0, 0.0);
        let edge = Vec3::new(re * lambda.cos(), re * lambda.sin(), 0.0);
        let d = sat - edge;
        let elevation = (d.dot(edge) / (d.norm() * re)).asin();
        let off_nadir = (-(edge - sat).dot(sat) / ((edge - sat).norm() * r)).acos();
        let at_mask = mask.is_some_and(|m| (elevation - m.to_radians()).abs() < 1e-12);
        let at_cone = (off_nadir - half.to_radians()).abs() < 1e-12;
        assert!(
            at_mask || at_cone,
            "{half}/{mask:?}: elevation {elevation}, off-nadir {off_nadir}"
        );
        assert!(elevation >= mask.unwrap_or(0.0).to_radians() - 1e-12);
        assert!(off_nadir <= half.to_radians() + 1e-12);
    }
}
