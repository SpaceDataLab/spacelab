//! Long-run coverage (Ф31.A, through Ф31.F's library), composed right: each number is the
//! library's on inputs rebuilt from the scenario by hand, to the bit, and a repeat cycle's coverage
//! and pass count are what a scan of the access windows over the whole cycle finds.
//!
//! The gates: G1 — the inclination, latitude, footprint, rate ratio, period and ground offset are
//! rebuilt from the frame chain, the station and the elements by hand, and every statistic is
//! `spacelab_constellation::long_run_coverage` on them, to the bit, with the kinds and errors the
//! module states; S1 — over one repeat cycle of a two-body orbit and of a `J2` one, the access
//! windows of the same study at equatorial targets, where the ellipsoid's geometry is the sphere's,
//! hold the targets in view for `COVERAGE` of the cycle and enter view `PASSES_PER_CYCLE` times,
//! within the windows' located error and the shift of each edge the measured distance between the
//! torus's track and the propagated one can cause; the incommensurate `COVERAGE` is within the
//! library's `1/Np` of it. Both checkers fail on planted defects (rule 16). S2 — the results bytes
//! are pinned. The kinds and every cited gate and limitation row are checked on the results text,
//! and an eccentric orbit, a rate ratio off the repeat cycle, a footprint below the sphere and a
//! rectangular sensor are refused or reported not supported.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::f64::consts::{PI, TAU};
use spacelab::access::Station;
use spacelab::{EopSource, earth_orientation_at};
use spacelab_constellation::{
    LongRun, LongRunGeometry, Rates as TorusRates, RepeatTrack, long_run_coverage,
};
use spacelab_core::{Angle, UtcDateTime, Vec3};
use spacelab_elements::KeplerianElements;
use spacelab_fa::utc_to_tai;
use spacelab_frames::{EARTH_ROTATION_RATE, Gcrf, Itrf, Position, Transform, gcrf_to_itrf};
use spacelab_scenario::{
    FieldOfView, ForceModel, Kind, LongRunCoverage, LongRunPair, Output, PairWindows, Payload,
    Refusal, RepeatCycle, Request, Scenario, Status, Study, Value, parse_scenario, run,
    write_results, write_scenario,
};
use spacelab_sensors::{And, Cone, CullBody, ElevationMask, Reach};

const LONG_RUN: &str = include_str!("golden/long_run.scn");
const LONG_RUN_RESULTS: &str = include_str!("golden/long_run.results");
const REPORT_RUN: &str = include_str!("golden/report_run.scn");

/// The relative tolerance the library's gates meet, which the runner states (`run.rs`,
/// `LONG_RUN_GATE`).
const GATE: f64 = 1e-14;

/// The sphere the runner takes a footprint on, rebuilt: WGS 84's `a`, no deflection margin.
const SPHERE: CullBody = CullBody {
    min_radius_m: 6_378_137.0,
    deflection_margin_rad: 0.0,
};

/// Each long-run output of the study: its request and its pairs.
fn long_runs(study: &Study) -> Vec<(&LongRunCoverage, &[LongRunPair])> {
    study
        .outputs
        .iter()
        .filter_map(|o| match (&o.request, &o.status) {
            (
                Request::LongRunCoverage(l),
                Status::Done {
                    payload: Payload::LongRunCoverage(p),
                    ..
                },
            ) => Some((l, p.as_slice())),
            _ => None,
        })
        .collect()
}

fn access(study: &Study) -> &[PairWindows] {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::AccessWindows(p),
                ..
            } => Some(p.as_slice()),
            _ => None,
        })
        .expect("an access output")
}

/// Each satellite's name and elements, in the study's order, rebuilt from the scenario by hand.
fn flown(s: &Scenario) -> Vec<(String, KeplerianElements)> {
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
                spacelab_scenario::WalkerPattern::Star => {
                    spacelab_constellation::WalkerPattern::Star
                }
                _ => unreachable!("a pattern this test does not know"),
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

/// The secular rates of the node, the perigee and the mean anomaly under the scenario's force model.
fn rates(s: &Scenario, e: &KeplerianElements) -> (f64, f64, f64) {
    match s.force_model {
        ForceModel::TwoBody { .. } => (0.0, 0.0, e.mean_motion()),
        ForceModel::J2Secular {
            j2,
            reference_radius_km,
            ..
        } => {
            let re = reference_radius_km * 1000.0;
            (
                e.nodal_regression_rate(re, j2),
                e.apsidal_precession_rate(re, j2),
                e.anomalistic_mean_motion(re, j2),
            )
        }
        _ => unreachable!("a force model this test does not know"),
    }
}

/// The GCRF to ITRF transform at the UTC label `label`, with no Earth orientation data.
fn frame(label: UtcDateTime) -> Transform<Gcrf, Itrf> {
    let o = earth_orientation_at(label, EopSource::NoEop)
        .unwrap()
        .orientation;
    let zero = Angle::from_radians(0.0);
    gcrf_to_itrf(o.ut1, o.tt, o.xp, o.yp, zero, zero, o.lod_seconds).unwrap()
}

/// The elements `dt` TAI seconds past the epoch under the secular rates.
fn moved(
    e: &KeplerianElements,
    (node, perigee, mean): (f64, f64, f64),
    dt: f64,
) -> KeplerianElements {
    KeplerianElements {
        raan: Angle::from_radians(e.raan.radians() + node * dt),
        arg_periapsis: Angle::from_radians(e.arg_periapsis.radians() + perigee * dt),
        ..*e
    }
    .at_mean_anomaly(Angle::from_radians(e.mean_anomaly().radians() + mean * dt))
}

/// The orbit plane at the epoch in ITRF, rebuilt: the inclination to the ITRF equator, the
/// ascending node's longitude, and the argument of latitude from it.
fn plane(e: &KeplerianElements, r: (f64, f64, f64), t: Transform<Gcrf, Itrf>) -> (f64, f64, f64) {
    let (si, ci) = libm::sincos(e.inclination.radians());
    let (so, co) = libm::sincos(e.raan.radians());
    let n = t
        .position(Position::<Gcrf>::new(Vec3::new(si * so, -si * co, ci)))
        .vector;
    let inclination = libm::atan2(libm::hypot(n.x, n.y), n.z);
    let node_longitude = libm::atan2(n.x, -n.y);
    let (sl, cl) = libm::sincos(node_longitude);
    let node = Vec3::new(cl, sl, 0.0);
    let p = t
        .position(Position::<Gcrf>::new(moved(e, r, 0.0).to_state().0))
        .vector;
    (
        inclination,
        node_longitude,
        libm::atan2(n.cross(node).dot(p), node.dot(p)),
    )
}

/// A ground point of the scenario by name: its geocentric latitude, longitude and mask.
fn point(s: &Scenario, name: &str) -> (f64, f64, ElevationMask) {
    let p = s
        .stations
        .iter()
        .chain(&s.targets)
        .find(|p| p.name == name)
        .unwrap();
    let station = Station::geodetic(
        Angle::from_degrees(p.latitude_deg).radians(),
        Angle::from_degrees(p.longitude_deg).radians(),
        p.height_km * 1000.0,
    )
    .unwrap();
    let r = station.position();
    (
        libm::atan2(r.z, libm::hypot(r.x, r.y)),
        Angle::from_degrees(p.longitude_deg).radians(),
        ElevationMask::new(Angle::from_degrees(p.elevation_mask_deg).radians()).unwrap(),
    )
}

fn estimate(value: f64, tolerance: f64) -> Value {
    Value {
        value,
        kind: Kind::Estimate { tolerance },
    }
}

fn exact(value: f64) -> Value {
    Value {
        value,
        kind: Kind::Exact,
    }
}

fn bits(v: Option<Value>) -> Option<(u64, String)> {
    v.map(|v| (v.value.to_bits(), format!("{:?}", v.kind)))
}

/// Where the study's long-run outputs depart from the library on inputs rebuilt by hand; empty
/// when every number and kind is the library's to the bit.
fn mismatches(s: &Scenario, study: &Study) -> Vec<String> {
    let sats = flown(s);
    let t = frame(study.record.epoch_utc);
    let mut bad = Vec::new();
    for (request, pairs) in long_runs(study) {
        let sensor = request.sensor.as_ref().map(|name| {
            let x = s.sensors.iter().find(|x| &x.name == name).unwrap();
            let FieldOfView::Cone { half_angle_deg } = x.fov else {
                panic!("{name} is not a cone");
            };
            And(
                Cone::new(Angle::from_degrees(half_angle_deg).radians()).unwrap(),
                ElevationMask::new(
                    Angle::from_degrees(x.min_elevation_deg.unwrap_or(0.0)).radians(),
                )
                .unwrap(),
            )
        });
        for p in pairs {
            let who = format!("{} over {}", p.satellite, p.ground);
            let mut check = |ok: bool, what: &str| {
                if !ok {
                    bad.push(format!("{who}: {what}"));
                }
            };
            let (_, e) = sats.iter().find(|x| x.0 == p.satellite).unwrap();
            let r = rates(s, e);
            let u_dot = r.2 + r.1;
            let kappa = (EARTH_ROTATION_RATE - r.0) / u_dot;
            let period = TAU / u_dot;
            let (inclination, node_longitude, u0) = plane(e, r, t);
            let (latitude, longitude, mask) = point(s, &p.ground);
            let a = e.semi_major_axis;
            let footprint = match sensor {
                Some(f) => And(f, mask).reach(a, SPHERE),
                None => mask.reach(a, SPHERE),
            };
            let geometry = LongRunGeometry {
                inclination,
                latitude,
                footprint,
            };
            let (torus, offset) = match request.repeat {
                None => (TorusRates::Incommensurate { kappa }, None),
                Some(c) => {
                    let track = RepeatTrack::new(c.revolutions, c.days).unwrap();
                    let offset = longitude - (node_longitude + track.rate_ratio() * u0);
                    (
                        TorusRates::Commensurate {
                            track,
                            ground_offset: offset,
                        },
                        Some(offset),
                    )
                }
            };
            let answer = long_run_coverage(&geometry, torus).unwrap();
            let stats = answer.stats();
            check(p.inclination_rad == exact(inclination), "inclination");
            check(p.latitude_rad == exact(latitude), "latitude");
            check(p.footprint_rad == exact(footprint), "footprint");
            check(p.rate_ratio == exact(kappa), "rate ratio");
            check(p.period_s == exact(period), "period");
            match (&p.cycle, answer, offset) {
                (
                    Some(c),
                    LongRun::Commensurate {
                        passes_per_cycle, ..
                    },
                    Some(offset),
                ) => {
                    check(c.ground_offset_rad == exact(offset), "ground offset");
                    check(
                        c.passes_per_cycle == estimate(passes_per_cycle as f64, 1.0),
                        "passes per cycle",
                    );
                }
                (None, LongRun::Incommensurate(_), None) => {}
                _ => check(false, "the repeat cycle's lines"),
            }
            // The gates' tolerances: P and ν relative without a cycle; with one, P to
            // GATE·max(P, 1e-3), a count to one pass and ν = n/Np to 1/Np; a mean through its
            // division, at the count with a cycle.
            let nu = stats.passes_per_revolution;
            let (dp, dnu, stated_nu) = match request.repeat {
                None => (GATE * stats.coverage, GATE * nu, GATE * nu),
                Some(c) => (
                    GATE * stats.coverage.max(1e-3),
                    0.0,
                    1.0 / f64::from(c.revolutions),
                ),
            };
            check(
                bits(Some(p.coverage)) == bits(Some(estimate(stats.coverage, dp))),
                "coverage",
            );
            check(
                bits(Some(p.passes_per_revolution)) == bits(Some(estimate(nu, stated_nu))),
                "passes per revolution",
            );
            let mean = |m: f64| estimate(m, (dp + m * dnu) / nu);
            let seconds = |m: f64| estimate(m * period, (dp + m * dnu) / nu * period);
            check(
                bits(p.mean_pass_rev) == bits(stats.mean_pass.map(mean)),
                "mean pass",
            );
            check(
                bits(p.mean_pass_s) == bits(stats.mean_pass.map(seconds)),
                "mean pass time",
            );
            check(
                bits(p.mean_gap_rev) == bits(stats.mean_gap.map(mean)),
                "mean gap",
            );
            check(
                bits(p.mean_gap_s) == bits(stats.mean_gap.map(seconds)),
                "mean gap time",
            );
        }
    }
    bad
}

/// S2: the golden scenario's results are pinned, through a write and a re-read of the scenario
/// too.
#[test]
fn the_long_run_results_are_pinned() {
    let s = parse_scenario(LONG_RUN).unwrap();
    assert_eq!(write_scenario(&s), LONG_RUN);
    let text = masked(&write_results(&run(&s).unwrap()));
    if text != LONG_RUN_RESULTS {
        let path = format!("{}/long_run.results", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &text).unwrap();
        panic!("the results differ from tests/golden/long_run.results; this run's are in {path}");
    }
}

/// The results text with the two lines that name the build masked, as `tests/run.rs` masks them.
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

/// G1, and rule 16: every number of the golden study's three outputs, the pinned report's and those
/// of a `J2` study put on the same cycle is the library's to the bit, and the checker fails on a coverage one ulp off, a
/// ground offset moved by half a slot, a pass count one off, and a mean gap time dropped.
#[test]
fn every_long_run_number_is_the_library_s_to_the_bit() {
    let golden = parse_scenario(LONG_RUN).unwrap();
    let mut j2 = golden.clone();
    j2.force_model = ForceModel::J2Secular {
        gm_km3_s2: j2.force_model.gm_km3_s2(),
        j2: 0.001_082_626_68,
        reference_radius_km: 6378.137,
    };
    on_cycle(
        &mut j2,
        RepeatCycle {
            revolutions: 15,
            days: 1,
        },
    );
    let report = parse_scenario(REPORT_RUN).unwrap();
    let mut pairs = 0;
    for s in [&golden, &j2, &report] {
        let study = run(s).unwrap();
        assert_eq!(mismatches(s, &study), Vec::<String>::new());
        pairs += long_runs(&study).iter().map(|x| x.1.len()).sum::<usize>();
    }
    // Four ground points over the golden orbit thrice, twice; three satellites over three points.
    assert_eq!(pairs, 2 * 3 * 4 + 9);

    let study = run(&golden).unwrap();
    let index = study
        .outputs
        .iter()
        .rposition(|o| matches!(o.request, Request::LongRunCoverage(_)))
        .unwrap();
    let plant = |f: &dyn Fn(&mut LongRunPair)| {
        let mut planted = study.clone();
        let Status::Done {
            payload: Payload::LongRunCoverage(p),
            ..
        } = &mut planted.outputs[index].status
        else {
            unreachable!()
        };
        f(p.iter_mut().find(|x| x.mean_gap_s.is_some()).unwrap());
        mismatches(&golden, &planted)
    };
    assert_eq!(
        plant(&|p| p.coverage.value = p.coverage.value.next_up()).len(),
        1
    );
    assert_eq!(
        plant(&|p| p.cycle.as_mut().unwrap().ground_offset_rad.value += PI / 15.0).len(),
        1
    );
    assert_eq!(
        plant(&|p| p.cycle.as_mut().unwrap().passes_per_cycle.value += 1.0).len(),
        1
    );
    assert_eq!(plant(&|p| p.mean_gap_s = None).len(), 1);
}

/// The first orbit's semi-major axis set to put its `κ` on the cycle's `Nd/Np`: `κ` grows with the
/// radius, so a bisection finds it.
fn on_cycle(s: &mut Scenario, repeat: RepeatCycle) {
    let target = f64::from(repeat.days) / f64::from(repeat.revolutions);
    let kappa = |a_km: f64| {
        let mut x = s.clone();
        x.orbits[0].semi_major_axis_km = a_km;
        let e = flown(&x)[0].1;
        let r = rates(&x, &e);
        (EARTH_ROTATION_RATE - r.0) / (r.2 + r.1)
    };
    let (mut low, mut high) = (6600.0, 8000.0);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if kappa(mid) < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    s.orbits[0].semi_major_axis_km = 0.5 * (low + high);
}

/// A study of one satellite over equatorial targets at height 0, where the ellipsoid's normal is
/// the radius and the radius is `a`, so that the access scan's geometry is the sphere's: the
/// golden scenario's targets, `force` and `repeat`, the semi-major axis that puts `κ` on the
/// cycle's `Nd/Np`, the duration one cycle, and an access output with its long-run outputs.
fn cycle_study(
    epoch: UtcDateTime,
    force: ForceModel,
    inclination_deg: f64,
    repeat: RepeatCycle,
) -> Scenario {
    let mut s = parse_scenario(LONG_RUN).unwrap();
    s.epoch = epoch;
    s.force_model = force;
    s.stations.clear();
    s.targets
        .retain(|t| t.latitude_deg == 0.0 && t.height_km == 0.0);
    assert_eq!(s.targets.len(), 2);
    s.orbits[0].inclination_deg = inclination_deg;
    on_cycle(&mut s, repeat);
    let e = flown(&s)[0].1;
    let r = rates(&s, &e);
    s.duration_s = f64::from(repeat.revolutions) * TAU / (r.2 + r.1);
    let output = |request| Output {
        comments: Vec::new(),
        request,
    };
    s.outputs = vec![
        output(Request::AccessWindows { tolerance_s: 1e-3 }),
        output(Request::LongRunCoverage(LongRunCoverage {
            sensor: None,
            repeat: None,
        })),
        output(Request::LongRunCoverage(LongRunCoverage {
            sensor: None,
            repeat: Some(repeat),
        })),
    ];
    s
}

/// The satellite's ITRF position `t` seconds past `start` on the naive UTC clock, composed here
/// from the primitives under the secular rates.
fn itrf(e: &KeplerianElements, r: (f64, f64, f64), start: UtcDateTime, t: f64) -> Vec3 {
    let ns = start.naive_ns_since_j2000() + (t * 1e9).round() as i128;
    let label = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
    let dt = (utc_to_tai(label).unwrap().ns_since_j2000()
        - utc_to_tai(start).unwrap().ns_since_j2000()) as f64
        / 1e9;
    frame(label)
        .position(Position::<Gcrf>::new(moved(e, r, dt).to_state().0))
        .vector
}

fn angle(a: Vec3, b: Vec3) -> f64 {
    libm::atan2(a.cross(b).norm(), a.dot(b))
}

/// What a scan of one repeat cycle found at one target: the fraction of the cycle in view, the
/// passes (a window cut by the cycle's ends counted once), and the bound on how far the fraction
/// may sit from the torus's: each located edge's error, and twice the shift `δ/ρ` the largest
/// distance `δ` between the torus's track and the propagated one can make at an edge where the
/// central angle to the target moves at `ρ` — the first-order shift, doubled for the curvature.
struct Scan {
    fraction: f64,
    passes: usize,
    bound: f64,
}

/// The scan of `windows` over the study `s`, whose torus track is the plane `(i, L, u₀)` turning at
/// `u̇` with its node at `κ_rep·u̇` west, sampled every `H` seconds for `δ`, which moves with the
/// nutation and the node, over hours.
fn scan(s: &Scenario, study: &Study, windows: &PairWindows, repeat: RepeatCycle) -> Scan {
    const H: f64 = 60.0;
    let start = study.record.epoch_utc;
    let e = flown(s)[0].1;
    let r = rates(s, &e);
    let u_dot = r.2 + r.1;
    let kappa = f64::from(repeat.days) / f64::from(repeat.revolutions);
    let (i, node, u0) = plane(&e, r, frame(start));
    let torus = |t: f64| {
        let u = u0 + u_dot * t;
        let l = node - kappa * u_dot * t;
        let (su, cu) = libm::sincos(u);
        let (si, ci) = libm::sincos(i);
        let (sl, cl) = libm::sincos(l);
        Vec3::new(cl * cu - sl * su * ci, sl * cu + cl * su * ci, su * si)
    };
    let n = (s.duration_s / H).ceil() as usize;
    let delta = (0..=n)
        .map(|k| {
            let t = (k as f64 * H).min(s.duration_s);
            angle(torus(t), itrf(&e, r, start, t))
        })
        .fold(0.0, f64::max);
    let ground = s.targets.iter().find(|p| p.name == windows.ground).unwrap();
    let target = Station::geodetic(
        0.0,
        Angle::from_degrees(ground.longitude_deg).radians(),
        0.0,
    )
    .unwrap()
    .position();
    let psi = |t: f64| angle(target, itrf(&e, r, start, t));
    let (mut inside, mut bound) = (0.0, 0.0);
    for w in &windows.windows {
        inside += w.set_s.value - w.rise_s.value;
        for edge in [w.rise_s, w.set_s] {
            if let Kind::Sampled { error } = edge.kind {
                let rate = (psi(edge.value + 0.5) - psi(edge.value - 0.5)).abs();
                bound += error + 2.0 * delta / rate;
            }
        }
    }
    let ws = &windows.windows;
    let wraps = !ws.is_empty()
        && ws[0].rise_s.value == 0.0
        && ws[ws.len() - 1].set_s.value == s.duration_s
        && ws.len() > 1;
    Scan {
        fraction: inside / s.duration_s,
        passes: ws.len() - usize::from(wraps),
        bound: bound / s.duration_s,
    }
}

/// Where one cycle's scan departs from the study's long-run outputs: the repeat coverage beyond
/// the scan's bound, a pass count not the scan's, the incommensurate coverage beyond `1/Np` and the
/// bound.
fn departures(s: &Scenario, study: &Study, repeat: RepeatCycle) -> Vec<String> {
    let runs = long_runs(study);
    let (incommensurate, commensurate) = (runs[0].1, runs[1].1);
    let mut bad = Vec::new();
    for w in access(study) {
        let rep = commensurate.iter().find(|p| p.ground == w.ground).unwrap();
        let inc = incommensurate
            .iter()
            .find(|p| p.ground == w.ground)
            .unwrap();
        let x = scan(s, study, w, repeat);
        println!(
            "{}/{} {}: in view {:.12e}, COVERAGE {:.12e}, apart {:.1e}, bound {:.1e}; \
             incommensurate apart {:.1e}; {} passes, PASSES_PER_CYCLE {}",
            repeat.revolutions,
            repeat.days,
            w.ground,
            x.fraction,
            rep.coverage.value,
            (x.fraction - rep.coverage.value).abs(),
            x.bound,
            (x.fraction - inc.coverage.value).abs(),
            x.passes,
            rep.cycle.as_ref().unwrap().passes_per_cycle.value
        );
        assert!(x.bound < 1e-4, "{}: bound {}", w.ground, x.bound);
        if (x.fraction - rep.coverage.value).abs() > x.bound {
            bad.push(format!(
                "{}: in view {} of the cycle, COVERAGE {}, bound {}",
                w.ground, x.fraction, rep.coverage.value, x.bound
            ));
        }
        let cycle = rep.cycle.as_ref().unwrap();
        if x.passes as f64 != cycle.passes_per_cycle.value {
            bad.push(format!(
                "{}: {} passes scanned, PASSES_PER_CYCLE {}",
                w.ground, x.passes, cycle.passes_per_cycle.value
            ));
        }
        let near = 1.0 / f64::from(repeat.revolutions) + x.bound;
        if (x.fraction - inc.coverage.value).abs() > near {
            bad.push(format!(
                "{}: in view {}, incommensurate COVERAGE {}",
                w.ground, x.fraction, inc.coverage.value
            ));
        }
    }
    bad
}

/// S1 under two-body motion: a 15-revolution, one-day repeat orbit at 51.6° in 2026.
#[test]
fn a_two_body_repeat_cycle_is_what_its_access_scan_finds() {
    let repeat = RepeatCycle {
        revolutions: 15,
        days: 1,
    };
    let s = cycle_study(
        UtcDateTime::new(2026, 3, 20, 0, 0, 0.0).unwrap(),
        ForceModel::TwoBody {
            gm_km3_s2: 398_600.441_8,
        },
        51.6,
        repeat,
    );
    let study = run(&s).unwrap();
    assert!(access(&study).iter().all(|w| w.windows.len() >= 2));
    assert_eq!(departures(&s, &study, repeat), Vec::<String>::new());
}

/// S1 under the secular `J2` rates: a near-polar, retrograde 29-revolution, two-day repeat orbit
/// at J2000, where the GCRF pole the runner turns the plane about and the ITRF pole the torus turns
/// it about are within the frame bias and the nutation.
#[test]
fn a_j2_repeat_cycle_is_what_its_access_scan_finds() {
    let repeat = RepeatCycle {
        revolutions: 29,
        days: 2,
    };
    let s = cycle_study(
        UtcDateTime::new(2000, 1, 1, 12, 0, 0.0).unwrap(),
        ForceModel::J2Secular {
            gm_km3_s2: 398_600.441_8,
            j2: 0.001_082_626_68,
            reference_radius_km: 6378.137,
        },
        97.8,
        repeat,
    );
    let study = run(&s).unwrap();
    assert!(access(&study).iter().all(|w| w.windows.len() >= 2));
    assert_eq!(departures(&s, &study, repeat), Vec::<String>::new());
}

/// Rule 16: the scan checker fails when the repeat cycle's statistics are the library's at the
/// ground offset half a slot away, and when a pass is added.
#[test]
fn the_scan_checker_fails_on_planted_defects() {
    let repeat = RepeatCycle {
        revolutions: 15,
        days: 1,
    };
    let s = cycle_study(
        UtcDateTime::new(2026, 3, 20, 0, 0, 0.0).unwrap(),
        ForceModel::TwoBody {
            gm_km3_s2: 398_600.441_8,
        },
        51.6,
        repeat,
    );
    let study = run(&s).unwrap();
    let plant = |f: &dyn Fn(&mut LongRunPair)| {
        let mut planted = study.clone();
        let Status::Done {
            payload: Payload::LongRunCoverage(p),
            ..
        } = &mut planted.outputs[2].status
        else {
            unreachable!()
        };
        p.iter_mut().for_each(f);
        departures(&s, &planted, repeat).len()
    };
    let half_slot = |p: &mut LongRunPair| {
        let c = p.cycle.as_mut().unwrap();
        let geometry = LongRunGeometry {
            inclination: p.inclination_rad.value,
            latitude: p.latitude_rad.value,
            footprint: p.footprint_rad.value,
        };
        let moved = long_run_coverage(
            &geometry,
            TorusRates::Commensurate {
                track: RepeatTrack::new(15, 1).unwrap(),
                ground_offset: c.ground_offset_rad.value + PI / 15.0,
            },
        )
        .unwrap();
        p.coverage.value = moved.stats().coverage;
    };
    assert_eq!(plant(&half_slot), 2);
    assert_eq!(
        plant(&|p| p.cycle.as_mut().unwrap().passes_per_cycle.value += 1.0),
        2
    );
}

/// The refusals: an eccentric orbit (`NOT_CIRCULAR`), a rate ratio off the repeat cycle (`DOMAIN`,
/// `REPEAT`), an orbit inside the sphere (`FOOTPRINT`); and a rectangular sensor, which has no cap
/// footprint, is not supported yet.
#[test]
fn what_the_torus_cannot_take_is_refused_or_not_supported() {
    let refusal = |s: &Scenario| {
        let study = run(s).unwrap();
        study
            .outputs
            .iter()
            .map(|o| o.status.clone())
            .collect::<Vec<_>>()
    };
    let mut s = parse_scenario(LONG_RUN).unwrap();
    s.orbits[0].eccentricity = 0.001;
    for status in refusal(&s) {
        assert!(
            matches!(
                status,
                Status::Refused {
                    refusal: Refusal::NotCircular { satellite: 0 },
                    ..
                }
            ),
            "{status:?}"
        );
    }
    let mut s = parse_scenario(LONG_RUN).unwrap();
    s.orbits[0].semi_major_axis_km = 7000.0;
    let statuses = refusal(&s);
    assert!(matches!(statuses[0], Status::Done { .. }));
    for status in &statuses[1..] {
        assert!(
            matches!(
                status,
                Status::Refused {
                    refusal: Refusal::Domain {
                        index: 0,
                        quantity: "REPEAT"
                    },
                    ..
                }
            ),
            "{status:?}"
        );
    }
    let mut s = parse_scenario(LONG_RUN).unwrap();
    s.orbits[0].semi_major_axis_km = 6000.0;
    assert!(matches!(
        refusal(&s)[0],
        Status::Refused {
            refusal: Refusal::Footprint { satellite: 0 },
            ..
        }
    ));
    let mut s = parse_scenario(LONG_RUN).unwrap();
    s.sensors[0].fov = FieldOfView::Rectangle {
        cross_track_half_angle_deg: 10.0,
        along_track_half_angle_deg: 1.0,
    };
    let statuses = refusal(&s);
    assert!(matches!(statuses[0], Status::Done { .. }));
    assert!(matches!(statuses[2], Status::NotYetSupported { .. }));
}

/// Every number line of the long-run outputs carries the kind its quantity has, the outputs say
/// their statistics' tolerance is not a bound, and every gate they cite is a file and every
/// limitation an anchor.
#[test]
fn every_long_run_number_carries_its_kind_and_every_citation_exists() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/limitations.md")).unwrap();
    let text = write_results(&run(&parse_scenario(LONG_RUN).unwrap()).unwrap());
    let mut seen = 0;
    let mut blocks = 0;
    for block in text
        .split("OUTPUT_START\n")
        .filter(|b| b.contains("TYPE = LONG_RUN_COVERAGE\n"))
    {
        blocks += 1;
        for line in block.lines() {
            let Some((key, value)) = line.split_once(" = ") else {
                continue;
            };
            let kinds: &[&str] = match key {
                "INCLINATION" | "LATITUDE" | "FOOTPRINT" | "RATE_RATIO" | "PERIOD"
                | "GROUND_OFFSET" => &["EXACT"],
                "COVERAGE" | "PASSES_PER_REVOLUTION" | "PASSES_PER_CYCLE" => &["ESTIMATE"],
                "MEAN_PASS" | "MEAN_PASS_TIME" | "MEAN_GAP" | "MEAN_GAP_TIME" => {
                    if value == "NO_PASSES" {
                        seen += 1;
                        continue;
                    }
                    &["ESTIMATE"]
                }
                "GATE" => {
                    assert!(root.join(value).is_file(), "{value}");
                    continue;
                }
                "LIMITATION" => {
                    let (path, id) = value.split_once('#').unwrap();
                    assert_eq!(path, "docs/limitations.md");
                    assert_eq!(
                        doc.matches(&format!("<a id=\"{id}\"></a>")).count(),
                        1,
                        "{id}"
                    );
                    continue;
                }
                _ => continue,
            };
            let words: Vec<&str> = value
                .split_whitespace()
                .filter(|w| ["EXACT", "ENCLOSURE", "SAMPLED", "ESTIMATE"].contains(w))
                .collect();
            assert!(
                words.len() == 1 && kinds.contains(&words[0]),
                "{line}: {words:?}"
            );
            seen += 1;
        }
        assert!(block.lines().any(|l| l.starts_with("ASSUMPTION = ")
            && l.contains("a stated tolerance, not a bound at these inputs")));
        assert!(block.contains("LIMITATION = docs/limitations.md#lim-long-run-coverage\n"));
        assert!(block.contains("LIMITATION = docs/limitations.md#lim-long-run-scenario\n"));
    }
    assert_eq!(blocks, 3);
    // Four pairs an output, eleven number lines a pair, two more with a repeat cycle.
    assert_eq!(seen, 4 * 11 + 2 * 4 * 13);
}
