//! The runner, composed right: window edges on the defining equation, footprints on theirs, the
//! epoch on its time scale, and the same bytes from the same scenario.
//!
//! The gates: G2 — every access-window edge is a sign change of the elevation constraint, recomputed
//! from the library's primitives rather than the runner's closure, and every k-fold footprint edge
//! sees the satellite at the sensor's limit; G3 — the TT epoch's UTC label and the area of one cap;
//! S2 — a dense scan finds no instant in access outside a window, and the results text of a pinned
//! scenario is byte-identical run to run and to `tests/golden/small_run.results`.
//!
//! The record (plan 20 Ф34.H): it names the scenario, each data file and the library by digest and
//! revision, and one changed byte of any of them fails [`spacelab_scenario::Record::check`]; every
//! number line lies in an output block with its evidence class; every limitations row it cites is
//! in `docs/limitations.md` and every gate it cites is in the repository.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use spacelab::access::{Station, elevation_mask};
use spacelab::eop::EopSeries;
use spacelab::{EopSource, earth_orientation_at};
use spacelab_core::{Angle, UtcDateTime, Vec3};
use spacelab_elements::KeplerianElements;
use spacelab_fa::utc_to_tai;
use spacelab_frames::{Gcrf, Position, gcrf_to_itrf};
use spacelab_scenario::{
    DataFiles, EarthOrientation, FieldOfView, GroundPoint, InputError, Inputs, Kind,
    LongRunCoverage, Output, Payload, RecordMismatch, Refusal, Request, Revision, RunError,
    Scenario, Status, Study, Value, hex, parse_scenario, run, run_with, run_with_data, sha256,
    to_czml, write_results, write_scenario,
};

const SMALL: &str = include_str!("golden/small_run.scn");
const SMALL_RESULTS: &str = include_str!("golden/small_run.results");
const J2_TT: &str = include_str!("golden/j2_tt.scn");
const EOP_RUN: &str = include_str!("golden/eop_run.scn");
const EOP_RUN_RESULTS: &str = include_str!("golden/eop_run.results");
/// IERS `finals2000A`, 2026-07-06 to 2026-07-15: observed (`I`) to 07-09, predicted (`P`) after.
const FINALS: &[u8] = include_bytes!("fixtures/finals2000A_2026_07.txt");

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
            Status::Done {
                payload: Payload::AccessWindows(p),
                ..
            } => Some(p.as_slice()),
            _ => None,
        })
        .expect("an access output")
}

/// The satellite's ITRF position `t` seconds past `start` on the naive UTC clock, composed here
/// from the primitives: two-body `propagate` or the secular rates, TAI seconds, and the CIO chain
/// on `eop`.
fn itrf(
    elements: &KeplerianElements,
    rates: Option<(f64, f64, f64)>,
    start: UtcDateTime,
    eop: EopSource<'_>,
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
    let o = earth_orientation_at(label, eop).unwrap().orientation;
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

/// Every edge the scan located is a sign change of `g` within the error its kind states, rising at
/// a rise and falling at a set (G2); the elevation there is the mask to within the distance the
/// error allows. An edge at the study's start or end where the window holds is that end, `EXACT`.
/// Returns the located edges checked and the cut ones.
fn edges_are_roots(s: &Scenario, study: &Study, eop: EopSource<'_>) -> (usize, usize) {
    let sats = flown(s);
    let ground: Vec<&GroundPoint> = s.stations.iter().chain(&s.targets).collect();
    let start = study.record.epoch_utc;
    let (mut checked, mut cut) = (0, 0);
    for pair in access(study) {
        let (_, elements, rates) = sats.iter().find(|x| x.0 == pair.satellite).unwrap();
        let point = ground.iter().find(|p| p.name == pair.ground).unwrap();
        let (st, mask) = station(point);
        let g = |t: f64| st.g(&mask, itrf(elements, *rates, start, eop, t));
        for w in &pair.windows {
            for (edge, rising) in [(w.rise_s, true), (w.set_s, false)] {
                let t = edge.value;
                let end = if rising { 0.0 } else { s.duration_s };
                if edge.kind == Kind::Exact {
                    // Cut at the study's own end, where the window holds: not a root.
                    assert!(
                        t == end && g(t) >= 0.0,
                        "{} over {}: {edge:?}",
                        pair.satellite,
                        pair.ground
                    );
                    cut += 1;
                    continue;
                }
                let Kind::Sampled { error } = edge.kind else {
                    panic!("an edge is exact or sampled");
                };
                assert!(t != end || g(t) < 0.0, "a cut edge is EXACT: {edge:?}");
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
                let r = itrf(elements, *rates, start, eop, t);
                let elev = spacelab_sensors::elevation::elevation(r, st.position(), st.zenith());
                assert!(
                    (elev - point.elevation_mask_deg.to_radians()).abs() < 1e-4,
                    "{elev}"
                );
                checked += 1;
            }
        }
    }
    (checked, cut)
}

/// The access edges of the pinned scenario are roots of the elevation constraint (G2).
#[test]
fn every_access_edge_is_a_root_of_the_elevation_constraint() {
    let s = parse_scenario(SMALL).unwrap();
    let study = run(&s).unwrap();
    let (checked, cut) = edges_are_roots(&s, &study, EopSource::NoEop);
    assert!(checked >= 8, "only {checked} edges");
    eprintln!("cut edges: {cut}");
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
    assert!(edges_are_roots(&s, &study, EopSource::NoEop).0 >= 4);
}

/// The dense-scan checker: the samples every `step` seconds at which `g > 0` and no window holds
/// the instant (S2).
fn missed(s: &Scenario, study: &Study, eop: EopSource<'_>, step: f64) -> usize {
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
            if !inside && st.g(&mask, itrf(elements, *rates, start, eop, t)) > 0.0 {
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
    assert_eq!(missed(&s, &study, EopSource::NoEop, 20.0), 0);
    let pairs = study
        .outputs
        .iter_mut()
        .find_map(|o| match &mut o.status {
            Status::Done {
                payload: Payload::AccessWindows(p),
                ..
            } => Some(p),
            _ => None,
        })
        .unwrap();
    let pair = pairs.iter_mut().find(|p| !p.windows.is_empty()).unwrap();
    pair.windows.remove(0);
    assert!(missed(&s, &study, EopSource::NoEop, 20.0) > 0);
}

/// The results text with the two lines that name the build masked: the revision moves with every
/// commit, so a pinned file cannot hold its own. `the_revision_is_the_checkout_s` holds them.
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

/// `text`, with the revision lines masked, is `golden`; otherwise this run's bytes go to a file
/// named after it and the test fails.
fn assert_pinned(text: &str, golden: &str, name: &str) {
    let text = masked(text);
    if text != golden {
        let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &text).unwrap();
        panic!("the results differ from tests/golden/{name}; this run's are in {path}");
    }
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
    assert_pinned(&first, SMALL_RESULTS, "small_run.results");
}

/// Plan 20 Ф34.H, gate 1: re-running from the record gives the same bytes. The record of a run on
/// an IERS series names the scenario, the series and the library; [`Record::check`] accepts the
/// same scenario and file, and the re-run's results are byte-identical to the first and to the
/// pinned file.
///
/// [`Record::check`]: spacelab_scenario::Record::check
#[test]
fn a_rerun_from_the_record_gives_the_same_bytes() {
    let s = parse_scenario(EOP_RUN).unwrap();
    let inputs = Inputs { eop: Some(FINALS) };
    let study = run_with(&s, &inputs).unwrap();
    let text = write_results(&study);
    let again = parse_scenario(&write_scenario(&s)).unwrap();
    assert_eq!(study.record.check(&again, &inputs), Ok(()));
    assert_eq!(write_results(&run_with(&again, &inputs).unwrap()), text);
    assert_pinned(&text, EOP_RUN_RESULTS, "eop_run.results");
}

/// The series' entry in the record: its digest, its first and last day, and the last day the file
/// flags `I` (observed) — 2026-07-09, the row before the first `P` (G5, the file's own flags).
#[test]
fn the_record_names_the_series_by_digest_and_last_observed_day() {
    let s = without_access(EOP_RUN);
    let study = run_with(&s, &Inputs { eop: Some(FINALS) }).unwrap();
    let [input] = study.record.inputs.as_slice() else {
        panic!("one input");
    };
    assert_eq!(input.role, "EARTH_ORIENTATION");
    assert_eq!(input.format, "IERS_FINALS2000A");
    assert_eq!(input.sha256, sha256(FINALS));
    assert_eq!(input.first_day, (2026, 7, 6));
    assert_eq!(input.last_day, (2026, 7, 15));
    assert_eq!(input.last_observed_day, Some((2026, 7, 9)));
    let flags: Vec<(&str, u8)> = std::str::from_utf8(FINALS)
        .unwrap()
        .lines()
        .map(|l| (&l[..6], l.as_bytes()[16]))
        .collect();
    let last_i = flags.iter().rposition(|f| f.1 == b'I').unwrap();
    assert_eq!(flags[last_i].0, "26 7 9");
    assert_eq!(flags[last_i + 1].1, b'P');
    let text = write_results(&study);
    assert!(text.contains(&format!(
        "\nINPUT_START\nROLE = EARTH_ORIENTATION\nFORMAT = IERS_FINALS2000A\nSHA256 = {}\nFIRST_DAY = 2026-07-06\nLAST_DAY = 2026-07-15\nLAST_OBSERVED_DAY = 2026-07-09\nINPUT_STOP\n",
        hex(&sha256(FINALS))
    )));
}

/// Plan 20 Ф34.H, gate 2: one changed byte of any input changes its digest and fails the check.
/// Every byte of the series is flipped in turn (its low bit), and every byte of the scenario's
/// canonical text, wherever the flip still parses; the check refuses each. A changed byte that
/// still parses as a series and moves `UT1 − UTC` moves the access windows too.
#[test]
fn one_changed_byte_of_any_input_fails_the_check() {
    let s = without_access(EOP_RUN);
    let study = run_with(&s, &Inputs { eop: Some(FINALS) }).unwrap();
    let record = &study.record;
    let mut flipped = FINALS.to_vec();
    for i in 0..FINALS.len() {
        flipped[i] ^= 1;
        assert_eq!(
            record.check(
                &s,
                &Inputs {
                    eop: Some(&flipped)
                }
            ),
            Err(RecordMismatch::Input("EARTH_ORIENTATION")),
            "byte {i}"
        );
        flipped[i] ^= 1;
    }
    assert_eq!(
        record.check(&s, &Inputs::default()),
        Err(RecordMismatch::Input("EARTH_ORIENTATION"))
    );
    let canonical = write_scenario(&s);
    let mut parsed = 0;
    for i in 0..canonical.len() {
        let mut bytes = canonical.as_bytes().to_vec();
        bytes[i] ^= 1;
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        let Ok(changed) = parse_scenario(&text) else {
            continue;
        };
        if changed == s {
            continue; // a flip the canonical form does not keep, e.g. inside a unit's spelling
        }
        parsed += 1;
        assert_eq!(
            record.check(&changed, &Inputs { eop: Some(FINALS) }),
            Err(RecordMismatch::Scenario),
            "byte {i}"
        );
    }
    assert!(parsed > 100, "{parsed}");

    // `UT1 − UTC` of 2026-07-08, column 59 to 68, one digit up in its fourth decimal: 0.1 ms.
    let full = parse_scenario(EOP_RUN).unwrap();
    let text = std::str::from_utf8(FINALS).unwrap();
    let row = text.lines().position(|l| l.starts_with("26 7 8")).unwrap();
    let line = text.lines().nth(row).unwrap();
    let digit = 58 + line[58..68].find('.').unwrap() + 4;
    let mut moved = FINALS.to_vec();
    let at = text.lines().take(row).map(|l| l.len() + 1).sum::<usize>() + digit;
    moved[at] = if moved[at] == b'9' {
        b'8'
    } else {
        moved[at] + 1
    };
    let before = write_results(&run_with(&full, &Inputs { eop: Some(FINALS) }).unwrap());
    let after = run_with(&full, &Inputs { eop: Some(&moved) }).unwrap();
    assert_ne!(after.record.inputs[0].sha256, sha256(FINALS));
    assert_ne!(
        write_results(&after)
            .split_once("\nOUTPUT_START")
            .unwrap()
            .1,
        before.split_once("\nOUTPUT_START").unwrap().1
    );
}

/// The access edges on a supplied IERS series are roots of the elevation constraint composed on
/// the same series (G2), and a dense scan finds no access outside them (S2).
#[test]
fn every_access_edge_is_a_root_on_the_supplied_series() {
    let s = parse_scenario(EOP_RUN).unwrap();
    let study = run_with(&s, &Inputs { eop: Some(FINALS) }).unwrap();
    let series = EopSeries::parse_finals2000a(std::str::from_utf8(FINALS).unwrap()).unwrap();
    let eop = EopSource::Series(&series);
    assert!(edges_are_roots(&s, &study, eop).0 >= 2);
    assert_eq!(missed(&s, &study, eop, 20.0), 0);
}

/// A study that runs past the series' last day, 2026-07-15 00:00, 7200 s after its epoch, refuses
/// its access output there, typed, and keeps the others.
#[test]
fn a_study_past_the_series_is_refused_where_it_leaves_it() {
    let mut s = parse_scenario(EOP_RUN).unwrap();
    s.epoch = UtcDateTime::new(2026, 7, 14, 22, 0, 0.0).unwrap();
    let study = run_with(&s, &Inputs { eop: Some(FINALS) }).unwrap();
    assert!(matches!(study.outputs[0].status, Status::Done { .. }));
    let Status::Refused { refusal, .. } = study.outputs[1].status else {
        panic!("{:?}", study.outputs[1].status);
    };
    assert!(
        matches!(refusal, spacelab_scenario::Refusal::EarthOrientation { at_s } if at_s > 7200.0),
        "{refusal:?}"
    );
    assert!(write_results(&study).contains("\nREASON = EARTH_ORIENTATION\nAT = "));
}

/// A data file is supplied exactly when the scenario declares it, and one that does not parse is
/// refused with its line.
#[test]
fn the_inputs_are_what_the_scenario_declares() {
    let eop = without_access(EOP_RUN);
    let none = without_access(SMALL);
    let err = |s: &Scenario, bytes: Option<&[u8]>| run_with(s, &Inputs { eop: bytes }).unwrap_err();
    assert_eq!(
        err(&eop, None),
        RunError::Input(InputError::Missing("EARTH_ORIENTATION"))
    );
    assert_eq!(run(&eop).unwrap_err(), err(&eop, None));
    assert_eq!(
        err(&none, Some(FINALS)),
        RunError::Input(InputError::Unused("EARTH_ORIENTATION"))
    );
    assert_eq!(
        err(&eop, Some(&[0xff, 0xfe])),
        RunError::Input(InputError::NotText("EARTH_ORIENTATION"))
    );
    let mut bad = FINALS.to_vec();
    let second = FINALS.iter().position(|&b| b == b'\n').unwrap() + 1;
    bad[second + 20] = b'x'; // inside the second row's x pole
    assert_eq!(
        err(&eop, Some(&bad)),
        RunError::Input(InputError::Unreadable {
            role: "EARTH_ORIENTATION",
            line: Some(2)
        })
    );
    assert_eq!(eop.earth_orientation, EarthOrientation::IersFinals2000A);
}

/// A space-weather history or a catalogue that no output reads is refused as unused, as an Earth
/// orientation series is, and a record checked against files its run did not read fails on the first
/// in the record's order.
#[test]
fn a_data_file_nothing_reads_is_refused_and_the_check_names_it() {
    let s = without_access(SMALL);
    let unused = |data: DataFiles<'_>| run_with_data(&s, &Inputs::default(), &data).unwrap_err();
    assert_eq!(
        unused(DataFiles {
            space_weather: Some(b"DATE"),
            catalogue: None
        }),
        RunError::Input(InputError::Unused("SPACE_WEATHER"))
    );
    assert_eq!(
        unused(DataFiles {
            space_weather: None,
            catalogue: Some(b"1 25544U")
        }),
        RunError::Input(InputError::Unused("CATALOGUE"))
    );
    let study = run_with_data(&s, &Inputs::default(), &DataFiles::default()).unwrap();
    assert_eq!(study, run(&s).unwrap());
    let record = &study.record;
    assert_eq!(
        record.check_data(&s, &Inputs::default(), &DataFiles::default()),
        Ok(())
    );
    let both = DataFiles {
        space_weather: Some(b"DATE"),
        catalogue: Some(b"1 25544U"),
    };
    assert_eq!(
        record.check_data(&s, &Inputs::default(), &both),
        Err(RecordMismatch::Input("SPACE_WEATHER"))
    );
    assert_eq!(
        record.check_data(&s, &Inputs { eop: Some(FINALS) }, &both),
        Err(RecordMismatch::Input("EARTH_ORIENTATION"))
    );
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
    assert_eq!(study.record.inputs, Vec::new());
    assert_eq!(study.record.check(&s, &Inputs::default()), Ok(()));
    let changed = without_access(&SMALL.replace("HEIGHT = 0.5", "HEIGHT = 0.6"));
    let other = run(&changed).unwrap();
    assert_ne!(other.record.scenario_sha256, study.record.scenario_sha256);
    assert_ne!(write_results(&other), write_results(&study));
    assert_eq!(
        study.record.check(&changed, &Inputs::default()),
        Err(RecordMismatch::Scenario)
    );
}

/// The record's revision is the commit `git` names for this checkout, where `git` answers; the
/// pinned results mask it (`masked`).
#[test]
fn the_revision_is_the_checkout_s() {
    let revision = run(&without_access(SMALL)).unwrap().record.library_revision;
    let head = std::process::Command::new("git")
        .args(["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8(o.stdout).unwrap().trim().to_owned());
    match (head, revision) {
        (Some(head), Revision::Git { sha1, .. }) => assert_eq!(sha1, head),
        (Some(head), other) => panic!("git names {head}, the record {other:?}"),
        // No checkout: an archive's `.cargo_vcs_info.json` or nothing.
        (None, _) => {}
    }
    let text = write_results(&run(&without_access(SMALL)).unwrap());
    let line = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(k))
            .unwrap()
            .to_owned()
    };
    let (sha1, tree) = (line("LIBRARY_REVISION = "), line("LIBRARY_TREE = "));
    assert!(
        (sha1.len() == 40 && sha1.bytes().all(|b| b.is_ascii_hexdigit()) && tree != "UNKNOWN")
            || (sha1 == "UNKNOWN" && tree == "UNKNOWN"),
        "{sha1} {tree}"
    );
    assert!(["CLEAN", "MODIFIED", "UNKNOWN"].contains(&tree.as_str()));
}

/// Lines of the results text that are not numbers of an output, by keyword.
const NOT_NUMBERS: &[&str] = &[
    "SCENARIO_RESULTS_VERS",
    "LIBRARY_VERSION",
    "LIBRARY_REVISION",
    "LIBRARY_TREE",
    "SCENARIO_SHA256",
    "EPOCH_UTC",
    "LEAP_SECONDS_UPDATED",
    "LEAP_SECONDS_EXPIRES",
    "INTEGRATOR_REASON",
    "SHA256",
    "FIRST_DAY",
    "LAST_DAY",
    "LAST_OBSERVED_DAY",
    "GATE",
    "ASSUMPTION",
    "LIMITATION",
    "PAIR",
    "INDEX",
    "SATELLITE",
    "SATELLITE_INDEX",
    "SENSOR",
    "WALKER_INDEX",
    "ZONE_INDEX",
];

/// The number lines of `text` that do not carry exactly one kind, or do not lie in an output block
/// with exactly one evidence class; and the count of number lines.
fn numbers_without_kind_or_class(text: &str) -> (Vec<String>, usize) {
    let kinds = ["EXACT", "ENCLOSURE", "SAMPLED", "ESTIMATE"];
    let classes = ["MATHEMATICAL_GATE", "COMPARATOR_ONLY", "FIT"];
    let (mut bad, mut numeric) = (Vec::new(), 0);
    let mut class_lines: Option<usize> = None;
    for line in text.lines() {
        match line {
            "OUTPUT_START" => class_lines = Some(0),
            "OUTPUT_STOP" => class_lines = None,
            _ => {}
        }
        let Some((key, value)) = line.split_once(" = ") else {
            continue;
        };
        if key == "EVIDENCE" {
            if let Some(c) = class_lines.as_mut().filter(|_| classes.contains(&value)) {
                *c += 1;
            }
            continue;
        }
        if NOT_NUMBERS.contains(&key) {
            continue;
        }
        let tokens: Vec<&str> = value.split_whitespace().collect();
        if tokens.iter().any(|t| t.parse::<f64>().is_ok()) {
            numeric += 1;
            if tokens.iter().filter(|t| kinds.contains(t)).count() != 1 || class_lines != Some(1) {
                bad.push(line.to_owned());
            }
        }
    }
    (bad, numeric)
}

/// Every number in the results text carries its kind on its own line and lies in an output block
/// with one evidence class (plan 20 Ф34.H, gate 3; the types make the converse unbuildable). The
/// checker fails on a planted defect (rule 16): the block's `EVIDENCE` line removed, and a kind
/// word removed.
#[test]
fn every_number_in_the_results_carries_its_kind_and_class() {
    let small = write_results(&run(&parse_scenario(SMALL).unwrap()).unwrap());
    let eop = write_results(
        &run_with(
            &parse_scenario(EOP_RUN).unwrap(),
            &Inputs { eop: Some(FINALS) },
        )
        .unwrap(),
    );
    // 49 before the footprints carried their ITRF positions, three numbers for each of three.
    for (text, count) in [(&small, 58), (&eop, 12)] {
        let (bad, numeric) = numbers_without_kind_or_class(text);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(numeric, count);
    }
    let classless = small.replacen("EVIDENCE = MATHEMATICAL_GATE\n", "", 1);
    let (bad, _) = numbers_without_kind_or_class(&classless);
    assert!(bad.len() >= 21, "{}", bad.len()); // the three satellites' seven elements
    let kindless = small.replacen(" EXACT [m]", " [m]", 1);
    assert_eq!(numbers_without_kind_or_class(&kindless).0.len(), 1);
}

/// Every refusal writes its keyword and nothing the checker reads as a kindless number: an index is
/// a label, a time carries its kind. The study's first output takes each refusal in turn.
#[test]
fn every_refusal_writes_its_keyword_and_no_kindless_number() {
    let scenario = parse_scenario(SMALL).unwrap();
    let study = run(&scenario).unwrap();
    let evidence = match study.outputs[0].status {
        Status::Done { evidence, .. } => evidence,
        ref other => panic!("{other:?}"),
    };
    let refusals = [
        (Refusal::Time { at_s: 1.5 }, "TIME"),
        (Refusal::Frame { at_s: 1.5 }, "FRAME"),
        (Refusal::EarthOrientation { at_s: 1.5 }, "EARTH_ORIENTATION"),
        (Refusal::Footprint { satellite: 2 }, "FOOTPRINT"),
        (Refusal::Zone { zone: 1 }, "ZONE"),
        (Refusal::BelowSurface { at_s: 1.5 }, "BELOW_SURFACE"),
        (Refusal::NoPair { walker: 0 }, "NO_PAIR"),
        (Refusal::NotCircular { satellite: 1 }, "NOT_CIRCULAR"),
        (Refusal::SunSpan { at_s: 1.5 }, "SUN_SPAN"),
        (Refusal::SpaceWeather { at_s: 1.5 }, "SPACE_WEATHER"),
        (
            Refusal::Domain {
                index: 2,
                quantity: "BAD_RADIUS",
            },
            "DOMAIN",
        ),
        (Refusal::NoConvergence { index: 1 }, "NO_CONVERGENCE"),
        (
            Refusal::BeyondLimb {
                satellite: 1,
                look_angle_rad: 1.5,
                limb_rad: 1.25,
            },
            "BEYOND_LIMB",
        ),
        (Refusal::NoSignal, "NO_SIGNAL"),
    ];
    for (refusal, word) in refusals {
        assert_eq!(refusal.keyword(), word);
        let mut refused = study.clone();
        refused.outputs[0].status = Status::Refused { evidence, refusal };
        let text = write_results(&refused);
        assert!(text.contains(&format!("REASON = {word}\n")), "{word}");
        let (bad, _) = numbers_without_kind_or_class(&text);
        assert!(bad.is_empty(), "{word}: {bad:?}");
        let czml = to_czml(&scenario, &refused).unwrap();
        assert!(czml.contains(&format!("\"{word}\"")), "CZML: {word}");
    }
}

/// What the record cites exists: every `LIMITATION` anchor once in `docs/limitations.md`, and every
/// `GATE` path in the repository. The checker fails on a planted defect (rule 16).
#[test]
fn every_cited_limitation_and_gate_exists() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/limitations.md")).unwrap();
    let missing = |text: &str| -> Vec<String> {
        text.lines()
            .filter_map(|l| {
                if let Some(cite) = l.strip_prefix("LIMITATION = ") {
                    let (path, id) = cite.split_once('#').unwrap();
                    let anchor = format!("<a id=\"{id}\"></a>");
                    (path != "docs/limitations.md" || doc.matches(&anchor).count() != 1)
                        .then(|| cite.to_owned())
                } else {
                    l.strip_prefix("GATE = ")
                        .filter(|p| !root.join(p).is_file())
                        .map(str::to_owned)
                }
            })
            .collect()
    };
    let small = write_results(&run(&parse_scenario(SMALL).unwrap()).unwrap());
    let eop =
        write_results(&run_with(&without_access(EOP_RUN), &Inputs { eop: Some(FINALS) }).unwrap());
    assert_eq!(missing(&small), Vec::<String>::new());
    assert_eq!(missing(&eop), Vec::<String>::new());
    let cited = small.matches("\nLIMITATION = ").count();
    assert_eq!(cited, 8, "{small}");
    let planted = small
        .replacen("#lim-refraction", "#lim-no-such-row", 1)
        .replacen(
            "GATE = derivations/step_bound.mac",
            "GATE = derivations/no_such.mac",
            1,
        );
    assert_eq!(missing(&planted).len(), 2);
}

/// Outputs the format admits and the runner cannot compute for their inputs are typed, not a
/// panic: k-fold and long-run coverage through a rectangular field of view, which has no cap
/// footprint. The pinned long-run output is refused, its first satellite being eccentric.
#[test]
fn an_output_not_computed_yet_says_so() {
    let study = run(&without_access(SMALL)).unwrap();
    let last = study.outputs.last().unwrap();
    assert_eq!(last.request.keyword(), "LONG_RUN_COVERAGE");
    assert!(matches!(
        last.status,
        Status::Refused {
            refusal: Refusal::NotCircular { satellite: 0 },
            ..
        }
    ));
    let mut s = without_access(SMALL);
    s.sensors[0].fov = FieldOfView::Rectangle {
        cross_track_half_angle_deg: 10.0,
        along_track_half_angle_deg: 1.0,
    };
    s.outputs.push(Output {
        comments: Vec::new(),
        request: Request::LongRunCoverage(LongRunCoverage {
            sensor: Some(s.sensors[0].name.clone()),
            repeat: None,
        }),
    });
    let study = run(&s).unwrap();
    assert_eq!(study.outputs[1].request.keyword(), "KFOLD_COVERAGE");
    for k in [1, 3] {
        assert!(matches!(
            study.outputs[k].status,
            Status::NotYetSupported { .. }
        ));
    }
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
    let Status::Done {
        payload: Payload::KfoldCoverage(k),
        ..
    } = &study.outputs[1].status
    else {
        panic!("k-fold not computed");
    };
    assert_eq!(k.at_least_sr.len(), 1);
    let r = flown(&s)[0].1.to_state().0.norm();
    (k.footprints[0].half_angle_rad.value, k.at_least_sr[0], r)
}

/// G3: the satellites of one Walker shell are at one radius, its semi-major axis, so their footprints
/// are one cap: every half-angle is the same double. Taken from the length of each position vector,
/// which rounds differently in each plane and phase, they spread by an ulp.
#[test]
fn one_shell_has_one_footprint_half_angle() {
    let mut s = without_access(SMALL);
    s.orbits.clear();
    s.walkers[0].planes = 6;
    s.walkers[0].per_plane = 8;
    s.walkers[0].phasing = 1;
    let study = run(&s).unwrap();
    let Status::Done {
        payload: Payload::KfoldCoverage(k),
        ..
    } = &study.outputs[1].status
    else {
        panic!("k-fold not computed");
    };
    assert_eq!(k.footprints.len(), 48);
    let first = k.footprints[0].half_angle_rad.value;
    for f in &k.footprints {
        assert_eq!(
            f.half_angle_rad.value.to_bits(),
            first.to_bits(),
            "{}: {} against {first}",
            f.satellite,
            f.half_angle_rad.value
        );
    }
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
