//! The contact plan (Ф31.I), composed right: each number is the library's on inputs rebuilt from
//! the scenario by hand, to the bit, and each step's time is the time a dense scan of the elevation,
//! composed here from the primitives, spends above the step's elevation.
//!
//! The gates: G1 — the step elevations are `spacelab_sensors::comms::step_elevations` on a budget
//! rebuilt by hand, the windows at a first step that closes at the station's mask are the access
//! windows of the same study, the first step's time is the sum of those windows, and the volumes are
//! `data_volume` on the step times; S2 — each step's time is within its enclosure and the sampling
//! step of a midpoint count of the instants at or above its elevation; the checker fails on planted
//! defects (rule 16). The kinds, the rounding sentence and every cited gate and limitation row are
//! checked on the results text, and an eccentric orbit is refused.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use spacelab::access::{Station, elevation_mask};
use spacelab::{EopSource, earth_orientation_at};
use spacelab_core::{Angle, UtcDateTime, Vec3};
use spacelab_elements::KeplerianElements;
use spacelab_fa::utc_to_tai;
use spacelab_frames::{Gcrf, Position, gcrf_to_itrf};
use spacelab_scenario::{
    ContactPair, ForceModel, Kind, PairWindows, Payload, Refusal, Request, Scenario, Status, Study,
    Value, WindowValue, parse_scenario, run, write_results,
};
use spacelab_sensors::CommsBudget;
use spacelab_sensors::comms::{Enclosure, RateStep, data_volume, step_elevations};

const REPORT_RUN: &str = include_str!("golden/report_run.scn");

/// The pinned report's scenario with only its access windows and its contact plan.
fn contact_run() -> Scenario {
    let mut s = parse_scenario(REPORT_RUN).unwrap();
    s.outputs.retain(|o| {
        matches!(
            o.request,
            Request::AccessWindows { .. } | Request::ContactPlan(_)
        )
    });
    s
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

fn contact(study: &Study) -> &[ContactPair] {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::ContactPlan(p),
                ..
            } => Some(p.as_slice()),
            _ => None,
        })
        .expect("a contact plan")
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
            pattern: spacelab_constellation::WalkerPattern::Delta,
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

/// The request's rate table as the library's steps.
fn steps(s: &Scenario) -> Vec<RateStep> {
    let Some(Request::ContactPlan(c)) = s
        .outputs
        .iter()
        .map(|o| &o.request)
        .find(|r| matches!(r, Request::ContactPlan(_)))
    else {
        panic!("a contact plan");
    };
    c.rates
        .iter()
        .map(|r| RateStep {
            rate_bps: r.rate_bps,
            required_cn0_dbhz: r.required_cn0_dbhz,
        })
        .collect()
}

/// The budget of one pair, rebuilt from the scenario by hand.
fn budget(s: &Scenario, elements: &KeplerianElements, station: &str) -> CommsBudget {
    let Some(Request::ContactPlan(c)) = s
        .outputs
        .iter()
        .map(|o| &o.request)
        .find(|r| matches!(r, Request::ContactPlan(_)))
    else {
        panic!("a contact plan");
    };
    let point = s.stations.iter().find(|p| p.name == station).unwrap();
    CommsBudget {
        eirp_dbw: c.eirp_dbw,
        g_over_t_db: c.g_over_t_db_k,
        frequency_hz: c.frequency_hz,
        required_cn0_dbhz: c.rates[0].required_cn0_dbhz,
        zenith_atmo_db: c.zenith_loss_db,
        reference_altitude_m: elements.semi_major_axis - 6_378_137.0,
        floor_elevation_rad: Angle::from_degrees(point.elevation_mask_deg).radians(),
    }
}

fn enclosure(v: Value) -> Enclosure {
    let Kind::Enclosure { lower, upper } = v.kind else {
        panic!("{v:?} is not an enclosure");
    };
    Enclosure {
        lower,
        value: v.value,
        upper,
    }
}

/// The time inside `windows`, as the runner sums it: their lengths, and the errors of their
/// located edges on each side, the lower end at least 0.
fn time_in(windows: &[WindowValue]) -> Enclosure {
    let error = |v: Value| match v.kind {
        Kind::Sampled { error } => error,
        _ => 0.0,
    };
    let (mut value, mut slack) = (0.0, 0.0);
    for w in windows {
        value += w.set_s.value - w.rise_s.value;
        slack += error(w.rise_s) + error(w.set_s);
    }
    Enclosure {
        lower: (value - slack).max(0.0),
        value,
        upper: value + slack,
    }
}

fn bits(e: Enclosure) -> [u64; 3] {
    [e.lower.to_bits(), e.value.to_bits(), e.upper.to_bits()]
}

/// Where the study's contact plan departs from the library on inputs rebuilt by hand; empty when
/// every number is the library's to the bit. Each pair's first step must close at the station's
/// mask, so that its windows are the study's access windows.
fn mismatches(s: &Scenario, study: &Study) -> Vec<String> {
    let sats = flown(s);
    let steps = steps(s);
    let mut bad = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            bad.push(what);
        }
    };
    for p in contact(study) {
        let who = format!("{} over {}", p.satellite, p.station);
        let (_, elements) = sats.iter().find(|x| x.0 == p.satellite).unwrap();
        let b = budget(s, elements, &p.station);
        let elevations: Vec<f64> = step_elevations(&b, &steps)
            .unwrap()
            .map_while(|e| e)
            .collect();
        let got: Vec<Value> = elevations
            .iter()
            .map(|&value| Value {
                value,
                kind: Kind::Exact,
            })
            .collect();
        check(p.step_elevations_rad == got, format!("{who}: elevations"));
        check(
            elevations.first() == Some(&b.floor_elevation_rad),
            format!("{who}: the first step does not close at the mask"),
        );
        let windows: Vec<WindowValue> = p
            .windows
            .iter()
            .map(|w| WindowValue {
                rise_s: w.rise_s,
                set_s: w.set_s,
            })
            .collect();
        let station = access(study)
            .iter()
            .find(|a| a.satellite == p.satellite && a.ground == p.station)
            .unwrap();
        check(station.windows == windows, format!("{who}: windows"));
        let durations: Vec<Enclosure> = p.step_durations_s.iter().map(|&d| enclosure(d)).collect();
        check(
            durations.len() == elevations.len() && bits(durations[0]) == bits(time_in(&windows)),
            format!("{who}: the first step's time"),
        );
        let closing = &steps[..elevations.len()];
        let Ok(volume) = data_volume(closing, &durations) else {
            check(false, format!("{who}: the volume of the step times"));
            continue;
        };
        check(
            bits(enclosure(p.volume_bits)) == bits(volume),
            format!("{who}: volume"),
        );
        if let [w] = p.windows.as_slice() {
            check(
                bits(enclosure(w.volume_bits)) == bits(volume),
                format!("{who}: the window's volume"),
            );
        }
        let per_day = |x: f64| x * (86_400.0 / s.duration_s);
        let daily = Enclosure {
            lower: per_day(volume.lower),
            value: per_day(volume.value),
            upper: per_day(volume.upper),
        };
        check(
            bits(enclosure(p.volume_per_day_bits)) == bits(daily),
            format!("{who}: volume per day"),
        );
    }
    bad
}

/// G1, and rule 16: every number of the contact plan is the library's to the bit, and the checker
/// fails on a volume one ulp off, a window edge moved by 1 ms, and a step time dropped.
#[test]
fn the_contact_plan_is_the_library_s_to_the_bit() {
    let s = contact_run();
    let study = run(&s).unwrap();
    let pairs = contact(&study);
    assert_eq!(pairs.len(), 6);
    // 100 dBHz is out of reach even overhead from either orbit: three of the four steps close.
    assert!(pairs.iter().all(|p| p.step_elevations_rad.len() == 3));
    assert_eq!(pairs.iter().filter(|p| !p.windows.is_empty()).count(), 2);
    assert_eq!(mismatches(&s, &study), Vec::<String>::new());

    let index = study
        .outputs
        .iter()
        .position(|o| matches!(o.request, Request::ContactPlan(_)))
        .unwrap();
    let plant = |f: &dyn Fn(&mut ContactPair)| {
        let mut planted = study.clone();
        let Status::Done {
            payload: Payload::ContactPlan(p),
            ..
        } = &mut planted.outputs[index].status
        else {
            unreachable!()
        };
        f(p.iter_mut().find(|x| !x.windows.is_empty()).unwrap());
        mismatches(&s, &planted).len()
    };
    assert_eq!(
        plant(&|p| p.volume_bits.value = p.volume_bits.value.next_up()),
        1
    );
    // A moved edge is caught twice: in the windows and in the first step's time.
    assert_eq!(plant(&|p| p.windows[0].rise_s.value += 1e-3), 2);
    // A dropped step time is caught in the step count and in the volume.
    assert_eq!(
        plant(&|p| {
            p.step_durations_s.pop();
        }),
        2
    );
}

/// The satellite's ITRF position `t` seconds past `start` on the naive UTC clock under two-body
/// motion and no Earth orientation data, composed here from the primitives.
fn itrf(elements: &KeplerianElements, start: UtcDateTime, t: f64) -> Vec3 {
    let ns = start.naive_ns_since_j2000() + (t * 1e9).round() as i128;
    let label = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
    let dt = (utc_to_tai(label).unwrap().ns_since_j2000()
        - utc_to_tai(start).unwrap().ns_since_j2000()) as f64
        / 1e9;
    let r = elements.propagate(dt).to_state().0;
    let o = earth_orientation_at(label, EopSource::NoEop)
        .unwrap()
        .orientation;
    let zero = Angle::from_radians(0.0);
    gcrf_to_itrf(o.ut1, o.tt, o.xp, o.yp, zero, zero, o.lod_seconds)
        .unwrap()
        .position(Position::<Gcrf>::new(r))
        .vector
}

/// S2: each closing step's time is a midpoint count of the instants at or above its elevation,
/// sampled every `H` seconds over each first-step window and a margin either side, to within the
/// enclosure and one `H` per edge.
#[test]
fn each_step_s_time_is_the_time_above_its_elevation() {
    const H: f64 = 0.2;
    let s = contact_run();
    let study = run(&s).unwrap();
    let sats = flown(&s);
    let start = study.record.epoch_utc;
    let mut checked = 0;
    for p in contact(&study).iter().filter(|p| !p.windows.is_empty()) {
        let (_, elements) = sats.iter().find(|x| x.0 == p.satellite).unwrap();
        let point = s.stations.iter().find(|x| x.name == p.station).unwrap();
        let station = Station::geodetic(
            Angle::from_degrees(point.latitude_deg).radians(),
            Angle::from_degrees(point.longitude_deg).radians(),
            point.height_km * 1000.0,
        )
        .unwrap();
        let masks: Vec<_> = p
            .step_elevations_rad
            .iter()
            .map(|e| elevation_mask(e.value).unwrap())
            .collect();
        let mut above = vec![0_usize; masks.len()];
        for w in &p.windows {
            let from = (w.rise_s.value - 5.0).max(0.0);
            let to = (w.set_s.value + 5.0).min(s.duration_s);
            let n = ((to - from) / H).floor() as usize;
            for i in 0..n {
                let r = itrf(elements, start, from + (i as f64 + 0.5) * H);
                for (count, mask) in above.iter_mut().zip(&masks) {
                    *count += usize::from(station.g(mask, r) >= 0.0);
                }
            }
        }
        for (k, (count, d)) in above.iter().zip(&p.step_durations_s).enumerate() {
            let d = enclosure(*d);
            let dense = *count as f64 * H;
            let edges = 2.0 * p.windows.len() as f64;
            assert!(
                dense >= d.lower - edges * H && dense <= d.upper + edges * H,
                "{} over {}, step {}: {dense} s sampled, {d:?}",
                p.satellite,
                p.station,
                k + 1
            );
            assert!(d.value > 0.0);
            checked += 1;
        }
    }
    assert_eq!(checked, 6);
}

/// Every number line of the contact plan carries the kind its quantity has, the output says how
/// its enclosures are rounded, and every gate it cites is a file and every limitation an anchor.
#[test]
fn every_contact_number_carries_its_kind_and_every_citation_exists() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/limitations.md")).unwrap();
    let text = write_results(&run(&contact_run()).unwrap());
    let block = text
        .split("OUTPUT_START\n")
        .find(|b| b.contains("TYPE = CONTACT_PLAN\n"))
        .unwrap();
    let mut seen = 0;
    for line in block.lines() {
        let Some((key, value)) = line.split_once(" = ") else {
            continue;
        };
        let kinds: &[&str] = match key {
            "CLOSING_STEPS" | "STEP_ELEVATION" | "WINDOW_COUNT" => &["EXACT"],
            "STEP_DURATION" | "WINDOW_VOLUME" | "VOLUME" | "VOLUME_PER_DAY" => &["ENCLOSURE"],
            "RISE" | "SET" => &["SAMPLED", "EXACT"],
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
    // Four pairs with no window, ten number lines each; two with one, thirteen each.
    assert_eq!(seen, 4 * 10 + 2 * 13);
    assert!(block.lines().any(|l| l.starts_with("ASSUMPTION = ")
        && l.contains("each enclosure's ends are rounded to nearest, not outward")));
    assert!(block.contains("LIMITATION = docs/limitations.md#lim-contact-plan\n"));
}

/// Under the secular `J2` rates the plan is still computed, its step elevations unchanged (they
/// depend on the orbit's radius only); an eccentric orbit is refused, as the circular-orbit
/// outputs refuse it.
#[test]
fn a_j2_study_has_its_plan_and_an_eccentric_orbit_is_refused() {
    let two_body = run(&contact_run()).unwrap();
    let mut s = contact_run();
    s.force_model = ForceModel::J2Secular {
        gm_km3_s2: s.force_model.gm_km3_s2(),
        j2: 0.001_082_626_68,
        reference_radius_km: 6378.137,
    };
    let j2 = run(&s).unwrap();
    for (a, b) in contact(&two_body).iter().zip(contact(&j2)) {
        assert_eq!(a.step_elevations_rad, b.step_elevations_rad);
        assert_eq!(a.windows.is_empty(), b.windows.is_empty());
    }
    let mut s = contact_run();
    s.orbits[0].eccentricity = 0.001;
    let study = run(&s).unwrap();
    let refused = study
        .outputs
        .iter()
        .find(|o| matches!(o.request, Request::ContactPlan(_)))
        .unwrap();
    assert!(matches!(
        refused.status,
        Status::Refused {
            refusal: Refusal::NotCircular { satellite: 0 },
            ..
        }
    ));
}
