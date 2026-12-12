//! The feasibility outputs (plan 18 Ф31.A wiring): the beta angle and the eclipse statistics of
//! `spacelab_propagation::eclipse` (Ф31.G), the power budget of `spacelab_propagation::power`
//! (Ф31.K), the thermal balance of `spacelab_propagation::thermal` (Ф34.E), the Δv budget of
//! `spacelab_propagation::delta_v` with Edelbaum's spiral of `spacelab_astro::lowthrust` (Ф31.L),
//! and the optical and SAR design figures of `spacelab_sensors::design` (Ф31.N), composed right.
//!
//! **Bit for bit.** Each number an output gives is the library function's own output at the same
//! inputs, compared by `to_bits`: the inputs are rebuilt here from the scenario by hand (the
//! circular orbit from the elements and the secular rates, the Sun's epoch on TT, each instant's
//! TAI seconds through the leap-second table), not taken from the runner. The library's gates stand
//! behind the numbers: `derivations/eclipse_beta.mac` (55 identities), `derivations/eclipse_beta.gp`
//! at 60 digits, and `crates/spacelab-propagation/tests/eclipse.rs`; for the power budget
//! `derivations/power_budget.mac` (48 identities), `derivations/power_budget.gp` at 60 digits and
//! `crates/spacelab-propagation/tests/power.rs`; for the thermal balance
//! `derivations/thermal_balance.mac` (49 identities), `derivations/thermal_balance.gp` at 60 digits
//! and `crates/spacelab-propagation/tests/thermal.rs`; for the Δv budget
//! `derivations/delta_v_budget.mac` (38 identities), `derivations/delta_v_budget.gp` at 60 digits,
//! `crates/spacelab-propagation/tests/delta_v.rs` and the Edelbaum tests of
//! `crates/spacelab-astro/src/lowthrust.rs`; for the designs `derivations/optical_design.mac`,
//! `derivations/sar_design.mac` and `derivations/sar_incidence.mac` with their `.gp` files and
//! `crates/spacelab-sensors/tests/design_gates.rs`. The SAR pulse timing is the library's at 301
//! PRFs, which meet a clear echo, a pulse inside the window and an earlier nadir echo. The
//! collision exposure of `spacelab_estimation::exposure` (Ф31.M) reads the catalogue
//! `tests/golden/feasibility_catalogue.tle`, seven synthetic element sets written for this test
//! (no tracked object's), its apsides rebuilt here from each set's eccentricity and Kozai mean
//! motion; behind it `derivations/collision_exposure.mac` (35 identities),
//! `derivations/collision_exposure.gp` at 60 digits and
//! `crates/spacelab-estimation/tests/collision_exposure.rs`. S1: each shell holds the sum of each
//! set's `radial_time_fraction` in it. The lifetime screening (Ф31.J) is pinned here under the toy
//! cycle of `lifetime_screening`'s sweep gate, because no in-tree space-weather fixture covers a
//! cycle plus a horizon; its figures are checked bit for bit in `tests/lifetime.rs`.
//!
//! **G2.** Every season edge inside the study is a sign change of `|β| − β*` within its stated
//! error, β recomputed with `beta_at` at the edge's instant less and plus that error; the seasons
//! and the full-sun intervals tile the study. S1: every β on an hourly grid of the study is within
//! the power budget's β-net radius of a neighbouring sample, and a zero radius fails (rule 16).
//!
//! **Refusals.** An eccentric orbit is `NOT_CIRCULAR`, an epoch more than a Julian century from
//! J2000 `SUN_SPAN` at the epoch and a study that ends past it `SUN_SPAN` at its end, and an orbit
//! below the surface a `DOMAIN` refusal naming `BAD_RADIUS` (`BAD_ORBIT` for the thermal balance);
//! a temperature term with `1 + κ ΔT ≤ 0` and a panel normal too short to normalise are power
//! `DOMAIN` refusals; a drawn-off fraction above the absorptance and a node that receives no heat
//! are thermal `DOMAIN` refusals, and a node too light for the integrator is `NO_CONVERGENCE`. A Δv
//! item the library refuses is `DOMAIN` with the item's index and the library error's name: plane
//! spreading under two-body motion (`NO_PRECESSION`), a perigee above the orbit, a floor above it,
//! a drift orbit under the floor, a plane change past Edelbaum's 2 rad, a margin that overflows the
//! total. A design input the library refuses is `DOMAIN` with the library's own name for it (a
//! swath edge past 90°, a pixel pitch that is zero in metres, a near look at the far one, a beam
//! wider than π, an orbit below the surface), a look past the limb `BEYOND_LIMB` with the
//! library's two angles, no signal and no noise `NO_SIGNAL`, and a figure past the largest double
//! `DOMAIN` with the library's name for it (`diffraction_cutoff`, `signal_electrons`,
//! `along_track`). A collision
//! input the library refuses is `DOMAIN` with the library's name (`EDGES`, `ENCOUNTER`,
//! `THRESHOLD`, `CROSS_SECTION`), an exposure that overflows `DOMAIN` named `EXPECTED_IMPACTS`; a
//! catalogue that does not read is an input error at its line.
//!
//! **S2.** The pinned scenario's results text, HTML and LaTeX are byte-identical run to run,
//! through a write and a re-read of the scenario, and to `tests/golden/feasibility_run.results`,
//! `.html` and `.tex`, the build's revision masked as `tests/report.rs` masks it.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use core::f64::consts::TAU;

use spacelab_core::time::tai_to_tt;
use spacelab_core::{Angle, Epoch, Tai, UtcDateTime, Vec3};
use spacelab_elements::KeplerianElements;
use spacelab_estimation::exposure::{
    Apsides, FluxSegment, cumulative_collision_probability, encounter_rate, expected_impacts,
    isotropic_mean_relative_speed, pc_threshold_radii, radial_time_fraction, spatial_density,
};
use spacelab_fa::{tai_to_utc, utc_to_tai};
use spacelab_propagation::delta_v::{
    self, DeltaV, DeltaVBudget, avoidance_allowance, deorbit, drag_makeup, hohmann,
    inclination_correction, phasing, plane_spread_by_drift_orbit, plane_spread_by_time,
    semi_major_axis_correction,
};
use spacelab_propagation::eclipse::{
    CircularOrbit, Enclosure, SUN_DIRECTION_RATE, beta_at, conical_eclipse, critical_beta,
    eclipse_fraction, eclipse_seasons, in_eclipse_season,
};
use spacelab_propagation::ephemeris::{AnalyticSun, Ephemeris};
use spacelab_propagation::launch::J2Field;
use spacelab_propagation::power::{
    self, PowerInput, SUN_DISTANCE_RATE, margin_floor, power_budget,
};
use spacelab_propagation::thermal::{self, thermal_balance};
use spacelab_scenario::{
    BetaTrack, CollisionRisk, CollisionRiskResult, DataFiles, DeltaVBudgetResult, DeltaVDetail,
    DeltaVKind, Faces, ForceModel, InputError, InputRecord, Inputs, Kind, OpticalDesign,
    OpticalDesignResult, PanelAttitude, Payload, PowerBudget, RecordMismatch, Refusal, Request,
    RevolutionPower, RunError, SarDesign, SarDesignResult, SarTiming, SatelliteEclipse,
    SatellitePower, SatelliteThermal, Scenario, Shadow, Status, Study, ThermalBalance, ThermalCase,
    ThermalCaseResult, Value, WalkerPattern, WindowValue, format_real, parse_scenario,
    run_with_data, sha256, to_html, to_tex, write_results, write_scenario,
};
use spacelab_sensors::design::DesignError;
use spacelab_sensors::design::optical::{
    DetectorNoise, MtfChain, Radiometry, box_mtf, diffraction_cutoff, diffraction_mtf,
    ground_sample_distance, imaging_snr, jitter_mtf, swath,
};
use spacelab_sensors::design::sar::{
    PulseTiming, SarRadar, Snr, Timing, azimuth_resolution, distributed_target_snr,
    doppler_bandwidth, ground_range_resolution, nesz, slant_range_resolution,
};

const FEASIBILITY_RUN: &str = include_str!("golden/feasibility_run.scn");
const FEASIBILITY_RESULTS: &str = include_str!("golden/feasibility_run.results");
const FEASIBILITY_HTML: &str = include_str!("golden/feasibility_run.html");
const FEASIBILITY_TEX: &str = include_str!("golden/feasibility_run.tex");
/// The pinned scenario's catalogue: seven synthetic element sets, five with a name line.
const CATALOGUE: &[u8] = include_bytes!("golden/feasibility_catalogue.tle");

/// WGS 84's `a`, m: the body of every eclipse.
const BODY: f64 = 6_378_137.0;

// ── Helpers ─────────────────────────────────────────────────────────────────────────────────────

/// `s` run on the pinned catalogue when an output reads one, and on no data file otherwise.
fn run(s: &Scenario) -> Result<Study, RunError> {
    let reads = s
        .outputs
        .iter()
        .any(|o| matches!(o.request, Request::CollisionRisk(_)));
    let data = DataFiles {
        space_weather: None,
        catalogue: reads.then_some(CATALOGUE),
    };
    run_with_data(s, &Inputs::default(), &data)
}

/// The satellites of a scenario by name as the eclipse module's circular orbits, rebuilt from the
/// file by hand: the radius `a`, the node and the inclination, the secular node rate (0 under
/// two-body motion), and one turn of the argument of latitude.
fn circular_orbits(s: &Scenario) -> Vec<(String, CircularOrbit)> {
    let mu = s.force_model.gm_km3_s2() * 1e9;
    let mut elements = Vec::new();
    for o in &s.orbits {
        elements.push(KeplerianElements {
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
                WalkerPattern::Delta => spacelab_constellation::WalkerPattern::Delta,
                _ => spacelab_constellation::WalkerPattern::Star,
            },
            inclination: Angle::from_degrees(w.inclination_deg),
            planes: w.planes,
            per_plane: w.per_plane,
            phasing: w.phasing,
            semi_major_axis: w.semi_major_axis_km * 1000.0,
            mu,
        }
        .generate(|e| elements.push(e));
    }
    let orbits = elements.iter().map(|e| {
        let (node, period) = match s.force_model {
            ForceModel::J2Secular {
                j2,
                reference_radius_km,
                ..
            } => {
                let re = reference_radius_km * 1000.0;
                let turn = e.anomalistic_mean_motion(re, j2) + e.apsidal_precession_rate(re, j2);
                (e.nodal_regression_rate(re, j2), TAU / turn)
            }
            _ => (0.0, TAU / e.mean_motion()),
        };
        CircularOrbit {
            radius: e.semi_major_axis,
            inclination: e.inclination.radians(),
            raan: e.raan.radians(),
            node_rate: node,
            period,
        }
    });
    s.satellite_names().into_iter().zip(orbits).collect()
}

/// The analytic Sun on the epoch's TT seconds past J2000; the scenario's epoch is on UTC.
fn sun(s: &Scenario) -> AnalyticSun {
    let tt = tai_to_tt(utc_to_tai(s.epoch).unwrap());
    AnalyticSun {
        epoch_j2000_seconds: tt.ns_since_j2000() as f64 / 1e9,
    }
}

/// The TAI seconds past the epoch of the instant `t` seconds past it on the naive UTC coordinate.
fn tai_seconds(s: &Scenario, t: f64) -> f64 {
    let ns = s.epoch.naive_ns_since_j2000() + (t * 1e9).round() as i128;
    let label = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
    (utc_to_tai(label).unwrap().ns_since_j2000() - utc_to_tai(s.epoch).unwrap().ns_since_j2000())
        as f64
        / 1e9
}

/// The naive UTC seconds past the epoch of the instant `dt` TAI seconds past it, at the
/// nanosecond.
fn naive_seconds(s: &Scenario, dt: f64) -> f64 {
    let tai0 = utc_to_tai(s.epoch).unwrap().ns_since_j2000();
    let tai = Epoch::<Tai>::from_ns_since_j2000(tai0 + (dt * 1e9).round() as i128).unwrap();
    (tai_to_utc(tai).unwrap().naive_ns_since_j2000() - s.epoch.naive_ns_since_j2000()) as f64 / 1e9
}

/// The pinned scenario, and the same under two-body motion, whose planes do not turn.
fn scenarios() -> [Scenario; 2] {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let mut two_body = s.clone();
    two_body.force_model = ForceModel::TwoBody {
        gm_km3_s2: s.force_model.gm_km3_s2(),
    };
    [s, two_body]
}

fn beta_tracks(study: &Study) -> &[BetaTrack] {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::BetaAngle(t),
                ..
            } => Some(t.as_slice()),
            _ => None,
        })
        .expect("a computed beta angle")
}

fn eclipses(study: &Study) -> &[SatelliteEclipse] {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::Eclipse(e),
                ..
            } => Some(e.as_slice()),
            _ => None,
        })
        .expect("a computed eclipse")
}

fn power_budgets(study: &Study) -> &[SatellitePower] {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::PowerBudget(p),
                ..
            } => Some(p.as_slice()),
            _ => None,
        })
        .expect("a computed power budget")
}

/// The power request of the pinned scenario, its third output.
fn power_request(s: &Scenario) -> PowerBudget {
    let Request::PowerBudget(p) = s.outputs[2].request else {
        panic!("the third output is the power budget");
    };
    p
}

/// The library's input for `orbit` at β `beta` and the Sun's distance `d`, rebuilt by hand from the
/// request: the capacity from W·h to J, the attitude law by its name.
fn power_input(p: &PowerBudget, orbit: &CircularOrbit, beta: f64, d: f64) -> PowerInput {
    PowerInput {
        orbit_radius: orbit.radius,
        body_radius: BODY,
        sun_distance: d,
        beta,
        period: orbit.period,
        shadow: match p.shadow {
            Shadow::Cylinder => power::Shadow::Cylinder,
            _ => power::Shadow::Cones,
        },
        attitude: match p.attitude {
            PanelAttitude::OrbitFixed { normal } => power::PanelAttitude::OrbitFixed { normal },
            PanelAttitude::SingleAxis => power::PanelAttitude::SingleAxisTracking,
            PanelAttitude::TwoAxis => power::PanelAttitude::TwoAxisTracking,
            PanelAttitude::NadirBodyFixed { normal } => {
                power::PanelAttitude::NadirBodyFixed { normal }
            }
            PanelAttitude::Inertial { normal } => power::PanelAttitude::InertiallyFixed { normal },
            _ => unreachable!(),
        },
        array: power::SolarArray {
            area: p.array_area_m2,
            efficiency: p.efficiency,
            loss_per_year: p.loss_per_year,
            years: p.years,
            temperature_coefficient: p.temperature_coefficient_per_k,
            temperature_offset: p.temperature_offset_k,
        },
        load: p.load_w,
        battery: power::Battery {
            capacity: p.capacity_wh * 3600.0,
            charge_efficiency: p.charge_efficiency,
            discharge_efficiency: p.discharge_efficiency,
        },
    }
}

/// The length of the Sun's position `dt` TAI seconds past `sun`'s epoch, m, by the workspace's
/// vector norm (`Vec3::norm`, whose dot product fuses its multiply-adds).
fn sun_distance(sun: AnalyticSun, dt: f64) -> f64 {
    let [x, y, z] = sun.position(dt);
    Vec3::new(x, y, z).norm()
}

/// The refusal of every output of `s`'s run: each must be refused.
fn refusals(s: &Scenario) -> Vec<Refusal> {
    run(s)
        .unwrap()
        .outputs
        .iter()
        .map(|o| match o.status {
            Status::Refused { refusal, .. } => refusal,
            ref other => panic!("{:?}: {other:?}", o.request),
        })
        .collect()
}

/// The value of the build's revision and tree masked: in the results text the two lines; in the
/// HTML and the LaTeX the content of the first identifier on the record's two rows.
fn masked(text: &str) -> String {
    let between = |line: &str, open: &str, close: &str| {
        let start = line.find(open).unwrap() + open.len();
        let end = start + line[start..].find(close).unwrap();
        format!("{}*{}", &line[..start], &line[end..])
    };
    text.lines()
        .map(|l| {
            if l.starts_with("LIBRARY_REVISION = ") {
                "LIBRARY_REVISION = *".to_owned()
            } else if l.starts_with("LIBRARY_TREE = ") {
                "LIBRARY_TREE = *".to_owned()
            } else if l.starts_with("<tr><th>Library revision</th>")
                || l.starts_with("<tr><th>Library tree</th>")
            {
                between(l, "<code>", "</code>")
            } else if l.starts_with("\\textbf{Library revision} & ")
                || l.starts_with("\\textbf{Library tree} & ")
            {
                between(l, "\\sltt{", "}")
            } else {
                l.to_owned()
            }
        })
        .map(|l| l + "\n")
        .collect()
}

/// `text`, masked, is `golden`; otherwise this run's bytes go to a file named after it and the
/// test fails.
fn assert_pinned(text: &str, golden: &str, name: &str) {
    let text = masked(text);
    if text != golden {
        let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &text).unwrap();
        panic!("the output differs from tests/golden/{name}; this run's is in {path}");
    }
}

/// `x` and `y` are the same double.
fn same(x: f64, y: f64) -> bool {
    x.to_bits() == y.to_bits()
}

// ── Bit for bit ─────────────────────────────────────────────────────────────────────────────────

/// Every β sample is `beta_at` of the satellite's circular orbit at the instant's TAI seconds past
/// the epoch, to the bit, under the secular `J2` rates and under two-body motion; the instants are a
/// ground track's, `0, step, …` and the study's end.
#[test]
fn every_beta_is_the_library_s_bit_for_bit() {
    let mut compared = 0;
    for s in scenarios() {
        let study = run(&s).unwrap();
        let Request::BetaAngle { step_s } = s.outputs[0].request else {
            panic!("the first output is the beta angle");
        };
        let orbits = circular_orbits(&s);
        let tracks = beta_tracks(&study);
        assert_eq!(tracks.len(), orbits.len());
        let sun = sun(&s);
        for (track, (name, orbit)) in tracks.iter().zip(&orbits) {
            assert_eq!(&track.satellite, name);
            assert_eq!(track.samples.len(), 31);
            for (k, sample) in track.samples.iter().enumerate() {
                let t = k as f64 * step_s;
                assert!(same(sample.t_s.value, t), "{name} {k}");
                assert_eq!(sample.t_s.kind, Kind::Exact);
                assert_eq!(sample.beta_rad.kind, Kind::Exact);
                let beta = beta_at(orbit, sun, tai_seconds(&s, t)).unwrap();
                assert!(same(sample.beta_rad.value, beta), "{name} {k}");
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 2 * 93);
}

/// Every eclipse number is the library's at the same inputs, to the bit: `critical_beta`, β at the
/// epoch, `eclipse_fraction` and the duration it gives, `conical_eclipse`'s fractions, and
/// `eclipse_seasons`' windows (mapped to the naive UTC coordinate), least β and longest eclipse;
/// under the secular `J2` rates and under two-body motion. An edge the scan cut at the study's start
/// or end, where `in_eclipse_season` says its interval holds there, is that end, `EXACT`; every other
/// edge is `SAMPLED`.
#[test]
fn every_eclipse_number_is_the_library_s_bit_for_bit() {
    let (mut seasons, mut full_sun, mut cut_edges) = (0, 0, 0);
    for s in scenarios() {
        let study = run(&s).unwrap();
        let Request::Eclipse { tolerance_s } = s.outputs[1].request else {
            panic!("the second output is the eclipse");
        };
        let sun = sun(&s);
        let d = sun_distance(sun, 0.0);
        let span = s.duration_s;
        let end = tai_seconds(&s, span);
        let error = tolerance_s + 4.0 * f64::EPSILON * end + 1e-9;
        let orbits = circular_orbits(&s);
        let got = eclipses(&study);
        assert_eq!(got.len(), orbits.len());
        for (e, (name, orbit)) in got.iter().zip(&orbits) {
            assert_eq!(&e.satellite, name);
            let r = orbit.radius;
            let beta = beta_at(orbit, sun, 0.0).unwrap();
            let fraction = eclipse_fraction(r, BODY, beta).unwrap();
            let cones = conical_eclipse(r, BODY, d, beta).unwrap();
            let exact = [
                (e.critical_beta_rad, critical_beta(r, BODY).unwrap()),
                (e.beta_rad, beta),
                (e.fraction, fraction),
                (e.duration_s, fraction * orbit.period),
                (e.umbra, cones.umbra),
                (e.penumbra, cones.penumbra),
            ];
            for (k, (v, want)) in exact.into_iter().enumerate() {
                assert_eq!(v.kind, Kind::Exact, "{name} {k}");
                assert!(same(v.value, want), "{name} {k}: {} {want}", v.value);
            }
            let enclosure = |v: Value, value: f64, lower: f64, upper: f64| {
                let Kind::Enclosure {
                    lower: lo,
                    upper: hi,
                } = v.kind
                else {
                    panic!("{name}: {v:?}");
                };
                assert!(
                    same(v.value, value) && same(lo, lower) && same(hi, upper),
                    "{name}: {v:?}"
                );
            };
            enclosure(
                e.mean_shadow,
                cones.mean_shadow,
                cones.umbra,
                cones.penumbra,
            );
            let library = eclipse_seasons(orbit, BODY, sun, 0.0, end, tolerance_s).unwrap();
            let (least, longest) = (library.least_beta, library.longest_eclipse);
            enclosure(e.least_beta_rad, least.lower, least.lower, least.upper);
            enclosure(
                e.longest_eclipse_s,
                longest.upper,
                longest.lower,
                longest.upper,
            );
            let held = |dt| in_eclipse_season(orbit, BODY, sun, dt).unwrap();
            let (at_start, at_end) = (held(0.0), held(end));
            for (mine, theirs, holds) in [
                (&e.seasons, &library.seasons, (at_start, at_end)),
                (&e.full_sun, &library.full_sun, (!at_start, !at_end)),
            ] {
                assert_eq!(mine.len(), theirs.len(), "{name}");
                for (w, l) in mine.iter().zip(theirs) {
                    for (v, dt, cut) in [
                        (w.rise_s, l.rise, holds.0 && l.rise == 0.0),
                        (w.set_s, l.set, holds.1 && l.set == end),
                    ] {
                        // A cut edge is the study's own end; a located one maps back, even where it
                        // rounds to an end.
                        let expected = match (cut, dt == 0.0) {
                            (true, true) => 0.0,
                            (true, false) => span,
                            (false, _) => naive_seconds(&s, dt),
                        };
                        assert!(same(v.value, expected), "{name}: {v:?} {dt}");
                        let kind = if cut {
                            Kind::Exact
                        } else {
                            Kind::Sampled { error }
                        };
                        assert_eq!(v.kind, kind, "{name}: {v:?} {dt}");
                        cut_edges += usize::from(cut);
                    }
                }
            }
            seasons += e.seasons.len();
            full_sun += e.full_sun.len();
        }
    }
    // The two hold both kinds of interval, edges inside the study and at its ends included.
    assert!(seasons > 0 && full_sun > 0, "{seasons} {full_sun}");
    assert!(cut_edges > 0, "{cut_edges}");
}

// ── G2 and the tiling ───────────────────────────────────────────────────────────────────────────

/// The seasons and the full-sun intervals tile the study in time order, and every edge inside it is
/// a sign change of `|β| − β*` within its stated error: in a season on one side and out on the
/// other. The mean shadow lies in its enclosure and the least β's and the longest eclipse's values
/// in theirs.
#[test]
fn every_season_edge_is_a_root_and_the_intervals_tile_the_study() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&s).unwrap();
    let sun = sun(&s);
    let span = s.duration_s;
    let mut inner = 0;
    for (e, (_, orbit)) in eclipses(&study).iter().zip(circular_orbits(&s)) {
        let critical = critical_beta(orbit.radius, BODY).unwrap();
        let in_season =
            |t: f64| beta_at(&orbit, sun, tai_seconds(&s, t)).unwrap().abs() <= critical;
        let mut all: Vec<(WindowValue, bool)> = e
            .seasons
            .iter()
            .map(|w| (*w, true))
            .chain(e.full_sun.iter().map(|w| (*w, false)))
            .collect();
        all.sort_by(|a, b| a.0.rise_s.value.total_cmp(&b.0.rise_s.value));
        let all: Vec<(Value, Value, bool)> = all
            .into_iter()
            .map(|(w, s)| (w.rise_s, w.set_s, s))
            .collect();
        assert_eq!(all.first().unwrap().0.value, 0.0);
        assert_eq!(all.last().unwrap().1.value, span);
        for pair in all.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
            assert_ne!(pair[0].2, pair[1].2);
        }
        for &(rise, set, season) in &all {
            assert!(rise.value < set.value);
            for (v, opening) in [(rise, true), (set, false)] {
                let edge = v.value;
                if edge == 0.0 || edge == span {
                    assert_eq!(v.kind, Kind::Exact, "a cut edge is the study's end: {v:?}");
                    continue;
                }
                let Kind::Sampled { error } = v.kind else {
                    panic!("a season edge is sampled: {v:?}");
                };
                let (before, after) = (in_season(edge - error), in_season(edge + error));
                let inside = season == opening;
                assert_eq!((before, after), (!inside, inside), "{edge}");
                inner += 1;
            }
        }
        for v in [e.mean_shadow, e.least_beta_rad, e.longest_eclipse_s] {
            let Kind::Enclosure { lower, upper } = v.kind else {
                panic!("{v:?}");
            };
            assert!(lower <= v.value && v.value <= upper, "{v:?}");
        }
    }
    assert!(inner >= 2, "{inner}");
}

// ── Refusals ────────────────────────────────────────────────────────────────────────────────────

/// An orbit with `e > 0`, however small, is refused by every output with its index; `e = 0` is
/// circular.
#[test]
fn an_eccentric_orbit_is_not_circular() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.orbits[0].eccentricity = f64::from_bits(1);
    // The Δv budget's items and the lifetime screening state their own orbits: they read no
    // satellite.
    s.outputs.retain(|o| {
        !matches!(
            o.request,
            Request::DeltaVBudget { .. } | Request::Lifetime(_)
        )
    });
    assert_eq!(refusals(&s), [Refusal::NotCircular { satellite: 0 }; 7]);
    let text = write_results(&run(&s).unwrap());
    assert!(text.contains("\nREASON = NOT_CIRCULAR\nSATELLITE_INDEX = 0\n"));
}

/// An epoch more than a Julian century from J2000 is refused at the epoch by every output that reads
/// the Sun, and a study that starts inside the century and ends past it is refused by the eclipse
/// seasons at its end and by the beta angle and the power budget's β scan at their first sample
/// past the century. The thermal balance, whose cases state their own β and Sun's distance,
/// evaluates no instant and is computed.
#[test]
fn an_instant_past_the_sun_s_century_is_refused_where_it_is() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.epoch = UtcDateTime::new(2101, 1, 1, 0, 0, 0.0).unwrap();
    assert!(matches!(
        run(&s).unwrap().outputs[3].status,
        Status::Done {
            payload: Payload::ThermalBalance(_),
            ..
        }
    ));
    s.outputs.truncate(3);
    assert_eq!(refusals(&s), [Refusal::SunSpan { at_s: 0.0 }; 3]);
    let text = write_results(&run(&s).unwrap());
    assert!(text.contains("\nREASON = SUN_SPAN\nAT = 0 EXACT [s]\n"));

    // 2100-01-01T12:00 TT is the century's end: 11:58:50.816 UTC with TAI − UTC at 37 s. Ten days
    // before it, a thirty-day study crosses it on its eleventh daily sample.
    s.epoch = UtcDateTime::new(2099, 12, 22, 12, 0, 0.0).unwrap();
    assert_eq!(
        refusals(&s),
        [
            Refusal::SunSpan {
                at_s: 10.0 * 86_400.0
            },
            Refusal::SunSpan { at_s: s.duration_s },
            Refusal::SunSpan {
                at_s: 10.0 * 86_400.0
            },
        ]
    );
}

/// An orbit below the body's radius has no eclipse geometry: the eclipse output and the power
/// budget are domain refusals naming the satellite and `BAD_RADIUS`, the thermal balance one naming
/// it and `BAD_ORBIT`; its β, a direction, is still computed.
#[test]
fn an_orbit_below_the_surface_is_a_domain_refusal() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.walkers.clear();
    s.orbits.push(s.orbits[0].clone());
    s.orbits[1].name = "LOW".into();
    s.orbits[1].semi_major_axis_km = 6000.0;
    let study = run(&s).unwrap();
    assert!(matches!(study.outputs[0].status, Status::Done { .. }));
    for (output, quantity) in
        study.outputs[1..]
            .iter()
            .zip(["BAD_RADIUS", "BAD_RADIUS", "BAD_ORBIT"])
    {
        let Status::Refused { refusal, .. } = output.status else {
            panic!("{:?}", output.status);
        };
        assert_eq!(refusal, Refusal::Domain { index: 1, quantity });
    }
    let text = write_results(&study);
    assert!(text.contains("\nREASON = DOMAIN\nINDEX = 1\nQUANTITY = BAD_RADIUS\n"));
}

/// The array's temperature term `1 + κ ΔT` joins two keywords, so the file admits `κ ΔT = −1` and
/// the library refuses it: a `DOMAIN` refusal naming the first satellite and `BAD_ARRAY`. A panel
/// normal of `10⁻²⁰⁰`, which the file admits as a direction, has a square that underflows to zero:
/// `BAD_NORMAL`.
#[test]
fn an_array_or_a_normal_the_library_refuses_is_a_power_domain_refusal() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let cases = [
        (
            PowerBudget {
                temperature_coefficient_per_k: -0.01,
                temperature_offset_k: 100.0,
                ..power_request(&s)
            },
            "BAD_ARRAY",
        ),
        (
            PowerBudget {
                attitude: PanelAttitude::NadirBodyFixed {
                    normal: [0.0, 0.0, 1e-200],
                },
                ..power_request(&s)
            },
            "BAD_NORMAL",
        ),
    ];
    for (request, quantity) in cases {
        let mut t = s.clone();
        t.outputs[2].request = Request::PowerBudget(request);
        assert!(t.validate().is_ok());
        let Status::Refused { refusal, .. } = run(&t).unwrap().outputs[2].status else {
            panic!("{quantity}");
        };
        assert_eq!(refusal, Refusal::Domain { index: 0, quantity });
        let text = write_results(&run(&t).unwrap());
        assert!(text.contains(&format!(
            "\nREASON = DOMAIN\nINDEX = 0\nQUANTITY = {quantity}\n"
        )));
    }
}

/// The thermal request of the pinned scenario, its fourth output.
fn thermal_request(s: &Scenario) -> ThermalBalance {
    let Request::ThermalBalance(t) = s.outputs[3].request else {
        panic!("the fourth output is the thermal balance");
    };
    t
}

/// The fourth output's refusal when its request is `t`, which the file admits; the results text
/// names it as `lines`.
fn thermal_refusal(s: &Scenario, t: ThermalBalance, lines: &str) -> Refusal {
    let mut s = s.clone();
    s.outputs[3].request = Request::ThermalBalance(t);
    assert!(s.validate().is_ok());
    let study = run(&s).unwrap();
    assert!(write_results(&study).contains(lines), "{lines}");
    let Status::Refused { refusal, .. } = study.outputs[3].status else {
        panic!("{:?}", study.outputs[3].status);
    };
    refusal
}

/// The drawn-off fraction is at most the absorptance, a domain that joins two keywords: the file
/// admits `DRAWN_OFF = 0.3` over `ABSORPTANCE = 0.2` and the library refuses it, `BAD_RADIATOR`. A
/// black plate (`α = 0`) with no internal heat under no Earth infrared receives no heat: its
/// equilibrium would be 0 K, `NO_HEAT`. A zenith-facing plate of 1 mJ/K with no internal heat
/// under no Earth infrared relaxes in milliseconds in the Sun but has nothing to hold it above 0 K
/// while the Sun is behind it, so the quasi-static enclosure cannot answer and the shooting passes
/// its step budget: `NO_CONVERGENCE`.
#[test]
fn a_radiator_or_a_node_the_library_refuses_is_a_thermal_refusal() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let base = thermal_request(&s);
    let dark = |c: ThermalCase| ThermalCase {
        earth_infrared_w_m2: 0.0,
        ..c
    };
    let cases = [
        (
            ThermalBalance {
                drawn_off: 0.3,
                ..base
            },
            "\nREASON = DOMAIN\nINDEX = 0\nQUANTITY = BAD_RADIATOR\n",
            Refusal::Domain {
                index: 0,
                quantity: "BAD_RADIATOR",
            },
        ),
        (
            ThermalBalance {
                absorptance: 0.0,
                internal_heat_w: 0.0,
                hot: dark(base.hot),
                cold: dark(base.cold),
                ..base
            },
            "\nREASON = DOMAIN\nINDEX = 0\nQUANTITY = NO_HEAT\n",
            Refusal::Domain {
                index: 0,
                quantity: "NO_HEAT",
            },
        ),
        (
            ThermalBalance {
                radiator_normal: [1.0, 0.0, 0.0],
                heat_capacity_j_k: 1e-3,
                internal_heat_w: 0.0,
                hot: dark(base.hot),
                cold: dark(base.cold),
                ..base
            },
            "\nREASON = NO_CONVERGENCE\nINDEX = 0\n",
            Refusal::NoConvergence { index: 0 },
        ),
    ];
    for (request, lines, want) in cases {
        assert_eq!(thermal_refusal(&s, request, lines), want);
    }
}

// ── Power budget ────────────────────────────────────────────────────────────────────────────────

/// The library's enclosure at `lower`'s end, as the results give it.
fn holds(v: Value, e: Enclosure, lower: bool) -> bool {
    let Kind::Enclosure {
        lower: lo,
        upper: hi,
    } = v.kind
    else {
        return false;
    };
    same(v.value, if lower { e.lower } else { e.upper }) && same(lo, e.lower) && same(hi, e.upper)
}

/// Every figure is the library's: the seven enclosures of `power_budget` at each value's safe end.
fn same_revolution(r: &RevolutionPower, b: &power::PowerBudget) -> bool {
    holds(r.eclipse_half_angle_rad, b.eclipse_half_angle, false)
        && holds(r.eclipse_duration_s, b.eclipse_duration, false)
        && holds(r.mean_cosine, b.mean_cosine, true)
        && holds(r.mean_array_power_w, b.mean_array_power, true)
        && holds(r.array_energy_j, b.array_energy, true)
        && holds(r.margin_j, b.margin, true)
        && holds(r.depth_of_discharge, b.depth_of_discharge, false)
}

/// The power budget at the epoch and at the worst sample is `power_budget` at inputs rebuilt by
/// hand, to the bit, under the secular `J2` rates and under two-body motion: β by `beta_at`, the
/// Sun's distance by `AnalyticSun`, the capacity in joules. The worst sample is found here by its
/// definition, the least lower end of the margin over a ground track's instants, the first of
/// equals; its time, β and Sun's distance are exact, the β-net radius is
/// `(|Ω̇| + SUN_DIRECTION_RATE)·g/2` with `g` the longest TAI gap between samples, the distance net
/// `SUN_DISTANCE_RATE·g/2`, and the study's floor the least `margin_floor` of the samples on them.
#[test]
fn every_power_figure_is_the_library_s_bit_for_bit() {
    let mut compared = 0;
    for s in scenarios() {
        let study = run(&s).unwrap();
        let p = power_request(&s);
        let sun = sun(&s);
        let span = s.duration_s;
        let mut times: Vec<f64> = (0..=(span / p.step_s).floor() as u32)
            .map(|k| f64::from(k) * p.step_s)
            .collect();
        if *times.last().unwrap() != span {
            times.push(span);
        }
        let orbits = circular_orbits(&s);
        let got = power_budgets(&study);
        assert_eq!(got.len(), orbits.len());
        for (g, (name, orbit)) in got.iter().zip(&orbits) {
            assert_eq!(&g.satellite, name);
            let at = |t: f64| {
                let dt = tai_seconds(&s, t);
                let beta = beta_at(orbit, sun, dt).unwrap();
                let d = sun_distance(sun, dt);
                (
                    dt,
                    beta,
                    d,
                    power_budget(&power_input(&p, orbit, beta, d)).unwrap(),
                )
            };
            let all: Vec<_> = times.iter().map(|&t| (t, at(t))).collect();
            let (_, (_, beta0, d0, b0)) = &all[0];
            let mut worst = &all[0];
            for x in &all[1..] {
                if x.1.3.margin.lower < worst.1.3.margin.lower {
                    worst = x;
                }
            }
            let gap = all
                .windows(2)
                .map(|w| w[1].1.0 - w[0].1.0)
                .fold(0.0, f64::max);
            let (t_w, (_, beta_w, d_w, b_w)) = worst;
            let rho = (orbit.node_rate.abs() + SUN_DIRECTION_RATE) * gap / 2.0;
            let net = SUN_DISTANCE_RATE * gap / 2.0;
            let floor = all
                .iter()
                .map(|(_, (_, beta, d, _))| {
                    margin_floor(&power_input(&p, orbit, *beta, *d), rho, net)
                        .unwrap()
                        .floor
                })
                .fold(f64::INFINITY, f64::min);
            for (v, want) in [
                (g.period_s, orbit.period),
                (g.beta_rad, *beta0),
                (g.sun_distance_m, *d0),
                (g.beta_net_radius_rad, rho),
                (g.sun_distance_net_radius_m, net),
                (g.study_margin_floor_j, floor),
                (g.worst_t_s, *t_w),
                (g.worst_beta_rad, *beta_w),
                (g.worst_sun_distance_m, *d_w),
            ] {
                assert_eq!(v.kind, Kind::Exact, "{name}");
                assert!(same(v.value, want), "{name}: {} {want}", v.value);
            }
            assert_eq!(g.samples, times.len());
            assert!(same_revolution(&g.epoch, b0), "{name}");
            assert!(same_revolution(&g.worst, b_w), "{name}");
            compared += all.len();
        }
    }
    assert_eq!(compared, 2 * 93);
}

/// S1: every β of the study, on an hourly grid, is within the β-net radius of one of the two
/// samples about it; a radius of zero fails the grid (rule 16).
#[test]
fn every_beta_of_the_study_is_within_the_net_radius_of_a_sample() {
    let scenario = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&scenario).unwrap();
    let step = power_request(&scenario).step_s;
    let span = scenario.duration_s;
    let sun = sun(&scenario);
    let (mut checked, mut caught) = (0, 0);
    for (budget, (_, orbit)) in power_budgets(&study).iter().zip(circular_orbits(&scenario)) {
        let radius = budget.beta_net_radius_rad.value;
        let beta = |t: f64| beta_at(&orbit, sun, tai_seconds(&scenario, t)).unwrap();
        for hour in 0..=720_u32 {
            let t = f64::from(hour) * 3600.0;
            let k = (t / step).floor();
            let (a, b) = (k * step, ((k + 1.0) * step).min(span));
            let off = (beta(t) - beta(a)).abs().min((beta(t) - beta(b)).abs());
            assert!(off <= radius, "{t}: {off} > {radius}");
            if off > 0.0 {
                caught += 1;
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 3 * 721);
    assert!(caught > 0);
}

/// S1: the lower end of the margin at every hour of the study is at or above the study's floor.
/// Held to its nearest sample's margin instead, with no bound between samples, some hour falls
/// below it (rule 16).
#[test]
fn every_margin_of_the_study_is_at_or_above_its_floor() {
    let scenario = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&scenario).unwrap();
    let p = power_request(&scenario);
    let sun = sun(&scenario);
    let step = p.step_s;
    let (mut checked, mut unbounded) = (0, 0);
    for (budget, (name, orbit)) in power_budgets(&study).iter().zip(circular_orbits(&scenario)) {
        let floor = budget.study_margin_floor_j.value;
        let margin = |t: f64| {
            let dt = tai_seconds(&scenario, t);
            let beta = beta_at(&orbit, sun, dt).unwrap();
            power_budget(&power_input(&p, &orbit, beta, sun_distance(sun, dt)))
                .unwrap()
                .margin
                .lower
        };
        let mut least = f64::INFINITY;
        for hour in 0..=720_u32 {
            let t = f64::from(hour) * 3600.0;
            let m = margin(t);
            assert!(m >= floor, "{name} at hour {hour}: {m} below {floor}");
            least = least.min(m);
            if m < margin((t / step).round() * step) {
                unbounded += 1;
            }
            checked += 1;
        }
        eprintln!(
            "{name}: worst sample {} J, least hourly {least} J, floor {floor} J",
            budget.worst.margin_j.value
        );
    }
    assert_eq!(checked, 3 * 721);
    assert!(unbounded > 0);
}

// ── Thermal balance ─────────────────────────────────────────────────────────────────────────────

/// Every figure of a case is the library's: the value at `hot`'s end (upper for the hot case), the
/// time constant at the end of that equilibrium, the iterations the same.
fn same_case(r: &ThermalCaseResult, b: &thermal::ThermalBalance, hot: bool) -> bool {
    holds(r.mean_absorbed_flux_w_m2, b.mean_absorbed_flux, !hot)
        && holds(r.equilibrium_k, b.equilibrium, !hot)
        && holds(r.time_constant_s, b.time_constant, hot)
        && holds(r.minimum_k, b.minimum, !hot)
        && holds(r.maximum_k, b.maximum, !hot)
        && r.iterations == b.iterations
}

/// Each satellite's hot and cold case is `thermal_balance` at inputs rebuilt by hand, to the bit,
/// under the secular `J2` rates and under two-body motion: the radius and the revolution the
/// satellite's, β from degrees, the Sun's distance from kilometres. The hot case's equilibrium is
/// above the cold case's, and each value lies in its enclosure.
#[test]
fn every_thermal_figure_is_the_library_s_bit_for_bit() {
    let mut compared = 0;
    for s in scenarios() {
        let study = run(&s).unwrap();
        let t = thermal_request(&s);
        let got: &[SatelliteThermal] = study
            .outputs
            .iter()
            .find_map(|o| match &o.status {
                Status::Done {
                    payload: Payload::ThermalBalance(t),
                    ..
                } => Some(t.as_slice()),
                _ => None,
            })
            .expect("a computed thermal balance");
        let orbits = circular_orbits(&s);
        assert_eq!(got.len(), orbits.len());
        for (g, (name, orbit)) in got.iter().zip(&orbits) {
            assert_eq!(&g.satellite, name);
            assert_eq!(g.period_s.kind, Kind::Exact);
            assert!(same(g.period_s.value, orbit.period), "{name}");
            let balance = |c: &ThermalCase| {
                thermal_balance(
                    &thermal::Exposure {
                        orbit_radius: orbit.radius,
                        body_radius: BODY,
                        sun_distance: c.sun_distance_km * 1000.0,
                        beta: Angle::from_degrees(c.beta_deg).radians(),
                        shadow: match t.shadow {
                            Shadow::Cylinder => power::Shadow::Cylinder,
                            _ => power::Shadow::Cones,
                        },
                        albedo: c.albedo,
                        earth_infrared: c.earth_infrared_w_m2,
                        radiator: thermal::Radiator {
                            normal: t.radiator_normal,
                            faces: match t.faces {
                                Faces::One => thermal::Faces::One,
                                _ => thermal::Faces::Two,
                            },
                            emittance: t.emittance,
                            absorptance: t.absorptance,
                            drawn_off: t.drawn_off,
                        },
                    },
                    &thermal::Node {
                        area: t.radiator_area_m2,
                        capacity: t.heat_capacity_j_k,
                        internal_heat: t.internal_heat_w,
                        period: orbit.period,
                    },
                )
                .unwrap()
            };
            assert!(same_case(&g.hot, &balance(&t.hot), true), "{name}");
            assert!(same_case(&g.cold, &balance(&t.cold), false), "{name}");
            assert!(
                g.hot.equilibrium_k.value > g.cold.equilibrium_k.value,
                "{name}"
            );
            compared += 2;
        }
    }
    assert_eq!(compared, 2 * 3 * 2);
}

// ── Δv budget ───────────────────────────────────────────────────────────────────────────────────

fn delta_v_budget_of(study: &Study) -> &DeltaVBudgetResult {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::DeltaVBudget(b),
                ..
            } => Some(b),
            _ => None,
        })
        .expect("a computed Δv budget")
}

/// The capacity the pinned scenario's Δv budget is checked against, its fifth output.
fn capacity(s: &Scenario) -> Option<f64> {
    let Request::DeltaVBudget { capacity_m_s } = s.outputs[4].request else {
        panic!("the fifth output is the Δv budget");
    };
    capacity_m_s
}

/// Every Δv item is the library's at its inputs rebuilt by hand, to the bit: kilometres times 1000,
/// degrees through `Angle`, `GM`, `J2` and its radius from the force model, Edelbaum's speeds
/// `√(µ/r)`, a rate over its duration; each detail the library's own field. The total is a
/// `DeltaVBudget` filled here in the same order with the same margins, and the verdict its `fits`
/// at the capacity. Every kind of item is in the pinned scenario.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one arm per item kind: a table of library calls"
)]
fn every_delta_v_item_is_the_library_s_bit_for_bit() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&s).unwrap();
    let got = delta_v_budget_of(&study);
    let ForceModel::J2Secular {
        gm_km3_s2,
        j2,
        reference_radius_km,
    } = s.force_model
    else {
        panic!("the pinned scenario is under J2");
    };
    let mu = gm_km3_s2 * 1e9;
    let field = J2Field {
        mu,
        radius: reference_radius_km * 1000.0,
        j2,
    };
    let km = |x: f64| x * 1000.0;
    let rad = |x: f64| Angle::from_degrees(x).radians();
    let exact = |v: Value, want: f64| v.kind == Kind::Exact && same(v.value, want);
    let mut budget = DeltaVBudget::new();
    let mut kinds = Vec::new();
    assert_eq!(got.items.len(), s.delta_v_items.len());
    for (item, mine) in s.delta_v_items.iter().zip(&got.items) {
        assert_eq!(
            (mine.name.as_str(), mine.item),
            (item.name.as_str(), item.kind.keyword())
        );
        assert!(exact(mine.margin, item.margin), "{}", item.name);
        let (dv, detail) = match item.kind {
            DeltaVKind::Hohmann {
                from_radius_km,
                to_radius_km,
            } => {
                let h = hohmann(km(from_radius_km), km(to_radius_km), mu).unwrap();
                let DeltaVDetail::Hohmann {
                    first_burn_m_s,
                    second_burn_m_s,
                    transfer_time_s,
                } = mine.detail
                else {
                    panic!("{mine:?}");
                };
                assert!(exact(first_burn_m_s, h.first.metres_per_second()));
                assert!(exact(second_burn_m_s, h.second.metres_per_second()));
                assert!(exact(transfer_time_s, h.time));
                (h.total(), None)
            }
            DeltaVKind::SemiMajorAxisCorrection {
                semi_major_axis_km,
                delta_semi_major_axis_km,
            } => (
                semi_major_axis_correction(
                    km(semi_major_axis_km),
                    km(delta_semi_major_axis_km),
                    mu,
                )
                .unwrap(),
                None,
            ),
            DeltaVKind::InclinationCorrection {
                semi_major_axis_km,
                delta_inclination_deg,
            } => (
                inclination_correction(km(semi_major_axis_km), rad(delta_inclination_deg), mu)
                    .unwrap(),
                None,
            ),
            DeltaVKind::PlaneSpreadByTime {
                semi_major_axis_km,
                inclination_deg,
                delta_raan_deg,
                drift_time_s,
                floor_radius_km,
            } => {
                let p = plane_spread_by_time(
                    km(semi_major_axis_km),
                    rad(inclination_deg),
                    rad(delta_raan_deg),
                    drift_time_s,
                    field,
                    km(floor_radius_km),
                )
                .unwrap();
                same_spread(mine.detail, &p);
                (p.delta_v, None)
            }
            DeltaVKind::PlaneSpreadByDriftOrbit {
                semi_major_axis_km,
                inclination_deg,
                delta_raan_deg,
                drift_semi_major_axis_km,
                floor_radius_km,
            } => {
                let p = plane_spread_by_drift_orbit(
                    km(semi_major_axis_km),
                    rad(inclination_deg),
                    rad(delta_raan_deg),
                    km(drift_semi_major_axis_km),
                    field,
                    km(floor_radius_km),
                )
                .unwrap();
                same_spread(mine.detail, &p);
                (p.delta_v, None)
            }
            DeltaVKind::Phasing {
                semi_major_axis_km,
                phase_deg,
                revolutions,
                floor_radius_km,
            } => {
                let p = phasing(
                    km(semi_major_axis_km),
                    rad(phase_deg),
                    revolutions,
                    mu,
                    km(floor_radius_km),
                )
                .unwrap();
                let DeltaVDetail::Phasing {
                    semi_major_axis_m,
                    other_apsis_m,
                    time_s,
                } = mine.detail
                else {
                    panic!("{mine:?}");
                };
                assert!(exact(semi_major_axis_m, p.semi_major_axis));
                assert!(exact(other_apsis_m, p.other_apsis));
                assert!(exact(time_s, p.time));
                (p.delta_v, None)
            }
            DeltaVKind::DragMakeup {
                semi_major_axis_km,
                density_kg_m3,
                ballistic_coefficient_m2_kg,
                duration_s,
            } => {
                let rate = drag_makeup(
                    km(semi_major_axis_km),
                    density_kg_m3,
                    ballistic_coefficient_m2_kg,
                    mu,
                )
                .unwrap();
                (rate.over(duration_s).unwrap(), Some((rate, duration_s)))
            }
            DeltaVKind::Avoidance {
                manoeuvres_per_year,
                per_manoeuvre_m_s,
                duration_s,
            } => {
                let per = DeltaV::from_metres_per_second(per_manoeuvre_m_s).unwrap();
                let rate = avoidance_allowance(manoeuvres_per_year, per).unwrap();
                (rate.over(duration_s).unwrap(), Some((rate, duration_s)))
            }
            DeltaVKind::Deorbit {
                semi_major_axis_km,
                perigee_radius_km,
            } => (
                deorbit(km(semi_major_axis_km), km(perigee_radius_km), mu).unwrap(),
                None,
            ),
            DeltaVKind::Edelbaum {
                from_radius_km,
                to_radius_km,
                delta_inclination_deg,
            } => {
                let (v0, v1) = (
                    (mu / km(from_radius_km)).sqrt(),
                    (mu / km(to_radius_km)).sqrt(),
                );
                let DeltaVDetail::Edelbaum {
                    from_speed_m_s,
                    to_speed_m_s,
                } = mine.detail
                else {
                    panic!("{mine:?}");
                };
                assert!(exact(from_speed_m_s, v0) && exact(to_speed_m_s, v1));
                let dv =
                    spacelab_astro::lowthrust::edelbaum_delta_v(v0, v1, rad(delta_inclination_deg))
                        .unwrap();
                (DeltaV::from_metres_per_second(dv).unwrap(), None)
            }
            DeltaVKind::Impulse { delta_v_m_s } => {
                (DeltaV::from_metres_per_second(delta_v_m_s).unwrap(), None)
            }
            _ => unreachable!(),
        };
        assert!(
            exact(mine.delta_v_m_s, dv.metres_per_second()),
            "{}: {:?} {dv:?}",
            item.name,
            mine.delta_v_m_s
        );
        match detail {
            Some((rate, seconds)) => {
                let DeltaVDetail::Rate { rate_m_s2 } = mine.detail else {
                    panic!("{mine:?}");
                };
                assert!(exact(rate_m_s2, rate.metres_per_second_per_second()));
                budget.add_rate(rate, seconds, item.margin).unwrap();
            }
            None => budget.add(dv, item.margin).unwrap(),
        }
        kinds.push(item.kind.keyword());
    }
    kinds.sort_unstable();
    kinds.dedup();
    assert_eq!(kinds.len(), 11);
    assert!(exact(got.total_m_s, budget.total().metres_per_second()));
    let c = DeltaV::from_metres_per_second(capacity(&s).unwrap()).unwrap();
    assert_eq!(got.fits, Some(budget.fits(c)));
    // The total errs high: at or above the sum of the items with their margins rounded to nearest.
    let nearest: f64 = got
        .items
        .iter()
        .map(|i| (1.0 + i.margin.value) * i.delta_v_m_s.value)
        .sum();
    assert!(got.total_m_s.value >= nearest * (1.0 - 1e-15));
}

/// A plane spread's detail is the library's drift orbit and time.
fn same_spread(detail: DeltaVDetail, p: &delta_v::PlaneSpread) {
    let DeltaVDetail::PlaneSpread {
        drift_semi_major_axis_m,
        drift_time_s,
    } = detail
    else {
        panic!("{detail:?}");
    };
    assert!(same(drift_semi_major_axis_m.value, p.drift_axis));
    assert!(same(drift_time_s.value, p.time));
    assert_eq!(drift_time_s.kind, Kind::Exact);
}

/// The verdict is the library's `fits`: a capacity below the total does not fit, one at the total
/// fits, and a budget with no capacity gives no verdict and no `FITS` line.
#[test]
fn the_delta_v_verdict_is_the_budget_s_fits() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let total = delta_v_budget_of(&run(&s).unwrap()).total_m_s.value;
    for (capacity_m_s, fits, line) in [
        (Some(total.next_down()), Some(false), Some("\nFITS = NO\n")),
        (Some(total), Some(true), Some("\nFITS = YES\n")),
        (None, None, None),
    ] {
        s.outputs[4].request = Request::DeltaVBudget { capacity_m_s };
        let study = run(&s).unwrap();
        assert_eq!(delta_v_budget_of(&study).fits, fits);
        let text = write_results(&study);
        match line {
            Some(l) => assert!(text.contains(l), "{l}"),
            None => assert!(!text.contains("\nFITS = "), "{capacity_m_s:?}"),
        }
    }
}

/// The Δv output's refusal when the item at `index` is `kind`, which the file admits; the results
/// text names it as `DOMAIN` with the index and the quantity.
fn delta_v_refusal(s: &Scenario, index: usize, kind: Option<DeltaVKind>, margin: f64) -> Refusal {
    let mut s = s.clone();
    if let Some(kind) = kind {
        s.delta_v_items[index].kind = kind;
    }
    s.delta_v_items[index].margin = margin;
    assert!(s.validate().is_ok());
    let study = run(&s).unwrap();
    let Status::Refused { refusal, .. } = study.outputs[4].status else {
        panic!("{:?}", study.outputs[4].status);
    };
    let Refusal::Domain { index: i, quantity } = refusal else {
        panic!("{refusal:?}");
    };
    assert!(write_results(&study).contains(&format!(
        "\nREASON = DOMAIN\nINDEX = {i}\nQUANTITY = {quantity}\n"
    )));
    refusal
}

/// Every refusal of an item the file admits is the library's, with the item's index: plane
/// spreading under two-body motion, whose `J2` is 0 (`NO_PRECESSION`); a perigee above the orbit
/// (`PERIGEE`); a floor above `a₀` (`FLOOR`); a drift orbit under the floor (`BELOW_FLOOR`); a plane
/// change past Edelbaum's 2 rad (`PLANE_CHANGE`); a margin whose product overflows the total
/// (`VALUE`).
#[test]
fn a_delta_v_item_the_library_refuses_is_a_domain_refusal_with_its_index() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let [_, two_body] = scenarios();
    let domain = |index, quantity| Refusal::Domain { index, quantity };
    assert_eq!(
        delta_v_refusal(&two_body, 3, None, 0.1),
        domain(3, "NO_PRECESSION")
    );
    let cases = [
        (
            8,
            DeltaVKind::Deorbit {
                semi_major_axis_km: 6928.137,
                perigee_radius_km: 6928.138,
            },
            "PERIGEE",
        ),
        (
            5,
            DeltaVKind::Phasing {
                semi_major_axis_km: 6928.137,
                phase_deg: 90.0,
                revolutions: 10,
                floor_radius_km: 7000.0,
            },
            "FLOOR",
        ),
        (
            4,
            DeltaVKind::PlaneSpreadByDriftOrbit {
                semi_major_axis_km: 6928.137,
                inclination_deg: 97.6,
                delta_raan_deg: 30.0,
                drift_semi_major_axis_km: 6500.0,
                floor_radius_km: 6578.137,
            },
            "BELOW_FLOOR",
        ),
        (
            9,
            DeltaVKind::Edelbaum {
                from_radius_km: 6878.137,
                to_radius_km: 7078.137,
                delta_inclination_deg: 120.0,
            },
            "PLANE_CHANGE",
        ),
    ];
    for (index, kind, quantity) in cases {
        assert_eq!(
            delta_v_refusal(&s, index, Some(kind), 0.0),
            domain(index, quantity)
        );
    }
    assert_eq!(delta_v_refusal(&s, 10, None, f64::MAX), domain(10, "VALUE"));
}

// ── S2 ──────────────────────────────────────────────────────────────────────────────────────────

/// The pinned scenario gives the same results, HTML and LaTeX bytes on every run, through a write
/// and a re-read of the scenario too, and they are the pinned files'.
#[test]
fn the_feasibility_scenario_gives_the_same_bytes() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    assert_eq!(write_scenario(&s), FEASIBILITY_RUN);
    let study = run(&s).unwrap();
    let again = run(&parse_scenario(&write_scenario(&s)).unwrap()).unwrap();
    let (results, html, tex) = (
        write_results(&study),
        to_html(&s, &study).unwrap(),
        to_tex(&s, &study).unwrap(),
    );
    assert_eq!(results, write_results(&again));
    assert_eq!(html, to_html(&s, &again).unwrap());
    assert_eq!(tex, to_tex(&s, &again).unwrap());
    assert_pinned(&results, FEASIBILITY_RESULTS, "feasibility_run.results");
    assert_pinned(&html, FEASIBILITY_HTML, "feasibility_run.html");
    assert_pinned(&tex, FEASIBILITY_TEX, "feasibility_run.tex");
}

/// `ENCLOSURE` promises ends outward-rounded under H-libm unless the output's assumptions say they
/// are rounded to nearest. Each output of the pinned run that writes an enclosure says how its ends
/// are rounded, in the sentence named here; the k-fold areas, outward-rounded (Ф28.V), need none.
#[test]
fn every_enclosure_says_how_its_ends_are_rounded() {
    const ROUNDING: &[(&str, Option<&str>)] = &[
        ("KFOLD_COVERAGE", None),
        (
            "MINIMUM_SEPARATION",
            Some("their ends are rounded to nearest"),
        ),
        ("ECLIPSE", Some("ends are rounded to nearest, not outward")),
        (
            "POWER_BUDGET",
            Some("ends are rounded to nearest, not outward"),
        ),
        (
            "THERMAL_BALANCE",
            Some("ends are rounded to nearest, not outward"),
        ),
        (
            "LIFETIME",
            Some("ends rounded to nearest under H-libm, not outward"),
        ),
        (
            "COLLISION_RISK",
            Some("MISS_DISTANCE outward, but MANOEUVRE_RATE's lower end is not rounded downward"),
        ),
    ];
    let text = write_results(&run(&parse_scenario(FEASIBILITY_RUN).unwrap()).unwrap());
    let mut checked = Vec::new();
    for block in text.split("OUTPUT_START\n").skip(1) {
        let output = block
            .lines()
            .find_map(|l| l.strip_prefix("TYPE = "))
            .unwrap();
        if !block.lines().any(|l| l.contains(" ENCLOSURE ")) {
            continue;
        }
        let Some((_, sentence)) = ROUNDING.iter().find(|(o, _)| *o == output) else {
            panic!("{output} writes an enclosure and says nothing of how its ends are rounded");
        };
        if let Some(sentence) = sentence {
            assert!(
                block
                    .lines()
                    .any(|l| l.starts_with("ASSUMPTION = ") && l.contains(sentence)),
                "{output}: no assumption says {sentence:?}"
            );
        }
        checked.push(output);
    }
    assert_eq!(
        checked,
        [
            "ECLIPSE",
            "POWER_BUDGET",
            "THERMAL_BALANCE",
            "COLLISION_RISK",
            "LIFETIME"
        ]
    );
}

/// Every number line of the pinned results carries exactly one kind, every season and full-sun edge
/// inside the study and every member lifetime is SAMPLED and an edge at the study's start or end
/// EXACT; every cited limitation is an anchor of `docs/limitations.md` and every gate a file.
#[test]
fn every_feasibility_number_carries_its_kind_and_every_citation_exists() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/limitations.md")).unwrap();
    let span = parse_scenario(FEASIBILITY_RUN).unwrap().duration_s;
    let (mut numeric, mut cited, mut inside) = (0, 0, false);
    for line in FEASIBILITY_RESULTS.lines() {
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
            "TYPE" | "EVIDENCE" | "ASSUMPTION" | "STATUS" | "SATELLITE" | "ITEM" | "FITS"
            | "TIMING" | "VERDICT" | "RULE" => {
                continue;
            }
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
        if key.ends_with("_START") || key.ends_with("_END") || key == "LIFETIME" {
            let at = tokens[0].parse::<f64>().unwrap();
            let cut = key != "LIFETIME" && (at == 0.0 || at == span);
            assert_eq!(*kinds[0], if cut { "EXACT" } else { "SAMPLED" }, "{line}");
        }
    }
    // 3 × (1 + 2 × 31) lines of β: a count, then each sample's time and β; 3 × 9 eclipse values,
    // 6 interval counts and 8 interval edges; 3 × 24 power lines: the period, β and the Sun's
    // distance at the epoch, seven figures, the sample count, the β-net and distance-net radii and
    // the study's margin floor, the worst sample's time, β and Sun's distance and its seven
    // figures; 3 × 13 thermal lines: the period,
    // then per case five figures and the iterations; 11 × 2 Δv lines, each item's Δv and margin,
    // 14 details (a Hohmann transfer's 3, two drifts' 2 each, a phasing's 3, two rates, Edelbaum's
    // 2 speeds) and the total; 10 optical figures every satellite shares and 3 × 8 of each
    // satellite's; the slant-range resolution and 3 × 10 SAR figures, the clear satellite's
    // pulses in flight and PRF band and the others' pulses back; the collision exposure's 5 shared
    // figures (the exposure, the probability, the miss distance, the catalogue's size) and 3 × 7
    // of each satellite's; the lifetime screening's member count, 3 start offsets, 3 lifetimes, the
    // survivors and the unresolved members, and 5 × 2 per rule, its percentile and its window. The
    // beta angle, the eclipse, the thermal balance, the Δv budget, the two designs, the collision
    // exposure and the lifetime screening cite one limitation each, the power budget two.
    assert_eq!((numeric, cited), (341 + 37 + 34 + 36 + 4 + 21 + 19, 10));
}

// ── Sensor design ───────────────────────────────────────────────────────────────────────────────

/// The pinned scenario's optical design request, its sixth output.
fn optical_request(s: &Scenario) -> OpticalDesign {
    let Request::OpticalDesign(d) = s.outputs[5].request else {
        panic!("the sixth output is the optical design");
    };
    d
}

/// The pinned scenario's SAR design request, its seventh output.
fn sar_request(s: &Scenario) -> SarDesign {
    let Request::SarDesign(d) = s.outputs[6].request else {
        panic!("the seventh output is the SAR design");
    };
    d
}

fn optical_of(study: &Study) -> &OpticalDesignResult {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::OpticalDesign(d),
                ..
            } => Some(d.as_ref()),
            _ => None,
        })
        .expect("a computed optical design")
}

fn sar_of(study: &Study) -> &SarDesignResult {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::SarDesign(d),
                ..
            } => Some(d),
            _ => None,
        })
        .expect("a computed SAR design")
}

/// `v` is an exact figure equal to `x` to the bit.
fn exact_is(v: Value, x: f64) -> bool {
    v.kind == Kind::Exact && same(v.value, x)
}

/// Degrees to radians, as the file's angles are read.
fn rad(deg: f64) -> f64 {
    Angle::from_degrees(deg).radians()
}

/// Every optical figure is the library's at inputs rebuilt by hand, to the bit: the pixel's
/// angular size the pitch over the focal length, each unit to SI by one division or product, each
/// satellite's altitude `a − R`; the system MTF is also the product of its four parts.
#[test]
fn every_optical_figure_is_the_library_s_bit_for_bit() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&s).unwrap();
    let got = optical_of(&study);
    let d = optical_request(&s);
    let ifov = (d.pixel_pitch_um / 1e6) / (d.focal_length_mm / 1e3);
    let wavelength = d.wavelength_nm / 1e9;
    let cutoff = diffraction_cutoff(wavelength, d.f_number).unwrap();
    let f = d.frequency_per_mm * 1e3;
    let chain = MtfChain {
        cutoff,
        detector_width: d.detector_width_um / 1e6,
        smear_length: d.smear_length_um / 1e6,
        jitter_sigma: d.jitter_sigma_um / 1e6,
    };
    let parts = [
        diffraction_mtf(f, cutoff).unwrap(),
        box_mtf(f, chain.detector_width).unwrap(),
        box_mtf(f, chain.smear_length).unwrap(),
        jitter_mtf(f, chain.jitter_sigma).unwrap(),
    ];
    let snr = imaging_snr(
        &Radiometry {
            radiance: d.radiance_w_m2_sr,
            wavelength,
            f_number: d.f_number,
            pixel_pitch: d.pixel_pitch_um / 1e6,
            transmission: d.transmission,
            quantum_efficiency: d.quantum_efficiency,
            integration_time: d.integration_time_s,
        },
        &DetectorNoise {
            dark_current: d.dark_current_per_s,
            read_noise: d.read_noise,
        },
    )
    .unwrap();
    assert!(exact_is(got.ifov_rad, ifov));
    assert!(exact_is(got.cutoff_per_m, cutoff));
    for (v, x) in [
        got.mtf_diffraction,
        got.mtf_detector,
        got.mtf_smear,
        got.mtf_jitter,
    ]
    .into_iter()
    .zip(parts)
    {
        assert!(exact_is(v, x));
    }
    assert!(exact_is(got.mtf, chain.mtf(f).unwrap()));
    assert!(same(
        got.mtf.value,
        parts[0] * parts[1] * parts[2] * parts[3]
    ));
    assert!(got.mtf.value > 0.0 && got.mtf.value < 1.0);
    assert!(exact_is(got.signal_electrons, snr.signal));
    assert!(exact_is(got.noise_electrons, snr.noise));
    assert!(exact_is(got.snr, snr.snr));
    let orbits = circular_orbits(&s);
    assert_eq!(got.satellites.len(), orbits.len());
    for ((name, orbit), x) in orbits.iter().zip(&got.satellites) {
        assert_eq!(&x.satellite, name);
        let h = orbit.radius - BODY;
        let pixel = ground_sample_distance(BODY, h, rad(d.look_angle_deg), ifov).unwrap();
        let edges = swath(
            BODY,
            h,
            rad(d.look_angle_deg),
            rad(d.half_field_of_view_deg),
        )
        .unwrap();
        assert!(exact_is(x.altitude_m, h));
        assert!(exact_is(x.gsd_cross_track_m, pixel.cross_track));
        assert!(exact_is(x.gsd_along_track_m, pixel.along_track));
        assert!(exact_is(x.slant_range_m, pixel.slant_range));
        assert!(exact_is(x.incidence_rad, pixel.incidence));
        assert!(exact_is(x.swath_lower_edge_m, edges.lower_edge));
        assert!(exact_is(x.swath_upper_edge_m, edges.upper_edge));
        assert!(exact_is(x.swath_width_m, edges.width));
    }
}

/// The library's SAR figures of satellite `a` metres from the centre under `GM = mu`, rebuilt by
/// hand: the platform speed `√(µ/a)` and the beam `λ/L_a`.
fn sar_expected(d: &SarDesign, mu: f64, a: f64) -> (f64, [f64; 5], Snr, PulseTiming) {
    let h = a - BODY;
    let speed = (mu / a).sqrt();
    let look = rad(d.look_angle_deg);
    let radar = SarRadar {
        average_power: d.average_power_w,
        antenna_gain: d.antenna_gain,
        wavelength: d.wavelength_m,
        bandwidth: d.bandwidth_hz,
        system_temperature: d.system_temperature_k,
        losses: d.losses,
        platform_speed: speed,
    };
    let noise = nesz(&radar, BODY, h, look).unwrap();
    let figures = [
        speed,
        ground_range_resolution(BODY, h, look, d.bandwidth_hz).unwrap(),
        azimuth_resolution(BODY, h, look, d.wavelength_m, d.antenna_length_m).unwrap(),
        doppler_bandwidth(speed, d.wavelength_m, d.wavelength_m / d.antenna_length_m).unwrap(),
        noise,
    ];
    let pulses = PulseTiming::new(
        BODY,
        h,
        rad(d.near_look_angle_deg),
        rad(d.far_look_angle_deg),
        d.pulse_length_s,
        d.nadir_length_s,
    )
    .unwrap();
    (
        h,
        figures,
        distributed_target_snr(d.sigma0, noise).unwrap(),
        pulses,
    )
}

/// `got` is the library's timing at `prf`, with the echo band of the pulses in flight when clear.
fn same_timing(got: SarTiming, pulses: &PulseTiming, prf: f64) -> bool {
    match (got, pulses.timing(prf).unwrap()) {
        (
            SarTiming::Clear {
                pulses_in_flight,
                prf_band_hz,
            },
            Timing::Clear {
                pulses_in_flight: k,
            },
        ) => {
            let band = pulses.echo_band(k);
            pulses_in_flight == k
                && match (prf_band_hz, band) {
                    (Some((low, high)), Some((lo, hi))) => exact_is(low, lo) && exact_is(high, hi),
                    (None, None) => true,
                    _ => false,
                }
        }
        (SarTiming::TransmitInWindow, Timing::TransmitInWindow) => true,
        (SarTiming::NadirInWindow { pulses_back }, Timing::NadirInWindow { pulses_back: j }) => {
            pulses_back == j
        }
        _ => false,
    }
}

/// Every SAR figure is the library's at inputs rebuilt by hand, to the bit, the pulse timing
/// included.
#[test]
fn every_sar_figure_is_the_library_s_bit_for_bit() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&s).unwrap();
    let got = sar_of(&study);
    let d = sar_request(&s);
    let mu = s.force_model.gm_km3_s2() * 1e9;
    assert!(exact_is(
        got.slant_range_resolution_m,
        slant_range_resolution(d.bandwidth_hz).unwrap()
    ));
    let orbits = circular_orbits(&s);
    assert_eq!(got.satellites.len(), orbits.len());
    for ((name, orbit), x) in orbits.iter().zip(&got.satellites) {
        assert_eq!(&x.satellite, name);
        let (h, figures, snr, pulses) = sar_expected(&d, mu, orbit.radius);
        assert!(exact_is(x.altitude_m, h));
        for (v, y) in [
            x.platform_speed_m_s,
            x.ground_range_resolution_m,
            x.azimuth_resolution_m,
            x.doppler_bandwidth_hz,
            x.nesz,
        ]
        .into_iter()
        .zip(figures)
        {
            assert!(exact_is(v, y), "{name}");
        }
        let Snr::Finite(snr) = snr else {
            panic!("{snr:?}");
        };
        assert!(exact_is(x.target_snr.unwrap(), snr));
        let (onset, close, nadir) = pulses.times();
        assert!(exact_is(x.echo_onset_s, onset));
        assert!(exact_is(x.reception_close_s, close));
        assert!(exact_is(x.nadir_onset_s, nadir));
        assert!(same_timing(x.timing, &pulses, d.prf_hz));
    }
    // At the pinned PRF the higher orbit's echo is clear and the lower orbits' meet the nadir echo
    // of the pulse before.
    assert!(matches!(
        got.satellites[0].timing,
        SarTiming::Clear {
            prf_band_hz: Some(_),
            ..
        }
    ));
    assert_eq!(
        got.satellites[1].timing,
        SarTiming::NadirInWindow { pulses_back: 1 }
    );
}

/// The timing is the library's at every PRF of a sweep, which meets all three of its verdicts:
/// a clear echo, a pulse inside the window, and an earlier pulse's nadir echo inside it.
#[test]
fn the_sar_timing_is_the_library_s_at_every_prf() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs = vec![s.outputs[6].clone()];
    let mu = s.force_model.gm_km3_s2() * 1e9;
    let orbits = circular_orbits(&s);
    let mut seen = [false; 3];
    for step in 0..=300 {
        let prf = 500.0 + 25.0 * f64::from(step);
        let Request::SarDesign(d) = &mut s.outputs[0].request else {
            unreachable!()
        };
        d.prf_hz = prf;
        let d = *d;
        let study = run(&s).unwrap();
        for ((_, orbit), x) in orbits.iter().zip(&sar_of(&study).satellites) {
            let (.., pulses) = sar_expected(&d, mu, orbit.radius);
            assert!(same_timing(x.timing, &pulses, prf), "{prf}");
            let k = match x.timing {
                SarTiming::Clear { .. } => 0,
                SarTiming::TransmitInWindow => 1,
                _ => 2,
            };
            seen[k] = true;
        }
    }
    assert_eq!(seen, [true; 3]);
}

/// A SAR with no noise gives an unbounded target SNR, written as a word and not a number.
#[test]
fn a_noise_free_sar_target_is_unbounded() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs = vec![s.outputs[6].clone()];
    let Request::SarDesign(d) = &mut s.outputs[0].request else {
        unreachable!()
    };
    d.system_temperature_k = 0.0;
    let study = run(&s).unwrap();
    for x in &sar_of(&study).satellites {
        assert!(exact_is(x.nesz, 0.0));
        assert_eq!(x.target_snr, None);
    }
    let text = write_results(&study);
    assert_eq!(text.matches("\nTARGET_SNR = NOISE_FREE\n").count(), 3);
    to_html(&s, &study).unwrap();
    to_tex(&s, &study).unwrap();
}

/// The refusal of the pinned scenario's output `k` after `change` alters its request.
fn design_refusal(k: usize, change: impl Fn(&mut Request)) -> Refusal {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs = vec![s.outputs[k].clone()];
    change(&mut s.outputs[0].request);
    s.validate().unwrap();
    refusals(&s)[0]
}

/// A detector MTF whose `πwf` is past the largest double is below `2⁻¹⁰²⁴`: the library answers
/// 0, and the run writes it.
#[test]
fn a_detector_mtf_past_the_largest_double_is_zero() {
    let mut far = parse_scenario(FEASIBILITY_RUN).unwrap();
    far.outputs = vec![far.outputs[5].clone()];
    let Request::OpticalDesign(d) = &mut far.outputs[0].request else {
        unreachable!()
    };
    d.detector_width_um = 1e300;
    d.frequency_per_mm = 1e300;
    assert_eq!(optical_of(&run(&far).unwrap()).mtf_detector.value, 0.0);
}

/// What the design library refuses refuses the output: an input outside its domain is `DOMAIN`
/// with the library's own name for it, at the satellite's index (0 for a figure every satellite
/// shares); a look past the limb `BEYOND_LIMB` with the library's two angles; no signal and no
/// noise `NO_SIGNAL`; a figure past the largest double `DOMAIN` with the library's name for it.
#[test]
fn a_design_input_the_library_refuses_is_a_typed_refusal() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let h = circular_orbits(&s)[0].1.radius - BODY;
    let optical = |change: fn(&mut OpticalDesign)| {
        design_refusal(5, |r| {
            let Request::OpticalDesign(d) = r else {
                unreachable!()
            };
            change(d);
        })
    };
    let sar = |change: fn(&mut SarDesign)| {
        design_refusal(6, |r| {
            let Request::SarDesign(d) = r else {
                unreachable!()
            };
            change(d);
        })
    };
    let domain = |index, quantity| Refusal::Domain { index, quantity };
    // A swath edge at 40° + 60° off nadir.
    assert_eq!(
        optical(|d| {
            d.look_angle_deg = 40.0;
            d.half_field_of_view_deg = 60.0;
        }),
        domain(0, "look_angle")
    );
    let d = optical_request(&s);
    let ifov = (d.pixel_pitch_um / 1e6) / (d.focal_length_mm / 1e3);
    let Err(DesignError::BeyondLimb { look_angle, limb }) =
        ground_sample_distance(BODY, h, rad(70.0), ifov)
    else {
        panic!("70° from the pinned orbit is past the limb");
    };
    let beyond = Refusal::BeyondLimb {
        satellite: 0,
        look_angle_rad: look_angle,
        limb_rad: limb,
    };
    assert_eq!(optical(|d| d.look_angle_deg = 70.0), beyond);
    assert_eq!(
        optical(|d| {
            d.radiance_w_m2_sr = 0.0;
            d.dark_current_per_s = 0.0;
            d.read_noise = 0.0;
        }),
        Refusal::NoSignal
    );
    assert_eq!(
        optical(|d| d.radiance_w_m2_sr = 1e306),
        domain(0, "signal_electrons")
    );
    assert_eq!(
        optical(|d| d.focal_length_mm = 1e-306),
        domain(0, "along_track")
    );
    assert_eq!(
        optical(|d| d.pixel_pitch_um = 1e-320),
        domain(0, "pixel_pitch")
    );
    assert_eq!(
        optical(|d| d.f_number = 1e-320),
        domain(0, "diffraction_cutoff")
    );
    assert_eq!(
        sar(|d| d.near_look_angle_deg = d.far_look_angle_deg),
        domain(0, "near_look")
    );
    assert_eq!(
        sar(|d| d.antenna_length_m = d.wavelength_m / 4.0),
        domain(0, "wavelength / antenna_length")
    );
    assert_eq!(sar(|d| d.look_angle_deg = 70.0), beyond);
    assert_eq!(
        sar(|d| {
            d.system_temperature_k = 0.0;
            d.sigma0 = 0.0;
        }),
        Refusal::NoSignal
    );
    let mut low = s.clone();
    low.orbits[0].semi_major_axis_km = 6000.0;
    low.outputs
        .retain(|o| matches!(o.request, Request::OpticalDesign(_) | Request::SarDesign(_)));
    assert_eq!(refusals(&low), [domain(0, "altitude"); 2]);
    let mut refused = parse_scenario(FEASIBILITY_RUN).unwrap();
    refused.outputs = vec![refused.outputs[5].clone()];
    let Request::OpticalDesign(d) = &mut refused.outputs[0].request else {
        unreachable!()
    };
    d.look_angle_deg = 70.0;
    let text = write_results(&run(&refused).unwrap());
    assert!(text.contains(&format!(
        "\nREASON = BEYOND_LIMB\nSATELLITE_INDEX = 0\nLOOK_ANGLE = {} EXACT [rad]\nLIMB = {} EXACT [rad]\n",
        format_real(look_angle),
        format_real(limb)
    )));
}

// ── Collision exposure ──────────────────────────────────────────────────────────────────────────

/// The pinned scenario's collision request, its eighth output.
fn collision_request(s: &Scenario) -> CollisionRisk {
    let Request::CollisionRisk(c) = &s.outputs[7].request else {
        panic!("the eighth output is the collision exposure");
    };
    c.clone()
}

fn collision_of(study: &Study) -> &CollisionRiskResult {
    study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: Payload::CollisionRisk(c),
                ..
            } => Some(c),
            _ => None,
        })
        .expect("a computed collision exposure")
}

/// The catalogue's apsides rebuilt by hand: each set's eccentricity as `from_tle` reads it, and
/// `a = ∛(GM/n²)` from the Kozai mean motion in columns 53 to 63 of its second line, revolutions
/// per day.
fn catalogue_apsides(mu: f64) -> Vec<Apsides> {
    let text = core::str::from_utf8(CATALOGUE).unwrap();
    let sets: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("1 ") || l.starts_with("2 "))
        .collect();
    sets.chunks(2)
        .map(|pair| {
            let e = spacelab::sgp4::Satellite::from_tle(pair[0], pair[1])
                .unwrap()
                .eccentricity();
            let n = pair[1][52..63].trim().parse::<f64>().unwrap() * TAU / 86_400.0;
            let a = libm::cbrt(mu / (n * n));
            Apsides {
                perigee: a * (1.0 - e),
                apogee: a * (1.0 + e),
            }
        })
        .collect()
}

/// `v` is an enclosure `[lower, upper]` whose value is its upper end, each to the bit.
fn upper_end_is(v: Value, lower: f64, upper: f64) -> bool {
    matches!(v.kind, Kind::Enclosure { lower: l, upper: u } if same(l, lower) && same(u, upper))
        && same(v.value, upper)
}

/// Every collision figure is the library's at inputs rebuilt by hand, to the bit: the flux table's
/// exposure and probability, the miss distances of `pc_threshold_radii`, and per satellite the
/// shell's density from the catalogue's apsides, the isotropic speed and the encounter rates at
/// `πR²`, `π·inner²` and `π·outer²`. S1: each shell holds the sum of each set's
/// `radial_time_fraction` in it, a second route through Kepler's equation.
#[test]
fn every_collision_figure_is_the_library_s_bit_for_bit() {
    use core::f64::consts::PI;
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let study = run(&s).unwrap();
    let got = collision_of(&study);
    let c = collision_request(&s);
    let mu = s.force_model.gm_km3_s2() * 1e9;
    let segments: Vec<FluxSegment> = c
        .fluxes_per_m2_s
        .iter()
        .map(|&flux| FluxSegment {
            flux,
            duration: c.segment_duration_s,
        })
        .collect();
    let p = cumulative_collision_probability(&segments, c.cross_section_m2).unwrap();
    assert!(exact_is(
        got.expected_impacts,
        expected_impacts(&segments, c.cross_section_m2).unwrap()
    ));
    assert!(exact_is(got.probability, p));
    assert!(got.below_limit && p < c.probability_limit);
    let radii =
        pc_threshold_radii(c.hard_body_radius_m, c.position_sigma_m, c.pc_threshold).unwrap();
    assert!(0.0 < radii.inner && radii.inner < radii.outer);
    assert!(upper_end_is(got.miss_distance_m, radii.inner, radii.outer));
    let orbits = catalogue_apsides(mu);
    assert_eq!((got.catalogue_objects, orbits.len()), (7, 7));
    let w = c.shell_half_width_km * 1000.0;
    let r_hb = c.hard_body_radius_m;
    let orbits_of = circular_orbits(&s);
    assert_eq!(got.satellites.len(), orbits_of.len());
    for ((name, orbit), x) in orbits_of.iter().zip(&got.satellites) {
        assert_eq!(&x.satellite, name);
        let (inner, outer) = (orbit.radius - w, orbit.radius + w);
        let mut density = [0.0];
        let held = spatial_density(&orbits, &[inner, outer], &mut density).unwrap();
        let speed = isotropic_mean_relative_speed(orbit.radius, mu).unwrap();
        let rate = |area| encounter_rate(density[0], area, speed).unwrap();
        assert!(exact_is(x.shell_inner_m, inner) && exact_is(x.shell_outer_m, outer));
        assert!(exact_is(x.objects_in_shell, held));
        assert!(exact_is(x.spatial_density_per_m3, density[0]));
        assert!(exact_is(x.relative_speed_m_s, speed));
        assert!(exact_is(x.collision_rate_per_s, rate(PI * r_hb * r_hb)));
        assert!(upper_end_is(
            x.manoeuvre_rate_per_s,
            rate(PI * radii.inner * radii.inner),
            rate(PI * radii.outer * radii.outer)
        ));
        let fractions = orbits
            .iter()
            .map(|&o| radial_time_fraction(o, inner, outer).unwrap())
            .fold(0.0, |sum, f| sum + f);
        assert!(same(held, fractions), "{name}: {held} {fractions}");
        // One or two sets sit wholly in each shell and the eccentric ones cross it for part of
        // their period, so the shell holds a fraction of an object beyond a whole number.
        assert!(
            held > 1.0 && held < 4.0 && held.fract() != 0.0,
            "{name}: {held}"
        );
    }
}

/// The verdict is the probability against the limit: `NOT_BELOW` at the probability itself and
/// `BELOW` at the next double up.
#[test]
fn the_collision_verdict_is_the_probability_against_the_limit() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs = vec![s.outputs[7].clone()];
    let p = collision_of(&run(&s).unwrap()).probability.value;
    for (limit, below, line) in [
        (p, false, "\nVERDICT = NOT_BELOW\n"),
        (p.next_up(), true, "\nVERDICT = BELOW\n"),
    ] {
        let Request::CollisionRisk(c) = &mut s.outputs[0].request else {
            unreachable!()
        };
        c.probability_limit = limit;
        let study = run(&s).unwrap();
        assert_eq!(collision_of(&study).below_limit, below);
        assert!(write_results(&study).contains(line), "{limit}");
    }
}

/// What the exposure library refuses refuses the output with its name: a shell wider than the
/// orbit's radius (`EDGES`), a hard body too small against the error (`ENCOUNTER`), a threshold so
/// small its ratio overflows (`THRESHOLD`), a hard body whose area overflows (`CROSS_SECTION`); an
/// exposure that overflows is not written but refused by its name.
#[test]
fn a_collision_input_the_library_refuses_is_a_typed_refusal() {
    let collision = |change: fn(&mut CollisionRisk)| {
        design_refusal(7, |r| {
            let Request::CollisionRisk(c) = r else {
                unreachable!()
            };
            change(c);
        })
    };
    let domain = |index, quantity| Refusal::Domain { index, quantity };
    assert_eq!(
        collision(|c| c.shell_half_width_km = 8000.0),
        domain(0, "EDGES")
    );
    assert_eq!(
        collision(|c| {
            c.hard_body_radius_m = 1e-200;
            c.position_sigma_m = 1e200;
        }),
        domain(0, "ENCOUNTER")
    );
    assert_eq!(
        collision(|c| {
            c.hard_body_radius_m = 1e3;
            c.position_sigma_m = 1e-3;
            c.pc_threshold = 1e-300;
        }),
        domain(0, "THRESHOLD")
    );
    assert_eq!(
        collision(|c| {
            c.hard_body_radius_m = 1e200;
            c.position_sigma_m = 1e200;
            c.pc_threshold = 0.1;
        }),
        domain(0, "CROSS_SECTION")
    );
    assert_eq!(
        collision(|c| c.fluxes_per_m2_s = vec![1e305; 3]),
        domain(0, "EXPECTED_IMPACTS")
    );
}

/// The catalogue is a data file of the run: missing, not text, empty or malformed, it is an input
/// error naming its line; read, it is one record entry with its digest and the days of its earliest
/// and latest set, and the record's check names it. Names, blank lines and line ends do not move a
/// number.
#[test]
fn a_catalogue_that_does_not_read_is_an_input_error_at_its_line() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs = vec![s.outputs[7].clone()];
    let with = |bytes: Option<&[u8]>| {
        let data = DataFiles {
            space_weather: None,
            catalogue: bytes,
        };
        run_with_data(&s, &Inputs::default(), &data)
    };
    let error = |bytes: &[u8]| with(Some(bytes)).unwrap_err();
    let unreadable = |line| {
        RunError::Input(InputError::Unreadable {
            role: "CATALOGUE",
            line,
        })
    };
    assert_eq!(
        with(None).unwrap_err(),
        RunError::Input(InputError::Missing("CATALOGUE"))
    );
    assert_eq!(
        error(&[0xff, 0xfe]),
        RunError::Input(InputError::NotText("CATALOGUE"))
    );
    assert_eq!(error(b""), unreadable(None));
    assert_eq!(error(b"\n  \n"), unreadable(None));
    let text = core::str::from_utf8(CATALOGUE).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 19);
    let edited = |k: usize, line: &str| {
        let mut l = lines.clone();
        l[k] = line;
        l.join("\n")
    };
    // The second set's first line with its checksum digit changed: line 4.
    let wrong = format!(
        "{}{}",
        &lines[3][..68],
        (lines[3].as_bytes()[68] - b'0' + 1) % 10
    );
    assert_eq!(error(edited(3, &wrong).as_bytes()), unreadable(Some(4)));
    // A letter for a zero of the eccentricity: the checksum still holds, the field does not read.
    let letter = lines[4].replacen(" 0012000 ", " 0x12000 ", 1);
    assert_ne!(letter, lines[4]);
    assert_eq!(error(edited(4, &letter).as_bytes()), unreadable(Some(4)));
    // The last set's second line missing: its first line, line 18.
    assert_eq!(
        error(lines[..18].join("\n").as_bytes()),
        unreadable(Some(18))
    );
    // A name with no set after it, a second line where a set opens, a name after a name.
    assert_eq!(
        error(format!("{text}LONELY\n").as_bytes()),
        unreadable(Some(20))
    );
    assert_eq!(
        error(format!("{}\n{text}", lines[2]).as_bytes()),
        unreadable(Some(1))
    );
    assert_eq!(
        error(format!("EXTRA\n{text}").as_bytes()),
        unreadable(Some(2))
    );

    let study = with(Some(CATALOGUE)).unwrap();
    let entry = InputRecord {
        role: "CATALOGUE",
        format: "TLE",
        sha256: sha256(CATALOGUE),
        first_day: (2026, 3, 16),
        last_day: (2026, 3, 19),
        last_observed_day: Some((2026, 3, 19)),
    };
    assert_eq!(study.record.inputs, [entry]);
    let data = DataFiles {
        space_weather: None,
        catalogue: Some(CATALOGUE),
    };
    assert_eq!(
        study.record.check_data(&s, &Inputs::default(), &data),
        Ok(())
    );
    assert_eq!(
        study.record.check(&s, &Inputs::default()),
        Err(RecordMismatch::Input("CATALOGUE"))
    );
    let text_lines = write_results(&study);
    assert!(text_lines.contains("\nINPUT_START\nROLE = CATALOGUE\nFORMAT = TLE\n"));

    // The same sets without names, with blank lines and CRLF line ends: the same numbers.
    let mut bare = String::new();
    for l in lines
        .iter()
        .filter(|l| l.starts_with("1 ") || l.starts_with("2 "))
    {
        bare.push_str(l);
        bare.push_str("\r\n\r\n");
    }
    let other = with(Some(bare.as_bytes())).unwrap();
    assert_eq!(other.outputs, study.outputs);
    assert_ne!(other.record.inputs[0].sha256, entry.sha256);
}

/// A threshold no conjunction reaches, `Pₜ ≥ R²/2σ²`: the miss distances are both 0, and so is the
/// manoeuvre rate.
#[test]
fn a_threshold_no_conjunction_reaches_gives_no_manoeuvre() {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs = vec![s.outputs[7].clone()];
    let Request::CollisionRisk(c) = &mut s.outputs[0].request else {
        unreachable!()
    };
    c.pc_threshold = 0.01;
    assert!(c.pc_threshold >= c.hard_body_radius_m.powi(2) / (2.0 * c.position_sigma_m.powi(2)));
    let study = run(&s).unwrap();
    let got = collision_of(&study);
    assert!(upper_end_is(got.miss_distance_m, 0.0, 0.0));
    for x in &got.satellites {
        assert!(
            upper_end_is(x.manoeuvre_rate_per_s, 0.0, 0.0),
            "{}",
            x.satellite
        );
    }
}
