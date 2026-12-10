//! The lifetime screening (plan 18 Ф31.J wiring): `spacelab_propagation::lifetime_screening`'s
//! sweep and screen over `spacelab_propagation::lifetime`'s decay, under the toy cycle of the
//! library's own sweep gate and under NRLMSISE-00 and SDTM-1 on a space-weather history, composed
//! right.
//!
//! **Bit for bit.** Every member lifetime, count, percentile, window and verdict is
//! `solar_cycle_sweep` and `screen_ensemble` called here with the same inputs, rebuilt from the
//! request by hand: the mean equinoctial state, the zonal field, the cannonball drag, the starts,
//! and the atmosphere — the toy cycle written here, and `ScenarioAtmosphere` on a
//! `DriverHistory` built here from the same rows. Behind the library stand
//! `derivations/lifetime_exponential_decay.mac` and `.gp`, `derivations/split_conformal_coverage.mac`
//! and the tests of `lifetime.rs`, `lifetime_screening.rs` and `lifetime_drivers.rs`.
//!
//! **The space-weather file** is synthetic: the `SW-All.csv` columns, every row written
//! here and checked to give one row through `parse_space_weather`, constant indices in the first
//! half of 2005 (`F10.7` 150, `Ap` 7), no forecast row unless a test adds one. Every instant a test
//! reads lies in 2005.
//!
//! **Refusals.** A start whose span `[start, start + HORIZON]` leaves the measured history (its
//! warm-up, and the 40 days whose centred 81-day mean holds a forecast) is `SPACE_WEATHER` at the
//! first instant it leaves it, a history too short to warm up at the first start; a sweep the
//! library refuses is `DOMAIN` with the member's index and the library error's name. A file that is
//! missing, not text, unreadable at a line, or given to a run that reads none is an input error.
//!
//! **The forecast** (`FORECAST = ANALOG_CYCLES`) runs on a second synthetic file, 1975 to 2005, whose
//! F10.7 is a cosine of period 4 018 days with its lowest days known in closed form: the analog
//! members, the persistence baseline and the screening are the library's, rebuilt here with the
//! minima from `cycle_minima` (themselves held to the cosine's lowest days) and each ratio read from
//! the file's own `F10.7_OBS_LAST81` column. A start past the history is forecast where the measured
//! route refuses it; a start no past cycle reaches, or a history with one minimum, is
//! `NO_ANALOG_CYCLE`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::cast_precision_loss
)]

use std::fmt::Write as _;
use std::time::Instant;

use spacelab_core::calendar::{civil_from_days, days_from_civil};
use spacelab_core::{Angle, UtcDateTime};
use spacelab_propagation::dsst::drag::DsstAtmosphericDrag;
use spacelab_propagation::dsst::zonal::DsstZonal;
use spacelab_propagation::lifetime::{
    DEFAULT_REENTRY_ALTITUDE, DecayAtmosphere, DecayModel, LifetimeEnsemble, ensemble_lifetime,
};
use spacelab_propagation::lifetime_drivers::{
    ANALOG_RELAXATION, DriverHistory, SCENARIO_TOLERANCE, Scenario as DriverScenario,
    ScenarioAtmosphere, cycle_minima, decay_envelope,
};
use spacelab_propagation::lifetime_screening::{
    self as screening, Undetermined, cycle_start_epochs, screen_ensemble, solar_cycle_sweep,
};
use spacelab_propagation::sdtm::Envelope;
use spacelab_propagation::sdtm::coefficients::{ENVELOPE, FIELD, HISTORY};
use spacelab_propagation::space_weather::parse_space_weather;
use spacelab_scenario::{
    AnalogCycle, DataFiles, ForceModel, InputError, InputRecord, Inputs, Kind, LifetimeAtmosphere,
    LifetimeForecast, LifetimeForecastResult, LifetimeResult, LifetimeRule, LifetimeScreening,
    LifetimeWindow, Payload, RecordMismatch, Refusal, Request, RuleScreening, RunError, Scenario,
    ScreeningVerdict, Status, Study, Value, parse_scenario, run_with_data, sha256, write_results,
};

const FEASIBILITY_RUN: &str = include_str!("golden/feasibility_run.scn");

/// WGS 84's `a`, m: the body of the decay.
const BODY: f64 = 6_378_137.0;
const DAY: f64 = 86_400.0;

static DECAY_ENVELOPE: Envelope = decay_envelope(&ENVELOPE);

// ── Helpers ─────────────────────────────────────────────────────────────────────────────────────

/// The pinned scenario with only its lifetime output.
fn cycle_scenario() -> Scenario {
    let mut s = parse_scenario(FEASIBILITY_RUN).unwrap();
    s.outputs
        .retain(|o| matches!(o.request, Request::Lifetime(_)));
    assert_eq!(s.outputs.len(), 1);
    s
}

fn request(s: &Scenario) -> &LifetimeScreening {
    let Request::Lifetime(l) = &s.outputs[0].request else {
        unreachable!()
    };
    l
}

fn request_mut(s: &mut Scenario) -> &mut LifetimeScreening {
    let Request::Lifetime(l) = &mut s.outputs[0].request else {
        unreachable!()
    };
    l
}

/// The pinned lifetime request on a 250 km circle from 2005-03-01 under `atmosphere`: two starts
/// 20 days apart, a 30-day horizon, the study's epoch the first start.
fn measured_scenario(atmosphere: LifetimeAtmosphere) -> Scenario {
    let mut s = cycle_scenario();
    let start = UtcDateTime::new(2005, 3, 1, 0, 0, 0.0).unwrap();
    s.epoch = start;
    let l = request_mut(&mut s);
    l.mean_semi_major_axis_km = 6628.137;
    l.atmosphere = atmosphere;
    l.first_start = start;
    l.starts = 2;
    l.cycle_s = 40.0 * DAY;
    s
}

fn run(s: &Scenario, space_weather: Option<&[u8]>) -> Result<Study, RunError> {
    let data = DataFiles {
        space_weather,
        catalogue: None,
    };
    run_with_data(s, &Inputs::default(), &data)
}

fn lifetime_of(study: &Study) -> &LifetimeResult {
    match &study.outputs[0].status {
        Status::Done {
            payload: Payload::Lifetime(l),
            ..
        } => l,
        other => panic!("{other:?}"),
    }
}

fn refusal_of(study: &Study) -> Refusal {
    match study.outputs[0].status {
        Status::Refused { refusal, .. } => refusal,
        ref other => panic!("{other:?}"),
    }
}

/// Unix seconds of 00:00 UTC on a day.
fn unix(year: i32, month: u8, day: u8) -> f64 {
    days_from_civil(year, month, day) as f64 * DAY
}

/// One synthetic `SW-All.csv` row: `Kp` 2.0 and `Ap` 7 in every slot, `F10.7` 150 observed,
/// adjusted and in both 81-day means, `quality` its `F10.7_DATA_TYPE`.
fn row(day: i64, quality: &str, ap: u32) -> String {
    let (y, m, d) = civil_from_days(day).unwrap();
    let kp = ["20"; 8].join(",");
    let aps = vec![ap.to_string(); 8].join(",");
    format!(
        "{y:04}-{m:02}-{d:02},2340,1,{kp},160,{aps},{ap},0.3,1,50,150.0,150.0,{quality},150.0,150.0,150.0,150.0"
    )
}

/// `count` observed days from `first`, under a header, each `Ap` from `ap(j)`.
fn feed_with(first: (i32, u8, u8), count: i64, ap: impl Fn(i64) -> u32) -> String {
    let start = days_from_civil(first.0, first.1, first.2);
    let mut text = String::from(
        "DATE,BSRN,ND,KP1,KP2,KP3,KP4,KP5,KP6,KP7,KP8,KP_SUM,AP1,AP2,AP3,AP4,AP5,AP6,AP7,AP8,AP_AVG,CP,C9,ISN,F10.7_OBS,F10.7_ADJ,F10.7_DATA_TYPE,F10.7_OBS_CENTER81,F10.7_OBS_LAST81,F10.7_ADJ_CENTER81,F10.7_ADJ_LAST81\n",
    );
    for j in 0..count {
        text.push_str(&row(start + j, "OBS", ap(j)));
        text.push('\n');
    }
    // Line-checked: every row is one the library reads.
    assert_eq!(
        parse_space_weather(&text).len(),
        usize::try_from(count).unwrap()
    );
    text
}

/// 2005-01-01 to 2005-06-30, all observed, constant indices.
fn feed() -> String {
    feed_with((2005, 1, 1), 181, |_| 7)
}

/// The library's record of a rule, by its keyword.
fn library_rule(rule: LifetimeRule) -> screening::Rule {
    match rule.keyword() {
        "ESA_LEO_CLEARANCE" => screening::ESA_LEO_CLEARANCE,
        "ESA_LEO_CROSSING" => screening::ESA_LEO_CROSSING,
        "IADC_LEO_DISPOSAL" => screening::IADC_LEO_DISPOSAL,
        "FCC_FIVE_YEAR" => screening::FCC_FIVE_YEAR,
        "EU_SPACE_ACT_LEO" => screening::EU_SPACE_ACT_LEO,
        other => panic!("{other}"),
    }
}

fn verdict(v: screening::ScreeningVerdict) -> ScreeningVerdict {
    match v {
        screening::ScreeningVerdict::Pass => ScreeningVerdict::Pass,
        screening::ScreeningVerdict::Fail => ScreeningVerdict::Fail,
        screening::ScreeningVerdict::Undetermined(Undetermined::Straddles) => {
            ScreeningVerdict::Straddles
        }
        screening::ScreeningVerdict::Undetermined(Undetermined::NoLimit) => {
            ScreeningVerdict::NoLimit
        }
        screening::ScreeningVerdict::Undetermined(Undetermined::UnresolvedMembers) => {
            ScreeningVerdict::UnresolvedMembers
        }
        screening::ScreeningVerdict::Undetermined(Undetermined::EmptySweep) => {
            ScreeningVerdict::EmptySweep
        }
    }
}

/// The request's mean equinoctial state, SI, rebuilt by hand.
fn initial(l: &LifetimeScreening) -> [f64; 6] {
    let rad = |deg: f64| Angle::from_degrees(deg).radians();
    let raan = rad(l.mean_raan_deg);
    let longitude = raan + rad(l.mean_arg_of_pericenter_deg);
    let half = libm::tan(rad(l.mean_inclination_deg) / 2.0);
    [
        l.mean_semi_major_axis_km * 1000.0,
        l.mean_eccentricity * libm::cos(longitude),
        l.mean_eccentricity * libm::sin(longitude),
        half * libm::cos(raan),
        half * libm::sin(raan),
        rad(l.mean_anomaly_deg) + longitude,
    ]
}

/// The scenario's zonal field: `J₂` on its reference radius.
fn zonal(s: &Scenario) -> (f64, DsstZonal) {
    let ForceModel::J2Secular {
        gm_km3_s2,
        j2,
        reference_radius_km,
    } = s.force_model
    else {
        unreachable!()
    };
    let mu = gm_km3_s2 * 1e9;
    (
        mu,
        DsstZonal::from_j(mu, reference_radius_km * 1000.0, &[j2]).unwrap(),
    )
}

/// What the output must hold for `ensemble`, swept from `offsets`, screened by the library.
fn expected(l: &LifetimeScreening, offsets: &[f64], ensemble: &LifetimeEnsemble) -> LifetimeResult {
    let screenings = l
        .rules
        .iter()
        .map(|&rule| {
            let s = screen_ensemble(
                &library_rule(rule),
                ensemble,
                l.mean_eccentricity,
                l.conformal_radius,
                l.horizon_s,
            )
            .unwrap();
            let window = match (s.interval, ensemble.quantile(s.percentile)) {
                (None, _) => LifetimeWindow::None,
                (Some(i), None) => LifetimeWindow::Censored {
                    lower_s: exact(i.lower()),
                },
                (Some(i), Some(point)) => LifetimeWindow::Bounded(Value {
                    value: point,
                    kind: Kind::Enclosure {
                        lower: i.lower(),
                        upper: i.upper(),
                    },
                }),
            };
            RuleScreening {
                rule,
                percentile: exact(s.percentile),
                window,
                verdict: verdict(s.verdict),
            }
        })
        .collect();
    LifetimeResult {
        forecast: None,
        start_offsets_s: offsets.iter().map(|&t| exact(t)).collect(),
        lifetimes_s: ensemble
            .reentry_times()
            .iter()
            .map(|&t| Value {
                value: t,
                kind: Kind::Sampled {
                    error: l.tolerance_s,
                },
            })
            .collect(),
        survivors: ensemble.survivors(),
        unresolved: ensemble.unresolved(),
        screenings,
    }
}

const fn exact(value: f64) -> Value {
    Value {
        value,
        kind: Kind::Exact,
    }
}

/// `got` and `want` print the same: every double the same shortest round trip, so the same bits.
fn assert_same(got: &LifetimeResult, want: &LifetimeResult) {
    assert_eq!(format!("{got:?}"), format!("{want:?}"));
}

/// The toy cycle of the library's sweep gate, written here.
struct Toy {
    density: f64,
    radius: f64,
    scale: f64,
    amplitude: f64,
    period: f64,
    t0: f64,
}

impl DecayAtmosphere for Toy {
    fn density(&self, elapsed: f64, position: [f64; 3]) -> f64 {
        let distance = libm::sqrt(
            position[0] * position[0] + position[1] * position[1] + position[2] * position[2],
        );
        let phase = core::f64::consts::TAU * (self.t0 + elapsed) / self.period;
        self.density
            * (1.0 + self.amplitude * libm::sin(phase))
            * libm::exp(-(distance - self.radius) / self.scale)
    }

    fn velocity(&self, _position: [f64; 3]) -> [f64; 3] {
        [0.0; 3]
    }
}

/// The library's sweep of the toy cycle at the request's inputs.
fn cycle_expected(s: &Scenario) -> LifetimeResult {
    let l = request(s);
    let LifetimeAtmosphere::ExponentialCycle {
        reference_density_kg_m3,
        reference_altitude_km,
        scale_height_km,
        cycle_amplitude,
    } = l.atmosphere
    else {
        unreachable!()
    };
    let (mu, field) = zonal(s);
    let model = DecayModel {
        zonal: &field,
        drag: DsstAtmosphericDrag::new(l.drag_coefficient, l.area_to_mass_m2_kg, mu),
        mu,
        body_radius: BODY,
        reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
    };
    let offsets = cycle_start_epochs(0.0, l.cycle_s, l.starts as usize).unwrap();
    let ensemble = solar_cycle_sweep(
        &model,
        |t0| Toy {
            density: reference_density_kg_m3,
            radius: BODY + reference_altitude_km * 1000.0,
            scale: scale_height_km * 1000.0,
            amplitude: cycle_amplitude,
            period: l.cycle_s,
            t0,
        },
        &offsets,
        initial(l),
        l.horizon_s,
        l.chunk_s,
        l.tolerance_s,
    )
    .unwrap();
    expected(l, &offsets, &ensemble)
}

/// The library's sweep under NRLMSISE-00 (`sdtm` false) or SDTM-1 on the history of `rows`.
fn measured_expected(s: &Scenario, rows: &str, sdtm: bool) -> LifetimeResult {
    let l = request(s);
    let days = parse_space_weather(rows);
    let history = DriverHistory::from_days(&days, FIELD.storm(), HISTORY).unwrap();
    let (mu, zonal) = zonal(s);
    let model = DecayModel {
        zonal: &zonal,
        drag: DsstAtmosphericDrag::new(l.drag_coefficient, l.area_to_mass_m2_kg, mu),
        mu,
        body_radius: BODY,
        reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
    };
    let first = unix(2005, 3, 1);
    let offsets = cycle_start_epochs(0.0, l.cycle_s, l.starts as usize).unwrap();
    let field = sdtm.then_some((&FIELD, &DECAY_ENVELOPE));
    let ensemble = solar_cycle_sweep(
        &model,
        |offset| ScenarioAtmosphere {
            history: &history,
            scenario: DriverScenario::Observed,
            epoch: first + offset,
            field,
            tolerance: SCENARIO_TOLERANCE,
        },
        &offsets,
        initial(l),
        l.horizon_s,
        l.chunk_s,
        l.tolerance_s,
    )
    .unwrap();
    expected(l, &offsets, &ensemble)
}

// ── Bit for bit ─────────────────────────────────────────────────────────────────────────────────

/// The pinned scenario's toy-cycle output is the library's sweep and screen, member by member.
#[test]
fn every_toy_cycle_figure_is_the_library_s_bit_for_bit() {
    let s = cycle_scenario();
    let study = run(&s, None).unwrap();
    let got = lifetime_of(&study);
    assert_same(got, &cycle_expected(&s));
    assert_eq!((got.lifetimes_s.len(), got.survivors), (3, 0));
}

/// A horizon shorter than every lifetime: every member survives, each percentile is censored, and
/// its window is written as its lower end; no infinity reaches the file.
#[test]
fn a_horizon_every_member_survives_gives_a_censored_window() {
    let mut s = cycle_scenario();
    request_mut(&mut s).horizon_s = 5.0 * DAY;
    let study = run(&s, None).unwrap();
    let got = lifetime_of(&study);
    assert_same(got, &cycle_expected(&s));
    assert_eq!((got.lifetimes_s.len(), got.survivors), (0, 3));
    assert!(
        got.screenings
            .iter()
            .all(|r| matches!(r.window, LifetimeWindow::Censored { .. }))
    );
    let text = write_results(&study);
    assert!(text.contains("\nWINDOW_LOWER = CENSORED "), "{text}");
    let infinite = text
        .lines()
        .filter(|l| !l.starts_with("ASSUMPTION = "))
        .flat_map(str::split_whitespace)
        .filter(|t| t.parse::<f64>().is_ok_and(|x| !x.is_finite()))
        .count();
    assert_eq!(infinite, 0, "{text}");
}

/// The history route under NRLMSISE-00: the output is the library's sweep through
/// `ScenarioAtmosphere` on the same rows' `DriverHistory`, bit for bit; indicative time printed.
#[test]
fn every_nrlmsise00_figure_is_the_library_s_bit_for_bit() {
    let s = measured_scenario(LifetimeAtmosphere::Nrlmsise00);
    let rows = feed();
    let clock = Instant::now();
    let study = run(&s, Some(rows.as_bytes())).unwrap();
    eprintln!("NRLMSISE00 run: {:?}", clock.elapsed());
    let got = lifetime_of(&study);
    assert_same(got, &measured_expected(&s, &rows, false));
    assert_eq!((got.lifetimes_s.len(), got.survivors), (2, 0));
}

/// The same under SDTM-1 in its decay envelope.
#[test]
fn every_sdtm1_figure_is_the_library_s_bit_for_bit() {
    let s = measured_scenario(LifetimeAtmosphere::Sdtm1);
    let rows = feed();
    let clock = Instant::now();
    let study = run(&s, Some(rows.as_bytes())).unwrap();
    eprintln!("SDTM1 run: {:?}", clock.elapsed());
    let got = lifetime_of(&study);
    assert_same(got, &measured_expected(&s, &rows, true));
    assert_eq!((got.lifetimes_s.len(), got.survivors), (2, 0));
}

// ── The forecast ────────────────────────────────────────────────────────────────────────────────

/// The forecast file's cosine: its lowest days are `LOWEST + n·PERIOD`, days since 1970-01-01.
const PERIOD: f64 = 4_018.0;
/// 1976-06-01.
const LOWEST: f64 = 2_343.0;

/// F10.7 on day `d` of the forecast file: `150 − 70 cos(2π(d − LOWEST)/PERIOD)`.
fn cosine_flux(day: i64) -> f64 {
    150.0 - 70.0 * libm::cos(core::f64::consts::TAU * (day as f64 - LOWEST) / PERIOD)
}

/// Observed days from `first` to `last`: F10.7 the cosine, its 81-day trailing mean the cosine 40
/// days earlier (a column of its own, so a ratio read from the wrong one shows), the centred mean
/// the cosine, `Ap` 7.
fn cycle_feed(first: (i32, u8, u8), last: (i32, u8, u8)) -> String {
    let (from, to) = (
        days_from_civil(first.0, first.1, first.2),
        days_from_civil(last.0, last.1, last.2),
    );
    let mut text = String::from(
        "DATE,BSRN,ND,KP1,KP2,KP3,KP4,KP5,KP6,KP7,KP8,KP_SUM,AP1,AP2,AP3,AP4,AP5,AP6,AP7,AP8,AP_AVG,CP,C9,ISN,F10.7_OBS,F10.7_ADJ,F10.7_DATA_TYPE,F10.7_OBS_CENTER81,F10.7_OBS_LAST81,F10.7_ADJ_CENTER81,F10.7_ADJ_LAST81\n",
    );
    for day in from..=to {
        let (y, m, d) = civil_from_days(day).unwrap();
        let (f, trailing) = (cosine_flux(day), cosine_flux(day - 40));
        writeln!(
            text,
            "{y:04}-{m:02}-{d:02},2340,1,20,20,20,20,20,20,20,20,160,7,7,7,7,7,7,7,7,7,0.3,1,50,{f:?},{f:?},OBS,{f:?},{trailing:?},{f:?},{trailing:?}"
        )
        .unwrap();
    }
    assert_eq!(
        parse_space_weather(&text).len(),
        usize::try_from(to - from + 1).unwrap()
    );
    text
}

/// The pinned lifetime request at 180 km under NRLMSISE-00, forecast from 2006-03-01, after the
/// file's last day: two starts 20 days apart, a 30-day horizon, the study's epoch the first start.
fn forecast_scenario() -> Scenario {
    let mut s = measured_scenario(LifetimeAtmosphere::Nrlmsise00);
    let start = UtcDateTime::new(2006, 3, 1, 0, 0, 0.0).unwrap();
    s.epoch = start;
    let l = request_mut(&mut s);
    l.mean_semi_major_axis_km = 6558.137;
    l.forecast = Some(LifetimeForecast::AnalogCycles);
    l.first_start = start;
    s
}

/// A forecast's windows: each bounded one's ends, the conformal window around the percentile's
/// lifetime, `SAMPLED` within the tolerance carried through `e^{∓r}`.
fn sample_windows(want: &mut LifetimeResult, l: &LifetimeScreening) {
    let end = |value: f64, sign: f64| Value {
        value,
        kind: Kind::Sampled {
            error: l.tolerance_s * libm::exp(sign * l.conformal_radius),
        },
    };
    for r in &mut want.screenings {
        if let LifetimeWindow::Bounded(Value {
            kind: Kind::Enclosure { lower, upper },
            ..
        }) = r.window
        {
            r.window = LifetimeWindow::Sampled {
                lower_s: end(lower, -1.0),
                upper_s: end(upper, 1.0),
            };
        }
    }
}

/// The library's analog ensemble and persistence baseline on `rows`, rebuilt by hand: the minima
/// by `cycle_minima` on the observed flux, each ratio from the rows' trailing-mean column.
fn forecast_expected(s: &Scenario, rows: &str) -> LifetimeResult {
    let l = request(s);
    let days = parse_space_weather(rows);
    let history = DriverHistory::from_days(&days, FIELD.storm(), HISTORY).unwrap();
    let (mu, zonal) = zonal(s);
    let model = DecayModel {
        zonal: &zonal,
        drag: DsstAtmosphericDrag::new(l.drag_coefficient, l.area_to_mass_m2_kg, mu),
        mu,
        body_radius: BODY,
        reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
    };
    let number = |k: usize| {
        let (m, d) = (days[k].month, days[k].day);
        days_from_civil(days[k].year, m.try_into().unwrap(), d.try_into().unwrap())
    };
    let flux: Vec<f64> = days.iter().map(|d| d.f107_observed).collect();
    let minima = cycle_minima(&flux);
    let present = days.len() - 1;
    let last = *minima.last().unwrap();
    let first = unix(2006, 3, 1);
    let cycles: Vec<AnalogCycle> = minima[..minima.len() - 1]
        .iter()
        .map(|&k| AnalogCycle {
            minimum_s: exact(number(k) as f64 * DAY - first),
            shift_s: exact((last - k) as f64 * DAY),
            ratio: exact(days[present].f107_last81 / days[present - (last - k)].f107_last81),
        })
        .collect();
    let offsets = cycle_start_epochs(0.0, l.cycle_s, l.starts as usize).unwrap();
    let present_unix = number(present) as f64 * DAY;
    // NRLMSISE-00 alone: no field.
    let field = false.then_some((&FIELD, &DECAY_ENVELOPE));
    let atmosphere = |scenario, offset: f64| ScenarioAtmosphere {
        history: &history,
        scenario,
        epoch: first + offset,
        field,
        tolerance: SCENARIO_TOLERANCE,
    };
    let analog = |i: usize| {
        let (offset, c) = (offsets[i / cycles.len()], cycles[i % cycles.len()]);
        let since = (first + offset - present_unix).max(0.0);
        atmosphere(
            DriverScenario::Analog {
                shift_days: c.shift_s.value / DAY,
                ratio: 1.0 + (c.ratio.value - 1.0) * libm::exp(-since / ANALOG_RELAXATION),
                tau: ANALOG_RELAXATION,
            },
            offset,
        )
    };
    let ensemble = ensemble_lifetime(
        &model,
        analog,
        offsets.len() * cycles.len(),
        initial(l),
        l.horizon_s,
        l.chunk_s,
        l.tolerance_s,
    )
    .unwrap();
    let held = DriverScenario::Persistence(history.state(present_unix));
    let persistence = solar_cycle_sweep(
        &model,
        |offset| atmosphere(held, offset),
        &offsets,
        initial(l),
        l.horizon_s,
        l.chunk_s,
        l.tolerance_s,
    )
    .unwrap();
    let mut want = expected(l, &offsets, &ensemble);
    sample_windows(&mut want, l);
    want.forecast = Some(LifetimeForecastResult {
        present_s: exact(present_unix - first),
        relaxation_s: exact(730.0 * DAY),
        cycles,
        persistence_lifetimes_s: persistence
            .reentry_times()
            .iter()
            .map(|&t| Value {
                value: t,
                kind: Kind::Sampled {
                    error: l.tolerance_s,
                },
            })
            .collect(),
        persistence_survivors: persistence.survivors(),
        persistence_unresolved: persistence.unresolved(),
    });
    want
}

/// A start past the measured history is refused under the measured route and forecast under
/// `ANALOG_CYCLES`: one member per start and past cycle, the analog ensemble, the persistence
/// baseline and every screening the library's, bit for bit, the windows `SAMPLED`. G3: the file's
/// minima are the cosine's lowest days to the 15-day half step, so the two past cycles sit one and
/// two periods back.
#[test]
fn a_start_past_the_history_is_forecast_from_the_past_cycles() {
    let rows = cycle_feed((1975, 1, 1), (2005, 12, 31));
    let mut s = forecast_scenario();
    request_mut(&mut s).forecast = None;
    // The history closes on 2005-11-22, before the start: refused at the start itself.
    assert_eq!(
        refusal_of(&run(&s, Some(rows.as_bytes())).unwrap()),
        Refusal::SpaceWeather { at_s: 0.0 }
    );

    let s = forecast_scenario();
    let clock = Instant::now();
    let study = run(&s, Some(rows.as_bytes())).unwrap();
    eprintln!("forecast run: {:?}", clock.elapsed());
    let got = lifetime_of(&study);
    assert_same(got, &forecast_expected(&s, &rows));

    let f = got.forecast.as_ref().unwrap();
    assert_eq!(f.cycles.len(), 2);
    let first = unix(2006, 3, 1);
    for (c, periods) in f.cycles.iter().zip([2.0, 1.0]) {
        let minimum = (c.minimum_s.value + first) / DAY;
        let lowest = LOWEST + (2.0 - periods) * PERIOD;
        assert!(
            (minimum - lowest).abs() <= 15.0,
            "{minimum} against {lowest}"
        );
        assert!((c.shift_s.value / DAY - periods * PERIOD).abs() <= 30.0);
    }
    assert_eq!(f.present_s.value, unix(2005, 12, 31) - first);
    assert_eq!(
        got.lifetimes_s.len() + got.survivors + got.unresolved,
        2 * 2
    );
    assert_eq!(
        f.persistence_lifetimes_s.len() + f.persistence_survivors + f.persistence_unresolved,
        2
    );
    assert!(
        got.screenings
            .iter()
            .any(|r| matches!(r.window, LifetimeWindow::Sampled { .. }))
    );
    let text = write_results(&study);
    for line in [
        "\nFORECAST = ANALOG_CYCLES\n",
        "\nRELAXATION = 63072000 EXACT [s]\n",
        "\nANALOG_CYCLES = 2 EXACT\n",
        "\nMEMBERS = 4 EXACT\n",
        "\nPERSISTENCE_SURVIVORS = ",
        "\nWINDOW_UPPER = ",
        "\nEVIDENCE = FIT\n",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
    assert!(!text.contains("\nWINDOW = "), "{text}");
}

/// A start whose span no past cycle places inside the history, and a history that names one
/// minimum only, are `NO_ANALOG_CYCLE` at the first start; `FORECAST` on the toy cycle, which reads
/// no history, is refused by the scenario's own rules.
#[test]
fn a_start_with_no_complete_past_cycle_is_refused_by_type() {
    let rows = cycle_feed((1975, 1, 1), (2005, 12, 31));
    let mut s = forecast_scenario();
    request_mut(&mut s).first_start = UtcDateTime::new(2040, 1, 1, 0, 0, 0.0).unwrap();
    let study = run(&s, Some(rows.as_bytes())).unwrap();
    assert_eq!(
        refusal_of(&study),
        Refusal::NoAnalogCycle {
            at_s: unix(2040, 1, 1) - unix(2006, 3, 1)
        }
    );
    assert!(
        write_results(&study).contains("\nREASON = NO_ANALOG_CYCLE\nAT = "),
        "{}",
        write_results(&study)
    );

    let one = cycle_feed((1993, 1, 1), (2005, 12, 31));
    let days = parse_space_weather(&one);
    let flux: Vec<f64> = days.iter().map(|d| d.f107_observed).collect();
    assert_eq!(cycle_minima(&flux).len(), 1);
    assert_eq!(
        refusal_of(&run(&forecast_scenario(), Some(one.as_bytes())).unwrap()),
        Refusal::NoAnalogCycle { at_s: 0.0 }
    );

    let mut toy = cycle_scenario();
    request_mut(&mut toy).forecast = Some(LifetimeForecast::AnalogCycles);
    assert!(matches!(run(&toy, None), Err(RunError::Invalid(_))));
}

// ── Refusals ────────────────────────────────────────────────────────────────────────────────────

/// The runner's first readable instant is the library table's first: on a history whose `Ap`
/// changes every day, the state 3 h before it is the clamped first value and a day later is not,
/// and the runner takes a start there and refuses one a second earlier.
#[test]
fn the_history_opens_where_the_library_s_table_does() {
    let rows = feed_with((2005, 1, 1), 181, |j| 3 + u32::try_from(j % 5).unwrap());
    let days = parse_space_weather(&rows);
    let history = DriverHistory::from_days(&days, FIELD.storm(), HISTORY).unwrap();
    let opens = unix(2005, 1, 1) + HISTORY.div_ceil(8) as f64 * DAY;
    assert_eq!(history.state(opens - 10_800.0), history.state(opens));
    assert_ne!(history.state(opens + DAY), history.state(opens));

    let mut s = measured_scenario(LifetimeAtmosphere::Nrlmsise00);
    {
        let l = request_mut(&mut s);
        l.starts = 1;
        l.horizon_s = DAY;
        l.first_start = UtcDateTime::new(2005, 2, 1, 0, 0, 0.0).unwrap();
    }
    assert_eq!(opens, unix(2005, 2, 1));
    assert!(matches!(
        run(&s, Some(rows.as_bytes())).unwrap().outputs[0].status,
        Status::Done { .. }
    ));
    request_mut(&mut s).first_start = UtcDateTime::new(2005, 1, 31, 23, 59, 59.0).unwrap();
    assert_eq!(
        refusal_of(&run(&s, Some(rows.as_bytes())).unwrap()),
        Refusal::SpaceWeather {
            at_s: opens - 1.0 - unix(2005, 3, 1)
        }
    );
}

/// A start before the history opens is refused at that start; a span that runs past the last day
/// whose centred mean holds no forecast at that day's end; a start past it at the start; the second
/// start's span at its own instant; a history no longer than its warm-up at the first start.
#[test]
fn a_span_the_history_does_not_cover_is_a_space_weather_refusal() {
    let rows = feed();
    let epoch = unix(2005, 3, 1);
    // The last observed day is 2005-06-30; 40 days back, the last clean centred mean is 05-21's.
    let closes = unix(2005, 5, 22);
    let at = |s: &Scenario, rows: &str| refusal_of(&run(s, Some(rows.as_bytes())).unwrap());
    let starting = |date: (i32, u8, u8), starts: u32, cycle_days: f64| {
        let mut s = measured_scenario(LifetimeAtmosphere::Nrlmsise00);
        let l = request_mut(&mut s);
        l.first_start = UtcDateTime::new(date.0, date.1, date.2, 0, 0, 0.0).unwrap();
        l.starts = starts;
        l.cycle_s = cycle_days * DAY;
        s
    };
    assert_eq!(
        at(&starting((2005, 1, 15), 1, 1.0), &rows),
        Refusal::SpaceWeather {
            at_s: unix(2005, 1, 15) - epoch
        }
    );
    assert_eq!(
        at(&starting((2005, 5, 1), 1, 1.0), &rows),
        Refusal::SpaceWeather {
            at_s: closes - epoch
        }
    );
    assert_eq!(
        at(&starting((2005, 6, 10), 1, 1.0), &rows),
        Refusal::SpaceWeather {
            at_s: unix(2005, 6, 10) - epoch
        }
    );
    // The close is outside: a day's span that ends on it is refused there, one a second earlier
    // is read.
    let mut ending = starting((2005, 5, 21), 1, 1.0);
    request_mut(&mut ending).horizon_s = DAY;
    assert_eq!(
        at(&ending, &rows),
        Refusal::SpaceWeather {
            at_s: closes - epoch
        }
    );
    request_mut(&mut ending).first_start = UtcDateTime::new(2005, 5, 20, 23, 59, 59.0).unwrap();
    assert!(matches!(
        run(&ending, Some(rows.as_bytes())).unwrap().outputs[0].status,
        Status::Done { .. }
    ));
    // Starts 03-01 and 04-30 (cycle 120 days over 2): the second's span leaves at the close.
    assert_eq!(
        at(&starting((2005, 3, 1), 2, 120.0), &rows),
        Refusal::SpaceWeather {
            at_s: closes - epoch
        }
    );
    // The warm-up's 31 days and the 40 whose centred mean holds a forecast: nothing to read.
    let short = feed_with((2005, 1, 1), 31 + 40, |_| 7);
    assert_eq!(
        at(&starting((2005, 3, 1), 1, 1.0), &short),
        Refusal::SpaceWeather { at_s: 0.0 }
    );
    // No observed row: no history at all.
    let forecast = rows.replace(",OBS,", ",PRD,");
    let study = run(&starting((2005, 3, 1), 1, 1.0), Some(forecast.as_bytes())).unwrap();
    assert_eq!(refusal_of(&study), Refusal::SpaceWeather { at_s: 0.0 });
    assert_eq!(study.record.inputs[0].last_observed_day, None);
    let text = write_results(&study);
    assert!(
        text.contains("\nREASON = SPACE_WEATHER\nAT = 0 EXACT [s]\n"),
        "{text}"
    );
}

/// A chunk that cuts the horizon into more pieces than a scan takes is the library's
/// `TOO_MANY_CHUNKS`, a domain refusal of the first member.
#[test]
fn a_sweep_the_library_refuses_is_a_domain_refusal_with_its_member() {
    let mut s = cycle_scenario();
    request_mut(&mut s).chunk_s = 1.0;
    assert_eq!(
        refusal_of(&run(&s, None).unwrap()),
        Refusal::Domain {
            index: 0,
            quantity: "TOO_MANY_CHUNKS"
        }
    );
}

// ── Input ───────────────────────────────────────────────────────────────────────────────────────

/// A monthly `PRM` row on 2005-07-03 as `CelesTrak` serves it: no Kp and no Ap.
const MONTHLY: &str =
    "2005-07-03,2340,1,,,,,,,,,,,,,,,,,,,,,50,150.0,150.0,PRM,150.0,150.0,150.0,150.0";

/// The library drops a monthly `PRM` row; past the last observed row the scenario reads it for its
/// date alone, which must be one the calendar has.
#[test]
fn a_monthly_forecast_row_is_read_for_its_date_alone() {
    assert_eq!(parse_space_weather(MONTHLY).len(), 0);
    let mut s = measured_scenario(LifetimeAtmosphere::Nrlmsise00);
    request_mut(&mut s).starts = 1;
    request_mut(&mut s).horizon_s = 2.0 * DAY;
    let rows = feed();
    let study = run(&s, Some(format!("{rows}{MONTHLY}\n").as_bytes())).unwrap();
    assert_eq!(study.record.inputs[0].last_day, (2005, 7, 3));
    let undated = format!("{rows}{}\n", MONTHLY.replacen("07-03", "07-32", 1));
    assert_eq!(
        run(&s, Some(undated.as_bytes())).unwrap_err(),
        RunError::Input(InputError::Unreadable {
            role: "SPACE_WEATHER",
            line: Some(rows.lines().count() + 1),
        })
    );
}

/// The space-weather file is read line by line: a row the library drops, a value that is not
/// finite, a date the calendar does not have and a missing day are refused at their line; forecast
/// rows after the last observed one are read for their date alone, the last the record's last day.
#[test]
fn a_space_weather_file_that_does_not_read_is_an_input_error_at_its_line() {
    let mut s = measured_scenario(LifetimeAtmosphere::Nrlmsise00);
    // One member over two days: the reading is what is tested, not the decay.
    request_mut(&mut s).starts = 1;
    request_mut(&mut s).horizon_s = 2.0 * DAY;
    let error = |bytes: Option<&[u8]>| run(&s, bytes).unwrap_err();
    let unreadable = |line| {
        RunError::Input(InputError::Unreadable {
            role: "SPACE_WEATHER",
            line,
        })
    };
    assert_eq!(
        error(None),
        RunError::Input(InputError::Missing("SPACE_WEATHER"))
    );
    assert_eq!(
        error(Some(&[0xff, 0xfe])),
        RunError::Input(InputError::NotText("SPACE_WEATHER"))
    );
    assert_eq!(error(Some(b"")), unreadable(None));
    let rows = feed();
    let lines: Vec<&str> = rows.lines().collect();
    assert_eq!(error(Some(lines[0].as_bytes())), unreadable(None));
    let edited = |k: usize, line: &str| {
        let mut l = lines.clone();
        l[k] = line;
        l.join("\n")
    };
    let short = lines[5].rsplit_once(',').unwrap().0;
    let short = short
        .rsplit_once(',')
        .unwrap()
        .0
        .rsplit_once(',')
        .unwrap()
        .0;
    assert_eq!(
        error(Some(edited(5, short).as_bytes())),
        unreadable(Some(6))
    );
    let nan = lines[7].replacen(",150.0,", ",NaN,", 1);
    assert_ne!(nan, lines[7]);
    assert_eq!(error(Some(edited(7, &nan).as_bytes())), unreadable(Some(8)));
    // 2005-01-30's row dated 02-30.
    let bad_date = lines[30].replacen("2005-01-30", "2005-02-30", 1);
    assert_ne!(bad_date, lines[30]);
    assert_eq!(
        error(Some(edited(30, &bad_date).as_bytes())),
        unreadable(Some(31))
    );
    let mut gap = lines.clone();
    gap.remove(40);
    assert_eq!(error(Some(gap.join("\n").as_bytes())), unreadable(Some(41)));

    // Forecast rows, one a day later than the next, do not break the history.
    let last = days_from_civil(2005, 6, 30);
    let with_forecast = format!("{rows}{}\n{MONTHLY}\n", row(last + 1, "PRD", 7));
    let study = run(&s, Some(with_forecast.as_bytes())).unwrap();
    let plain = run(&s, Some(rows.as_bytes())).unwrap();
    assert_eq!(study.outputs, plain.outputs);
    let entry = InputRecord {
        role: "SPACE_WEATHER",
        format: "CELESTRAK_SW_CSV",
        sha256: sha256(with_forecast.as_bytes()),
        first_day: (2005, 1, 1),
        last_day: (2005, 7, 3),
        last_observed_day: Some((2005, 6, 30)),
    };
    assert_eq!(study.record.inputs, [entry]);
    let data = DataFiles {
        space_weather: Some(with_forecast.as_bytes()),
        catalogue: None,
    };
    assert_eq!(
        study.record.check_data(&s, &Inputs::default(), &data),
        Ok(())
    );
    assert_eq!(
        study.record.check(&s, &Inputs::default()),
        Err(RecordMismatch::Input("SPACE_WEATHER"))
    );
    let text = write_results(&study);
    assert!(text.contains("\nINPUT_START\nROLE = SPACE_WEATHER\nFORMAT = CELESTRAK_SW_CSV\n"));
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gates: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("GATE = "))
        .collect();
    assert_eq!(gates.len(), 9);
    assert!(gates.iter().all(|g| root.join(g).is_file()), "{gates:?}");

    // The toy cycle reads no file: one given is refused as unused.
    assert_eq!(
        run(&cycle_scenario(), Some(rows.as_bytes())).unwrap_err(),
        RunError::Input(InputError::Unused("SPACE_WEATHER"))
    );
}
