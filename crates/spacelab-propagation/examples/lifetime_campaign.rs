//! One worker of `tools/lifetime-campaign.py`: fits a ballistic coefficient to an observed decay, then
//! runs each driver scenario of an object through [`spacelab_propagation::lifetime::lifetime`].
//!
//! Usage: `lifetime_campaign SW-All.csv [tolerance] [--field FIELD] [--lyman-alpha PATH] [--whole-history] < jobs`.
//! A job is one tab-separated line:
//!
//! ```text
//! id  model  t_h  a e i raan argp M  t0  a e i raan argp M  horizon_s  members
//! ```
//!
//! Elements are mean, metres and radians; times are Unix seconds. The first state starts the fit, the
//! second the prediction; `t_h` written `B=value` gives the coefficient instead, and the first state is
//! not read. `model` is `sdtm` or `msis`. `members` is `;`-separated: `O` observed, `P` persistence of
//! the epoch, `Q:days` persistence of that long before it, `A:shift_days:ratio:tau_s`, or `T:step_s` for a trace of `a` under the measured indices.
//! The output is `id member B seconds`, with `seconds` empty for a survivor and `nan` for a run that
//! broke down; a trace prints `id T:seconds B a`.
//!
//! `lifetime_campaign --conformal alpha < scores` prints the conformal radius of one score per line, or
//! `inf` when the calibration set is too small for that `alpha`.
//!
//! **Another field.** `--field FIELD` reads the `sdtm` model's field from a file as
//! `tools/evaluate-sdtm.py export` writes it, through the checked constructors, in place of the
//! shipped [`FIELD`]; its storm state runs over the shipped `HISTORY` (a candidate's over the whole
//! feed, `DriverHistory::for_candidate`), and it is read inside the shipped envelope, so that two fields switch to NRLMSISE-00 at the same place. `lifetime_campaign --write-field`
//! prints the shipped field in that format, so the baseline enters a comparison by the same reader as any
//! rival: its cooling state's steps and flux-scaled nitric-oxide time (R1) as the candidate keys
//! `substeps` and `nitric_flux_exponent`. `--check-field` reads that text back and asserts that it
//! rebuilds the shipped field, bit for bit, and names no other candidate term.
//!
//! **A candidate of Ф23.AA's batch.** A field file may add the keys of a candidate form
//! (`spacelab_propagation::sdtm_candidate`, `docs/sdtm-selection-ledger.md` R4): `substeps`,
//! `nitric_flux_exponent`, `flux_memory_s`, `excess_window_days`, `storm_kelvin` (four numbers, and then
//! no `gain_exponent`), `weimer_floor_k`, `sigma_flux_exponent` and `lyman_alpha`; R2 W4's `helium` (five
//! numbers) and `sigma_temperature_exponent` (`docs/sdtm-selection-ledger.md` R13). The worker then runs the
//! form's storm state and flux over the same history; `--lyman-alpha PATH` is LISIRD's composite
//! (`composite_lyman_alpha.csv`), which the last key reads.
//! `lifetime_campaign --check-export FIELD FIXTURE SW-All.csv [--lyman-alpha PATH] [--whole-history]` holds
//! such a field to the generator's own values at the 64 rows `tools/evaluate-sdtm.py export` wrote
//! beside it: the field alone on the generator's drivers, and the field on the drivers this worker
//! builds from the feed.
//! It shows, on the same rows, that a defect planted in each of the form's terms is refused.
//!
//! **Every field over the whole feed.** `--whole-history` runs every form's storm state once over the
//! whole feed from its first interval, [`CandidateForm::SHIPPED`]'s too, as
//! `DriverHistory::for_candidate` runs a form that moves the state. B4's sphere arm and R1's lifetime
//! row read every field so (`docs/sdtm-selection-ledger.md` R6): a difference between two fields is
//! then the fields', not their histories'. At the shipped form it is the shipped response started at
//! the feed's first interval, bit for bit. Without the flag the shipped form keeps the shipped
//! `HISTORY` window and the worker is the shipped one. With it, `--check-export` also holds the
//! worker's own history to the generator at the fixture's rows.

#![allow(clippy::expect_used)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::BufRead;

use spacelab_propagation::Tolerance;
use spacelab_propagation::dsst::drag::DsstAtmosphericDrag;
use spacelab_propagation::dsst::zonal::DsstZonal;
use spacelab_propagation::lifetime::{
    DEFAULT_REENTRY_ALTITUDE, DecayModel, Lifetime, lifetime, propagate_decay,
};
use spacelab_propagation::lifetime_drivers::{
    DriverHistory, SCENARIO_TOLERANCE, Scenario, ScenarioAtmosphere, conformal_radius,
    decay_envelope,
};
use spacelab_propagation::sdtm::coefficients::{ENVELOPE, FIELD, HARMONICS, HISTORY};
use spacelab_propagation::sdtm::{
    DRIVERS, Envelope, FluxExcess, NitricFlux, NitricOxideCooling, SdtmDrivers, SdtmPoint,
    StormGain, StormResponse, Thermosphere,
};
use spacelab_propagation::sdtm_candidate::{
    CandidateForm, DailySeries, TwoScaleExcess, WeimerLoss,
};
use spacelab_propagation::space_weather::{SpaceWeatherDay, parse_space_weather};

/// EGM2008, tide-free: `earth_gravity_constant`, `radius` and the fully normalised `C̄ₙ₀` of degrees
/// 2–6 from its `egm2008.dat` header and table, as printed.
const MU: f64 = 3.986_004_415e14;
const RE: f64 = 6_378_136.3;
const C_BAR: [f64; 5] = [
    -0.484_165_143_790_815e-3,
    0.957_161_207_093_473e-6,
    0.539_965_866_638_991e-6,
    0.686_702_913_736_681e-7,
    -0.149_953_927_978_527e-6,
];
const BODY_RADIUS: f64 = 6_378_137.0;
/// The drivers' own grid: a scan stops there anyway.
const CHUNK: f64 = 10_800.0;
/// The fit's stop: the miss in the mean `a`, m.
const FIT_MISS: f64 = 0.1;
/// The fit's other stop: the width of its bracket in `ln B`.
const FIT_WIDTH: f64 = 7.0e-5;
/// The most propagations one fit may take; halving alone would reach `FIT_WIDTH` in 18.
const FIT_PROPAGATIONS: usize = 24;
/// Ten minutes: a GCAT decay time with no hour in it is good to half a day.
const TOLERANCE: f64 = 600.0;
static DECAY_ENVELOPE: Envelope = decay_envelope(&ENVELOPE);
/// The one-number keys of a field file, in the order [`field_text`] writes them.
const FIELD_KEYS: [&str; 7] = [
    "sigma",
    "boundary_scale",
    "heating_s",
    "nitric_oxide_s",
    "saturation",
    "excess_scale",
    "gain_exponent",
];
/// The one-number keys a candidate of Ф23.AA's batch adds (`sdtm_candidate::CandidateForm`).
const CANDIDATE_KEYS: [&str; 8] = [
    "substeps",
    "nitric_flux_exponent",
    "flux_memory_s",
    "excess_window_days",
    "weimer_floor_k",
    "sigma_flux_exponent",
    "lyman_alpha",
    "sigma_temperature_exponent",
];
/// The storm-state warm-up of `--check-export` for the shipped form, 3-hourly intervals: the 120 days the
/// fit runs its state from (`tools/fit-sdtm-corpus.py`, `CorpusModel.first`), as `blind_rows` runs it. A
/// candidate's state runs over the whole feed, so for it this sets only the table's first day.
const CHECK_WARMUP: usize = 120 * 8;
/// The rows `--check-export` needs at the least of the 64 the export writes.
const CHECK_ROWS: usize = 32;
/// `--check-export`'s tolerances, relative: `T∞` and `ρ` as `orbit_prediction --check-field` and
/// `tests/sdtm_reference.rs` hold the frozen field, and the drivers.
const TOLERANCE_T: f64 = 1e-12;
const TOLERANCE_RHO: f64 = 1e-11;
const TOLERANCE_DRIVER: f64 = 1e-12;

/// A field file's text as `tools/evaluate-sdtm.py export` writes it, through the checked constructors,
/// and the candidate form its keys name; `path` names it in a refusal.
///
/// The satellites' log scales (`scale_*`) are read past: a lifetime reads a field at its own level, as
/// it reads the shipped one. Any other key is refused. A solar-wind field's `share` and knots would
/// need the hourly drive, which this worker does not run, and an unknown key would be a form this
/// reader does not build: either would otherwise be scored as another field than the file holds.
/// `gain_exponent` is there exactly when `storm_kelvin` is not, and a kelvin field holds no storm
/// coefficient, since its storm is out of the exponent.
fn parse_field(text: &str, path: &str) -> (Thermosphere<HARMONICS>, CandidateForm) {
    let mut value = HashMap::new();
    let mut rows = Vec::new();
    let mut kelvin = None;
    let mut helium = None;
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let mut cells = line.split_whitespace();
        let key = cells.next().expect("a key");
        let numbers: Vec<f64> = cells
            .map(|c| c.parse().unwrap_or_else(|_| panic!("{path}: {line:?}")))
            .collect();
        if key == "coefficients" {
            let row: [f64; HARMONICS] = numbers
                .try_into()
                .unwrap_or_else(|_| panic!("{path}: a coefficient row is {HARMONICS} numbers"));
            rows.push(row);
        } else if key == "storm_kelvin" {
            let theta: [f64; 4] = numbers
                .try_into()
                .unwrap_or_else(|_| panic!("{path}: storm_kelvin is four numbers"));
            assert!(kelvin.replace(theta).is_none(), "{path}: {key} twice");
        } else if key == "helium" {
            let h: [f64; 5] = numbers
                .try_into()
                .unwrap_or_else(|_| panic!("{path}: helium is five numbers"));
            assert!(helium.replace(h).is_none(), "{path}: {key} twice");
        } else if FIELD_KEYS.contains(&key) || CANDIDATE_KEYS.contains(&key) {
            let [number] = numbers[..] else {
                panic!("{path}: {key} is one number");
            };
            assert!(value.insert(key, number).is_none(), "{path}: {key} twice");
        } else if !key.starts_with("scale_") {
            panic!("{path}: {key} is not a key of the 3-hourly field");
        }
    }
    let coefficients: [[f64; HARMONICS]; DRIVERS] = rows
        .try_into()
        .unwrap_or_else(|_| panic!("{path}: one coefficient row per driver"));
    let get = |k: &str| *value.get(k).unwrap_or_else(|| panic!("{path}: no {k}"));
    let optional = |k: &str| value.get(k).copied();
    let form = candidate_form(
        &optional,
        &coefficients,
        kelvin,
        helium,
        get("excess_scale"),
        path,
    );
    let gain = optional("gain_exponent");
    assert!(
        gain.is_some() != form.kelvin.is_some(),
        "{path}: gain_exponent is there exactly when storm_kelvin is not"
    );
    if form.kelvin.is_some() {
        assert!(
            coefficients[4..8].iter().flatten().all(|&c| c == 0.0),
            "{path}: a kelvin field holds no storm coefficient"
        );
    }
    let field = Thermosphere::from_coefficients(
        coefficients,
        get("sigma"),
        get("boundary_scale"),
        StormResponse::Cooling(NitricOxideCooling {
            heating: get("heating_s"),
            nitric_oxide: get("nitric_oxide_s"),
            saturation: get("saturation"),
            nitric_flux: NitricFlux::Constant,
            substeps: 1,
        }),
    )
    // The two-scale form saturates the fast part itself, so its field's own excess stays linear.
    .and_then(|f| {
        if form.two_scale.is_some() {
            Some(f)
        } else {
            f.with_flux_excess(FluxExcess::Saturated {
                scale: get("excess_scale"),
            })
        }
    })
    .and_then(|f| match gain {
        Some(exponent) => f.with_storm_gain(StormGain::FluxPower { exponent }),
        None => Some(f),
    })
    .unwrap_or_else(|| panic!("{path}: not a usable field"));
    (field, form)
}

/// The candidate form a field file's keys name, [`CandidateForm::SHIPPED`] for none.
fn candidate_form(
    optional: &dyn Fn(&str) -> Option<f64>,
    coefficients: &[[f64; HARMONICS]; DRIVERS],
    kelvin: Option<[f64; 4]>,
    helium: Option<[f64; 5]>,
    excess_scale: f64,
    path: &str,
) -> CandidateForm {
    let substeps = optional("substeps").map(|k| {
        assert!(
            k.fract() == 0.0 && (1.0..=64.0).contains(&k),
            "{path}: substeps is a whole number from 1 to 64"
        );
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number from 1 to 64, checked above"
        )]
        let k = k as u32;
        k
    });
    let lyman_alpha = optional("lyman_alpha").is_some_and(|flag| {
        assert!(
            flag.to_bits() == 1.0_f64.to_bits(),
            "{path}: lyman_alpha is 1"
        );
        true
    });
    let form = CandidateForm {
        substeps,
        nitric_flux_exponent: optional("nitric_flux_exponent"),
        flux_memory: optional("flux_memory_s"),
        two_scale: optional("excess_window_days").map(|window_days| TwoScaleExcess {
            window_days,
            scale: excess_scale,
        }),
        kelvin,
        weimer: optional("weimer_floor_k").map(|floor| WeimerLoss {
            quiet: [coefficients[0][0], coefficients[1][0], coefficients[2][0]],
            floor,
        }),
        sigma_flux_exponent: optional("sigma_flux_exponent"),
        lyman_alpha,
        helium,
        sigma_temperature_exponent: optional("sigma_temperature_exponent"),
    };
    assert!(
        form.usable::<HARMONICS>(),
        "{path}: the candidate keys name no form"
    );
    form
}

/// `field` in [`parse_field`]'s format, every number as `write` writes it: [`shortest`] for a file.
/// A nitric-oxide time scaled by the flux and more than one step are written as the candidate keys
/// `nitric_flux_exponent` and `substeps`, which [`CandidateForm::cooling`] puts back.
fn field_text(field: &Thermosphere<HARMONICS>, write: fn(f64) -> String) -> String {
    let StormResponse::Cooling(cooling) = field.storm() else {
        panic!("the format holds the nitric-oxide cooling state only");
    };
    let FluxExcess::Saturated { scale } = field.flux_excess() else {
        panic!("the format holds the saturated flux excess only");
    };
    let StormGain::FluxPower { exponent } = field.storm_gain() else {
        panic!("the format holds the flux-power storm gain only");
    };
    let numbers = [
        field.sigma(),
        field.boundary_scale(),
        cooling.heating,
        cooling.nitric_oxide,
        cooling.saturation,
        *scale,
        *exponent,
    ];
    let mut text = String::from(
        "# SDTM-1's shipped field (`coefficients::FIELD`), written by lifetime_campaign --write-field.\n",
    );
    for (key, number) in FIELD_KEYS.iter().zip(numbers) {
        writeln!(text, "{key} {}", write(number)).expect("a string takes text");
    }
    if cooling.substeps != 1 {
        writeln!(text, "substeps {}", cooling.substeps).expect("a string takes text");
    }
    if let NitricFlux::Power { exponent } = cooling.nitric_flux {
        writeln!(text, "nitric_flux_exponent {}", write(exponent)).expect("a string takes text");
    }
    for row in field.coefficients() {
        let cells: Vec<String> = row.iter().copied().map(write).collect();
        writeln!(text, "coefficients {}", cells.join(" ")).expect("a string takes text");
    }
    text
}

/// The shortest text that reads back as `x` exactly.
fn shortest(x: f64) -> String {
    format!("{x:e}")
}

fn equinoctial(elements: &[f64]) -> [f64; 6] {
    let [a, e, i, raan, argp, mean_anomaly] = elements else {
        panic!("six elements");
    };
    let longitude = raan + argp;
    let half = (i / 2.0).tan();
    [
        *a,
        e * longitude.cos(),
        e * longitude.sin(),
        half * raan.cos(),
        half * raan.sin(),
        mean_anomaly + longitude,
    ]
}

struct Runner<'a> {
    zonal: &'a DsstZonal,
    history: &'a DriverHistory,
    /// The `sdtm` model's field, or `None` for NRLMSISE-00.
    field: Option<&'a Thermosphere<HARMONICS>>,
    tolerance: Tolerance,
}

impl Runner<'_> {
    fn model(&self, b: f64) -> DecayModel<'_> {
        DecayModel {
            zonal: self.zonal,
            drag: DsstAtmosphericDrag::new(1.0, b, MU),
            mu: MU,
            body_radius: BODY_RADIUS,
            reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
        }
    }

    fn atmosphere(&self, scenario: Scenario, epoch: f64) -> ScenarioAtmosphere<'_, HARMONICS> {
        ScenarioAtmosphere {
            history: self.history,
            scenario,
            epoch,
            field: self.field.map(|field| (field, &DECAY_ENVELOPE)),
            tolerance: self.tolerance,
        }
    }

    /// How far `b` takes the mean `a` down from `start` within `span` under the measured indices.
    fn fall(&self, b: f64, start: [f64; 6], epoch: f64, span: f64) -> Option<f64> {
        let atmosphere = self.atmosphere(Scenario::Observed, epoch);
        propagate_decay(&self.model(b), &atmosphere, start, 0.0, span)
            .ok()
            .map(|end| start[0] - end[0])
    }

    /// Prints the mean `a` every `step` under the measured indices, as `id T:seconds B a`.
    fn trace(&self, cells: &[&str], b: f64, start: [f64; 6], epoch: f64, span: f64, step: f64) {
        let model = self.model(b);
        let atmosphere = self.atmosphere(Scenario::Observed, epoch);
        let (mut t, mut y) = (0.0, start);
        println!("{}\tT:{t}\t{b:e}\t{}", cells[0], y[0]);
        while t < span {
            let next = (t + step).min(span);
            let Ok(end) = propagate_decay(&model, &atmosphere, y, t, next) else {
                return;
            };
            (t, y) = (next, end);
            println!("{}\tT:{t}\t{b:e}\t{}", cells[0], y[0]);
        }
    }

    /// The `B` in `[1e-4, 1]` that takes `start` to the observed `target` semi-major axis.
    ///
    /// The fall is nearly proportional to `B`, so a secant in `(ln B, ln fall)` needs a handful of
    /// propagations, each as long as the fit window; bisection took twenty. It is kept inside a
    /// bracket, and a step leaving the bracket halves it instead. `FIT_MISS` is far inside the noise
    /// of a semi-major axis read from element sets.
    fn fit(&self, start: [f64; 6], epoch: f64, span: f64, target: f64) -> Option<f64> {
        let wanted = start[0] - target;
        if wanted <= 0.0 {
            return None;
        }
        let (bottom, top) = (libm::log(1.0e-4), 0.0);
        let (mut lo, mut hi) = (bottom, top);
        let mut x = libm::log(0.01);
        let mut last: Option<(f64, f64)> = None;
        for _ in 0..FIT_PROPAGATIONS {
            let Some(fall) = self.fall(libm::exp(x), start, epoch, span) else {
                hi = x;
                x = f64::midpoint(lo, hi);
                last = None;
                continue;
            };
            if (fall - wanted).abs() < FIT_MISS {
                return Some(libm::exp(x));
            }
            if fall > wanted {
                hi = x;
            } else {
                lo = x;
            }
            if hi - lo < FIT_WIDTH {
                break;
            }
            let y = libm::log(fall.max(FIT_MISS));
            let slope = last.map_or(1.0, |(x0, y0)| (y - y0) / (x - x0));
            let next = x + (libm::log(wanted) - y) / slope;
            last = Some((x, y));
            x = if next > lo && next < hi {
                next
            } else {
                f64::midpoint(lo, hi)
            };
        }
        // A bracket still on an end of the range never held the answer.
        (lo > bottom && hi < top && hi - lo < FIT_WIDTH).then(|| libm::exp(f64::midpoint(lo, hi)))
    }
}

fn scenario(spec: &str, runner: &Runner<'_>, epoch: f64) -> Option<Scenario> {
    match spec.split(':').collect::<Vec<_>>().as_slice() {
        ["O"] => Some(Scenario::Observed),
        ["P"] => Some(Scenario::Persistence(runner.history.state(epoch))),
        ["Q", days] => {
            let days: f64 = days.parse().ok()?;
            Some(Scenario::Persistence(
                runner.history.state(epoch - days * 86_400.0),
            ))
        }
        ["A", shift, ratio, tau] => Some(Scenario::Analog {
            shift_days: shift.parse().ok()?,
            ratio: ratio.parse().ok()?,
            tau: tau.parse().ok()?,
        }),
        _ => None,
    }
}

fn conformal(alpha: f64) {
    let scores: Vec<f64> = std::io::stdin()
        .lock()
        .lines()
        .map(|line| line.expect("a score").parse().expect("a number"))
        .collect();
    println!(
        "{}",
        conformal_radius(&scores, alpha).unwrap_or(f64::INFINITY)
    );
}

/// `field` with `form`'s steps and nitric-oxide time put back into its cooling state: the shipped
/// field a file of [`field_text`] describes.
fn with_form(
    field: &Thermosphere<HARMONICS>,
    form: &CandidateForm,
) -> Option<Thermosphere<HARMONICS>> {
    let StormResponse::Cooling(cooling) = field.storm() else {
        return None;
    };
    Thermosphere::from_coefficients(
        *field.coefficients(),
        field.sigma(),
        field.boundary_scale(),
        StormResponse::Cooling(form.cooling(cooling)),
    )
    .and_then(|f| f.with_flux_excess(*field.flux_excess()))
    .and_then(|f| f.with_storm_gain(*field.storm_gain()))
}

fn check_field() {
    let (field, form) = parse_field(&field_text(&FIELD, shortest), "--write-field");
    // Only the two terms the shipped cooling state carries may come back as candidate keys.
    let rest = CandidateForm {
        substeps: None,
        nitric_flux_exponent: None,
        ..form
    };
    assert!(
        rest == CandidateForm::SHIPPED && with_form(&field, &form) == Some(FIELD),
        "the shipped field does not read back from its own text"
    );
    // The planted defect the check must see: the same field written to six digits.
    let rounded = field_text(&FIELD, |x| format!("{x:.5e}"));
    assert!(
        parse_field(&rounded, "six digits").0 != FIELD,
        "the check does not tell the field from its text at six digits"
    );
    println!(
        "the shipped field reads back from its text bit for bit, and not from it at six digits"
    );
}

/// The field `--field PATH` names and its candidate form, taken out of `args`, or the shipped one.
fn field_argument(args: &mut Vec<String>) -> (Thermosphere<HARMONICS>, CandidateForm) {
    let Some(path) = take_option(args, "--field") else {
        return (FIELD, CandidateForm::SHIPPED);
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    parse_field(&text, &path)
}

/// Whether `flag` is in `args`, taken out of them.
fn take_flag(args: &mut Vec<String>, flag: &str) -> bool {
    let before = args.len();
    args.retain(|a| a != flag);
    args.len() < before
}

/// The value after `flag`, both taken out of `args`.
fn take_option(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let k = args.iter().position(|a| a == flag)?;
    let value = args
        .get(k + 1)
        .unwrap_or_else(|| panic!("a value after {flag}"))
        .clone();
    args.drain(k..=k + 1);
    Some(value)
}

/// LISIRD's composite Lyman-α (`composite_lyman_alpha.csv`): its first column days since
/// 1947-01-01T12:00, whole by the noon, and its second the irradiance. The series starts at the file's
/// first day, as the generator's does (`fit-sdtm-corpus.py`, `lyman_alpha_flux`); a later day it lacks
/// is `NaN`.
fn read_lyman_alpha(path: &str) -> DailySeries {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cells = text.lines().skip(1).map(|line| {
        let mut row = line.split(',');
        let mut number = || -> f64 {
            row.next()
                .and_then(|c| c.trim().parse().ok())
                .unwrap_or_else(|| panic!("{path}: {line:?}"))
        };
        let since = number();
        assert!(
            since.fract() == 0.0,
            "{path}: a day not at noon in {line:?}"
        );
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number of days since 1947, checked above and below"
        )]
        let at = since as usize;
        assert!(since >= 0.0, "{path}: a day before 1947 in {line:?}");
        (at, number())
    });
    let mut first = None;
    let mut values = Vec::new();
    for (at, value) in cells {
        let start = *first.get_or_insert(at);
        assert!(at >= start + values.len(), "{path}: days in order");
        values.resize(at - start, f64::NAN);
        values.push(value);
    }
    DailySeries {
        epoch: (1947, 1, 1),
        first: first.map_or(0, |at| i64::try_from(at).expect("a day number")),
        values,
    }
}

/// The history the worker reads `field` over: the shipped one's, or its candidate's. `whole_history`
/// runs every form's storm state over the whole feed, the shipped one's too (R6).
fn field_history(
    days: &[SpaceWeatherDay],
    field: &Thermosphere<HARMONICS>,
    form: &CandidateForm,
    warmup: usize,
    lyman: Option<&DailySeries>,
    whole_history: bool,
) -> DriverHistory {
    if *form == CandidateForm::SHIPPED && !whole_history {
        DriverHistory::from_days(days, field.storm(), warmup).expect("a contiguous feed")
    } else {
        assert!(
            !form.lyman_alpha || lyman.is_some(),
            "the Lyman-α arm needs --lyman-alpha"
        );
        DriverHistory::for_candidate(days, field.storm(), form, warmup, lyman, whole_history)
            .expect("a contiguous feed, and a cooling field for a form that moves its storm state")
    }
}

/// One row of an export's fixture: the point, the generator's drivers and two-scale slow part, its
/// `T∞` and `ρ`, and the row's Unix time.
struct ExportRow {
    point: SdtmPoint,
    drivers: SdtmDrivers,
    shift: f64,
    t_inf: f64,
    rho: f64,
    unix: f64,
}

fn read_fixture(path: &str) -> Vec<ExportRow> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let f: Vec<f64> = line
                .split(',')
                .map(|v| v.parse().unwrap_or_else(|_| panic!("{path}: {line:?}")))
                .collect();
            let [
                altitude,
                latitude,
                local_solar_time,
                day_of_year,
                f107,
                f107a,
                storm,
                t_inf,
                rho,
                shift,
                unix,
            ] = f[..]
            else {
                panic!("{path}: eleven columns, as tools/evaluate-sdtm.py export writes them");
            };
            ExportRow {
                point: SdtmPoint {
                    altitude,
                    latitude,
                    local_solar_time,
                    day_of_year,
                },
                drivers: SdtmDrivers { f107, f107a, storm },
                shift,
                t_inf,
                rho,
                unix,
            }
        })
        .collect()
}

/// The worst relative errors over `rows`: `T∞` and `ρ` of the field alone on the generator's drivers,
/// then the storm state, the flux it reads, the slow part (against the 81-day flux) and `T∞` and `ρ`
/// on the drivers `history` builds.
fn worst_errors(
    rows: &[ExportRow],
    field: &Thermosphere<HARMONICS>,
    form: &CandidateForm,
    history: &DriverHistory,
) -> [f64; 7] {
    let relative = |a: f64, b: f64| ((a - b) / b).abs();
    let mut worst = [0.0_f64; 7];
    for row in rows {
        let (drivers, shift) = history.state(row.unix).sdtm_drivers();
        let storm_scale = row.drivers.storm.abs().max(1.0);
        let errors = [
            relative(
                form.exospheric_temperature(field, &row.point, &row.drivers, row.shift),
                row.t_inf,
            ),
            relative(
                form.density(field, &row.point, &row.drivers, row.shift),
                row.rho,
            ),
            (drivers.storm - row.drivers.storm).abs() / storm_scale,
            // Either flux `NaN` is the error: `max` would drop it.
            [
                relative(drivers.f107, row.drivers.f107),
                relative(drivers.f107a, row.drivers.f107a),
            ]
            .into_iter()
            .fold(0.0, |w, e| if e.is_nan() { e } else { w.max(e) }),
            (shift - row.shift).abs() / row.drivers.f107a,
            relative(
                form.exospheric_temperature(field, &row.point, &drivers, shift),
                row.t_inf,
            ),
            relative(form.density(field, &row.point, &drivers, shift), row.rho),
        ];
        for (w, e) in worst.iter_mut().zip(errors) {
            // A NaN error is the largest: `max` would drop it.
            *w = if e.is_nan() { f64::INFINITY } else { w.max(e) };
        }
    }
    worst
}

fn reproduces(worst: &[f64; 7]) -> bool {
    worst[0] < TOLERANCE_T
        && worst[1] < TOLERANCE_RHO
        && worst[2..5].iter().all(|&e| e < TOLERANCE_DRIVER)
        && worst[5] < TOLERANCE_T
        && worst[6] < TOLERANCE_RHO
}

/// Each term of `form` with a defect planted in it, by name: a sign, a constant or the term dropped.
fn planted(form: &CandidateForm) -> Vec<(&'static str, CandidateForm)> {
    let mut out = Vec::new();
    if form.substeps.is_some_and(|k| k > 1) {
        out.push((
            "one step for the sub-steps",
            // The parsed field's own step is one, and `None` keeps the shipped state's path where
            // the form has no other storm term, as the planted form took it before.
            CandidateForm {
                substeps: None,
                ..*form
            },
        ));
    }
    if let Some(kn) = form.nitric_flux_exponent {
        out.push((
            "the nitric oxide's exponent negated",
            CandidateForm {
                nitric_flux_exponent: Some(-kn),
                ..*form
            },
        ));
    }
    if let Some(tau) = form.flux_memory {
        out.push((
            "the memory's time doubled",
            CandidateForm {
                flux_memory: Some(2.0 * tau),
                ..*form
            },
        ));
    }
    if let Some(t) = form.two_scale {
        let window_days = if t.window_days > 2.0 {
            t.window_days - 1.0
        } else {
            t.window_days + 1.0
        };
        out.push((
            "the window a day off",
            CandidateForm {
                two_scale: Some(TwoScaleExcess { window_days, ..t }),
                ..*form
            },
        ));
    }
    if let Some(theta) = form.kelvin {
        out.push((
            "the kelvins' signs flipped",
            CandidateForm {
                kelvin: Some(theta.map(|x| -x)),
                weimer: None,
                ..*form
            },
        ));
    }
    if let Some(w) = form.weimer {
        out.push((
            "Weimer's floor 50 K higher",
            CandidateForm {
                weimer: Some(WeimerLoss {
                    floor: w.floor + 50.0,
                    ..w
                }),
                ..*form
            },
        ));
    }
    if let Some(p) = form.sigma_flux_exponent {
        out.push((
            "the shape's exponent negated",
            CandidateForm {
                sigma_flux_exponent: Some(-p),
                ..*form
            },
        ));
    }
    if form.lyman_alpha {
        out.push((
            "F10.7 for the Lyman-α arm",
            CandidateForm {
                lyman_alpha: false,
                ..*form
            },
        ));
    }
    planted_r13(form, &mut out);
    out
}

/// [`planted`]'s defects in R2 W4's terms (`docs/sdtm-selection-ledger.md` R13).
fn planted_r13(form: &CandidateForm, out: &mut Vec<(&'static str, CandidateForm)>) {
    if let Some(h) = form.helium {
        out.push((
            "the helium's annual terms swapped",
            CandidateForm {
                helium: Some([h[0], h[1], h[2], h[4], h[3]]),
                ..*form
            },
        ));
    }
    if let Some(q) = form.sigma_temperature_exponent {
        out.push((
            "the T∞ shape's exponent negated",
            CandidateForm {
                sigma_temperature_exponent: Some(-q),
                ..*form
            },
        ));
    }
}

/// `--check-export FIELD FIXTURE SW-All.csv`: the exported field and the history this worker builds for
/// it reproduce the generator at the fixture's rows, and a defect planted in each of its terms, or in
/// its numbers at six digits, does not.
fn check_export(args: &mut Vec<String>) {
    let lyman = take_option(args, "--lyman-alpha").map(|path| read_lyman_alpha(&path));
    let whole_history = take_flag(args, "--whole-history");
    let [field_path, fixture_path, feed_path] = &args[..] else {
        panic!(
            "usage: lifetime_campaign --check-export FIELD FIXTURE SW-All.csv [--lyman-alpha PATH] \
             [--whole-history]"
        );
    };
    let text = std::fs::read_to_string(field_path).unwrap_or_else(|e| panic!("{field_path}: {e}"));
    let (field, form) = parse_field(&text, field_path);
    let rows = read_fixture(fixture_path);
    let feed = std::fs::read_to_string(feed_path).unwrap_or_else(|e| panic!("{feed_path}: {e}"));
    let days = parse_space_weather(&feed);
    let history = |form: &CandidateForm| {
        field_history(&days, &field, form, CHECK_WARMUP, lyman.as_ref(), false)
    };
    let show = |w: &[f64; 7]| {
        format!(
            "field alone: T_inf {:.1e}, rho {:.1e}; from the feed: storm {:.1e}, flux {:.1e}, slow part {:.1e}, \
             T_inf {:.1e}, rho {:.1e}",
            w[0], w[1], w[2], w[3], w[4], w[5], w[6]
        )
    };
    let worst = worst_errors(&rows, &field, &form, &history(&form));
    println!("{field_path}: {form:?}");
    println!("{} rows: {}", rows.len(), show(&worst));
    let at_worker = worst_errors(
        &rows,
        &field,
        &form,
        &field_history(&days, &field, &form, HISTORY, lyman.as_ref(), whole_history),
    );
    if whole_history {
        println!(
            "the worker's own history over the whole feed: {}",
            show(&at_worker)
        );
        assert!(
            reproduces(&at_worker),
            "the worker's whole-feed history does not reproduce the generator"
        );
    } else {
        println!(
            "at the worker's own warm-up of {HISTORY} intervals, the storm state errs by up to {:.1e} of max(|storm|, 1 ap)",
            at_worker[2]
        );
    }
    assert!(
        rows.len() >= CHECK_ROWS && reproduces(&worst),
        "the exported field does not reproduce the generator"
    );
    let rounded = parse_field(
        &text
            .lines()
            .map(|line| {
                let mut cells = line.split_whitespace();
                let key = cells.next().unwrap_or_default();
                if line.starts_with('#') || key.starts_with("scale_") {
                    return line.to_string();
                }
                let numbers: Vec<String> = cells
                    .map(|c| {
                        c.parse::<f64>()
                            .map_or(c.to_string(), |x| format!("{x:.5e}"))
                    })
                    .collect();
                format!("{key} {}", numbers.join(" "))
            })
            .collect::<Vec<_>>()
            .join("\n"),
        "six digits",
    );
    let mut plants = vec![("its numbers at six digits", rounded.1, Some(rounded.0))];
    plants.extend(planted(&form).into_iter().map(|(name, f)| (name, f, None)));
    for (name, defect, other) in plants {
        let defect_field = other.unwrap_or(field);
        let w = worst_errors(&rows, &defect_field, &defect, &history(&defect));
        assert!(
            !reproduces(&w),
            "the check does not see {name}: {}",
            show(&w)
        );
        println!("planted, {name}: refused, {}", show(&w));
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--conformal") => {
            let alpha = args.get(1).expect("an alpha");
            conformal(alpha.parse().expect("a number"));
            return;
        }
        Some("--write-field") => {
            print!("{}", field_text(&FIELD, shortest));
            return;
        }
        Some("--check-field") => {
            check_field();
            return;
        }
        Some("--check-export") => {
            check_export(&mut args.split_off(1));
            return;
        }
        _ => {}
    }
    let (field, form) = field_argument(&mut args);
    let lyman = take_option(&mut args, "--lyman-alpha").map(|path| read_lyman_alpha(&path));
    let whole_history = take_flag(&mut args, "--whole-history");
    let path = args.first().expect(
        "usage: lifetime_campaign SW-All.csv [tolerance] [--field FIELD] [--lyman-alpha PATH] \
         [--whole-history]",
    );
    // A second argument tightens the tolerance, for the convergence check.
    let tolerance = args.get(1).map_or(SCENARIO_TOLERANCE, |text| {
        let value = text.parse().expect("a tolerance");
        Tolerance::new(value, value)
    });
    let text = std::fs::read_to_string(path).expect("the space-weather file");
    let days = parse_space_weather(&text);
    let history = field_history(&days, &field, &form, HISTORY, lyman.as_ref(), whole_history);
    let j: Vec<f64> = (2..)
        .zip(C_BAR)
        .map(|(n, c): (u32, f64)| -f64::from(2 * n + 1).sqrt() * c)
        .collect();
    let zonal = DsstZonal::from_j(MU, RE, &j).expect("a zonal field");
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("a job");
        let cells: Vec<&str> = line.split('\t').collect();
        let number = |k: usize| cells[k].parse::<f64>().expect("a number");
        let elements = |k: usize| (k..k + 6).map(number).collect::<Vec<f64>>();
        let runner = Runner {
            zonal: &zonal,
            history: &history,
            field: (cells[1] == "sdtm").then_some(&field),
            tolerance,
        };
        let t_0 = number(9);
        let initial = equinoctial(&elements(10));
        let horizon = number(16);
        let fitted = cells[2].strip_prefix("B=").map_or_else(
            || {
                let t_h = number(2);
                runner.fit(equinoctial(&elements(3)), t_h, t_0 - t_h, initial[0])
            },
            |given| given.parse().ok(),
        );
        let Some(b) = fitted else {
            println!("{}\tfit\t\tnan", cells[0]);
            continue;
        };
        for (index, spec) in cells[17].split(';').enumerate() {
            if let Some(step) = spec.strip_prefix("T:") {
                runner.trace(
                    &cells,
                    b,
                    initial,
                    t_0,
                    horizon,
                    step.parse().expect("a step"),
                );
                continue;
            }
            let scenario = scenario(spec, &runner, t_0).expect("a member");
            let atmosphere = runner.atmosphere(scenario, t_0);
            let seconds = match lifetime(
                &runner.model(b),
                &atmosphere,
                initial,
                horizon,
                CHUNK,
                TOLERANCE,
            ) {
                Ok(Lifetime::Reentry { seconds, .. }) => seconds.to_string(),
                Ok(Lifetime::Survives { .. }) => String::new(),
                Ok(Lifetime::Unresolved { .. }) | Err(_) => "nan".to_string(),
            };
            println!("{}\t{index}\t{b:e}\t{seconds}", cells[0]);
        }
    }
}
