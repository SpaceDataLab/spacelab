//! The bridges' reference for the feasibility layer: every case, run through the Rust API.
//!
//! One row a call: the bridge name of the function, a case name, the arguments and the Rust API's
//! answer or refusal. A double travels as the 16 hex digits of its bits, `0x` first; an integer in
//! decimal; a word as `s:word`; a text as `t:` and the hex of its UTF-8 bytes; an absent value as
//! `none`. An answer is `ok:` and its tokens, a refusal `err:` and the error's variant.

use core::f64::consts::{FRAC_PI_2, PI};
use std::fmt::Write as _;

use spacelab_astro::lowthrust::edelbaum_delta_v;
use spacelab_core::Vec3;
use spacelab_estimation::exposure::{
    Apsides, FluxSegment, cumulative_collision_probability, encounter_rate, expected_impacts,
    isotropic_mean_relative_speed, pc_threshold_radii, poisson_probability, radial_time_fraction,
    shell_volume, spatial_density,
};
use spacelab_propagation::delta_v::{
    DeltaV, DeltaVBudget, DeltaVError, DeltaVRate, avoidance_allowance, circular_node_rate,
    deorbit, drag_makeup, hohmann, inclination_correction, phasing, plane_spread_by_drift_orbit,
    plane_spread_by_time, semi_major_axis_correction,
};
use spacelab_propagation::eclipse::{
    CircularOrbit, beta_angle, beta_at, conical_eclipse, critical_beta, eclipse_fraction,
    eclipse_seasons,
};
use spacelab_propagation::ephemeris::AnalyticSun;
use spacelab_propagation::forces::ExponentialAtmosphere;
use spacelab_propagation::launch::J2Field;
use spacelab_propagation::lifetime::Lifetime;
use spacelab_propagation::lifetime_screening::{
    LifetimeInterval, RULES, RuleStatus, ScreeningVerdict, SemiAnalyticModel, Undetermined,
    assessment_percentile, king_hele_rates, screen, semi_analytic_lifetime,
};
use spacelab_propagation::power::{
    Battery, PanelAttitude, PowerInput, Shadow, SolarArray, eclipse_half_angles,
    illuminated_cosine, mean_cosine, power_budget, solar_irradiance,
};
use spacelab_propagation::thermal::{
    Exposure, Faces, Node, Radiator, absorbed_flux, mean_absorbed_flux, plate_view_factor,
    radiator_area, radiator_area_at, thermal_balance,
};
use spacelab_sensors::design::DesignError;
use spacelab_sensors::design::optical::{
    DetectorNoise, MtfChain, Radiometry, box_mtf, diffraction_cutoff, diffraction_mtf, giqe5_niirs,
    giqe5_weighted_gsd, giqe5_weighted_rer, ground_displacement, ground_sample_distance,
    imaging_snr, jitter_mtf, signal_electrons, swath,
};
use spacelab_sensors::design::sar::{
    PulseTiming, SarRadar, Snr, Timing, azimuth_resolution, distributed_target_snr,
    doppler_bandwidth, ground_range_resolution, nesz, slant_range_resolution,
};

/// One token of a row.
#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    /// A double, by its bits.
    F(f64),
    /// A count, an index or a tag.
    I(u64),
    /// A word.
    S(String),
    /// A text, carried as the hex of its bytes.
    T(String),
    /// An absent value.
    None,
}

impl Tok {
    pub fn word(w: &str) -> Self {
        Self::S(w.to_owned())
    }

    pub fn render(&self) -> String {
        match self {
            Self::F(x) => format!("0x{:016x}", x.to_bits()),
            Self::I(n) => n.to_string(),
            Self::S(w) => format!("s:{w}"),
            Self::T(t) => {
                let mut out = String::from("t:");
                for b in t.bytes() {
                    write!(out, "{b:02x}").expect("a String takes any write");
                }
                out
            }
            Self::None => "none".to_owned(),
        }
    }

    pub fn parse(text: &str) -> Self {
        if let Some(hex) = text.strip_prefix("0x") {
            Self::F(f64::from_bits(
                u64::from_str_radix(hex, 16).expect("16 hex digits"),
            ))
        } else if let Some(word) = text.strip_prefix("s:") {
            Self::word(word)
        } else if let Some(hex) = text.strip_prefix("t:") {
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex bytes"))
                .collect();
            Self::T(String::from_utf8(bytes).expect("UTF-8"))
        } else if text == "none" {
            Self::None
        } else {
            Self::I(text.parse().expect("a decimal integer"))
        }
    }

    pub fn f(&self) -> f64 {
        match self {
            Self::F(x) => *x,
            other => panic!("{other:?} is not a double"),
        }
    }

    pub fn i(&self) -> u64 {
        match self {
            Self::I(n) => *n,
            other => panic!("{other:?} is not an integer"),
        }
    }

    pub fn s(&self) -> &str {
        match self {
            Self::S(w) => w,
            other => panic!("{other:?} is not a word"),
        }
    }
}

/// One call: the function, the case, the arguments and the answer or the refusal's variant.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub function: String,
    pub case: String,
    pub args: Vec<Tok>,
    pub result: Result<Vec<Tok>, String>,
}

impl Row {
    pub fn render(&self) -> String {
        let args: Vec<String> = self.args.iter().map(Tok::render).collect();
        let result = match &self.result {
            Ok(toks) => format!(
                "ok:{}",
                toks.iter().map(Tok::render).collect::<Vec<_>>().join(",")
            ),
            Err(variant) => format!("err:{variant}"),
        };
        format!(
            "{}\t{}\t{}\t{result}",
            self.function,
            self.case,
            args.join(",")
        )
    }

    pub fn parse(line: &str) -> Self {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 4, "a row has four fields: {line}");
        let tokens = |s: &str| -> Vec<Tok> {
            if s.is_empty() {
                Vec::new()
            } else {
                s.split(',').map(Tok::parse).collect()
            }
        };
        let result = if let Some(ok) = f[3].strip_prefix("ok:") {
            Ok(tokens(ok))
        } else {
            Err(f[3].strip_prefix("err:").expect("ok: or err:").to_owned())
        };
        Self {
            function: f[0].to_owned(),
            case: f[1].to_owned(),
            args: tokens(f[2]),
            result,
        }
    }
}

/// The variant of an error, as its `Debug` names it, without its fields.
fn variant(e: &impl core::fmt::Debug) -> String {
    let text = format!("{e:?}");
    text.split(['(', ' ', '{'])
        .next()
        .expect("a Debug text")
        .to_owned()
}

fn fl(values: &[f64]) -> Vec<Tok> {
    values.iter().map(|&x| Tok::F(x)).collect()
}

const RE: f64 = 6_378_137.0;
const MU: f64 = 3.986_004_418e14;
const AU: f64 = 1.495_978_707e11;
const J2: f64 = 1.082_626_68e-3;
const YEAR: f64 = 365.25 * 86_400.0;

/// A thermal exposure's varying fields: orbit radius, β, shadow, normal, faces, emittance,
/// absorptance, drawn off.
type Expo = (f64, f64, &'static str, [f64; 3], u64, f64, f64, f64);
/// A Δv item: kind, value, seconds, margin.
type Item = (&'static str, f64, f64, f64);

/// The rows, in the order the file holds them.
#[expect(
    clippy::too_many_lines,
    reason = "one table of cases, read top to bottom"
)]
#[expect(
    clippy::approx_constant,
    reason = "a look angle typed to four digits, as a user gives it, not π/6"
)]
pub fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    let mut push =
        |function: &str, case: &str, args: Vec<Tok>, result: Result<Vec<Tok>, String>| {
            rows.push(Row {
                function: function.to_owned(),
                case: case.to_owned(),
                args,
                result,
            });
        };
    let r550 = RE + 550e3;
    let r700 = RE + 700e3;

    // ── Eclipse (Ф31.G) ──
    for (case, raan, inc, sun) in [
        ("tilted", 0.3, 0.9, [1e11, 5e10, -2e10]),
        ("polar-normal", 0.0, FRAC_PI_2, [0.0, -1.0, 0.0]),
        ("retrograde", 2.0, 2.5, [-1.0, 0.2, 0.4]),
        ("inclination-past-pi", 0.3, 3.5, [1.0, 0.0, 0.0]),
        ("raan-nan", f64::NAN, 0.9, [1.0, 0.0, 0.0]),
        ("sun-origin", 0.3, 0.9, [0.0, 0.0, 0.0]),
        ("sun-infinite", 0.3, 0.9, [f64::INFINITY, 0.0, 0.0]),
    ] {
        let r = beta_angle(raan, inc, sun);
        push(
            "beta_angle",
            case,
            fl(&[raan, inc, sun[0], sun[1], sun[2]]),
            r.map(|b| fl(&[b])).map_err(|e| variant(&e)),
        );
    }
    for (case, r, body) in [
        ("700-km", r700, RE),
        ("twice-the-body", 2.0, 1.0),
        ("on-the-surface", RE, RE),
        ("no-body", 1.0, 0.0),
        ("radius-nan", f64::NAN, RE),
    ] {
        push(
            "critical_beta",
            case,
            fl(&[r, body]),
            critical_beta(r, body)
                .map(|b| fl(&[b]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, r, body, beta) in [
        ("700-km-noon", r700, RE, 0.0),
        ("700-km-half", r700, RE, 0.5),
        ("700-km-full-sun", r700, RE, 1.2),
        ("700-km-negative", r700, RE, -0.3),
        ("beta-past-half-pi", r700, RE, 2.0),
        ("below-the-body", RE - 1.0, RE, 0.0),
    ] {
        push(
            "eclipse_fraction",
            case,
            fl(&[r, body, beta]),
            eclipse_fraction(r, body, beta)
                .map(|f| fl(&[f]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, r, body, d, beta) in [
        ("noon", r700, RE, AU, 0.0),
        ("near-the-onset", r700, RE, AU, 1.12),
        ("mid", r700, RE, AU, 0.7),
        ("sun-too-close", r700, RE, 1e8, 0.0),
        ("beta-nan", r700, RE, AU, f64::NAN),
    ] {
        push(
            "conical_eclipse",
            case,
            fl(&[r, body, d, beta]),
            conical_eclipse(r, body, d, beta)
                .map(|c| {
                    fl(&[
                        c.umbra,
                        c.penumbra,
                        c.mean_shadow,
                        c.umbra_onset,
                        c.penumbra_onset,
                    ])
                })
                .map_err(|e| variant(&e)),
        );
    }
    let sso = [r700, 1.713_7, 0.5, 1.99e-7, 5_928.0];
    let orbit = |o: [f64; 5]| CircularOrbit {
        radius: o[0],
        inclination: o[1],
        raan: o[2],
        node_rate: o[3],
        period: o[4],
    };
    for (case, o, epoch, t) in [
        ("sso-at-epoch", sso, 8e8, 0.0),
        ("sso-later", sso, 8e8, 1e6),
        ("outside-the-sun-span", sso, 0.0, 4e9),
        (
            "inclination-four",
            [r700, 4.0, 0.5, 1.99e-7, 5_928.0],
            8e8,
            0.0,
        ),
        ("no-period", [r700, 1.0, 0.5, 1.99e-7, 0.0], 8e8, 0.0),
    ] {
        let mut args = fl(&o);
        args.extend(fl(&[epoch, t]));
        push(
            "beta_at",
            case,
            args,
            beta_at(
                &orbit(o),
                AnalyticSun {
                    epoch_j2000_seconds: epoch,
                },
                t,
            )
            .map(|b| fl(&[b]))
            .map_err(|e| variant(&e)),
        );
    }
    for (case, o, epoch, t0, t1, tol) in [
        ("sso-one-year", sso, 8.5e8, 0.0, YEAR, 1.0),
        (
            "equatorial-thirty-days",
            [r550, 0.1, 1.0, -1.4e-6, 5_740.0],
            8.5e8,
            0.0,
            30.0 * 86_400.0,
            1.0,
        ),
        (
            "high-beta-sixty-days",
            [r700, 1.713_7, 1.2, 0.0, 5_928.0],
            7.0e8,
            0.0,
            60.0 * 86_400.0,
            0.5,
        ),
        ("window-reversed", sso, 8.5e8, 100.0, 0.0, 1.0),
        ("no-tolerance", sso, 8.5e8, 0.0, 86_400.0, 0.0),
    ] {
        let mut args = fl(&o);
        args.extend(fl(&[RE, epoch, t0, t1, tol]));
        push(
            "eclipse_seasons",
            case,
            args,
            eclipse_seasons(
                &orbit(o),
                RE,
                AnalyticSun {
                    epoch_j2000_seconds: epoch,
                },
                t0,
                t1,
                tol,
            )
            .map(|s| {
                let mut out = vec![Tok::I(s.seasons.len() as u64)];
                for w in &s.seasons {
                    out.extend(fl(&[w.rise, w.set]));
                }
                out.push(Tok::I(s.full_sun.len() as u64));
                for w in &s.full_sun {
                    out.extend(fl(&[w.rise, w.set]));
                }
                out.extend(fl(&[
                    s.least_beta.lower,
                    s.least_beta.upper,
                    s.longest_eclipse.lower,
                    s.longest_eclipse.upper,
                ]));
                out
            })
            .map_err(|e| variant(&e)),
        );
    }

    // ── Power (Ф31.K) ──
    let half = PI * eclipse_fraction(r700, RE, 0.3).expect("a 700 km orbit");
    let attitude = |law: &str, n: [f64; 3]| match law {
        "orbit_fixed" => PanelAttitude::OrbitFixed { normal: n },
        "single_axis_tracking" => PanelAttitude::SingleAxisTracking,
        "two_axis_tracking" => PanelAttitude::TwoAxisTracking,
        "nadir_body_fixed" => PanelAttitude::NadirBodyFixed { normal: n },
        "inertially_fixed" => PanelAttitude::InertiallyFixed { normal: n },
        other => panic!("no law {other}"),
    };
    let panel = |law: &'static str, n: [f64; 3]| {
        let mut t = vec![Tok::word(law)];
        t.extend(fl(&n));
        t
    };
    for (case, law, n, beta, h, u) in [
        ("zenith-lit", "orbit_fixed", [1.0, 0.0, 0.0], 0.3, half, 0.5),
        (
            "body-fixed",
            "nadir_body_fixed",
            [0.2, -0.5, 0.8],
            -0.4,
            half,
            2.0,
        ),
        (
            "inertial-in-shadow",
            "inertially_fixed",
            [0.6, 0.3, 0.7],
            0.3,
            half,
            3.1,
        ),
        ("one-axis", "single_axis_tracking", [0.0; 3], 0.3, half, 1.0),
        ("zero-normal", "orbit_fixed", [0.0; 3], 0.3, half, 0.5),
        (
            "anomaly-nan",
            "orbit_fixed",
            [1.0, 0.0, 0.0],
            0.3,
            half,
            f64::NAN,
        ),
        (
            "half-angle-four",
            "orbit_fixed",
            [1.0, 0.0, 0.0],
            0.3,
            4.0,
            0.5,
        ),
    ] {
        let mut args = panel(law, n);
        args.extend(fl(&[beta, h, u]));
        push(
            "illuminated_cosine",
            case,
            args,
            illuminated_cosine(attitude(law, n), beta, h, u)
                .map(|c| fl(&[c]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, law, n, beta) in [
        ("zenith", "orbit_fixed", [1.0, 0.0, 0.0], 0.3),
        ("tilted-zenith", "orbit_fixed", [1.0, 0.0, 1.0], 0.6),
        ("one-axis", "single_axis_tracking", [0.0; 3], 0.3),
        ("two-axis", "two_axis_tracking", [0.0; 3], 0.3),
        ("body-fixed", "nadir_body_fixed", [0.2, -0.5, 0.8], 0.3),
        ("inertial", "inertially_fixed", [0.6, 0.3, 0.7], -0.2),
        ("beta-past-half-pi", "two_axis_tracking", [0.0; 3], 1.7),
    ] {
        let mut args = panel(law, n);
        args.extend(fl(&[beta, half]));
        push(
            "mean_cosine",
            case,
            args,
            mean_cosine(attitude(law, n), beta, half)
                .map(|c| fl(&[c]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, d) in [("one-au", AU), ("perihelion", 1.471e11), ("zero", 0.0)] {
        push(
            "solar_irradiance",
            case,
            fl(&[d]),
            solar_irradiance(d)
                .map(|s| fl(&[s]))
                .map_err(|e| variant(&e)),
        );
    }
    let shadow = |w: &str| {
        if w == "cones" {
            Shadow::Cones
        } else {
            Shadow::Cylinder
        }
    };
    for (case, beta, w) in [
        ("cylinder", 0.2, "cylinder"),
        ("cones", 0.2, "cones"),
        ("beta-two", 2.0, "cones"),
    ] {
        let mut args = fl(&[r700, RE, AU, beta]);
        args.push(Tok::word(w));
        push(
            "eclipse_half_angles",
            case,
            args,
            eclipse_half_angles(r700, RE, AU, beta, shadow(w))
                .map(|e| fl(&[e.lower, e.upper]))
                .map_err(|e| variant(&e)),
        );
    }
    let array = |a: [f64; 6]| SolarArray {
        area: a[0],
        efficiency: a[1],
        loss_per_year: a[2],
        years: a[3],
        temperature_coefficient: a[4],
        temperature_offset: a[5],
    };
    let good_array = [2.0, 0.3, 0.0275, 5.0, -0.0035, 30.0];
    for (case, a) in [
        ("aged-and-warm", good_array),
        ("new", [2.0, 0.3, 0.0275, 0.0, 0.0, 0.0]),
        (
            "efficiency-above-one",
            [2.0, 1.2, 0.0275, 5.0, -0.0035, 30.0],
        ),
        ("too-hot", [2.0, 0.3, 0.0275, 5.0, -0.04, 30.0]),
    ] {
        push(
            "solar_array_effective_area",
            case,
            fl(&a),
            array(a)
                .effective_area()
                .map(|x| fl(&[x]))
                .map_err(|e| variant(&e)),
        );
    }
    let battery = [72_000.0, 0.95, 0.9];
    for (case, r, beta, period, w, law, n, load, bat) in [
        (
            "zenith-cylinder",
            r700,
            0.3,
            5_928.0,
            "cylinder",
            "orbit_fixed",
            [1.0, 0.0, 0.0],
            25.0,
            battery,
        ),
        (
            "tracking-cones",
            r700,
            0.1,
            5_928.0,
            "cones",
            "two_axis_tracking",
            [0.0; 3],
            60.0,
            battery,
        ),
        (
            "body-fixed-heavy-load",
            r550,
            -0.5,
            5_740.0,
            "cones",
            "nadir_body_fixed",
            [0.0, 0.0, -1.0],
            150.0,
            battery,
        ),
        (
            "negative-load",
            r700,
            0.3,
            5_928.0,
            "cylinder",
            "two_axis_tracking",
            [0.0; 3],
            -1.0,
            battery,
        ),
        (
            "no-capacity",
            r700,
            0.3,
            5_928.0,
            "cylinder",
            "two_axis_tracking",
            [0.0; 3],
            25.0,
            [0.0, 0.95, 0.9],
        ),
        (
            "no-period",
            r700,
            0.3,
            0.0,
            "cylinder",
            "two_axis_tracking",
            [0.0; 3],
            25.0,
            battery,
        ),
        (
            "below-the-body",
            RE - 1.0,
            0.3,
            5_928.0,
            "cylinder",
            "two_axis_tracking",
            [0.0; 3],
            25.0,
            battery,
        ),
    ] {
        let mut args = fl(&[r, RE, AU, beta, period]);
        args.push(Tok::word(w));
        args.extend(panel(law, n));
        args.extend(fl(&good_array));
        args.push(Tok::F(load));
        args.extend(fl(&bat));
        let input = PowerInput {
            orbit_radius: r,
            body_radius: RE,
            sun_distance: AU,
            beta,
            period,
            shadow: shadow(w),
            attitude: attitude(law, n),
            array: array(good_array),
            load,
            battery: Battery {
                capacity: bat[0],
                charge_efficiency: bat[1],
                discharge_efficiency: bat[2],
            },
        };
        push(
            "power_budget",
            case,
            args,
            power_budget(&input)
                .map(|b| {
                    let mut out = Vec::new();
                    for e in [
                        b.eclipse_half_angle,
                        b.eclipse_duration,
                        b.mean_cosine,
                        b.mean_array_power,
                        b.array_energy,
                        b.margin,
                        b.depth_of_discharge,
                    ] {
                        out.extend(fl(&[e.lower, e.upper]));
                    }
                    out
                })
                .map_err(|e| variant(&e)),
        );
    }

    // ── Thermal (Ф34.E) ──
    let rho = (RE / r550).asin();
    for (case, gamma, angular) in [
        ("nadir", 0.0, rho),
        ("edge-on", FRAC_PI_2, rho),
        ("cut", 1.3, rho),
        ("zenith", PI, rho),
        ("nadir-angle-four", 4.0, rho),
        ("no-sphere", 0.0, 0.0),
        ("half-pi-sphere", 0.0, FRAC_PI_2),
    ] {
        push(
            "plate_view_factor",
            case,
            fl(&[gamma, angular]),
            plate_view_factor(gamma, angular)
                .map(|f| fl(&[f]))
                .map_err(|e| variant(&e)),
        );
    }
    let base: Expo = (r550, 0.4, "cylinder", [-1.0, 0.0, 0.0], 1, 0.85, 0.2, 0.0);
    let two: Expo = (r550, 0.9, "cones", [0.3, 0.0, 1.0], 2, 0.8, 0.6, 0.25);
    let exposure_of = |e: Expo| Exposure {
        orbit_radius: e.0,
        body_radius: RE,
        sun_distance: AU,
        beta: e.1,
        shadow: shadow(e.2),
        albedo: 0.3,
        earth_infrared: 230.0,
        radiator: Radiator {
            normal: e.3,
            faces: if e.4 == 2 { Faces::Two } else { Faces::One },
            emittance: e.5,
            absorptance: e.6,
            drawn_off: e.7,
        },
    };
    let exposure_args = |e: Expo| {
        let mut t = fl(&[e.0, RE, AU, e.1]);
        t.push(Tok::word(e.2));
        t.extend(fl(&[0.3, 230.0]));
        t.extend(fl(&e.3));
        t.push(Tok::I(e.4));
        t.extend(fl(&[e.5, e.6, e.7]));
        t
    };
    let bad_radiator: Expo = (r550, 0.4, "cylinder", [-1.0, 0.0, 0.0], 1, 0.85, 0.2, 0.5);
    for (case, e, u) in [
        ("nadir-plate-noon", base, 0.0),
        ("nadir-plate-midnight", base, PI),
        ("two-faces", two, 1.0),
        ("anomaly-nan", base, f64::NAN),
        ("drawn-off-above-absorptance", bad_radiator, 0.0),
    ] {
        let mut args = exposure_args(e);
        args.push(Tok::F(u));
        push(
            "absorbed_flux",
            case,
            args,
            absorbed_flux(&exposure_of(e), u)
                .map(|q| fl(&[q.lower, q.upper]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, e) in [
        ("nadir-plate", base),
        ("two-faces", two),
        ("drawn-off-above-absorptance", bad_radiator),
    ] {
        push(
            "mean_absorbed_flux",
            case,
            exposure_args(e),
            mean_absorbed_flux(&exposure_of(e))
                .map(|q| fl(&[q.lower, q.upper]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, e, q, t) in [
        ("room-temperature", base, 150.0, 293.15),
        ("two-faces", two, 80.0, 280.0),
        ("no-temperature", base, 150.0, 0.0),
        ("too-cold-to-hold", base, 150.0, 50.0),
    ] {
        let mut args = exposure_args(e);
        args.extend(fl(&[q, t]));
        push(
            "radiator_area",
            case,
            args,
            radiator_area(&exposure_of(e), q, t)
                .map(|a| {
                    let mut out = fl(&[a.orbit_average.lower, a.orbit_average.upper]);
                    out.push(a.sufficient.map_or(Tok::None, Tok::F));
                    out
                })
                .map_err(|e| variant(&e)),
        );
    }
    for (case, e, q, t, u) in [
        ("noon", base, 150.0, 293.15, 0.0),
        ("two-faces", two, 80.0, 280.0, 2.0),
        ("anomaly-nan", base, 150.0, 293.15, f64::NAN),
    ] {
        let mut args = exposure_args(e);
        args.extend(fl(&[q, t, u]));
        push(
            "radiator_area_at",
            case,
            args,
            radiator_area_at(&exposure_of(e), q, t, u)
                .map(|a| fl(&[a.lower, a.upper]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, e, node) in [
        ("nadir-plate", base, [0.5, 20_000.0, 150.0, 5_740.0]),
        ("two-faces-light", two, [0.3, 3_000.0, 40.0, 5_740.0]),
        ("no-capacity", base, [0.5, 0.0, 150.0, 5_740.0]),
        ("quasi-static", base, [0.5, 1e-3, 150.0, 5_740.0]),
    ] {
        let mut args = exposure_args(e);
        args.extend(fl(&node));
        let n = Node {
            area: node[0],
            capacity: node[1],
            internal_heat: node[2],
            period: node[3],
        };
        push(
            "thermal_balance",
            case,
            args,
            thermal_balance(&exposure_of(e), &n)
                .map(|b| {
                    let mut out = Vec::new();
                    for x in [
                        b.mean_absorbed_flux,
                        b.equilibrium,
                        b.time_constant,
                        b.minimum,
                        b.maximum,
                    ] {
                        out.extend(fl(&[x.lower, x.upper]));
                    }
                    out.push(Tok::I(u64::from(b.iterations)));
                    out
                })
                .map_err(|e| variant(&e)),
        );
    }

    // ── Δv (Ф31.L) ──
    for (case, r1, r2, mu) in [
        ("raise", r550, r700, MU),
        ("lower", r700, r550, MU),
        ("stay", r700, r700, MU),
        ("no-radius", 0.0, r700, MU),
        ("negative-mu", r550, r700, -1.0),
    ] {
        push(
            "hohmann",
            case,
            fl(&[r1, r2, mu]),
            hohmann(r1, r2, mu)
                .map(|h| {
                    fl(&[
                        h.first.metres_per_second(),
                        h.second.metres_per_second(),
                        h.time,
                    ])
                })
                .map_err(|e| variant(&e)),
        );
    }
    let dv = |r: Result<DeltaV, DeltaVError>| {
        r.map(|d| fl(&[d.metres_per_second()]))
            .map_err(|e| variant(&e))
    };
    for (case, a, da) in [
        ("raise-a-kilometre", r550, 1_000.0),
        ("lower-a-kilometre", r550, -1_000.0),
        ("through-the-centre", r550, -2.0 * r550),
    ] {
        push(
            "semi_major_axis_correction",
            case,
            fl(&[a, da, MU]),
            dv(semi_major_axis_correction(a, da, MU)),
        );
    }
    for (case, a, di) in [
        ("a-hundredth", r550, 0.01),
        ("half-a-turn", r550, -PI),
        ("past-pi", r550, 3.5),
    ] {
        push(
            "inclination_correction",
            case,
            fl(&[a, di, MU]),
            dv(inclination_correction(a, di, MU)),
        );
    }
    let field = |mu: f64, j2: f64| J2Field { mu, radius: RE, j2 };
    for (case, a, inc, mu) in [
        ("retrograde-sso", r550, 1.7, MU),
        ("polar", r550, FRAC_PI_2, MU),
        ("inclination-four", r550, 4.0, MU),
        ("no-mu", r550, 1.0, 0.0),
    ] {
        push(
            "circular_node_rate",
            case,
            fl(&[a, inc, mu, RE, J2]),
            circular_node_rate(a, inc, field(mu, J2))
                .map(|r| fl(&[r]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, inc, draan, time, j2, floor) in [
        ("east", 0.9, 0.2, 1.5e7, J2, RE + 300e3),
        ("west", 0.9, -0.2, 1.5e7, J2, RE + 300e3),
        ("no-precession", 0.9, 0.2, 1.5e7, 0.0, RE + 300e3),
        ("too-fast", 0.9, 0.2, 1e3, J2, RE + 300e3),
        ("below-the-floor", 0.9, -0.2, 1.5e7, J2, RE + 540e3),
        ("no-time", 0.9, 0.2, 0.0, J2, RE + 300e3),
    ] {
        push(
            "plane_spread_by_time",
            case,
            fl(&[r550, inc, draan, time, MU, RE, j2, floor]),
            plane_spread_by_time(r550, inc, draan, time, field(MU, j2), floor)
                .map(|p| fl(&[p.drift_axis, p.delta_v.metres_per_second(), p.time]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, draan, drift, floor) in [
        ("higher", 0.2, RE + 600e3, RE + 300e3),
        ("lower", -0.2, RE + 500e3, RE + 300e3),
        ("backwards", 0.2, RE + 500e3, RE + 300e3),
        ("below-the-floor", -0.2, RE + 400e3, RE + 450e3),
    ] {
        push(
            "plane_spread_by_drift_orbit",
            case,
            fl(&[r550, 0.9, draan, drift, MU, RE, J2, floor]),
            plane_spread_by_drift_orbit(r550, 0.9, draan, drift, field(MU, J2), floor)
                .map(|p| fl(&[p.drift_axis, p.delta_v.metres_per_second(), p.time]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, phase, k, floor) in [
        ("ahead", 0.5, 3, RE + 200e3),
        ("behind", -0.5, 1, RE + 200e3),
        ("no-revolutions", 0.5, 0, RE + 200e3),
        ("whole-turns", 6.0 * PI, 3, RE + 200e3),
        ("below-the-floor", 5.5, 1, RE + 200e3),
    ] {
        let mut args = fl(&[r550, phase]);
        args.push(Tok::I(u64::from(k)));
        args.extend(fl(&[MU, floor]));
        push(
            "phasing",
            case,
            args,
            phasing(r550, phase, k, MU, floor)
                .map(|p| {
                    fl(&[
                        p.semi_major_axis,
                        p.other_apsis,
                        p.delta_v.metres_per_second(),
                        p.time,
                    ])
                })
                .map_err(|e| variant(&e)),
        );
    }
    for (case, density) in [("quiet", 1e-12), ("negative-density", -1.0)] {
        push(
            "drag_makeup",
            case,
            fl(&[r550, density, 0.022, MU]),
            drag_makeup(r550, density, 0.022, MU)
                .map(|r| fl(&[r.metres_per_second_per_year()]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, count, per) in [
        ("two-a-year", 2.0, 0.15),
        ("negative-count", -1.0, 0.15),
        ("per-manoeuvre-nan", 2.0, f64::NAN),
    ] {
        push(
            "avoidance_allowance",
            case,
            fl(&[count, per]),
            DeltaV::from_metres_per_second(per)
                .and_then(|p| avoidance_allowance(count, p))
                .map(|r| fl(&[r.metres_per_second_per_year()]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, perigee) in [("to-50-km", RE + 50e3), ("above-the-orbit", r700)] {
        push(
            "deorbit",
            case,
            fl(&[r550, perigee, MU]),
            dv(deorbit(r550, perigee, MU)),
        );
    }
    for (case, items) in [
        (
            "three-items",
            vec![
                ("impulse", 12.5, 0.0, 0.05),
                ("rate", 2.0, 5.0 * YEAR, 0.5),
                ("impulse", 120.0, 0.0, 0.1),
            ],
        ),
        ("empty", Vec::<Item>::new()),
        ("negative-margin", vec![("impulse", 12.5, 0.0, -0.1)]),
        ("rate-for-no-time", vec![("rate", 2.0, 0.0, 0.1)]),
        ("impulse-nan", vec![("impulse", f64::NAN, 0.0, 0.1)]),
    ] {
        let mut args = vec![Tok::I(items.len() as u64)];
        let mut budget = DeltaVBudget::new();
        let mut result = Ok(());
        for &(kind, value, seconds, margin) in &items {
            args.push(Tok::word(kind));
            args.extend(fl(&[value, seconds, margin]));
            if result.is_ok() {
                result = if kind == "impulse" {
                    DeltaV::from_metres_per_second(value).and_then(|d| budget.add(d, margin))
                } else {
                    DeltaVRate::from_metres_per_second_per_year(value)
                        .and_then(|r| budget.add_rate(r, seconds, margin))
                };
            }
        }
        push(
            "delta_v_budget",
            case,
            args,
            result
                .map(|()| fl(&[budget.total().metres_per_second()]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, v0, v1, di) in [
        ("raise-and-turn", 7_613.0, 7_300.0, 0.1),
        ("one-speed", 7_500.0, 7_500.0, 0.0),
        ("plane-change-two", 7_613.0, 7_300.0, 2.0),
        ("no-speed", 0.0, 7_300.0, 0.1),
    ] {
        push(
            "edelbaum_delta_v",
            case,
            fl(&[v0, v1, di]),
            edelbaum_delta_v(v0, v1, di)
                .map(|d| fl(&[d]))
                .map_err(|e| variant(&e)),
        );
    }

    // ── Lifetime screening (Ф31.J) ──
    for (case, a, e, rho_p, h) in [
        ("circular", 6.778e6, 0.0, 3e-12, 60e3),
        ("slightly-eccentric", 6.778e6, 0.01, 3e-12, 60e3),
        ("largest-exponent", 7.0e6, 0.2, 1e-13, 2e3),
        ("eccentricity-quarter", 7.0e6, 0.25, 1e-13, 60e3),
        ("exponent-past-700", 7.0e6, 0.2, 1e-13, 1e3),
        ("no-axis", 0.0, 0.0, 3e-12, 60e3),
    ] {
        push(
            "king_hele_rates",
            case,
            fl(&[a, e, rho_p, h, 0.044, MU]),
            king_hele_rates(a, e, rho_p, h, 0.044, MU)
                .map(|k| {
                    fl(&[
                        k.semi_major_axis,
                        k.eccentricity,
                        k.semi_major_axis_bound,
                        k.eccentricity_bound,
                    ])
                })
                .map_err(|e| variant(&e)),
        );
    }
    for (case, a, e, horizon, tol) in [
        ("decays", RE + 400e3, 0.001, 10.0 * YEAR, 60.0),
        ("survives-a-day", RE + 400e3, 0.001, 86_400.0, 60.0),
        ("no-horizon", RE + 400e3, 0.001, 0.0, 60.0),
        ("no-tolerance", RE + 400e3, 0.001, YEAR, 0.0),
    ] {
        let atmosphere = ExponentialAtmosphere {
            reference_density: 3e-12,
            reference_altitude: 400e3,
            scale_height: 60e3,
            earth_radius: RE,
        };
        let model = SemiAnalyticModel {
            ballistic_coefficient: 0.022,
            mu: MU,
            body_radius: RE,
            reentry_altitude: 120e3,
        };
        push(
            "semi_analytic_lifetime",
            case,
            fl(&[
                0.022, 3e-12, 400e3, 60e3, RE, MU, RE, 120e3, a, e, horizon, tol,
            ]),
            semi_analytic_lifetime(&model, &atmosphere, a, e, horizon, tol)
                .map(|l| match l {
                    Lifetime::Reentry {
                        seconds,
                        perigee_altitude,
                    } => vec![
                        Tok::word("reentry"),
                        Tok::F(seconds),
                        Tok::F(perigee_altitude),
                    ],
                    Lifetime::Survives {
                        horizon,
                        perigee_altitude,
                    } => vec![
                        Tok::word("survives"),
                        Tok::F(horizon),
                        Tok::F(perigee_altitude),
                    ],
                    Lifetime::Unresolved {
                        seconds,
                        perigee_altitude,
                    } => vec![
                        Tok::word("unresolved"),
                        Tok::F(seconds),
                        Tok::F(perigee_altitude),
                    ],
                })
                .map_err(|e| variant(&e)),
        );
    }
    for (i, rule) in RULES.iter().enumerate() {
        push(
            "lifetime_rules",
            &format!("rule-{i}"),
            vec![Tok::I(i as u64)],
            Ok(vec![
                Tok::T(rule.name.to_owned()),
                Tok::T(rule.document.to_owned()),
                Tok::T(rule.clause.to_owned()),
                Tok::T(rule.date.to_owned()),
                Tok::word(match rule.status {
                    RuleStatus::InForce => "in_force",
                    RuleStatus::Guideline => "guideline",
                    RuleStatus::Proposed => "proposed",
                }),
                rule.limit_years.map_or(Tok::None, |y| Tok::I(u64::from(y))),
                Tok::T(rule.counted_from.to_owned()),
            ]),
        );
    }
    for (case, rule, lower, upper) in [
        ("straddles-five", 0, 3.0 * YEAR, 6.0 * YEAR),
        ("passes-five", 0, YEAR, 2.0 * YEAR),
        ("fails-twenty-five", 1, 30.0 * YEAR, 40.0 * YEAR),
        ("no-number", 4, YEAR, 2.0 * YEAR),
        ("censored", 3, 6.0 * YEAR, f64::INFINITY),
        ("reversed", 0, 2.0 * YEAR, YEAR),
    ] {
        let mut args = vec![Tok::I(rule)];
        args.extend(fl(&[lower, upper]));
        push(
            "screen_lifetime",
            case,
            args,
            LifetimeInterval::new(lower, upper)
                .map(|w| {
                    let verdict = screen(&RULES[usize::try_from(rule).expect("an index")], &w);
                    vec![Tok::word(match verdict {
                        ScreeningVerdict::Pass => "pass",
                        ScreeningVerdict::Fail => "fail",
                        ScreeningVerdict::Undetermined(Undetermined::Straddles) => "straddles",
                        ScreeningVerdict::Undetermined(Undetermined::NoLimit) => "no_limit",
                        other @ ScreeningVerdict::Undetermined(_) => {
                            panic!("screen never answers {other:?}")
                        }
                    })]
                })
                .map_err(|e| variant(&e)),
        );
    }
    for (case, point, radius) in [
        ("ten-years", 10.0 * YEAR, 0.3),
        ("no-radius", 10.0 * YEAR, 0.0),
        ("no-point", 0.0, 0.3),
    ] {
        push(
            "conformal_lifetime_window",
            case,
            fl(&[point, radius]),
            LifetimeInterval::conformal(point, radius)
                .map(|w| fl(&[w.lower(), w.upper()]))
                .map_err(|e| variant(&e)),
        );
        push(
            "censored_lifetime_window",
            case,
            fl(&[point, radius]),
            LifetimeInterval::censored(point, radius)
                .map(|w| fl(&[w.lower(), w.upper()]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, e) in [
        ("circular", 0.0),
        ("below", 0.1),
        ("at-the-edge", 0.3),
        ("above", 0.5),
        ("parabolic", 1.0),
    ] {
        push(
            "assessment_percentile",
            case,
            fl(&[e]),
            assessment_percentile(e)
                .map(|p| fl(&[p]))
                .map_err(|e| variant(&e)),
        );
    }

    // ── Collision exposure (Ф31.M) ──
    let segs = |s: &[(f64, f64)]| -> Vec<FluxSegment> {
        s.iter()
            .map(|&(flux, duration)| FluxSegment { flux, duration })
            .collect()
    };
    let seg_args = |s: &[(f64, f64)], extra: &[f64]| {
        let mut t = vec![Tok::I(s.len() as u64)];
        for &(a, b) in s {
            t.extend(fl(&[a, b]));
        }
        t.extend(fl(extra));
        t
    };
    let one = [(1.077e-12, 1.578e8)];
    let two_segments = [(1.077e-12, 1.578e8), (3.2e-12, 2.0e7)];
    for (case, s, area) in [
        ("five-years", &one[..], 1.0),
        ("two-segments", &two_segments[..], 4.5),
        ("empty", &[][..], 2.0),
        ("negative-flux", &[(1e-12, 1e8), (-1.0, 1e8)][..], 1.0),
        ("area-nan", &one[..], f64::NAN),
    ] {
        push(
            "expected_impacts",
            case,
            seg_args(s, &[area]),
            expected_impacts(&segs(s), area)
                .map(|x| fl(&[x]))
                .map_err(|e| variant(&e)),
        );
        push(
            "cumulative_collision_probability",
            case,
            seg_args(s, &[area]),
            cumulative_collision_probability(&segs(s), area)
                .map(|x| fl(&[x]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, x) in [
        ("small", 1.7e-4),
        ("zero", 0.0),
        ("unbounded", f64::INFINITY),
        ("negative", -1.0),
    ] {
        push(
            "poisson_probability",
            case,
            fl(&[x]),
            poisson_probability(x)
                .map(|p| fl(&[p]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, density, area, speed) in [
        ("screening-sphere", 1e-17, PI * 25e6, 9.5e3),
        ("negative-density", -1.0, 1.0, 9.5e3),
    ] {
        push(
            "encounter_rate",
            case,
            fl(&[density, area, speed]),
            encounter_rate(density, area, speed)
                .map(|x| fl(&[x]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, r) in [("550-km", r550), ("no-radius", 0.0)] {
        push(
            "isotropic_mean_relative_speed",
            case,
            fl(&[r, MU]),
            isotropic_mean_relative_speed(r, MU)
                .map(|x| fl(&[x]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, a, b) in [
        ("ten-km", r550, r550 + 10e3),
        ("one-metre", r550, r550 + 1.0),
        ("reversed", r550, r550),
    ] {
        push(
            "shell_volume",
            case,
            fl(&[a, b]),
            shell_volume(a, b)
                .map(|x| fl(&[x]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, q, big_q, lo, hi) in [
        ("eccentric", RE + 500e3, RE + 1_500e3, r550, r550 + 100e3),
        ("circular-inside", r550, r550, r550 - 1.0, r550 + 1.0),
        ("apsides-reversed", r700, r550, r550, r700),
        ("bin-reversed", r550, r700, r700, r550),
    ] {
        push(
            "radial_time_fraction",
            case,
            fl(&[q, big_q, lo, hi]),
            radial_time_fraction(
                Apsides {
                    perigee: q,
                    apogee: big_q,
                },
                lo,
                hi,
            )
            .map(|x| fl(&[x]))
            .map_err(|e| variant(&e)),
        );
    }
    let catalogue = [
        (r550, r550),
        (RE + 500e3, RE + 1_500e3),
        (RE + 780e3, RE + 800e3),
    ];
    for (case, orbits, edges) in [
        (
            "three-bins",
            &catalogue[..],
            vec![RE + 400e3, RE + 600e3, RE + 800e3, RE + 1_000e3],
        ),
        (
            "edges-not-increasing",
            &catalogue[..],
            vec![RE + 400e3, RE + 300e3],
        ),
        (
            "bad-orbit",
            &[(r550, r550), (r700, r550)][..],
            vec![RE + 400e3, RE + 600e3, RE + 800e3],
        ),
    ] {
        let mut args = vec![Tok::I(orbits.len() as u64)];
        for &(q, big_q) in orbits {
            args.extend(fl(&[q, big_q]));
        }
        args.push(Tok::I(edges.len() as u64));
        args.extend(fl(&edges));
        let apsides: Vec<Apsides> = orbits
            .iter()
            .map(|&(perigee, apogee)| Apsides { perigee, apogee })
            .collect();
        let mut density = vec![0.0; edges.len().saturating_sub(1)];
        push(
            "spatial_density",
            case,
            args,
            spatial_density(&apsides, &edges, &mut density)
                .map(|held| {
                    let mut out = vec![Tok::I(density.len() as u64)];
                    out.extend(fl(&density));
                    out.push(Tok::F(held));
                    out
                })
                .map_err(|e| variant(&e)),
        );
    }
    for (case, r, sigma, pt) in [
        ("ten-metres", 10.0, 200.0, 1e-4),
        ("out-of-reach", 1.0, 1_000.0, 1e-4),
        ("no-threshold", 10.0, 200.0, 0.0),
        ("no-sigma", 10.0, 0.0, 1e-4),
    ] {
        push(
            "pc_threshold_radii",
            case,
            fl(&[r, sigma, pt]),
            pc_threshold_radii(r, sigma, pt)
                .map(|p| fl(&[p.inner, p.outer]))
                .map_err(|e| variant(&e)),
        );
    }

    // ── Sensor design (Ф31.N) ──
    let design = |r: Result<f64, DesignError>| r.map(|x| fl(&[x])).map_err(|e| variant(&e));
    for (case, look, ifov) in [
        ("nadir", 0.0, 1e-5),
        ("half-radian", 0.5, 1e-5),
        ("past-the-limb", 1.5, 1e-5),
        ("no-ifov", 0.0, 0.0),
    ] {
        push(
            "ground_sample_distance",
            case,
            fl(&[6_371_000.0, 5e5, look, ifov]),
            ground_sample_distance(6_371_000.0, 5e5, look, ifov)
                .map(|g| fl(&[g.cross_track, g.along_track, g.slant_range, g.incidence]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, los, normal, offset) in [
        (
            "oblique",
            [0.1, 0.0, -1.0],
            [0.0, 0.2, 1.0],
            [1e-5, 2e-5, 0.0],
        ),
        (
            "from-inside",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1e-5, 0.0, 0.0],
        ),
    ] {
        let mut args = fl(&los);
        args.extend(fl(&normal));
        args.push(Tok::F(5e5));
        args.extend(fl(&offset));
        let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
        push(
            "ground_displacement",
            case,
            args,
            ground_displacement(v(los), v(normal), 5e5, v(offset))
                .map(|d| fl(&[d.x, d.y, d.z]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, boresight, half_fov) in [
        ("ten-degrees-about-nadir", 0.0, 0.174_5),
        ("off-nadir", 0.3, 0.1),
        ("past-the-limb", 1.0, 0.2),
        ("no-field", 0.0, 0.0),
    ] {
        push(
            "optical_swath",
            case,
            fl(&[RE, 7e5, boresight, half_fov]),
            swath(RE, 7e5, boresight, half_fov)
                .map(|s| fl(&[s.lower_edge, s.upper_edge, s.width]))
                .map_err(|e| variant(&e)),
        );
    }
    for (case, lambda, n) in [
        ("red-f8", 0.65e-6, 8.0),
        ("no-wavelength", 0.0, 8.0),
        ("past-the-largest-double", 0.65e-6, 1e-320),
    ] {
        push(
            "diffraction_cutoff",
            case,
            fl(&[lambda, n]),
            design(diffraction_cutoff(lambda, n)),
        );
    }
    for (case, f, c) in [
        ("zero", 0.0, 2e5),
        ("half", 1e5, 2e5),
        ("near-the-cutoff", 1.9e5, 2e5),
        ("past-the-cutoff", 3e5, 2e5),
        ("negative", -1.0, 2e5),
    ] {
        push(
            "diffraction_mtf",
            case,
            fl(&[f, c]),
            design(diffraction_mtf(f, c)),
        );
    }
    for (case, f, w) in [
        ("detector", 1e5, 6.5e-6),
        ("zero-frequency", 0.0, 6.5e-6),
        ("negative-width", 1e5, -1.0),
        ("argument-past-the-largest-double", 1e10, 1e300),
    ] {
        push("box_mtf", case, fl(&[f, w]), design(box_mtf(f, w)));
    }
    for (case, f, s) in [("micron", 1e5, 1e-6), ("sigma-nan", 1e5, f64::NAN)] {
        push("jitter_mtf", case, fl(&[f, s]), design(jitter_mtf(f, s)));
    }
    for (case, chain, f) in [
        ("half-nyquist", [1.9e5, 6.5e-6, 2e-6, 1e-6], 5e4),
        ("negative-frequency", [1.9e5, 6.5e-6, 2e-6, 1e-6], -1.0),
    ] {
        let mut args = fl(&chain);
        args.push(Tok::F(f));
        let c = MtfChain {
            cutoff: chain[0],
            detector_width: chain[1],
            smear_length: chain[2],
            jitter_sigma: chain[3],
        };
        push("system_mtf", case, args, design(c.mtf(f)));
    }
    let radiometry = |r: [f64; 7]| Radiometry {
        radiance: r[0],
        wavelength: r[1],
        f_number: r[2],
        pixel_pitch: r[3],
        transmission: r[4],
        quantum_efficiency: r[5],
        integration_time: r[6],
    };
    let scene = [100.0, 0.65e-6, 8.0, 6.5e-6, 0.8, 0.6, 1e-3];
    for (case, r) in [
        ("bright", scene),
        (
            "no-transmission",
            [100.0, 0.65e-6, 8.0, 6.5e-6, 0.0, 0.6, 1e-3],
        ),
    ] {
        push(
            "signal_electrons",
            case,
            fl(&r),
            design(signal_electrons(&radiometry(r))),
        );
    }
    let dark_scene = [0.0, 0.65e-6, 8.0, 6.5e-6, 0.8, 0.6, 1e-3];
    for (case, r, dark, read) in [
        ("quiet", scene, 0.0, 0.0),
        ("noisy", scene, 50.0, 30.0),
        ("nothing-at-all", dark_scene, 0.0, 0.0),
    ] {
        let mut args = fl(&r);
        args.extend(fl(&[dark, read]));
        push(
            "imaging_snr",
            case,
            args,
            imaging_snr(
                &radiometry(r),
                &DetectorNoise {
                    dark_current: dark,
                    read_noise: read,
                },
            )
            .map(|s| fl(&[s.signal, s.noise, s.snr]))
            .map_err(|e| variant(&e)),
        );
    }
    for (case, g, e) in [
        ("oblique", 0.5, 0.6),
        ("nadir", 0.5, FRAC_PI_2),
        ("below-the-data", 0.5, 0.1),
        ("past-the-largest-double", f64::MAX, 0.2),
    ] {
        push(
            "giqe5_weighted_gsd",
            case,
            fl(&[g, e]),
            design(giqe5_weighted_gsd(g, e)),
        );
    }
    for (case, a, b) in [
        ("smeared", 0.329, 0.302),
        ("swapped", 0.302, 0.329),
        ("above-one", 1.2, 0.3),
    ] {
        push(
            "giqe5_weighted_rer",
            case,
            fl(&[a, b]),
            design(giqe5_weighted_rer(a, b)),
        );
    }
    for (case, g, e, r, n) in [
        ("nominal", 0.5, 1.0, 0.33, 50.0),
        ("niirs-5-gsd-low-snr", 0.528_32, FRAC_PI_2, 0.1, 3.0),
        ("no-edge", 0.5, 1.0, 0.0, 10.0),
        ("snr-nan", 0.5, 1.0, 0.3, f64::NAN),
        ("noise-past-the-largest-double", 0.5, 1.0, 0.3, 1e-310),
        ("past-the-zenith", 0.5, 1.6, 0.3, 10.0),
    ] {
        push(
            "giqe5_niirs",
            case,
            fl(&[g, e, r, n]),
            design(giqe5_niirs(g, e, r, n)),
        );
    }
    for (case, b) in [("hundred-megahertz", 1e8), ("no-bandwidth", 0.0)] {
        push(
            "slant_range_resolution",
            case,
            fl(&[b]),
            design(slant_range_resolution(b)),
        );
    }
    for (case, look) in [
        ("thirty-degrees", 0.523_6),
        ("nadir", 0.0),
        ("past-the-limb", 1.3),
    ] {
        push(
            "ground_range_resolution",
            case,
            fl(&[RE, 6e5, look, 1e8]),
            design(ground_range_resolution(RE, 6e5, look, 1e8)),
        );
    }
    for (case, beam) in [("c-band", 0.017_3), ("past-pi", 4.0)] {
        push(
            "doppler_bandwidth",
            case,
            fl(&[7_500.0, 0.055_5, beam]),
            design(doppler_bandwidth(7_500.0, 0.055_5, beam)),
        );
    }
    for (case, length) in [("three-metres", 3.2), ("no-antenna", 0.0)] {
        push(
            "azimuth_resolution",
            case,
            fl(&[RE, 6.93e5, 0.5, 0.055_5, length]),
            design(azimuth_resolution(RE, 6.93e5, 0.5, 0.055_5, length)),
        );
    }
    for (case, temperature, losses, look) in [
        ("c-band", 300.0, 2.0, 0.5),
        ("noise-free", 0.0, 2.0, 0.5),
        ("losses-below-one", 300.0, 0.5, 0.5),
        ("nadir", 300.0, 2.0, 0.0),
    ] {
        let radar = SarRadar {
            average_power: 400.0,
            antenna_gain: 31_622.8,
            wavelength: 0.055_5,
            bandwidth: 1e8,
            system_temperature: temperature,
            losses,
            platform_speed: 7_500.0,
        };
        push(
            "nesz",
            case,
            fl(&[
                400.0,
                31_622.8,
                0.055_5,
                1e8,
                temperature,
                losses,
                7_500.0,
                RE,
                6.93e5,
                look,
            ]),
            design(nesz(&radar, RE, 6.93e5, look)),
        );
    }
    for (case, s0, n) in [
        ("finite", 0.05, 0.01),
        ("noise-free", 0.05, 0.0),
        ("nothing", 0.0, 0.0),
        ("past-the-largest-double", 1e300, 1e-300),
    ] {
        push(
            "distributed_target_snr",
            case,
            fl(&[s0, n]),
            distributed_target_snr(s0, n)
                .map(|s| match s {
                    Snr::Finite(x) => vec![Tok::word("finite"), Tok::F(x)],
                    Snr::NoiseFree => vec![Tok::word("noise_free")],
                })
                .map_err(|e| variant(&e)),
        );
    }
    let geometry = [RE, 6.93e5, 0.35, 0.45, 40e-6, 100e-6];
    let reversed = [RE, 6.93e5, 0.45, 0.35, 40e-6, 100e-6];
    let timing_of =
        |g: [f64; 6]| PulseTiming::new(g[0], g[1], g[2], g[3], g[4], g[5]).map_err(|e| variant(&e));
    for (case, g) in [("c-band-swath", geometry), ("looks-reversed", reversed)] {
        push(
            "pulse_timing_times",
            case,
            fl(&g),
            timing_of(g).map(|p| {
                let (a, b, c) = p.times();
                fl(&[a, b, c])
            }),
        );
    }
    let band = |b: Option<(f64, f64)>| b.map_or(vec![Tok::None], |(lo, hi)| fl(&[lo, hi]));
    for k in 0..4_u32 {
        let mut args = fl(&geometry);
        args.push(Tok::I(u64::from(k)));
        push(
            "pulse_echo_band",
            &format!("in-flight-{k}"),
            args,
            timing_of(geometry).map(|p| band(p.echo_band(k))),
        );
    }
    for j in 0..3_u32 {
        let mut args = fl(&geometry);
        args.push(Tok::I(u64::from(j)));
        push(
            "pulse_nadir_band",
            &format!("back-{j}"),
            args,
            timing_of(geometry).map(|p| band(p.nadir_band(j))),
        );
    }
    let mut args = fl(&reversed);
    args.push(Tok::I(0));
    push(
        "pulse_echo_band",
        "looks-reversed",
        args,
        timing_of(reversed).map(|p| band(p.echo_band(0))),
    );
    for (case, g, prf) in [
        ("prf-100", geometry, 100.0),
        ("prf-300", geometry, 300.0),
        ("prf-395", geometry, 395.0),
        ("prf-500", geometry, 500.0),
        ("prf-1700", geometry, 1_700.0),
        ("prf-9000", geometry, 9_000.0),
        ("no-prf", geometry, 0.0),
        ("looks-reversed", reversed, 1_600.0),
    ] {
        let mut args = fl(&g);
        args.push(Tok::F(prf));
        push(
            "pulse_timing_at",
            case,
            args,
            timing_of(g).and_then(|p| {
                p.timing(prf)
                    .map(|t| match t {
                        Timing::Clear { pulses_in_flight } => {
                            vec![Tok::word("clear"), Tok::I(u64::from(pulses_in_flight))]
                        }
                        Timing::TransmitInWindow => {
                            vec![Tok::word("transmit_in_window"), Tok::I(0)]
                        }
                        Timing::NadirInWindow { pulses_back } => {
                            vec![Tok::word("nadir_in_window"), Tok::I(u64::from(pulses_back))]
                        }
                    })
                    .map_err(|e| variant(&e))
            }),
        );
    }
    rows
}

/// The file the rows render to.
pub fn render(rows: &[Row]) -> String {
    let mut out = String::from(
        "# Written by crates/spacelab-capi/tests/feasibility.rs from the Rust API (Ф31.G, Ф31.J-N, \
         Ф34.E); the C ABI and the Python bridge must reproduce it.\n\
         # function\tcase\targuments\tok:answer or err:variant. A double is 0x and its bits, an \
         integer decimal, s: a word, t: the hex of a UTF-8 text, none an absent value.\n",
    );
    for row in rows {
        out.push_str(&row.render());
        out.push('\n');
    }
    out
}
