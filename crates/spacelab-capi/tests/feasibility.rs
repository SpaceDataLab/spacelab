//! The C ABI's feasibility layer returns the Rust API's answers to the bit (Ф31.G, Ф31.J–N, Ф34.E).
//!
//! `tests/fixtures/bridge_feasibility_reference.tsv` is the Rust API on every case of
//! `feasibility/reference.rs`: the eclipse statistics, the power and thermal budgets, the Δv items,
//! the lifetime screening, the collision exposure and the sensor design calculators. The first test
//! rebuilds it from the API and fails on any byte that differs. The second sends every row through
//! the exported `sl_*` function and holds every answer to the bit and every refusal to the status
//! the header names; the Python bridge's `tests/bindings.py` reads the same file. Every row is
//! counted.
//!
//! ```text
//! SPACELAB_WRITE_BRIDGE_FEASIBILITY=1 cargo test -p spacelab-capi --test feasibility
//! ```

#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    reason = "a test fails loudly on a fixture or a case that does not hold"
)]
#![expect(
    unsafe_code,
    reason = "these tests call the C ABI, whose entry points are `unsafe extern \"C\"`"
)]

#[path = "feasibility/reference.rs"]
mod reference;

use core::mem::MaybeUninit;
use core::ptr;
use std::path::Path;

use reference::{Row, Tok, render, rows};
use spacelab_capi::*;

const REFERENCE: &str = "tests/fixtures/bridge_feasibility_reference.tsv";
const WRITE: &str = "SPACELAB_WRITE_BRIDGE_FEASIBILITY";

fn fixture() -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(REFERENCE))
        .expect("the feasibility reference")
}

/// The first line on which two renderings differ, or `None` when they are the same bytes.
fn first_difference(want: &str, got: &str) -> Option<(usize, String, String)> {
    if want == got {
        return None;
    }
    let (mut w, mut g) = (want.lines(), got.lines());
    for n in 1.. {
        match (w.next(), g.next()) {
            (Some(a), Some(b)) if a == b => {}
            (a, b) => {
                return Some((
                    n,
                    a.unwrap_or("<end>").to_owned(),
                    b.unwrap_or("<end>").to_owned(),
                ));
            }
        }
    }
    unreachable!("the loop returns at the first difference")
}

#[test]
fn the_reference_is_the_rust_api() {
    let text = render(&rows());
    if std::env::var_os(WRITE).is_some() {
        std::fs::write(Path::new(env!("CARGO_MANIFEST_DIR")).join(REFERENCE), &text)
            .expect("write the reference");
    }
    if let Some((line, want, got)) = first_difference(&fixture(), &text) {
        panic!("line {line} of {REFERENCE} is\n  {want}\nand the Rust API now gives\n  {got}");
    }
}

/// Rule 16: the byte comparison sees one flipped bit in one answer, and a missing row.
#[test]
fn the_reference_comparison_sees_a_planted_defect() {
    let text = render(&rows());
    let mut planted = rows();
    let row = planted
        .iter_mut()
        .find(|r| r.function == "eclipse_fraction" && r.result.is_ok())
        .expect("an answered eclipse_fraction row");
    if let Ok(answer) = &mut row.result {
        answer[0] = Tok::F(f64::from_bits(answer[0].f().to_bits() ^ 1));
    }
    let (line, _, _) = first_difference(&text, &render(&planted)).expect("a flipped bit");
    assert!(line > 2, "the header is not where the defect is");
    planted = rows();
    planted.pop();
    assert!(first_difference(&text, &render(&planted)).is_some());
    let reread: Vec<Row> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(Row::parse)
        .collect();
    assert_eq!(
        // Rendered, since a NaN argument is not equal to itself.
        render(&reread),
        text,
        "the file reads back as the rows it was written from"
    );
}

// ── Through the C ABI ─────────────────────────────────────────────────────────────────────────

/// The header's tags, as a C caller writes them.
fn panel_law(word: &str) -> i32 {
    match word {
        "orbit_fixed" => 0,
        "single_axis_tracking" => 1,
        "two_axis_tracking" => 2,
        "nadir_body_fixed" => 3,
        "inertially_fixed" => 4,
        other => panic!("no law {other}"),
    }
}

fn shadow_tag(word: &str) -> i32 {
    match word {
        "cylinder" => 0,
        "cones" => 1,
        other => panic!("no shadow {other}"),
    }
}

/// Run one entry point into a slot filled with `0x5A`; a refusal must leave every byte of it so.
fn run<T: Copy>(call: impl FnOnce(*mut T) -> i32) -> Result<T, i32> {
    let mut slot = MaybeUninit::<T>::uninit();
    // SAFETY: the slot is `size_of::<T>()` bytes this function owns.
    unsafe { ptr::write_bytes(slot.as_mut_ptr().cast::<u8>(), 0x5A, size_of::<T>()) };
    let status = call(slot.as_mut_ptr());
    if status == SL_OK {
        // SAFETY: a success writes the whole answer.
        Ok(unsafe { slot.assume_init() })
    } else {
        // SAFETY: the bytes were initialised above and only read here.
        let bytes =
            unsafe { core::slice::from_raw_parts(slot.as_ptr().cast::<u8>(), size_of::<T>()) };
        assert!(
            bytes.iter().all(|&b| b == 0x5A),
            "a refusal with status {status} wrote its out-parameter"
        );
        Err(status)
    }
}

fn fl(values: &[f64]) -> Vec<Tok> {
    values.iter().map(|&x| Tok::F(x)).collect()
}

fn enc(e: SlEnclosure) -> [Tok; 2] {
    [Tok::F(e.lower), Tok::F(e.upper)]
}

fn vec3(a: &[Tok]) -> SlVec3 {
    SlVec3 {
        x: a[0].f(),
        y: a[1].f(),
        z: a[2].f(),
    }
}

fn panel(a: &[Tok]) -> SlPanel {
    SlPanel {
        law: panel_law(a[0].s()),
        normal: vec3(&a[1..4]),
    }
}

/// The 14 tokens of a thermal exposure.
fn exposure(a: &[Tok]) -> SlThermalExposure {
    SlThermalExposure {
        orbit_radius_m: a[0].f(),
        body_radius_m: a[1].f(),
        sun_distance_m: a[2].f(),
        beta_rad: a[3].f(),
        shadow: shadow_tag(a[4].s()),
        albedo: a[5].f(),
        earth_infrared_w_m2: a[6].f(),
        radiator: SlRadiator {
            normal: vec3(&a[7..10]),
            faces: u32::try_from(a[10].i()).expect("1 or 2"),
            emittance: a[11].f(),
            absorptance: a[12].f(),
            drawn_off: a[13].f(),
        },
    }
}

fn pulse_geometry(a: &[Tok]) -> SlPulseGeometry {
    SlPulseGeometry {
        re_m: a[0].f(),
        altitude_m: a[1].f(),
        near_look_rad: a[2].f(),
        far_look_rad: a[3].f(),
        pulse_length_s: a[4].f(),
        nadir_length_s: a[5].f(),
    }
}

fn radiometry(a: &[Tok]) -> SlRadiometry {
    SlRadiometry {
        radiance: a[0].f(),
        wavelength_m: a[1].f(),
        f_number: a[2].f(),
        pixel_pitch_m: a[3].f(),
        transmission: a[4].f(),
        quantum_efficiency: a[5].f(),
        integration_time_s: a[6].f(),
    }
}

fn band(b: SlPrfBand) -> Vec<Tok> {
    if b.exists {
        fl(&[b.lower_hz, b.upper_hz])
    } else {
        assert_eq!(
            (b.lower_hz, b.upper_hz),
            (0.0, 0.0),
            "an absent band is zeros"
        );
        vec![Tok::None]
    }
}

fn index(t: &Tok) -> u32 {
    u32::try_from(t.i()).expect("fits a uint32_t")
}

fn rule_text(rule: u32, field: i32) -> String {
    // SAFETY: sizing call with a null buffer.
    let needed = unsafe { sl_lifetime_rule_text(rule, field, ptr::null_mut(), 0) };
    assert!(needed > 0, "rule {rule} has field {field}");
    let mut buf = vec![0_u8; needed];
    // SAFETY: `buf` is writable for `needed` bytes.
    let written = unsafe { sl_lifetime_rule_text(rule, field, buf.as_mut_ptr().cast(), needed) };
    assert_eq!(written, needed);
    assert_eq!(buf.pop(), Some(0), "NUL-terminated");
    String::from_utf8(buf).expect("UTF-8")
}

/// One row through its `sl_*` entry point: the answer's tokens, or the status of the refusal.
#[expect(
    clippy::too_many_lines,
    reason = "one dispatch table, one arm a function, read top to bottom"
)]
fn through_the_c_abi(row: &Row) -> Result<Vec<Tok>, i32> {
    let a = &row.args;
    let f = |i: usize| a[i].f();
    // SAFETY: for every call below, each pointer is to a local that lives across the call, and
    // each out-parameter is the slot `run` owns.
    unsafe {
        match row.function.as_str() {
            "beta_angle" => {
                let sun = vec3(&a[2..5]);
                run(|o| sl_beta_angle(f(0), f(1), &raw const sun, o)).map(|x| fl(&[x]))
            }
            "critical_beta" => run(|o| sl_critical_beta(f(0), f(1), o)).map(|x| fl(&[x])),
            "eclipse_fraction" => {
                run(|o| sl_eclipse_fraction(f(0), f(1), f(2), o)).map(|x| fl(&[x]))
            }
            "conical_eclipse" => run(|o| sl_conical_eclipse(f(0), f(1), f(2), f(3), o)).map(|c| {
                fl(&[
                    c.umbra,
                    c.penumbra,
                    c.mean_shadow,
                    c.umbra_onset_rad,
                    c.penumbra_onset_rad,
                ])
            }),
            "beta_at" | "eclipse_seasons" => {
                let orbit = SlCircularOrbit {
                    radius_m: f(0),
                    inclination_rad: f(1),
                    raan_rad: f(2),
                    node_rate_rad_s: f(3),
                    period_s: f(4),
                };
                if row.function == "beta_at" {
                    return run(|o| sl_beta_at(&raw const orbit, f(5), f(6), o)).map(|x| fl(&[x]));
                }
                let mut len = usize::MAX;
                let sized = run(|s| {
                    sl_eclipse_seasons(
                        &raw const orbit,
                        f(5),
                        f(6),
                        f(7),
                        f(8),
                        f(9),
                        s,
                        ptr::null_mut(),
                        0,
                        &raw mut len,
                    )
                });
                let summary = match sized {
                    Ok(s) => s,
                    Err(status) => {
                        assert_eq!(len, usize::MAX, "a refusal wrote the length");
                        return Err(status);
                    }
                };
                assert_eq!(len, summary.seasons + summary.full_sun);
                let mut windows = vec![
                    SlWindow {
                        rise_s: 0.0,
                        set_s: 0.0
                    };
                    len
                ];
                let mut again = 0;
                let filled = run(|s| {
                    sl_eclipse_seasons(
                        &raw const orbit,
                        f(5),
                        f(6),
                        f(7),
                        f(8),
                        f(9),
                        s,
                        windows.as_mut_ptr(),
                        len,
                        &raw mut again,
                    )
                })
                .expect("the second call answers as the first");
                assert_eq!((again, filled), (len, summary));
                let mut out = vec![Tok::I(summary.seasons as u64)];
                for w in &windows[..summary.seasons] {
                    out.extend(fl(&[w.rise_s, w.set_s]));
                }
                out.push(Tok::I(summary.full_sun as u64));
                for w in &windows[summary.seasons..] {
                    out.extend(fl(&[w.rise_s, w.set_s]));
                }
                out.extend(enc(summary.least_beta_rad));
                out.extend(enc(summary.longest_eclipse_s));
                Ok(out)
            }
            "illuminated_cosine" => {
                let p = panel(&a[0..4]);
                run(|o| sl_illuminated_cosine(&raw const p, f(4), f(5), f(6), o)).map(|x| fl(&[x]))
            }
            "mean_cosine" => {
                let p = panel(&a[0..4]);
                run(|o| sl_mean_cosine(&raw const p, f(4), f(5), o)).map(|x| fl(&[x]))
            }
            "solar_irradiance" => run(|o| sl_solar_irradiance(f(0), o)).map(|x| fl(&[x])),
            "eclipse_half_angles" => {
                let shadow = shadow_tag(a[4].s());
                run(|o| sl_eclipse_half_angles(f(0), f(1), f(2), f(3), shadow, o))
                    .map(|e| enc(e).to_vec())
            }
            "solar_array_effective_area" => {
                let array = SlSolarArray {
                    area_m2: f(0),
                    efficiency: f(1),
                    loss_per_year: f(2),
                    years: f(3),
                    temperature_coefficient: f(4),
                    temperature_offset_k: f(5),
                };
                run(|o| sl_solar_array_effective_area(&raw const array, o)).map(|x| fl(&[x]))
            }
            "power_budget" => {
                let input = SlPowerInput {
                    orbit_radius_m: f(0),
                    body_radius_m: f(1),
                    sun_distance_m: f(2),
                    beta_rad: f(3),
                    period_s: f(4),
                    shadow: shadow_tag(a[5].s()),
                    panel: panel(&a[6..10]),
                    array: SlSolarArray {
                        area_m2: f(10),
                        efficiency: f(11),
                        loss_per_year: f(12),
                        years: f(13),
                        temperature_coefficient: f(14),
                        temperature_offset_k: f(15),
                    },
                    load_w: f(16),
                    battery: SlBattery {
                        capacity_j: f(17),
                        charge_efficiency: f(18),
                        discharge_efficiency: f(19),
                    },
                };
                run(|o| sl_power_budget(&raw const input, o)).map(|b| {
                    [
                        b.eclipse_half_angle_rad,
                        b.eclipse_duration_s,
                        b.mean_cosine,
                        b.mean_array_power_w,
                        b.array_energy_j,
                        b.margin_j,
                        b.depth_of_discharge,
                    ]
                    .into_iter()
                    .flat_map(enc)
                    .collect()
                })
            }
            "plate_view_factor" => run(|o| sl_plate_view_factor(f(0), f(1), o)).map(|x| fl(&[x])),
            "absorbed_flux" => {
                let e = exposure(&a[0..14]);
                run(|o| sl_absorbed_flux(&raw const e, f(14), o)).map(|q| enc(q).to_vec())
            }
            "mean_absorbed_flux" => {
                let e = exposure(&a[0..14]);
                run(|o| sl_mean_absorbed_flux(&raw const e, o)).map(|q| enc(q).to_vec())
            }
            "radiator_area" => {
                let e = exposure(&a[0..14]);
                run(|o| sl_radiator_area(&raw const e, f(14), f(15), o)).map(|s| {
                    let mut out = enc(s.orbit_average_m2).to_vec();
                    if s.has_sufficient {
                        out.push(Tok::F(s.sufficient_m2));
                    } else {
                        assert_eq!(s.sufficient_m2.to_bits(), 0, "no area is +0");
                        out.push(Tok::None);
                    }
                    out
                })
            }
            "radiator_area_at" => {
                let e = exposure(&a[0..14]);
                run(|o| sl_radiator_area_at(&raw const e, f(14), f(15), f(16), o))
                    .map(|q| enc(q).to_vec())
            }
            "thermal_balance" => {
                let e = exposure(&a[0..14]);
                let node = SlThermalNode {
                    area_m2: f(14),
                    capacity_j_k: f(15),
                    internal_heat_w: f(16),
                    period_s: f(17),
                };
                run(|o| sl_thermal_balance(&raw const e, &raw const node, o)).map(|b| {
                    let mut out: Vec<Tok> = [
                        b.mean_absorbed_flux_w_m2,
                        b.equilibrium_k,
                        b.time_constant_s,
                        b.minimum_k,
                        b.maximum_k,
                    ]
                    .into_iter()
                    .flat_map(enc)
                    .collect();
                    out.push(Tok::I(u64::from(b.iterations)));
                    out
                })
            }
            "hohmann" => run(|o| sl_hohmann(f(0), f(1), f(2), o))
                .map(|h| fl(&[h.first_mps, h.second_mps, h.time_s])),
            "semi_major_axis_correction" => {
                run(|o| sl_semi_major_axis_correction(f(0), f(1), f(2), o)).map(|x| fl(&[x]))
            }
            "inclination_correction" => {
                run(|o| sl_inclination_correction(f(0), f(1), f(2), o)).map(|x| fl(&[x]))
            }
            "circular_node_rate" => {
                let field = SlJ2Field {
                    mu: f(2),
                    radius_m: f(3),
                    j2: f(4),
                };
                run(|o| sl_circular_node_rate(f(0), f(1), &raw const field, o)).map(|x| fl(&[x]))
            }
            "plane_spread_by_time" | "plane_spread_by_drift_orbit" => {
                let field = SlJ2Field {
                    mu: f(4),
                    radius_m: f(5),
                    j2: f(6),
                };
                let call = if row.function == "plane_spread_by_time" {
                    sl_plane_spread_by_time
                } else {
                    sl_plane_spread_by_drift_orbit
                };
                run(|o| call(f(0), f(1), f(2), f(3), &raw const field, f(7), o))
                    .map(|p| fl(&[p.drift_axis_m, p.delta_v_mps, p.time_s]))
            }
            "phasing" => run(|o| sl_phasing(f(0), f(1), index(&a[2]), f(3), f(4), o)).map(|p| {
                fl(&[
                    p.semi_major_axis_m,
                    p.other_apsis_m,
                    p.delta_v_mps,
                    p.time_s,
                ])
            }),
            "drag_makeup" => run(|o| sl_drag_makeup(f(0), f(1), f(2), f(3), o)).map(|x| fl(&[x])),
            "avoidance_allowance" => {
                run(|o| sl_avoidance_allowance(f(0), f(1), o)).map(|x| fl(&[x]))
            }
            "deorbit" => run(|o| sl_deorbit(f(0), f(1), f(2), o)).map(|x| fl(&[x])),
            "delta_v_budget" => {
                let n = a[0].i() as usize;
                let items: Vec<SlDeltaVItem> = (0..n)
                    .map(|k| SlDeltaVItem {
                        kind: match a[1 + 4 * k].s() {
                            "impulse" => 0,
                            "rate" => 1,
                            other => panic!("no kind {other}"),
                        },
                        value: f(2 + 4 * k),
                        seconds: f(3 + 4 * k),
                        margin: f(4 + 4 * k),
                    })
                    .collect();
                // An empty list goes as the null pointer the header allows.
                let p = if n == 0 { ptr::null() } else { items.as_ptr() };
                run(|o| sl_delta_v_budget(p, n, o)).map(|x| fl(&[x]))
            }
            "edelbaum_delta_v" => {
                run(|o| sl_edelbaum_delta_v(f(0), f(1), f(2), o)).map(|x| fl(&[x]))
            }
            "king_hele_rates" => run(|o| sl_king_hele_rates(f(0), f(1), f(2), f(3), f(4), f(5), o))
                .map(|k| {
                    fl(&[
                        k.semi_major_axis_rate,
                        k.eccentricity_rate,
                        k.semi_major_axis_bound,
                        k.eccentricity_bound,
                    ])
                }),
            "semi_analytic_lifetime" => {
                let air = SlExponentialAtmosphere {
                    ballistic_coefficient: f(0),
                    reference_density: f(1),
                    reference_altitude_m: f(2),
                    scale_height_m: f(3),
                    earth_radius_m: f(4),
                };
                run(|o| {
                    sl_semi_analytic_lifetime(
                        &raw const air,
                        f(5),
                        f(6),
                        f(7),
                        f(8),
                        f(9),
                        f(10),
                        f(11),
                        o,
                    )
                })
                .map(|l| {
                    let word = match l.outcome {
                        0 => "reentry",
                        1 => "survives",
                        2 => "unresolved",
                        other => panic!("no outcome {other}"),
                    };
                    vec![
                        Tok::word(word),
                        Tok::F(l.seconds),
                        Tok::F(l.perigee_altitude_m),
                    ]
                })
            }
            "lifetime_rules" => {
                let rule = index(&a[0]);
                run(|o| sl_lifetime_rule(rule, o)).map(|r| {
                    let status = match r.status {
                        0 => "in_force",
                        1 => "guideline",
                        2 => "proposed",
                        other => panic!("no status {other}"),
                    };
                    let limit = if r.has_limit {
                        Tok::I(u64::from(r.limit_years))
                    } else {
                        assert_eq!(r.limit_years, 0, "no limit is 0");
                        Tok::None
                    };
                    vec![
                        Tok::T(rule_text(rule, 0)),
                        Tok::T(rule_text(rule, 1)),
                        Tok::T(rule_text(rule, 2)),
                        Tok::T(rule_text(rule, 3)),
                        Tok::word(status),
                        limit,
                        Tok::T(rule_text(rule, 4)),
                    ]
                })
            }
            "screen_lifetime" => {
                run(|o| sl_screen_lifetime(index(&a[0]), f(1), f(2), o)).map(|v| {
                    vec![Tok::word(match v {
                        0 => "pass",
                        1 => "fail",
                        2 => "straddles",
                        3 => "no_limit",
                        other => panic!("no verdict {other}"),
                    })]
                })
            }
            "conformal_lifetime_window" => {
                run(|o| sl_conformal_lifetime_window(f(0), f(1), o)).map(|w| enc(w).to_vec())
            }
            "censored_lifetime_window" => {
                run(|o| sl_censored_lifetime_window(f(0), f(1), o)).map(|w| enc(w).to_vec())
            }
            "assessment_percentile" => run(|o| sl_assessment_percentile(f(0), o)).map(|x| fl(&[x])),
            "expected_impacts" | "cumulative_collision_probability" => {
                let n = a[0].i() as usize;
                let segments: Vec<SlFluxSegment> = (0..n)
                    .map(|k| SlFluxSegment {
                        flux: f(1 + 2 * k),
                        duration_s: f(2 + 2 * k),
                    })
                    .collect();
                let p = if n == 0 {
                    ptr::null()
                } else {
                    segments.as_ptr()
                };
                let call = if row.function == "expected_impacts" {
                    sl_expected_impacts
                } else {
                    sl_cumulative_collision_probability
                };
                run(|o| call(p, n, f(1 + 2 * n), o)).map(|x| fl(&[x]))
            }
            "poisson_probability" => run(|o| sl_poisson_probability(f(0), o)).map(|x| fl(&[x])),
            "encounter_rate" => run(|o| sl_encounter_rate(f(0), f(1), f(2), o)).map(|x| fl(&[x])),
            "isotropic_mean_relative_speed" => {
                run(|o| sl_isotropic_mean_relative_speed(f(0), f(1), o)).map(|x| fl(&[x]))
            }
            "shell_volume" => run(|o| sl_shell_volume(f(0), f(1), o)).map(|x| fl(&[x])),
            "radial_time_fraction" => {
                let orbit = SlApsides {
                    perigee_m: f(0),
                    apogee_m: f(1),
                };
                run(|o| sl_radial_time_fraction(&raw const orbit, f(2), f(3), o)).map(|x| fl(&[x]))
            }
            "spatial_density" => {
                let n = a[0].i() as usize;
                let orbits: Vec<SlApsides> = (0..n)
                    .map(|k| SlApsides {
                        perigee_m: f(1 + 2 * k),
                        apogee_m: f(2 + 2 * k),
                    })
                    .collect();
                let m = a[1 + 2 * n].i() as usize;
                let edges: Vec<f64> = (0..m).map(|k| f(2 + 2 * n + k)).collect();
                let bins = m.saturating_sub(1);
                let sentinel = f64::from_bits(0x5A5A_5A5A_5A5A_5A5A);
                let mut density = vec![sentinel; bins];
                let held = run(|o| {
                    sl_spatial_density(
                        orbits.as_ptr(),
                        n,
                        edges.as_ptr(),
                        m,
                        density.as_mut_ptr(),
                        o,
                    )
                });
                if held.is_err() {
                    assert!(
                        density.iter().all(|d| d.to_bits() == sentinel.to_bits()),
                        "a refusal wrote densities"
                    );
                }
                held.map(|h| {
                    let mut out = vec![Tok::I(bins as u64)];
                    out.extend(fl(&density));
                    out.push(Tok::F(h));
                    out
                })
            }
            "pc_threshold_radii" => run(|o| sl_pc_threshold_radii(f(0), f(1), f(2), o))
                .map(|r| fl(&[r.inner_m, r.outer_m])),
            "ground_sample_distance" => {
                run(|o| sl_ground_sample_distance(f(0), f(1), f(2), f(3), o)).map(|g| {
                    fl(&[
                        g.cross_track_m,
                        g.along_track_m,
                        g.slant_range_m,
                        g.incidence_rad,
                    ])
                })
            }
            "ground_displacement" => {
                let (los, normal, offset) = (vec3(&a[0..3]), vec3(&a[3..6]), vec3(&a[7..10]));
                run(|o| {
                    sl_ground_displacement(
                        &raw const los,
                        &raw const normal,
                        f(6),
                        &raw const offset,
                        o,
                    )
                })
                .map(|d| fl(&[d.x, d.y, d.z]))
            }
            "optical_swath" => run(|o| sl_optical_swath(f(0), f(1), f(2), f(3), o))
                .map(|s| fl(&[s.lower_edge_m, s.upper_edge_m, s.width_m])),
            "diffraction_cutoff" => run(|o| sl_diffraction_cutoff(f(0), f(1), o)).map(|x| fl(&[x])),
            "diffraction_mtf" => run(|o| sl_diffraction_mtf(f(0), f(1), o)).map(|x| fl(&[x])),
            "box_mtf" => run(|o| sl_box_mtf(f(0), f(1), o)).map(|x| fl(&[x])),
            "jitter_mtf" => run(|o| sl_jitter_mtf(f(0), f(1), o)).map(|x| fl(&[x])),
            "giqe5_weighted_gsd" => run(|o| sl_giqe5_weighted_gsd(f(0), f(1), o)).map(|x| fl(&[x])),
            "giqe5_weighted_rer" => run(|o| sl_giqe5_weighted_rer(f(0), f(1), o)).map(|x| fl(&[x])),
            "giqe5_niirs" => run(|o| sl_giqe5_niirs(f(0), f(1), f(2), f(3), o)).map(|x| fl(&[x])),
            "system_mtf" => {
                let chain = SlMtfChain {
                    cutoff: f(0),
                    detector_width_m: f(1),
                    smear_length_m: f(2),
                    jitter_sigma_m: f(3),
                };
                run(|o| sl_system_mtf(&raw const chain, f(4), o)).map(|x| fl(&[x]))
            }
            "signal_electrons" => {
                let r = radiometry(&a[0..7]);
                run(|o| sl_signal_electrons(&raw const r, o)).map(|x| fl(&[x]))
            }
            "imaging_snr" => {
                let r = radiometry(&a[0..7]);
                let noise = SlDetectorNoise {
                    dark_current: f(7),
                    read_noise: f(8),
                };
                run(|o| sl_imaging_snr(&raw const r, &raw const noise, o))
                    .map(|s| fl(&[s.signal, s.noise, s.snr]))
            }
            "slant_range_resolution" => {
                run(|o| sl_slant_range_resolution(f(0), o)).map(|x| fl(&[x]))
            }
            "ground_range_resolution" => {
                run(|o| sl_ground_range_resolution(f(0), f(1), f(2), f(3), o)).map(|x| fl(&[x]))
            }
            "doppler_bandwidth" => {
                run(|o| sl_doppler_bandwidth(f(0), f(1), f(2), o)).map(|x| fl(&[x]))
            }
            "azimuth_resolution" => {
                run(|o| sl_azimuth_resolution(f(0), f(1), f(2), f(3), f(4), o)).map(|x| fl(&[x]))
            }
            "nesz" => {
                let radar = SlSarRadar {
                    average_power_w: f(0),
                    antenna_gain: f(1),
                    wavelength_m: f(2),
                    bandwidth_hz: f(3),
                    system_temperature_k: f(4),
                    losses: f(5),
                    platform_speed_mps: f(6),
                };
                run(|o| sl_nesz(&raw const radar, f(7), f(8), f(9), o)).map(|x| fl(&[x]))
            }
            "distributed_target_snr" => {
                run(|o| sl_distributed_target_snr(f(0), f(1), o)).map(|s| {
                    if s.noise_free {
                        assert_eq!(s.ratio.to_bits(), 0, "noise-free carries +0");
                        vec![Tok::word("noise_free")]
                    } else {
                        vec![Tok::word("finite"), Tok::F(s.ratio)]
                    }
                })
            }
            "pulse_timing_times" => {
                let g = pulse_geometry(&a[0..6]);
                run(|o: *mut [f64; 3]| sl_pulse_timing_times(&raw const g, o.cast()))
                    .map(|t| fl(&t))
            }
            "pulse_echo_band" => {
                let g = pulse_geometry(&a[0..6]);
                run(|o| sl_pulse_echo_band(&raw const g, index(&a[6]), o)).map(band)
            }
            "pulse_nadir_band" => {
                let g = pulse_geometry(&a[0..6]);
                run(|o| sl_pulse_nadir_band(&raw const g, index(&a[6]), o)).map(band)
            }
            "pulse_timing_at" => {
                let g = pulse_geometry(&a[0..6]);
                run(|o| sl_pulse_timing_at(&raw const g, f(6), o)).map(|v| {
                    let word = match v.kind {
                        0 => "clear",
                        1 => "transmit_in_window",
                        2 => "nadir_in_window",
                        other => panic!("no timing {other}"),
                    };
                    vec![Tok::word(word), Tok::I(u64::from(v.pulses))]
                })
            }
            other => panic!("{other} has no C entry point in this test"),
        }
    }
}

/// The status the header names for a refusal: a double that is not finite is the caller's error,
/// a computation that broke down is `SL_ERR_COMPUTE`, and every other refusal is the model's.
fn expected_status(row: &Row, variant: &str) -> i32 {
    // The two arguments whose infinity is a value, not an error.
    let infinity_allowed = |i: usize| {
        matches!(
            (row.function.as_str(), i),
            ("screen_lifetime", 2) | ("poisson_probability", 0)
        )
    };
    let not_finite = row.args.iter().enumerate().any(|(i, t)| match t {
        Tok::F(x) if infinity_allowed(i) => x.is_nan(),
        Tok::F(x) => !x.is_finite(),
        _ => false,
    });
    if not_finite {
        SL_ERR_INVALID_ARGUMENT
    } else if matches!(variant, "NoConvergence" | "Integration") {
        SL_ERR_COMPUTE
    } else {
        SL_ERR_DOMAIN
    }
}

/// Whether the C ABI answers `row` as the reference does; `Err` says how it does not.
fn check(row: &Row) -> Result<(), String> {
    let got = through_the_c_abi(row);
    match (&row.result, got) {
        (Ok(want), Ok(toks)) => {
            let render = |t: &[Tok]| t.iter().map(Tok::render).collect::<Vec<_>>().join(",");
            if render(want) == render(&toks) {
                Ok(())
            } else {
                Err(format!("answered {} for {}", render(&toks), render(want)))
            }
        }
        (Err(variant), Err(status)) => {
            let want = expected_status(row, variant);
            if status == want {
                Ok(())
            } else {
                Err(format!(
                    "refused with {status} for {variant}, the header says {want}"
                ))
            }
        }
        (Ok(_), Err(status)) => Err(format!("refused with {status} an answered row")),
        (Err(variant), Ok(_)) => Err(format!("answered a row the API refuses with {variant}")),
    }
}

/// The rows whose orbit integral Miri does not finish in five minutes, held by a test of their own
/// that `just miri` excludes by name; every other row, and so every function, stays under Miri.
const LONG_UNDER_MIRI: [(&str, &str); 2] = [
    ("thermal_balance", "quasi-static"),
    ("thermal_balance", "two-faces-light"),
];

/// Checks the rows `LONG_UNDER_MIRI` names, or all the others, and returns how many were checked and
/// how many of them are refusals.
fn check_rows(long: bool) -> (usize, usize) {
    let rows: Vec<Row> = fixture()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(Row::parse)
        .filter(|r| LONG_UNDER_MIRI.contains(&(r.function.as_str(), r.case.as_str())) == long)
        .collect();
    let failures: Vec<String> = rows
        .iter()
        .filter_map(|r| {
            check(r)
                .err()
                .map(|why| format!("{} {}: {why}", r.function, r.case))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let refused = rows.iter().filter(|r| r.result.is_err()).count();
    (rows.len(), refused)
}

/// S2: every row of the reference but the two long ones through its `sl_*` entry point, to the bit
/// or to the status.
#[test]
fn every_row_is_the_c_abi_s_answer_to_the_bit() {
    assert_eq!(check_rows(false), (277, 118), "every row is counted");
}

/// S2: the two rows left, so that the two tests hold all 279.
#[test]
fn the_long_rows_are_the_c_abi_s_answer_to_the_bit() {
    assert_eq!(check_rows(true), (2, 0), "every row is counted");
}

/// Rule 16: the row check sees a flipped bit, a refusal answered, and a wrong status.
#[test]
fn the_row_check_sees_a_planted_defect() {
    let rows: Vec<Row> = fixture()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(Row::parse)
        .collect();
    let answered = rows
        .iter()
        .find(|r| r.function == "power_budget" && r.result.is_ok())
        .expect("an answered budget");
    let mut flipped = answered.clone();
    if let Ok(t) = &mut flipped.result {
        t[5] = Tok::F(f64::from_bits(t[5].f().to_bits() ^ 1));
    }
    assert!(check(answered).is_ok() && check(&flipped).is_err());

    let mut refused = answered.clone();
    refused.result = Err("BadLoad".to_owned());
    assert!(check(&refused).is_err(), "an answer where a refusal is due");

    let domain = rows
        .iter()
        .find(|r| r.function == "hohmann" && r.result.is_err())
        .expect("a refused transfer");
    let mut nan = domain.clone();
    nan.args[1] = Tok::F(f64::NAN);
    assert!(check(domain).is_ok());
    assert_eq!(expected_status(&nan, "Radius"), SL_ERR_INVALID_ARGUMENT);
    let mut computed = domain.clone();
    computed.result = Err("Integration".to_owned());
    assert!(
        check(&computed).is_err(),
        "a domain status where a compute status is due"
    );
}

/// Every pointer argument of the section refuses null with `SL_ERR_INVALID_ARGUMENT`, and writes
/// nothing.
#[test]
fn every_pointer_refuses_null() {
    let sun = SlVec3 {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    let mut x = 0.0;
    let px = &raw mut x;
    // SAFETY: null where the case says so, live locals elsewhere.
    let statuses = unsafe {
        [
            sl_beta_angle(0.0, 0.5, ptr::null(), px),
            sl_beta_angle(0.0, 0.5, &raw const sun, ptr::null_mut()),
            sl_critical_beta(7e6, 6.4e6, ptr::null_mut()),
            sl_mean_cosine(ptr::null(), 0.0, 1.0, px),
            sl_power_budget(ptr::null(), ptr::null_mut()),
            sl_thermal_balance(ptr::null(), ptr::null(), ptr::null_mut()),
            sl_mean_absorbed_flux(ptr::null(), ptr::null_mut()),
            sl_circular_node_rate(7e6, 1.0, ptr::null(), px),
            sl_delta_v_budget(ptr::null(), 1, px),
            sl_delta_v_budget(ptr::null(), 0, ptr::null_mut()),
            sl_semi_analytic_lifetime(
                ptr::null(),
                1.0,
                1.0,
                1.0,
                1.0,
                0.0,
                1.0,
                1.0,
                ptr::null_mut(),
            ),
            sl_lifetime_rule(0, ptr::null_mut()),
            sl_screen_lifetime(0, 1.0, 2.0, ptr::null_mut()),
            sl_expected_impacts(ptr::null(), 2, 1.0, px),
            sl_radial_time_fraction(ptr::null(), 1.0, 2.0, px),
            sl_spatial_density(
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            sl_spatial_density(ptr::null(), 0, ptr::null(), 3, ptr::null_mut(), px),
            sl_ground_displacement(
                ptr::null(),
                &raw const sun,
                1.0,
                &raw const sun,
                ptr::null_mut(),
            ),
            sl_system_mtf(ptr::null(), 1.0, px),
            sl_imaging_snr(ptr::null(), ptr::null(), ptr::null_mut()),
            sl_nesz(ptr::null(), 1.0, 1.0, 1.0, px),
            sl_pulse_timing_at(ptr::null(), 1.0, ptr::null_mut()),
            sl_pulse_timing_times(ptr::null(), ptr::null_mut()),
            sl_eclipse_seasons(
                ptr::null(),
                1.0,
                1.0,
                0.0,
                1.0,
                1.0,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ),
        ]
    };
    for (i, s) in statuses.iter().enumerate() {
        assert_eq!(*s, SL_ERR_INVALID_ARGUMENT, "case {i}");
    }
    assert_eq!(x.to_bits(), 0, "a refusal wrote through the out pointer");
}

/// A tag outside its enum, a face count other than 1 or 2, and a rule past the table are the
/// caller's error, not the model's.
#[test]
fn a_tag_outside_its_enum_is_an_invalid_argument() {
    let mut x = f64::from_bits(0x5A5A_5A5A_5A5A_5A5A);
    let bad_panel = SlPanel {
        law: 5,
        normal: SlVec3 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        },
    };
    let mut half = SlEnclosure {
        lower: 0.0,
        upper: 0.0,
    };
    let exposure = |faces: u32, shadow: i32| SlThermalExposure {
        orbit_radius_m: 6.9e6,
        body_radius_m: 6.378_137e6,
        sun_distance_m: 1.495_978_707e11,
        beta_rad: 0.3,
        shadow,
        albedo: 0.3,
        earth_infrared_w_m2: 230.0,
        radiator: SlRadiator {
            normal: SlVec3 {
                x: -1.0,
                y: 0.0,
                z: 0.0,
            },
            faces,
            emittance: 0.85,
            absorptance: 0.2,
            drawn_off: 0.0,
        },
    };
    let (three_faces, bad_shadow, good) = (exposure(3, 0), exposure(1, 2), exposure(1, 0));
    let item = SlDeltaVItem {
        kind: 2,
        value: 1.0,
        seconds: 0.0,
        margin: 0.0,
    };
    let mut limit = SlLifetimeRuleLimit {
        status: -1,
        has_limit: false,
        limit_years: 7,
    };
    let mut verdict = -1;
    let rules = u32::try_from(sl_lifetime_rule_count()).expect("a handful of rules");
    // SAFETY: live locals throughout.
    unsafe {
        for s in [
            sl_mean_cosine(&raw const bad_panel, 0.0, 1.0, &raw mut x),
            sl_eclipse_half_angles(7e6, 6.4e6, 1.5e11, 0.0, 2, &raw mut half),
            sl_eclipse_half_angles(7e6, 6.4e6, 1.5e11, 0.0, -1, &raw mut half),
            sl_mean_absorbed_flux(&raw const three_faces, &raw mut half),
            sl_mean_absorbed_flux(&raw const bad_shadow, &raw mut half),
            sl_delta_v_budget(&raw const item, 1, &raw mut x),
            sl_lifetime_rule(rules, &raw mut limit),
            sl_screen_lifetime(rules, 1.0, 2.0, &raw mut verdict),
        ] {
            assert_eq!(s, SL_ERR_INVALID_ARGUMENT);
        }
        assert_eq!(x.to_bits(), 0x5A5A_5A5A_5A5A_5A5A);
        assert_eq!((half.lower, half.upper), (0.0, 0.0));
        assert_eq!((limit.status, limit.limit_years, verdict), (-1, 7, -1));
        assert_eq!(sl_mean_absorbed_flux(&raw const good, &raw mut half), SL_OK);
        assert_eq!(sl_lifetime_rule(rules - 1, &raw mut limit), SL_OK);
        // A rule or a field that does not exist has no text.
        let mut buf = [0x5A_u8; 8];
        for (rule, field) in [(rules, 0), (0, 5), (0, -1)] {
            assert_eq!(
                sl_lifetime_rule_text(rule, field, buf.as_mut_ptr().cast(), buf.len()),
                0
            );
        }
        assert_eq!(buf, [0x5A; 8], "no text, nothing written");
    }
}

/// A buffer too small for the windows is refused with the length it needs, and neither the windows
/// nor the summary are written.
#[test]
fn a_short_season_buffer_reports_its_length() {
    let orbit = SlCircularOrbit {
        radius_m: 6_378_137.0 + 700e3,
        inclination_rad: 1.713_7,
        raan_rad: 0.5,
        node_rate_rad_s: 1.99e-7,
        period_s: 5_928.0,
    };
    let year = 365.25 * 86_400.0;
    let mut summary = SlEclipseSummary {
        seasons: 9_999,
        full_sun: 9_999,
        least_beta_rad: SlEnclosure {
            lower: 0.0,
            upper: 0.0,
        },
        longest_eclipse_s: SlEnclosure {
            lower: 0.0,
            upper: 0.0,
        },
    };
    let mut one = [SlWindow {
        rise_s: 0.0,
        set_s: 0.0,
    }];
    let mut len = 0;
    // SAFETY: live locals; `one` holds one window.
    let status = unsafe {
        sl_eclipse_seasons(
            &raw const orbit,
            6_378_137.0,
            8.5e8,
            0.0,
            year,
            1.0,
            &raw mut summary,
            one.as_mut_ptr(),
            0,
            &raw mut len,
        )
    };
    assert_eq!(status, SL_ERR_BUFFER_TOO_SMALL);
    assert_eq!(
        len, 1,
        "the year is one eclipse season, as the reference has it"
    );
    assert_eq!((one[0].rise_s, one[0].set_s), (0.0, 0.0), "nothing written");
    assert_eq!((summary.seasons, summary.full_sun), (9_999, 9_999));
}
