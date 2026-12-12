//! The scenario file: reader and writer inverse to the bit, and every malformed file a typed error.
//!
//! The gate is G1, the identity `parse_scenario ∘ write_scenario = id` on every valid scenario,
//! drawn by proptest over every section and over the whole binary64 range of each number (any
//! finite bit pattern where the domain allows it). The golden files are canonical, so the converse
//! `write_scenario ∘ parse_scenario` is the identity on their bytes. The refusals are a table: each
//! malformed file, the error it must give, and its line.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use proptest::prelude::*;
use spacelab_core::UtcDateTime;
use spacelab_scenario::{
    CollisionRisk, ContactPlan, ContactRate, DeltaVItem, DeltaVKind, EarthOrientation, Faces,
    FieldOfView, ForceModel, GroundPoint, LifetimeAtmosphere, LifetimeForecast, LifetimeRule,
    LifetimeScreening, LongRunCoverage, OpticalDesign, Orbit, Output, PanelAttitude, PowerBudget,
    RepeatCycle, Request, Rule, SarDesign, Scenario, ScenarioError, Section, Sensor, Shadow,
    ThermalBalance, ThermalCase, TimeSystem, WalkerPattern, WalkerShell, Zone, ZoneAccess,
    format_real, parse_scenario, write_scenario,
};

const GOLDEN: [(&str, &str); 6] = [
    ("leo_imaging", include_str!("golden/leo_imaging.scn")),
    ("j2_tt", include_str!("golden/j2_tt.scn")),
    ("minimal", include_str!("golden/minimal.scn")),
    ("small_run", include_str!("golden/small_run.scn")),
    ("long_run", include_str!("golden/long_run.scn")),
    (
        "lifetime_forecast",
        include_str!("golden/lifetime_forecast.scn"),
    ),
];

/// Every golden file is canonical: read and written back, it is the same bytes (G1, the converse
/// direction, on the files a user is shown).
#[test]
fn every_golden_file_reads_and_writes_back_to_its_own_bytes() {
    for (name, text) in GOLDEN {
        let scenario = parse_scenario(text).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(write_scenario(&scenario), text, "{name}");
    }
}

#[test]
fn the_full_golden_file_holds_every_section() {
    let s = parse_scenario(GOLDEN[0].1).unwrap();
    assert_eq!(s.comments.len(), 2);
    assert_eq!(s.orbits.len(), 1);
    assert_eq!(s.orbits[0].comments, ["A dawn-dusk orbit at 700 km."]);
    assert_eq!(s.walkers[0].planes * s.walkers[0].per_plane, 12);
    assert_eq!(s.sensors.len(), 2);
    assert!(matches!(s.sensors[1].fov, FieldOfView::Rectangle { .. }));
    assert_eq!(
        (s.stations.len(), s.targets.len(), s.zones.len()),
        (2, 1, 1)
    );
    assert_eq!(s.zones[0].vertices_deg.len(), 4);
    assert_eq!(s.outputs.len(), 5);
    assert_eq!(s.satellite_names().len(), 13);
    assert_eq!(s.satellite_names()[1], "W-1-1");
    assert_eq!(s.satellite_names()[12], "W-3-4");
    let j2 = parse_scenario(GOLDEN[1].1).unwrap();
    assert_eq!(j2.time_system, TimeSystem::Tt);
    assert_eq!(j2.epoch.second(), 32.184);
    assert!(matches!(j2.force_model, ForceModel::J2Secular { j2, .. } if j2 == 0.001_082_626_68));
}

fn finite() -> impl Strategy<Value = f64> {
    any::<u64>()
        .prop_map(f64::from_bits)
        .prop_filter("finite", |x| x.is_finite())
}

fn positive() -> impl Strategy<Value = f64> {
    // Every positive finite double, subnormals included.
    (1_u64..0x7ff0_0000_0000_0000).prop_map(f64::from_bits)
}

fn name() -> impl Strategy<Value = String> {
    "[A-Za-z0-9_.+-]{1,12}"
}

fn text() -> impl Strategy<Value = String> {
    "[A-Za-z0-9 ,.=()/*-]{0,24}"
        .prop_filter("line text", |t| t.trim() == t.as_str() && !t.ends_with(']'))
}

fn epoch() -> impl Strategy<Value = UtcDateTime> {
    (
        1972_i32..2100,
        1_u8..=12,
        1_u8..=28,
        0_u8..24,
        0_u8..60,
        0.0_f64..60.0,
    )
        .prop_map(|(y, mo, d, h, mi, s)| UtcDateTime::new(y, mo, d, h, mi, s).unwrap())
}

fn force_model() -> impl Strategy<Value = ForceModel> {
    prop_oneof![
        positive().prop_map(|gm_km3_s2| ForceModel::TwoBody { gm_km3_s2 }),
        (positive(), finite(), positive()).prop_map(|(gm_km3_s2, j2, reference_radius_km)| {
            ForceModel::J2Secular {
                gm_km3_s2,
                j2,
                reference_radius_km,
            }
        }),
    ]
}

fn orbit() -> impl Strategy<Value = Orbit> {
    (
        prop::collection::vec(text(), 0..2),
        name(),
        positive(),
        0.0_f64..1.0,
        0.0_f64..=180.0,
        (finite(), finite(), finite()),
    )
        .prop_map(|(comments, name, a, e, i, (raan, argp, nu))| Orbit {
            comments,
            name,
            semi_major_axis_km: a,
            eccentricity: e,
            inclination_deg: i,
            raan_deg: raan,
            arg_of_pericenter_deg: argp,
            true_anomaly_deg: nu,
        })
}

fn walker() -> impl Strategy<Value = WalkerShell> {
    (1_u32..5, 1_u32..5)
        .prop_flat_map(|(planes, per_plane)| {
            (
                Just(planes),
                Just(per_plane),
                0..planes,
                name(),
                positive(),
                0.0_f64..=180.0,
                any::<bool>(),
            )
        })
        .prop_map(
            |(planes, per_plane, phasing, name, a, i, star)| WalkerShell {
                comments: Vec::new(),
                name,
                pattern: if star {
                    WalkerPattern::Star
                } else {
                    WalkerPattern::Delta
                },
                planes,
                per_plane,
                phasing,
                semi_major_axis_km: a,
                inclination_deg: i,
            },
        )
}

fn sensor() -> impl Strategy<Value = Sensor> {
    let fov = prop_oneof![
        (0.0_f64..=90.0)
            .prop_filter("positive", |x| *x > 0.0)
            .prop_map(|half_angle_deg| FieldOfView::Cone { half_angle_deg }),
        ((0.0_f64..90.0), (0.0_f64..90.0))
            .prop_filter("positive", |(a, b)| *a > 0.0 && *b > 0.0)
            .prop_map(|(c, a)| FieldOfView::Rectangle {
                cross_track_half_angle_deg: c,
                along_track_half_angle_deg: a,
            }),
    ];
    (name(), fov, prop::option::of(0.0_f64..90.0)).prop_map(|(name, fov, min_elevation_deg)| {
        Sensor {
            comments: Vec::new(),
            name,
            fov,
            min_elevation_deg,
        }
    })
}

fn ground() -> impl Strategy<Value = GroundPoint> {
    (
        name(),
        -90.0_f64..=90.0,
        finite(),
        finite(),
        (-90.0_f64..90.0).prop_filter("inside", |x| *x > -90.0),
    )
        .prop_map(|(name, lat, lon, h, mask)| GroundPoint {
            comments: Vec::new(),
            name,
            latitude_deg: lat,
            longitude_deg: lon,
            height_km: h,
            elevation_mask_deg: mask,
        })
}

fn zone() -> impl Strategy<Value = Zone> {
    (
        name(),
        any::<bool>(),
        (-90.0_f64..=90.0).prop_filter("inside", |x| *x > -90.0),
        prop::collection::vec((-90.0_f64..=90.0, finite()), 3..6),
    )
        .prop_map(|(name, all, mask, vertices_deg)| Zone {
            comments: Vec::new(),
            name,
            access: if all {
                ZoneAccess::All
            } else {
                ZoneAccess::Any
            },
            elevation_mask_deg: mask,
            vertices_deg,
        })
}

/// A Δv item of every kind, each number anywhere in its own domain: the domains that join two
/// numbers are the library's, refused at run time, so the file holds any pair.
fn delta_v_item() -> impl Strategy<Value = DeltaVItem> {
    let inclination = 0.0_f64..=180.0;
    let kind = prop_oneof![
        (positive(), positive()).prop_map(|(from_radius_km, to_radius_km)| DeltaVKind::Hohmann {
            from_radius_km,
            to_radius_km,
        }),
        (positive(), finite()).prop_map(|(semi_major_axis_km, delta_semi_major_axis_km)| {
            DeltaVKind::SemiMajorAxisCorrection {
                semi_major_axis_km,
                delta_semi_major_axis_km,
            }
        }),
        (positive(), finite()).prop_map(|(semi_major_axis_km, delta_inclination_deg)| {
            DeltaVKind::InclinationCorrection {
                semi_major_axis_km,
                delta_inclination_deg,
            }
        }),
        (
            positive(),
            inclination.clone(),
            finite(),
            positive(),
            positive()
        )
            .prop_map(|(a, i, node, time, floor)| DeltaVKind::PlaneSpreadByTime {
                semi_major_axis_km: a,
                inclination_deg: i,
                delta_raan_deg: node,
                drift_time_s: time,
                floor_radius_km: floor,
            }),
        (positive(), inclination, finite(), positive(), positive()).prop_map(
            |(a, i, node, drift, floor)| DeltaVKind::PlaneSpreadByDriftOrbit {
                semi_major_axis_km: a,
                inclination_deg: i,
                delta_raan_deg: node,
                drift_semi_major_axis_km: drift,
                floor_radius_km: floor,
            }
        ),
        (positive(), finite(), 1_u32.., positive()).prop_map(|(a, phase, revolutions, floor)| {
            DeltaVKind::Phasing {
                semi_major_axis_km: a,
                phase_deg: phase,
                revolutions,
                floor_radius_km: floor,
            }
        }),
        (positive(), positive(), positive(), positive()).prop_map(|(a, rho, b, duration)| {
            DeltaVKind::DragMakeup {
                semi_major_axis_km: a,
                density_kg_m3: rho,
                ballistic_coefficient_m2_kg: b,
                duration_s: duration,
            }
        }),
        (non_negative(), non_negative(), positive()).prop_map(|(n, per, duration)| {
            DeltaVKind::Avoidance {
                manoeuvres_per_year: n,
                per_manoeuvre_m_s: per,
                duration_s: duration,
            }
        }),
        (positive(), positive()).prop_map(|(a, perigee)| DeltaVKind::Deorbit {
            semi_major_axis_km: a,
            perigee_radius_km: perigee,
        }),
        (positive(), positive(), finite()).prop_map(|(from, to, di)| DeltaVKind::Edelbaum {
            from_radius_km: from,
            to_radius_km: to,
            delta_inclination_deg: di,
        }),
        non_negative().prop_map(|delta_v_m_s| DeltaVKind::Impulse { delta_v_m_s }),
    ];
    (
        prop::collection::vec(text(), 0..2),
        name(),
        kind,
        non_negative(),
    )
        .prop_map(|(comments, name, kind, margin)| DeltaVItem {
            comments,
            name,
            kind,
            margin,
        })
}

/// A fraction in `(0, 1]`.
fn unit_interval() -> impl Strategy<Value = f64> {
    (0.0_f64..=1.0).prop_filter("positive", |x| *x > 0.0)
}

/// A finite non-negative double, zero included.
fn non_negative() -> impl Strategy<Value = f64> {
    prop_oneof![Just(0.0), positive()]
}

/// Three finite components, not all zero.
fn direction() -> impl Strategy<Value = [f64; 3]> {
    (finite(), finite(), finite())
        .prop_filter("not zero", |(x, y, z)| [x, y, z].iter().any(|c| **c != 0.0))
        .prop_map(|(x, y, z)| [x, y, z])
}

fn shadow() -> impl Strategy<Value = Shadow> {
    prop::sample::select(vec![Shadow::Cylinder, Shadow::Cones])
}

fn power_budget() -> impl Strategy<Value = Request> {
    let attitude = prop_oneof![
        direction().prop_map(|normal| PanelAttitude::OrbitFixed { normal }),
        Just(PanelAttitude::SingleAxis),
        Just(PanelAttitude::TwoAxis),
        direction().prop_map(|normal| PanelAttitude::NadirBodyFixed { normal }),
        direction().prop_map(|normal| PanelAttitude::Inertial { normal }),
    ];
    (
        (
            shadow(),
            attitude,
            positive(),
            unit_interval(),
            0.0_f64..1.0,
        ),
        (
            non_negative(),
            finite(),
            finite(),
            non_negative(),
            positive(),
        ),
        (unit_interval(), unit_interval(), positive()),
    )
        .prop_map(
            |(
                (shadow, attitude, area, efficiency, loss),
                (years, coefficient, offset, load, capacity),
                (charge, discharge, step),
            )| {
                Request::PowerBudget(PowerBudget {
                    shadow,
                    attitude,
                    array_area_m2: area,
                    efficiency,
                    loss_per_year: loss,
                    years,
                    temperature_coefficient_per_k: coefficient,
                    temperature_offset_k: offset,
                    load_w: load,
                    capacity_wh: capacity,
                    charge_efficiency: charge,
                    discharge_efficiency: discharge,
                    step_s: step,
                })
            },
        )
}

/// A thermal case: an albedo and β anywhere in their closed ranges, any non-negative infrared and
/// any positive Sun's distance.
fn thermal_case() -> impl Strategy<Value = ThermalCase> {
    (0.0_f64..=1.0, non_negative(), -90.0_f64..=90.0, positive()).prop_map(
        |(albedo, earth_infrared_w_m2, beta_deg, sun_distance_km)| ThermalCase {
            albedo,
            earth_infrared_w_m2,
            beta_deg,
            sun_distance_km,
        },
    )
}

/// A thermal request; the drawn-off fraction is drawn apart from the absorptance, since the file
/// holds each to its own domain and the library joins them.
fn thermal_balance() -> impl Strategy<Value = Request> {
    (
        (
            direction(),
            prop::sample::select(vec![Faces::One, Faces::Two]),
            unit_interval(),
            0.0_f64..=1.0,
            0.0_f64..=1.0,
        ),
        (positive(), positive(), non_negative(), shadow()),
        (thermal_case(), thermal_case()),
    )
        .prop_map(
            |(
                (radiator_normal, faces, emittance, absorptance, drawn_off),
                (area, capacity, heat, shadow),
                (hot, cold),
            )| {
                Request::ThermalBalance(ThermalBalance {
                    radiator_normal,
                    faces,
                    emittance,
                    absorptance,
                    drawn_off,
                    radiator_area_m2: area,
                    heat_capacity_j_k: capacity,
                    internal_heat_w: heat,
                    shadow,
                    hot,
                    cold,
                })
            },
        )
}

/// An angle strictly inside `(−90°, 90°)`.
fn inside_right_angle() -> impl Strategy<Value = f64> {
    (-90.0_f64..90.0).prop_filter("inside", |x| *x > -90.0)
}

/// An optical design request, each number anywhere in its own domain.
fn optical_design() -> impl Strategy<Value = Request> {
    (
        (
            inside_right_angle(),
            (0.0_f64..90.0).prop_filter("positive", |x| *x > 0.0),
            positive(),
            positive(),
            positive(),
            positive(),
        ),
        (
            non_negative(),
            non_negative(),
            non_negative(),
            non_negative(),
            non_negative(),
        ),
        (
            unit_interval(),
            unit_interval(),
            positive(),
            non_negative(),
            non_negative(),
        ),
    )
        .prop_map(
            |(
                (look, half, focal, pitch, f_number, wavelength),
                (detector, smear, jitter, frequency, radiance),
                (transmission, qe, time, dark, read),
            )| {
                Request::OpticalDesign(OpticalDesign {
                    look_angle_deg: look,
                    half_field_of_view_deg: half,
                    focal_length_mm: focal,
                    pixel_pitch_um: pitch,
                    f_number,
                    wavelength_nm: wavelength,
                    detector_width_um: detector,
                    smear_length_um: smear,
                    jitter_sigma_um: jitter,
                    frequency_per_mm: frequency,
                    radiance_w_m2_sr: radiance,
                    transmission,
                    quantum_efficiency: qe,
                    integration_time_s: time,
                    dark_current_per_s: dark,
                    read_noise: read,
                })
            },
        )
}

/// A SAR design request, each number anywhere in its own domain; the near look is drawn apart from
/// the far, since the file holds each to its own domain and the library joins them.
fn sar_design() -> impl Strategy<Value = Request> {
    (
        (
            inside_right_angle().prop_filter("off nadir", |x| *x != 0.0),
            positive(),
            positive(),
            positive(),
            positive(),
        ),
        (
            positive(),
            non_negative(),
            1.0_f64..=f64::MAX,
            non_negative(),
        ),
        (
            0.0_f64..90.0,
            (0.0_f64..90.0).prop_filter("positive", |x| *x > 0.0),
            positive(),
            non_negative(),
            positive(),
        ),
    )
        .prop_map(
            |(
                (look, wavelength, bandwidth, antenna, power),
                (gain, temperature, losses, sigma0),
                (near, far, pulse, nadir, prf),
            )| {
                Request::SarDesign(SarDesign {
                    look_angle_deg: look,
                    wavelength_m: wavelength,
                    bandwidth_hz: bandwidth,
                    antenna_length_m: antenna,
                    average_power_w: power,
                    antenna_gain: gain,
                    system_temperature_k: temperature,
                    losses,
                    sigma0,
                    near_look_angle_deg: near,
                    far_look_angle_deg: far,
                    pulse_length_s: pulse,
                    nadir_length_s: nadir,
                    prf_hz: prf,
                })
            },
        )
}

/// A probability strictly between 0 and 1.
fn open_unit_interval() -> impl Strategy<Value = f64> {
    (0.0_f64..1.0).prop_filter("positive", |x| *x > 0.0)
}

fn collision_risk() -> impl Strategy<Value = Request> {
    (
        positive(),
        prop::collection::vec(non_negative(), 1..4),
        positive(),
        open_unit_interval(),
        (positive(), positive(), positive(), open_unit_interval()),
    )
        .prop_map(
            |(duration, fluxes, area, limit, (half_width, radius, sigma, threshold))| {
                Request::CollisionRisk(CollisionRisk {
                    segment_duration_s: duration,
                    fluxes_per_m2_s: fluxes,
                    cross_section_m2: area,
                    probability_limit: limit,
                    shell_half_width_km: half_width,
                    hard_body_radius_m: radius,
                    position_sigma_m: sigma,
                    pc_threshold: threshold,
                })
            },
        )
}

/// A contact plan: one to three rate steps, both columns sorted and their repeats dropped, so both
/// rise strictly.
fn contact_plan() -> impl Strategy<Value = Request> {
    (
        positive(),
        (finite(), finite(), positive(), non_negative()),
        prop::collection::vec((positive(), finite()), 1..4),
    )
        .prop_map(|(tolerance, (eirp, g_over_t, frequency, loss), steps)| {
            let mut rates: Vec<f64> = steps.iter().map(|s| s.0).collect();
            let mut cn0: Vec<f64> = steps.iter().map(|s| s.1).collect();
            rates.sort_by(f64::total_cmp);
            cn0.sort_by(f64::total_cmp);
            rates.dedup();
            cn0.dedup();
            Request::ContactPlan(ContactPlan {
                tolerance_s: tolerance,
                eirp_dbw: eirp,
                g_over_t_db_k: g_over_t,
                frequency_hz: frequency,
                zenith_loss_db: loss,
                rates: rates
                    .into_iter()
                    .zip(cn0)
                    .map(|(rate_bps, required_cn0_dbhz)| ContactRate {
                        rate_bps,
                        required_cn0_dbhz,
                    })
                    .collect(),
            })
        })
}

fn lifetime() -> impl Strategy<Value = Request> {
    let elements = (
        positive(),
        0.0_f64..1.0,
        0.0_f64..180.0,
        finite(),
        finite(),
        finite(),
    );
    let forecast = prop::option::of(Just(LifetimeForecast::AnalogCycles));
    let atmosphere = prop_oneof![
        (
            prop_oneof![
                Just(LifetimeAtmosphere::Nrlmsise00),
                Just(LifetimeAtmosphere::Sdtm1)
            ],
            forecast
        ),
        (positive(), finite(), positive(), 0.0_f64..1.0).prop_map(
            |(density, altitude, scale, amplitude)| (
                LifetimeAtmosphere::ExponentialCycle {
                    reference_density_kg_m3: density,
                    reference_altitude_km: altitude,
                    scale_height_km: scale,
                    cycle_amplitude: amplitude,
                },
                None
            )
        ),
    ];
    let sweep = (
        epoch(),
        1_u32..=u32::MAX,
        (positive(), positive(), positive(), positive()),
    );
    let screen = (
        non_negative(),
        text().prop_filter("non-empty", |t| !t.is_empty()),
        prop::sample::subsequence(LifetimeRule::ALL.to_vec(), 1..=5).prop_shuffle(),
    );
    (
        elements,
        (positive(), positive()),
        atmosphere,
        sweep,
        screen,
    )
        .prop_map(
            |(
                (a, e, i, raan, argp, anomaly),
                (cd, area_to_mass),
                (atmosphere, forecast),
                (first_start, starts, (cycle, horizon, chunk, tolerance)),
                (radius, source, rules),
            )| {
                Request::Lifetime(LifetimeScreening {
                    mean_semi_major_axis_km: a,
                    mean_eccentricity: e,
                    mean_inclination_deg: i,
                    mean_raan_deg: raan,
                    mean_arg_of_pericenter_deg: argp,
                    mean_anomaly_deg: anomaly,
                    drag_coefficient: cd,
                    area_to_mass_m2_kg: area_to_mass,
                    atmosphere,
                    forecast,
                    first_start,
                    starts,
                    cycle_s: cycle,
                    horizon_s: horizon,
                    chunk_s: chunk,
                    tolerance_s: tolerance,
                    conformal_radius: radius,
                    conformal_source: source,
                    rules,
                })
            },
        )
}

const fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A long-run request: a sensor from `sensors` or none, and a coprime repeat cycle or none.
fn long_run(sensors: Vec<String>) -> impl Strategy<Value = Request> {
    let sensor = if sensors.is_empty() {
        Just(None).boxed()
    } else {
        prop::option::of(prop::sample::select(sensors)).boxed()
    };
    let repeat = prop::option::of(
        (1_u32..=u32::MAX, 1_u32..=u32::MAX)
            .prop_filter("coprime", |&(np, nd)| gcd(np, nd) == 1)
            .prop_map(|(revolutions, days)| RepeatCycle { revolutions, days }),
    );
    (sensor, repeat)
        .prop_map(|(sensor, repeat)| Request::LongRunCoverage(LongRunCoverage { sensor, repeat }))
}

/// A request; `sensors` names the sensors a k-fold or long-run output may refer to.
fn request(sensors: Vec<String>) -> impl Strategy<Value = Request> {
    let bare = prop::sample::select(vec![Request::Orbits, Request::MinimumSeparation]);
    let long_run = long_run(sensors.clone());
    let delta_v = prop::option::of(non_negative())
        .prop_map(|capacity_m_s| Request::DeltaVBudget { capacity_m_s });
    let design = prop_oneof![
        optical_design(),
        sar_design(),
        collision_risk(),
        contact_plan(),
        lifetime()
    ];
    let access = positive().prop_map(|tolerance_s| Request::AccessWindows { tolerance_s });
    let zones = positive().prop_map(|tolerance_s| Request::ZoneAccess { tolerance_s });
    let track = positive().prop_map(|step_s| Request::GroundTrack { step_s });
    let beta = positive().prop_map(|step_s| Request::BetaAngle { step_s });
    let eclipse = positive().prop_map(|tolerance_s| Request::Eclipse { tolerance_s });
    let power = power_budget();
    let thermal = thermal_balance();
    if sensors.is_empty() {
        prop_oneof![
            bare, access, zones, track, beta, eclipse, power, thermal, delta_v, design, long_run
        ]
        .boxed()
    } else {
        let kfold =
            prop::sample::select(sensors).prop_map(|sensor| Request::KfoldCoverage { sensor });
        prop_oneof![
            bare, access, zones, track, beta, eclipse, power, thermal, delta_v, design, kfold,
            long_run
        ]
        .boxed()
    }
}

fn scenario() -> impl Strategy<Value = Scenario> {
    let header = (
        prop::collection::vec(text(), 0..3),
        text().prop_filter("non-empty", |t| !t.is_empty()),
        epoch(),
        prop::sample::select(vec![TimeSystem::Utc, TimeSystem::Tai, TimeSystem::Tt]),
        positive(),
        force_model(),
        prop::sample::select(vec![
            EarthOrientation::None,
            EarthOrientation::IersFinals2000A,
        ]),
    );
    let bodies = (
        prop::collection::vec(orbit(), 0..3),
        prop::collection::vec(walker(), 0..2),
        prop::collection::vec(sensor(), 0..3),
        prop::collection::vec(ground(), 0..3),
        prop::collection::vec(ground(), 0..3),
        prop::collection::vec(zone(), 0..2),
        prop::collection::vec(delta_v_item(), 0..3),
    );
    (header, bodies)
        .prop_flat_map(|(header, bodies)| {
            let names: Vec<String> = bodies.2.iter().map(|s| s.name.clone()).collect();
            let outputs = prop::collection::vec(
                (prop::collection::vec(text(), 0..2), request(names))
                    .prop_map(|(comments, request)| Output { comments, request }),
                0..5,
            );
            (Just(header), Just(bodies), outputs)
        })
        .prop_map(
            |(
                (comments, name, epoch, time_system, duration_s, force_model, earth_orientation),
                (orbits, walkers, sensors, stations, targets, zones, delta_v_items),
                outputs,
            )| Scenario {
                comments,
                name,
                epoch,
                time_system,
                duration_s,
                force_model,
                earth_orientation,
                orbits,
                walkers,
                sensors,
                stations,
                targets,
                zones,
                delta_v_items,
                outputs,
            },
        )
        // A track's, a β series' or a power scan's step is raised to the study's length, so that no
        // output asks for more samples than `MAX_TRACK_SAMPLES` allows; the step's bits are still
        // any double at least that.
        .prop_map(|mut s| {
            let span = s.duration_s;
            for o in &mut s.outputs {
                if let Request::GroundTrack { step_s }
                | Request::BetaAngle { step_s }
                | Request::PowerBudget(PowerBudget { step_s, .. }) = &mut o.request
                {
                    *step_s = step_s.max(span);
                }
            }
            s
        })
        // Random names can repeat; a repeat is the reader's refusal, tested on its own below.
        .prop_filter("valid", |s| s.validate().is_ok())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// `parse_scenario ∘ write_scenario` is the identity on every valid scenario, to the bit of
    /// every number (G1). `Scenario`'s `==` compares `f64` by value, which would let `-0` pass for
    /// `0`; the second write compares the text, which tells them apart.
    #[test]
    fn reading_what_was_written_gives_the_scenario_back(s in scenario()) {
        let text = write_scenario(&s);
        let back = parse_scenario(&text).map_err(|e| TestCaseError::fail(format!("{e}\n{text}")))?;
        prop_assert_eq!(&back, &s);
        prop_assert_eq!(write_scenario(&back), text);
    }

    /// The shortest decimal reads back to the same bits over the whole binary64 range, either side
    /// of the switch to an exponent.
    #[test]
    fn every_finite_double_reads_back_from_its_text(x in finite()) {
        let back: f64 = format_real(x).parse().unwrap();
        prop_assert_eq!(back.to_bits(), x.to_bits());
    }

    /// Lines drawn from the format's own vocabulary, in any order and with any values, make the
    /// reader return: never a panic (S2; a bounded Kani proof did not settle, verification §1.6).
    #[test]
    fn the_reader_returns_on_any_mix_of_its_own_lines(
        lines in prop::collection::vec(
            prop_oneof![
                Just("SCENARIO_VERS = 1.0".to_owned()),
                Just("ORBIT_START".to_owned()),
                Just("ORBIT_STOP".to_owned()),
                Just("ZONE_START".to_owned()),
                Just("ZONE_STOP".to_owned()),
                Just("DELTA_V_START".to_owned()),
                Just("DELTA_V_STOP".to_owned()),
                Just("OUTPUT_START".to_owned()),
                Just("OUTPUT_STOP".to_owned()),
                "(NAME|EPOCH|TIME_SYSTEM|DURATION|FORCE_MODEL|GM|J2|VERTEX|TYPE|SENSOR|STEP|TOLERANCE|PLANES|LATITUDE|SHADOW|ATTITUDE|PANEL_NORMAL|CAPACITY|RADIATOR_NORMAL|FACES|HOT_BETA|COLD_SUN_DISTANCE|ITEM|MARGIN|REVOLUTIONS|FROM_RADIUS|DELTA_V|LOOK_ANGLE|PIXEL_PITCH|PRF|LOSSES|FLUX|EIRP|G_OVER_T|RATE|MEAN_ECCENTRICITY|ATMOSPHERE|FORECAST|FIRST_START|STARTS|CONFORMAL_SOURCE|RULE) = [ -~]{0,20}",
                "COMMENT[ -~]{0,10}",
                "[ -~]{0,30}",
            ],
            0..30,
        )
    ) {
        let _ = parse_scenario(&lines.join("\n"));
    }
}

/// Rule 16: the identity is a checker, and it fails on a planted defect. A writer that rounds to 15
/// significant digits, as `%.15g` does, loses the last bit of `0.1 + 0.2`, and the scenario read
/// back is not the one written.
#[test]
fn a_writer_that_rounds_to_fifteen_digits_breaks_the_identity() {
    let mut s = parse_scenario(GOLDEN[2].1).unwrap();
    s.duration_s = 0.1 + 0.2;
    let honest = write_scenario(&s);
    assert_eq!(parse_scenario(&honest).unwrap(), s);
    let planted = honest.replace("0.30000000000000004", &format!("{:.15}", s.duration_s));
    assert_ne!(planted, honest);
    assert_ne!(parse_scenario(&planted).unwrap(), s);
}

const HEAD: &str = "SCENARIO_VERS = 1.0
NAME = t
EPOCH = 2026-01-01T00:00:00
TIME_SYSTEM = UTC
DURATION = 60 [s]
FORCE_MODEL = TWO_BODY
GM = 398600.4418 [km**3/s**2]
EARTH_ORIENTATION = NONE
";

fn with(tail: &str) -> String {
    format!("{HEAD}{tail}")
}

/// A power budget the reader takes, its lines 9 to 25 after `HEAD`.
const POWER_OK: &str = "OUTPUT_START
TYPE = POWER_BUDGET
SHADOW = CYLINDER
ATTITUDE = ORBIT_FIXED
PANEL_NORMAL = 1 0 0
ARRAY_AREA = 1 [m**2]
EFFICIENCY = 0.3
LOSS_PER_YEAR = 0.02
YEARS = 5
TEMPERATURE_COEFFICIENT = -0.003 [1/K]
TEMPERATURE_OFFSET = 20 [K]
LOAD = 30 [W]
CAPACITY = 50 [W*h]
CHARGE_EFFICIENCY = 0.9
DISCHARGE_EFFICIENCY = 0.9
STEP = 60 [s]
OUTPUT_STOP
";

/// [`POWER_OK`] with `old` replaced by `new`, after `HEAD`.
fn power_with(old: &str, new: &str) -> String {
    assert_eq!(POWER_OK.matches(old).count(), 1, "{old}");
    with(&POWER_OK.replace(old, new))
}

/// A thermal balance the reader takes, its lines 9 to 28 after `HEAD`.
const THERMAL_OK: &str = "OUTPUT_START
TYPE = THERMAL_BALANCE
RADIATOR_NORMAL = -1 0 0
FACES = TWO
EMITTANCE = 0.8
ABSORPTANCE = 0.3
DRAWN_OFF = 0.1
RADIATOR_AREA = 0.4 [m**2]
HEAT_CAPACITY = 9000 [J/K]
INTERNAL_HEAT = 25 [W]
SHADOW = CYLINDER
HOT_ALBEDO = 0.4
HOT_EARTH_INFRARED = 250 [W/m**2]
HOT_BETA = 60 [deg]
HOT_SUN_DISTANCE = 147000000 [km]
COLD_ALBEDO = 0.2
COLD_EARTH_INFRARED = 210 [W/m**2]
COLD_BETA = -10 [deg]
COLD_SUN_DISTANCE = 152000000 [km]
OUTPUT_STOP
";

/// [`THERMAL_OK`] with `old` replaced by `new`, after `HEAD`.
fn thermal_with(old: &str, new: &str) -> String {
    assert_eq!(THERMAL_OK.matches(old).count(), 1, "{old}");
    with(&THERMAL_OK.replace(old, new))
}

/// A Δv item the reader takes, its lines 9 to 17 after `HEAD`.
const DELTA_V_OK: &str = "DELTA_V_START
NAME = P
ITEM = PHASING
SEMI_MAJOR_AXIS = 7000 [km]
PHASE = 90 [deg]
REVOLUTIONS = 10
FLOOR_RADIUS = 6578 [km]
MARGIN = 0.05
DELTA_V_STOP
";

/// An optical design the reader takes, its lines 9 to 27 after `HEAD`.
const OPTICAL_OK: &str = "OUTPUT_START
TYPE = OPTICAL_DESIGN
LOOK_ANGLE = 10 [deg]
HALF_FIELD_OF_VIEW = 1.5 [deg]
FOCAL_LENGTH = 1000 [mm]
PIXEL_PITCH = 5.5 [um]
F_NUMBER = 8
WAVELENGTH = 650 [nm]
DETECTOR_WIDTH = 5.5 [um]
SMEAR_LENGTH = 2 [um]
JITTER_SIGMA = 1 [um]
FREQUENCY = 90 [1/mm]
RADIANCE = 100 [W/m**2/sr]
TRANSMISSION = 0.8
QUANTUM_EFFICIENCY = 0.6
INTEGRATION_TIME = 0.0005 [s]
DARK_CURRENT = 50 [1/s]
READ_NOISE = 30
OUTPUT_STOP
";

/// A SAR design the reader takes, its lines 9 to 25 after `HEAD`.
const SAR_OK: &str = "OUTPUT_START
TYPE = SAR_DESIGN
LOOK_ANGLE = 30 [deg]
WAVELENGTH = 0.0555 [m]
BANDWIDTH = 100000000 [Hz]
ANTENNA_LENGTH = 10 [m]
AVERAGE_POWER = 300 [W]
ANTENNA_GAIN = 25000
SYSTEM_TEMPERATURE = 500 [K]
LOSSES = 2
SIGMA0 = 0.05
NEAR_LOOK_ANGLE = 28 [deg]
FAR_LOOK_ANGLE = 32 [deg]
PULSE_LENGTH = 0.00003 [s]
NADIR_LENGTH = 0.00001 [s]
PRF = 1550 [Hz]
OUTPUT_STOP
";

/// A collision exposure the reader takes, its lines 9 to 20 after `HEAD`.
const COLLISION_OK: &str = "OUTPUT_START
TYPE = COLLISION_RISK
FLUX_SEGMENT_DURATION = 864000 [s]
FLUX = 1e-12 [1/(m**2*s)]
FLUX = 2e-12 [1/(m**2*s)]
CROSS_SECTION = 4 [m**2]
PROBABILITY_LIMIT = 0.0001
SHELL_HALF_WIDTH = 50 [km]
HARD_BODY_RADIUS = 10 [m]
POSITION_SIGMA = 200 [m]
PC_THRESHOLD = 0.0001
OUTPUT_STOP
";

/// A contact plan the reader takes, its lines 9 to 19 after `HEAD`.
const CONTACT_OK: &str = "OUTPUT_START
TYPE = CONTACT_PLAN
TOLERANCE = 0.001 [s]
EIRP = 10 [dBW]
G_OVER_T = 25 [dB/K]
FREQUENCY = 8200000000 [Hz]
ZENITH_ATMOSPHERIC_LOSS = 0.3 [dB]
RATE = 2000000 80
RATE = 10000000 87
RATE = 50000000 93
OUTPUT_STOP
";

/// A lifetime screening the reader takes, its lines 9 to 34 after `HEAD`.
const LIFETIME_OK: &str = "OUTPUT_START
TYPE = LIFETIME
MEAN_SEMI_MAJOR_AXIS = 6778.137 [km]
MEAN_ECCENTRICITY = 0
MEAN_INCLINATION = 51.6 [deg]
MEAN_RA_OF_ASC_NODE = 0 [deg]
MEAN_ARG_OF_PERICENTER = 0 [deg]
MEAN_ANOMALY = 0 [deg]
DRAG_COEFFICIENT = 2.2
AREA_TO_MASS = 0.02 [m**2/kg]
ATMOSPHERE = EXPONENTIAL_CYCLE
REFERENCE_DENSITY = 2e-11 [kg/m**3]
REFERENCE_ALTITUDE = 400 [km]
SCALE_HEIGHT = 60 [km]
CYCLE_AMPLITUDE = 0.5
FIRST_START = 2005-03-01T00:00:00
STARTS = 3
CYCLE = 950400 [s]
HORIZON = 2592000 [s]
CHUNK = 86400 [s]
TOLERANCE = 1 [s]
CONFORMAL_RADIUS = 0.25
CONFORMAL_SOURCE = illustrative
RULE = ESA_LEO_CLEARANCE
RULE = FCC_FIVE_YEAR
OUTPUT_STOP
";

/// `ok` with `old` replaced by `new`, after `HEAD`.
fn design_with(ok: &str, old: &str, new: &str) -> String {
    assert_eq!(ok.matches(old).count(), 1, "{old}");
    with(&ok.replace(old, new))
}

/// [`DELTA_V_OK`] with `old` replaced by `new`, after `HEAD`.
fn delta_v_with(old: &str, new: &str) -> String {
    assert_eq!(DELTA_V_OK.matches(old).count(), 1, "{old}");
    with(&DELTA_V_OK.replace(old, new))
}

const ORBIT_OK: &str = "ORBIT_START
NAME = A
SEMI_MAJOR_AXIS = 7000 [km]
ECCENTRICITY = 0
INCLINATION = 50 [deg]
RA_OF_ASC_NODE = 0 [deg]
ARG_OF_PERICENTER = 0 [deg]
TRUE_ANOMALY = 0 [deg]
ORBIT_STOP
";

/// Each malformed file and the error it must give, line and keyword included (rule 23).
#[test]
#[allow(clippy::too_many_lines, reason = "a table of cases")]
fn every_malformed_file_is_a_typed_error_at_its_line() {
    let cases: Vec<(String, ScenarioError)> = vec![
        (String::new(), ScenarioError::NotAScenario),
        (
            "COMMENT first\nSCENARIO_VERS = 1.0\n".into(),
            ScenarioError::NotAScenario,
        ),
        ("CCSDS_OPM_VERS = 3.0\n".into(), ScenarioError::NotAScenario),
        (
            "SCENARIO_VERS = 2.0\n".into(),
            ScenarioError::UnsupportedVersion { line: 1 },
        ),
        (
            with("INCLINATON = 3\n"),
            ScenarioError::UnknownKeyword {
                line: 9,
                section: Section::Header,
            },
        ),
        (
            with("NAME = again\n"),
            ScenarioError::DuplicateKeyword {
                line: 9,
                keyword: "NAME",
            },
        ),
        (
            HEAD.replace("DURATION = 60 [s]\n", ""),
            ScenarioError::MissingKeyword {
                line: 7,
                keyword: "DURATION",
            },
        ),
        (
            HEAD.replace("60 [s]", "sixty [s]"),
            ScenarioError::MalformedValue {
                line: 5,
                keyword: "DURATION",
            },
        ),
        (
            HEAD.replace("60 [s]", "inf [s]"),
            ScenarioError::MalformedValue {
                line: 5,
                keyword: "DURATION",
            },
        ),
        (
            HEAD.replace("60 [s]", "60 [min]"),
            ScenarioError::WrongUnit {
                line: 5,
                keyword: "DURATION",
            },
        ),
        (
            HEAD.replace("NAME = t", "NAME = t [x]"),
            ScenarioError::WrongUnit {
                line: 2,
                keyword: "NAME",
            },
        ),
        (
            HEAD.replace("2026-01-01T00:00:00", "2026-02-30T00:00:00"),
            ScenarioError::MalformedEpoch {
                line: 3,
                keyword: "EPOCH",
            },
        ),
        (
            HEAD.replace("UTC", "GPS"),
            ScenarioError::MalformedValue {
                line: 4,
                keyword: "TIME_SYSTEM",
            },
        ),
        (
            HEAD.replace("TWO_BODY", "N_BODY"),
            ScenarioError::MalformedValue {
                line: 6,
                keyword: "FORCE_MODEL",
            },
        ),
        (
            with("J2 = 0.001\n"),
            ScenarioError::Inapplicable {
                line: 9,
                keyword: "J2",
            },
        ),
        (
            HEAD.replace("TWO_BODY", "J2_SECULAR"),
            ScenarioError::MissingKeyword {
                line: 8,
                keyword: "J2",
            },
        ),
        (
            HEAD.replace("60 [s]", "-60 [s]"),
            ScenarioError::Invalid {
                line: 5,
                keyword: "DURATION",
                rule: Rule::Domain,
            },
        ),
        (
            HEAD.replace("TIME_SYSTEM = UTC", "TIME_SYSTEM = TT")
                .replace("00:00:00", "23:59:60"),
            ScenarioError::Invalid {
                line: 3,
                keyword: "EPOCH",
                rule: Rule::Domain,
            },
        ),
        (
            with("ORBIT_START\n"),
            ScenarioError::UnbalancedBlock {
                line: 9,
                section: Section::Orbit,
            },
        ),
        (
            with("ORBIT_START\nZONE_START\n"),
            ScenarioError::UnbalancedBlock {
                line: 10,
                section: Section::Orbit,
            },
        ),
        (
            with("ORBIT_STOP\n"),
            ScenarioError::UnbalancedBlock {
                line: 9,
                section: Section::Orbit,
            },
        ),
        (
            with("SATELLITE_START\n"),
            ScenarioError::StrayLine { line: 9 },
        ),
        (
            with(&ORBIT_OK.replace("ECCENTRICITY = 0", "ECCENTRICITY = 1")),
            ScenarioError::Invalid {
                line: 12,
                keyword: "ECCENTRICITY",
                rule: Rule::Domain,
            },
        ),
        (
            with(&ORBIT_OK.replace("INCLINATION = 50", "INCLINATION = 181")),
            ScenarioError::Invalid {
                line: 13,
                keyword: "INCLINATION",
                rule: Rule::Domain,
            },
        ),
        (
            with(&ORBIT_OK.replace("NAME = A", "NAME = A B")),
            ScenarioError::Invalid {
                line: 10,
                keyword: "NAME",
                rule: Rule::Name,
            },
        ),
        (
            with(&format!("{ORBIT_OK}{ORBIT_OK}")),
            ScenarioError::Invalid {
                line: 19,
                keyword: "NAME",
                rule: Rule::DuplicateName,
            },
        ),
        (
            with(&ORBIT_OK.replace("TRUE_ANOMALY = 0 [deg]\n", "")),
            ScenarioError::MissingKeyword {
                line: 16,
                keyword: "TRUE_ANOMALY",
            },
        ),
        (
            with(
                "WALKER_START\nNAME = W\nPATTERN = DELTA\nPLANES = 3\nPER_PLANE = 4\nPHASING = 3\n\
                 SEMI_MAJOR_AXIS = 7000 [km]\nINCLINATION = 50 [deg]\nWALKER_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 14,
                keyword: "PHASING",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "WALKER_START\nNAME = W\nPATTERN = DELTA\nPLANES = 65536\nPER_PLANE = 65536\n\
                 PHASING = 0\nSEMI_MAJOR_AXIS = 7000 [km]\nINCLINATION = 50 [deg]\nWALKER_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 13,
                keyword: "PER_PLANE",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "WALKER_START\nNAME = W\nPATTERN = DELTA\nPLANES = -1\nPER_PLANE = 1\n\
                 PHASING = 0\nSEMI_MAJOR_AXIS = 7000 [km]\nINCLINATION = 50 [deg]\nWALKER_STOP\n",
            ),
            ScenarioError::MalformedValue {
                line: 12,
                keyword: "PLANES",
            },
        ),
        (
            with(
                "SENSOR_START\nNAME = S\nFOV = CONE\nHALF_ANGLE = 10 [deg]\nCROSS_TRACK_HALF_ANGLE = 3 [deg]\nSENSOR_STOP\n",
            ),
            ScenarioError::Inapplicable {
                line: 13,
                keyword: "CROSS_TRACK_HALF_ANGLE",
            },
        ),
        (
            with("SENSOR_START\nNAME = S\nFOV = CONE\nHALF_ANGLE = 91 [deg]\nSENSOR_STOP\n"),
            ScenarioError::Invalid {
                line: 12,
                keyword: "HALF_ANGLE",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "STATION_START\nNAME = S\nLATITUDE = 91 [deg]\nLONGITUDE = 0 [deg]\nHEIGHT = 0 [km]\nELEVATION_MASK = 0 [deg]\nSTATION_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 11,
                keyword: "LATITUDE",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "STATION_START\nNAME = S\nLATITUDE = 0 [deg]\nLONGITUDE = 0 [deg]\nHEIGHT = 500 [m]\nELEVATION_MASK = 0 [deg]\nSTATION_STOP\n",
            ),
            ScenarioError::WrongUnit {
                line: 13,
                keyword: "HEIGHT",
            },
        ),
        (
            with(
                "STATION_START\nNAME = S\nLATITUDE = 0 [deg]\nLONGITUDE = 0 [deg]\nHEIGHT = 0 [km]\nELEVATION_MASK = 0 [deg]\nSTATION_STOP\n\
                  TARGET_START\nNAME = S\nLATITUDE = 0 [deg]\nLONGITUDE = 0 [deg]\nHEIGHT = 0 [km]\nELEVATION_MASK = 0 [deg]\nTARGET_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 17,
                keyword: "NAME",
                rule: Rule::DuplicateName,
            },
        ),
        (
            with(
                "ZONE_START\nNAME = Z\nACCESS = ANY\nELEVATION_MASK = 0 [deg]\nVERTEX = 0 0 [deg]\nVERTEX = 1 0 [deg]\nZONE_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 13,
                keyword: "VERTEX",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "ZONE_START\nNAME = Z\nACCESS = ANY\nELEVATION_MASK = 0 [deg]\nVERTEX = 0 0 [deg]\nVERTEX = 91 0 [deg]\nVERTEX = 1 1 [deg]\nZONE_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 14,
                keyword: "VERTEX",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "ZONE_START\nCOMMENT kept\nCOMMENT refused]\nNAME = Z\nACCESS = ANY\nELEVATION_MASK = 0 [deg]\nVERTEX = 0 0 [deg]\nVERTEX = 1 0 [deg]\nVERTEX = 1 1 [deg]\nZONE_STOP\n",
            ),
            ScenarioError::Invalid {
                line: 11,
                keyword: "COMMENT",
                rule: Rule::Text,
            },
        ),
        (
            with(
                "ZONE_START\nNAME = Z\nACCESS = ANY\nELEVATION_MASK = 0 [deg]\nVERTEX = 0 [deg]\nZONE_STOP\n",
            ),
            ScenarioError::MalformedValue {
                line: 13,
                keyword: "VERTEX",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = KFOLD_COVERAGE\nSENSOR = NOPE\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "SENSOR",
                rule: Rule::UnknownReference,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nSENSOR = NOPE\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "SENSOR",
                rule: Rule::UnknownReference,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 15\nOUTPUT_STOP\n"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 15 1 2\nOUTPUT_STOP\n"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 15.5 1\nOUTPUT_STOP\n"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 15 1 [d]\nOUTPUT_STOP\n"),
            ScenarioError::WrongUnit {
                line: 11,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = -15 1\nOUTPUT_STOP\n"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 0 1\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "REPEAT",
                rule: Rule::Domain,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 30 2\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "REPEAT",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "OUTPUT_START\nTYPE = LONG_RUN_COVERAGE\nREPEAT = 15 1\nREPEAT = 16 1\nOUTPUT_STOP\n",
            ),
            ScenarioError::DuplicateKeyword {
                line: 12,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ORBITS\nREPEAT = 15 1\nOUTPUT_STOP\n"),
            ScenarioError::Inapplicable {
                line: 11,
                keyword: "REPEAT",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ORBITS\nTOLERANCE = 1 [s]\nOUTPUT_STOP\n"),
            ScenarioError::Inapplicable {
                line: 11,
                keyword: "TOLERANCE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = WEATHER\nOUTPUT_STOP\n"),
            ScenarioError::MalformedValue {
                line: 10,
                keyword: "TYPE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ACCESS_WINDOWS\nTOLERANCE = 0 [s]\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "TOLERANCE",
                rule: Rule::Domain,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ZONE_ACCESS\nOUTPUT_STOP\n"),
            ScenarioError::MissingKeyword {
                line: 11,
                keyword: "TOLERANCE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ZONE_ACCESS\nTOLERANCE = -1 [s]\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "TOLERANCE",
                rule: Rule::Domain,
            },
        ),
        (
            with(
                "OUTPUT_START\nTYPE = BETA_ANGLE\nSTEP = 60 [s]\nTOLERANCE = 1 [s]\nOUTPUT_STOP\n",
            ),
            ScenarioError::Inapplicable {
                line: 12,
                keyword: "TOLERANCE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = BETA_ANGLE\nOUTPUT_STOP\n"),
            ScenarioError::MissingKeyword {
                line: 11,
                keyword: "STEP",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = BETA_ANGLE\nSTEP = 0 [s]\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "STEP",
                rule: Rule::Domain,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = BETA_ANGLE\nSTEP = 1 [min]\nOUTPUT_STOP\n"),
            ScenarioError::WrongUnit {
                line: 11,
                keyword: "STEP",
            },
        ),
        (
            with(&format!(
                "{ORBIT_OK}OUTPUT_START\nTYPE = BETA_ANGLE\nSTEP = 1e-5 [s]\nOUTPUT_STOP\n"
            )),
            ScenarioError::Invalid {
                line: 20,
                keyword: "STEP",
                rule: Rule::Domain,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ECLIPSE\nTOLERANCE = 1 [s]\nSTEP = 60 [s]\nOUTPUT_STOP\n"),
            ScenarioError::Inapplicable {
                line: 12,
                keyword: "STEP",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ECLIPSE\nOUTPUT_STOP\n"),
            ScenarioError::MissingKeyword {
                line: 11,
                keyword: "TOLERANCE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ECLIPSE\nTOLERANCE = inf [s]\nOUTPUT_STOP\n"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "TOLERANCE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ECLIPSE\nTOLERANCE = -0 [s]\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "TOLERANCE",
                rule: Rule::Domain,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ECLIPSE\nTOLERANCE = 1 [ms]\nOUTPUT_STOP\n"),
            ScenarioError::WrongUnit {
                line: 11,
                keyword: "TOLERANCE",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = ECLIPSE [s]\nTOLERANCE = 1 [s]\nOUTPUT_STOP\n"),
            ScenarioError::WrongUnit {
                line: 10,
                keyword: "TYPE",
            },
        ),
        (
            power_with("ATTITUDE = ORBIT_FIXED", "ATTITUDE = TWO_AXIS"),
            ScenarioError::Inapplicable {
                line: 13,
                keyword: "PANEL_NORMAL",
            },
        ),
        (
            power_with("OUTPUT_STOP", "TOLERANCE = 1 [s]\nOUTPUT_STOP"),
            ScenarioError::Inapplicable {
                line: 25,
                keyword: "TOLERANCE",
            },
        ),
        (
            power_with("STEP = 60 [s]\n", ""),
            ScenarioError::MissingKeyword {
                line: 24,
                keyword: "STEP",
            },
        ),
        (
            power_with("PANEL_NORMAL = 1 0 0\n", ""),
            ScenarioError::MissingKeyword {
                line: 24,
                keyword: "PANEL_NORMAL",
            },
        ),
        (
            power_with("EFFICIENCY = 0.3", "EFFICIENCY = 0"),
            ScenarioError::Invalid {
                line: 15,
                keyword: "EFFICIENCY",
                rule: Rule::Domain,
            },
        ),
        (
            power_with("PANEL_NORMAL = 1 0 0", "PANEL_NORMAL = 0 -0 0"),
            ScenarioError::Invalid {
                line: 13,
                keyword: "PANEL_NORMAL",
                rule: Rule::Domain,
            },
        ),
        (
            power_with("LOSS_PER_YEAR = 0.02", "LOSS_PER_YEAR = 1"),
            ScenarioError::Invalid {
                line: 16,
                keyword: "LOSS_PER_YEAR",
                rule: Rule::Domain,
            },
        ),
        (
            power_with("CAPACITY = 50 [W*h]", "CAPACITY = 50 [J]"),
            ScenarioError::WrongUnit {
                line: 21,
                keyword: "CAPACITY",
            },
        ),
        (
            power_with("PANEL_NORMAL = 1 0 0", "PANEL_NORMAL = 1 0"),
            ScenarioError::MalformedValue {
                line: 13,
                keyword: "PANEL_NORMAL",
            },
        ),
        (
            power_with("ATTITUDE = ORBIT_FIXED", "ATTITUDE = SPINNING"),
            ScenarioError::MalformedValue {
                line: 12,
                keyword: "ATTITUDE",
            },
        ),
        (
            power_with("SHADOW = CYLINDER", "SHADOW = UMBRA"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "SHADOW",
            },
        ),
        (
            with(&format!(
                "{ORBIT_OK}{}",
                POWER_OK.replace("STEP = 60 [s]", "STEP = 1e-5 [s]")
            )),
            ScenarioError::Invalid {
                line: 33,
                keyword: "STEP",
                rule: Rule::Domain,
            },
        ),
        (
            thermal_with("OUTPUT_STOP", "STEP = 60 [s]\nOUTPUT_STOP"),
            ScenarioError::Inapplicable {
                line: 28,
                keyword: "STEP",
            },
        ),
        (
            thermal_with("COLD_BETA = -10 [deg]\n", ""),
            ScenarioError::MissingKeyword {
                line: 27,
                keyword: "COLD_BETA",
            },
        ),
        (
            thermal_with("RADIATOR_NORMAL = -1 0 0\n", ""),
            ScenarioError::MissingKeyword {
                line: 27,
                keyword: "RADIATOR_NORMAL",
            },
        ),
        (
            thermal_with("EMITTANCE = 0.8", "EMITTANCE = 0"),
            ScenarioError::Invalid {
                line: 13,
                keyword: "EMITTANCE",
                rule: Rule::Domain,
            },
        ),
        (
            thermal_with("DRAWN_OFF = 0.1", "DRAWN_OFF = 1.5"),
            ScenarioError::Invalid {
                line: 15,
                keyword: "DRAWN_OFF",
                rule: Rule::Domain,
            },
        ),
        (
            thermal_with("HEAT_CAPACITY = 9000 [J/K]", "HEAT_CAPACITY = 0 [J/K]"),
            ScenarioError::Invalid {
                line: 17,
                keyword: "HEAT_CAPACITY",
                rule: Rule::Domain,
            },
        ),
        (
            thermal_with("HOT_BETA = 60 [deg]", "HOT_BETA = 90.5 [deg]"),
            ScenarioError::Invalid {
                line: 22,
                keyword: "HOT_BETA",
                rule: Rule::Domain,
            },
        ),
        (
            thermal_with("COLD_ALBEDO = 0.2", "COLD_ALBEDO = -0.1"),
            ScenarioError::Invalid {
                line: 24,
                keyword: "COLD_ALBEDO",
                rule: Rule::Domain,
            },
        ),
        (
            thermal_with(
                "HOT_SUN_DISTANCE = 147000000 [km]",
                "HOT_SUN_DISTANCE = 0.98 [au]",
            ),
            ScenarioError::WrongUnit {
                line: 23,
                keyword: "HOT_SUN_DISTANCE",
            },
        ),
        (
            thermal_with("HEAT_CAPACITY = 9000 [J/K]", "HEAT_CAPACITY = 9000 [J]"),
            ScenarioError::WrongUnit {
                line: 17,
                keyword: "HEAT_CAPACITY",
            },
        ),
        (
            thermal_with("FACES = TWO", "FACES = THREE"),
            ScenarioError::MalformedValue {
                line: 12,
                keyword: "FACES",
            },
        ),
        (
            delta_v_with("DELTA_V_STOP", "DRIFT_TIME = 1 [s]\nDELTA_V_STOP"),
            ScenarioError::Inapplicable {
                line: 17,
                keyword: "DRIFT_TIME",
            },
        ),
        (
            delta_v_with("PHASE = 90 [deg]\n", ""),
            ScenarioError::MissingKeyword {
                line: 16,
                keyword: "PHASE",
            },
        ),
        (
            delta_v_with("MARGIN = 0.05\n", ""),
            ScenarioError::MissingKeyword {
                line: 16,
                keyword: "MARGIN",
            },
        ),
        (
            delta_v_with("ITEM = PHASING\n", ""),
            ScenarioError::MissingKeyword {
                line: 16,
                keyword: "ITEM",
            },
        ),
        (
            delta_v_with("ITEM = PHASING", "ITEM = WARP"),
            ScenarioError::MalformedValue {
                line: 11,
                keyword: "ITEM",
            },
        ),
        (
            delta_v_with("REVOLUTIONS = 10", "REVOLUTIONS = 2.5"),
            ScenarioError::MalformedValue {
                line: 14,
                keyword: "REVOLUTIONS",
            },
        ),
        (
            delta_v_with("PHASE = 90 [deg]", "PHASE = 90 [rad]"),
            ScenarioError::WrongUnit {
                line: 13,
                keyword: "PHASE",
            },
        ),
        (
            delta_v_with("SEMI_MAJOR_AXIS = 7000 [km]", "SEMI_MAJOR_AXIS = 0 [km]"),
            ScenarioError::Invalid {
                line: 12,
                keyword: "SEMI_MAJOR_AXIS",
                rule: Rule::Domain,
            },
        ),
        (
            delta_v_with("REVOLUTIONS = 10", "REVOLUTIONS = 0"),
            ScenarioError::Invalid {
                line: 14,
                keyword: "REVOLUTIONS",
                rule: Rule::Domain,
            },
        ),
        (
            delta_v_with("MARGIN = 0.05", "MARGIN = -0.05"),
            ScenarioError::Invalid {
                line: 16,
                keyword: "MARGIN",
                rule: Rule::Domain,
            },
        ),
        (
            with(&format!("{DELTA_V_OK}{DELTA_V_OK}")),
            ScenarioError::Invalid {
                line: 19,
                keyword: "NAME",
                rule: Rule::DuplicateName,
            },
        ),
        (
            with("OUTPUT_START\nTYPE = DELTA_V_BUDGET\nCAPACITY = 1 [km/s]\nOUTPUT_STOP\n"),
            ScenarioError::WrongUnit {
                line: 11,
                keyword: "CAPACITY",
            },
        ),
        (
            with("OUTPUT_START\nTYPE = DELTA_V_BUDGET\nCAPACITY = -1 [m/s]\nOUTPUT_STOP\n"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "CAPACITY",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(OPTICAL_OK, "OUTPUT_STOP", "PRF = 1 [Hz]\nOUTPUT_STOP"),
            ScenarioError::Inapplicable {
                line: 27,
                keyword: "PRF",
            },
        ),
        (
            design_with(OPTICAL_OK, "READ_NOISE = 30\n", ""),
            ScenarioError::MissingKeyword {
                line: 26,
                keyword: "READ_NOISE",
            },
        ),
        (
            design_with(OPTICAL_OK, "WAVELENGTH = 650 [nm]", "WAVELENGTH = 650 [m]"),
            ScenarioError::WrongUnit {
                line: 16,
                keyword: "WAVELENGTH",
            },
        ),
        (
            design_with(OPTICAL_OK, "LOOK_ANGLE = 10 [deg]", "LOOK_ANGLE = 90 [deg]"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "LOOK_ANGLE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(OPTICAL_OK, "TRANSMISSION = 0.8", "TRANSMISSION = 0"),
            ScenarioError::Invalid {
                line: 22,
                keyword: "TRANSMISSION",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(SAR_OK, "OUTPUT_STOP", "FREQUENCY = 1 [1/mm]\nOUTPUT_STOP"),
            ScenarioError::Inapplicable {
                line: 25,
                keyword: "FREQUENCY",
            },
        ),
        (
            design_with(SAR_OK, "PRF = 1550 [Hz]\n", ""),
            ScenarioError::MissingKeyword {
                line: 24,
                keyword: "PRF",
            },
        ),
        (
            design_with(
                SAR_OK,
                "WAVELENGTH = 0.0555 [m]",
                "WAVELENGTH = 0.0555 [nm]",
            ),
            ScenarioError::WrongUnit {
                line: 12,
                keyword: "WAVELENGTH",
            },
        ),
        (
            design_with(SAR_OK, "LOOK_ANGLE = 30 [deg]", "LOOK_ANGLE = 0 [deg]"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "LOOK_ANGLE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(SAR_OK, "LOSSES = 2", "LOSSES = 0.5"),
            ScenarioError::Invalid {
                line: 18,
                keyword: "LOSSES",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(SAR_OK, "OUTPUT_STOP", "FLUX = 1 [1/(m**2*s)]\nOUTPUT_STOP"),
            ScenarioError::Inapplicable {
                line: 25,
                keyword: "FLUX",
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "OUTPUT_STOP",
                "FREQUENCY = 1 [1/mm]\nOUTPUT_STOP",
            ),
            ScenarioError::Inapplicable {
                line: 20,
                keyword: "FREQUENCY",
            },
        ),
        (
            design_with(COLLISION_OK, "PC_THRESHOLD = 0.0001\n", ""),
            ScenarioError::MissingKeyword {
                line: 19,
                keyword: "PC_THRESHOLD",
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "FLUX = 1e-12 [1/(m**2*s)]\nFLUX = 2e-12 [1/(m**2*s)]\n",
                "",
            ),
            ScenarioError::MissingKeyword {
                line: 18,
                keyword: "FLUX",
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "CROSS_SECTION = 4 [m**2]",
                "CROSS_SECTION = 4 [m**2]\nCROSS_SECTION = 4 [m**2]",
            ),
            ScenarioError::DuplicateKeyword {
                line: 15,
                keyword: "CROSS_SECTION",
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "FLUX = 2e-12 [1/(m**2*s)]",
                "FLUX = 2e-12 [1/m**2]",
            ),
            ScenarioError::WrongUnit {
                line: 13,
                keyword: "FLUX",
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "SHELL_HALF_WIDTH = 50 [km]",
                "SHELL_HALF_WIDTH = 50 [m]",
            ),
            ScenarioError::WrongUnit {
                line: 16,
                keyword: "SHELL_HALF_WIDTH",
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "FLUX = 1e-12 [1/(m**2*s)]",
                "FLUX = -1e-12 [1/(m**2*s)]",
            ),
            ScenarioError::Invalid {
                line: 12,
                keyword: "FLUX",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "FLUX = 2e-12 [1/(m**2*s)]",
                "FLUX = -2e-12 [1/(m**2*s)]",
            ),
            ScenarioError::Invalid {
                line: 13,
                keyword: "FLUX",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "PROBABILITY_LIMIT = 0.0001",
                "PROBABILITY_LIMIT = 1",
            ),
            ScenarioError::Invalid {
                line: 15,
                keyword: "PROBABILITY_LIMIT",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                COLLISION_OK,
                "SHELL_HALF_WIDTH = 50 [km]",
                "SHELL_HALF_WIDTH = 0 [km]",
            ),
            ScenarioError::Invalid {
                line: 16,
                keyword: "SHELL_HALF_WIDTH",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(COLLISION_OK, "PC_THRESHOLD = 0.0001", "PC_THRESHOLD = 0"),
            ScenarioError::Invalid {
                line: 19,
                keyword: "PC_THRESHOLD",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                CONTACT_OK,
                "RATE = 2000000 80\nRATE = 10000000 87\nRATE = 50000000 93\n",
                "",
            ),
            ScenarioError::MissingKeyword {
                line: 16,
                keyword: "RATE",
            },
        ),
        (
            design_with(CONTACT_OK, "EIRP = 10 [dBW]\n", ""),
            ScenarioError::MissingKeyword {
                line: 18,
                keyword: "EIRP",
            },
        ),
        (
            design_with(
                CONTACT_OK,
                "EIRP = 10 [dBW]",
                "EIRP = 10 [dBW]\nEIRP = 11 [dBW]",
            ),
            ScenarioError::DuplicateKeyword {
                line: 13,
                keyword: "EIRP",
            },
        ),
        (
            design_with(CONTACT_OK, "EIRP = 10 [dBW]", "EIRP = 10 [dB]"),
            ScenarioError::WrongUnit {
                line: 12,
                keyword: "EIRP",
            },
        ),
        (
            design_with(
                CONTACT_OK,
                "FREQUENCY = 8200000000 [Hz]",
                "FREQUENCY = 8200000000 [1/mm]",
            ),
            ScenarioError::WrongUnit {
                line: 14,
                keyword: "FREQUENCY",
            },
        ),
        (
            design_with(CONTACT_OK, "RATE = 2000000 80", "RATE = 2000000 80 [bit/s]"),
            ScenarioError::WrongUnit {
                line: 16,
                keyword: "RATE",
            },
        ),
        (
            design_with(CONTACT_OK, "RATE = 10000000 87", "RATE = 10000000"),
            ScenarioError::MalformedValue {
                line: 17,
                keyword: "RATE",
            },
        ),
        (
            design_with(CONTACT_OK, "RATE = 10000000 87", "RATE = 10000000 87 1"),
            ScenarioError::MalformedValue {
                line: 17,
                keyword: "RATE",
            },
        ),
        (
            design_with(
                CONTACT_OK,
                "OUTPUT_STOP",
                "FLUX = 1 [1/(m**2*s)]\nOUTPUT_STOP",
            ),
            ScenarioError::Inapplicable {
                line: 19,
                keyword: "FLUX",
            },
        ),
        (
            design_with(CONTACT_OK, "TOLERANCE = 0.001 [s]", "TOLERANCE = 0 [s]"),
            ScenarioError::Invalid {
                line: 11,
                keyword: "TOLERANCE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                CONTACT_OK,
                "FREQUENCY = 8200000000 [Hz]",
                "FREQUENCY = 0 [Hz]",
            ),
            ScenarioError::Invalid {
                line: 14,
                keyword: "FREQUENCY",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                CONTACT_OK,
                "ZENITH_ATMOSPHERIC_LOSS = 0.3 [dB]",
                "ZENITH_ATMOSPHERIC_LOSS = -0.1 [dB]",
            ),
            ScenarioError::Invalid {
                line: 15,
                keyword: "ZENITH_ATMOSPHERIC_LOSS",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(CONTACT_OK, "RATE = 2000000 80", "RATE = 0 80"),
            ScenarioError::Invalid {
                line: 16,
                keyword: "RATE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(CONTACT_OK, "RATE = 10000000 87", "RATE = 2000000 87"),
            ScenarioError::Invalid {
                line: 17,
                keyword: "RATE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(CONTACT_OK, "RATE = 50000000 93", "RATE = 50000000 87"),
            ScenarioError::Invalid {
                line: 18,
                keyword: "RATE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(LIFETIME_OK, "OUTPUT_STOP", "PRF = 1 [Hz]\nOUTPUT_STOP"),
            ScenarioError::Inapplicable {
                line: 34,
                keyword: "PRF",
            },
        ),
        (
            design_with(LIFETIME_OK, "HORIZON = 2592000 [s]\n", ""),
            ScenarioError::MissingKeyword {
                line: 33,
                keyword: "HORIZON",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "RULE = ESA_LEO_CLEARANCE\nRULE = FCC_FIVE_YEAR\n",
                "",
            ),
            ScenarioError::MissingKeyword {
                line: 32,
                keyword: "RULE",
            },
        ),
        (
            design_with(LIFETIME_OK, "SCALE_HEIGHT = 60 [km]\n", ""),
            ScenarioError::MissingKeyword {
                line: 33,
                keyword: "SCALE_HEIGHT",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "ATMOSPHERE = EXPONENTIAL_CYCLE",
                "ATMOSPHERE = NRLMSISE00",
            ),
            ScenarioError::Inapplicable {
                line: 20,
                keyword: "REFERENCE_DENSITY",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "CYCLE_AMPLITUDE = 0.5\n",
                "CYCLE_AMPLITUDE = 0.5\nFORECAST = ANALOG_CYCLES\n",
            ),
            ScenarioError::Inapplicable {
                line: 24,
                keyword: "FORECAST",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "ATMOSPHERE = EXPONENTIAL_CYCLE\nREFERENCE_DENSITY = 2e-11 [kg/m**3]\nREFERENCE_ALTITUDE = 400 [km]\nSCALE_HEIGHT = 60 [km]\nCYCLE_AMPLITUDE = 0.5\n",
                "ATMOSPHERE = SDTM1\nFORECAST = PERSISTENCE\n",
            ),
            ScenarioError::MalformedValue {
                line: 20,
                keyword: "FORECAST",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "ATMOSPHERE = EXPONENTIAL_CYCLE",
                "ATMOSPHERE = JB2008",
            ),
            ScenarioError::MalformedValue {
                line: 19,
                keyword: "ATMOSPHERE",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "AREA_TO_MASS = 0.02 [m**2/kg]",
                "AREA_TO_MASS = 0.02 [m**2]",
            ),
            ScenarioError::WrongUnit {
                line: 18,
                keyword: "AREA_TO_MASS",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "REFERENCE_DENSITY = 2e-11 [kg/m**3]",
                "REFERENCE_DENSITY = 2e-11 [kg]",
            ),
            ScenarioError::WrongUnit {
                line: 20,
                keyword: "REFERENCE_DENSITY",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "FIRST_START = 2005-03-01T00:00:00",
                "FIRST_START = 2005-02-30T00:00:00",
            ),
            ScenarioError::MalformedEpoch {
                line: 24,
                keyword: "FIRST_START",
            },
        ),
        (
            design_with(LIFETIME_OK, "STARTS = 3", "STARTS = 1.5"),
            ScenarioError::MalformedValue {
                line: 25,
                keyword: "STARTS",
            },
        ),
        (
            design_with(LIFETIME_OK, "RULE = FCC_FIVE_YEAR", "RULE = FCC_25_YEAR"),
            ScenarioError::MalformedValue {
                line: 33,
                keyword: "RULE",
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "MEAN_ECCENTRICITY = 0",
                "MEAN_ECCENTRICITY = 1",
            ),
            ScenarioError::Invalid {
                line: 12,
                keyword: "MEAN_ECCENTRICITY",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "MEAN_INCLINATION = 51.6 [deg]",
                "MEAN_INCLINATION = 180 [deg]",
            ),
            ScenarioError::Invalid {
                line: 13,
                keyword: "MEAN_INCLINATION",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(LIFETIME_OK, "CYCLE_AMPLITUDE = 0.5", "CYCLE_AMPLITUDE = 1"),
            ScenarioError::Invalid {
                line: 23,
                keyword: "CYCLE_AMPLITUDE",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "FIRST_START = 2005-03-01T00:00:00",
                "FIRST_START = 2016-12-31T23:59:60",
            ),
            ScenarioError::Invalid {
                line: 24,
                keyword: "FIRST_START",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(LIFETIME_OK, "STARTS = 3", "STARTS = 0"),
            ScenarioError::Invalid {
                line: 25,
                keyword: "STARTS",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(LIFETIME_OK, "CHUNK = 86400 [s]", "CHUNK = 0 [s]"),
            ScenarioError::Invalid {
                line: 28,
                keyword: "CHUNK",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "CONFORMAL_RADIUS = 0.25",
                "CONFORMAL_RADIUS = -0.25",
            ),
            ScenarioError::Invalid {
                line: 30,
                keyword: "CONFORMAL_RADIUS",
                rule: Rule::Domain,
            },
        ),
        (
            design_with(
                LIFETIME_OK,
                "RULE = FCC_FIVE_YEAR",
                "RULE = ESA_LEO_CLEARANCE",
            ),
            ScenarioError::Invalid {
                line: 33,
                keyword: "RULE",
                rule: Rule::Domain,
            },
        ),
    ];
    // The section each power, thermal, Δv or design case breaks is itself taken.
    parse_scenario(&with(POWER_OK)).unwrap();
    parse_scenario(&with(THERMAL_OK)).unwrap();
    parse_scenario(&with(DELTA_V_OK)).unwrap();
    parse_scenario(&with(OPTICAL_OK)).unwrap();
    parse_scenario(&with(SAR_OK)).unwrap();
    parse_scenario(&with(COLLISION_OK)).unwrap();
    parse_scenario(&with(CONTACT_OK)).unwrap();
    parse_scenario(&with(LIFETIME_OK)).unwrap();
    for (text, want) in cases {
        let got = parse_scenario(&text).expect_err(&text);
        assert_eq!(got, want, "{text}");
        assert_ne!(got.to_string(), String::new());
    }
}

/// An error names the line and the keyword and never echoes the file's text: an error message is a
/// place untrusted bytes end up in a log.
#[test]
fn no_error_message_carries_the_files_text() {
    let secret = "zq9secretzq9";
    for text in [
        format!("{secret} = 1\n"),
        with(&format!("{secret} = 1\n")),
        HEAD.replace("60 [s]", &format!("{secret} [s]")),
        with(&format!("{secret}_START\n")),
    ] {
        let e = parse_scenario(&text).unwrap_err();
        assert!(!e.to_string().contains(secret), "{e}");
    }
}

/// A scenario built in code meets the reader's rules through `validate`, which names the section,
/// its index, the keyword and which of its lines.
#[test]
fn validate_names_the_section_and_the_keyword() {
    let mut s = parse_scenario(GOLDEN[0].1).unwrap();
    s.stations[1].elevation_mask_deg = 90.0;
    let b = s.validate().unwrap_err();
    assert_eq!(
        (b.section, b.index, b.keyword, b.rule),
        (Section::Station, 1, "ELEVATION_MASK", Rule::Domain)
    );
    let mut s = parse_scenario(GOLDEN[0].1).unwrap();
    s.orbits[0].name = "W-2-3".into();
    let b = s.validate().unwrap_err();
    assert_eq!(
        (b.section, b.index, b.rule),
        (Section::Walker, 0, Rule::DuplicateName)
    );
    let mut s = parse_scenario(GOLDEN[0].1).unwrap();
    s.comments.push(" padded".into());
    let b = s.validate().unwrap_err();
    assert_eq!((b.keyword, b.occurrence), ("COMMENT", s.comments.len() - 1));
}
