//! `exposure` against values that decide. Every function against `derivations/collision_exposure.gp`'s
//! 60-digit values on exact binary64 inputs, there computed by routes that share none of the
//! shipped closed forms (G2); the limits `derivations/collision_exposure.mac` derives (G3); the
//! probability's upward rounding against the exact value (rule 13); a planted defect per checker
//! (rule 16); refusals outside each domain (rule 23); and the kinetic-gas count against the
//! workspace's all-against-all screen on a synthetic shell (S1, which supports and does not
//! decide).
//!
//! `derivations/collision_exposure.gp`, which `derivations/verify.sh` runs, checks that every row
//! here is what it prints.

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]

use core::f64::consts::PI;

use spacelab_estimation::exposure::{
    Apsides, ExposureError, FluxSegment, cumulative_collision_probability, encounter_rate,
    expected_impacts, isotropic_mean_relative_speed, pc_threshold_radii, poisson_probability,
    radial_time_fraction, shell_volume, spatial_density,
};
use spacelab_estimation::{EncounterPlane, closest_approaches, radially_separated};
use spacelab_testkit::screening_set::{CircularOrbit, Group, Object};
use spacelab_testkit::ulps_between;

const MU: f64 = 3.986_004_418e14;

/// (area, f1, t1, f2, t2, f3, t3, λ rounded up, P rounded up, the double nearest `1 − e^{−λ↑}`).
type PoissonRow = (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64);

#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const POISSON: [PoissonRow; 9] = [
    (1e0, 1.07e-12, 1.57788e8, 0.0, 0.0, 0.0, 0.0, 1.6883316000000003e-4, 1.6881890848409635e-4, 1.6881890848409635e-4),
    (4.5e0, 2.6e-12, 3.15576e7, 1.1e-12, 6.31152e7, 4e-13, 9.46728e7, 8.520552000000001e-4, 8.516923040445231e-4, 8.516923040445232e-4),
    (1e-2, 1e-15, 1e0, 0.0, 0.0, 0.0, 0.0, 1.0000000000000002e-17, 1.0000000000000002e-17, 1.0000000000000002e-17),
    (1e1, 1e-8, 1e7, 0.0, 0.0, 0.0, 0.0, 1.0000000000000002e0, 6.321205588285578e-1, 6.321205588285578e-1),
    (1e1, 5e-6, 1e6, 0.0, 0.0, 0.0, 0.0, 5.000000000000001e1, 1e0, 1e0),
    (3e0, 0.0, 1e8, 0.0, 2e8, 0.0, 0.0, 0.0, 0.0, 0.0),
    (7e-1, 3.3e-9, 4.3e7, 0.0, 0.0, 0.0, 0.0, 9.933e-2, 9.455613775783332e-2, 9.455613775783332e-2),
    (1e-5, 10e-21, 10e-7, 0.0, 0.0, 0.0, 0.0, 1e-31, 1e-31, 1e-31),
    (2.25e0, 7.3e-11, 8.64e4, 3.1e-11, 2.592e6, 1.9e-12, 3.15576e8, 1.5440706e-3, 1.542879136304694e-3, 1.542879136304694e-3),
];

/// (radius, μ, mean relative speed).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const SPEED: [(f64, f64, f64); 4] = [
    (6.878137e6, 3.986004418e14, 9.692673764722738e3),
    (7.078137e6, 3.986004418e14, 9.554754314620766e3),
    (4.2164137e7, 3.986004418e14, 3.9147803398343685e3),
    (1e3, 1e0, 4.026336968358963e-2),
];

/// (inner, outer, volume).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const VOLUME: [(f64, f64, f64); 4] = [
    (6.878137e6, 6.978137e6, 6.031847291904393e19),
    (6.928137e6, 6.928138e6, 6.031743442764688e14),
    (0.0, 1e0, 4.188790204786391e0),
    (6.578137e6, 4.2164137e7, 3.127994315420634e23),
];

/// (density, cross-section, speed, rate rounded up).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const RATE: [(f64, f64, f64, f64); 4] = [
    (1e-17, 7.85e1, 9.656e3, 7.57996e-12),
    (3.3e-18, 3.1415926e8, 1e4, 1.0367255580000002e-5),
    (0.0, 1e0, 1e0, 0.0),
    (1.7e-16, 3.7e-1, 7.3e3, 4.591700000000001e-13),
];

/// (perigee, apogee, lower, upper, fraction of the period at radii in `[lower, upper)`).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const FRACTION: [(f64, f64, f64, f64, f64); 8] = [
    (6.778137e6, 7.178137e6, 6.878137e6, 6.978137e6, 1.6544440810473546e-1),
    (6.778137e6, 7.178137e6, 6.7e6, 6.9e6, 3.6384017168176025e-1),
    (6.778137e6, 7.178137e6, 7.1e6, 7.3e6, 2.9867843673739686e-1),
    (6.778137e6, 7.178137e6, 6e6, 8e6, 1e0),
    (6.578137e6, 4.2164137e7, 6.8e6, 7e6, 5.412880993692256e-3),
    (6.6e6, 1.3e9, 1e8, 1e9, 4.0403229464043855e-1),
    (7e6, 7.000001e6, 7.00000025e6, 7.0000005e6, 1.6666666362056415e-1),
    (6.778137e6, 7.178137e6, 6.9e6, 6.9000001e6, 1.7095994217630826e-7),
];

/// (R, σ, Pₜ, inner rounded down, outer rounded up, the root of `Pc(d) = Pₜ`, or −1 if none).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const RADII: [(f64, f64, f64, f64, f64, f64); 7] = [
    (1e1, 1e2, 5e-4, 2.045966026289347e2, 2.2459660262893473e2, 2.1474824413008236e2),
    (5e0, 1e3, 1e-4, 0.0, 0.0, -1e0),
    (2e1, 5e1, 1e-4, 1.6281974356819242e2, 2.0281974356819245e2, 1.8582545986707703e2),
    (1e0, 1e0, 10e-7, 4.122960741095783e0, 6.122960741095784e0, 5.558311483770392e0),
    (1e1, 1e2, 4.99e-3, 0.0, 1.632772102841639e1, -1e0),
    (1e1, 1e2, 4.9e-3, 1.0101098137922454e1, 3.0101098137922456e1, 1.8840425624828615e1),
    (5e-1, 2e3, 1e-9, 5.246990353441279e3, 5.24799035344128e3, 5.247490382526842e3),
];

fn table(row: &PoissonRow) -> [FluxSegment; 3] {
    [
        FluxSegment {
            flux: row.1,
            duration: row.2,
        },
        FluxSegment {
            flux: row.3,
            duration: row.4,
        },
        FluxSegment {
            flux: row.5,
            duration: row.6,
        },
    ]
}

// ---- The Poisson law ----

/// (G2, rule 13) The exposure is never below the exact sum of the table's doubles and at most two
/// ulp above it; the probability is never below the exact `1 − e^{−λ}` and at most 20 ulp above
/// it. The 20 ulp are the `2⁻⁴⁹` widening that stands in for `expm1`'s error, which is measured
/// here: libm's `expm1` against the 60-digit value at the same double.
#[test]
fn the_probability_errs_high_and_by_little() {
    let mut worst_expm1 = 0;
    for row in &POISSON {
        let lambda = expected_impacts(&table(row), row.0).expect("in domain");
        let p = cumulative_collision_probability(&table(row), row.0).expect("in domain");
        assert!(lambda >= row.7, "λ {lambda:e} below the exact {:e}", row.7);
        assert!(
            ulps_between(lambda, row.7) <= 2,
            "λ {lambda:e} against {:e}",
            row.7
        );
        assert!(p >= row.8, "P {p:e} below the exact {:e}", row.8);
        assert!(ulps_between(p, row.8) <= 20, "P {p:e} against {:e}", row.8);
        worst_expm1 = worst_expm1.max(ulps_between(-libm::expm1(-row.7), row.9).abs());
    }
    eprintln!("libm expm1 on the rows: worst {worst_expm1} ulp from the nearest double");
    assert!(
        worst_expm1 <= 1,
        "the 8-ulp hypothesis has {worst_expm1} ulp on the rows"
    );
}

/// (rule 16) The check above catches a probability rounded to nearest: on at least one row
/// `−expm1(−λ)` of a plainly summed exposure falls below the exact value.
#[test]
fn a_nearest_rounded_probability_is_caught_below_the_exact_value() {
    let below = POISSON
        .iter()
        .filter(|row| {
            let lambda = (row.1 * row.2 + row.3 * row.4 + row.5 * row.6) * row.0;
            -libm::expm1(-lambda) < row.8
        })
        .count();
    assert!(below >= 1, "no row catches the planted rounding");
}

/// (G3) Zero flux and an empty table are probability 0 exactly; `+∞` exposure is 1.
#[test]
fn zero_flux_is_zero_probability_exactly() {
    let still = [FluxSegment {
        flux: 0.0,
        duration: 1e9,
    }; 4];
    let p = cumulative_collision_probability(&still, 10.0).expect("in domain");
    assert_eq!(p.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        cumulative_collision_probability(&[], 10.0)
            .expect("in domain")
            .to_bits(),
        0
    );
    assert_eq!(poisson_probability(f64::INFINITY).expect("in domain"), 1.0);
    let huge = [FluxSegment {
        flux: f64::MAX,
        duration: 2.0,
    }];
    assert_eq!(
        cumulative_collision_probability(&huge, 1.0).expect("in domain"),
        1.0
    );
}

/// (G3) For a small exposure the probability is the exposure: `P/λ = 1 − λ/2 + …`, held at
/// `λ = 10⁻ᵏ` to a relative `λ/2 + 2⁻⁴⁸`. The naive `1 − e^{−λ}` it replaces is planted and fails
/// (rule 16): it loses every digit below `u`.
#[test]
fn a_small_exposure_is_its_own_probability() {
    for k in 1..=30 {
        let lambda = 10f64.powi(-k);
        let p = poisson_probability(lambda).expect("in domain");
        assert!(
            (p / lambda - 1.0).abs() <= lambda / 2.0 + 2f64.powi(-48),
            "λ = 1e-{k}: P = {p:e}"
        );
    }
    let lambda: f64 = 1e-12;
    let naive = 1.0 - (-lambda).exp();
    assert!(
        (naive / lambda - 1.0).abs() > 1e-6,
        "the planted form did not fail"
    );
}

// ---- The kinetic gas ----

/// (G2) The isotropic mean relative speed, the shell volume and the encounter rate against the
/// script's values; the rate is never below the exact product (rule 13).
#[test]
fn the_kinetic_forms_match_their_exact_values() {
    for &(r, mu, want) in &SPEED {
        let got = isotropic_mean_relative_speed(r, mu).expect("in domain");
        assert!(
            ulps_between(got, want).abs() <= 3,
            "w({r}) = {got} against {want}"
        );
    }
    for &(a, b, want) in &VOLUME {
        let got = shell_volume(a, b).expect("in domain");
        assert!(
            ulps_between(got, want).abs() <= 4,
            "V({a}, {b}) = {got:e} against {want:e}"
        );
    }
    for &(rho, sigma, w, want) in &RATE {
        let got = encounter_rate(rho, sigma, w).expect("in domain");
        assert!(
            got >= want && ulps_between(got, want) <= 2,
            "rate {got:e} against {want:e}"
        );
    }
}

/// (rule 16) The volume check catches the difference of cubes: on the 1 m shell at 6 928 km it
/// loses about nine digits.
#[test]
fn the_difference_of_cubes_is_caught_on_a_thin_shell() {
    let (a, b, want) = VOLUME[1];
    let naive = 4.0 / 3.0 * PI * (b * b * b - a * a * a);
    assert!(
        ulps_between(naive, want).abs() > 4,
        "the planted form passed"
    );
}

// ---- Time at radius ----

/// (G2) The fraction of the period in a radial bin against the time integral of `1/ṙ`, absolute
/// error at most `4·2⁻⁵²` (the fraction is an absolute quantity: a difference of two values of `F`
/// in `[0, 1]`).
#[test]
fn the_time_fraction_matches_the_time_integral() {
    let mut worst: f64 = 0.0;
    for &(q, big_q, lo, hi, want) in &FRACTION {
        let got = radial_time_fraction(
            Apsides {
                perigee: q,
                apogee: big_q,
            },
            lo,
            hi,
        )
        .expect("in domain");
        worst = worst.max((got - want).abs());
    }
    eprintln!("time fraction: worst absolute error {worst:e}");
    assert!(worst <= 4.0 * f64::EPSILON);
}

/// (rule 16) The rows catch a fraction that drops Kepler's `e sin E`: the eccentric anomaly alone
/// is the fraction of the *angle*, not of the time.
#[test]
fn a_fraction_without_the_kepler_term_is_caught() {
    let caught = FRACTION.iter().any(|&(q, big_q, lo, hi, want)| {
        let f = |r: f64| -> f64 {
            if r <= q {
                0.0
            } else if r >= big_q {
                1.0
            } else {
                let a = 0.5 * (q + big_q);
                let s = (r - q).sqrt() * (big_q - r).sqrt();
                s.atan2(a - r) / PI
            }
        };
        (f(hi) - f(lo) - want).abs() > 4.0 * f64::EPSILON
    });
    assert!(caught);
}

/// (G3) Over bins that cover an orbit the fractions sum to 1, to the rounding of the sum; a bin
/// over the whole orbit holds exactly 1; a circular orbit falls in one bin, the one whose
/// half-open interval holds its radius, and in no other.
#[test]
fn the_fractions_sum_to_one_and_a_circle_falls_in_one_bin() {
    for orbit in [
        Apsides {
            perigee: 6.778_137e6,
            apogee: 7.178_137e6,
        },
        Apsides {
            perigee: 6.578_137e6,
            apogee: 4.216_413_7e7,
        },
        Apsides {
            perigee: 7e6,
            apogee: 7.000_001e6,
        },
    ] {
        let edges: Vec<f64> = (0..=200)
            .map(|k| 6.5e6 + f64::from(k) * (4.3e7 - 6.5e6) / 200.0)
            .collect();
        let sum: f64 = edges
            .windows(2)
            .map(|w| radial_time_fraction(orbit, w[0], w[1]).expect("in domain"))
            .sum();
        assert!((sum - 1.0).abs() <= 200.0 * f64::EPSILON, "sum {sum}");
        assert_eq!(
            radial_time_fraction(orbit, 0.0, 5e7).expect("in domain"),
            1.0
        );
    }
    let circle = Apsides {
        perigee: 7e6,
        apogee: 7e6,
    };
    assert_eq!(
        radial_time_fraction(circle, 6.9e6, 7.1e6).expect("in domain"),
        1.0
    );
    assert_eq!(
        radial_time_fraction(circle, 7e6, 7.1e6).expect("in domain"),
        1.0
    );
    assert_eq!(
        radial_time_fraction(circle, 6.9e6, 7e6).expect("in domain"),
        0.0
    );
    assert_eq!(
        radial_time_fraction(circle, 7.1e6, 7.2e6).expect("in domain"),
        0.0
    );
}

/// The density of a catalogue: each bin's density times its volume is the time it holds, bins
/// from 200 to 2 400 km hold all 22 objects of the `CelesTrak` `stations` sample (committed for
/// `spacelab-sgp4`, register row `celestrak`; its Fregat debris reaches past 1 500 km), and only
/// shells that an orbit's apsides span are occupied. The apsides come from the Kozai mean motion by
/// Kepler's third law, which leaves out SGP4's own mean-element conversion: a few kilometres,
/// below these 50 km bins.
#[test]
fn a_catalogue_density_holds_its_objects() {
    let text = include_str!("../../spacelab-sgp4/tests/fixtures/omm_stations.csv");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("a header").split(',').collect();
    let column = |name: &str| header.iter().position(|h| *h == name).expect("a column");
    let (n_col, e_col) = (column("MEAN_MOTION"), column("ECCENTRICITY"));
    let orbits: Vec<Apsides> = lines
        .filter(|l| !l.is_empty())
        .map(|l| {
            let fields: Vec<&str> = l.split(',').collect();
            let n: f64 = fields[n_col].parse().expect("a mean motion");
            let e: f64 = fields[e_col].parse().expect("an eccentricity");
            let n_rad = n * 2.0 * PI / 86_400.0;
            let a = (MU / (n_rad * n_rad)).cbrt();
            Apsides {
                perigee: a * (1.0 - e),
                apogee: a * (1.0 + e),
            }
        })
        .collect();
    assert_eq!(orbits.len(), 22);
    let re = 6_378_137.0;
    let edges: Vec<f64> = (0..=44).map(|k| re + 2e5 + 5e4 * f64::from(k)).collect();
    let mut density = vec![0.0; edges.len() - 1];
    let held = spatial_density(&orbits, &edges, &mut density).expect("in domain");
    assert!((held - 22.0).abs() < 1e-12, "held {held}");
    let mut back = 0.0;
    for (k, d) in density.iter().enumerate() {
        back += d * shell_volume(edges[k], edges[k + 1]).expect("in domain");
    }
    assert!((back - held).abs() < 1e-12);
    let occupied: Vec<usize> = (0..density.len()).filter(|&k| density[k] > 0.0).collect();
    eprintln!("stations: bins occupied {occupied:?} of 200-2400 km in 50 km steps");
    for &k in &occupied {
        let (lo, hi) = (edges[k], edges[k + 1]);
        assert!(orbits.iter().any(|o| o.perigee < hi && o.apogee >= lo));
    }
}

// ---- The Pc radii ----

/// (G2, rule 13) The radii against the script's: the inner never above, the outer never below,
/// and neither further off than the slack on `ℓ = ln(R²/(2σ²Pₜ))` moves them, `σ(√(2ℓ + 2δ) −
/// √(2ℓ))` for `δ = 16u(1 + ℓ)`, plus `10⁻¹⁴` relative. Next to `ℓ = 0` that slack is most of the
/// width (the 4.99e-3 row: `ℓ ≈ 0.002`, 1.8e-12 m). And the exact root of
/// `Pc(d) = Pₜ`, found by the script on the Rice integral, lies between them. Where no conjunction
/// reaches the threshold the script says so (−1), and the radii either are 0 or bound nothing.
#[test]
fn the_radii_bracket_the_exact_threshold_root() {
    for &(r, sigma, pt, inner, outer, root) in &RADII {
        let got = pc_threshold_radii(r, sigma, pt).expect("in domain");
        assert!(got.inner <= inner, "inner {} above {inner}", got.inner);
        assert!(got.outer >= outer, "outer {} below {outer}", got.outer);
        let ell = (r * r / (2.0 * sigma * sigma) / pt).ln().max(0.0);
        let delta = 16.0 * f64::EPSILON / 2.0 * (1.0 + ell);
        let width =
            sigma * ((2.0 * ell + 2.0 * delta).sqrt() - (2.0 * ell).sqrt()) + 1e-14 * outer.max(r);
        assert!(
            inner - got.inner <= width,
            "inner {} far below {inner}",
            got.inner
        );
        assert!(
            got.outer - outer <= width,
            "outer {} far above {outer}",
            got.outer
        );
        if root >= 0.0 {
            assert!(
                got.inner <= root && root <= got.outer,
                "{root} outside {got:?}"
            );
        }
    }
}

/// (S2) The tree's Foster integral agrees with the bracket on each row with a root: `Pc(inner) ≥
/// Pₜ ≥ Pc(outer)`.
#[test]
fn the_foster_integral_agrees_with_the_bracket() {
    for &(r, sigma, pt, _, _, root) in &RADII {
        if root < 0.0 {
            continue;
        }
        let radii = pc_threshold_radii(r, sigma, pt).expect("in domain");
        let pc = |d: f64| {
            EncounterPlane::from_diagonal(d, 0.0, sigma, sigma, r)
                .expect("a valid plane")
                .probability_foster()
        };
        assert!(
            pc(radii.inner) >= pt,
            "Pc(inner) {:e} < {pt:e}",
            pc(radii.inner)
        );
        assert!(
            pc(radii.outer) <= pt,
            "Pc(outer) {:e} > {pt:e}",
            pc(radii.outer)
        );
    }
}

/// (rule 16) The bracket check catches the small-disc approximation's single radius `d_c`: it
/// brackets no root, except by chance at it.
#[test]
fn the_small_disc_radius_alone_is_caught() {
    let caught = RADII
        .iter()
        .filter(|row| row.5 >= 0.0)
        .any(|&(r, sigma, pt, _, _, root)| {
            let dc = sigma * (2.0 * (r * r / (2.0 * sigma * sigma) / pt).ln()).sqrt();
            !(dc <= root && root <= dc)
        });
    assert!(caught);
}

// ---- Refusals (rule 23) ----

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one refusal per argument of every function, in one list"
)]
fn every_input_outside_its_domain_is_refused() {
    let ok = FluxSegment {
        flux: 1e-12,
        duration: 1e6,
    };
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let seg = FluxSegment { flux: bad, ..ok };
        assert!(matches!(
            expected_impacts(&[ok, seg], 1.0),
            Err(ExposureError::Flux { index: 1, .. })
        ));
        let seg = FluxSegment {
            duration: bad,
            ..ok
        };
        assert!(matches!(
            cumulative_collision_probability(&[seg], 1.0),
            Err(ExposureError::Duration { index: 0, .. })
        ));
        assert!(matches!(
            expected_impacts(&[ok], bad),
            Err(ExposureError::CrossSection(_))
        ));
        assert!(matches!(
            encounter_rate(bad, 1.0, 1.0),
            Err(ExposureError::Density(_))
        ));
        assert!(matches!(
            encounter_rate(1.0, bad, 1.0),
            Err(ExposureError::CrossSection(_))
        ));
        assert!(matches!(
            encounter_rate(1.0, 1.0, bad),
            Err(ExposureError::RelativeSpeed(_))
        ));
    }
    for bad in [-1e-300, f64::NAN, f64::NEG_INFINITY] {
        assert!(matches!(
            poisson_probability(bad),
            Err(ExposureError::Exposure(_))
        ));
    }
    for (r, mu) in [
        (0.0, MU),
        (-1.0, MU),
        (7e6, 0.0),
        (f64::NAN, MU),
        (7e6, f64::INFINITY),
    ] {
        assert!(matches!(
            isotropic_mean_relative_speed(r, mu),
            Err(ExposureError::Orbit { .. })
        ));
    }
    for (a, b) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (-1.0, 1.0),
        (0.0, f64::INFINITY),
        (f64::NAN, 1.0),
    ] {
        assert!(matches!(
            shell_volume(a, b),
            Err(ExposureError::Shell { .. })
        ));
        let orbit = Apsides {
            perigee: 7e6,
            apogee: 7e6,
        };
        assert!(matches!(
            radial_time_fraction(orbit, a, b),
            Err(ExposureError::Shell { .. })
        ));
    }
    for (q, big_q) in [
        (0.0, 1.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (-1.0, 1.0),
    ] {
        let orbit = Apsides {
            perigee: q,
            apogee: big_q,
        };
        assert!(matches!(
            radial_time_fraction(orbit, 0.0, 1.0),
            Err(ExposureError::Apsides { index: 0, .. })
        ));
        let mut out = [0.0];
        assert!(matches!(
            spatial_density(
                &[
                    Apsides {
                        perigee: 1.0,
                        apogee: 1.0
                    },
                    orbit
                ],
                &[0.0, 2.0],
                &mut out
            ),
            Err(ExposureError::Apsides { index: 1, .. })
        ));
    }
    let mut out = [0.0; 2];
    for edges in [
        &[1.0][..],
        &[1.0, 1.0, 2.0],
        &[2.0, 1.0, 3.0],
        &[-1.0, 1.0, 2.0],
        &[0.0, 1.0, f64::INFINITY],
        &[0.0, f64::NAN, 2.0],
    ] {
        assert!(matches!(
            spatial_density(&[], edges, &mut out),
            Err(ExposureError::Edges)
        ));
    }
    assert!(matches!(
        spatial_density(&[], &[0.0, 1.0], &mut out),
        Err(ExposureError::Output { bins: 1, len: 2 })
    ));
    for (r, s) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (1e200, 1e-200),
        (1e-200, 1e200),
    ] {
        assert!(matches!(
            pc_threshold_radii(r, s, 1e-4),
            Err(ExposureError::Encounter { .. })
        ));
    }
    for pt in [0.0, 1.0, -1e-4, f64::NAN, 5e-324] {
        assert!(matches!(
            pc_threshold_radii(1e3, 1.0, pt),
            Err(ExposureError::Threshold(_))
        ));
    }
}

// ---- S1: the kinetic gas against the all-against-all screen ----

/// A reproducible stream of uniform `[0, 1)` draws (`SplitMix64`).
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        #[expect(clippy::cast_precision_loss, reason = "53 bits, exact")]
        let x = (z >> 11) as f64 / (1_u64 << 53) as f64;
        x
    }
}

/// The synthetic shell: `n` circular orbits, uniform in the volume between `inner` and `outer`,
/// their normals uniform on the sphere and their phases uniform, sorted by radius.
fn isotropic_shell(n: usize, inner: f64, outer: f64, seed: u64) -> Vec<Object> {
    let mut draws = Draws(seed);
    let mut objects: Vec<Object> = (0..n)
        .map(|_| {
            let (a3, b3) = (inner.powi(3), outer.powi(3));
            Object {
                group: Group::Background,
                radius: (a3 + draws.uniform() * (b3 - a3)).cbrt(),
                inclination: (1.0 - 2.0 * draws.uniform()).acos(),
                raan: 2.0 * PI * draws.uniform(),
                u0: 2.0 * PI * draws.uniform(),
            }
        })
        .collect();
    objects.sort_by(|a, b| a.radius.total_cmp(&b.radius));
    objects
}

/// What the screen found: the total count below the threshold, and the sum of the squared counts
/// per pair, whose root is the count's standard error when pairs are independent and each pair's
/// mean count is small (a pair's repeated encounters are what make the count over-dispersed).
fn screen(objects: &[Object], threshold: f64, span: f64) -> (u64, f64) {
    let orbits: Vec<CircularOrbit> = objects.iter().map(|o| o.orbit(MU)).collect();
    let (mut total, mut squares) = (0_u64, 0.0);
    for a in 0..objects.len() {
        for b in a + 1..objects.len() {
            let (ra, rb) = (objects[a].radius, objects[b].radius);
            // Sorted by radius: once a pair is separated, every later one is.
            if radially_separated(ra, ra, rb, rb, threshold) {
                break;
            }
            let (oa, ob) = (orbits[a], orbits[b]);
            let relative = |t: f64| {
                let ((pa, va), (pb, vb)) = (oa.state(t), ob.state(t));
                (
                    [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]],
                    [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]],
                )
            };
            let mut count = 0_u32;
            closest_approaches(relative, 0.0, span, 60.0, 1e-3, &mut |c| {
                count += u32::from(c.distance < threshold);
            })
            .expect("a well-formed scan");
            total += u64::from(count);
            squares += f64::from(count) * f64::from(count);
        }
    }
    (total, squares)
}

/// The kinetic-gas count of the pairs of `n` objects in the shell: each object sees the density
/// `(n − 1)/V` of the others, every pair counted once, at the isotropic mean speed of the shell's
/// middle radius; times the fraction `1 − 4d/(3πL)` the shell's two faces leave of the disc
/// (`derivations/collision_exposure.mac`, `shell_face_deficit`).
fn kinetic_count(n: usize, inner: f64, outer: f64, threshold: f64, span: f64, speed: f64) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a few hundred objects")]
    let nf = n as f64;
    let density = (nf - 1.0) / shell_volume(inner, outer).expect("a shell");
    let rate = encounter_rate(density, PI * threshold * threshold, speed).expect("in domain");
    let faces = 1.0 - 4.0 * threshold / (3.0 * PI * (outer - inner));
    0.5 * nf * rate * span * faces
}

/// (S1) The all-against-all screen of `spacelab-estimation` on a synthetic isotropic shell — 5 200
/// circular orbits between 6 778 and 7 178 km, a 10 km threshold, 6 000 s — counts the minima
/// below the threshold; the kinetic gas predicts their number from the shell's density, the disc
/// and the isotropic mean speed. They agree within three standard errors of the count, the error
/// taken from the per-pair counts. The span is about one revolution because a pair that meets once
/// meets again at the next nodes while its phase drifts slowly: over a day those repeats made the
/// count five times over-dispersed (900 orbits: 450 against 427.0, standard error 50.1), too wide
/// to reject anything. The check rejects a planted prediction that takes the orbital speed for the
/// mean relative speed (rule 16), which is `π/4` of the right one.
#[test]
fn the_screen_counts_what_the_kinetic_gas_predicts() {
    let (inner, outer, threshold, span, n) = (6.778_137e6, 7.178_137e6, 1e4, 6_000.0, 5_200);
    let objects = isotropic_shell(n, inner, outer, 0x5eed_31f0);
    let (count, squares) = screen(&objects, threshold, span);
    let middle = 0.5 * (inner + outer);
    let w = isotropic_mean_relative_speed(middle, MU).expect("in domain");
    let predicted = kinetic_count(n, inner, outer, threshold, span, w);
    let error = squares.sqrt();
    #[expect(clippy::cast_precision_loss, reason = "a count below 2^53")]
    let z = (count as f64 - predicted) / error;
    let planted = kinetic_count(n, inner, outer, threshold, span, (MU / middle).sqrt());
    #[expect(clippy::cast_precision_loss, reason = "a count below 2^53")]
    let z_planted = (count as f64 - planted) / error;
    eprintln!(
        "S1: {count} minima below {threshold} m in {span} s among {n} orbits; kinetic {predicted:.1}; \
         standard error {error:.1}; z = {z:.2}; planted orbital-speed prediction {planted:.1}, z = {z_planted:.2}"
    );
    assert!(
        z.abs() < 3.0,
        "the screen and the kinetic gas disagree: z = {z}"
    );
    assert!(
        z_planted.abs() >= 3.0,
        "the planted prediction passed: z = {z_planted}"
    );
}
