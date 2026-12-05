//! `node_local_time` against values that decide (plan 18 Ф31.H).
//!
//! **G3, the numbers.** At 700 km the Sun-synchronous inclination is 98.188°, the largest rate
//! `K = 0.046133°` per tropical year (at `ψ = ±45°`), the local time moves 36.14 min in three years
//! from 09:00 by the pendulum (36.26 by the parabola) and 26.56 min from 10:30 (25.64 by the
//! parabola), and none where `sin 2ψ = 0`. `derivations/node_local_time.mac` reaches the same four
//! decimals by Maxima's Jacobi functions at 40 digits, and `derivations/node_local_time.gp` by
//! quadrature at 50 digits, which also reproduces M0-10's RK4 table.
//!
//! **The pendulum.** `PENDULUM` holds `(ψ₀, t, ψ, i − i₀)` at `K = 1`, `D = 1/2` (so `√(2DK) = 1`),
//! and `QUARTER` the time to the stable point, `K(k²)`: the `.gp` solves the pendulum by quadrature
//! of its energy integral, which shares nothing with the Jacobi functions the module uses. The
//! parabola is set against it as the series says: at 09:00 the gap is the `t⁶` term, at 10:30 the
//! `t⁴` term the parabola drops.
//!
//! **S1, a DSST propagation.** A 700 km Sun-synchronous orbit at 06:00, 09:00, 10:30 and 12:00,
//! three years and a fortnight under the DSST's mean rates: `J₂` alone about the J2000 pole, the
//! analytic Sun and Moon. In that world the pole does not precess, so the mean Sun is the uniform
//! one on the J2000 ecliptic (`MEAN_SUN_AT_EPOCH`, `MEAN_SUN_RATE`) and the orbit is
//! Sun-synchronous at that rate. Each run starts at the Sun-synchronous inclination **of the mean**:
//! the inclination at the epoch carries the Sun's and the Moon's periodic terms, up to `5·10⁻⁵`
//! rad, which would add a linear drift of up to 1.6 min in three years. The `.gp` takes them from
//! the two series themselves by a window mean symmetric about the epoch, along the pendulum's path.
//!
//! The local time it holds is within `lin·t + quad·t² + per` of the pendulum's, the `.gp`'s bound,
//! which includes, term by term: the Sun's own yearly node rate and the Moon's (at the Moon's
//! least favourable plane, 1 % for its distance); the first order of the real Sun's eccentricity,
//! as a node rate and as an inclination rate the node integrates; `10⁻³` of the drift for the scale
//! of `K` (the Sun's mean `1/r³`); the Sun's and the Moon's once- and twice-a-year terms and the
//! Moon's month terms, twice their amplitude; and 3 % of the start's terms. It does **not**
//! include `J₂²`: the DSST's zonal mean rates are first order, so `J₂²` is in neither side; in the
//! real field it moves `D` and `n` by `O(J₂)`, `10⁻³` of the drift, and the Sun-synchronous
//! inclination on whichever mean theory the orbit is designed. The bound at 1110 days is 0.61 to
//! 0.76 min; the propagation uses at most half of it.

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]
#![expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "the .gp's rows verbatim, which it finds by text; its ψ₀ = −π/4 is printed as a double"
)]
#![expect(
    clippy::float_cmp,
    reason = "the rows are keyed by exact doubles, and the local times of 0, ±π/2 and π are exact"
)]

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_8, PI};

use spacelab_elements::{SUN_SYNCHRONOUS_NODE_RATE, sun_synchronous_inclination};
use spacelab_propagation::dsst::{
    DsstMeanPropagator, DsstSolarRadiationPressure, DsstTesseral, DsstThirdBody, DsstZonal,
};
use spacelab_propagation::ephemeris::{AnalyticMoon, AnalyticSun, Ephemeris};
use spacelab_propagation::node_local_time::{
    NodeDrift, NodeTimeError, angle_from_local_time, local_time_from_angle, local_time_of_node,
    node_angle_from_mean_sun, raan_for_local_time,
};

const RE: f64 = 6_378_137.0;
const MU: f64 = 3.986_004_418e14;
/// EGM2008's `J₂`, the value the bridges' tests use.
const J2: f64 = 1.082_626_68e-3;
/// The IAU 2006 obliquity at J2000, 84 381.406″.
const OBLIQUITY: f64 = 84_381.406 / 3600.0 * (PI / 180.0);
const ALTITUDE: f64 = 700e3;
/// The tropical year of [`SUN_SYNCHRONOUS_NODE_RATE`], seconds.
const YEAR: f64 = 365.2422 * 86_400.0;
const MINUTES_PER_RADIAN: f64 = 720.0 / PI;

fn drift_at_700_km(node_rate: f64) -> (f64, NodeDrift) {
    let a = RE + ALTITUDE;
    let i = sun_synchronous_inclination(a, 0.0, MU, RE, J2, node_rate)
        .expect("700 km has a Sun-synchronous inclination")
        .radians();
    let drift = NodeDrift::j2(a, i, MU, RE, J2, node_rate, OBLIQUITY).expect("in the domain");
    (i, drift)
}

fn minutes(drift: &NodeDrift, psi0: f64, t: f64) -> f64 {
    (drift.pendulum(psi0, t).expect("finite").psi - psi0) * MINUTES_PER_RADIAN
}

#[test]
fn g3_the_rate_at_700_km_and_45_deg_is_0_046133_deg_per_year() {
    let (i, drift) = drift_at_700_km(SUN_SYNCHRONOUS_NODE_RATE);
    assert_eq!(
        libm::round(i.to_degrees() * 1e3),
        98_188.0,
        "i = {}°",
        i.to_degrees()
    );
    let per_year = drift.inclination_rate_amplitude() * YEAR;
    assert_eq!(
        libm::round(per_year.to_degrees() * 1e6),
        46_133.0,
        "{per_year} rad/yr"
    );
    // the largest rate is at 09:00 (falling) and 15:00 (rising)
    let at = |hours: f64| drift.inclination_rate(angle_from_local_time(hours));
    assert!((at(9.0) + drift.inclination_rate_amplitude()).abs() <= 1e-16 * per_year);
    assert!((at(15.0) - drift.inclination_rate_amplitude()).abs() <= 1e-16 * per_year);
}

#[test]
fn g3_no_drift_where_sin_2psi_is_zero() {
    let (_, drift) = drift_at_700_km(SUN_SYNCHRONOUS_NODE_RATE);
    for hours in [0.0, 6.0, 12.0, 18.0] {
        let psi0 = angle_from_local_time(hours);
        // sin 2ψ₀ is a rounding of zero, |sin 2ψ₀| ≤ 2.5e-16
        assert!(drift.inclination_rate(psi0).abs() <= 2.5e-16 * drift.inclination_rate_amplitude());
        for t in [YEAR, 3.0 * YEAR, 30.0 * YEAR] {
            let s = drift.pendulum(psi0, t).expect("finite");
            assert!(
                (s.psi - psi0).abs() <= 1e-15,
                "{hours} h moved to {} at {t}",
                s.psi
            );
            assert!(s.inclination_offset.abs() <= 1e-15);
        }
    }
}

#[test]
fn g3_three_years_is_36_min_at_09_00_and_26_to_27_at_10_30() {
    let (_, drift) = drift_at_700_km(SUN_SYNCHRONOUS_NODE_RATE);
    let t = 3.0 * YEAR;
    let (p9, q9) = (
        minutes(&drift, -FRAC_PI_4, t),
        (drift.parabola(-FRAC_PI_4, t) + FRAC_PI_4) * MINUTES_PER_RADIAN,
    );
    let (p1030, q1030) = (
        minutes(&drift, -FRAC_PI_8, t),
        (drift.parabola(-FRAC_PI_8, t) + FRAC_PI_8) * MINUTES_PER_RADIAN,
    );
    // the .gp's four decimals: -36.1405, -36.2609, -26.5643, -25.6403
    for (got, want) in [
        (p9, -36.1405),
        (q9, -36.2609),
        (p1030, -26.5643),
        (q1030, -25.6403),
    ] {
        assert!((got - want).abs() <= 6e-5, "{got} against {want}");
    }
    // 15:00 and 13:30 mirror them, away from noon on the other side
    assert!((minutes(&drift, FRAC_PI_4, t) + p9).abs() <= 1e-12);
    assert!((minutes(&drift, FRAC_PI_8, t) + p1030).abs() <= 1e-12);
}

/// The series from rest in `τ = DK·t²`, derived to `t¹⁰` in `derivations/node_local_time.mac`:
///
/// `ψ − ψ₀ = sin 2ψ₀·τ/2 + sin 4ψ₀·τ²/24 + (sin 6ψ₀ − 2 sin 2ψ₀)·τ³/180`
/// `+ (17 sin 8ψ₀ − 32 sin 4ψ₀)·τ⁴/20160 + (31 sin 10ψ₀ − 78 sin 6ψ₀ + 80 sin 2ψ₀)·τ⁵/226800 + …`
///
/// The parabola is the first term; what the pendulum adds is the rest, here to within half again
/// the `τ⁵` term over five years. At 09:00 the `τ²` and `τ⁴` terms vanish and the gap is `τ³/60`;
/// at 10:30 the `τ²` term the parabola drops, 0.96 min in three years, is the gap of 0.92 min to
/// within the `τ³` term.
#[test]
fn g3_the_parabola_against_the_pendulum() {
    let (_, drift) = drift_at_700_km(SUN_SYNCHRONOUS_NODE_RATE);
    let dk = drift.inclination_rate_amplitude() * drift.node_rate_slope();
    let s = |k: f64, psi0: f64| libm::sin(k * psi0);
    for psi0 in [-FRAC_PI_4, -FRAC_PI_8] {
        for years in [0.5, 1.0, 2.0, 3.0, 5.0] {
            let t = years * YEAR;
            let tau = dk * t * t;
            let gap = drift.pendulum(psi0, t).expect("finite").psi - drift.parabola(psi0, t);
            let series = s(4.0, psi0) * tau.powi(2) / 24.0
                + (s(6.0, psi0) - 2.0 * s(2.0, psi0)) * tau.powi(3) / 180.0
                + (17.0 * s(8.0, psi0) - 32.0 * s(4.0, psi0)) * tau.powi(4) / 20_160.0;
            let next = (31.0 * s(10.0, psi0) - 78.0 * s(6.0, psi0) + 80.0 * s(2.0, psi0))
                * tau.powi(5)
                / 226_800.0;
            assert!(
                (gap - series).abs() <= 1.5 * next.abs() + 1e-15,
                "{psi0} at {years} y: gap {gap}, series {series}, next {next}"
            );
        }
    }
}

/// `(ψ₀, t, ψ, i − i₀)` at `K = 1`, `D = 1/2`, from `derivations/node_local_time.gp` by quadrature.
#[rustfmt::skip]
const PENDULUM: [(f64, f64, f64, f64); 54] = [
    (-7.853981633974483e-1, 2.5e-1, -8.0102265479598e-1, -2.4997558792415733e-1),
    (-7.853981633974483e-1, 1e0, -1.0333404846087757e0, -9.755100439695337e-1),
    (-7.853981633974483e-1, 2.5e0, -1.9975997268543007e0, -1.1465331575209883e0),
    (-7.853981633974483e-1, 4e0, -2.3349015776981945e0, 2.9179771835053886e-1),
    (-7.853981633974483e-1, 7.5e0, -7.87149639201222e-1, -8.370118808744173e-2),
    (-7.853981633974483e-1, -3e0, -2.2310875192894337e0, 7.037204622066219e-1),
    (-3.9269908169872414e-1, 2.5e-1, -4.0378819385814146e-1, -1.7807292708764583e-1),
    (-3.9269908169872414e-1, 1e0, -5.79300166204795e-1, -7.829232705290861e-1),
    (-3.9269908169872414e-1, 2.5e0, -1.6629438045322444e0, -1.8385714443554575e0),
    (-3.9269908169872414e-1, 4e0, -2.6315781818266553e0, -6.06243339204707e-1),
    (-3.9269908169872414e-1, 7.5e0, -1.2979597158877831e0, 1.7674189474159103e0),
    (-3.9269908169872414e-1, -3e0, -2.0942003480398887e0, 1.553991034519622e0),
    (-1e0, 2.5e-1, -1.0141766241720391e0, -2.2632198818365878e-1),
    (-1e0, 1e0, -1.2181198714943404e0, -8.309464119707711e-1),
    (-1e0, 2.5e0, -1.9562702928550868e0, -7.76020130745883e-1),
    (-1e0, 4e0, -2.06565368805839e0, 5.153280529578822e-1),
    (-1e0, 7.5e0, -1.0983437232943107e0, -5.825338947635644e-1),
    (-1e0, -3e0, -2.1020477671603346e0, 3.756070143607891e-1),
    (-1.5e0, 2.5e-1, -1.5021936526914494e0, -3.491723615179179e-2),
    (-1.5e0, 1e0, -1.532458968835009e0, -1.1890699897508546e-1),
    (-1.5e0, 2.5e0, -1.6273899061080705e0, -8.495496220040599e-2),
    (-1.5e0, 4e0, -1.6173508777101442e0, 1.0654559219585213e-1),
    (-1.5e0, 7.5e0, -1.5456237081847812e0, -1.322153516465015e-1),
    (-1.5e0, -3e0, -1.640846726014214e0, 2.046601347008441e-2),
    (-1e-3, 2.5e-1, -1.0314130786065125e-3, -5.052242861195408e-4),
    (-1e-3, 1e0, -1.5430801634197175e-3, -2.3503998248808394e-3),
    (-1e-3, 2.5e0, -6.132266992397653e-3, -1.2100285522355396e-2),
    (-1e-3, 4e0, -2.7306510946777714e-2, -5.456959702081984e-2),
    (-1e-3, 7.5e0, -8.490482493614755e-1, -1.5013025190019813e0),
    (-1e-3, -3e0, -1.006757028643762e-2, 2.0035223732981267e-2),
    (3e-1, 2.5e-1, 3.088604361899689e-1, 1.4237289014728244e-1),
    (3e-1, 1e0, 4.507010699733561e-1, 6.400384227088866e-1),
    (3e-1, 2.5e0, 1.4355925331015644e0, 1.8915589945095261e0),
    (3e-1, 4e0, 2.583422956906493e0, 8.790462802609577e-1),
    (3e-1, 7.5e0, 1.9659542737539448e0, -1.7486889369863305e0),
    (3e-1, -3e0, 1.9057116492323252e0, -1.7940247694550455e0),
    (2e0, 2.5e-1, 1.9882153820211337e0, -1.8790455639703962e-1),
    (2e0, 1e0, 1.8216726476200589e0, -6.679780422016459e-1),
    (2e0, 2.5e0, 1.2562598312649207e0, -5.566501282502448e-1),
    (2e0, 4e0, 1.2335886621998253e0, 5.048337469501364e-1),
    (2e0, 7.5e0, 1.849285789991277e0, -6.248397777261838e-1),
    (2e0, -3e0, 1.1577255201364915e0, 2.1942804395605414e-1),
    (-3.5e0, 2.5e-1, -3.510305641310974e0, -1.6553253628851908e-1),
    (-3.5e0, 1e0, -3.6741469464932863e0, -7.341567068775277e-1),
    (-3.5e0, 2.5e0, -4.730246791143835e0, -1.8725728393464114e0),
    (-3.5e0, 4e0, -5.764315376492552e0, -7.010479849598938e-1),
    (-3.5e0, 7.5e0, -4.658841507372432e0, 1.8698519030006737e0),
    (-3.5e0, -3e0, -5.177882987980067e0, 1.6437420310290047e0),
    (1.5e0, 2.5e-1, 1.5021936526914494e0, 3.491723615179179e-2),
    (1.5e0, 1e0, 1.532458968835009e0, 1.1890699897508546e-1),
    (1.5e0, 2.5e0, 1.6273899061080705e0, 8.495496220040599e-2),
    (1.5e0, 4e0, 1.6173508777101442e0, -1.0654559219585213e-1),
    (1.5e0, 7.5e0, 1.5456237081847812e0, 1.322153516465015e-1),
    (1.5e0, -3e0, 1.640846726014214e0, -2.046601347008441e-2),
];

/// `(ψ₀, K(k²))`: the time from rest at `ψ₀` to the stable point at `K = 1`, `D = 1/2`.
#[rustfmt::skip]
const QUARTER: [(f64, f64); 5] = [
    (-7.853981633974483e-1, 1.8540746773013719e0),
    (-3.9269908169872414e-1, 2.4000944591337032e0),
    (-1e-3, 8.294051630281546e0),
    (3e-1, 2.641999774939713e0),
    (-1.5e0, 1.5727668454055226e0),
];

fn unit_drift() -> NodeDrift {
    NodeDrift::new(1.0, 0.5).expect("positive")
}

/// Next to noon the rows lose `k/k'` times the rounding of the amplitude `φ` the Jacobi functions
/// come from (`cn = cos φ`): `10³` at `ψ₀ = −10⁻³`, where the worst row is `7·10⁻¹⁴` in `ψ` and
/// `2·10⁻¹³` in `i − i₀`. Away from noon the rows hold to `10⁻¹⁵`.
#[test]
fn the_pendulum_is_the_quadrature_of_its_energy_integral() {
    let drift = unit_drift();
    let (mut worst_psi, mut worst_i) = (0.0_f64, 0.0_f64);
    for (psi0, t, psi, offset) in PENDULUM {
        let s = drift.pendulum(psi0, t).expect("finite");
        worst_psi = worst_psi.max((s.psi - psi).abs());
        worst_i = worst_i.max((s.inclination_offset - offset).abs());
    }
    assert!(
        worst_psi <= 1e-13 && worst_i <= 4e-13,
        "ψ {worst_psi:e}, i {worst_i:e}"
    );
}

#[test]
fn the_pendulum_reaches_the_stable_point_at_the_quarter_period() {
    let drift = unit_drift();
    for (psi0, quarter) in QUARTER {
        let got = drift.time_to_stable_point(psi0).expect("finite");
        assert!(
            (got - quarter).abs() <= 4.0 * f64::EPSILON * quarter,
            "{psi0}: {got} against {quarter}"
        );
        let s = drift.pendulum(psi0, quarter).expect("finite");
        let stable = if libm::sin(2.0 * psi0) < 0.0 {
            -FRAC_PI_2
        } else {
            FRAC_PI_2
        };
        let stable = stable + PI * libm::round((psi0 - stable) / PI);
        // cn(K) = cos φ at the double next to π/2, 6·10⁻¹⁷, times k/k' = 10³ next to noon
        assert!(
            (s.psi - stable).abs() <= 1e-13,
            "{psi0}: {} against {stable}",
            s.psi
        );
    }
    assert_eq!(drift.time_to_stable_point(0.0), Ok(f64::INFINITY));
    assert_eq!(drift.time_to_stable_point(PI), Ok(f64::INFINITY));
}

/// G4: the energy `ψ'²/2 + (DK/2)·cos 2ψ`, `ψ' = D·(i − i₀)`, is the start's along the solution.
#[test]
fn the_pendulum_keeps_its_energy() {
    let (_, drift) = drift_at_700_km(SUN_SYNCHRONOUS_NODE_RATE);
    let (k, d) = (drift.inclination_rate_amplitude(), drift.node_rate_slope());
    for psi0 in [-FRAC_PI_4, -FRAC_PI_8, -1.0, 0.4, -1e-6, 1.5, -3.0] {
        let e0 = 0.5 * d * k * libm::cos(2.0 * psi0);
        for years in [0.3, 1.0, 3.0, 10.0, 40.0] {
            let s = drift.pendulum(psi0, years * YEAR).expect("finite");
            let rate = d * s.inclination_offset;
            let e = 0.5 * rate * rate + 0.5 * d * k * libm::cos(2.0 * s.psi);
            assert!(
                (e - e0).abs() <= 1e-14 * d * k,
                "{psi0} at {years} y: {e} against {e0}"
            );
        }
    }
}

#[test]
fn the_pendulum_is_even_in_time() {
    let drift = unit_drift();
    for psi0 in [-FRAC_PI_4, 0.3, -1e-3, 2.0] {
        for t in [0.25, 1.0, 4.0] {
            let (f, b) = (
                drift.pendulum(psi0, t).expect("finite"),
                drift.pendulum(psi0, -t).expect("finite"),
            );
            assert!(
                (f.psi - b.psi).abs() <= 1e-15
                    && (f.inclination_offset + b.inclination_offset).abs() <= 1e-15
            );
        }
    }
}

/// The Jacobi functions' two limits, with `√(2DK) = 1`. Next to a stable point `m → 0`, and the
/// swing is the harmonic `χ₀·cos t`; next to noon `m → 1`, `cn → sech`, and from rest at `−ε` the
/// node leaves noon as the linearised unstable point says, `tan ψ = −tan ε·cosh t`, while
/// `ε²·sinh² t` is negligible; at `ε = 10⁻⁹` the Landen step's `1/(2√k')` (module docs) holds it to
/// `10⁻¹³` rad there up to `t = 10`. At noon itself it stays, however long.
#[test]
fn the_pendulum_has_the_small_swing_and_the_separatrix_as_limits() {
    let drift = unit_drift();
    let chi0 = 1e-6;
    for t in [0.5, 1.0, 2.0, 5.0] {
        let s = drift.pendulum(-FRAC_PI_2 + chi0, t).expect("finite");
        assert!(
            (s.psi + FRAC_PI_2 - chi0 * libm::cos(t)).abs() <= 1e-15,
            "{t}: {}",
            s.psi
        );
    }
    let eps = 1e-9;
    for t in [1.0, 5.0, 10.0] {
        let s = drift.pendulum(-eps, t).expect("finite");
        let want = -libm::atan(libm::tan(eps) * libm::cosh(t));
        assert!(
            (s.psi - want).abs() <= 1e-13,
            "{t}: {} against {want}",
            s.psi
        );
    }
    for t in [1.0, 50.0, 800.0, 1e6] {
        let s = drift.pendulum(0.0, t).expect("finite");
        assert_eq!((s.psi, s.inclination_offset), (0.0, 0.0), "noon at {t}");
        let s = drift.pendulum(PI, t).expect("finite");
        assert_eq!((s.psi, s.inclination_offset), (PI, 0.0), "midnight at {t}");
    }
}

/// 2026-01-01 12:00 TT, seconds past J2000.
const EPOCH: f64 = 820_540_800.0;

fn sun_2026() -> AnalyticSun {
    AnalyticSun {
        epoch_j2000_seconds: EPOCH,
    }
}

/// Hours `a − b` reduced to `[−12, 12)`.
fn hours_apart(a: f64, b: f64) -> f64 {
    (a - b + 12.0).rem_euclid(24.0) - 12.0
}

#[test]
fn the_local_time_round_trips_through_the_node() {
    let sun = sun_2026();
    let i = 98.19_f64.to_radians();
    for hours in [0.0, 6.0, 9.0, 10.5, 12.0, 13.5, 18.0, 22.75] {
        for t in [0.0, 1.0e7, -3.0e8, 2.0e9] {
            let raan = raan_for_local_time(hours, i, sun, t).expect("converges");
            assert!((0.0..core::f64::consts::TAU).contains(&raan));
            let back = local_time_of_node(raan, i, sun, t).expect("in span");
            assert!(
                hours_apart(back, hours).abs() <= 1e-12,
                "{hours} h at {t}: {back}"
            );
            let psi = node_angle_from_mean_sun(raan, i, sun, t).expect("in span");
            assert!((local_time_from_angle(psi) - back).abs() <= 1e-13);
        }
    }
    for (psi, hours) in [
        (0.0, 12.0),
        (-FRAC_PI_2, 6.0),
        (FRAC_PI_2, 18.0),
        (PI, 0.0),
        (-PI, 0.0),
    ] {
        assert_eq!(local_time_from_angle(psi), hours);
    }
    assert_eq!(angle_from_local_time(24.0), PI);
    assert_eq!(angle_from_local_time(0.0), PI);
    assert_eq!(angle_from_local_time(12.0), 0.0);
}

/// A plane fixed in J2000 loses the mean Sun's motion, `0.985 647°` a day, `3.94` min of local
/// time; the equator's precession under it moves the node of date by `~10⁻⁴°` a day.
#[test]
fn a_fixed_plane_loses_the_mean_suns_daily_motion() {
    let sun = sun_2026();
    let i = 98.19_f64.to_radians();
    for raan in [0.3, 2.0, 4.5] {
        let a = local_time_of_node(raan, i, sun, 0.0).expect("in span");
        let b = local_time_of_node(raan, i, sun, 86_400.0).expect("in span");
        let want = -36_000.771 / 36_525.0 / 15.0;
        assert!(
            (hours_apart(b, a) - want).abs() <= 2e-5,
            "{}",
            hours_apart(b, a)
        );
    }
}

/// The node of date, not of J2000: a quarter-century of precession puts the J2000 node of a
/// 10:30 plane `0.3°`–`0.4°` west of where the J2000 equinox would put it.
#[test]
fn the_node_is_measured_on_the_equator_of_date() {
    let sun = AnalyticSun {
        epoch_j2000_seconds: 25.0 * 365.25 * 86_400.0,
    };
    let i = 98.19_f64.to_radians();
    let raan = raan_for_local_time(10.5, i, sun, 0.0).expect("converges");
    let naive = sun.mean_longitude(0.0) + angle_from_local_time(10.5);
    let off = (naive - raan + PI).rem_euclid(core::f64::consts::TAU) - PI;
    assert!(
        (0.3..0.4).contains(&off.to_degrees()),
        "{}°",
        off.to_degrees()
    );
}

#[test]
fn input_outside_the_model_is_refused() {
    let sun = sun_2026();
    let i = 1.7;
    assert_eq!(
        local_time_of_node(f64::NAN, i, sun, 0.0),
        Err(NodeTimeError::BadPlane)
    );
    assert_eq!(
        local_time_of_node(1.0, -0.1, sun, 0.0),
        Err(NodeTimeError::BadPlane)
    );
    assert_eq!(
        local_time_of_node(1.0, 3.2, sun, 0.0),
        Err(NodeTimeError::BadPlane)
    );
    assert_eq!(
        local_time_of_node(1.0, i, sun, f64::NAN),
        Err(NodeTimeError::BadInput)
    );
    assert_eq!(
        local_time_of_node(1.0, i, sun, 3.0e9),
        Err(NodeTimeError::OutsideSunSpan)
    );
    assert_eq!(
        raan_for_local_time(f64::NAN, i, sun, 0.0),
        Err(NodeTimeError::BadInput)
    );
    assert_eq!(
        raan_for_local_time(9.0, i, sun, f64::INFINITY),
        Err(NodeTimeError::BadInput)
    );
    assert_eq!(
        raan_for_local_time(9.0, i, sun, -4.0e9),
        Err(NodeTimeError::OutsideSunSpan)
    );
    for (k, d) in [
        (0.0, 1.0),
        (1.0, -1.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
    ] {
        assert_eq!(NodeDrift::new(k, d), Err(NodeTimeError::BadDrift));
    }
    let a = RE + ALTITUDE;
    let n = SUN_SYNCHRONOUS_NODE_RATE;
    for (a, i, n, eps) in [
        (a, 0.0, n, OBLIQUITY),
        (a, PI, n, OBLIQUITY),
        (-a, i, n, OBLIQUITY),
        (a, i, 0.0, OBLIQUITY),
        (a, i, n, PI),
        (a, f64::NAN, n, OBLIQUITY),
    ] {
        assert_eq!(
            NodeDrift::j2(a, i, MU, RE, J2, n, eps),
            Err(NodeTimeError::BadDrift)
        );
    }
    let drift = unit_drift();
    assert_eq!(drift.pendulum(f64::NAN, 1.0), Err(NodeTimeError::BadInput));
    assert_eq!(
        drift.pendulum(0.1, f64::INFINITY),
        Err(NodeTimeError::BadInput)
    );
    assert_eq!(
        drift.time_to_stable_point(f64::NAN),
        Err(NodeTimeError::BadInput)
    );
}

// ---- S1: the DSST propagation ----

/// The uniform mean Sun on the J2000 ecliptic at [`EPOCH`] and its rate: the series' `L` less the
/// IAU 2006 precession in longitude `p_A`, from the `.gp`.
const MEAN_SUN_AT_EPOCH: f64 = 4.900710931309228e0;
const MEAN_SUN_RATE: f64 = 1.9909866533816285e-7;
const SUN_GM: f64 = 1.327_124_400_412_794_6e20;
const MOON_GM: f64 = 4.902_800_118_457_551e12;
const DAY: f64 = 86_400.0;

/// `(ψ₀, i at the epoch, the bound's lin rad/s, quad rad/s², per rad)` from the `.gp`.
#[rustfmt::skip]
const S1: [(f64, f64, f64, f64, f64); 4] = [
    (-1.5707963267948966e0, 1.71364541694321e0, 1.685152640191961e-11, 6.820307777735094e-20, 1.0573893806945201e-3),
    (-7.853981633974483e-1, 1.713710891827277e0, 1.2895047488350031e-11, 6.820307777735094e-20, 1.1390084729423437e-3),
    (-3.9269908169872414e-1, 1.7137374056622112e0, 1.0833125719529625e-11, 6.820307777735094e-20, 1.116842268517895e-3),
    (0.0, 1.71374079900727e0, 1.0351818941794107e-11, 6.820307777735094e-20, 1.0584287070398374e-3),
];

/// The run's `ψ = Ω − λ̄` at each sample time, the DSST stopping at each.
fn s1_run(psi0: f64, inclination: f64, samples: &[f64]) -> Vec<f64> {
    let a = RE + ALTITUDE;
    let node = MEAN_SUN_AT_EPOCH + psi0;
    let tan_half = libm::tan(0.5 * inclination);
    let mut y = [
        a,
        0.0,
        0.0,
        tan_half * libm::cos(node),
        tan_half * libm::sin(node),
        node,
    ];
    let zonal = DsstZonal::from_j(MU, RE, &[J2]).expect("J2");
    let sun = DsstThirdBody::new(MU, SUN_GM);
    let moon = DsstThirdBody::new(MU, MOON_GM);
    let srp = DsstSolarRadiationPressure::new(1.5, 0.0, MU, RE);
    let tesseral = DsstTesseral::new(
        MU,
        RE,
        7.292_115e-5,
        vec![vec![0.0; 3]; 3],
        vec![vec![0.0; 3]; 3],
    )
    .expect("zero field");
    let (asun, amoon) = (
        sun_2026(),
        AnalyticMoon {
            epoch_j2000_seconds: EPOCH,
        },
    );
    let mut out = Vec::with_capacity(samples.len());
    let mut from = 0.0;
    for &to in samples {
        let propagator = DsstMeanPropagator {
            zonal: &zonal,
            sun: &sun,
            moon: &moon,
            srp: &srp,
            tesseral: &tesseral,
            ephemeris: move |t: f64| (asun.position(from + t), amoon.position(from + t)),
            gmst: |t: f64| 7.292_115e-5 * t,
            mu: MU,
        };
        y = propagator
            .propagate(y, to - from)
            .expect("the mean rates follow a circle");
        from = to;
        let psi = libm::atan2(y[4], y[3]) - (MEAN_SUN_AT_EPOCH + MEAN_SUN_RATE * to);
        out.push(psi - core::f64::consts::TAU * libm::round((psi - psi0) / core::f64::consts::TAU));
    }
    out
}

#[test]
fn s1_a_dsst_propagation_holds_the_pendulum_within_the_stated_bound() {
    let (i0, drift) = drift_at_700_km(MEAN_SUN_RATE);
    let mut samples: Vec<f64> = (1..=36).map(|k| f64::from(k) * 30.0 * DAY).collect();
    samples.extend([3.0 * YEAR, 1110.0 * DAY]);
    for (psi0, i_start, lin, quad, per) in S1 {
        // the start's periodic terms are a few 1e-5 rad
        assert!((i_start - i0).abs() <= 6e-5, "{i_start} against {i0}");
        let run = s1_run(psi0, i_start, &samples);
        let mut worst = 0.0_f64;
        for (&t, &psi) in samples.iter().zip(&run) {
            let pendulum = drift.pendulum(psi0, t).expect("finite").psi;
            let bound = lin * t + quad * t * t + per;
            worst = worst.max((psi - pendulum).abs() / bound);
        }
        let at_3 = (run[36] - psi0) * MINUTES_PER_RADIAN;
        eprintln!(
            "S1 at {:05.2} h: {at_3:.3} min in three years, the bound's worst use {worst:.3}",
            local_time_from_angle(psi0)
        );
        assert!(worst <= 1.0, "{psi0}: the DSST leaves the bound, {worst}");
        // the DSST's own three years: 36 min from 09:00, 26 to 27 from 10:30
        if psi0 == -FRAC_PI_4 {
            assert_eq!(libm::round(at_3), -36.0, "{at_3}");
        }
        if psi0 == -FRAC_PI_8 {
            assert!((-27.0..-26.0).contains(&at_3), "{at_3}");
        }
    }
}

/// The bound has teeth: started at the inclination of the instant, 06:00 carries the Sun's and the
/// Moon's periodic terms at the epoch, `−5.3·10⁻⁵` rad, as a mean offset, and leaves the bound.
#[test]
fn s1_the_instants_inclination_leaves_the_bound() {
    let (i0, drift) = drift_at_700_km(MEAN_SUN_RATE);
    let (psi0, _, lin, quad, per) = S1[0];
    let samples: Vec<f64> = (1..=37).map(|k| f64::from(k) * 30.0 * DAY).collect();
    let run = s1_run(psi0, i0, &samples);
    let worst = samples.iter().zip(&run).fold(0.0_f64, |worst, (&t, &psi)| {
        let pendulum = drift.pendulum(psi0, t).expect("finite").psi;
        worst.max((psi - pendulum).abs() / (lin * t + quad * t * t + per))
    });
    assert!(worst > 1.5, "the start's terms went unseen: {worst}");
}
