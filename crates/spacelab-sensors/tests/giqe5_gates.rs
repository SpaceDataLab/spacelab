//! GIQE 5 of `spacelab_sensors::design::optical` against values that decide (Ф31.N).
//!
//! Every row below is printed by `derivations/giqe5.gp` at 60 digits on the exact binary64 inputs it
//! lists, from NGA's *General Image Quality Equation (GIQE) Version 5.0* (2015), eqs. (2), (5) and
//! (7) with Table 2's coefficients as the document prints them; the `.gp` checks its NIIRS against
//! a second route (the weighted GSD in inches, then its logarithm), against Maxima's 50-digit values
//! at `derivations/giqe5.mac`'s sample points, and that every row here is what it prints, verbatim
//! (G2). The NIIRS tolerance is an absolute one: `16u` times the sum of the magnitudes of the
//! equation's terms, the rounding of a sum of a dozen correctly rounded steps. The limits (G3), the
//! monotonicity `giqe5.mac` (6) proves, the refusals (rule 23) and the planted defects (rule 16)
//! follow, and the document's own Tables 3 and 6 as comparator rows (C).

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]
#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::approx_constant,
    reason = "the rows are the shortest round-trip decimals derivations/giqe5.gp prints, compared verbatim; pi/4 and pi/2 are elevations"
)]

use spacelab_sensors::design::DesignError;
use spacelab_sensors::design::optical::{
    GIQE5_MIN_ELEVATION, giqe5_niirs, giqe5_weighted_gsd, giqe5_weighted_rer,
};

const U: f64 = f64::EPSILON / 2.0;
const PI_2: f64 = core::f64::consts::FRAC_PI_2;

/// `(gsd m, elevation rad, rer, snr, niirs)`.
#[rustfmt::skip]
static NIIRS: [(f64, f64, f64, f64, f64); 60] = [
    (10e-201, 1.5533430342749532e-1, 1e-2, 5e-1, 6.2550989102484e2),
    (1e-2, 1.5533430342749532e-1, 5e-1, 1e300, 1.022492547226452e1),
    (3e-1, 1.5533430342749532e-1, 1e-300, 1.2e1, -1.6200000140661741e10),
    (5.2832e-1, 1.5533430342749532e-1, 3.29e-1, 1e-3, -1.7971902497647573e3),
    (1e0, 1.5533430342749532e-1, 1e0, 1e6, 3.6013472997150546e0),
    (5e0, 1.5533430342749532e-1, 1e-1, 3e0, -2.876910738814641e0),
    (1e300, 1.5533430342749532e-1, 9e-1, 1e-300, -1.8e300),
    (10e-201, 3e-1, 1e-2, 5e1, 6.355510492275934e2),
    (1e-2, 3e-1, 5e-1, 5e-1, 5.881149874559007e0),
    (3e-1, 3e-1, 1e-300, 1e300, -1.6199999994429407e10),
    (5.2832e-1, 3e-1, 3.29e-1, 1.2e1, 4.261224325487322e0),
    (1e0, 3e-1, 1e0, 1e-3, -1.796165364699924e3),
    (5e0, 3e-1, 1e-1, 1e6, -4.8595322231376925e-1),
    (1e300, 3e-1, 9e-1, 3e0, -9.928366489690314e2),
    (10e-201, 7.853981633974483e-1, 1e-2, 1e-300, -1.8e300),
    (1e-2, 7.853981633974483e-1, 5e-1, 5e1, 1.0699431446364182e1),
    (3e-1, 7.853981633974483e-1, 1e-300, 5e-1, -1.6200000971433634e10),
    (5.2832e-1, 7.853981633974483e-1, 3.29e-1, 1e300, 4.960431245311317e0),
    (1e0, 7.853981633974483e-1, 1e0, 1.2e1, 3.999120490977642e0),
    (5e0, 7.853981633974483e-1, 1e-1, 1e-3, -1.803491459923418e3),
    (1e300, 7.853981633974483e-1, 9e-1, 1e6, -9.918508903652212e2),
    (10e-201, 1.2e0, 1e-2, 3e0, 6.325333194149074e2),
    (1e-2, 1.2e0, 5e-1, 1e-300, -1.8e300),
    (3e-1, 1.2e0, 1e-300, 5e1, -1.6200000031189276e10),
    (5.2832e-1, 1.2e0, 3.29e-1, 5e-1, -1.0706227590839812e-1),
    (1e0, 1.2e0, 1e0, 1e300, 4.248678263175648e0),
    (5e0, 1.2e0, 1e-1, 1.2e1, -7.080656447062681e-1),
    (1e300, 1.2e0, 9e-1, 1e-3, -2.7919032453730465e3),
    (10e-201, 1.5707963267948966e0, 1e-2, 1e6, 6.362740335231902e2),
    (1e-2, 1.5707963267948966e0, 5e-1, 3e0, 9.828716081434694e0),
    (3e-1, 1.5707963267948966e0, 1e-300, 1e-300, -1.8e300),
    (5.2832e-1, 1.5707963267948966e0, 3.29e-1, 5e1, 4.989590907809381e0),
    (1e0, 1.5707963267948966e0, 1e0, 5e-1, 6.740479391781944e-1),
    (5e0, 1.5707963267948966e0, 1e-1, 1e300, -4.653247521738788e-2),
    (1e300, 1.5707963267948966e0, 9e-1, 1.2e1, -9.918982064498468e2),
    (10e-201, 1.5533430342749532e-1, 1e-2, 1e-3, -1.171038650900285e3),
    (1e-2, 1.5533430342749532e-1, 5e-1, 1e6, 1.022492177336911e1),
    (3e-1, 1.5533430342749532e-1, 1e-300, 3e0, -1.620000046256652e10),
    (5.2832e-1, 1.5533430342749532e-1, 3.29e-1, 1e-300, -1.8e300),
    (1e0, 1.5533430342749532e-1, 1e0, 5e1, 3.5653490997150548e0),
    (5e0, 1.5533430342749532e-1, 1e-1, 5e-1, -7.5649603521180575e0),
    (1e300, 1.5533430342749532e-1, 9e-1, 1e300, -9.923986596678459e2),
    (10e-201, 3e-1, 1e-2, 1.2e1, 6.347123083131031e2),
    (1e-2, 3e-1, 5e-1, 1e-3, -1.7905412079129792e3),
    (3e-1, 3e-1, 1e-300, 1e6, -1.6199999994431301e10),
    (5.2832e-1, 3e-1, 3.29e-1, 3e0, 3.293892038758623e0),
    (1e0, 3e-1, 1e0, 1e-300, -1.8e300),
    (5e0, 3e-1, 1e-1, 5e1, -6.457381505609794e-1),
    (1e300, 3e-1, 9e-1, 5e-1, -9.959138898832781e2),
    (10e-201, 7.853981633974483e-1, 1e-2, 1e300, 6.361491204909777e2),
    (1e-2, 7.853981633974483e-1, 5e-1, 1.2e1, 1.0476347069190929e1),
    (3e-1, 7.853981633974483e-1, 1e-300, 1e-3, -1.6200002790114922e10),
    (5.2832e-1, 7.853981633974483e-1, 3.29e-1, 1e6, 4.960426399785934e0),
    (1e0, 7.853981633974483e-1, 1e0, 3e0, 3.549120490977642e0),
    (5e0, 7.853981633974483e-1, 1e-1, 1e-300, -1.8e300),
    (1e300, 7.853981633974483e-1, 9e-1, 5e1, -9.918925527352706e2),
    (10e-201, 1.2e0, 1e-2, 5e-1, 6.261572201883006e2),
    (1e-2, 1.2e0, 5e-1, 1e300, 1.0872254635725113e1),
    (3e-1, 1.2e0, 1e-300, 1.2e1, -1.6200000140014412e10),
    (5.2832e-1, 1.2e0, 3.29e-1, 1e-3, -1.7965429206012968e3),
];

/// `(gsd, elevation rad, weighted gsd)`.
#[rustfmt::skip]
static WEIGHTED_GSD: [(f64, f64, f64); 25] = [
    (1e-300, 1.5533430342749532e-1, 1.5944838778751844e-300),
    (1e-300, 3e-1, 1.3562920138819598e-300),
    (1e-300, 7.853981633974483e-1, 1.0905077326652577e-300),
    (1e-300, 1.2e0, 1.0177508380765128e-300),
    (1e-300, 1.5707963267948966e0, 1e-300),
    (3e-1, 1.5533430342749532e-1, 4.783451633625553e-1),
    (3e-1, 3e-1, 4.068876041645879e-1),
    (3e-1, 7.853981633974483e-1, 3.2715231979957726e-1),
    (3e-1, 1.2e0, 3.053252514229538e-1),
    (3e-1, 1.5707963267948966e0, 3e-1),
    (5.2832e-1, 1.5533430342749532e-1, 8.423977223590174e-1),
    (5.2832e-1, 3e-1, 7.16556196774117e-1),
    (5.2832e-1, 7.853981633974483e-1, 5.76137045321709e-1),
    (5.2832e-1, 1.2e0, 5.376981227725832e-1),
    (5.2832e-1, 1.5707963267948966e0, 5.2832e-1),
    (7e0, 1.5533430342749532e-1, 1.1161387145126291e1),
    (7e0, 3e-1, 9.494044097173719e0),
    (7e0, 7.853981633974483e-1, 7.633554128656804e0),
    (7e0, 1.2e0, 7.124255866535589e0),
    (7e0, 1.5707963267948966e0, 7e0),
    (1e300, 1.5533430342749532e-1, 1.5944838778751846e300),
    (1e300, 3e-1, 1.3562920138819598e300),
    (1e300, 7.853981633974483e-1, 1.0905077326652577e300),
    (1e300, 1.2e0, 1.0177508380765128e300),
    (1e300, 1.5707963267948966e0, 1e300),
];

/// `(cross-scan rer, along-scan rer, weighted rer)`.
#[rustfmt::skip]
static WEIGHTED_RER: [(f64, f64, f64); 10] = [
    (3.29e-1, 3.02e-1, 3.1074436453175985e-1),
    (3.02e-1, 3.29e-1, 3.1074436453175985e-1),
    (2.2e-1, 9.5e-2, 1.2568688526204844e-1),
    (1e0, 1e0, 1e0),
    (1e0, 1e-300, 10e-201),
    (1e-300, 1e-300, 1e-300),
    (5e-1, 5e-1, 5e-1),
    (9e-1, 1e-2, 4.4814047465571646e-2),
    (1e-5, 1e0, 4.641588833612779e-4),
    (4.1e-1, 3.1e-1, 3.4027947033572786e-1),
];

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

/// The sum of the magnitudes of GIQE 5's terms, the GSD's logarithm counted by its parts.
fn magnitude(gsd: f64, elevation: f64, rer: f64, snr: f64) -> f64 {
    let l = rer.log10().abs();
    9.57 + 3.32
        * (gsd.log10().abs() + 0.0254_f64.log10().abs() + elevation.sin().log10().abs() / 4.0)
        + 3.32 * (-(-1.9 / snr).exp_m1()) * l
        + 2.0 * l.powi(4)
        + 1.8 / snr
}

/// G2: the NIIRS at 60 digits, within `16u` of the terms' magnitude.
#[test]
fn the_niirs_is_giqe5_at_sixty_digits() {
    let mut worst = 0.0_f64;
    for &(gsd, elevation, rer, snr, want) in &NIIRS {
        let got = giqe5_niirs(gsd, elevation, rer, snr).expect("in the domain");
        let scale = magnitude(gsd, elevation, rer, snr);
        let err = (got - want).abs() / (U * scale);
        assert!(
            err <= 16.0,
            "({gsd}, {elevation}, {rer}, {snr}): {err} u of {scale:e}"
        );
        worst = worst.max(err);
    }
    eprintln!("worst NIIRS error {worst} u of the terms' magnitude");
    assert!(worst > 0.0, "every error zero: the gate compares nothing");
}

/// G2: the weighted GSD within `4u` and the weighted RER within `8u`, relative; the domain's lower
/// edge is the double `giqe5.gp` models.
#[test]
fn the_weighted_gsd_and_rer_are_their_closed_forms() {
    let (mut gsd_worst, mut rer_worst) = (0.0_f64, 0.0_f64);
    for &(gsd, elevation, want) in &WEIGHTED_GSD {
        let got = giqe5_weighted_gsd(gsd, elevation).expect("in the domain");
        let err = rel(got, want) / U;
        assert!(err <= 4.0, "({gsd}, {elevation}): {got:e} {want:e}");
        gsd_worst = gsd_worst.max(err);
    }
    for &(a, b, want) in &WEIGHTED_RER {
        let got = giqe5_weighted_rer(a, b).expect("in the domain");
        let err = rel(got, want) / U;
        assert!(err <= 8.0, "({a}, {b}): {got:e} {want:e}");
        rer_worst = rer_worst.max(err);
    }
    eprintln!("worst weighted GSD {gsd_worst} u, weighted RER {rer_worst} u");
    assert_eq!(
        GIQE5_MIN_ELEVATION.to_bits(),
        1.5533430342749532e-1_f64.to_bits()
    );
}

/// G3: the limits `giqe5.mac` (3) and (4) state.
#[test]
fn the_limits_hold() {
    let niirs = |g, e, r, s| giqe5_niirs(g, e, r, s).expect("in the domain");
    let (g, e) = (0.6_f64, 1.1_f64);
    let lg = (g / 0.0254_f64).log10() - e.sin().log10() / 4.0;
    for r in [0.05, 0.2, 0.33, 0.7] {
        let l = f64::log10(r);
        let tol = 64.0 * U * (10.0 + l.abs().powi(4));
        // No noise left: the SNR terms vanish.
        let far = niirs(g, e, r, 1e300) - (9.57 - 3.32 * lg - 2.0 * l.powi(4));
        assert!(far.abs() <= tol, "SNR -> oo at RER {r}: {far:e}");
        // A vanishing SNR: the factor of log10 RER is GIQE 3's 3.32, against RER 1.
        let near = niirs(g, e, r, 1e-3) - niirs(g, e, 1.0, 1e-3) - (3.32 * l - 2.0 * l.powi(4));
        assert!(
            near.abs() <= 64.0 * U * 1.8e3,
            "SNR -> 0 at RER {r}: {near:e}"
        );
        // Doubling the GSD costs 3.32 log10 2, whatever the RER and SNR.
        for s in [2.0, 30.0] {
            let step = niirs(g, e, r, s) - niirs(2.0 * g, e, r, s) - 3.32 * 2f64.log10();
            assert!(step.abs() <= 2.0 * tol, "doubling at ({r}, {s}): {step:e}");
        }
    }
    // RER 1: only the GSD and the noise.
    let one = niirs(g, e, 1.0, 7.0) - (9.57 - 3.32 * lg - 1.8 / 7.0);
    assert!(one.abs() <= 64.0 * U * 10.0, "RER 1: {one:e}");
    // At nadir the weighted GSD is the normal-plane one, to the bit.
    assert_eq!(giqe5_weighted_gsd(0.37, PI_2), Ok(0.37));
    // Equal edge responses weight to themselves.
    assert!(rel(giqe5_weighted_rer(0.41, 0.41).expect("in"), 0.41) <= 4.0 * U);
}

/// G1, `giqe5.mac` (6) and (7): NIIRS rises with the RER and with the SNR; the weighted RER lies
/// between the lesser input and the geometric mean, the weighted GSD between the normal- and the
/// ground-plane ones.
#[test]
fn the_orderings_hold() {
    let rers = [1e-6, 0.01, 0.1, 0.2, 0.3, 0.33, 0.5, 0.8, 0.99, 1.0];
    let snrs = [0.01, 0.5, 1.0, 3.0, 5.0, 15.0, 50.0, 1e3, 1e8];
    let mut compared = 0;
    for e in [GIQE5_MIN_ELEVATION, 0.6, PI_2] {
        for w in rers.windows(2) {
            for &s in &snrs {
                let (lo, hi) = (
                    giqe5_niirs(0.5, e, w[0], s).expect("in"),
                    giqe5_niirs(0.5, e, w[1], s).expect("in"),
                );
                assert!(lo < hi, "RER {} -> {} at SNR {s}", w[0], w[1]);
                compared += 1;
            }
        }
        for w in snrs.windows(2) {
            for &r in &rers[..rers.len() - 1] {
                let (lo, hi) = (
                    giqe5_niirs(0.5, e, r, w[0]).expect("in"),
                    giqe5_niirs(0.5, e, r, w[1]).expect("in"),
                );
                assert!(lo < hi, "SNR {} -> {} at RER {r}", w[0], w[1]);
                compared += 1;
            }
        }
        let g = giqe5_weighted_gsd(1.0, e).expect("in");
        assert!((1.0..=1.0 / e.sin().sqrt()).contains(&g), "{e}: {g}");
    }
    assert_eq!(compared, 3 * (9 * 9 + 8 * 9));
    for (a, b) in [(0.329, 0.1), (0.9, 0.3), (0.5, 0.49), (1.0, 1e-3)] {
        let w = giqe5_weighted_rer(a, b).expect("in");
        assert!(b <= w && w <= (a * b).sqrt(), "({a}, {b}): {w}");
        assert_eq!(giqe5_weighted_rer(b, a), Ok(w));
    }
}

/// Rule 23: outside its domain each function returns a typed error, never NaN or a panic.
#[test]
fn outside_the_domain_is_a_typed_error() {
    let out = |r: Result<f64, DesignError>| matches!(r, Err(DesignError::OutOfDomain { .. }));
    let below = GIQE5_MIN_ELEVATION.next_down();
    for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        assert!(out(giqe5_niirs(bad, 1.0, 0.3, 10.0)));
        assert!(out(giqe5_niirs(0.5, 1.0, 0.3, bad)));
        assert!(out(giqe5_niirs(0.5, 1.0, bad, 10.0)));
        assert!(out(giqe5_weighted_gsd(bad, 1.0)));
        assert!(out(giqe5_weighted_rer(bad, 0.3)) && out(giqe5_weighted_rer(0.3, bad)));
    }
    for bad in [f64::NAN, below, PI_2.next_up(), -1.0, 2.0] {
        assert!(out(giqe5_niirs(0.5, bad, 0.3, 10.0)));
        assert!(out(giqe5_weighted_gsd(0.5, bad)));
    }
    let past_one = 1.0_f64.next_up();
    assert!(out(giqe5_niirs(0.5, 1.0, past_one, 10.0)));
    assert!(out(giqe5_weighted_rer(past_one, 0.3)));
    // The edges themselves are in.
    assert!(giqe5_niirs(0.5, GIQE5_MIN_ELEVATION, 1.0, 10.0).is_ok());
    assert!(giqe5_niirs(0.5, PI_2, f64::MIN_POSITIVE, 10.0).is_ok());
    // 1.8/SNR past the largest double, and a weighted GSD past it.
    assert_eq!(
        giqe5_niirs(0.5, 1.0, 0.3, 1e-310),
        Err(DesignError::Overflow {
            quantity: "giqe5_niirs"
        })
    );
    assert_eq!(
        giqe5_weighted_gsd(f64::MAX, GIQE5_MIN_ELEVATION),
        Err(DesignError::Overflow {
            quantity: "giqe5_weighted_gsd"
        })
    );
    // A GSD whose value in inches overflows still has a NIIRS.
    assert!(giqe5_niirs(f64::MAX, GIQE5_MIN_ELEVATION, 0.3, 10.0).is_ok_and(f64::is_finite));
}

/// Rule 16: the GSD left in metres, the ground-plane GSD for the weighted one, and the quartic of
/// `log10(RER⁴)` for that of `log10 RER` each miss the rows.
#[test]
fn planted_defects_miss_the_rows() {
    let planted = |f: &dyn Fn(f64, f64, f64, f64) -> f64| {
        NIIRS
            .iter()
            .filter(|&&(g, e, r, s, want)| {
                (f(g, e, r, s) - want).abs() > 16.0 * U * magnitude(g, e, r, s)
            })
            .count()
    };
    let shipped = |g, e, r, s| giqe5_niirs(g, e, r, s).expect("in");
    assert_eq!(planted(&shipped), 0);
    let metres = |g: f64, e, r, s| shipped(g / 0.0254, e, r, s);
    let ground_plane = |g: f64, e: f64, r, s| shipped(g / e.sin().powf(0.25), e, r, s);
    let quartic = |g, e, r: f64, s| {
        let l = r.log10();
        shipped(g, e, r, s) + 2.0 * l.powi(4) - 2.0 * (4.0 * l)
    };
    let missed = [planted(&metres), planted(&ground_plane), planted(&quartic)];
    eprintln!("missed {missed:?}");
    assert!(missed.iter().all(|&m| m >= 40), "{missed:?}");
}

/// (C) The document's own worked values, as comparator rows: each prints the distance between
/// this code and the number NGA's *GIQE Version 5.0* prints, and decides nothing. Its Table 3
/// gives `RER_wt` from `RER_cs` and `RER_as` (Q = 1); its Table 6 the NIIRS loss to smear from
/// Table 3's and Table 5's RERs (Q = 1 and Q = 2, the cross-scan RER the zero-smear one), at SNR 50
/// and 5. Both print RERs to three decimals and losses to two, which bounds the agreement.
#[test]
fn published_worked_values_as_comparator_rows() {
    let smear = [0, 1, 2, 4, 8];
    let along_q1 = [0.329, 0.302, 0.247, 0.169, 0.100];
    let along_q2 = [0.22, 0.211, 0.187, 0.138, 0.095];
    let table3_wt = [0.329, 0.311, 0.272, 0.211, 0.149];
    let table6 = [
        [0.0, 0.0, 0.0, 0.0],
        [-0.03, -0.03, -0.05, -0.04],
        [-0.11, -0.12, -0.19, -0.17],
        [-0.33, -0.43, -0.51, -0.56],
        [-0.87, -0.97, -1.19, -1.20],
    ];
    let loss = |along: &[f64; 5], i: usize, snr: f64| {
        let n = |a| {
            let r = giqe5_weighted_rer(along[0], a).expect("in");
            giqe5_niirs(1.0, PI_2, r, snr).expect("in")
        };
        n(along[i]) - n(along[0])
    };
    let mut worst = 0.0_f64;
    for i in 0..5 {
        let wt = giqe5_weighted_rer(along_q1[0], along_q1[i]).expect("in");
        eprintln!(
            "C  Table 3, {} px: RER_wt ours {wt:.5} printed {:.3}, distance {:+.1e}",
            smear[i],
            table3_wt[i],
            wt - table3_wt[i]
        );
        let ours = [
            loss(&along_q1, i, 50.0),
            loss(&along_q2, i, 50.0),
            loss(&along_q1, i, 5.0),
            loss(&along_q2, i, 5.0),
        ];
        for (k, what) in ["SNR 50 Q 1", "SNR 50 Q 2", "SNR 5 Q 1", "SNR 5 Q 2"]
            .iter()
            .enumerate()
        {
            eprintln!(
                "C  Table 6, {} px, {what}: ours {:+.4} printed {:+.2}, distance {:+.4}",
                smear[i],
                ours[k],
                table6[i][k],
                ours[k] - table6[i][k]
            );
            worst = worst.max((ours[k] - table6[i][k]).abs());
        }
    }
    eprintln!("C  Table 6 worst distance {worst:.4} NIIRS");
}
