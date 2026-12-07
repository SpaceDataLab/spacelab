//! Celestial Intermediate Origin (CIO) based Earth orientation, IAU 2006/2000A.
//!
//! The three quantities that place the Celestial Intermediate Pole and the CIO,
//! and turn the Earth beneath them:
//!
//! * [`cip_xy`] — the CIP coordinates `X, Y` in the GCRS, from the IAU 2006/2000A
//!   series (frame bias + precession + nutation), IERS Conventions 2010 tables
//!   5.2a/5.2b.
//! * [`cio_locator_s`] — the CIO locator `s`, positioning the CIO on the CIP
//!   equator, table 5.2c/5.2d.
//! * [`era`] — the Earth Rotation Angle, the linear IAU 2000 function of UT1.
//!
//! Together with polar motion these give the full GCRF→ITRF orientation; the frame
//! composition lives in `spacelab-frames`, which consumes these three.
//!
//! # Provenance
//!
//! The `X, Y, s` series coefficients (`crate::cio_tables`) are machine-extracted by
//! `derivations/cio06_tables.py` and held term by term to the IERS Conventions (2010)
//! Tables 5.2a, 5.2b and 5.2d by `derivations/cio_iers.mac`;
//! `derivations/cio_nutation_series.mac` sums them in 40-digit arithmetic and writes
//! the values the tests hold [`cip_xy`] and [`cio_locator_s`] to. The ERA constants
//! are the IAU 2000 values (Capitaine et al. 2000);
//! `derivations/fundamental_arguments.mac` holds them to the published decimals and
//! writes the exact angles the ERA test holds [`era`] to. `pyerfa` and the SOFA
//! `t_xy06`, `t_s06` and `t_era00` vectors are comparators.
//!
//! # Domain
//!
//! The `X, Y` and `s` series are read only at TT from J1000.0 to J3000.0, ten Julian centuries
//! either side of J2000 (`|t| ≤ 10`); outside them [`cip_xy`] and [`cio_locator_s`] answer `None`.
//! Their polynomial part is the P03 precession (IERS Conventions 2010, TN36 §5.6.4), and
//! Capitaine, Wallace & Chapront (2003, A&A 412, 567, §6.1.2, p. 574) fitted its ecliptic to DE406
//! on exactly that span — "Our samples were spaced 0.7 years from J1000 to J3000, giving a t range
//! of ±10" — and state it for the result: the fitted polynomials "can be expected to be valid over
//! the entire time span used (in our case 1000–3000 AD)". Capitaine, Wallace & Chapront (2004, A&A
//! 421, 365, abstract) put the adopted ecliptic's accuracy at "about 0.05 mas/cy over a
//! two-millennium interval centered on J2000".
//!
//! TN36 states no interval for the developments themselves (§5.5.4: "Developments valid at the
//! microarcsecond level"; Table 5.2d's "1975–2025" selects the terms it prints), and SOFA's
//! `iauXy06` and `iauS06` none either. The 2003 paper's §7.3.2 (p. 583) states the CIP's accuracy
//! "over a time span of a few hundred years", and Vondrák, Capitaine & Wallace (Journées 2010,
//! p. 24) call the IAU 2006 model "usable only for a limited time interval (several centuries
//! around the epoch J2000.0)": accuracies over an unstated span, not a bound, so not the one read
//! here. Past ±10 centuries nothing bounds the series: the `t⁵` polynomial and the Poisson terms
//! grow without limit, and from about ±160 centuries `X² + Y² > 1`, which no pole satisfies.

use spacelab_core::{
    Angle,
    time::{Epoch, NS_PER_DAY, Tt, Ut1},
};

use crate::cio_tables::{
    S_COS, S_MULT, S_POLY, S_PT, S_SIN, XY_AMP, XY_CODE, XY_MULT, XY_OFFSET, XYP,
};
use crate::fundamental::{
    DAS2R, fad03, fae03, faf03, faju03, fal03, falp03, fama03, fame03, fane03, faom03, fapa03,
    fasa03, faur03, fave03,
};

/// The first TT instant the series are read at, J1000.0: ten Julian centuries, 365 250 days, before
/// J2000.
const SERIES_FIRST_NS: i128 = -365_250 * NS_PER_DAY;

/// The last TT instant the series are read at, J3000.0: ten Julian centuries after J2000.
const SERIES_LAST_NS: i128 = 365_250 * NS_PER_DAY;

/// Whether `tt` falls in the span the series are stated for, J1000.0 to J3000.0 (the module's
/// *Domain*).
fn in_series_span(tt: Epoch<Tt>) -> bool {
    (SERIES_FIRST_NS..=SERIES_LAST_NS).contains(&tt.ns_since_j2000())
}

/// The 14 fundamental arguments in the order the `X, Y` series indexes them.
fn fa14(t: f64) -> [f64; 14] {
    [
        fal03(t),
        falp03(t),
        faf03(t),
        fad03(t),
        faom03(t),
        fame03(t),
        fave03(t),
        fae03(t),
        fama03(t),
        faju03(t),
        fasa03(t),
        faur03(t),
        fane03(t),
        fapa03(t),
    ]
}

/// The 8 fundamental arguments in the order the `s` series indexes them
/// (`l, l', F, D, Ω, Venus, Earth, pA` — note Venus and Earth, not Mercury).
fn fa8(t: f64) -> [f64; 8] {
    [
        fal03(t),
        falp03(t),
        faf03(t),
        fad03(t),
        faom03(t),
        fave03(t),
        fae03(t),
        fapa03(t),
    ]
}

/// CIP coordinates `X, Y` (radians) in the GCRS, IAU 2006/2000A series.
///
/// Evaluates the polynomial part (arcseconds) plus the periodic series (amplitudes
/// in microarcseconds; `sin`/`cos` computed once per frequency), IERS Conventions
/// 2010 Eq. 5.16.
///
/// `None` outside TT J1000.0 to J3000.0, where the series is not stated (the module's *Domain*).
///
/// # Example
///
/// ```
/// use spacelab_core::{Epoch, Tt};
/// use spacelab_fa::cip_xy;
///
/// // TT JD 2400000.5 + 53736.0, t = 0.06: eq (5.16) summed in 40-digit arithmetic
/// // (derivations/cio_nutation_series.mac).
/// let (x, y) = cip_xy(Epoch::<Tt>::from_days_since_j2000(2191.5).unwrap()).unwrap();
/// assert!((x - 5.791_308_486_706_010e-4).abs() < 1e-17);
/// assert!((y - 4.020_579_816_732_956e-5).abs() < 1e-17);
/// // One day past J3000.0 the series is not stated, and it is not read.
/// assert_eq!(cip_xy(Epoch::<Tt>::from_days_since_j2000(365_251.0).unwrap()), None);
/// ```
#[must_use]
pub fn cip_xy(tt: Epoch<Tt>) -> Option<(f64, f64)> {
    in_series_span(tt).then(|| xy_series(tt))
}

/// The `X, Y` series summed at `tt`, inside its span.
#[allow(clippy::many_single_char_names)] // IERS notation: t, x, y, s, c
fn xy_series(tt: Epoch<Tt>) -> (f64, f64) {
    let t = tt.julian_centuries();
    let fa = fa14(t);

    let mut pt = [1.0_f64; 6];
    for k in 1..6 {
        pt[k] = pt[k - 1] * t;
    }

    // Polynomial part (arcsec), high power first.
    let mut xpr = 0.0;
    let mut ypr = 0.0;
    for j in (0..6).rev() {
        xpr += XYP[0][j] * pt[j];
        ypr += XYP[1][j] * pt[j];
    }

    // Periodic part (microarcsec accumulators).
    let mut xacc = 0.0;
    let mut yacc = 0.0;
    for p in 0..1309 {
        let mut arg = 0.0;
        for k in 0..14 {
            let m = XY_MULT[p][k];
            if m != 0 {
                arg += f64::from(m) * fa[k];
            }
        }
        let s = libm::sin(arg);
        let c = libm::cos(arg);
        for idx in XY_OFFSET[p] as usize..XY_OFFSET[p + 1] as usize {
            let code = XY_CODE[idx];
            let trig = if code & 0b10 == 0 { s } else { c };
            let val = XY_AMP[idx] * trig * pt[(code >> 2) as usize];
            if code & 1 == 0 {
                xacc += val;
            } else {
                yacc += val;
            }
        }
    }

    let x = DAS2R * (xpr + xacc / 1e6);
    let y = DAS2R * (ypr + yacc / 1e6);
    (x, y)
}

/// CIO locator `s` (radians) given the CIP coordinates, IAU 2006/2000A.
///
/// `s` positions the CIO on the CIP equator; IERS Conventions 2010 Eq. 5.18. The
/// `− x·y/2` term is the exact geometric part, the series the small remainder.
///
/// `None` outside TT J1000.0 to J3000.0, as for [`cip_xy`]: the series is derived from the `X, Y`
/// developments (TN36 §5.5.6) and is stated for no wider span.
#[must_use]
pub fn cio_locator_s(tt: Epoch<Tt>, x: f64, y: f64) -> Option<f64> {
    in_series_span(tt).then(|| s_series(tt, x, y))
}

/// The `s + XY/2` series summed at `tt`, less `XY/2`, inside its span.
#[allow(clippy::many_single_char_names)] // IERS notation: t, x, y, w, s
fn s_series(tt: Epoch<Tt>, x: f64, y: f64) -> f64 {
    let t = tt.julian_centuries();
    let fa = fa8(t);

    let mut w = S_POLY;
    for i in 0..66 {
        let mut arg = 0.0;
        for k in 0..8 {
            let m = S_MULT[i][k];
            if m != 0 {
                arg += f64::from(m) * fa[k];
            }
        }
        w[S_PT[i] as usize] += S_SIN[i] * libm::sin(arg) + S_COS[i] * libm::cos(arg);
    }

    let poly = (w[0] + (w[1] + (w[2] + (w[3] + (w[4] + w[5] * t) * t) * t) * t) * t) * DAS2R;
    poly - x * y / 2.0
}

/// Earth Rotation Angle (IAU 2000) as a function of UT1.
///
/// `ERA(Tu) = 2π (0.779_057_273_264_0 + 1.002_737_811_911_354_48 · Tu)` with `Tu`
/// the number of UT1 days since J2000.0 (Capitaine et al. 2000). The
/// unit coefficient on `Tu` contributes only whole turns, so the exact day fraction
/// carries it and the large day count never enters the reduced angle.
///
/// # Example
///
/// ```
/// use core::f64::consts::TAU;
/// use spacelab_core::{Epoch, Ut1};
/// use spacelab_fa::era;
///
/// let at_j2000 = era(Epoch::<Ut1>::J2000).radians();
/// // At Tu = 0 the defining formula leaves 2π · 0.7790572732640 (Capitaine et al. 2000).
/// assert!((at_j2000 - TAU * 0.779_057_273_264_0).abs() < 1e-15);
///
/// let next = era(Epoch::<Ut1>::from_ns_since_j2000_i64(86_400_000_000_000)).radians();
/// let advance = (next - at_j2000).rem_euclid(TAU);
/// // A UT1 day later the unit coefficient has added a whole turn, leaving
/// // 2π · 0.00273781191135448 (Capitaine et al. 2000): the excess of a sidereal rotation.
/// assert!((advance - TAU * 0.002_737_811_911_354_48).abs() < 1e-14);
/// ```
#[must_use]
pub fn era(ut1: Epoch<Ut1>) -> Angle {
    let (day, frac) = ut1.day_and_fraction();
    #[allow(clippy::cast_precision_loss)] // |day| ≪ 2^53 for any epoch of interest
    let tu = day as f64 + frac;
    // 0.779… + frac carries the integer-stripped unit term; the small linear term
    // uses the full day count.
    let turns = 0.779_057_273_264_0 + frac + 0.002_737_811_911_354_48 * tu;
    Angle::from_radians(reduce_turns_to_radians(turns))
}

/// Reduce a value in turns to `[0, 2π)` radians.
fn reduce_turns_to_radians(turns: f64) -> f64 {
    let mut f = turns - libm::floor(turns);
    if f >= 1.0 {
        f -= 1.0;
    } else if f < 0.0 {
        f += 1.0;
    }
    debug_assert!((0.0..1.0).contains(&f));
    f * Angle::TAU
}

#[cfg(test)]
mod tests {
    // Exact values to 25 digits as the derivation prints them, and verbatim SOFA values.
    #![allow(clippy::excessive_precision, clippy::unreadable_literal)]
    #![allow(clippy::unwrap_used)] // a panicking test is a failing test

    use super::*;
    use proptest::prelude::*;

    /// TT epoch (days since J2000) whose Julian-century value is exactly 0.06 — the
    /// SOFA self-test epoch, TT JD 2400000.5 + 53736.0.
    fn sofa_tt() -> Epoch<Tt> {
        Epoch::from_days_since_j2000(2191.5).unwrap()
    }

    /// TT days since J2000 at which the series are held: `t = 0.06` (the SOFA self-test epoch), a
    /// century and half a century either side of J2000, and two centuries out — the epochs of
    /// [`crate::fundamental`]'s arguments.
    const SERIES_DAYS: [f64; 6] = [2191.5, -36_525.0, -18_262.5, 18_262.5, 36_525.0, 73_050.0];

    /// `X, Y` at [`SERIES_DAYS`]: eq (5.16) summed in 40-digit arithmetic over the IERS (2010)
    /// Tables 5.2a and 5.2b, to 25 digits (`derivations/cio_nutation_series.mac` reads this table
    /// back).
    const XY_EXACT: [[f64; 2]; 6] = [
        [5.791308486706010461598920e-4, 4.020579816732956051573133e-5],
        [
            -9.684090413737693249881655e-3,
            -1.189116481842916528410902e-4,
        ],
        [
            -4.865602325789341414289917e-3,
            1.314839585232979065839028e-5,
        ],
        [
            4.886533763528366947797060e-3,
            -5.341831990202507094031032e-5,
        ],
        [
            9.720704461729240764099680e-3,
            -6.730586996167223499345463e-5,
        ],
        [
            1.943690565478396271085283e-2,
            -4.742699904065940052508769e-4,
        ],
    ];

    /// `s` at [`SERIES_DAYS`] for the `X, Y` the doubles of [`XY_EXACT`] give: eq (5.18) summed over
    /// Table 5.2d likewise.
    const S_EXACT: [f64; 6] = [
        -1.220032213076461748658837e-8,
        -2.336591912459084400110537e-7,
        6.443279169766965442454561e-8,
        1.058366160190405539193861e-7,
        -4.805119345337526002948732e-9,
        1.832705450102923244183486e-6,
    ];

    /// The worst `X, Y` miss measured is 1.041e-17 rad, `X` two centuries out: three ulps of its
    /// 0.019 rad, inside what the arguments' own 1.6e-12 rad miss there makes of the 6.8″ 18.6-year
    /// term. The bound is 3.8 times that.
    const XY_BOUND: f64 = 4.0e-17;

    /// The worst `s` miss measured is 4.235e-21 rad, two centuries out: the arguments' 1.6e-12 rad
    /// miss there times the series' largest amplitude, 2640.73 µas. The bound is 3.5 times that.
    const S_BOUND: f64 = 1.5e-20;

    /// `X, Y` are their series summed exactly. (G3)
    ///
    /// One epoch near J2000 cannot see the series' high powers of `t`: at `t = 0.06` a `t⁴` Poisson
    /// term is a hundred-thousandth of its `t⁰` sibling. A century out and two centuries out they
    /// carry their own weight, and the epochs those sit at are the ones [`crate::fundamental`]'s
    /// arguments are held at.
    #[test]
    fn the_cip_is_its_series_summed_exactly() {
        let mut worst = (0.0_f64, 0.0_f64);
        for (days, want) in SERIES_DAYS.into_iter().zip(XY_EXACT) {
            let (x, y) = cip_xy(Epoch::from_days_since_j2000(days).unwrap()).unwrap();
            for miss in [(x - want[0]).abs(), (y - want[1]).abs()] {
                if miss > worst.0 || miss.is_nan() {
                    worst = (miss, days);
                }
            }
        }
        assert!(worst.0 < XY_BOUND, "{:.3e} at day {}", worst.0, worst.1);
    }

    /// `s` is its series summed exactly, for given `X, Y`. (G3)
    #[test]
    fn the_cio_locator_is_its_series_summed_exactly() {
        let mut worst = (0.0_f64, 0.0_f64);
        for ((days, xy), want) in SERIES_DAYS.into_iter().zip(XY_EXACT).zip(S_EXACT) {
            let s =
                cio_locator_s(Epoch::from_days_since_j2000(days).unwrap(), xy[0], xy[1]).unwrap();
            let miss = (s - want).abs();
            if miss > worst.0 || miss.is_nan() {
                worst = (miss, days);
            }
        }
        assert!(worst.0 < S_BOUND, "{:.3e} at day {}", worst.0, worst.1);
    }

    /// The distances to the SOFA `t_xy06` golden vector.
    #[test]
    #[ignore = "comparator: the distance to SOFA, not a verdict"]
    fn cip_xy_distance_to_sofa() {
        let (x, y) = cip_xy(sofa_tt()).unwrap();
        comparison_row(
            "sofa",
            "the CIP X, Y at the t_xy06 epoch",
            &[
                (x - 0.579_130_848_670_601_097_5e-3).abs(),
                (y - 0.402_057_981_673_295_814_1e-4).abs(),
            ],
        );
    }

    /// The `X, Y` series carries the **full** IAU 2000A nutation, not a truncation. (S1)
    ///
    /// The classical (equinox-based) route builds `X, Y` from frame bias +
    /// precession + the complete 678+687-term IAU 2000A nutation ([`crate::nutation`])
    /// and reads them off the resulting pole; ERFA exposes it as `xys06a`. The `X, Y`
    /// series evaluated by [`cip_xy`] is an independent, direct-series formulation of
    /// the same IAU 2006/2000A model. That the two agree to sub-microarcsecond here
    /// (`|ΔX| ≈ 3.9e-13`, `|ΔY| ≈ 2.8e-12` rad — well under `5e-11`) can only hold if
    /// the series encodes the full nutation; a truncated nutation would diverge by
    /// orders of magnitude more. Reference `X, Y` from `erfa.xys06a` at the SOFA
    /// epoch — see `derivations/nut00a_tables.py`.
    #[test]
    fn cip_xy_series_carries_full_2000a_nutation() {
        let (x, y) = cip_xy(sofa_tt()).unwrap();
        let xys06a_x = 5.791_308_482_835_291_066_0e-4;
        let xys06a_y = 4.020_580_099_467_485_624_1e-5;
        let dx = (x - xys06a_x).abs();
        let dy = (y - xys06a_y).abs();
        assert!(dx < 5e-11, "X vs xys06a: {dx:.3e}");
        assert!(dy < 5e-11, "Y vs xys06a: {dy:.3e}");
    }

    /// The distance to the SOFA `t_s06` golden vector, for its reference `X, Y`.
    #[test]
    #[ignore = "comparator: the distance to SOFA, not a verdict"]
    fn cio_locator_distance_to_sofa() {
        let x = 0.579_130_848_670_601_100_0e-3;
        let y = 0.402_057_981_673_296_121_9e-4;
        let s = cio_locator_s(sofa_tt(), x, y).unwrap();
        comparison_row(
            "sofa",
            "the CIO locator s at the t_s06 epoch",
            &[(s - -0.122_003_221_307_646_311_7e-7).abs()],
        );
    }

    /// UT1 days since J2000: the SOFA `t_era00` epoch (JD 2400000.5 + 54388.0), and five more whose
    /// day fractions are a quarter, an eighth and none at all.
    const ERA_DAYS: [f64; 6] = [2843.5, 2843.25, -1234.125, 18262.375, 0.0, -0.75];

    /// The ERA at [`ERA_DAYS`]: Capitaine et al. (2000) in exact arithmetic, reduced to `[0, 2π)`, to
    /// 25 digits (`derivations/fundamental_arguments.mac` reads this table back).
    const ERA_EXACT: [f64; 6] = [
        4.022837240028158101781625e-1,
        5.110372159493694735572060e0,
        1.729479102667400704953986e0,
        9.613592572988905425073335e-1,
        4.894961212823756883076502e0,
        1.696705977576342284823349e-1,
    ];

    /// The worst miss measured is 9.659e-15 rad, at day 18262.375: 0.22 of the 4.46e-14 rad that one
    /// ulp of its ~51-turn sum is. The bound is 3.1 times that.
    const ERA_BOUND: f64 = 3.0e-14;

    /// The ERA is its linear function of UT1, reduced to one turn. (G3)
    ///
    /// The SOFA epoch sits at UT1 midnight-plus-half-a-day, and a half turn of `frac` is exactly
    /// the half of a turn that the reduction to `[0, 2π)` throws away: negating `frac` there moves
    /// the angle by a whole turn and changes nothing. One epoch cannot separate the two terms
    /// `frac` appears in — the integer-stripped unit coefficient and the small linear one — so the
    /// other five carry fractions of a quarter, an eighth and none at all; mistaking the sign of a
    /// quarter-day fraction is 1.6 rad.
    #[test]
    fn era_is_its_linear_function_of_ut1_reduced_to_one_turn() {
        let mut worst = (0.0_f64, 0.0_f64);
        for (days, want) in ERA_DAYS.into_iter().zip(ERA_EXACT) {
            let miss =
                (era(Epoch::<Ut1>::from_days_since_j2000(days).unwrap()).radians() - want).abs();
            if miss > worst.0 || miss.is_nan() {
                worst = (miss, days);
            }
        }
        assert!(worst.0 < ERA_BOUND, "{:.3e} at day {}", worst.0, worst.1);
    }

    /// The distance to the SOFA `t_era00` golden vector at UT1 JD 2400000.5 + 54388.0.
    #[test]
    #[ignore = "comparator: the distance to SOFA, not a verdict"]
    fn era_distance_to_sofa() {
        let got = era(Epoch::<Ut1>::from_days_since_j2000(2843.5).unwrap()).radians();
        comparison_row(
            "sofa",
            "the ERA at the t_era00 epoch",
            &[(got - 0.402_283_724_002_815_810_2).abs()],
        );
    }

    /// The distances to `erfa.era00` at the five day fractions other than a half day.
    ///
    /// `era00` multiplies the whole turn count by 2π and reduces the radian value, so its answer
    /// carries the ulp of a ~320 rad quantity, while reducing in turns first — what [`era`] does —
    /// carries the ulp of ~51.
    #[test]
    #[ignore = "comparator: the distance to pyerfa, not a verdict"]
    fn era_distance_to_pyerfa_at_other_day_fractions() {
        let cases = [
            (2843.25_f64, 5.110_372_159_493_699_94e0),
            (-1234.125, 1.729_479_102_667_401_24e0),
            (18262.375, 9.613_592_572_989_020_37e-1),
            (0.0, 4.894_961_212_823_756_29e0),
            (-0.75, 1.696_705_977_576_341_28e-1),
        ];
        let distances = cases.map(|(days, want)| {
            (era(Epoch::<Ut1>::from_days_since_j2000(days).unwrap()).radians() - want).abs()
        });
        comparison_row(
            "pyerfa",
            "the ERA at five day fractions other than a half day",
            &distances,
        );
    }

    /// One `comparison | ...` row of `tools/compare.py`, in radians.
    fn comparison_row(code: &str, quantity: &str, distances: &[f64]) {
        let max = distances.iter().copied().fold(0.0, f64::max);
        #[expect(clippy::cast_precision_loss, reason = "a count of a few distances")]
        let rms = (distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64).sqrt();
        println!(
            "comparison | {code} | not recorded | {quantity} | rad | {} | {max:.3e} | {rms:.3e}",
            distances.len()
        );
    }

    /// The reduction is total: every finite input leaves an angle in `[0, 2π)`.
    ///
    /// `turns - floor(turns)` is exact in `[0, 1)` for almost every argument, but for a
    /// tiny negative one it is `1 - ε` rounded, which is `1.0` — the case the correction
    /// after the subtraction exists for. No UT1 reaches it through [`era`]; that is why it
    /// is tested here rather than through the public function.
    #[test]
    #[allow(clippy::float_cmp)] // exactly zero, and being exactly it is the assertion
    fn the_turns_reduction_leaves_no_angle_outside_one_turn() {
        for turns in [
            -1e-20,
            -1e-17,
            -f64::MIN_POSITIVE,
            0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1e9 + 0.25,
            -1e9 - 0.25,
        ] {
            let a = reduce_turns_to_radians(turns);
            assert!(
                (0.0..Angle::TAU).contains(&a),
                "{turns:e} turns reduced to {a}"
            );
        }
        // A whole number of turns is no angle at all, not a whole turn.
        assert_eq!(reduce_turns_to_radians(0.0), 0.0);
        assert_eq!(reduce_turns_to_radians(-3.0), 0.0);
    }

    /// The IAU 2006/2000A `X, Y, s` series coefficients, sealed. (S1)
    ///
    /// A second parse of our own generated file, not a document's vector.
    ///
    /// The SOFA golden vectors above agree to `1e-20` rad, but that agreement is carried by the
    /// first few of 4755 amplitudes; a sign deleted deep in the series moves `X` far below it.
    /// `cargo mutants` finds 36 such deletions and no test here sees one. The constant comes from
    /// `derivations/table_seals.py`, which reads the generated file with Python's float parser — a
    /// different parse of the same text than rustc's.
    #[test]
    fn the_cip_and_cio_series_are_the_ones_the_generator_wrote() {
        let mut flat: Vec<f64> = Vec::new();
        flat.extend(XYP.iter().flatten().copied());
        flat.extend(XY_MULT.iter().flatten().map(|&m| f64::from(m)));
        flat.extend(XY_OFFSET.iter().map(|&o| f64::from(o)));
        flat.extend(XY_CODE.iter().map(|&c| f64::from(c)));
        flat.extend(XY_AMP);
        flat.extend(S_POLY);
        flat.extend(S_MULT.iter().flatten().map(|&m| f64::from(m)));
        flat.extend(S_PT.iter().map(|&p| f64::from(p)));
        flat.extend(S_SIN);
        flat.extend(S_COS);
        assert_eq!(
            flat.len(),
            2 * 6 + 1309 * 14 + 1310 + 2 * 4755 + 6 + 66 * 11,
            "series shape moved"
        );
        assert_eq!(
            spacelab_testkit::fnv1a_f64(flat),
            0x88c8_2e37_40b7_f421,
            "IAU 2006/2000A X, Y, s coefficients moved"
        );
    }

    /// The span's two ends are `t = −10` and `t = +10` Julian centuries of TT, exactly: the
    /// `t range of ±10` Capitaine, Wallace & Chapront (2003, §6.1.2) fitted on. (G3)
    #[test]
    #[allow(clippy::float_cmp)] // 365 250 days over 36 525 is exactly ten, and being it is the point
    fn the_span_is_ten_julian_centuries_either_side_of_j2000() {
        let at = |ns| {
            Epoch::<Tt>::from_ns_since_j2000(ns)
                .unwrap()
                .julian_centuries()
        };
        assert_eq!(at(SERIES_FIRST_NS), -10.0);
        assert_eq!(at(SERIES_LAST_NS), 10.0);
    }

    /// Both series answer on the first and last nanosecond of the span and refuse the one outside
    /// it, at both ends (rule 23). A series read one nanosecond past J3000.0 would be a plausible
    /// number, which is why only the refusal can show it was not read.
    #[test]
    fn both_series_refuse_the_nanosecond_outside_the_span() {
        for (ns, inside) in [
            (SERIES_FIRST_NS - 1, false),
            (SERIES_FIRST_NS, true),
            (SERIES_LAST_NS, true),
            (SERIES_LAST_NS + 1, false),
        ] {
            let tt = Epoch::<Tt>::from_ns_since_j2000(ns).unwrap();
            assert_eq!(cip_xy(tt).is_some(), inside, "cip_xy at {ns}");
            assert_eq!(
                cio_locator_s(tt, 0.0, 0.0).is_some(),
                inside,
                "cio_locator_s at {ns}"
            );
        }
    }

    proptest! {
        /// Any epoch of the whole range an `Epoch` holds, any epoch within four days of either end
        /// of the span, and any `f64` day count, finite or not: nothing panics, each series answers
        /// exactly inside the span, and an answer is finite, with `X² + Y² < 1` as a pole's
        /// coordinates must have (S2, rule 23).
        #[test]
        fn any_epoch_is_answered_inside_the_span_and_refused_outside(
            ns in prop_oneof![
                Epoch::<Tt>::MIN.ns_since_j2000()..=Epoch::<Tt>::MAX.ns_since_j2000(),
                (SERIES_FIRST_NS - 4 * NS_PER_DAY)..(SERIES_FIRST_NS + 4 * NS_PER_DAY),
                (SERIES_LAST_NS - 4 * NS_PER_DAY)..(SERIES_LAST_NS + 4 * NS_PER_DAY),
            ],
            days in any::<f64>(),
        ) {
            let from_days = Epoch::<Tt>::from_days_since_j2000(days);
            for tt in [Epoch::<Tt>::from_ns_since_j2000(ns), from_days].into_iter().flatten() {
                let inside = (SERIES_FIRST_NS..=SERIES_LAST_NS).contains(&tt.ns_since_j2000());
                let xy = cip_xy(tt);
                prop_assert_eq!(xy.is_some(), inside);
                if let Some((x, y)) = xy {
                    prop_assert!(x.is_finite() && y.is_finite() && x * x + y * y < 1.0, "{} {}", x, y);
                    let s = cio_locator_s(tt, x, y);
                    prop_assert!(s.is_some_and(f64::is_finite), "{:?}", s);
                } else {
                    prop_assert_eq!(cio_locator_s(tt, 0.0, 0.0), None);
                }
            }
        }
    }
}
