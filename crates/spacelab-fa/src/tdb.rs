//! Barycentric Dynamical Time: the scale a solar-system ephemeris is a function of.
//!
//! TT runs on the geoid; TDB runs at the solar-system barycentre. General relativity
//! puts a periodic difference between them, dominated by the annual term of the
//! Earth's eccentric orbit and reaching \u{b1}1.7 ms. The Earth's own gravity field and
//! its motion about the barycentre are what generate it, so TDB\u{2212}TT is not a
//! definitional offset like `TT = TAI + 32.184 s` but a computed one, and the
//! function that computes it is a 787-term periodic series.
//!
//! It is small, and it is not negligible: 1.7 ms of a planetary ephemeris argument
//! is metres of planetary position, and any propagator that reads a JPL ephemeris is
//! reading it at a TDB argument whether or not it says so.
//!
//! # Provenance
//!
//! The series is Fairhead & Bretagnon (1990, A&A 229, 240) with the fundamental
//! arguments of Simon et al. (1994, A&A 282, 663), adopted for IAU 2006 resolution
//! B3 and described in IERS Conventions 2010 (TN36) section 10.1. The coefficients
//! (`crate::tdb_tables`) are machine-extracted from SOFA's `dtdb.c` by
//! `derivations/tdb_tables.py`, which checks the extraction against the SOFA `t_dtdb`
//! self-test vector to `< 1e-15` s; no document in the repository prints them.
//! `derivations/tdb_series.mac` sums the series in 40-digit arithmetic and writes the
//! values the tests hold [`tdb_minus_tt`] to: it decides the evaluation, not the
//! transcription. `pyerfa` is a comparator.
//!
//! # What is not here
//!
//! The full model carries ten diurnal terms that depend on where the observer
//! stands: a clock on the rotating Earth sees a slightly different TDB from one at
//! the geocentre. At the equator they reach 2.14 µs. Everything in this workspace
//! that wants TDB wants it as the argument of an ephemeris — a geocentric or
//! barycentric quantity, for which those terms are zero by construction — so they
//! are not implemented rather than implemented and silently passed zeros.
//!
//! # Domain
//!
//! The series is read only at TT from 1600-01-01T00:00 to 2201-01-01T00:00, the years 1600 to
//! 2200; outside them every function here refuses (`None`, or [`LeapError::OutsideTdbSeries`]).
//! Those are the years over which IERS Conventions 2010 (TN36) §10.1 states the model's accuracy:
//! Irwin (2003) found the Fairhead–Bretagnon model within 15 ns of the numerical time ephemeris
//! TE405 "over the years 1600 to 2200", the span TE405 itself covers. SOFA's `dtdb.c` (note 7)
//! states ±3 ns against DE405 over 1950–2050 for this form of the series. Past those years nothing
//! bounds it: the `t¹…t⁴` blocks grow without limit, and the series has no physical content there.

use libm::sin;
use spacelab_core::UtcDateTime;
use spacelab_core::time::{Epoch, NS_PER_DAY, Tdb, Tt};

use crate::leap_seconds::{LeapError, utc_to_tt};
use crate::tdb_tables::{FAIRHEAD, GROUP_END, JPL_MASS, JPL_MASS_T2};

/// Days in a Julian millennium. The series argument is millennia, not centuries.
const DAYS_PER_JULIAN_MILLENNIUM: f64 = 365_250.0;

/// Nanoseconds in one second, as the `f64` the series result is scaled by.
const NS_PER_SECOND: f64 = 1e9;

/// The first TT instant the series is read at, 1600-01-01T00:00:00 TT: 146 097 days (400 Gregorian
/// years) and a half before J2000.
const SERIES_FIRST_NS: i128 = -146_097 * NS_PER_DAY - NS_PER_DAY / 2;

/// One past the last TT instant the series is read at, 2201-01-01T00:00:00 TT: 73 413 days (201
/// Gregorian years, 49 of them leap) and a half after J2000.
const SERIES_END_NS: i128 = 73_413 * NS_PER_DAY + NS_PER_DAY / 2;

/// Whether `tt` falls in the years the series is stated for, 1600 to 2200 (see the module's
/// *Domain*).
fn in_series_span(tt: Epoch<Tt>) -> bool {
    (SERIES_FIRST_NS..SERIES_END_NS).contains(&tt.ns_since_j2000())
}

/// `TDB − TT` in seconds, at the geocentre.
///
/// Peaks near \u{b1}1.7 ms, dominated by the annual term. Evaluating the series at TT
/// rather than TDB is what every implementation of this model does and what the model
/// is defined for: the two arguments differ by at most 1.7 ms, and the series changes
/// by `< 1e-13` s over that interval.
///
/// `None` outside the years 1600 to 2200 TT, where the series is not stated (the module's
/// *Domain*).
///
/// # Example
///
/// ```
/// use spacelab_core::{Epoch, Tt, time::NS_PER_DAY};
/// use spacelab_fa::{tdb_minus_tt, tt_to_tdb};
///
/// let tt = Epoch::<Tt>::from_ns_since_j2000(4_383 * NS_PER_DAY / 2).unwrap(); // TT JD 2400000.5 + 53736.0
/// let offset = tdb_minus_tt(tt).unwrap();
/// // The series summed there in 40-digit arithmetic (derivations/tdb_series.mac):
/// assert!((offset - -5.541_284_160_984_534e-5).abs() < 1e-15);
/// // `tt_to_tdb` moves the epoch by exactly that offset, rounded to the nanosecond it stores.
/// let moved = tt_to_tdb(tt).unwrap().ns_since_j2000() - tt.ns_since_j2000();
/// assert_eq!(moved, (offset * 1e9).round() as i128);
/// // Before 1600 the series is not stated, and it is not read.
/// assert_eq!(tdb_minus_tt(Epoch::<Tt>::from_days_since_j2000(-146_098.0).unwrap()), None);
/// ```
#[must_use]
pub fn tdb_minus_tt(tt: Epoch<Tt>) -> Option<f64> {
    in_series_span(tt).then(|| series(tt))
}

/// The series summed at `tt`, inside its span.
fn series(tt: Epoch<Tt>) -> f64 {
    let (day, frac) = tt.day_and_fraction();
    #[allow(clippy::cast_precision_loss)] // |day| < 146 098 inside the span
    let t = ((day as f64) + frac) / DAYS_PER_JULIAN_MILLENNIUM;

    // Horner over the five power-of-t groups, summed within each group first: the
    // amplitudes are sorted descending, so accumulating from the small end keeps the
    // partial sums from swallowing the tail.
    let mut group = [0.0_f64; 5];
    let mut lo = 0;
    for (acc, &hi) in group.iter_mut().zip(&GROUP_END) {
        for term in FAIRHEAD[lo..hi].iter().rev() {
            *acc += term[0] * sin(term[1] * t + term[2]);
        }
        lo = hi;
    }
    let mut w = 0.0;
    for &g in group.iter().rev() {
        w = w * t + g;
    }

    // The series was fitted with the IAU planetary masses; this carries it onto the
    // JPL ones the ephemerides are actually built with.
    let mut adjustment = 0.0;
    for term in &JPL_MASS {
        adjustment += term[0] * sin(term[1] * t + term[2]);
    }
    w + adjustment + JPL_MASS_T2 * t * t
}

/// `TT → TDB`.
///
/// `None` outside the years 1600 to 2200 TT, where [`tdb_minus_tt`] is not stated. Inside them
/// the offset is below 2 ms, so the moved epoch is always one an [`Epoch`] holds.
#[must_use]
pub fn tt_to_tdb(tt: Epoch<Tt>) -> Option<Epoch<Tdb>> {
    Epoch::from_ns_since_j2000(tt.ns_since_j2000() + offset_ns(tdb_minus_tt(tt)?))
}

/// `TDB → TT`.
///
/// The series takes TDB where [`tt_to_tdb`] gives it TT. That is not an approximation
/// resolved by iterating: the model is a function of the barycentric argument to
/// within its own resolution, and the round trip through both directions is exact to
/// the nanosecond an [`Epoch`] stores.
///
/// `None` where the TDB epoch, read as the series' argument, falls outside the years 1600 to 2200,
/// as for [`tt_to_tdb`]. The span is checked on that argument, so within 2 ms of either end a TDB
/// epoch [`tt_to_tdb`] produced can lie just past it and be refused here.
#[must_use]
pub fn tdb_to_tt(tdb: Epoch<Tdb>) -> Option<Epoch<Tt>> {
    let at_tdb = Epoch::<Tt>::from_ns_since_j2000(tdb.ns_since_j2000())?;
    Epoch::from_ns_since_j2000(tdb.ns_since_j2000() - offset_ns(tdb_minus_tt(at_tdb)?))
}

/// The UTC calendar to TDB: [`utc_to_tt`], then [`tt_to_tdb`].
///
/// # Errors
///
/// As [`crate::utc_to_tai`], and [`LeapError::OutsideTdbSeries`] for a label whose TT falls past
/// 2200, where [`tt_to_tdb`] answers `None` (the label's own refusal before 1972 comes first).
pub fn utc_to_tdb(utc: UtcDateTime) -> Result<Epoch<Tdb>, LeapError> {
    tt_to_tdb(utc_to_tt(utc)?).ok_or(LeapError::OutsideTdbSeries)
}

/// Seconds to the exact nanosecond count an [`Epoch`] is built from.
///
/// Inside the series' span `|seconds| < 2e-3`, so the product is below 2e6 and the cast exact.
#[allow(clippy::cast_possible_truncation)]
fn offset_ns(seconds: f64) -> i128 {
    libm::round(seconds * NS_PER_SECOND) as i128
}

#[cfg(test)]
mod tests {
    // Exact values to 25 digits as the derivation prints them.
    #![allow(clippy::excessive_precision, clippy::unreadable_literal)]
    #![allow(clippy::unwrap_used)] // a panicking test is a failing test

    use super::*;
    use proptest::prelude::*;
    use spacelab_core::calendar::days_from_civil;

    /// TT days since J2000: the SOFA self-test epoch (TT JD 2400000.5 + 53736.0), two centuries,
    /// one and a half either side of J2000, and a three-quarter-day fraction.
    const TDB_DAYS: [f64; 8] = [
        2191.5, -73_050.0, -36_525.0, -18_262.5, 1234.75, 18_262.5, 36_525.0, 73_050.0,
    ];

    /// `TDB − TT` at [`TDB_DAYS`]: the series summed in 40-digit arithmetic at the `t` this module
    /// divides each day count to, to 25 digits (`derivations/tdb_series.mac` reads this table back).
    const TDB_EXACT: [f64; 8] = [
        -5.541284160984533953499400e-5,
        -1.292788238000218095574254e-5,
        -3.332174010175927790157063e-5,
        -7.069829559474016350723833e-5,
        1.148843571247779995129053e-3,
        -8.018829477932007950283626e-5,
        -7.561525671871068648326857e-5,
        -1.588113502821555415920919e-4,
    ];

    /// The worst miss measured is 2.673e-16 s, two centuries out: there the annual term's argument
    /// is 1263 rad, whose half-ulp of 1.1e-13 rad times the term's 1.66 ms is 1.9e-16 s. The bound
    /// is 3.7 times that.
    const TDB_BOUND: f64 = 1.0e-15;

    /// `TDB − TT` is its series summed exactly. (G3)
    ///
    /// The series' blocks multiply `t⁰ … t⁴`, `t` in millennia: a tenth of a millennium near J2000
    /// cannot see the `t⁴` block, two centuries out it carries its own weight.
    #[test]
    fn the_offset_is_its_series_summed_exactly() {
        let mut worst = (0.0_f64, 0.0_f64);
        for (days, want) in TDB_DAYS.into_iter().zip(TDB_EXACT) {
            let miss = (tdb_minus_tt(Epoch::<Tt>::from_days_since_j2000(days).unwrap()).unwrap()
                - want)
                .abs();
            if miss > worst.0 || miss.is_nan() {
                worst = (miss, days);
            }
        }
        assert!(worst.0 < TDB_BOUND, "{:.3e} s at day {}", worst.0, worst.1);
    }

    /// The annual term is the whole story, and it has to have the right size.
    #[test]
    fn the_offset_peaks_near_one_point_seven_milliseconds() {
        let mut worst = 0.0_f64;
        for d in 0..366 {
            let tt = Epoch::<Tt>::from_days_since_j2000(f64::from(d)).unwrap();
            worst = worst.max(tdb_minus_tt(tt).unwrap().abs());
        }
        assert!(
            (1.6e-3..1.8e-3).contains(&worst),
            "peak |TDB-TT| over a year is {worst:.4e} s, not the expected ~1.7 ms"
        );
    }

    /// The refusal at both ends of the range an `Epoch` holds (S2), two million millennia outside
    /// the series' span.
    #[test]
    fn the_conversion_refuses_to_leave_the_range() {
        assert_eq!(tt_to_tdb(Epoch::<Tt>::MIN), None);
        assert_eq!(tt_to_tdb(Epoch::<Tt>::MAX), None);
        let inside = tt_to_tdb(Epoch::<Tt>::from_ns_since_j2000_i64(0)).unwrap();
        assert_eq!(tdb_to_tt(inside), Some(Epoch::<Tt>::J2000));
    }

    #[test]
    fn tt_and_tdb_round_trip_to_the_nanosecond() {
        for d in [-36_525.0, -1_000.5, 0.0, 1_234.75, 18_262.25, 36_525.0] {
            let tt = Epoch::<Tt>::from_days_since_j2000(d).unwrap();
            let back = tdb_to_tt(tt_to_tdb(tt).unwrap()).unwrap();
            assert_eq!(back, tt, "round trip drifted at day {d}");
        }
    }

    /// The scales are distinct types, so the only way to compare them is through a
    /// conversion — which is the property that makes the tag worth carrying.
    #[test]
    fn the_conversion_actually_moves_the_epoch() {
        let tt = Epoch::<Tt>::from_days_since_j2000(100.0).unwrap();
        let tdb = tt_to_tdb(tt).unwrap();
        let moved = tdb.ns_since_j2000() - tt.ns_since_j2000();
        assert!(moved != 0, "TDB and TT cannot be the same instant here");
        assert!(
            moved.unsigned_abs() < 2_000_000,
            "{moved} ns is not a TDB offset"
        );
    }

    /// The epoch moves by the offset the series computed, in the unit the epoch is stored in.
    ///
    /// Neither the round trip nor the bounds above pin this: a conversion that always
    /// displaced the epoch by a single nanosecond would round-trip exactly, would move the
    /// epoch, and would be well under two milliseconds. What it would not be is `TDB − TT`.
    /// The two public functions report the same quantity in different units, and the whole
    /// content of the assertion is that they agree.
    #[test]
    fn the_epoch_moves_by_the_offset_the_series_computed() {
        let mut worst_ns = 0_i128;
        for d in [-36_525.0, -1_000.5, 0.0, 45.25, 91.75, 1_234.75, 36_525.0] {
            let tt = Epoch::<Tt>::from_days_since_j2000(d).unwrap();
            let moved = tt_to_tdb(tt).unwrap().ns_since_j2000() - tt.ns_since_j2000();
            #[allow(clippy::cast_precision_loss)] // |moved| < 2e6, exact in f64
            let seconds = (moved as f64) * 1e-9;
            let want = tdb_minus_tt(tt).unwrap();
            assert!(
                (seconds - want).abs() < 0.5e-9,
                "day {d}: epoch moved {seconds:.12} s, series says {want:.12} s"
            );
            worst_ns = worst_ns.max(moved.abs());
        }
        // And the size is milliseconds of general relativity, not the nanosecond an
        // always-one-nanosecond conversion would give.
        assert!(worst_ns > 1_000_000, "worst displacement was {worst_ns} ns");
    }

    /// From UTC the series is read at the TT the leap-second table gives, and a label the table
    /// refuses is refused here too rather than read at some other TT.
    #[test]
    fn utc_to_tdb_reads_the_series_at_the_tt_of_the_label() {
        let label = UtcDateTime::new(2016, 12, 31, 23, 59, 60.0).unwrap();
        let tt = utc_to_tt(label).unwrap();
        assert_eq!(utc_to_tdb(label), Ok(tt_to_tdb(tt).unwrap()));
        let spurious = UtcDateTime::new(2018, 12, 31, 23, 59, 60.0).unwrap();
        assert_eq!(utc_to_tdb(spurious), Err(LeapError::SpuriousLeapSecond));
    }

    /// The span's two ends are the calendar dates the module names, to the nanosecond (G3): the
    /// proleptic Gregorian day count from 2000-01-01, less the half day from midnight to J2000's
    /// noon.
    #[test]
    fn the_span_is_the_years_1600_to_2200_on_the_calendar() {
        let midnight = |year| {
            i128::from(days_from_civil(year, 1, 1) - days_from_civil(2000, 1, 1)) * NS_PER_DAY
                - NS_PER_DAY / 2
        };
        assert_eq!(SERIES_FIRST_NS, midnight(1600));
        assert_eq!(SERIES_END_NS, midnight(2201));
    }

    /// Each function answers on the first and last nanosecond of the span and refuses the one
    /// outside it, at both ends (rule 23). A series read one nanosecond past 2200 would be a
    /// plausible number, which is why only the refusal can show it was not read.
    #[test]
    fn every_function_refuses_the_nanosecond_outside_the_span() {
        let tt = |ns| Epoch::<Tt>::from_ns_since_j2000(ns).unwrap();
        let tdb = |ns| Epoch::<Tdb>::from_ns_since_j2000(ns).unwrap();
        for (ns, inside) in [
            (SERIES_FIRST_NS - 1, false),
            (SERIES_FIRST_NS, true),
            (SERIES_END_NS - 1, true),
            (SERIES_END_NS, false),
        ] {
            assert_eq!(
                tdb_minus_tt(tt(ns)).is_some(),
                inside,
                "tdb_minus_tt at {ns}"
            );
            assert_eq!(tt_to_tdb(tt(ns)).is_some(), inside, "tt_to_tdb at {ns}");
            assert_eq!(tdb_to_tt(tdb(ns)).is_some(), inside, "tdb_to_tt at {ns}");
        }
    }

    /// From UTC the refusal is typed: a label whose TT is past 2200 is
    /// [`LeapError::OutsideTdbSeries`], while its TT is still answered. 2200-12-31T23:58:50 UTC is
    /// 23:59:59.184 TT (`TT − UTC` = 69.184 s from 2017 on), the last whole second inside.
    #[test]
    fn utc_to_tdb_refuses_a_label_past_2200_by_name() {
        let inside = UtcDateTime::new(2200, 12, 31, 23, 58, 50.0).unwrap();
        let outside = UtcDateTime::new(2200, 12, 31, 23, 58, 51.0).unwrap();
        assert_eq!(
            utc_to_tt(inside).unwrap().ns_since_j2000(),
            SERIES_END_NS - 816_000_000
        );
        assert!(utc_to_tdb(inside).is_ok());
        assert!(utc_to_tt(outside).is_ok());
        assert_eq!(utc_to_tdb(outside), Err(LeapError::OutsideTdbSeries));
    }

    proptest! {
        /// Any epoch, on the whole range an `Epoch` holds and as any `f64` day count, finite or
        /// not: nothing panics, each function answers exactly inside the span, and an answer is a
        /// finite offset below 2 ms (S2, rule 23).
        #[test]
        fn any_epoch_is_answered_inside_the_span_and_refused_outside(
            ns in prop_oneof![
                any::<i128>(),
                (SERIES_FIRST_NS - 4 * NS_PER_DAY)..(SERIES_END_NS + 4 * NS_PER_DAY),
            ],
            days in any::<f64>(),
        ) {
            let from_days = Epoch::<Tt>::from_days_since_j2000(days);
            for tt in [Epoch::<Tt>::from_ns_since_j2000(ns), from_days].into_iter().flatten() {
                let inside = (SERIES_FIRST_NS..SERIES_END_NS).contains(&tt.ns_since_j2000());
                let offset = tdb_minus_tt(tt);
                prop_assert_eq!(offset.is_some(), inside);
                if let Some(seconds) = offset {
                    prop_assert!(seconds.is_finite() && seconds.abs() < 2e-3, "{}", seconds);
                }
                prop_assert_eq!(tt_to_tdb(tt).is_some(), inside);
                let as_tdb = Epoch::<Tdb>::from_ns_since_j2000(tt.ns_since_j2000()).unwrap();
                prop_assert_eq!(tdb_to_tt(as_tdb).is_some(), inside);
            }
        }

        /// Any label the calendar accepts, any year, any second: `utc_to_tdb` never panics, and it
        /// refuses for the series exactly where `utc_to_tt` answers past 2200 (S2, rule 23).
        #[test]
        fn any_label_is_converted_or_refused_by_name(
            year in prop_oneof![any::<i32>(), 1960..2300_i32],
            month in 1..=12_u8,
            day in 1..=31_u8,
            hour in 0..24_u8,
            minute in 0..60_u8,
            second in prop_oneof![any::<f64>(), 0.0..61.0_f64],
        ) {
            if let Ok(label) = UtcDateTime::new(year, month, day, hour, minute, second) {
                match (utc_to_tt(label), utc_to_tdb(label)) {
                    (Ok(tt), got) => {
                        let inside = tt.ns_since_j2000() < SERIES_END_NS;
                        prop_assert_eq!(got.is_ok(), inside);
                        if !inside {
                            prop_assert_eq!(got, Err(LeapError::OutsideTdbSeries));
                        }
                    }
                    (Err(e), got) => prop_assert_eq!(got, Err(e)),
                }
            }
        }
    }
}
