//! The Gregorian calendar, and UTC as a calendar rather than a scale.
//!
//! # Why UTC is not an [`Epoch`](crate::Epoch)
//!
//! Every other time scale we use is uniform: TAI, TT, TDB and UT1 tick without
//! interruption, so an integer count of nanoseconds from a fixed instant names
//! each of their moments exactly once.
//!
//! UTC does not. A day carrying a leap second holds 86401 seconds, and the label
//! `23:59:60` exists. A linear nanosecond counter cannot express it, and a linear
//! counter that ignores it silently mislabels the second either side. Giving UTC
//! an `Epoch<Utc>` would be applying a uniform representation to a non-uniform
//! scale — a lie the type system would then enforce.
//!
//! So UTC is a *calendar*, not a scale. It is [`UtcDateTime`], it is converted to
//! and from [`Epoch<Tai>`](crate::Epoch) with a leap-second table, and that
//! conversion is fallible: the table starts in 1972, and a `23:59:60` label needs
//! a day that had a leap second.

use core::fmt;

use crate::time::NS_PER_DAY;

/// Days from 1970-01-01 to 2000-01-01. Thirty years and seven leap days.
const UNIX_DAYS_TO_J2000: i64 = 10_957;

/// Nanoseconds from midnight to the J2000 epoch instant, which is at 12:00.
const NS_MIDNIGHT_TO_NOON: i128 = 12 * 3_600 * 1_000_000_000;

/// Something the Gregorian calendar does not admit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CalendarError {
    /// Month outside `1..=12`.
    Month(u8),
    /// Day outside `1..=len_of_month`.
    Day {
        /// The year the day was claimed to fall in.
        year: i32,
        /// The month the day was claimed to fall in.
        month: u8,
        /// The offending day.
        day: u8,
    },
    /// Hour outside `0..=23`.
    Hour(u8),
    /// Minute outside `0..=59`.
    Minute(u8),
    /// Second outside `[0, 61)`.
    ///
    /// The upper bound is 61 rather than 60 because a UTC minute may hold a leap
    /// second. Whether *this* minute does is not a calendar question — it needs a
    /// leap-second table, and is checked at conversion.
    Second(f64),
}

impl fmt::Display for CalendarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Month(m) => write!(f, "month {m} is not in 1..=12"),
            Self::Day { year, month, day } => {
                write!(f, "day {day} does not exist in {year}-{month:02}")
            }
            Self::Hour(h) => write!(f, "hour {h} is not in 0..=23"),
            Self::Minute(m) => write!(f, "minute {m} is not in 0..=59"),
            Self::Second(s) => write!(f, "second {s} is not in [0, 61)"),
        }
    }
}

impl core::error::Error for CalendarError {}

/// Days from 1970-01-01 to the given Gregorian date, proleptic, negative before.
///
/// Howard Hinnant, *chrono-Compatible Low-Level Date Algorithms*, released to the
/// public domain. <https://howardhinnant.github.io/date_algorithms.html>
///
/// Exact for every year in `i32`, with no division by a non-constant and no table. The
/// arithmetic runs in `i64`, where no intermediate passes 8 × 10¹¹ (Kani proof
/// `days_from_civil_is_total`).
///
/// # Example
///
/// ```
/// use spacelab_core::calendar::{civil_from_days, days_from_civil};
///
/// // 1970 to 2000 is thirty years holding seven leap days, 1972 to 1996.
/// assert_eq!(days_from_civil(2000, 1, 1), 30 * 365 + 7);
/// // 2000 is divisible by 400, so it is a leap year: 29 February exists and round-trips.
/// assert_eq!(civil_from_days(days_from_civil(2000, 2, 29)), Some((2000, 2, 29)));
/// // 1900 is divisible by 100 but not by 400: 1 March follows 28 February directly.
/// assert_eq!(days_from_civil(1900, 3, 1) - days_from_civil(1900, 2, 28), 1);
/// ```
#[must_use]
pub const fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let y = year as i64 - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// The first and the last day of the calendar: 1 January of year `i32::MIN` and 31 December of
/// year `i32::MAX`.
const FIRST_DAY: i64 = days_from_civil(i32::MIN, 1, 1);
const LAST_DAY: i64 = days_from_civil(i32::MAX, 12, 31);

/// The first and the last nanosecond the calendar labels, counted from the J2000 instant: 00:00 of
/// its first day and the nanosecond before 24:00 of its last. They bound every [`Epoch`]'s range
/// (`derivations/epoch_range.mac`).
///
/// [`Epoch`]: crate::Epoch
#[allow(clippy::cast_lossless)] // `i128::from` is not `const`
pub(crate) const FIRST_NS: i128 =
    (FIRST_DAY as i128 - UNIX_DAYS_TO_J2000 as i128) * NS_PER_DAY - NS_MIDNIGHT_TO_NOON;
#[allow(clippy::cast_lossless)]
pub(crate) const LAST_NS: i128 =
    (LAST_DAY as i128 + 1 - UNIX_DAYS_TO_J2000 as i128) * NS_PER_DAY - NS_MIDNIGHT_TO_NOON - 1;

/// Inverse of [`days_from_civil`].
///
/// `None` before 1 January of year `i32::MIN` or after 31 December of year `i32::MAX`, where
/// the year would not fit an `i32`. Inside that range no intermediate passes 8 × 10¹¹ (Kani
/// proof `civil_from_days_is_total`).
#[must_use]
// `m` lies in 1..=12 and `d` in 1..=31 by construction of the algorithm, and `year` lies in
// `i32` by the range check. The casts cannot lose anything: both functions are periodic over
// 146 097 days with no overflow, so the round-trip test over a full 400-year cycle covers
// every day, and the tests at both ends pin the range.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
pub const fn civil_from_days(days: i64) -> Option<(i32, u8, u8)> {
    if days < FIRST_DAY || days > LAST_DAY {
        return None;
    }
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    Some((year as i32, m as u8, d as u8))
}

/// Whether a proleptic Gregorian year is a leap year.
#[must_use]
pub const fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// Number of days in a Gregorian month.
#[must_use]
pub const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// An instant labelled on the UTC calendar.
///
/// `second` may reach 60 during a leap second. Whether it legitimately does is
/// decided by a leap-second table, not by this type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UtcDateTime {
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: f64,
}

impl UtcDateTime {
    /// Construct, validating against the calendar.
    ///
    /// # Errors
    ///
    /// [`CalendarError`] if any field is outside the range the calendar admits.
    #[cfg_attr(kani, kani::ensures(|r: &Result<Self, CalendarError>| r.as_ref().is_err() || r.as_ref().is_ok_and(|u| u.is_valid())))]
    pub fn new(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: f64,
    ) -> Result<Self, CalendarError> {
        if !(1..=12).contains(&month) {
            return Err(CalendarError::Month(month));
        }
        if day < 1 || day > days_in_month(year, month) {
            return Err(CalendarError::Day { year, month, day });
        }
        if hour > 23 {
            return Err(CalendarError::Hour(hour));
        }
        if minute > 59 {
            return Err(CalendarError::Minute(minute));
        }
        if !(0.0..61.0).contains(&second) {
            return Err(CalendarError::Second(second));
        }
        Ok(Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
        })
    }

    /// Midnight on the given date.
    ///
    /// # Errors
    ///
    /// [`CalendarError`] if the date does not exist.
    pub fn from_date(year: i32, month: u8, day: u8) -> Result<Self, CalendarError> {
        Self::new(year, month, day, 0, 0, 0.0)
    }

    /// Every field inside the range the calendar admits: what [`Self::new`] checks.
    #[cfg(kani)]
    fn is_valid(self) -> bool {
        (1..=12).contains(&self.month)
            && (1..=days_in_month(self.year, self.month)).contains(&self.day)
            && self.hour <= 23
            && self.minute <= 59
            && (0.0..61.0).contains(&self.second)
    }

    /// The calendar year.
    #[must_use]
    pub const fn year(self) -> i32 {
        self.year
    }
    /// The calendar month, `1..=12`.
    #[must_use]
    pub const fn month(self) -> u8 {
        self.month
    }
    /// The day of the month.
    #[must_use]
    pub const fn day(self) -> u8 {
        self.day
    }
    /// The hour, `0..=23`.
    #[must_use]
    pub const fn hour(self) -> u8 {
        self.hour
    }
    /// The minute, `0..=59`.
    #[must_use]
    pub const fn minute(self) -> u8 {
        self.minute
    }
    /// The second, `[0, 61)`. Reaches 60 only during a leap second.
    #[must_use]
    pub const fn second(self) -> f64 {
        self.second
    }

    /// Whether this label sits inside a leap second.
    ///
    /// Says nothing about whether such a leap second was actually inserted.
    #[must_use]
    pub fn is_leap_second_label(self) -> bool {
        self.second >= 60.0
    }

    /// Days from 1970-01-01 to this date.
    #[must_use]
    pub const fn days_from_civil(self) -> i64 {
        days_from_civil(self.year, self.month, self.day)
    }

    /// The Modified Julian Date of this UTC instant.
    ///
    /// `MJD = JD - 2400000.5`, so an MJD day begins at midnight rather than noon.
    /// Earth-orientation data is tabulated on this grid, at 0h UTC.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // the day number is far below 2^53
    pub fn modified_julian_date(self) -> f64 {
        const UNIX_DAYS_TO_MJD_EPOCH: i64 = 40_587;
        let day = self.days_from_civil() + UNIX_DAYS_TO_MJD_EPOCH;
        let fraction =
            (f64::from(self.hour) * 3600.0 + f64::from(self.minute) * 60.0 + self.second)
                / 86_400.0;
        day as f64 + fraction
    }

    /// Nanoseconds from the J2000 epoch instant, **counting every UTC day as
    /// exactly 86400 seconds**.
    ///
    /// This is not an instant on any physical time scale. It is the coordinate in
    /// which `TAI = naive + ΔAT` holds, and it is the only sane place to put a
    /// `23:59:60` label: that label yields exactly 86400 seconds into its day, so
    /// the leap second falls out of the arithmetic rather than being special-cased.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // second < 61, so the product is far below i128
    pub fn naive_ns_since_j2000(self) -> i128 {
        let days = i128::from(self.days_from_civil() - UNIX_DAYS_TO_J2000);
        let hms_ns = i128::from(self.hour) * 3_600 * 1_000_000_000
            + i128::from(self.minute) * 60 * 1_000_000_000
            + libm::round(self.second * 1e9) as i128;
        days * NS_PER_DAY + hms_ns - NS_MIDNIGHT_TO_NOON
    }

    /// Reconstruct a label from the naive coordinate of [`Self::naive_ns_since_j2000`].
    ///
    /// `extra_second` shifts a `23:59:59` label to `23:59:60`, which is how a leap
    /// second is rendered. The caller decides; this type cannot know.
    ///
    /// `None` when the instant falls outside the calendar's `i32` years, as for
    /// [`civil_from_days`] (Kani proof `from_naive_ns_since_j2000_is_total`).
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )] // `rem` is non-negative by `rem_euclid`, and each field is bounded by its unit
    pub fn from_naive_ns_since_j2000(ns: i128, extra_second: bool) -> Option<Self> {
        let ns = ns.checked_add(NS_MIDNIGHT_TO_NOON)?;
        let rem = ns.rem_euclid(NS_PER_DAY);
        let day = i64::try_from(ns.div_euclid(NS_PER_DAY) + i128::from(UNIX_DAYS_TO_J2000)).ok()?;

        let (year, month, dom) = civil_from_days(day)?;
        let hour = (rem / (3_600 * 1_000_000_000)) as u8;
        let minute = (rem / (60 * 1_000_000_000) % 60) as u8;
        let second = (rem % (60 * 1_000_000_000)) as f64 / 1e9 + f64::from(u8::from(extra_second));

        Some(Self {
            year,
            month,
            day: dom,
            hour,
            minute,
            second,
        })
    }
}

impl fmt::Display for UtcDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:09.6}Z",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // a panicking test is a failing test

    use super::*;

    #[test]
    fn epochs_are_where_we_think() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 1, 1), UNIX_DAYS_TO_J2000);
        assert_eq!(civil_from_days(0), Some((1970, 1, 1)));
        assert_eq!(civil_from_days(UNIX_DAYS_TO_J2000), Some((2000, 1, 1)));
    }

    #[test]
    fn the_calendar_agrees_with_the_derived_sample() {
        // Named dates and 40 days over the whole i32 calendar, counted by whole years and months
        // in derivations/calendar_model_sample.gp; the SMT and PARI models agree on the same rows.
        let rows = include_str!("../../../derivations/calendar_model_sample.txt");
        let mut seen = 0;
        for row in rows.lines() {
            let f: Vec<i64> = row.split(' ').map(|x| x.parse().unwrap()).collect();
            let (year, month, day) = (
                i32::try_from(f[1]).unwrap(),
                u8::try_from(f[2]).unwrap(),
                u8::try_from(f[3]).unwrap(),
            );
            assert_eq!(days_from_civil(year, month, day), f[0], "{row}");
            assert_eq!(civil_from_days(f[0]), Some((year, month, day)), "{row}");
            assert_eq!(is_leap_year(year), f[4] == 1, "{row}");
            seen += 1;
        }
        assert_eq!(seen, 68);
    }

    #[test]
    fn civil_round_trips_over_four_centuries() {
        // One full Gregorian cycle either side of the Unix epoch: every leap rule
        // fires, including the 100- and 400-year exceptions.
        for z in -146_097_i64..=146_097 {
            let (y, m, d) = civil_from_days(z).unwrap();
            assert_eq!(days_from_civil(y, m, d), z, "round trip failed at day {z}");
        }
    }

    #[test]
    fn civil_round_trips_through_the_proleptic_era() {
        // The cycle above spans 1570..2370, so `y` and `z` are positive throughout and the
        // negative branch of each era division -- `y - 399`, `z - 146_096`, the correction that
        // makes truncating division floor -- never runs. These days are all before year 0, which
        // is what "proleptic, negative before" in the doc comment claims to handle.
        assert_eq!(civil_from_days(-719_468), Some((0, 3, 1)));
        assert_eq!(days_from_civil(0, 3, 1), -719_468);
        assert_eq!(civil_from_days(-719_469), Some((0, 2, 29))); // year 0 is a leap year
        assert_eq!(days_from_civil(-1, 12, 31), -719_529);

        assert!(
            civil_from_days(-1_200_000).unwrap().0 < -1_300,
            "the sweep must reach negative years"
        );
        for z in -1_200_000_i64..=-700_000 {
            let (y, m, d) = civil_from_days(z).unwrap();
            assert_eq!(days_from_civil(y, m, d), z, "round trip failed at day {z}");
        }
    }

    #[test]
    fn the_calendar_runs_from_the_first_to_the_last_i32_year() {
        // In `i32`, `year - 1` overflowed for January and February of `i32::MIN`, and
        // `y - 399` for its first 399 years. Past the last day, `year as i32` wrapped.
        let first = days_from_civil(i32::MIN, 1, 1);
        let last = days_from_civil(i32::MAX, 12, 31);
        assert_eq!(civil_from_days(first), Some((i32::MIN, 1, 1)));
        assert_eq!(civil_from_days(last), Some((i32::MAX, 12, 31)));
        for outside in [first - 1, last + 1, i64::MIN, i64::MAX] {
            assert_eq!(civil_from_days(outside), None, "day {outside}");
        }
        for z in (first..first + 1_000).chain(last - 1_000..=last) {
            let (y, m, d) = civil_from_days(z).unwrap();
            assert_eq!(days_from_civil(y, m, d), z, "round trip failed at day {z}");
        }
    }

    #[test]
    fn a_naive_coordinate_outside_the_calendar_has_no_label() {
        let last = UtcDateTime::new(i32::MAX, 12, 31, 23, 59, 59.0).unwrap();
        let ns = last.naive_ns_since_j2000();
        assert_eq!(
            UtcDateTime::from_naive_ns_since_j2000(ns, false),
            Some(last)
        );
        for outside in [ns + 1_000_000_000, i128::MAX, i128::MIN] {
            assert_eq!(UtcDateTime::from_naive_ns_since_j2000(outside, false), None);
        }
    }

    #[test]
    fn the_accessors_report_the_fields_they_were_built_from() {
        let t = UtcDateTime::new(2017, 7, 23, 4, 5, 6.5).unwrap();
        assert_eq!(t.year(), 2017);
        assert_eq!(t.month(), 7);
        assert_eq!(t.day(), 23);
        assert_eq!(t.hour(), 4);
        assert_eq!(t.minute(), 5);
        assert!((t.second() - 6.5).abs() < 1e-12);
    }

    #[test]
    fn modified_julian_date_carries_hours_minutes_and_seconds() {
        // MJD 51544.0 is 2000-01-01 00:00 UTC, the anchor every EOP table is indexed on.
        let midnight = UtcDateTime::new(2000, 1, 1, 0, 0, 0.0).unwrap();
        assert!((midnight.modified_julian_date() - 51_544.0).abs() < 1e-12);

        // A time whose hour, minute and second are all distinct and non-zero: at 00:00 or 12:00
        // the three terms of the day fraction collapse and the arithmetic joining them is
        // untested. 03:25:45 is 12345 s, so the fraction is exactly 12345/86400.
        let odd = UtcDateTime::new(2000, 1, 1, 3, 25, 45.0).unwrap();
        let expected = 51_544.0 + 12_345.0 / 86_400.0;
        assert!(
            (odd.modified_julian_date() - expected).abs() < 1e-12,
            "{} != {expected}",
            odd.modified_julian_date()
        );
    }

    #[test]
    fn the_leap_second_label_adds_its_second() {
        // A positive leap second is labelled 23:59:60, one second past the last ordinary second
        // of the day. The flag is the only thing that distinguishes them, so reconstructing the
        // same instant with and without it must differ by exactly one second in the label.
        let t = UtcDateTime::new(2016, 12, 31, 23, 59, 59.0).unwrap();
        let ns = t.naive_ns_since_j2000();
        let ordinary = UtcDateTime::from_naive_ns_since_j2000(ns, false).unwrap();
        let leap = UtcDateTime::from_naive_ns_since_j2000(ns, true).unwrap();
        assert_eq!((leap.hour(), leap.minute()), (23, 59));
        assert!((leap.second() - ordinary.second() - 1.0).abs() < 1e-9);
        assert!((leap.second() - 60.0).abs() < 1e-9, "{}", leap.second());
    }

    #[test]
    fn j2000_noon_is_the_origin() {
        let noon = UtcDateTime::new(2000, 1, 1, 12, 0, 0.0).unwrap();
        assert_eq!(noon.naive_ns_since_j2000(), 0);
    }

    #[test]
    fn naive_coordinate_round_trips() {
        let t = UtcDateTime::new(2016, 12, 31, 23, 59, 59.25).unwrap();
        let back = UtcDateTime::from_naive_ns_since_j2000(t.naive_ns_since_j2000(), false);
        assert_eq!(back, Some(t));
    }

    #[test]
    fn a_leap_second_label_is_exactly_one_day_in() {
        // 23:59:60 sits 86400 s into its day. That is the whole trick: the leap
        // second needs no special case in the arithmetic, only in the label.
        let leap = UtcDateTime::new(2016, 12, 31, 23, 59, 60.0).unwrap();
        let next = UtcDateTime::from_date(2017, 1, 1).unwrap();
        assert_eq!(leap.naive_ns_since_j2000(), next.naive_ns_since_j2000());
    }

    #[test]
    fn the_calendar_rejects_what_it_does_not_have() {
        assert!(UtcDateTime::from_date(2023, 2, 29).is_err());
        assert!(UtcDateTime::from_date(2024, 2, 29).is_ok());
        assert!(UtcDateTime::from_date(1900, 2, 29).is_err());
        assert!(UtcDateTime::from_date(2000, 2, 29).is_ok());
        assert!(UtcDateTime::new(2024, 1, 1, 24, 0, 0.0).is_err());
        assert!(UtcDateTime::new(2024, 1, 1, 0, 0, 61.0).is_err());
    }
}

// Bounded proofs, `just kani`. Each states its domain; overflow and NaN checks are Kani's own.
// `kani::any()` makes only a label `UtcDateTime::new` accepts, so a contract's proof covers every
// label a caller can hold.
#[cfg(kani)]
impl kani::Arbitrary for UtcDateTime {
    fn any() -> Self {
        let label = Self::new(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
        );
        kani::assume(label.is_ok());
        label.unwrap_or(Self {
            year: 0,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0.0,
        })
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Contract: every field of every type the constructor takes, NaN seconds included.
    #[kani::proof_for_contract(UtcDateTime::new)]
    fn utc_date_time_new_admits_only_valid_labels() {
        let _ = UtcDateTime::new(
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
            kani::any(),
        );
    }

    /// Every `i32` year, month `1..=12` and day `1..=31`.
    #[kani::proof]
    fn days_from_civil_is_total() {
        let month: u8 = kani::any();
        let day: u8 = kani::any();
        kani::assume((1..=12).contains(&month) && (1..=31).contains(&day));
        let _ = days_from_civil(kani::any(), month, day);
    }

    /// Every `i64`. The month and day ranges are not asserted here: CBMC did not settle them in
    /// 25 minutes, and they depend only on the day of the 400-year era, so
    /// `civil_round_trips_over_four_centuries` checks all 146 097 of them.
    #[kani::proof]
    fn civil_from_days_is_total() {
        let _ = civil_from_days(kani::any());
    }

    /// Every `i128` and both flags.
    #[kani::proof]
    fn from_naive_ns_since_j2000_is_total() {
        let _ = UtcDateTime::from_naive_ns_since_j2000(kani::any(), kani::any());
    }
}
