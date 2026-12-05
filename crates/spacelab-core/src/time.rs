//! Epochs, tagged with their time scale.
//!
//! An epoch is an exact integer count of nanoseconds from the J2000 epoch instant
//! *on its own scale*, i.e. from Julian Date 2451545.0 measured on that scale.
//!
//! Fixed point, not a floating Julian Date. Near JD 2460000 the representable
//! `f64` values sit 40.2 µs apart — `2^-31` days — so no rounding does better
//! than half of that, which is why SOFA threads a two-part `(d1, d2)` split
//! through every one of its routines. An `i128` of nanoseconds resolves exactly,
//! spans far more than the age of the universe, and lets the API never mention
//! the problem.
//!
//! # The range
//!
//! An epoch holds a stated range from construction, [`Epoch::MIN`]`..=`[`Epoch::MAX`]
//! (`derivations/epoch_range.mac`, D-57). On TT, TDB and UT1 it is every nanosecond of the
//! calendar's `i32` years on the scale itself, 00:00 of 1 January of year `i32::MIN` to the last
//! nanosecond of 31 December of year `i32::MAX`, so each epoch has a calendar label. TAI holds the
//! same instants as TT, 32.184 s lower, so [`tai_to_tt`] and [`tt_to_tai`] map one range onto the
//! other and are total. The constructors refuse anything outside; the range sits 2.5 × 10¹² times
//! inside `i128`, and every day number in it converts to `f64` exactly.

use core::marker::PhantomData;

use crate::calendar::{FIRST_NS, LAST_NS};

/// Nanoseconds in one day. Exact.
pub const NS_PER_DAY: i128 = 86_400 * 1_000_000_000;

/// Nanoseconds in one day, as `f64`.
///
/// `8.64e13 < 2⁵³`, so this is exactly representable and every `i128` nanosecond
/// offset within a day converts to `f64` without loss.
pub const NS_PER_DAY_F64: f64 = 86_400e9;

/// Days in a Julian century. Exact, by definition.
pub const DAYS_PER_JULIAN_CENTURY: f64 = 36_525.0;

/// Seconds in one day. Exact.
pub const SECONDS_PER_DAY: f64 = 86_400.0;

/// A **uniform** scale on which time is measured.
///
/// Every scale here ticks without interruption, so an integer count of
/// nanoseconds from a fixed instant names each of its moments exactly once.
///
/// UTC is deliberately absent. It is not uniform — a day with a leap second holds
/// 86401 of them — and so it is a calendar, [`UtcDateTime`](crate::UtcDateTime),
/// not an [`Epoch`].
///
/// Sealed: adding a scale means adding its conversions, and the exact ones live here.
/// A conversion that needs a measured table or a fitted series does not — `UTC ↔ TAI`
/// needs the leap-second table and `TT ↔ TDB` a 787-term series, so both live in
/// `spacelab-fa`, where their provenance can be stated and tested against an oracle.
pub trait TimeScale: sealed::Sealed + Copy + core::fmt::Debug + 'static {
    /// Short name, for diagnostics.
    const NAME: &'static str;
}

mod sealed {
    pub trait Sealed {
        /// How far this scale's range sits below TT's, in nanoseconds.
        const BELOW_TT_NS: i128;
    }
}

macro_rules! time_scale {
    ($(#[$m:meta])* $name:ident, $s:literal, $below:expr) => {
        $(#[$m])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        pub struct $name;
        impl sealed::Sealed for $name {
            const BELOW_TT_NS: i128 = $below;
        }
        impl TimeScale for $name {
            const NAME: &'static str = $s;
        }
    };
}

time_scale!(
    /// International Atomic Time.
    Tai,
    "TAI",
    TT_MINUS_TAI_NS
);
time_scale!(
    /// Terrestrial Time. `TT = TAI + 32.184 s`, exactly.
    Tt,
    "TT",
    0
);
time_scale!(
    /// Universal Time, tied to the rotation of the Earth. Obtaining it requires
    /// Earth-orientation data; it is not a function of any other scale alone.
    Ut1,
    "UT1",
    0
);
time_scale!(
    /// Barycentric Dynamical Time, the argument of a solar-system ephemeris.
    ///
    /// Differs from TT by a relativistic periodic term reaching ±1.7 ms, so the
    /// conversion is a fitted series rather than an offset: `spacelab_fa::tt_to_tdb`.
    Tdb,
    "TDB",
    0
);

/// An instant, on a known time scale, inside the range [`Epoch::MIN`]`..=`[`Epoch::MAX`].
///
/// The scale is a type parameter, erased at monomorphization. Passing an
/// `Epoch<Utc>` where an `Epoch<Ut1>` is expected does not compile — and the gap
/// between them reaches 0.9 seconds of Earth rotation, which is 400 metres at the
/// equator, while leap seconds hold it there. From 2027-05-20 none do.
///
/// # Example
///
/// ```
/// use spacelab_core::time::NS_PER_DAY;
/// use spacelab_core::{Epoch, Tt};
///
/// // A Julian century is 36 525 days by definition, so this is exactly one century.
/// let century = Epoch::<Tt>::from_ns_since_j2000(36_525 * NS_PER_DAY).unwrap();
/// assert_eq!(century.julian_centuries(), 1.0);
///
/// // The day split is Euclidean: six hours before J2000 is day −1, three quarters through it.
/// let before = Epoch::<Tt>::from_ns_since_j2000(-NS_PER_DAY / 4).unwrap();
/// assert_eq!(before.day_and_fraction(), (-1, 0.75));
///
/// // The range ends where the calendar's `i32` years end; past it there is no epoch.
/// let last = Epoch::<Tt>::MAX.ns_since_j2000();
/// assert_eq!(Epoch::<Tt>::from_ns_since_j2000(last + 1), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Epoch<S: TimeScale> {
    ns_since_j2000: i128,
    // `fn(S) -> S` keeps the parameter invariant and keeps `Epoch` unconditionally
    // `Send + Sync` regardless of the tag type.
    _scale: PhantomData<fn(S) -> S>,
}

impl<S: TimeScale> Epoch<S> {
    /// The J2000 epoch on this scale: Julian Date 2451545.0.
    pub const J2000: Self = Self::inside(0);

    /// The first epoch of the range: 00:00 of 1 January of year `i32::MIN` on TT, TDB and UT1, and
    /// the same instant on TAI, whose count is 32.184 s lower (module documentation).
    pub const MIN: Self = Self::inside(FIRST_NS - S::BELOW_TT_NS);

    /// The last epoch of the range: the last nanosecond of 31 December of year `i32::MAX` on TT,
    /// TDB and UT1, and the same instant on TAI.
    pub const MAX: Self = Self::inside(LAST_NS - S::BELOW_TT_NS);

    /// The one place an `Epoch` is assembled; every caller has shown `ns` is in the range.
    const fn inside(ns: i128) -> Self {
        Self {
            ns_since_j2000: ns,
            _scale: PhantomData,
        }
    }

    /// The invariant, for the contracts and proofs of `just kani`.
    #[cfg(kani)]
    const fn is_in_range(self) -> bool {
        Self::MIN.ns_since_j2000 <= self.ns_since_j2000
            && self.ns_since_j2000 <= Self::MAX.ns_since_j2000
    }

    /// Construct from an exact nanosecond count since J2000.
    ///
    /// `None` outside [`Self::MIN`]`..=`[`Self::MAX`] (Kani proof
    /// `from_ns_since_j2000_refuses_exactly_outside_the_range`).
    #[must_use]
    pub const fn from_ns_since_j2000(ns: i128) -> Option<Self> {
        if ns < Self::MIN.ns_since_j2000 || ns > Self::MAX.ns_since_j2000 {
            None
        } else {
            Some(Self::inside(ns))
        }
    }

    /// Construct from a nanosecond count since J2000 that fits an `i64`, ±292 years: inside the
    /// range on every scale (`derivations/epoch_range.mac`), hence infallible (Kani proof
    /// `from_ns_since_j2000_i64_is_total`).
    #[must_use]
    #[allow(clippy::cast_lossless)] // `i128::from` is not `const`
    pub const fn from_ns_since_j2000_i64(ns: i64) -> Self {
        Self::inside(ns as i128)
    }

    /// The exact nanosecond count since J2000.
    #[must_use]
    pub const fn ns_since_j2000(self) -> i128 {
        self.ns_since_j2000
    }

    /// This epoch moved by `seconds`, rounded to the nearest nanosecond, half away from zero.
    ///
    /// `None` if `seconds` is NaN or infinite, or if the move leaves the range (Kani proof
    /// `checked_add_seconds_keeps_the_range`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // the cast saturates, and a saturated count is refused
    #[cfg_attr(kani, kani::ensures(|r: &Option<Self>| r.is_none_or(|e| e.is_in_range())))]
    pub fn checked_add_seconds(self, seconds: f64) -> Option<Self> {
        if !seconds.is_finite() {
            return None;
        }
        let ns = libm::round(seconds * 1e9) as i128;
        Self::from_ns_since_j2000(self.ns_since_j2000.checked_add(ns)?)
    }

    /// The epoch halfway between two, rounded down to the nanosecond. Total: it lies between them.
    #[must_use]
    pub const fn midpoint(self, other: Self) -> Self {
        Self::inside((self.ns_since_j2000 + other.ns_since_j2000).div_euclid(2))
    }

    /// Construct from a floating count of days since J2000.
    ///
    /// Lossy by construction; prefer [`Self::from_ns_since_j2000`]. Provided for
    /// ingesting external data that never had more than `f64` days to give.
    ///
    /// `None` for NaN, either infinity, and a count outside [`Self::MIN`]`..=`[`Self::MAX`] (Kani
    /// proof `from_days_since_j2000_keeps_the_range`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // `whole` is integer-valued; `frac * NS_PER_DAY_F64` < 2^53
    pub fn from_days_since_j2000(days: f64) -> Option<Self> {
        // Every day of the range is below 2⁴⁰ (`derivations/epoch_range.mac`), and 2⁴⁰ days are
        // 9.5 × 10²⁵ ns, far below `i128::MAX`: the product below cannot overflow.
        #[expect(
            clippy::cast_precision_loss,
            reason = "2⁴⁰ is a power of two, exact in f64"
        )]
        const LIMIT_DAYS: f64 = (1_u64 << 40) as f64;
        if !days.is_finite() || days.abs() >= LIMIT_DAYS {
            return None;
        }
        // Split before scaling, so the integer part never enters a product.
        let whole = libm::trunc(days);
        let frac = days - whole;
        let ns = (whole as i128) * NS_PER_DAY + (frac * NS_PER_DAY_F64) as i128;
        Self::from_ns_since_j2000(ns)
    }

    /// Whole days since J2000, and the fraction of a day remaining, in `[0, 1)`.
    ///
    /// Euclidean, not truncating: one nanosecond before J2000 is day `-1` with a
    /// fraction just under one, never day `0` with a negative fraction.
    ///
    /// Splitting here rather than forming a single `days: f64` is what preserves
    /// precision — the large integer part never enters the mantissa alongside the
    /// small fractional one.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // `rem` < 2^53, so the conversion is exact
    #[cfg_attr(kani, kani::ensures(|r: &(i128, f64)| (0.0..1.0).contains(&r.1) && r.0.abs() < 1 << 40))]
    pub fn day_and_fraction(self) -> (i128, f64) {
        let day = self.ns_since_j2000.div_euclid(NS_PER_DAY);
        let rem = self.ns_since_j2000.rem_euclid(NS_PER_DAY);
        let frac = (rem as f64) / NS_PER_DAY_F64;
        (day, frac)
    }

    /// Julian centuries since J2000 on this scale.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn julian_centuries(self) -> f64 {
        let (day, frac) = self.day_and_fraction();
        ((day as f64) + frac) / DAYS_PER_JULIAN_CENTURY
    }
}

/// Offset between TAI and TT: 32.184 s, exactly, by definition.
const TT_MINUS_TAI_NS: i128 = 32_184_000_000;

/// `TT = TAI + 32.184 s`. Exact, hence infallible.
///
/// Compare the signature of a UTC-to-UT1 conversion, which must take Earth
/// orientation data and return a `Result`. Conversions that are definitionally
/// exact return a value; conversions that need measured data cannot pretend to.
/// That asymmetry is visible in the types, which is the point.
///
/// Total: TAI's range is TT's moved down by 32.184 s, so this maps one onto the other (Kani proof
/// `tai_tt_conversions_are_total_and_exact`).
#[must_use]
pub const fn tai_to_tt(t: Epoch<Tai>) -> Epoch<Tt> {
    Epoch::inside(t.ns_since_j2000() + TT_MINUS_TAI_NS)
}

/// `TAI = TT - 32.184 s`. Exact, hence infallible; total, as [`tai_to_tt`].
#[must_use]
pub const fn tt_to_tai(t: Epoch<Tt>) -> Epoch<Tai> {
    Epoch::inside(t.ns_since_j2000() - TT_MINUS_TAI_NS)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // a panicking test is a failing test
    use super::*;

    #[test]
    fn j2000_is_zero_on_every_scale() {
        assert_eq!(Epoch::<Tai>::J2000.ns_since_j2000(), 0);
        assert_eq!(Epoch::<Ut1>::J2000.ns_since_j2000(), 0);
    }

    #[test]
    fn day_and_fraction_splits_at_midday() {
        let (day, frac) = Epoch::<Ut1>::from_ns_since_j2000(NS_PER_DAY / 2)
            .unwrap()
            .day_and_fraction();
        assert_eq!(day, 0);
        assert!((frac - 0.5).abs() < 1e-15);
    }

    #[test]
    fn day_and_fraction_is_euclidean_before_j2000() {
        let (day, frac) = Epoch::<Ut1>::from_ns_since_j2000(-1)
            .unwrap()
            .day_and_fraction();
        assert_eq!(day, -1);
        assert!(frac > 0.999_999_999 && frac < 1.0);
    }

    #[test]
    fn tai_tt_round_trips_exactly() {
        let tai = Epoch::<Tai>::from_ns_since_j2000_i64(1_234_567_891_011);
        assert_eq!(tt_to_tai(tai_to_tt(tai)), tai);
    }

    /// The ends `derivations/epoch_range.mac` and `epoch_range.gp` derive (G3), the refusal one
    /// nanosecond past each (S2), and the exact conversions mapping one range onto the other.
    #[test]
    fn the_range_is_the_derived_one() {
        let tt = (
            -67_768_101_514_699_200_000_000_000,
            67_767_975_286_804_799_999_999_999,
        );
        let tai = (
            -67_768_101_514_699_232_184_000_000,
            67_767_975_286_804_767_815_999_999,
        );
        for (lo, hi, min, max) in [
            (
                tt.0,
                tt.1,
                Epoch::<Tt>::MIN.ns_since_j2000(),
                Epoch::<Tt>::MAX.ns_since_j2000(),
            ),
            (
                tt.0,
                tt.1,
                Epoch::<Tdb>::MIN.ns_since_j2000(),
                Epoch::<Tdb>::MAX.ns_since_j2000(),
            ),
            (
                tt.0,
                tt.1,
                Epoch::<Ut1>::MIN.ns_since_j2000(),
                Epoch::<Ut1>::MAX.ns_since_j2000(),
            ),
            (
                tai.0,
                tai.1,
                Epoch::<Tai>::MIN.ns_since_j2000(),
                Epoch::<Tai>::MAX.ns_since_j2000(),
            ),
        ] {
            assert_eq!((min, max), (lo, hi));
        }
        assert_eq!(Epoch::<Tt>::from_ns_since_j2000(tt.0 - 1), None);
        assert_eq!(Epoch::<Tt>::from_ns_since_j2000(tt.1 + 1), None);
        assert_eq!(Epoch::<Tai>::from_ns_since_j2000(tai.0 - 1), None);
        assert_eq!(Epoch::<Tai>::from_ns_since_j2000(tai.1 + 1), None);
        for ns in [i128::MIN, i128::MAX] {
            assert_eq!(Epoch::<Ut1>::from_ns_since_j2000(ns), None);
        }
        assert_eq!(
            Epoch::<Tt>::from_ns_since_j2000(tt.0),
            Some(Epoch::<Tt>::MIN)
        );
        assert_eq!(
            Epoch::<Tt>::from_ns_since_j2000(tt.1),
            Some(Epoch::<Tt>::MAX)
        );
        assert_eq!(tai_to_tt(Epoch::<Tai>::MIN), Epoch::<Tt>::MIN);
        assert_eq!(tai_to_tt(Epoch::<Tai>::MAX), Epoch::<Tt>::MAX);
        assert_eq!(tt_to_tai(Epoch::<Tt>::MAX), Epoch::<Tai>::MAX);
        // The range's ends carry the calendar's first and last labels, on TT's own scale.
        let first = crate::UtcDateTime::from_naive_ns_since_j2000(tt.0, false).unwrap();
        let last = crate::UtcDateTime::from_naive_ns_since_j2000(tt.1, false).unwrap();
        assert_eq!((first.year(), first.month(), first.day()), (i32::MIN, 1, 1));
        assert_eq!((last.year(), last.month(), last.day()), (i32::MAX, 12, 31));
        assert_eq!(
            crate::UtcDateTime::from_naive_ns_since_j2000(tt.1 + 1, false),
            None
        );
    }

    #[test]
    fn moving_an_epoch_rounds_to_the_nanosecond_and_stops_at_the_ends() {
        let t = Epoch::<Tt>::from_ns_since_j2000_i64(1_000);
        assert_eq!(
            t.checked_add_seconds(2.5e-9).unwrap().ns_since_j2000(),
            1_003
        );
        assert_eq!(
            t.checked_add_seconds(-1.5e-9).unwrap().ns_since_j2000(),
            998
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            assert_eq!(t.checked_add_seconds(bad), None, "{bad}");
        }
        assert_eq!(Epoch::<Tt>::MAX.checked_add_seconds(1e-9), None);
        assert_eq!(Epoch::<Tt>::MIN.checked_add_seconds(-1e-9), None);
        assert_eq!(
            Epoch::<Tt>::MAX.checked_add_seconds(0.0),
            Some(Epoch::<Tt>::MAX)
        );
    }

    #[test]
    fn the_midpoint_rounds_down_between_its_ends() {
        let (a, b) = (
            Epoch::<Tt>::from_ns_since_j2000_i64(-3),
            Epoch::<Tt>::from_ns_since_j2000_i64(0),
        );
        assert_eq!(a.midpoint(b).ns_since_j2000(), -2);
        assert_eq!(b.midpoint(a), a.midpoint(b));
        assert_eq!(
            Epoch::<Tt>::MIN.midpoint(Epoch::<Tt>::MAX).ns_since_j2000(),
            -63_113_947_200_000_000_001
        );
    }

    #[test]
    fn every_i64_count_is_an_epoch() {
        for ns in [i64::MIN, -1, 0, i64::MAX] {
            assert_eq!(
                Some(Epoch::<Tai>::from_ns_since_j2000_i64(ns)),
                Epoch::<Tai>::from_ns_since_j2000(i128::from(ns))
            );
        }
    }

    #[test]
    fn a_day_count_without_a_nanosecond_count_is_refused() {
        // NaN once became J2000 through the saturating casts, and an infinity overflowed.
        let limit = 1_099_511_627_776.0_f64; // 2^40
        for days in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            limit,
            -limit,
            1e300,
        ] {
            assert_eq!(Epoch::<Tt>::from_days_since_j2000(days), None, "{days}");
        }
        // Inside 2^40 days the range decides: its ends are day -784_353_026_790.5 and
        // 784_351_565_819.5 from J2000 on TT (`derivations/epoch_range.mac`).
        let first = -784_353_026_790.5;
        let t = Epoch::<Tt>::from_days_since_j2000(first).unwrap();
        assert_eq!(t, Epoch::<Tt>::MIN);
        assert_eq!(Epoch::<Tt>::from_days_since_j2000(first - 1.0), None);
        assert_eq!(Epoch::<Tt>::from_days_since_j2000(784_351_565_820.0), None);
    }

    #[test]
    fn one_julian_century_is_one() {
        let t = Epoch::<Tt>::from_ns_since_j2000(36_525 * NS_PER_DAY).unwrap();
        assert!((t.julian_centuries() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn julian_centuries_is_linear_through_the_origin() {
        // One point is one equation, and the point above is the one where the answer happens to
        // be 1 -- so a `julian_centuries` that ignored its epoch entirely would satisfy it. These
        // pin the slope and the origin, on both sides of J2000, where every IAU series is
        // evaluated in `t` and a wrong sign there is a century of nutation in the wrong direction.
        for (ns, expected) in [
            (0_i128, 0.0_f64),
            (36_525 * NS_PER_DAY, 1.0),
            (-36_525 * NS_PER_DAY, -1.0),
            (18_262 * NS_PER_DAY, 18_262.0 / 36_525.0),
            (365_250 * NS_PER_DAY, 10.0),
            // Whole days leave the day fraction at zero, where adding it and subtracting it are
            // the same operation. These two carry a fraction, one of them on the Euclidean side
            // of the origin where the day number is negative and the fraction is not.
            (36_525 * NS_PER_DAY + NS_PER_DAY / 4, 36_525.25 / 36_525.0),
            (-NS_PER_DAY / 4, -0.25 / 36_525.0),
        ] {
            let t = Epoch::<Tt>::from_ns_since_j2000(ns).unwrap();
            assert!(
                (t.julian_centuries() - expected).abs() < 1e-15,
                "{ns} ns gave {} centuries, expected {expected}",
                t.julian_centuries()
            );
        }
    }

    #[test]
    fn day_and_fraction_reconstructs_the_epoch() {
        for ns in [
            0_i128,
            1,
            -1,
            NS_PER_DAY - 1,
            -NS_PER_DAY - 1,
            987_654_321_000_000_000,
        ] {
            let t = Epoch::<Ut1>::from_ns_since_j2000(ns).unwrap();
            let (day, frac) = t.day_and_fraction();
            #[allow(clippy::cast_possible_truncation)]
            let back = day * NS_PER_DAY + (frac * NS_PER_DAY_F64).round() as i128;
            assert_eq!(back, ns, "round trip failed for {ns}");
        }
    }
}

// Bounded proofs, `just kani`. Each states its domain; overflow and NaN checks are Kani's own.
// Together they are the invariant of D-57: no constructor returns an epoch outside the range, and
// no conversion leaves it. `kani::any()` makes an epoch only inside the range, as the constructors
// do, so a contract's proof covers every epoch a caller can hold.
#[cfg(kani)]
impl<S: TimeScale> kani::Arbitrary for Epoch<S> {
    fn any() -> Self {
        let ns: i128 = kani::any();
        kani::assume(Self::MIN.ns_since_j2000 <= ns && ns <= Self::MAX.ns_since_j2000);
        Self::inside(ns)
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    fn refuses_exactly_outside<S: TimeScale>(ns: i128) {
        match Epoch::<S>::from_ns_since_j2000(ns) {
            Some(e) => assert!(e.is_in_range() && e.ns_since_j2000() == ns),
            None => assert!(
                ns < Epoch::<S>::MIN.ns_since_j2000() || ns > Epoch::<S>::MAX.ns_since_j2000()
            ),
        }
    }

    /// Every `i128`, on every scale: `Some` exactly inside the range, with the count kept.
    #[kani::proof]
    fn from_ns_since_j2000_refuses_exactly_outside_the_range() {
        let ns: i128 = kani::any();
        refuses_exactly_outside::<Tai>(ns);
        refuses_exactly_outside::<Tt>(ns);
        refuses_exactly_outside::<Ut1>(ns);
        refuses_exactly_outside::<Tdb>(ns);
    }

    /// Every `i64`, on every scale.
    #[kani::proof]
    fn from_ns_since_j2000_i64_is_total() {
        let ns: i64 = kani::any();
        assert!(Epoch::<Tai>::from_ns_since_j2000_i64(ns).is_in_range());
        assert!(Epoch::<Tt>::from_ns_since_j2000_i64(ns).is_in_range());
        assert!(Epoch::<Ut1>::from_ns_since_j2000_i64(ns).is_in_range());
        assert!(Epoch::<Tdb>::from_ns_since_j2000_i64(ns).is_in_range());
    }

    /// Every `f64`, NaN and both infinities included: no overflow, and `Some` only inside the range.
    #[kani::proof]
    fn from_days_since_j2000_keeps_the_range() {
        if let Some(e) = Epoch::<Tai>::from_days_since_j2000(kani::any()) {
            assert!(e.is_in_range());
        }
    }

    /// Contract: every epoch of the range; the fraction lies in `[0, 1)` and the day below 2⁴⁰.
    #[kani::proof_for_contract(Epoch::<Tai>::day_and_fraction)]
    fn day_and_fraction_is_total() {
        let _ = kani::any::<Epoch<Tai>>().day_and_fraction();
    }

    /// Contract: every epoch of the range and every `f64`; `Some` only inside the range.
    #[kani::proof_for_contract(Epoch::<Tt>::checked_add_seconds)]
    fn checked_add_seconds_keeps_the_range() {
        let _ = kani::any::<Epoch<Tt>>().checked_add_seconds(kani::any());
    }

    /// Every two epochs of the range: the midpoint lies between them.
    #[kani::proof]
    fn midpoint_lies_between() {
        let (a, b): (Epoch<Ut1>, Epoch<Ut1>) = (kani::any(), kani::any());
        let m = a.midpoint(b);
        assert!(a.min(b) <= m && m <= a.max(b) && m.is_in_range());
    }

    /// Every TAI and every TT epoch of the range: each conversion lands inside the other's range and
    /// the two invert each other.
    #[kani::proof]
    fn tai_tt_conversions_are_total_and_exact() {
        let tai: Epoch<Tai> = kani::any();
        assert!(tai_to_tt(tai).is_in_range());
        assert_eq!(tt_to_tai(tai_to_tt(tai)), tai);
        let tt: Epoch<Tt> = kani::any();
        assert!(tt_to_tai(tt).is_in_range());
        assert_eq!(tai_to_tt(tt_to_tai(tt)), tt);
    }
}
