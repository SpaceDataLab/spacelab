//! The data volume of an adaptive-coding link (Ф31.I), `spacelab_sensors::comms::data_volume` on
//! windows scanned by [`access_windows`], against mathematics.
//!
//! * (G3) A circular orbit over a station on a sphere that does not turn, over two revolutions from
//!   overhead: the time above each step's mask and the volume against
//!   `derivations/contact_volume.gp`, which solves the elevation equation on the vectors at 60
//!   digits (`derivations/contact_volume.mac` derives the closed form `acos(Re cos e/r) − e` and
//!   Abel's summation). Each enclosure holds the exact value.
//! * A second route: a dense midpoint sum of the rate at the elevation itself, `R(e(t))`, which
//!   reads no window, lies within its own bound of the enclosure.
//! * The budget's steps close at rising elevations whose windows nest; a step that never closes
//!   adds nothing.
//! * Rule 16: the volume without the rates' differences, and the volume with one window deleted,
//!   both fall outside the enclosure.

#![allow(
    clippy::unwrap_used,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    // A scan clamps a window to its bounds bit for bit; the comparisons below test that clamp.
    clippy::float_cmp
)]

use std::f64::consts::TAU;

use spacelab_core::Vec3;
use spacelab_coverage::{Window, access_windows};
use spacelab_sensors::comms::{Enclosure, RateStep, data_volume, step_elevations};
use spacelab_sensors::{CommsBudget, ElevationMask, OrbitBound};

const MU: f64 = 3.986_004_418e14;
const R: f64 = 7_078_137.0;
const RE: f64 = 6_378_137.0;
/// The scan's edge tolerance, s.
const TOL: f64 = 1e-6;
/// How far the exact pass's edges may sit from the zeros of the `f64` switching function, s: its
/// rounding (a few ulp of 7e6 m, with `n t` rounded to an ulp of 13 rad) over a slope of at least
/// 10³ m/s at every edge here is under 1e-11 s; a hundred times that.
const MODEL_SLACK: f64 = 1e-9;

/// The time above each mask over `[0, 2T]`, s, from `derivations/contact_volume.gp` at 60 digits.
const TIME_ABOVE: [(f64, f64); 3] = [
    (6.25e-2, 1.4715181149950836e3),
    (2.5e-1, 9.782631658306844e2),
    (6.25e-1, 4.7673246039414926e2),
];
/// `Σ (R_k − R_(k−1)) D_k` of those times at the rates of [`steps`], bits, the same script.
const VOLUME_BITS: f64 = 2.9838439972401615e10;

/// The rates of the gate, 2, 10 and 50 Mbit/s; the thresholds play no part in the volume.
fn steps() -> [RateStep; 3] {
    [(2e6, 80.0), (1e7, 85.0), (5e7, 90.0)].map(|(rate_bps, required_cn0_dbhz)| RateStep {
        rate_bps,
        required_cn0_dbhz,
    })
}

/// The pass: the circle of radius `R` at the mean motion the script models, the station at
/// `(RE, 0, 0)`, the study `[0, 2T]` from overhead.
struct Pass {
    n: f64,
    span: f64,
}

impl Pass {
    fn new() -> Self {
        let n = (MU / (R * R * R)).sqrt();
        Self {
            n,
            span: 2.0 * (TAU / n),
        }
    }

    fn at(&self, t: f64) -> Vec3 {
        Vec3::new(R * (self.n * t).cos(), R * (self.n * t).sin(), 0.0)
    }

    /// The edge error of the scan: `tol + 4ε·T` (`spacelab_coverage::Bracket`).
    fn error(&self) -> f64 {
        TOL + 4.0 * f64::EPSILON * self.span
    }

    fn windows(&self, mask: f64) -> Vec<Window> {
        let orbit = OrbitBound {
            semi_major_axis: R,
            eccentricity: 0.0,
            mu: MU,
        };
        let mut out = Vec::new();
        access_windows(
            &ElevationMask::new(mask).unwrap(),
            &orbit,
            0.0,
            Vec3::new(RE, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            |t| self.at(t),
            0.0,
            self.span,
            TOL,
            |w| out.push(w),
        );
        out
    }

    /// The time above `mask` as an enclosure: the windows' total length, each edge the scan
    /// located within the scan's error and each it cut at the study's start or end exact.
    fn time_above(&self, windows: &[Window]) -> (Enclosure, usize) {
        let located = windows
            .iter()
            .map(|w| usize::from(w.rise != 0.0) + usize::from(w.set != self.span))
            .sum::<usize>();
        let value: f64 = windows.iter().map(Window::duration).sum();
        #[expect(clippy::cast_precision_loss, reason = "a handful of edges")]
        let error = located as f64 * self.error();
        (
            Enclosure {
                lower: value - error,
                value,
                upper: value + error,
            },
            located,
        )
    }

    /// The elevation, rad, from the vectors.
    fn elevation(&self, t: f64) -> f64 {
        let s = self.at(t);
        let d = Vec3::new(s.x - RE, s.y, s.z);
        (d.x / (d.x * d.x + d.y * d.y).sqrt()).asin()
    }
}

fn holds(e: Enclosure, x: f64, slack: f64) -> bool {
    e.lower - slack <= x && x <= e.upper + slack
}

/// (G3) Two revolutions from overhead spend `4 θ_k/n` above each mask, three windows a mask, the
/// first cut at the study's start and the last at its end; each enclosure holds the 60-digit time,
/// and the volume's holds the 60-digit volume.
#[test]
fn the_volume_of_two_passes_is_the_closed_form() {
    let pass = Pass::new();
    let mut durations = Vec::new();
    let mut slack = 0.0;
    for (mask, want) in TIME_ABOVE {
        let windows = pass.windows(mask);
        assert_eq!(windows.len(), 3, "mask {mask}");
        assert_eq!(
            (windows[0].rise, windows[2].set),
            (0.0, pass.span),
            "mask {mask}"
        );
        let (d, located) = pass.time_above(&windows);
        assert_eq!(located, 4, "mask {mask}");
        assert!(
            holds(d, want, 4.0 * MODEL_SLACK),
            "mask {mask}: {d:?} does not hold {want}"
        );
        durations.push(d);
        slack += 4.0 * MODEL_SLACK;
    }
    let v = data_volume(&steps(), &durations).unwrap();
    let rate_slack = steps()[2].rate_bps * slack;
    assert!(
        holds(v, VOLUME_BITS, rate_slack),
        "{v:?} does not hold {VOLUME_BITS}"
    );
    // The enclosure is the scan's error, not a loose bound: 12 edges at 1e-6 s, weighted.
    assert!(v.upper - v.lower < 2.0 * 4.0 * 5e7 * 1.01e-6, "{v:?}");
}

/// The rate at an elevation: the fastest step at or below it, 0 below the first.
fn rate_at(steps: &[RateStep], masks: &[f64], e: f64) -> f64 {
    steps
        .iter()
        .zip(masks)
        .filter(|&(_, &m)| e >= m)
        .map(|(s, _)| s.rate_bps)
        .fold(0.0, f64::max)
}

/// (S1) A second route that reads no window: the midpoint sum of `R(e(t))` over `2²¹` cells. It
/// misses the integral by at most `Δt·Σ_k (R_k − R_(k−1))` at each of a step's four crossings, and
/// it lies that close to the enclosure and to the 60-digit volume.
#[test]
fn a_dense_sum_of_the_rate_at_the_elevation_meets_the_enclosure() {
    let pass = Pass::new();
    let steps = steps();
    let masks = TIME_ABOVE.map(|(m, _)| m);
    let durations: Vec<Enclosure> = masks
        .iter()
        .map(|&m| pass.time_above(&pass.windows(m)).0)
        .collect();
    let v = data_volume(&steps, &durations).unwrap();
    let cells = 1_u32 << 21;
    let h = pass.span / f64::from(cells);
    let q: f64 = (0..cells)
        .map(|i| rate_at(&steps, &masks, pass.elevation((f64::from(i) + 0.5) * h)))
        .sum::<f64>()
        * h;
    // Each crossing of step k's mask moves at most one cell by at most R_k − R_(k−1); the rate
    // differences sum to the top rate.
    let bound = 4.0 * h * steps[2].rate_bps;
    assert!(holds(v, q, bound), "{q} against {v:?} within {bound}");
    assert!(
        (q - VOLUME_BITS).abs() <= bound,
        "{q} against {VOLUME_BITS}"
    );
}

/// A budget's steps close at rising elevations; each step's windows lie inside the windows of
/// the step below it, its time above is no longer, and a step that never closes, its time 0,
/// leaves the volume as it was, to the bit.
#[test]
fn a_budget_s_steps_nest_and_a_step_that_never_closes_adds_nothing() {
    let pass = Pass::new();
    let budget = CommsBudget {
        eirp_dbw: 10.0,
        g_over_t_db: 25.0,
        frequency_hz: 8.2e9,
        required_cn0_dbhz: 0.0,
        zenith_atmo_db: 0.5,
        reference_altitude_m: R - RE,
        floor_elevation_rad: 5f64.to_radians(),
    };
    let zenith = budget.cn0_dbhz(core::f64::consts::FRAC_PI_2);
    let steps = [
        (1e6, 80.0),
        (4e6, 86.0),
        (1.6e7, 92.0),
        (6.4e7, zenith + 1.0),
    ]
    .map(|(rate_bps, required_cn0_dbhz)| RateStep {
        rate_bps,
        required_cn0_dbhz,
    });
    let elevations: Vec<Option<f64>> = step_elevations(&budget, &steps).unwrap().collect();
    assert_eq!(elevations[3], None);
    let masks: Vec<f64> = elevations[..3].iter().map(|e| e.unwrap()).collect();
    assert!(
        masks[0] > budget.floor_elevation_rad && masks[0] < masks[1] && masks[1] < masks[2],
        "{masks:?}"
    );
    let windows: Vec<Vec<Window>> = masks.iter().map(|&m| pass.windows(m)).collect();
    let e = pass.error();
    for k in 1..3 {
        for w in &windows[k] {
            assert!(
                windows[k - 1]
                    .iter()
                    .any(|o| o.rise - e <= w.rise && w.set <= o.set + e),
                "step {k}: {w:?} outside {:?}",
                windows[k - 1]
            );
        }
    }
    let mut durations: Vec<Enclosure> = windows.iter().map(|w| pass.time_above(w).0).collect();
    assert!(durations[0].value > durations[1].value && durations[1].value > durations[2].value);
    let closing = data_volume(&steps[..3], &durations).unwrap();
    durations.push(Enclosure {
        lower: 0.0,
        value: 0.0,
        upper: 0.0,
    });
    let all = data_volume(&steps, &durations).unwrap();
    assert_eq!(
        [all.lower, all.value, all.upper].map(f64::to_bits),
        [closing.lower, closing.value, closing.upper].map(f64::to_bits)
    );
}

/// (Rule 16) The volume as `Σ R_k D_k`, the rates without their differences, counts the time above
/// the top mask three times over; and the volume with the middle pass's window at the lowest mask
/// deleted loses that window's time at 2 Mbit/s. Both fall far outside the enclosure.
#[test]
fn a_volume_without_the_differences_or_without_a_window_is_caught() {
    let pass = Pass::new();
    let steps = steps();
    let windows: Vec<Vec<Window>> = TIME_ABOVE.iter().map(|&(m, _)| pass.windows(m)).collect();
    let durations: Vec<Enclosure> = windows.iter().map(|w| pass.time_above(w).0).collect();
    let v = data_volume(&steps, &durations).unwrap();
    let no_differences: f64 = steps
        .iter()
        .zip(&durations)
        .map(|(s, d)| s.rate_bps * d.value)
        .sum();
    assert!(!holds(v, no_differences, 0.0), "{no_differences} in {v:?}");
    let mut fewer = windows[0].clone();
    fewer.remove(1);
    let mut deleted = durations.clone();
    deleted[0] = pass.time_above(&fewer).0;
    let without = data_volume(&steps, &deleted).unwrap();
    assert!(!holds(v, without.value, 0.0), "{without:?} in {v:?}");
    assert!(!holds(without, VOLUME_BITS, 0.0));
}
