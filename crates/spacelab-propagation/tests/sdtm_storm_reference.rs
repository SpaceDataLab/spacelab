//! SDTM-1's storm state and its continuous uncertainty against the generator's own values
//! (`plans/18` Ф30.Q, D-36).
//!
//! `tools/fit-sdtm-corpus.py --emit` writes `fixtures/sdtm_storm_intervals.csv`: closed-form synthetic
//! 3-hour intervals whose 81-day flux rises from 65 to 250, and `truncated_cooling`'s driver over the
//! `HISTORY` intervals ending at each of the last 49, with the field's nitric-oxide time per interval and
//! its frozen sub-steps. It writes `fixtures/sdtm_uncertainty_continuous.csv`: `UNCERTAINTY_CONTINUOUS`'s
//! σ at the reference fixture's geometries and drivers. Nothing in either is measured.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use spacelab_propagation::sdtm::{
    ContinuousUncertainty, SdtmDrivers, SdtmPoint, StormInterval, coefficients,
};
use spacelab_propagation::space_weather::THREE_HOURLY_CADENCE;

const INTERVALS: &str = include_str!("fixtures/sdtm_storm_intervals.csv");
const CONTINUOUS: &str = include_str!("fixtures/sdtm_uncertainty_continuous.csv");

fn records(text: &str, fields: usize) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let f: Vec<f64> = line
                .split(',')
                .map(|v| v.parse().expect("a number in every field"))
                .collect();
            assert_eq!(f.len(), fields, "{fields} fields: {line}");
            f
        })
        .collect()
}

#[test]
fn the_storm_state_reproduces_the_generators_own_values() {
    let records = records(INTERVALS, 3);
    let intervals: Vec<StormInterval> = records
        .iter()
        .map(|f| StormInterval {
            ap: f[0],
            f107a: f[1],
        })
        .collect();
    let (mut worst, mut windows) = (0.0_f64, 0);
    for (end, f) in records.iter().enumerate() {
        if f[2].is_nan() {
            continue;
        }
        let window = &intervals[end + 1 - coefficients::HISTORY..=end];
        let storm = coefficients::FIELD
            .storm()
            .response(window, THREE_HOURLY_CADENCE);
        worst = worst.max(((storm - f[2]) / f[2]).abs());
        windows += 1;
    }
    println!(
        "{} intervals, {windows} windows: worst storm {worst:.3e} relative",
        intervals.len()
    );
    assert_eq!(
        windows, 49,
        "the windows ending in the last 48 intervals and the one before"
    );
    let (low, high) = intervals
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(l, h), i| {
            (l.min(i.f107a), h.max(i.f107a))
        });
    assert_eq!(
        (low, high),
        (65.0, 250.0),
        "the flux spans the generator's range"
    );
    assert!(worst < 1.0e-12, "worst storm mismatch {worst:e}");
}

#[test]
fn the_continuous_uncertainty_reproduces_the_generators_own_values() {
    let records = records(CONTINUOUS, 6);
    assert!(records.len() >= 32, "{} rows is too few", records.len());
    let u = coefficients::UNCERTAINTY_CONTINUOUS;
    // The literals are what the checked constructor accepts, which is where its refusal binds.
    assert_eq!(
        ContinuousUncertainty::from_coefficients(*u.coefficients()),
        Some(u)
    );
    let mut worst = 0.0_f64;
    for f in &records {
        let point = SdtmPoint {
            altitude: f[0],
            latitude: f[1],
            local_solar_time: f[2],
            day_of_year: 1.0,
        };
        let drivers = SdtmDrivers {
            f107: f[3],
            f107a: f[3],
            storm: f[4],
        };
        worst = worst.max(((u.log_sigma(&point, &drivers) - f[5]) / f[5]).abs());
    }
    println!("{} rows: worst σ {worst:.3e} relative", records.len());
    assert!(worst < 1.0e-13, "worst σ mismatch {worst:e}");
}
