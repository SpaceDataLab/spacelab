//! Rule 23 over the whole input space of `spacelab_sensors::design`: on finite inputs every public
//! function answers with finite numbers or refuses by type, never `Ok` with an infinity or a NaN.
//!
//! Each function is called on 20 000 argument tuples per draw kind from a fixed `SplitMix64`
//! stream: any finite double (its bits drawn uniformly, so every binade of either sign is as likely
//! as any other), a positive double log-uniform over all binades, and a physical value moved by a
//! power of two up to `2^±600`. The reported reproducers are rows of their own. A planted
//! non-finite answer fails the check (rule 16).

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]

use spacelab_core::Vec3;
use spacelab_sensors::design::DesignError;
use spacelab_sensors::design::optical::{
    DetectorNoise, MtfChain, Radiometry, box_mtf, diffraction_cutoff, diffraction_mtf, giqe5_niirs,
    giqe5_weighted_gsd, giqe5_weighted_rer, ground_displacement, ground_sample_distance,
    imaging_snr, jitter_mtf, signal_electrons, swath,
};
use spacelab_sensors::design::sar::{
    PulseTiming, SarRadar, Snr, azimuth_resolution, distributed_target_snr, doppler_bandwidth,
    ground_range_resolution, nesz, slant_range_resolution,
};

const DRAWS: usize = 20_000;

/// A `SplitMix64` stream.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Any finite double, by its bits.
    fn any(&mut self) -> f64 {
        loop {
            let x = f64::from_bits(self.next());
            if x.is_finite() {
                return x;
            }
        }
    }

    /// A positive finite double whose binade is uniform over all of them.
    fn positive(&mut self) -> f64 {
        loop {
            let x = f64::from_bits(self.next() >> 1);
            if x.is_finite() && x > 0.0 {
                return x;
            }
        }
    }

    /// `typical` moved by `2^k`, `k` uniform in `[−600, 600]`.
    fn around(&mut self, typical: f64) -> f64 {
        let k = i32::try_from(self.next() % 1201).expect("below 1201") - 600;
        libm::scalbn(typical, k)
    }

    /// One argument of the given draw kind.
    fn draw(&mut self, kind: usize, typical: f64) -> f64 {
        match kind {
            0 => self.any(),
            1 => self.positive(),
            _ => self.around(typical),
        }
    }
}

/// Whether `r` is a refusal or an answer of finite numbers only.
fn finite_or_refused<T>(r: &Result<T, DesignError>, numbers: impl Fn(&T) -> Vec<f64>) -> bool {
    r.as_ref()
        .map_or(true, |v| numbers(v).iter().all(|x| x.is_finite()))
}

/// Calls `f` on `DRAWS` tuples of each draw kind, `typical` the physical value of each argument,
/// and returns the first tuple whose answer is not finite.
fn first_non_finite<const N: usize>(
    seed: u64,
    typical: [f64; N],
    f: impl Fn([f64; N]) -> bool,
) -> Option<[f64; N]> {
    let mut s = Stream(seed);
    for kind in 0..3 {
        for _ in 0..DRAWS {
            let args = typical.map(|t| s.draw(kind, t));
            if !f(args) {
                return Some(args);
            }
        }
    }
    None
}

/// Records `found`, the first tuple on which `function` answered a non-finite number.
fn note<const N: usize>(bad: &mut Vec<String>, function: &str, found: Option<[f64; N]>) {
    if let Some(args) = found {
        bad.push(format!("{function}{args:?}"));
    }
}

fn scalar(r: &Result<f64, DesignError>) -> bool {
    finite_or_refused(r, |&x| vec![x])
}

const RE: f64 = 6_378_137.0;

fn radiometry(a: [f64; 7]) -> Radiometry {
    Radiometry {
        radiance: a[0],
        wavelength: a[1],
        f_number: a[2],
        pixel_pitch: a[3],
        transmission: a[4],
        quantum_efficiency: a[5],
        integration_time: a[6],
    }
}

fn radar(a: [f64; 7]) -> SarRadar {
    SarRadar {
        average_power: a[0],
        antenna_gain: a[1],
        wavelength: a[2],
        bandwidth: a[3],
        system_temperature: a[4],
        losses: a[5],
        platform_speed: a[6],
    }
}

const RADIOMETRY: [f64; 7] = [100.0, 0.65e-6, 8.0, 6.5e-6, 0.8, 0.6, 1.0e-3];
const RADAR: [f64; 7] = [400.0, 3.0e4, 0.0555, 1.0e8, 300.0, 2.0, 7.5e3];

#[test]
fn the_reported_reproducers_answer_finite_or_refuse() {
    assert!(scalar(&box_mtf(1e10, 1e300)), "box_mtf(1e10, 1e300)");
    // pi times the length overflows while the frequency is 0: inf * 0.
    assert!(scalar(&box_mtf(0.0, 1e308)), "box_mtf(0, 1e308)");
    assert!(scalar(&jitter_mtf(0.0, 1e308)), "jitter_mtf(0, 1e308)");
    assert!(
        scalar(&diffraction_cutoff(0.65e-6, 1e-320)),
        "diffraction_cutoff(0.65e-6, 1e-320)"
    );
    let mut weak = radar(RADAR);
    weak.average_power = 1e-300;
    assert!(scalar(&nesz(&weak, RE, 7.0e5, 0.5)), "nesz at 1e-300 W");
    let mut bright = radiometry(RADIOMETRY);
    bright.radiance = 1e300;
    bright.pixel_pitch = 1e100;
    let noise = DetectorNoise {
        dark_current: 0.0,
        read_noise: 0.0,
    };
    assert!(
        finite_or_refused(&imaging_snr(&bright, &noise), |s| vec![
            s.signal, s.noise, s.snr
        ]),
        "imaging_snr of 1e300 W m^-2 sr^-1 on a 1e100 m pixel"
    );
}

#[test]
fn every_optical_function_answers_finite_or_refuses() {
    let mut bad = Vec::new();
    let geometry = [RE, 7.0e5, 0.3, 1.0e-5];
    let gsd = first_non_finite(1, geometry, |a| {
        finite_or_refused(&ground_sample_distance(a[0], a[1], a[2], a[3]), |g| {
            vec![g.cross_track, g.along_track, g.slant_range, g.incidence]
        })
    });
    note(&mut bad, "ground_sample_distance", gsd);
    let sw = first_non_finite(2, [RE, 7.0e5, 0.1, 0.2], |a| {
        finite_or_refused(&swath(a[0], a[1], a[2], a[3]), |s| {
            vec![s.lower_edge, s.upper_edge, s.width]
        })
    });
    note(&mut bad, "swath", sw);
    let shift = first_non_finite(
        3,
        [0.1, -0.2, -1.0, 0.3, 0.1, 0.9, 7.0e5, 1e-5, 2e-5, 0.0],
        |a| {
            let (u, n) = (Vec3::new(a[0], a[1], a[2]), Vec3::new(a[3], a[4], a[5]));
            finite_or_refused(
                &ground_displacement(u, n, a[6], Vec3::new(a[7], a[8], a[9])),
                |d| vec![d.x, d.y, d.z],
            )
        },
    );
    note(&mut bad, "ground_displacement", shift);
    let cutoff = first_non_finite(4, [0.65e-6, 8.0], |a| {
        scalar(&diffraction_cutoff(a[0], a[1]))
    });
    note(&mut bad, "diffraction_cutoff", cutoff);
    let pupil = first_non_finite(5, [1.0e5, 2.0e5], |a| scalar(&diffraction_mtf(a[0], a[1])));
    note(&mut bad, "diffraction_mtf", pupil);
    let boxed = first_non_finite(6, [5.0e4, 6.5e-6], |a| scalar(&box_mtf(a[0], a[1])));
    note(&mut bad, "box_mtf", boxed);
    let jitter = first_non_finite(7, [5.0e4, 1.0e-6], |a| scalar(&jitter_mtf(a[0], a[1])));
    note(&mut bad, "jitter_mtf", jitter);
    let chain = first_non_finite(8, [2.0e5, 6.5e-6, 2.0e-6, 1.0e-6, 5.0e4], |a| {
        let c = MtfChain {
            cutoff: a[0],
            detector_width: a[1],
            smear_length: a[2],
            jitter_sigma: a[3],
        };
        scalar(&c.mtf(a[4]))
    });
    note(&mut bad, "MtfChain::mtf", chain);
    let signal = first_non_finite(9, RADIOMETRY, |a| scalar(&signal_electrons(&radiometry(a))));
    note(&mut bad, "signal_electrons", signal);
    let mut both = [0.0; 9];
    both[..7].copy_from_slice(&RADIOMETRY);
    both[7..].copy_from_slice(&[50.0, 30.0]);
    let snr = first_non_finite(10, both, |a| {
        let r = radiometry([a[0], a[1], a[2], a[3], a[4], a[5], a[6]]);
        let n = DetectorNoise {
            dark_current: a[7],
            read_noise: a[8],
        };
        finite_or_refused(&imaging_snr(&r, &n), |s| vec![s.signal, s.noise, s.snr])
    });
    note(&mut bad, "imaging_snr", snr);
    let niirs = first_non_finite(19, [0.5, 1.0, 0.3, 10.0], |a| {
        scalar(&giqe5_niirs(a[0], a[1], a[2], a[3]))
    });
    note(&mut bad, "giqe5_niirs", niirs);
    let weighted_gsd =
        first_non_finite(20, [0.5, 1.0], |a| scalar(&giqe5_weighted_gsd(a[0], a[1])));
    note(&mut bad, "giqe5_weighted_gsd", weighted_gsd);
    let weighted_rer =
        first_non_finite(21, [0.33, 0.3], |a| scalar(&giqe5_weighted_rer(a[0], a[1])));
    note(&mut bad, "giqe5_weighted_rer", weighted_rer);
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn every_sar_function_answers_finite_or_refuses() {
    let mut bad = Vec::new();
    let slant = first_non_finite(11, [1.0e8], |a| scalar(&slant_range_resolution(a[0])));
    note(&mut bad, "slant_range_resolution", slant);
    let ground = first_non_finite(12, [RE, 7.0e5, 0.5, 1.0e8], |a| {
        scalar(&ground_range_resolution(a[0], a[1], a[2], a[3]))
    });
    note(&mut bad, "ground_range_resolution", ground);
    let doppler = first_non_finite(13, [7.5e3, 0.0555, 0.0173], |a| {
        scalar(&doppler_bandwidth(a[0], a[1], a[2]))
    });
    note(&mut bad, "doppler_bandwidth", doppler);
    let azimuth = first_non_finite(14, [RE, 6.93e5, 0.5, 0.0555, 3.2], |a| {
        scalar(&azimuth_resolution(a[0], a[1], a[2], a[3], a[4]))
    });
    note(&mut bad, "azimuth_resolution", azimuth);
    let mut all = [0.0; 10];
    all[..7].copy_from_slice(&RADAR);
    all[7..].copy_from_slice(&[RE, 7.0e5, 0.5]);
    let noise = first_non_finite(15, all, |a| {
        let r = radar([a[0], a[1], a[2], a[3], a[4], a[5], a[6]]);
        scalar(&nesz(&r, a[7], a[8], a[9]))
    });
    note(&mut bad, "nesz", noise);
    let target = first_non_finite(16, [0.05, 0.01], |a| {
        finite_or_refused(&distributed_target_snr(a[0], a[1]), |s| match s {
            Snr::Finite(x) => vec![*x],
            Snr::NoiseFree => vec![],
        })
    });
    note(&mut bad, "distributed_target_snr", target);
    let timing = first_non_finite(17, [RE, 6.93e5, 0.45, 0.55, 3.0e-5, 1.0e-5, 1550.0], |a| {
        let Ok(p) = PulseTiming::new(a[0], a[1], a[2], a[3], a[4], a[5]) else {
            return true;
        };
        let (onset, close, nadir) = p.times();
        let bands = (0..4)
            .filter_map(|k| p.echo_band(k))
            .chain((0..4).filter_map(|j| p.nadir_band(j)))
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite());
        onset.is_finite() && close.is_finite() && nadir.is_finite() && bands
    });
    note(&mut bad, "PulseTiming", timing);
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Rule 16: the check refuses a planted infinity and a planted NaN, and passes a refusal.
#[test]
fn the_check_sees_a_planted_non_finite_answer() {
    assert!(!scalar(&Ok(f64::INFINITY)));
    assert!(!scalar(&Ok(f64::NAN)));
    assert!(scalar(&Ok(f64::MAX)));
    assert!(scalar(&Err(DesignError::NoSignalNoNoise)));
    let planted = first_non_finite(18, [1.0], |a| scalar(&Ok(1.0 / (a[0] - a[0]))));
    assert!(planted.is_some());
    assert!(
        diffraction_cutoff(0.65e-6, 8.0).expect("in domain") > 0.0,
        "the gate's functions answer in their domain"
    );
}
