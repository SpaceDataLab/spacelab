//! SGP4-VER (AIAA 2006-6753) through the C ABI, on the arithmetic the C library ships (Ф34.O).
//!
//! `crates/spacelab-sgp4/tests/sgp4_verification.rs` holds the same element sets to the same
//! reference, but in a workspace build: there `anise`'s `nalgebra`, `proptest` and `criterion` turn
//! on `num-traits/std`. The `sgp4` crate calls `num_traits::Float::sin`, `cos`, `atan2`, `powf` and
//! `FloatCore::powi`, and num-traits chooses its `impl Float for f64` by its own features: under
//! `std` it forwards to `std`'s methods, the platform's C library, and only without `std` does its
//! `libm` feature route them to `libm` (num-traits 0.2.19, `float_impl_std!`/`float_impl_libm!`).
//! `spacelab-capi` has no dev-dependencies, so `cargo test -p spacelab-capi --test sgp4_ver`
//! resolves the crate graph `cargo build -p spacelab-capi` ships, where num-traits has no `std` and
//! every elementary function is `libm`'s. The fast workflow runs it that way, after checking with
//! `cargo tree` that `num-traits/std` is not in that graph.
//!
//! The reference is `python-sgp4` on Vallado's C++, as in the Rust test, with its tolerances. A
//! verification set whose checksum is wrong is refused by `sl_sgp4_open`, which checks it, so the
//! count of compared states is pinned here rather than shared with the Rust test.

#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "a test fails loudly on a fixture or a case that does not hold"
)]
#![expect(
    unsafe_code,
    reason = "these tests call the C ABI, whose entry points are `unsafe extern \"C\"`"
)]

use std::collections::HashMap;
use std::ffi::CString;

use spacelab_capi::{
    SL_OK, SlSgp4, SlState, SlVec3, sl_sgp4_close, sl_sgp4_open, sl_sgp4_propagate_at,
};

const CASES: &str = include_str!("../../spacelab-sgp4/tests/fixtures/sgp4_ver_tle.txt");
const STATES: &str = include_str!("../../spacelab-sgp4/tests/fixtures/sgp4_ver_states.csv");

/// Position agreement, metres: `sgp4_verification.rs`'s bound.
const TOL_POSITION_M: f64 = 1e-3;
/// Velocity agreement, metres per second: `sgp4_verification.rs`'s bound.
const TOL_VELOCITY_MS: f64 = 1e-6;

fn distance(a: SlVec3, b: [f64; 3]) -> f64 {
    let d = [a.x - b[0], a.y - b[1], a.z - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

#[test]
fn the_c_library_reproduces_sgp4_ver_everywhere_both_answer() {
    let mut handles: HashMap<u32, *mut SlSgp4> = HashMap::new();
    let mut refused_at_open = 0;
    for line in CASES
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split('|').collect();
        let norad: u32 = f[1][2..7].trim().parse().expect("a catalogue number");
        let (l1, l2) = (CString::new(f[0]).unwrap(), CString::new(f[1]).unwrap());
        let mut sat: *mut SlSgp4 = core::ptr::null_mut();
        // SAFETY: both lines are NUL-terminated and `sat` is writable for one pointer.
        if unsafe { sl_sgp4_open(l1.as_ptr(), l2.as_ptr(), &raw mut sat) } == SL_OK {
            handles.insert(norad, sat);
        } else {
            refused_at_open += 1;
        }
    }

    let (mut agreed, mut both_refused, mut we_refused, mut they_refused) = (0, 0, 0, 0);
    let (mut worst_r, mut worst_v) = (0.0_f64, 0.0_f64);
    // FNV-1a over every compared state's bits: equal with and without a perturbed glibc when SGP4
    // runs on `libm`, which is how the route was shown on Linux.
    let mut fingerprint = 0xcbf2_9ce4_8422_2325_u64;
    for line in STATES.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        let norad: u32 = f[0].parse().unwrap();
        let minutes: f64 = f[1].parse().unwrap();
        let reference_error: i32 = f[2].parse().unwrap();
        let Some(&sat) = handles.get(&norad) else {
            continue;
        };
        let mut state = SlState {
            position: SlVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            velocity: SlVec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        };
        // SAFETY: `sat` is a live handle and `state` is writable.
        let status = unsafe { sl_sgp4_propagate_at(sat, minutes, &raw mut state) };
        match (status == SL_OK, reference_error == 0) {
            (true, true) => {
                let km = |i: usize| -> f64 { f[i].parse::<f64>().unwrap() * 1000.0 };
                let dr = distance(state.position, [km(3), km(4), km(5)]);
                let dv = distance(state.velocity, [km(6), km(7), km(8)]);
                assert!(
                    dr < TOL_POSITION_M,
                    "sat {norad} at {minutes} min: {dr:.3e} m"
                );
                assert!(
                    dv < TOL_VELOCITY_MS,
                    "sat {norad} at {minutes} min: {dv:.3e} m/s"
                );
                worst_r = worst_r.max(dr);
                worst_v = worst_v.max(dv);
                for v in [state.position, state.velocity] {
                    for x in [v.x, v.y, v.z] {
                        fingerprint = (fingerprint ^ x.to_bits()).wrapping_mul(0x0100_0000_01b3);
                    }
                }
                agreed += 1;
            }
            (false, true) => we_refused += 1,
            (false, false) => both_refused += 1,
            (true, false) => they_refused += 1,
        }
    }
    for sat in handles.into_values() {
        // SAFETY: each handle came from `sl_sgp4_open` and is closed once.
        unsafe { sl_sgp4_close(sat) };
    }

    println!(
        "sgp4-ver through the C ABI: {agreed} states agree (worst {worst_r:.2e} m, {worst_v:.2e} m/s), \
         {both_refused} both refused, {refused_at_open} sets refused at open; bits {fingerprint:016x}"
    );
    assert_eq!(they_refused, 0, "an orbit where the reference refused one");
    assert_eq!(we_refused, 0, "a refusal where the reference answered");
    assert_eq!(
        (agreed, both_refused, refused_at_open),
        (727, 66, 3),
        "the counted set"
    );
}
