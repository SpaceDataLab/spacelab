//! How close an SGP4 access edge of a bridge reference is held where the reference's bits are not
//! the platform's (Ф34.O). Included by `bridge_access_reference.rs` and `bridge_access_zone.rs`
//! here and by `access.rs` and `zone.rs` in `crates/spacelab-capi/tests`.
//!
//! # Why the bits move
//!
//! `fixtures/bridge_access_reference.tsv` and `fixtures/bridge_access_zone_reference.tsv` were
//! written on Linux with glibc, and x86-64 and arm64 reproduce them to the bit. SGP4 is the `sgp4`
//! crate, which calls `num_traits::Float::sin`, `cos`, `atan2` and `powf` and `FloatCore::powi`.
//! num-traits chooses its `impl Float for f64` by its own features: under `std`, which a workspace
//! build unifies in from `anise`'s `nalgebra`, `criterion` and `proptest`, they forward to `std`'s
//! `f64` methods, the platform's C library, and only without `std` does its `libm` feature route
//! them to `libm` (num-traits 0.2.19, `float_impl_std!` and `float_impl_libm!`). The UCRT and
//! Apple's libm round some of those calls differently in the last bit, so there the edges move by
//! tens of ulps, until `sgp4` calls `libm`'s functions by name. The zone reference's tables reach
//! no SGP4, and their windows stay exact everywhere.
//!
//! # The bound
//!
//! Each edge is an end of the Brent bracket `[lo, hi]` across which the run's own `g` changes sign,
//! with `hi − lo ≤ tol + 4ε|t|` (`spacelab_coverage::Bracket`). Let `G` be `g` on SGP4's
//! exact-arithmetic trajectory, with `|Ġ| ≥ m` about the edge, and let the run's `g` be within `δ`
//! of `G`. At a rising edge `g(lo) < 0 ≤ g(hi)`, so `G(lo) < δ` and `G(hi) > −δ`: `lo` is below
//! `r + δ/m` and `hi` above `r − δ/m` for the root `r` of `G`, and the edge, inside a bracket no
//! wider than `tol + 4ε|t|`, is within `tol + 4ε|t| + δ/m` of `r`; a setting edge alike. Two runs on
//! two arithmetics therefore put an edge within `2(tol + 4ε|t|) + (δ₁ + δ₂)/m` of each other.
//!
//! * `δ`. A station's `g` is `(1 + |sin ε_min|)`-Lipschitz in the satellite's ITRF position, its
//!   gradient being `ẑ − sin ε_min·d̂`; a zone's `g` has the sign of its `H`, which is as well
//!   (`spacelab::access`), and its search decides that sign to `ON_EDGE_M·|d|/h`, micrometres. The
//!   frame chain is `libm`'s on every platform. `sgp4_verification.rs` holds SGP4 within 1 mm of
//!   Vallado's C++ at the 727 SGP4-VER states, and passed on Linux, Windows and macOS on
//!   2026-12-07, so each run is taken to be within [`POSITION_M`] of the trajectory: tested at those
//!   states, a hypothesis (H-arith) at an edge's instant. Then `δ₁ + δ₂ ≤ 2·2·POSITION_M`, the
//!   factor 2 over `1 + |sin ε_min| ≤ 1.18` (masks up to 10°) covering the search's micrometres.
//! * `m`. Every SGP4 edge in both references rises or falls faster than [`SLOPE_FLOOR`]. The bridge
//!   tests hold [`slope`], `g`'s difference quotient across ±[`SLOPE_STEP`], above twice the floor
//!   at every edge, and a zone's `g`, no larger than `H` and of its sign, has a quotient no larger
//!   than `H`'s. The quotient is `|Ġ|` somewhere in the step, so `|Ġ|` stays above the floor across
//!   it unless `|G̈|` passed 5·10⁴ m/s²; for these orbits it is tens of m/s². The slowest edges are
//!   842 m/s at a station and 404 m/s at a zone.
//!
//! So [`edge_bound`] is `2(tol + 4ε|t|)` plus 4 mm over 100 m/s, 240 µs at the references'
//! 100 µs `tol`. The platforms run of 2026-12-07 moved the first scan of each reference by at most
//! 2.5e-10 s (access) and 8.0e-11 s (zone) on Windows, 5.2e-10 s and 1.6e-10 s on macOS (the logs
//! show no other scan); a glibc moved by one ulp on half its results (an `LD_PRELOAD` shim, Linux)
//! moved every scan by at most 1.7e-9 s and 5.6e-10 s. Each is under 10⁻⁵ of the bound.
//!
//! # Where each test runs
//!
//! The tests to the bit run on `all(target_os = "linux", target_env = "gnu")`: glibc wrote the
//! references, and it is the only C library they were reproduced on; musl, the UCRT, Apple's libm
//! and the BSDs' are other implementations. They also need `num-traits/std` in the build, which
//! every workspace build and `cargo test -p spacelab` have; `cargo test -p spacelab-capi` alone has
//! num-traits without `std`, runs SGP4 on `libm`, and holds only the bounded tests. Those run on
//! every platform, Linux included, so they are not dead where the exact ones decide.

#![allow(dead_code)]

/// How far one run's SGP4 position is taken to be from the trajectory, m: SGP4-VER's bound.
pub const POSITION_M: f64 = 1e-3;

/// The least `|ġ|` at an SGP4 edge of either reference, m/s.
pub const SLOPE_FLOOR: f64 = 100.0;

/// The half-width of the difference quotient [`slope`] takes, s.
pub const SLOPE_STEP: f64 = 1e-3;

/// How far an edge at `t` of a scan refined to `tol` may move between two arithmetics, s.
pub fn edge_bound(tol: f64, t: f64) -> f64 {
    2.0 * (tol + 4.0 * f64::EPSILON * t.abs()) + 4.0 * POSITION_M / SLOPE_FLOOR
}

/// `|g(t + h) − g(t − h)| / 2h` at `h` = [`SLOPE_STEP`].
pub fn slope(g: impl Fn(f64) -> f64, t: f64) -> f64 {
    (g(t + SLOPE_STEP) - g(t - SLOPE_STEP)).abs() / (2.0 * SLOPE_STEP)
}

fn f64_of(hex: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(hex, 16).expect("16 hex digits"))
}

/// The edges held to [`edge_bound`] so far, the largest move and the largest share of its bound.
#[derive(Debug, Default)]
pub struct Agreement {
    pub edges: usize,
    pub worst_s: f64,
    pub worst_share: f64,
}

impl Agreement {
    /// Whether `have` is within [`edge_bound`] of the reference's `want`.
    pub fn edge(&mut self, want: f64, have: f64, tol: f64) -> bool {
        let moved = (have - want).abs();
        self.edges += 1;
        self.worst_s = self.worst_s.max(moved);
        self.worst_share = self.worst_share.max(moved / edge_bound(tol, want));
        moved <= edge_bound(tol, want)
    }

    /// Hold a scan's windows `have` to the reference's `want`, both `(index, rise bits, set bits)`:
    /// the same windows in the same order, every edge within [`edge_bound`].
    pub fn windows(
        &mut self,
        want: &[(usize, u64, u64)],
        have: &[(usize, u64, u64)],
        tol: f64,
    ) -> bool {
        want.len() == have.len()
            && want.iter().zip(have).all(|(w, h)| {
                w.0 == h.0
                    && self.edge(f64::from_bits(w.1), f64::from_bits(h.1), tol)
                    && self.edge(f64::from_bits(w.2), f64::from_bits(h.2), tol)
            })
    }
}

/// A reference's text `have` against the Rust API's `want`: every row the same text but the
/// windows of an SGP4 scan, whose edges are held to [`edge_bound`]. The row kinds are both
/// references': `scan` (every scan an SGP4 one, its `tol` the 14th field), and `sgp4` or `table`
/// (`tol` the 5th).
pub fn compare(have: &str, want: &str) -> Result<Agreement, String> {
    let (have, want): (Vec<&str>, Vec<&str>) = (have.lines().collect(), want.lines().collect());
    if have.len() != want.len() {
        return Err(format!(
            "{} rows against the API's {}",
            have.len(),
            want.len()
        ));
    }
    let mut agreement = Agreement::default();
    let mut sgp4_tol = None;
    for (row, (h, w)) in have.iter().zip(&want).enumerate() {
        let (fh, fw): (Vec<&str>, Vec<&str>) = (h.split('\t').collect(), w.split('\t').collect());
        match fw[0] {
            "scan" => sgp4_tol = Some(f64_of(fw[13])),
            "sgp4" => sgp4_tol = Some(f64_of(fw[4])),
            "table" => sgp4_tol = None,
            _ => {}
        }
        let held = match (sgp4_tol, fw[0]) {
            (Some(tol), "window") => {
                fh.len() == 5
                    && fh[..3] == fw[..3]
                    && agreement.edge(f64_of(fw[3]), f64_of(fh[3]), tol)
                    && agreement.edge(f64_of(fw[4]), f64_of(fh[4]), tol)
            }
            _ => h == w,
        };
        if !held {
            return Err(format!("row {}: {h:?} is not the API's {w:?}", row + 1));
        }
    }
    Ok(agreement)
}
