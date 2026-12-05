//! Earth-orientation parameters, as published by the IERS.
//!
//! The Earth is not a clock and its pole is not fixed. Turning a celestial frame
//! into a terrestrial one needs three measured quantities that no theory supplies:
//! the position of the pole (`xp`, `yp`), and how far the planet's rotation has
//! drifted from atomic time (`ΔUT1`). They are observed, published daily, and
//! predicted a year ahead with rapidly decaying confidence.
//!
//! # Two things this crate refuses to do quietly
//!
//! **Predicted values are not final values.** A `ΔUT1` predicted a month ahead
//! carries millisecond error, which is metres of longitude. [`EopQuality`] is part
//! of every sample and every interpolation result, so the distinction cannot be
//! lost by accident.
//!
//! **Bulletin B is preferred over Bulletin A when it exists.** `finals2000A`
//! carries both: the rapid service (columns 17–134) and the final combined
//! solution (columns 135–185). Most implementations read only the first. Before
//! 2000 the two disagree by tens of milliarcseconds.
//!
//! **The frame is read, not assumed.** `finals2000A` has no header, so it cannot say which ITRF
//! its pole coordinates are in. The IERS EOP 20 C04 series can, on its second line, and
//! [`EopSeries::parse_c04`] reads it into [`EopSeries::frame`]: an orbit product's frame is then
//! checked against the chain's with `ReferenceFrame::agrees_with` rather than stated in prose.
//!
//! # Interpolation and sub-daily corrections
//!
//! The daily series is interpolated with four-point Lagrange, as the IERS Conventions
//! prescribe (a `ΔUT1` leap-second step is undone first so it is never smeared across the
//! window). On top of that, the Conventions add diurnal and semidiurnal corrections for ocean
//! tides and lunisolar libration (`ortho_eop`, `pmsdnut2`, `utlibr`). These live in
//! [`subdaily`] and are exposed as [`subdaily_correction`] — a caller with better-than-mas
//! inputs adds them to the interpolated [`Eop`]; for TLE-scale work they are far below the
//! input error and can be ignored.
//!
//! # Example
//!
//! ```
//! use spacelab_eop::{EopQuality, EopSeries};
//!
//! // Two days of IERS finals2000A, from crates/spacelab-eop/tests/fixtures/finals2000A_excerpt.txt.
//! let text = concat!(
//!     "991231 51543.00 I  0.042976 0.000090  0.378161 0.000108  I 0.3564680 0.0000093  1.0504 0.0070  I    -0.130    0.315    -0.182    0.298   .042860   .377980   .3564530    -0.260    -0.096\n",
//!     " 0 1 1 51544.00 I  0.043301 0.000092  0.377867 0.000099  I 0.3554779 0.0000099  0.9333 0.0076  I    -0.135    0.315    -0.204    0.298   .043190   .377700   .3554990    -0.252    -0.119\n",
//! );
//! let series = EopSeries::parse_finals2000a(text)?;
//! // On a tabulated day the series returns that row, Bulletin B first: UT1 − UTC = 0.3554990 s.
//! let day = series.at_mjd(51_544.0)?;
//! assert_eq!(day.dut1_seconds, 0.355_499_0);
//! assert_eq!(day.quality, EopQuality::Final);
//! // With no four-day window it interpolates linearly, so at noon it gives the mean of the two.
//! let noon = series.at_mjd(51_543.5)?;
//! assert!((noon.dut1_seconds - (0.356_453_0 + 0.355_499_0) / 2.0).abs() < 1e-15);
//! Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]

mod c04;
mod finals;
pub mod subdaily;
mod subdaily_tables;

pub use finals::{Eop, EopError, EopQuality, EopSample, EopSeries};
pub use subdaily::{SubdailyCorrection, subdaily_correction};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
