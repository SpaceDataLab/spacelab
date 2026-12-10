//! Lifetime screening against the disposal rules: King-Hele's averaged decay, the solar-cycle sweep
//! of ESA's standard, the rules as typed data, and a verdict that is a screening and never a
//! certificate.
//!
//! [`crate::lifetime`] predicts one decay under one atmosphere, and [`crate::lifetime_drivers`] gives it
//! the real ones: NRLMSISE-00, and SDTM-1 inside its envelope. This module turns that into the answer
//! a disposal plan asks for. Four parts:
//!
//! * **King-Hele's averaged equations.** [`king_hele_rates`] is the orbit-averaged decay of `a` and
//!   `e` through a static exponential atmosphere, in the Bessel-function form, to second order in
//!   `e`, with a certified bound on the truncation. [`semi_analytic_lifetime`] integrates them. It is
//!   the fast route and the check on the slow one, not a replacement for it.
//! * **The solar-cycle sweep.** [`cycle_start_epochs`] and [`solar_cycle_sweep`] move the start
//!   through a cycle, and [`assessment_percentile`] reads the percentile ESA's standard asks for.
//! * **The rules.** [`Rule`] records hold each limit with its clause, document, date and status, read
//!   from the public texts. [`RULES`] lists them.
//! * **The verdict.** [`screen`] judges a [`LifetimeInterval`] against a rule by its conservative end
//!   (rule 13 of plan 18 §1.4). [`screen_ensemble`] does it for a sweep. The answer is a
//!   [`ScreeningVerdict`], and every rendering of it says "screening".
//!
//! # ESA ESSB-ST-U-007, clause 6.2 f–g
//!
//! *ESA Space Debris Mitigation Requirements*, ESSB-ST-U-007 Issue 1 Revision 0, 30/10/2023, status
//! Approved (<https://technology.esa.int/upload/media/DGHKMZ_6542582e18e33.pdf>, read 2026-12-10),
//! page 56–57:
//!
//! > f. The orbit lifetime of a space object shall be assessed probabilistically, including at least
//! > the variability by moving the starting point through a full solar cycle.
//! >
//! > NOTE 1 A solar cycle lasts an average 11 years. Depending on when the orbital lifetime
//! > assessment is started in the solar cycle, a large variability can be observed due to the
//! > associated atmospheric density.
//! >
//! > g. For the orbit lifetime assessment, the following percentile shall be used:
//! > 1) 50th percentile for orbit with eccentricity below 0,3 at end of life
//! > 2) 90th percentile for orbit after with eccentricity above 0,3 at end of life
//!
//! The text leaves an eccentricity of exactly 0.3 to neither case. [`assessment_percentile`] puts it
//! with the 90th percentile, the larger lifetime and the harder pass.
//!
//! # What a verdict here is not
//!
//! D-48: screening and an input deck, never a certificate. ISO 24113:2023 and ISO 27852:2024 were not
//! read, and none of their clauses is implemented. The interval is the split-conformal window of
//! Ф23.F (`docs/verification.md` §10.37): the point lifetime times `exp(±r)`, `r` a
//! [`crate::lifetime_drivers::conformal_radius`]. That radius was calibrated at leads of 7 to
//! 1 095 days on the error of an ensemble median. A disposal rule asks about 5 and 25 years, and at
//! the 90th percentile as well; a radius used there is the caller's assumption, not a measured
//! coverage (`docs/limitations.md#lim-lifetime-screening`).
//!
//! # Gates
//!
//! `derivations/lifetime_king_hele.mac` derives the averaged rates from Gauss's equations and the
//! truncation bound (30 identities, G2); `derivations/lifetime_king_hele.gp` holds the shipped rates
//! to the King-Hele values at 60 digits and the exact averages inside the bound. The tests:
//! `king_hele_rates_are_their_closed_form_at_sixty_digits` (G2),
//! `the_truncation_error_is_inside_its_certified_bound` (G2),
//! `a_circular_semi_analytic_decay_is_the_exact_erfi_solution` (G3),
//! `the_sweep_of_a_toy_cycle_is_its_exact_solution_member_by_member` (G3),
//! `a_verdict_judges_the_conservative_end_of_the_interval` (rule 13). Two support only:
//! `the_semi_analytic_decay_follows_a_cowell_propagation_with_drag` (S1) and
//! `king_hele_agrees_with_the_dsst_drag_quadrature_within_the_bound` (S1).
//!
//! # Example
//!
//! A circular orbit (`e = 0`) decays at the circular rate `−ρ·B·√(µa)`, and the verdict reads the
//! conservative end: a window from 3 to 6 years passes no 5-year rule and fails none.
//!
//! ```
//! use spacelab_propagation::lifetime::circular_decay_rate;
//! use spacelab_propagation::lifetime_screening::{
//!     ESA_LEO_CLEARANCE, LifetimeInterval, ScreeningVerdict, Undetermined, king_hele_rates, screen,
//! };
//!
//! let (a, rho, b, mu) = (6.778e6, 3.0e-12, 0.044, 3.986_004_415e14);
//! let rates = king_hele_rates(a, 0.0, rho, 60.0e3, b, mu).unwrap();
//! assert_eq!(rates.semi_major_axis, circular_decay_rate(a, rho, b, mu).unwrap());
//! assert_eq!(rates.eccentricity, 0.0);
//!
//! let year = 365.25 * 86_400.0;
//! let straddling = LifetimeInterval::new(3.0 * year, 6.0 * year).unwrap();
//! assert_eq!(
//!     screen(&ESA_LEO_CLEARANCE, &straddling),
//!     ScreeningVerdict::Undetermined(Undetermined::Straddles)
//! );
//! ```

use alloc::vec::Vec;

use crate::dop853::Dop853Dense;
use crate::driver::{Controls, IntegrationError, Trajectory, integrate_dop853};
use crate::forces::ExponentialAtmosphere;
use crate::lifetime::{
    DecayAtmosphere, DecayModel, Lifetime, LifetimeEnsemble, LifetimeError, ensemble_lifetime,
    smoother_step,
};
use crate::{DynamicalSystem, Tolerance};

const SECONDS_PER_DAY: f64 = 86_400.0;

/// The largest eccentricity [`king_hele_rates`] takes: its truncation bound is proved for
/// `|e cos E| ≤ 1/5` (`derivations/lifetime_king_hele.mac`).
pub const KING_HELE_MAX_ECCENTRICITY: f64 = 0.2;

/// The largest `c = ae/H` [`king_hele_rates`] takes: `e^{−c}` stays a normal double to `c ≈ 708`,
/// and the scaled series starts from it.
pub const KING_HELE_MAX_EXPONENT: f64 = 700.0;

/// Upper bound on the remainder constant of `(1+x)²/√(1−x²)` after `x²` on `|x| ≤ 1/5`:
/// `K_a = 75√6 − 365/2 = 1.21173…` (`derivations/lifetime_king_hele.mac`).
const K_A: f64 = 1.2118;

/// Upper bound on the remainder constant of `(1+x)/√(1−x²)` after `x²` on `|x| ≤ 1/5`:
/// `K_e = (125√6 − 305)/2 = 0.59311…` (`derivations/lifetime_king_hele.mac`).
const K_E: f64 = 0.5932;

/// A hard ceiling on the terms of one Bessel series. At `c = 700` the terms peak near `k = 350` and
/// the sum has converged a few hundred terms later, so the ceiling is never what stops it; it is
/// there so that nothing can loop.
const MAX_SERIES_TERMS: usize = 4_000;

/// How far below the re-entry altitude the averaged equations have stopped, m, as in
/// [`crate::lifetime`]: below it, so a state always crosses the threshold the caller tests.
const STOPS_BELOW: f64 = 1_000.0;

/// Why a screening input was refused. Each variant carries the value that was wrong.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ScreeningError {
    /// An argument of [`king_hele_rates`] is not positive and finite: the semi-major axis, the
    /// perigee density, the scale height, the ballistic coefficient and `µ`, in that order.
    RateArguments([f64; 5]),
    /// The eccentricity is outside `[0, KING_HELE_MAX_ECCENTRICITY]`, or not a number.
    Eccentricity(f64),
    /// `c = ae/H` is above [`KING_HELE_MAX_EXPONENT`].
    Exponent(f64),
    /// The horizon is not a positive, finite number of seconds.
    Horizon(f64),
    /// The bracketing tolerance is not a positive, finite number of seconds.
    Tolerance(f64),
    /// The averaged equations could not be integrated.
    Integration(IntegrationError),
    /// A conformal window needs a positive, finite point lifetime and a non-negative, finite radius,
    /// and a window a lower end at most its upper one.
    Interval([f64; 2]),
    /// The start epochs of a sweep need a finite first epoch, a positive, finite cycle and at least
    /// one start: the first epoch and the cycle.
    Sweep([f64; 2]),
    /// The eccentricity at end of life is not in `[0, 1)`.
    EndOfLifeEccentricity(f64),
}

impl core::fmt::Display for ScreeningError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RateArguments(p) => write!(
                f,
                "averaged decay needs a positive, finite axis, perigee density, scale height, ballistic coefficient and µ, got {p:?}"
            ),
            Self::Eccentricity(e) => write!(
                f,
                "eccentricity {e} is outside [0, {KING_HELE_MAX_ECCENTRICITY}], where the averaged rates are bounded"
            ),
            Self::Exponent(c) => {
                write!(f, "ae/H = {c} is above {KING_HELE_MAX_EXPONENT}")
            }
            Self::Horizon(h) => write!(f, "horizon {h} is not positive and finite"),
            Self::Tolerance(t) => write!(f, "tolerance {t} is not positive and finite"),
            Self::Integration(e) => write!(f, "the averaged decay could not be integrated: {e:?}"),
            Self::Interval(p) => write!(f, "{p:?} is not a lifetime window"),
            Self::Sweep(p) => write!(
                f,
                "a sweep needs a finite first epoch, a positive cycle and one start at least, got {p:?}"
            ),
            Self::EndOfLifeEccentricity(e) => {
                write!(f, "end-of-life eccentricity {e} is not in [0, 1)")
            }
        }
    }
}

impl core::error::Error for ScreeningError {}

/// The orbit-averaged decay rates of [`king_hele_rates`], with their truncation bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KingHeleRates {
    /// `⟨da/dt⟩`, m/s.
    pub semi_major_axis: f64,
    /// `⟨de/dt⟩`, 1/s.
    pub eccentricity: f64,
    /// The exact average differs from [`Self::semi_major_axis`] by at most this fraction of it:
    /// `K_a·e³`, `K_a = 1.2118`.
    pub semi_major_axis_bound: f64,
    /// The exact average differs from [`Self::eccentricity`] by at most this fraction of it:
    /// `2·K_e·e²`, `K_e = 0.5932`.
    pub eccentricity_bound: f64,
}

/// King-Hele's orbit-averaged decay of an orbit of semi-major axis `semi_major_axis` (m) and
/// eccentricity `eccentricity`, through a static, non-rotating, spherically symmetric exponential
/// atmosphere of density `perigee_density` (kg/m³) at the perigee radius `a(1 − e)` and scale height
/// `scale_height` (m), for a ballistic coefficient `B = C_D·S/m` (m²/kg) and gravitational parameter
/// `mu` (m³/s²).
///
/// With `c = ae/H` and `Iₙ` the modified Bessel functions,
///
/// ```text
/// ⟨da/dt⟩ = −B √(µa) ρ_p e^{−c} [I₀ + 2e I₁ + ¾e² (I₀ + I₂)]
/// ⟨de/dt⟩ = −B √(µ/a) ρ_p e^{−c} (1 − e²) [I₁ + ½e (I₀ + I₂) + ⅛e² (3I₁ + I₃)]
/// ```
///
/// derived from Gauss's equations in `derivations/lifetime_king_hele.mac`, where the `de/dt`
/// bracket times `1 − e²` is shown to be King-Hele's printed `I₁ + ½e(I₀ + I₂) − ⅛e²(5I₁ − I₃)`
/// through `e²`. At `e = 0` it is [`crate::lifetime::circular_decay_rate`] exactly.
///
/// The truncation after `e²` is bounded, not estimated: the exact averages lie within
/// [`KingHeleRates::semi_major_axis_bound`] and [`KingHeleRates::eccentricity_bound`] of these. A
/// co-rotating atmosphere is overtaken more slowly: at perigee the relative speed is smaller by about
/// `r_p ω cos i / v_p`, 6 % in LEO at `i = 0`, and a caller who wants it scales `B` by the square of
/// what is left; the bound does not cover that approximation.
///
/// The scaled `e^{−c}Iₙ(c)` are summed from their power series, whose terms are all positive, so
/// the sum is accurate to a few times the number of terms in units of the last place. Against 60
/// digits at seven points from `c = 0` to `c = 320` the rates are within `1.2e-15` relative
/// (`king_hele_rates_are_their_closed_form_at_sixty_digits`).
///
/// # Errors
///
/// [`ScreeningError::RateArguments`] unless `semi_major_axis`, `perigee_density`, `scale_height`,
/// `ballistic_coefficient` and `mu` are positive and finite; [`ScreeningError::Eccentricity`] for an
/// eccentricity outside `[0, KING_HELE_MAX_ECCENTRICITY]`; [`ScreeningError::Exponent`] for
/// `ae/H > KING_HELE_MAX_EXPONENT`.
pub fn king_hele_rates(
    semi_major_axis: f64,
    eccentricity: f64,
    perigee_density: f64,
    scale_height: f64,
    ballistic_coefficient: f64,
    mu: f64,
) -> Result<KingHeleRates, ScreeningError> {
    let args = [
        semi_major_axis,
        perigee_density,
        scale_height,
        ballistic_coefficient,
        mu,
    ];
    if !args.iter().all(|x| x.is_finite() && *x > 0.0) {
        return Err(ScreeningError::RateArguments(args));
    }
    let e = eccentricity;
    if !(0.0..=KING_HELE_MAX_ECCENTRICITY).contains(&e) {
        return Err(ScreeningError::Eccentricity(e));
    }
    let c = semi_major_axis * e / scale_height;
    if c > KING_HELE_MAX_EXPONENT {
        return Err(ScreeningError::Exponent(c));
    }
    let [i0, i1, i2, i3] = scaled_bessel_i(c);
    let e2 = e * e;
    let drag = ballistic_coefficient * perigee_density;
    let semi_major_axis_rate =
        -drag * libm::sqrt(mu * semi_major_axis) * (i0 + 2.0 * e * i1 + 0.75 * e2 * (i0 + i2));
    let eccentricity_rate = -drag
        * libm::sqrt(mu / semi_major_axis)
        * (1.0 - e2)
        * (i1 + 0.5 * e * (i0 + i2) + 0.125 * e2 * (3.0 * i1 + i3));
    Ok(KingHeleRates {
        semi_major_axis: semi_major_axis_rate,
        eccentricity: eccentricity_rate,
        semi_major_axis_bound: K_A * e2 * e,
        eccentricity_bound: 2.0 * K_E * e2,
    })
}

/// `e^{−c}·Iₙ(c)` for `n = 0..=3`, `0 ≤ c ≤ KING_HELE_MAX_EXPONENT`, from
/// `Iₙ(c) = Σₖ (c/2)^{2k+n} / (k!(k+n)!)`.
///
/// The scale is applied to the first term, so nothing overflows. Every term is positive, so the
/// loop stops once a term no longer moves the sum, `term ≤ sum·2⁻⁵⁴`; while the terms still grow,
/// `sum ≤ (k+1)·term` keeps that from firing early.
fn scaled_bessel_i(c: f64) -> [f64; 4] {
    let q = 0.25 * c * c;
    let mut lead = libm::exp(-c);
    let mut out = [0.0; 4];
    for (n, slot) in out.iter_mut().enumerate() {
        if n > 0 {
            lead *= 0.5 * c / small(n);
        }
        let mut term = lead;
        let mut sum = term;
        let mut k = 0;
        while term > sum * f64::EPSILON * 0.5 && k < MAX_SERIES_TERMS {
            k += 1;
            term *= q / (small(k) * small(k + n));
            sum += term;
        }
        *slot = sum;
    }
    out
}

/// A count far below 2⁵³, so it converts exactly.
#[expect(
    clippy::cast_precision_loss,
    reason = "a term index, at most MAX_SERIES_TERMS + 3"
)]
const fn small(n: usize) -> f64 {
    n as f64
}

/// The atmosphere the averaged equations read: the density at the perigee radius and the scale
/// height there, `t` seconds after the initial epoch.
pub trait PerigeeDensity {
    /// `(ρ_p, H)` at `perigee_radius` (m), in kg/m³ and m.
    fn perigee_density(&self, t: f64, perigee_radius: f64) -> (f64, f64);
}

impl PerigeeDensity for ExponentialAtmosphere {
    fn perigee_density(&self, _t: f64, perigee_radius: f64) -> (f64, f64) {
        let altitude = perigee_radius - self.earth_radius;
        let density = self.reference_density
            * libm::exp(-(altitude - self.reference_altitude) / self.scale_height);
        (density, self.scale_height)
    }
}

/// What [`semi_analytic_lifetime`] decays: the spacecraft's ballistic coefficient and the body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemiAnalyticModel {
    /// `B = C_D·S/m`, m²/kg.
    pub ballistic_coefficient: f64,
    /// `µ`, m³/s².
    pub mu: f64,
    /// The spherical radius perigee altitude is measured from, m.
    pub body_radius: f64,
    /// The perigee altitude at which the object counts as re-entered, m:
    /// [`crate::lifetime::DEFAULT_REENTRY_ALTITUDE`] as a rule.
    pub reentry_altitude: f64,
}

/// The averaged equations as an ODE in `[a, k]`, `e = |k|`.
///
/// `k` is the eccentricity with a sign: a negative `k` is the same orbit with its perigee turned
/// half a circle, and `k̇ = sign(k)·ė(|k|)` is smooth through 0 because `ė` vanishes there like `e`.
/// An integrator stage that overshoots `e = 0` therefore lands on a valid orbit, not on a refusal.
struct KingHeleSystem<'a, P> {
    model: &'a SemiAnalyticModel,
    atmosphere: &'a P,
}

impl<P: PerigeeDensity> KingHeleSystem<'_, P> {
    fn perigee_altitude(&self, y: &[f64; 2]) -> f64 {
        y[0] * (1.0 - y[1].abs()) - self.model.body_radius
    }
}

impl<P: PerigeeDensity> DynamicalSystem<2> for KingHeleSystem<'_, P> {
    fn derivative(&self, t: f64, y: &[f64; 2], dydt: &mut [f64; 2]) {
        let altitude = self.perigee_altitude(y);
        // Past the threshold the equations stop, smoothly, as `crate::lifetime`'s do.
        let weight = smoother_step((altitude - self.model.reentry_altitude) / STOPS_BELOW + 1.0);
        if weight == 0.0 {
            *dydt = [0.0; 2];
            return;
        }
        let [a, k] = *y;
        let (density, scale_height) = self.atmosphere.perigee_density(t, a * (1.0 - k.abs()));
        // A state the rates refuse is a step for the driver to reject: NaN is how it reads one.
        *dydt = king_hele_rates(
            a,
            k.abs(),
            density,
            scale_height,
            self.model.ballistic_coefficient,
            self.model.mu,
        )
        .map_or([f64::NAN; 2], |rates| {
            [
                weight * rates.semi_major_axis,
                weight
                    * if k < 0.0 {
                        -rates.eccentricity
                    } else {
                        rates.eccentricity
                    },
            ]
        });
    }
}

/// Integrate the averaged equations from `(a, e)` at `t = 0` to `to`, after checking the arguments
/// and the initial state.
fn averaged_run<P: PerigeeDensity>(
    system: &KingHeleSystem<'_, P>,
    semi_major_axis: f64,
    eccentricity: f64,
    to: f64,
) -> Result<Trajectory<2, Dop853Dense<2>>, ScreeningError> {
    if !to.is_finite() || to <= 0.0 {
        return Err(ScreeningError::Horizon(to));
    }
    let (density, scale_height) = system
        .atmosphere
        .perigee_density(0.0, semi_major_axis * (1.0 - eccentricity));
    king_hele_rates(
        semi_major_axis,
        eccentricity,
        density,
        scale_height,
        system.model.ballistic_coefficient,
        system.model.mu,
    )?;
    let controls = Controls::new(Tolerance::new(1e-14, 1e-12), 1e-6);
    integrate_dop853(
        system,
        0.0,
        &[semi_major_axis, eccentricity],
        to,
        60.0,
        controls,
    )
    .map_err(ScreeningError::Integration)
}

/// The mean `(a, e)` at `to` seconds under King-Hele's averaged equations, from `(a₀, e₀)` at
/// `t = 0`. An orbit whose perigee has fallen past [`SemiAnalyticModel::reentry_altitude`] stays
/// where it stopped, just below it.
///
/// # Errors
///
/// [`ScreeningError::Horizon`] for a `to` that is not positive and finite, [`king_hele_rates`]'s
/// errors for the initial state, [`ScreeningError::Integration`] when the run breaks down.
pub fn semi_analytic_propagate<P: PerigeeDensity>(
    model: &SemiAnalyticModel,
    atmosphere: &P,
    semi_major_axis: f64,
    eccentricity: f64,
    to: f64,
) -> Result<(f64, f64), ScreeningError> {
    let system = KingHeleSystem { model, atmosphere };
    let [a, k] = averaged_run(&system, semi_major_axis, eccentricity, to)?.final_state();
    Ok((a, k.abs()))
}

/// The most halvings a bracket can need: `f64::MAX` to the smallest subnormal is 2 098 doublings.
/// Counted, as in [`crate::lifetime`], so that no wrong operator can turn the loop into a hang.
const MAX_BISECTIONS: usize = 2_100;

/// The re-entry of an orbit `(a₀, e₀)` under King-Hele's averaged equations, seconds from `t = 0`.
///
/// One adaptive DOP853 run over `[0, horizon]` (tolerance `1e-12` relative), then the first step end
/// at or below [`SemiAnalyticModel::reentry_altitude`] is bisected on the dense output to
/// `tolerance` seconds. The result is [`Lifetime::Reentry`] or [`Lifetime::Survives`]; this route has
/// no [`Lifetime::Unresolved`], because a run that cannot be stepped is
/// [`ScreeningError::Integration`].
///
/// # Errors
///
/// [`ScreeningError::Horizon`] and [`ScreeningError::Tolerance`] for a value that is not positive
/// and finite; [`king_hele_rates`]'s errors for the initial state; [`ScreeningError::Integration`]
/// when the run breaks down, as it does for an eccentricity driven past
/// [`KING_HELE_MAX_ECCENTRICITY`].
pub fn semi_analytic_lifetime<P: PerigeeDensity>(
    model: &SemiAnalyticModel,
    atmosphere: &P,
    semi_major_axis: f64,
    eccentricity: f64,
    horizon: f64,
    tolerance: f64,
) -> Result<Lifetime, ScreeningError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(ScreeningError::Tolerance(tolerance));
    }
    let system = KingHeleSystem { model, atmosphere };
    let below = |altitude: f64| altitude <= model.reentry_altitude;
    let initial = system.perigee_altitude(&[semi_major_axis, eccentricity]);
    let run = averaged_run(&system, semi_major_axis, eccentricity, horizon)?;
    if below(initial) {
        return Ok(Lifetime::Reentry {
            seconds: 0.0,
            perigee_altitude: initial,
        });
    }
    let altitude_at = |t: f64| system.perigee_altitude(&run.eval(t));
    let mut low = 0.0;
    let Some(&end) = run.step_ends().iter().find(|&&t| {
        let crossed = below(altitude_at(t));
        if !crossed {
            low = t;
        }
        crossed
    }) else {
        return Ok(Lifetime::Survives {
            horizon,
            perigee_altitude: system.perigee_altitude(&run.final_state()),
        });
    };
    let mut high = end;
    for _ in 0..MAX_BISECTIONS {
        let mid = f64::midpoint(low, high);
        // A midpoint not strictly inside is the bracket exhausting `f64`: the honest stop.
        if high - low <= tolerance || mid <= low || mid >= high {
            break;
        }
        if below(altitude_at(mid)) {
            high = mid;
        } else {
            low = mid;
        }
    }
    Ok(Lifetime::Reentry {
        seconds: high,
        perigee_altitude: altitude_at(high),
    })
}

/// "A solar cycle lasts an average 11 years" (ESSB-ST-U-007 6.2 f NOTE 1), in seconds of 11 Julian
/// years. The standard gives no length beyond the note; the Julian year is this module's choice.
pub const SOLAR_CYCLE: f64 = 11.0 * 365.25 * SECONDS_PER_DAY;

/// `count` start epochs moved through one cycle: `first + j·cycle/count`, `j = 0..count`.
///
/// Evenly spaced and half-open, so that a sweep of `count` starts samples every phase of the cycle
/// once and the last start is not the first one again a cycle later.
///
/// # Errors
///
/// [`ScreeningError::Sweep`] for a `first` that is not finite, a `cycle` that is not positive and
/// finite, or no starts.
pub fn cycle_start_epochs(
    first: f64,
    cycle: f64,
    count: usize,
) -> Result<Vec<f64>, ScreeningError> {
    if !first.is_finite() || !cycle.is_finite() || cycle <= 0.0 || count == 0 {
        return Err(ScreeningError::Sweep([first, cycle]));
    }
    let step = cycle / small(count);
    Ok((0..count).map(|j| first + small(j) * step).collect())
}

/// The lifetime from each start epoch of a sweep: ESSB-ST-U-007 6.2 f, "moving the starting point
/// through a full solar cycle".
///
/// `atmosphere_at(start)` builds the atmosphere whose `t = 0` is that epoch: for the real ones, a
/// [`crate::lifetime_drivers::ScenarioAtmosphere`] with `epoch = start` under NRLMSISE-00 or SDTM-1
/// in its [`crate::lifetime_drivers::decay_envelope`]. The orbit, the spacecraft and the horizon are
/// the same for every member, so the spread is the Sun's alone.
///
/// # Errors
///
/// As [`crate::lifetime::ensemble_lifetime`]: the first member's [`LifetimeError`], with its index.
pub fn solar_cycle_sweep<A, F>(
    model: &DecayModel<'_>,
    atmosphere_at: F,
    starts: &[f64],
    initial: [f64; 6],
    horizon: f64,
    chunk: f64,
    tolerance: f64,
) -> Result<LifetimeEnsemble, (usize, LifetimeError)>
where
    A: DecayAtmosphere,
    F: Fn(f64) -> A,
{
    ensemble_lifetime(
        model,
        |i| atmosphere_at(starts[i]),
        starts.len(),
        initial,
        horizon,
        chunk,
        tolerance,
    )
}

/// The percentile ESSB-ST-U-007 6.2 g asks of a sweep: `0.5` below an end-of-life eccentricity of
/// 0.3, `0.9` at and above it.
///
/// At exactly 0.3 the clause says neither; the 90th percentile is taken there, because it is the
/// larger lifetime and so the harder test.
///
/// # Errors
///
/// [`ScreeningError::EndOfLifeEccentricity`] for an eccentricity outside `[0, 1)`.
pub fn assessment_percentile(eccentricity_at_end_of_life: f64) -> Result<f64, ScreeningError> {
    let e = eccentricity_at_end_of_life;
    if !(0.0..1.0).contains(&e) {
        return Err(ScreeningError::EndOfLifeEccentricity(e));
    }
    Ok(if e < 0.3 { 0.5 } else { 0.9 })
}

/// How binding a rule's text is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleStatus {
    /// A regulation or an approved standard in force for those it applies to.
    InForce,
    /// A guideline its authors recommend and nobody enforces as written.
    Guideline,
    /// A legislative proposal: not law.
    Proposed,
}

/// One lifetime limit as its text states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rule {
    /// A short name.
    pub name: &'static str,
    /// The document, with its edition.
    pub document: &'static str,
    /// The clause, and the clause's own words on the lifetime.
    pub clause: &'static str,
    /// When the text took its present form, ISO 8601, and what the date is.
    pub date: &'static str,
    /// How binding the text is.
    pub status: RuleStatus,
    /// The lifetime limit in years, or `None` where the text sets no number.
    pub limit_years: Option<u32>,
    /// Where the lifetime is counted from, in the text's words.
    pub counted_from: &'static str,
}

/// ESA's LEO clearance, lifetime part: under 5 years.
pub const ESA_LEO_CLEARANCE: Rule = Rule {
    name: "ESA LEO protected region clearance (lifetime part)",
    document: "ESA Space Debris Mitigation Requirements, ESSB-ST-U-007 Issue 1 Revision 0, https://technology.esa.int/upload/media/DGHKMZ_6542582e18e33.pdf",
    clause: "5.4.2.3 a.1: \"the orbit lifetime is less than 5 years\"; a.2, the cumulative collision probability below 10^-3, is not screened here",
    date: "2023-10-30, date of issue, status Approved",
    status: RuleStatus::InForce,
    limit_years: Some(5),
    counted_from: "the orbit injection epoch without recurrent manoeuvre capability, the end-of-life epoch with it",
};

/// ESA's clearance for an object that crosses LEO without operating in it: under 25 years.
pub const ESA_LEO_CROSSING: Rule = Rule {
    name: "ESA LEO protected region clearance, crossing objects (lifetime part)",
    document: "ESA Space Debris Mitigation Requirements, ESSB-ST-U-007 Issue 1 Revision 0, https://technology.esa.int/upload/media/DGHKMZ_6542582e18e33.pdf",
    clause: "5.4.2.3 b.3: \"the orbit lifetime starting from the epoch of first intersection with the LEO protected region is less than 25 years\"; b.1 (100 years after end of life) and b.2 are not screened here",
    date: "2023-10-30, date of issue, status Approved",
    status: RuleStatus::InForce,
    limit_years: Some(25),
    counted_from: "the epoch of first intersection with the LEO protected region",
};

/// IADC's post-mission disposal through LEO: at most 25 years.
pub const IADC_LEO_DISPOSAL: Rule = Rule {
    name: "IADC post-mission disposal through the LEO protected region",
    document: "IADC Space Debris Mitigation Guidelines, IADC-02-01 Rev. 4, as A/AC.105/C.1/2025/CRP.9, https://www.unoosa.org/res/oosadoc/data/documents/2025/aac_105c_12025crp/aac_105c_12025crp_9_0_html/AC105_C1_2025_CRP09E.pdf",
    clause: "5.3.2 (2): \"manoeuvre into a decay orbit with residual orbital lifetime limited to be as short as practicable and no more than a maximum of 25 years\"",
    date: "2025-01-16, revision 4 in the revision history",
    status: RuleStatus::Guideline,
    limit_years: Some(25),
    counted_from: "the end of normal operations (residual orbital lifetime)",
};

/// The FCC's five-year rule.
pub const FCC_FIVE_YEAR: Rule = Rule {
    name: "FCC five-year post-mission disposal rule",
    document: "47 CFR 25.283(e), adopted in the Orbital Debris Second Report and Order, FCC 22-74, IB Docket Nos. 18-313 and 22-271; effective date in 89 FR 65217, https://www.ecfr.gov/current/title-47/section-25.283",
    clause: "25.283(e): \"disposal must be completed as soon as practicable following end of mission, and no later than five years after the end of the mission\"",
    date: "2024-09-09, effective date (89 FR 65217); satellites launched after 2024-09-29 must comply, the end of the two-year grandfathering period from 2022-09-29",
    status: RuleStatus::InForce,
    limit_years: Some(5),
    counted_from: "the end of mission: when the spacecraft can no longer avoid collisions, or completes its primary mission if it never could",
};

/// The EU Space Act's LEO lifetime limit, as proposed: no number in the text.
pub const EU_SPACE_ACT_LEO: Rule = Rule {
    name: "EU Space Act, maximum orbital lifetime before re-entry for LEO",
    document: "Proposal for a Regulation on the safety, resilience and sustainability of space activities in the Union, COM(2025) 335 final, Annex V, as Council document 10935/25 ADD 1, https://data.consilium.europa.eu/doc/document/ST-10935-2025-ADD-1/en/pdf",
    clause: "Annex V 3.4.2: \"For LEO, the orbital lifetime, after the end of the mission, and before re-entry into the atmosphere, shall be limited in accordance with the requirements set out in the implementing act referred to in Article 70(3), point (c).\"",
    date: "2025-06-25, the Commission's proposal",
    status: RuleStatus::Proposed,
    limit_years: None,
    counted_from: "the end of the mission",
};

/// Every rule this module holds.
pub const RULES: [Rule; 5] = [
    ESA_LEO_CLEARANCE,
    ESA_LEO_CROSSING,
    IADC_LEO_DISPOSAL,
    FCC_FIVE_YEAR,
    EU_SPACE_ACT_LEO,
];

/// A window that holds the lifetime, seconds: `[lower, upper]`, `upper` possibly infinite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LifetimeInterval {
    lower: f64,
    upper: f64,
}

impl LifetimeInterval {
    /// `[lower, upper]` as given.
    ///
    /// # Errors
    ///
    /// [`ScreeningError::Interval`] unless `0 ≤ lower ≤ upper`, `lower` finite, `upper` not NaN.
    pub fn new(lower: f64, upper: f64) -> Result<Self, ScreeningError> {
        if !lower.is_finite() || lower < 0.0 || upper.is_nan() || upper < lower {
            return Err(ScreeningError::Interval([lower, upper]));
        }
        Ok(Self { lower, upper })
    }

    /// Ф23.F's window: `[T·e^{−r}, T·e^{r}]` for a point lifetime `T` and a conformal radius `r` in
    /// `ln`.
    ///
    /// # Errors
    ///
    /// [`ScreeningError::Interval`] unless `T` is positive and finite and `r` non-negative and
    /// finite.
    pub fn conformal(point: f64, radius: f64) -> Result<Self, ScreeningError> {
        if !point.is_finite() || point <= 0.0 || !radius.is_finite() || radius < 0.0 {
            return Err(ScreeningError::Interval([point, radius]));
        }
        Self::new(point * libm::exp(-radius), point * libm::exp(radius))
    }

    /// The window of a lifetime known only to exceed `horizon`: `[horizon·e^{−r}, ∞)`.
    ///
    /// # Errors
    ///
    /// As [`Self::conformal`].
    pub fn censored(horizon: f64, radius: f64) -> Result<Self, ScreeningError> {
        let lower = Self::conformal(horizon, radius)?.lower;
        Self::new(lower, f64::INFINITY)
    }

    /// The lower end, s.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper end, s; infinite for [`Self::censored`].
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }
}

/// Why a screening reached no verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Undetermined {
    /// The window holds the limit, or the limit's own spread of a leap day a year.
    Straddles,
    /// The rule's text sets no number.
    NoLimit,
    /// The sweep has members whose propagation broke down, so its percentiles are not known.
    UnresolvedMembers,
    /// The sweep has no members.
    EmptySweep,
}

/// A screening verdict: what the interval says against one rule. Not a certificate (D-48).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreeningVerdict {
    /// The whole window is under the limit.
    Pass,
    /// The whole window is over the limit.
    Fail,
    /// Neither, and why.
    Undetermined(Undetermined),
}

impl core::fmt::Display for ScreeningVerdict {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Pass => f.write_str("pass (screening, not a certificate)"),
            Self::Fail => f.write_str("fail (screening, not a certificate)"),
            Self::Undetermined(why) => {
                write!(f, "undetermined, {why:?} (screening, not a certificate)")
            }
        }
    }
}

/// Judge `interval` against `rule` by its conservative end.
///
/// None of the texts defines a year, so a limit of `n` years is read as anything from `n·365` to
/// `n·366` days. A pass needs the window's **upper** end under the shorter reading; a fail needs its
/// **lower** end over the longer one. Everything between is [`Undetermined::Straddles`]. A rule with
/// no number is [`Undetermined::NoLimit`].
#[must_use]
pub fn screen(rule: &Rule, interval: &LifetimeInterval) -> ScreeningVerdict {
    let Some(years) = rule.limit_years else {
        return ScreeningVerdict::Undetermined(Undetermined::NoLimit);
    };
    let years = f64::from(years);
    if interval.upper < years * 365.0 * SECONDS_PER_DAY {
        ScreeningVerdict::Pass
    } else if interval.lower > years * 366.0 * SECONDS_PER_DAY {
        ScreeningVerdict::Fail
    } else {
        ScreeningVerdict::Undetermined(Undetermined::Straddles)
    }
}

/// A sweep judged against one rule: the percentile read, the window and the verdict. Screening, not
/// a certificate (D-48).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Screening {
    /// The rule judged against.
    pub rule: Rule,
    /// The percentile of ESSB-ST-U-007 6.2 g, as a fraction.
    pub percentile: f64,
    /// The window around that percentile, or `None` when the sweep does not determine it.
    pub interval: Option<LifetimeInterval>,
    /// The verdict.
    pub verdict: ScreeningVerdict,
}

impl core::fmt::Display for Screening {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Screening, not a certificate: {} ({}), {:.0}th percentile of the solar-cycle sweep",
            self.rule.name,
            self.rule.clause,
            100.0 * self.percentile
        )?;
        if let Some(interval) = self.interval {
            let year = 365.25 * SECONDS_PER_DAY;
            write!(
                f,
                ", lifetime {:.3} to {:.3} years",
                interval.lower / year,
                interval.upper / year
            )?;
        }
        write!(f, ": {}", self.verdict)
    }
}

/// Screen a solar-cycle sweep against `rule`: the percentile [`assessment_percentile`] picks for
/// `eccentricity_at_end_of_life`, its conformal window of radius `radius`, and [`screen`].
///
/// A percentile in the censored tail of the sweep, past the members still up at `horizon`, is a
/// lifetime longer than `horizon` and nothing more, so its window is
/// [`LifetimeInterval::censored`]: it can fail a rule and never pass one. A sweep with a member
/// whose propagation broke down is [`Undetermined::UnresolvedMembers`], since such a member could
/// lie on either side of any percentile.
///
/// # Errors
///
/// [`ScreeningError::EndOfLifeEccentricity`] as [`assessment_percentile`] raises it;
/// [`ScreeningError::Interval`] for a `radius` that is not non-negative and finite, or a `horizon`
/// that is not positive and finite.
pub fn screen_ensemble(
    rule: &Rule,
    ensemble: &LifetimeEnsemble,
    eccentricity_at_end_of_life: f64,
    radius: f64,
    horizon: f64,
) -> Result<Screening, ScreeningError> {
    let percentile = assessment_percentile(eccentricity_at_end_of_life)?;
    let censored = LifetimeInterval::censored(horizon, radius)?;
    let undetermined = |why| Screening {
        rule: *rule,
        percentile,
        interval: None,
        verdict: ScreeningVerdict::Undetermined(why),
    };
    if ensemble.members() == 0 {
        return Ok(undetermined(Undetermined::EmptySweep));
    }
    if ensemble.unresolved() > 0 {
        return Ok(undetermined(Undetermined::UnresolvedMembers));
    }
    let interval = match ensemble.quantile(percentile) {
        Some(point) if point > 0.0 => LifetimeInterval::conformal(point, radius)?,
        // A member already at or below the threshold at the start: no lifetime left at all.
        Some(_) => LifetimeInterval::new(0.0, 0.0)?,
        None => censored,
    };
    Ok(Screening {
        rule: *rule,
        percentile,
        interval: Some(interval),
        verdict: screen(rule, &interval),
    })
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::unreadable_literal,
        clippy::excessive_precision,
        reason = "the fixtures are carried at the 25 digits derivations/lifetime_king_hele.gp printed"
    )]

    use super::*;
    use crate::dsst::auxiliary::DsstAuxiliary;
    use crate::dsst::drag::{Atmosphere as DsstAtmosphere, DsstAtmosphericDrag};
    use crate::dsst::zonal::DsstZonal;
    use crate::forces::{Drag, Newtonian, NoWind, Plain, PointMass};
    use crate::lifetime::{DEFAULT_REENTRY_ALTITUDE, lifetime};
    use alloc::{format, vec};

    const MU: f64 = 3.986_004_415e14;
    const AE: f64 = 6_378_136.46;
    const B: f64 = 2.2 * 0.02;
    const YEAR: f64 = 365.25 * SECONDS_PER_DAY;

    /// `(a, e, H, ⟨da/dt⟩ King-Hele, ⟨de/dt⟩ King-Hele, ⟨da/dt⟩ exact, ⟨de/dt⟩ exact)` at
    /// `ρ_p = 1e-11`, `B = 2.2·0.02`: `derivations/lifetime_king_hele.gp` at 60 digits, the exact
    /// averages by quadrature of the drag rates over the eccentric anomaly.
    const KING_HELE_POINTS: [(f64, f64, f64, f64, f64, f64, f64); 7] = [
        (
            6700000.0,
            0.0,
            50000.0,
            -2.273835096656043877985409e-2,
            0.0,
            -2.273835096656043877985409e-2,
            0.0,
        ),
        (
            6700000.0,
            0.001,
            50000.0,
            -1.997879345687722378270277e-2,
            -2.008080145386130416662796e-10,
            -1.997879345788560123159054e-2,
            -2.008080150993605896614421e-10,
        ),
        (
            6750000.0,
            0.01,
            50000.0,
            -9.035779817224520626847848e-3,
            -7.448184865783462368555899e-10,
            -9.035783670054872941996879e-3,
            -7.448187950294481825084394e-10,
        ),
        (
            6800000.0,
            0.05,
            40000.0,
            -3.493848510468349192693654e-3,
            -4.599558149214384255677997e-10,
            -3.494200588124894437274552e-3,
            -4.599803974826145101852443e-10,
        ),
        (
            6950000.0,
            0.1,
            40000.0,
            -2.698132712593546573303715e-3,
            -3.402768047357541397924784e-10,
            -2.700377674297973596716170e-3,
            -3.404310401053559431582971e-10,
        ),
        (
            7000000.0,
            0.2,
            60000.0,
            -2.796305086624036157912500e-3,
            -3.146490146028696923539024e-10,
            -2.813804769766703282360446e-3,
            -3.158019175364619998114429e-10,
        ),
        (
            8000000.0,
            0.2,
            5000.0,
            -8.088771900672917343314704e-4,
            -8.100276208902551572860075e-11,
            -8.142239744506759734175230e-4,
            -8.131633704670646384685083e-11,
        ),
    ];

    /// `(threshold altitude, t)`: the circular decay from 400 km through `ρ = 2e-11·exp(−(r − r₀)/60 km)`
    /// at `B = 2.2·0.02`, by the erfi closed form at 60 digits (`derivations/lifetime_king_hele.gp`,
    /// the same law as `derivations/lifetime_exponential_decay.gp`).
    const CIRCULAR_EPOCHS: [(f64, f64); 6] = [
        (350000.0, 742838.6231652627541724131),
        (300000.0, 1066876.164598053638267806),
        (250000.0, 1208230.212787904121462035),
        (200000.0, 1269894.458719414533194845),
        (150000.0, 1296795.620597614280178140),
        (120000.0, 1304957.946737290233346750),
    ];

    /// `(t₀, T)`: the same orbit under `ρ₀·(1 + ½ sin(2πt/P))`, `P = 11 d`, started at `t₀`, decays
    /// to 120 km at `T`, the root of `T + (P/4π)(cos 2πt₀/P − cos 2π(t₀ + T)/P) = T_static`
    /// (`derivations/lifetime_king_hele.gp`, 60 digits).
    const TOY_CYCLE: [(f64, f64); 8] = [
        (0.0, 1215602.659009505963610299),
        (118800.0, 1195436.758138353001687792),
        (237600.0, 1232589.937855784234045080),
        (356400.0, 1403600.160889661401491419),
        (475200.0, 1454812.732768269502740847),
        (594000.0, 1415398.113538470569469260),
        (712800.0, 1343865.340579641804647287),
        (831600.0, 1269796.781103877740113141),
    ];
    const TOY_PERIOD: f64 = 11.0 * SECONDS_PER_DAY;

    fn air() -> ExponentialAtmosphere {
        ExponentialAtmosphere {
            reference_density: 2.0e-11,
            reference_altitude: 400_000.0,
            scale_height: 60_000.0,
            earth_radius: AE,
        }
    }

    fn model() -> SemiAnalyticModel {
        SemiAnalyticModel {
            ballistic_coefficient: B,
            mu: MU,
            body_radius: AE,
            reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
        }
    }

    fn relative(got: f64, want: f64) -> f64 {
        if want == 0.0 {
            got.abs()
        } else {
            (got / want - 1.0).abs()
        }
    }

    /// (G2) The shipped rates are King-Hele's closed form, evaluated at 60 digits in PARI.
    #[test]
    fn king_hele_rates_are_their_closed_form_at_sixty_digits() {
        let mut worst = 0.0_f64;
        for (a, e, h, da, de, _, _) in KING_HELE_POINTS {
            let got = king_hele_rates(a, e, 1.0e-11, h, B, MU).unwrap();
            // The series' terms are all positive, so its rounding does not grow by cancellation:
            // measured 1.1e-15 worst, up to c = 320.
            let allowed = 3e-15;
            for (x, want) in [(got.semi_major_axis, da), (got.eccentricity, de)] {
                let r = relative(x, want);
                assert!(
                    r <= allowed,
                    "a {a} e {e} H {h}: {x:e} against {want:e} ({r:.2e})"
                );
                worst = worst.max(r);
            }
        }
        std::println!("King-Hele rates against 60 digits: worst relative {worst:.2e}");
    }

    /// (G2) The exact orbit averages lie inside the certified truncation bound of the rates.
    #[test]
    fn the_truncation_error_is_inside_its_certified_bound() {
        let mut worst = [0.0_f64; 2];
        for (a, e, h, _, _, da, de) in KING_HELE_POINTS {
            let got = king_hele_rates(a, e, 1.0e-11, h, B, MU).unwrap();
            for (i, (x, exact, bound)) in [
                (got.semi_major_axis, da, got.semi_major_axis_bound),
                (got.eccentricity, de, got.eccentricity_bound),
            ]
            .into_iter()
            .enumerate()
            {
                let error = (x - exact).abs();
                let allowed = bound * x.abs() + 1e-13 * exact.abs();
                assert!(
                    error <= allowed,
                    "a {a} e {e} H {h}: {error:e} over {allowed:e}"
                );
                if bound > 0.0 {
                    worst[i] = worst[i].max(error / (bound * x.abs()));
                }
            }
        }
        std::println!(
            "truncation over its bound, worst: da {:.3}, de {:.3}",
            worst[0],
            worst[1]
        );
    }

    #[test]
    fn outside_their_domain_the_rates_are_refused_by_name() {
        let ok = |a, e, rho, h, b, mu| king_hele_rates(a, e, rho, h, b, mu);
        assert_eq!(
            ok(7e6, 0.2001, 1e-11, 5e4, B, MU),
            Err(ScreeningError::Eccentricity(0.2001))
        );
        assert_eq!(
            ok(7e6, -1e-9, 1e-11, 5e4, B, MU),
            Err(ScreeningError::Eccentricity(-1e-9))
        );
        assert!(
            matches!(ok(7e6, f64::NAN, 1e-11, 5e4, B, MU), Err(ScreeningError::Eccentricity(e)) if e.is_nan())
        );
        // c = 7e6·0.2/1e3 = 1400.
        assert_eq!(
            ok(7e6, 0.2, 1e-11, 1e3, B, MU),
            Err(ScreeningError::Exponent(1400.0))
        );
        assert_eq!(
            ok(7e6, 0.1, 0.0, 5e4, B, MU),
            Err(ScreeningError::RateArguments([7e6, 0.0, 5e4, B, MU]))
        );
        assert!(matches!(
            ok(f64::INFINITY, 0.1, 1e-11, 5e4, B, MU),
            Err(ScreeningError::RateArguments(_))
        ));
        // At the ends of the domain the rates are finite.
        let edge = ok(8.4e6, 0.2, 1e-11, 8.4e6 * 0.2 / 700.0, B, MU).unwrap();
        assert!(edge.semi_major_axis.is_finite() && edge.semi_major_axis < 0.0);
        assert!(edge.eccentricity.is_finite() && edge.eccentricity < 0.0);
    }

    /// (G3) With `e = 0` the averaged equations are the circular decay, and its lifetime through a
    /// static exponential atmosphere is the erfi closed form.
    #[test]
    fn a_circular_semi_analytic_decay_is_the_exact_erfi_solution() {
        let mut spacecraft = model();
        let tolerance = 1e-6;
        let mut worst = 0.0_f64;
        for (threshold, want) in CIRCULAR_EPOCHS {
            spacecraft.reentry_altitude = threshold;
            let Lifetime::Reentry { seconds, .. } = semi_analytic_lifetime(
                &spacecraft,
                &air(),
                AE + 400_000.0,
                0.0,
                20.0 * SECONDS_PER_DAY,
                tolerance,
            )
            .unwrap() else {
                unreachable!("this orbit falls below {threshold} m inside 20 days")
            };
            let r = (seconds - want).abs() / want;
            assert!(
                r < 1e-9,
                "to {threshold} m: {seconds:.6} s against {want:.6} s ({r:.2e})"
            );
            worst = worst.max(r);
        }
        std::println!("circular semi-analytic decay vs erfi: worst relative {worst:.2e}");
    }

    /// The ODE in `[a, k]` moves `|k|` by `⟨de/dt⟩` on both sides of 0, and stops below the
    /// threshold.
    #[test]
    fn the_averaged_system_moves_e_by_its_rate_on_either_side_of_zero() {
        let spacecraft = model();
        let system = KingHeleSystem {
            model: &spacecraft,
            atmosphere: &air(),
        };
        // Perigee at 177 km.
        let (a, e) = (6.9e6, 0.05);
        let (rho, h) = air().perigee_density(0.0, a * (1.0 - e));
        let rates = king_hele_rates(a, e, rho, h, B, MU).unwrap();
        for k in [e, -e] {
            let mut dydt = [0.0; 2];
            system.derivative(0.0, &[a, k], &mut dydt);
            assert_eq!(dydt[0], rates.semi_major_axis);
            assert_eq!(
                dydt[1],
                if k > 0.0 {
                    rates.eccentricity
                } else {
                    -rates.eccentricity
                }
            );
        }
        let mut dydt = [1.0; 2];
        system.derivative(
            0.0,
            &[AE + DEFAULT_REENTRY_ALTITUDE - STOPS_BELOW, 0.0],
            &mut dydt,
        );
        assert_eq!(dydt, [0.0; 2]);
        // e = 0.21 with the perigee at 337 km: above the threshold, outside the rates' domain.
        system.derivative(0.0, &[8.5e6, 0.21], &mut dydt);
        assert!(
            dydt.iter().all(|x| x.is_nan()),
            "a refused state is a rejected step"
        );
    }

    /// A non-rotating exponential atmosphere whose level follows a toy cycle, started at `t0`.
    #[derive(Clone, Copy)]
    struct ToyCycle {
        t0: f64,
    }

    impl DecayAtmosphere for ToyCycle {
        fn density(&self, t: f64, position: [f64; 3]) -> f64 {
            let r = libm::sqrt(
                position[0] * position[0] + position[1] * position[1] + position[2] * position[2],
            );
            let phase = core::f64::consts::TAU * (self.t0 + t) / TOY_PERIOD;
            2.0e-11 * (1.0 + 0.5 * libm::sin(phase)) * libm::exp(-(r - (AE + 400_000.0)) / 60_000.0)
        }

        fn velocity(&self, _position: [f64; 3]) -> [f64; 3] {
            [0.0; 3]
        }
    }

    /// (G3) A sweep of start epochs through a toy cycle reproduces each member's exact lifetime, so
    /// its 50th and 90th percentiles are the exact ones.
    #[test]
    fn the_sweep_of_a_toy_cycle_is_its_exact_solution_member_by_member() {
        let field = DsstZonal::new(MU, AE, vec![0.0, 0.0, 0.0]).unwrap();
        let decay = DecayModel {
            zonal: &field,
            drag: DsstAtmosphericDrag::new(2.2, 0.02, MU),
            mu: MU,
            body_radius: AE,
            reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
        };
        let starts = cycle_start_epochs(0.0, TOY_PERIOD, 8).unwrap();
        for (got, (t0, _)) in starts.iter().zip(TOY_CYCLE) {
            assert_eq!(*got, t0);
        }
        let tolerance = 1e-6;
        let ensemble = solar_cycle_sweep(
            &decay,
            |t0| ToyCycle { t0 },
            &starts,
            [AE + 400_000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            30.0 * SECONDS_PER_DAY,
            SECONDS_PER_DAY,
            tolerance,
        )
        .unwrap();
        assert_eq!(
            (
                ensemble.members(),
                ensemble.survivors(),
                ensemble.unresolved()
            ),
            (8, 0, 0)
        );
        let mut exact: Vec<f64> = TOY_CYCLE.iter().map(|&(_, t)| t).collect();
        exact.sort_by(f64::total_cmp);
        let mut worst = 0.0_f64;
        for (got, want) in ensemble.reentry_times().iter().zip(&exact) {
            let late = got - want;
            assert!(
                (-1e-10 * want..=tolerance + 1e-10 * want).contains(&late),
                "{got:.6} s against {want:.6} s"
            );
            worst = worst.max(late.abs() / want);
        }
        // Nearest rank of 8: the 4th and the 8th.
        for (p, rank) in [(0.5, 4), (0.9, 8)] {
            let got = ensemble.quantile(p).unwrap();
            assert!((got - exact[rank - 1]).abs() <= tolerance + 1e-10 * exact[rank - 1]);
        }
        std::println!("toy-cycle sweep vs exact lifetimes: worst relative {worst:.2e}");
    }

    /// The members of one sweep each run the lifetime of `crate::lifetime` and nothing else.
    #[test]
    fn a_sweep_member_is_the_lifetime_from_its_own_start() {
        let field = DsstZonal::new(MU, AE, vec![0.0, 0.0, 0.0]).unwrap();
        let decay = DecayModel {
            zonal: &field,
            drag: DsstAtmosphericDrag::new(2.2, 0.02, MU),
            mu: MU,
            body_radius: AE,
            reentry_altitude: 300_000.0,
        };
        let initial = [AE + 400_000.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let starts = [0.0, 3.0e5];
        let sweep = solar_cycle_sweep(
            &decay,
            |t0| ToyCycle { t0 },
            &starts,
            initial,
            3e6,
            86_400.0,
            1.0,
        )
        .unwrap();
        for (i, t0) in starts.iter().enumerate() {
            let one = lifetime(&decay, &ToyCycle { t0: *t0 }, initial, 3e6, 86_400.0, 1.0).unwrap();
            let Lifetime::Reentry { seconds, .. } = one else {
                unreachable!()
            };
            assert!(sweep.reentry_times().contains(&seconds), "member {i}");
        }
    }

    #[test]
    fn start_epochs_cover_one_cycle_half_open_and_refuse_what_is_not_one() {
        let starts = cycle_start_epochs(100.0, SOLAR_CYCLE, 4).unwrap();
        assert_eq!(
            starts,
            vec![
                100.0,
                100.0 + SOLAR_CYCLE / 4.0,
                100.0 + SOLAR_CYCLE / 2.0,
                100.0 + 0.75 * SOLAR_CYCLE
            ]
        );
        assert_eq!(SOLAR_CYCLE, 11.0 * YEAR);
        assert_eq!(
            cycle_start_epochs(0.0, 1.0, 0),
            Err(ScreeningError::Sweep([0.0, 1.0]))
        );
        assert_eq!(
            cycle_start_epochs(0.0, -1.0, 3),
            Err(ScreeningError::Sweep([0.0, -1.0]))
        );
        assert!(cycle_start_epochs(f64::NAN, 1.0, 3).is_err());
    }

    /// The percentile of ESSB-ST-U-007 6.2 g on both sides of its 0.3, and at it.
    #[test]
    fn the_percentile_is_the_clause_s_on_each_side_of_its_eccentricity() {
        assert_eq!(assessment_percentile(0.0), Ok(0.5));
        assert_eq!(assessment_percentile(0.299_999_999), Ok(0.5));
        assert_eq!(assessment_percentile(0.3), Ok(0.9));
        assert_eq!(assessment_percentile(0.7), Ok(0.9));
        assert_eq!(
            assessment_percentile(1.0),
            Err(ScreeningError::EndOfLifeEccentricity(1.0))
        );
        assert_eq!(
            assessment_percentile(-0.1),
            Err(ScreeningError::EndOfLifeEccentricity(-0.1))
        );
        assert!(assessment_percentile(f64::NAN).is_err());
    }

    /// Whether `check` is conservative on windows built to tell the ends from the middle: a window
    /// whose middle passes and whose upper end does not, one whose middle fails and whose lower end
    /// does not, and the year's own spread.
    fn conservative(check: impl Fn(&Rule, &LifetimeInterval) -> ScreeningVerdict) -> bool {
        let day = SECONDS_PER_DAY;
        let window = |lo: f64, hi: f64| LifetimeInterval::new(lo, hi).unwrap();
        let cases = [
            // 3–6 years against 5: the middle, 4.5 years, is under the limit.
            (
                window(3.0 * YEAR, 6.0 * YEAR),
                ScreeningVerdict::Undetermined(Undetermined::Straddles),
            ),
            // 4–7 years: the middle, 5.5, is over it.
            (
                window(4.0 * YEAR, 7.0 * YEAR),
                ScreeningVerdict::Undetermined(Undetermined::Straddles),
            ),
            (window(1.0 * YEAR, 4.9 * YEAR), ScreeningVerdict::Pass),
            (window(5.1 * YEAR, 9.0 * YEAR), ScreeningVerdict::Fail),
            // Between 5·365 and 5·366 days is a reading of "5 years", not a side of it.
            (
                window(5.0 * 365.5 * day, 5.0 * 365.5 * day),
                ScreeningVerdict::Undetermined(Undetermined::Straddles),
            ),
            (window(0.0, 5.0 * 365.0 * day - 1.0), ScreeningVerdict::Pass),
            (
                window(5.0 * 366.0 * day + 1.0, f64::INFINITY),
                ScreeningVerdict::Fail,
            ),
        ];
        cases
            .iter()
            .all(|(w, want)| check(&FCC_FIVE_YEAR, w) == *want)
    }

    /// (rule 13) A verdict that feeds accept or reject reads the conservative end of the window,
    /// and the check is shown failing on a planted verdict that reads the middle (rule 16).
    #[test]
    fn a_verdict_judges_the_conservative_end_of_the_interval() {
        assert!(conservative(screen));
        let by_middle = |rule: &Rule, w: &LifetimeInterval| {
            let limit = f64::from(rule.limit_years.unwrap()) * YEAR;
            if f64::midpoint(w.lower(), w.upper()) < limit {
                ScreeningVerdict::Pass
            } else {
                ScreeningVerdict::Fail
            }
        };
        assert!(
            !conservative(by_middle),
            "the planted middle-reading verdict was not caught"
        );
        // The conformal window from its point and radius.
        let w = LifetimeInterval::conformal(4.0 * YEAR, 0.287).unwrap();
        assert_eq!(w.lower(), 4.0 * YEAR * libm::exp(-0.287));
        assert_eq!(w.upper(), 4.0 * YEAR * libm::exp(0.287));
        assert_eq!(
            screen(&FCC_FIVE_YEAR, &w),
            ScreeningVerdict::Undetermined(Undetermined::Straddles)
        );
        assert_eq!(screen(&IADC_LEO_DISPOSAL, &w), ScreeningVerdict::Pass);
        assert_eq!(
            screen(&EU_SPACE_ACT_LEO, &w),
            ScreeningVerdict::Undetermined(Undetermined::NoLimit)
        );
    }

    #[test]
    fn a_window_that_is_not_one_is_refused() {
        assert_eq!(
            LifetimeInterval::new(2.0, 1.0),
            Err(ScreeningError::Interval([2.0, 1.0]))
        );
        assert_eq!(
            LifetimeInterval::new(-1.0, 1.0),
            Err(ScreeningError::Interval([-1.0, 1.0]))
        );
        assert!(LifetimeInterval::new(1.0, f64::NAN).is_err());
        assert!(LifetimeInterval::new(f64::INFINITY, f64::INFINITY).is_err());
        assert_eq!(
            LifetimeInterval::conformal(0.0, 0.1),
            Err(ScreeningError::Interval([0.0, 0.1]))
        );
        assert_eq!(
            LifetimeInterval::conformal(1.0, -0.1),
            Err(ScreeningError::Interval([1.0, -0.1]))
        );
        let c = LifetimeInterval::censored(10.0 * YEAR, 0.3).unwrap();
        assert_eq!(
            (c.lower(), c.upper()),
            (10.0 * YEAR * libm::exp(-0.3), f64::INFINITY)
        );
    }

    fn reentry(years: f64) -> Lifetime {
        Lifetime::Reentry {
            seconds: years * YEAR,
            perigee_altitude: 119e3,
        }
    }

    #[test]
    fn a_sweep_is_screened_at_the_clause_s_percentile_and_by_the_conservative_end() {
        let survives = Lifetime::Survives {
            horizon: 30.0 * YEAR,
            perigee_altitude: 300e3,
        };
        // Ten starts: lifetimes 1..=9 years and one still up at 30 years.
        let mut members: Vec<Lifetime> = (1..=9).map(|y| reentry(f64::from(y))).collect();
        members.push(survives);
        let sweep = LifetimeEnsemble::from_members(&members);
        let radius = 0.1;
        // Circular: the 50th percentile, the 5th of ten, 5 years; e^{±0.1} straddles 5 years.
        let s = screen_ensemble(&FCC_FIVE_YEAR, &sweep, 0.001, radius, 30.0 * YEAR).unwrap();
        assert_eq!(s.percentile, 0.5);
        assert_eq!(
            s.interval,
            Some(LifetimeInterval::conformal(5.0 * YEAR, radius).unwrap())
        );
        assert_eq!(
            s.verdict,
            ScreeningVerdict::Undetermined(Undetermined::Straddles)
        );
        assert_eq!(
            screen_ensemble(&IADC_LEO_DISPOSAL, &sweep, 0.001, radius, 30.0 * YEAR)
                .unwrap()
                .verdict,
            ScreeningVerdict::Pass
        );
        // Eccentric: the 90th percentile, the 9th, 9 years.
        let s = screen_ensemble(&ESA_LEO_CLEARANCE, &sweep, 0.5, radius, 30.0 * YEAR).unwrap();
        assert_eq!(s.percentile, 0.9);
        assert_eq!(s.verdict, ScreeningVerdict::Fail);
        // Three survivors of ten: the 90th percentile is past the horizon, so it can fail a rule…
        let mut members: Vec<Lifetime> = (1..=7).map(|y| reentry(f64::from(y))).collect();
        members.extend([survives; 3]);
        let sweep = LifetimeEnsemble::from_members(&members);
        let s = screen_ensemble(&IADC_LEO_DISPOSAL, &sweep, 0.5, radius, 30.0 * YEAR).unwrap();
        assert_eq!(
            s.interval,
            Some(LifetimeInterval::censored(30.0 * YEAR, radius).unwrap())
        );
        assert_eq!(s.verdict, ScreeningVerdict::Fail);
        // …and never pass one, whatever the horizon.
        let s = screen_ensemble(&IADC_LEO_DISPOSAL, &sweep, 0.5, radius, 1.0 * YEAR).unwrap();
        assert_eq!(
            s.verdict,
            ScreeningVerdict::Undetermined(Undetermined::Straddles)
        );
        // A broken-down member leaves every percentile unknown.
        let mut members: Vec<Lifetime> = (1..=9).map(|y| reentry(f64::from(y))).collect();
        members.push(Lifetime::Unresolved {
            seconds: 1.0,
            perigee_altitude: 200e3,
        });
        let s = screen_ensemble(
            &IADC_LEO_DISPOSAL,
            &LifetimeEnsemble::from_members(&members),
            0.001,
            radius,
            30.0 * YEAR,
        )
        .unwrap();
        assert_eq!(
            (s.interval, s.verdict),
            (
                None,
                ScreeningVerdict::Undetermined(Undetermined::UnresolvedMembers)
            )
        );
        let s = screen_ensemble(
            &IADC_LEO_DISPOSAL,
            &LifetimeEnsemble::default(),
            0.001,
            radius,
            30.0 * YEAR,
        )
        .unwrap();
        assert_eq!(
            s.verdict,
            ScreeningVerdict::Undetermined(Undetermined::EmptySweep)
        );
        assert!(screen_ensemble(&IADC_LEO_DISPOSAL, &sweep, 1.5, radius, YEAR).is_err());
        assert!(screen_ensemble(&IADC_LEO_DISPOSAL, &sweep, 0.0, f64::NAN, YEAR).is_err());
    }

    /// The report says "screening", every verdict and every rendering.
    #[test]
    fn every_rendering_of_a_verdict_says_screening() {
        for v in [
            ScreeningVerdict::Pass,
            ScreeningVerdict::Fail,
            ScreeningVerdict::Undetermined(Undetermined::Straddles),
        ] {
            assert!(format!("{v}").contains("screening, not a certificate"));
        }
        let sweep = LifetimeEnsemble::from_members(&[reentry(2.0)]);
        let s = screen_ensemble(&FCC_FIVE_YEAR, &sweep, 0.0, 0.3, 30.0 * YEAR).unwrap();
        let text = format!("{s}");
        assert!(
            text.starts_with("Screening, not a certificate: FCC five-year"),
            "{text}"
        );
        assert!(
            text.contains("50th percentile") && text.contains("25.283(e)"),
            "{text}"
        );
    }

    /// Each rule carries a document, a clause quoting its text, an ISO date and a status; the
    /// limits are the texts' 5 and 25 years, and the proposal sets none.
    #[test]
    fn the_rules_are_their_texts() {
        for rule in RULES {
            assert!(!rule.name.is_empty() && !rule.counted_from.is_empty());
            assert!(rule.document.contains("https://"), "{}", rule.name);
            assert!(rule.clause.contains('"'), "{} quotes its clause", rule.name);
            let year: u32 = rule.date[..4].parse().unwrap();
            assert!((2023..=2025).contains(&year) && rule.date.as_bytes()[4] == b'-');
        }
        let limits: Vec<_> = RULES.iter().map(|r| (r.limit_years, r.status)).collect();
        assert_eq!(
            limits,
            vec![
                (Some(5), RuleStatus::InForce),
                (Some(25), RuleStatus::InForce),
                (Some(25), RuleStatus::Guideline),
                (Some(5), RuleStatus::InForce),
                (None, RuleStatus::Proposed),
            ]
        );
    }

    /// Two-body plus drag through the static exponential atmosphere, by Cowell.
    fn cowell() -> Plain<Newtonian<(PointMass, Drag<ExponentialAtmosphere, NoWind>)>> {
        Plain(Newtonian((
            PointMass { mu: MU },
            Drag {
                ballistic_coefficient: B,
                earth_rotation_rate: 0.0,
                atmosphere: air(),
                wind: NoWind,
            },
        )))
    }

    fn osculating(y: &[f64; 6]) -> (f64, f64) {
        let r = libm::sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
        let v2 = y[3] * y[3] + y[4] * y[4] + y[5] * y[5];
        let a = 1.0 / (2.0 / r - v2 / MU);
        // Planar in x–y: e = |(v² − µ/r) r − (r·v) v| / µ.
        let rv = y[0] * y[3] + y[1] * y[4];
        let ex = ((v2 - MU / r) * y[0] - rv * y[3]) / MU;
        let ey = ((v2 - MU / r) * y[1] - rv * y[4]) / MU;
        (a, libm::sqrt(ex * ex + ey * ey))
    }

    /// (S1) Supports, does not decide: the averaged decay of an eccentric orbit against the tree's
    /// Cowell propagation with drag, its osculating `a` and `e` averaged over the last orbit.
    #[test]
    fn the_semi_analytic_decay_follows_a_cowell_propagation_with_drag() {
        let (e0, perigee) = (0.02, 250_000.0);
        let a0 = (AE + perigee) / (1.0 - e0);
        // Start at apogee, where the osculating elements sit between two perigee passes.
        let ra = a0 * (1.0 + e0);
        let va = libm::sqrt(MU / a0 * (1.0 - e0) / (1.0 + e0));
        let span = 2.0 * SECONDS_PER_DAY;
        let run = integrate_dop853(
            &cowell(),
            0.0,
            &[ra, 0.0, 0.0, 0.0, va, 0.0],
            span,
            10.0,
            Controls::new(Tolerance::new(1e-6, 1e-12), 1e-6),
        )
        .unwrap();
        let (a_end, _) = osculating(&run.final_state());
        let period = core::f64::consts::TAU * libm::sqrt(a_end * a_end * a_end / MU);
        let samples = 4_000_u32;
        let (mut a_mean, mut e_mean) = (0.0, 0.0);
        for i in 0..samples {
            let t = span - period + (f64::from(i) + 0.5) * period / f64::from(samples);
            let (a, e) = osculating(&run.eval(t));
            a_mean += a / f64::from(samples);
            e_mean += e / f64::from(samples);
        }
        let (a_kh, e_kh) =
            semi_analytic_propagate(&model(), &air(), a0, e0, span - 0.5 * period).unwrap();
        let (fall_cowell, fall_kh) = (a_mean - a0, a_kh - a0);
        let (circ_cowell, circ_kh) = (e_mean - e0, e_kh - e0);
        std::println!(
            "2 days from 250 km x e 0.02: Δa Cowell {fall_cowell:.1} m, King-Hele {fall_kh:.1} m; Δe Cowell {circ_cowell:.3e}, King-Hele {circ_kh:.3e}"
        );
        assert!(fall_kh < -1e4, "the orbit decays by tens of kilometres");
        let (off_a, off_e) = (
            relative(fall_kh, fall_cowell),
            relative(circ_kh, circ_cowell),
        );
        std::println!("relative: Δa {off_a:.2e}, Δe {off_e:.2e}");
        assert!(off_a < 1e-4, "Δa {fall_kh} against {fall_cowell}");
        assert!(off_e < 1e-3, "Δe {circ_kh} against {circ_cowell}");
    }

    /// The perigee-referenced exponential as the DSST quadrature reads it, not rotating.
    struct Perigee {
        rho_p: f64,
        r_p: f64,
        h: f64,
    }

    impl DsstAtmosphere for Perigee {
        fn density(&self, position: [f64; 3]) -> f64 {
            let r = libm::sqrt(
                position[0] * position[0] + position[1] * position[1] + position[2] * position[2],
            );
            self.rho_p * libm::exp(-(r - self.r_p) / self.h)
        }

        fn velocity(&self, _position: [f64; 3]) -> [f64; 3] {
            [0.0; 3]
        }
    }

    /// (S1) Supports, does not decide: the DSST drag rates, an order-48 Gauss quadrature of the
    /// same averages, agree with King-Hele inside the truncation bound.
    #[test]
    fn king_hele_agrees_with_the_dsst_drag_quadrature_within_the_bound() {
        // Every whole orbit inside the atmosphere, so the quadrature runs the full circle.
        let drag = DsstAtmosphericDrag::with_rbar(2.2, 0.02, MU, 1.0e9);
        for (a, e, h, _, _, _, _) in KING_HELE_POINTS
            .iter()
            .copied()
            .filter(|p| p.1 > 0.0 && p.1 < 0.15)
        {
            let aux = DsstAuxiliary::new(a, e, 0.0, 0.0, 0.0, 0.3, MU);
            let air = Perigee {
                rho_p: 1.0e-11,
                r_p: a * (1.0 - e),
                h,
            };
            let rates = drag.mean_element_rates(&aux, &air).unwrap();
            let kh = king_hele_rates(a, e, 1.0e-11, h, B, MU).unwrap();
            // With h = 0, de/dt = dk/dt.
            for (dsst, ours, bound) in [
                (rates[0], kh.semi_major_axis, kh.semi_major_axis_bound),
                (rates[1], kh.eccentricity, kh.eccentricity_bound),
            ] {
                let r = relative(ours, dsst);
                std::println!("a {a} e {e}: King-Hele against DSST {r:.2e}, bound {bound:.2e}");
                assert!(r <= bound + 1e-9, "a {a} e {e}: {ours:e} against {dsst:e}");
            }
        }
    }
}
