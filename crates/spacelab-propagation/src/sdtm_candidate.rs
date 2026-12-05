//! Ф23.AA's candidate forms of SDTM-1, opt-in, so that a fold of each can run through the spheres arm
//! and the lifetime worker (`docs/sdtm-selection-ledger.md` R4 and R5).
//!
//! Not part of the public API: no shipped field uses it. [`crate::sdtm::coefficients::FIELD`] and
//! [`crate::sdtm::solar_wind_coefficients::FIELD`] are evaluated by [`crate::sdtm`] alone, and
//! [`CandidateForm::SHIPPED`] routes every call to that code. The terms live here, outside
//! `sdtm/`, because `docs/sdtm1-baseline.json` freezes that module's code by its digest (D-30).
//!
//! A candidate is the frozen form with terms added, each a field-file key that
//! `tools/evaluate-sdtm.py export` writes and `examples/lifetime_campaign.rs` reads:
//!
//! - **Sub-steps** (`substeps`): the cooling's frozen step taken `k` times over each interval, the
//!   drive held (`derivations/sdtm_no_step.mac`, `derivations/sdtm_no_cooling.mac`).
//! - **The nitric oxide's time by the flux** (`nitric_flux_exponent`): `τ_NO (F̄₈₁/150)^(−kn)`, held
//!   over each interval (`derivations/sdtm_nitric_flux.mac`).
//! - **The flux's memory** (`flux_memory_s`): the daily F10.7 through `dG/dt = (F − G)/τ`, read on the
//!   day before (`derivations/sdtm_flux_memory.mac`).
//! - **Two time scales of the excess** (`excess_window_days`): `D tanh(d_f/D) + d_s`, split at the
//!   mean of the last `W` days (`derivations/sdtm_two_scale_excess.mac`).
//! - **The storm in kelvins** (`storm_kelvin`): `T∞ = T₀ + exp(E_q) + D Θ`, `Θ` over the harmonics of
//!   degree ≤ 1 (`derivations/sdtm_storm_kelvin.mac`).
//! - **Weimer's loss** (`weimer_floor_k`): the cooling acts on `D + δ`, `δ = (T_g − ε)/θ₀` held over
//!   each interval (`derivations/sdtm_weimer_loss.mac`, `derivations/sdtm_overcooling.mac` A).
//! - **The shape by the flux** (`sigma_flux_exponent`): `σ₀ (F̄₈₁/150)^p` (`derivations/sdtm_sigma_flux.mac`).
//! - **The Lyman-α arm** (`lyman_alpha`): `F̄₈₁ L/L̄₈₁` in place of the day before's F10.7
//!   (`derivations/sdtm_lyman_excess.mac`).
//!
//! The arithmetic is `tools/fit-sdtm-corpus.py`'s, in its order, so that a fold's exported field
//! reproduces the generator's own values at its rows (`lifetime_campaign --check-export`,
//! `docs/verification.md` §10.62). Each term is tested below against the identity or limit its
//! derivation proves, and each test fails on a planted defect.
//!
//! # Example
//!
//! ```
//! use spacelab_propagation::sdtm::coefficients::FIELD;
//! use spacelab_propagation::sdtm::{SdtmDrivers, SdtmPoint};
//! use spacelab_propagation::sdtm_candidate::CandidateForm;
//!
//! let point = SdtmPoint {
//!     altitude: 400.0e3,
//!     latitude: 0.3,
//!     local_solar_time: 14.0,
//!     day_of_year: 80.0,
//! };
//! let drivers = SdtmDrivers { f107: 160.0, f107a: 150.0, storm: 12.0 };
//! // The frozen form is the shipped field, to the bit.
//! let shipped = CandidateForm::SHIPPED.density(&FIELD, &point, &drivers, 0.0);
//! assert_eq!(shipped.to_bits(), FIELD.density(&point, &drivers).to_bits());
//! // At an 81-day flux of 150 the shape `σ₀ (F̄₈₁/150)^p` is `σ₀` for every `p`.
//! let shaped = CandidateForm { sigma_flux_exponent: Some(0.4), ..CandidateForm::SHIPPED };
//! assert_eq!(shaped.density(&FIELD, &point, &drivers, 0.0).to_bits(), shipped.to_bits());
//! ```

use alloc::vec::Vec;

use crate::density_calibration::DensityCorrection;
use crate::sdtm::{
    BOUNDARY, BOUNDARY_ALTITUDE, BOUNDARY_GRAVITY, BOUNDARY_TEMPERATURE, F107_SCALE,
    NitricOxideCooling, REFERENCE_F107, SdtmDrivers, SdtmPoint, Thermosphere, boundary_density,
    geopotential_height,
};
use crate::space_weather::days_from_civil;

/// Boltzmann's constant, J/K (SI defining constant, exact), as `sdtm` holds it.
const BOLTZMANN: f64 = 1.380_649e-23;
/// The length of the shipped flux mean, days: the window `F̄₈₁` and `L̄₈₁` average.
const MEAN_DAYS: usize = 81;
/// Seconds in a day: the step of the flux's memory.
const DAY: f64 = 86_400.0;

/// The two-time-scale excess: the trailing window and the saturation it splits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoScaleExcess {
    /// `W`, days, in `[1, 81]`.
    pub window_days: f64,
    /// `D` of `D tanh(d_f/D)`, in units of [`F107_SCALE`]: the field's fitted saturation.
    pub scale: f64,
}

/// Weimer's loss: what `δ = (T_g − ε)/θ₀` reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeimerLoss {
    /// The `Y₀₀` coefficients of drivers 0–2 (`1`, `f`, `f²`): the field's global quiet temperature
    /// `T_g = T₀ + exp(c₀ + c₁ f + c₂ f²)`.
    pub quiet: [f64; 3],
    /// `ε`, K.
    pub floor: f64,
}

/// The terms a candidate adds to the frozen form. [`Self::SHIPPED`] adds none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateForm {
    /// Frozen steps of the cooling per interval; 1 is the shipped step.
    pub substeps: u32,
    /// `kn` of `τ_NO (F̄₈₁/150)^(−kn)`, or `None` for the constant time.
    pub nitric_flux_exponent: Option<f64>,
    /// `τ` of the flux's memory, s, or `None` for the day before's own flux.
    pub flux_memory: Option<f64>,
    /// The two-scale excess, or `None` for the field's own. With it, the field's excess is linear and
    /// this carries the saturation.
    pub two_scale: Option<TwoScaleExcess>,
    /// `θ_k`, K per unit of storm state, on `[Y₀₀, Y₁₀, Y₁₁ᶜ, Y₁₁ˢ]`, or `None` for the storm in the
    /// exponent. With it, the field has no storm gain and no storm coefficient.
    pub kelvin: Option<[f64; 4]>,
    /// Weimer's loss, with [`Self::kelvin`] only: `θ₀` is its first element.
    pub weimer: Option<WeimerLoss>,
    /// `p` of `σ₀ (F̄₈₁/150)^p`, or `None` for the field's one shape.
    pub sigma_flux_exponent: Option<f64>,
    /// The day before's flux is `F̄₈₁ L/L̄₈₁`, `L` the Lyman-α composite.
    pub lyman_alpha: bool,
}

/// A daily series that starts at its first value, `NaN` where a later day has none. A day before it
/// is no `NaN` but no day of the series: the running sums [`lyman_alpha_flux`] differences would carry a
/// `NaN` to every day after it.
#[derive(Debug, Clone, PartialEq)]
pub struct DailySeries {
    /// The civil date `(year, month, day)` the series counts its days from.
    pub epoch: (i32, u32, u32),
    /// The day of `values[0]`, days after `epoch`: LISIRD's composite counts from 1947-01-01.
    pub first: i64,
    /// One value a day, from day `first` on.
    pub values: Vec<f64>,
}

impl DailySeries {
    /// The day number of `values[0]`, on [`crate::space_weather`]'s count.
    fn first_day(&self) -> i64 {
        let (year, month, day) = self.epoch;
        days_from_civil(year, month, day) + self.first
    }
}

impl CandidateForm {
    /// The frozen form: every call is the shipped code's.
    pub const SHIPPED: Self = Self {
        substeps: 1,
        nitric_flux_exponent: None,
        flux_memory: None,
        two_scale: None,
        kelvin: None,
        weimer: None,
        sigma_flux_exponent: None,
        lyman_alpha: false,
    };

    /// [`Self::terms_usable`], for a field of `K` harmonics: the kelvins read the four of degree ≤ 1,
    /// so they need `K ≥ 4`.
    #[must_use]
    pub fn usable<const K: usize>(&self) -> bool {
        self.terms_usable() && (self.kelvin.is_none() || K >= 4)
    }

    /// Whether the terms describe a form: a step at least, finite exponents, a positive memory time, a
    /// window in `[1, 81]` days with a positive saturation, finite kelvins, Weimer's loss only with
    /// them and a positive `θ₀`, since `δ` divides by it, and not both the memory and the Lyman-α arm,
    /// which each replace the day before's flux.
    #[must_use]
    pub fn terms_usable(&self) -> bool {
        let finite = |x: Option<f64>| x.is_none_or(f64::is_finite);
        let window = self.two_scale.is_none_or(|t| {
            (1.0..=81.0).contains(&t.window_days) && t.scale.is_finite() && t.scale > 0.0
        });
        let kelvin = self
            .kelvin
            .is_none_or(|theta| theta.iter().all(|x| x.is_finite()));
        let weimer = self.weimer.is_none_or(|w| {
            self.kelvin.is_some_and(|theta| theta[0] > 0.0)
                && w.floor.is_finite()
                && w.quiet.iter().all(|x| x.is_finite())
        });
        self.substeps >= 1
            && finite(self.nitric_flux_exponent)
            && finite(self.sigma_flux_exponent)
            && self.flux_memory.is_none_or(|t| t.is_finite() && t > 0.0)
            && window
            && kelvin
            && weimer
            && !(self.lyman_alpha && self.flux_memory.is_some())
    }

    /// Whether the storm state is the shipped one's: one step, a constant time and no loss.
    #[must_use]
    pub fn shipped_state(&self) -> bool {
        self.substeps == 1 && self.nitric_flux_exponent.is_none() && self.weimer.is_none()
    }

    /// Whether the day before's flux is read as the shipped field reads it, with no slow part.
    #[must_use]
    pub fn shipped_flux(&self) -> bool {
        self.flux_memory.is_none() && self.two_scale.is_none() && !self.lyman_alpha
    }

    /// The nitric oxide's time at the 81-day flux `f107a`, s: `τ_NO (F̄₈₁/150)^(−kn)`.
    fn nitric_time(&self, nitric_oxide: f64, f107a: f64) -> f64 {
        match self.nitric_flux_exponent {
            None => nitric_oxide,
            Some(kn) => nitric_oxide * libm::pow(f107a / REFERENCE_F107, -kn),
        }
    }

    /// Weimer's offset `δ = (T_g − ε)/θ₀` at the 81-day flux `f107a`, in index units; 0 without it.
    fn offset(&self, f107a: f64) -> f64 {
        match (self.weimer, self.kelvin) {
            (Some(w), Some(theta)) => {
                let f = (f107a - REFERENCE_F107) / F107_SCALE;
                let [c0, c1, c2] = w.quiet;
                let quiet = BOUNDARY_TEMPERATURE + libm::exp(c0 + c1 * f + c2 * f * f);
                (quiet - w.floor) / theta[0]
            }
            _ => 0.0,
        }
    }

    /// The storm state after each interval of `drive`, each value held over its interval of `cadence`
    /// seconds, with `f107a` the 81-day flux of each interval.
    ///
    /// Each interval is `substeps` frozen steps of `cadence/substeps`, with the interval's `τ_NO` and
    /// `δ`: `N` takes its exact step, and `D` the exact step of `dD/dt = (H − D)/τ_h − (D + δ) N̄/(τ_h H_s)`
    /// with `N` frozen at its exact mean over the step (`derivations/sdtm_weimer_loss.mac` 8). Before
    /// the series both states are in steady state at its first value, `N = H` and
    /// `D = (H − δ c)/(1 + c)`, `c = H/H_s` (`derivations/sdtm_weimer_loss.mac` 5).
    ///
    /// # Panics
    ///
    /// When `drive` and `f107a` differ in length.
    #[must_use]
    pub fn storm_states(
        &self,
        cooling: &NitricOxideCooling,
        drive: &[f64],
        f107a: &[f64],
        cadence: f64,
    ) -> Vec<f64> {
        assert_eq!(drive.len(), f107a.len(), "one flux per interval");
        let (Some(&first), Some(&first_flux)) = (drive.first(), f107a.first()) else {
            return Vec::new();
        };
        let h = cadence / f64::from(self.substeps);
        let c = first / cooling.saturation;
        let mut d = (first - self.offset(first_flux) * c) / (1.0 + c);
        let mut n = first;
        drive
            .iter()
            .zip(f107a)
            .map(|(&drive, &flux)| {
                let tau = self.nitric_time(cooling.nitric_oxide, flux);
                let decay = libm::exp(-h / tau);
                let mean_weight = tau / h * (1.0 - decay);
                let offset = self.offset(flux);
                for _ in 0..self.substeps {
                    let n_mean = drive + (n - drive) * mean_weight;
                    let cool = n_mean / cooling.saturation;
                    let rate = (1.0 + cool) / cooling.heating;
                    let target = (drive - offset * cool) / (cooling.heating * rate);
                    d = target + (d - target) * libm::exp(-rate * h);
                    n = drive + (n - drive) * decay;
                }
                d
            })
            .collect()
    }

    /// The last of [`Self::storm_states`], 0 for no interval, as [`NitricOxideCooling::response`] takes
    /// its history; at [`Self::SHIPPED`] it is that response bit for bit.
    #[must_use]
    pub fn storm_state(
        &self,
        cooling: &NitricOxideCooling,
        drive: &[f64],
        f107a: &[f64],
        cadence: f64,
    ) -> f64 {
        self.storm_states(cooling, drive, f107a, cadence)
            .last()
            .copied()
            .unwrap_or(0.0)
    }

    /// `drivers` with the two-scale excess applied to the day before's flux, `shift` the slow part
    /// `M_W − M₈₁` in flux units: `F̄₈₁ + 100D tanh((F − F̄₈₁ − shift)/(100D)) + shift`, so that the
    /// field, whose own excess is then linear, reads `D tanh(d_f/D) + d_s`.
    fn excess_drivers(&self, drivers: &SdtmDrivers, shift: f64) -> SdtmDrivers {
        match self.two_scale {
            None => *drivers,
            Some(t) => {
                let span = F107_SCALE * t.scale;
                SdtmDrivers {
                    f107: drivers.f107a
                        + span * libm::tanh((drivers.f107 - drivers.f107a - shift) / span)
                        + shift,
                    ..*drivers
                }
            }
        }
    }

    /// `T∞` of `field` with these terms, K. `drivers.f107` is the flux the candidate reads (the
    /// filtered or Lyman-α one where it has them) and `shift` the two-scale excess's slow part.
    ///
    /// With the storm in kelvins it is `T₀ + exp(E_q) + D Θ`, kept a kelvin above `T₀` as the fit keeps
    /// it; `NaN` stays `NaN`.
    #[must_use]
    pub fn exospheric_temperature<const K: usize>(
        &self,
        field: &Thermosphere<K>,
        point: &SdtmPoint,
        drivers: &SdtmDrivers,
        shift: f64,
    ) -> f64 {
        let drivers = self.excess_drivers(drivers, shift);
        let quiet = field.exospheric_temperature(point, &drivers);
        let Some(theta) = self.kelvin else {
            return quiet;
        };
        let y = DensityCorrection::<K>::basis(point.latitude, point.local_solar_time);
        let response = y[0] * theta[0] + y[1] * theta[1] + y[2] * theta[2] + y[3] * theta[3];
        let t_inf = quiet + drivers.storm * response;
        let floor = BOUNDARY_TEMPERATURE + 1.0;
        if t_inf < floor { floor } else { t_inf }
    }

    /// The Bates shape at the 81-day flux `f107a`, m⁻¹: `σ₀ (F̄₈₁/150)^p`.
    fn sigma<const K: usize>(&self, field: &Thermosphere<K>, f107a: f64) -> f64 {
        match self.sigma_flux_exponent {
            None => field.sigma(),
            Some(p) => field.sigma() * libm::pow(f107a / REFERENCE_F107, p),
        }
    }

    /// Total mass density of `field` with these terms, kg/m³, under
    /// [`Self::exospheric_temperature`]'s conventions. Without the kelvins or the flux-dependent
    /// shape it is [`Thermosphere::density`] at the candidate's drivers; at or below
    /// [`BOUNDARY_ALTITUDE`] it is the boundary's, as there.
    #[must_use]
    pub fn density<const K: usize>(
        &self,
        field: &Thermosphere<K>,
        point: &SdtmPoint,
        drivers: &SdtmDrivers,
        shift: f64,
    ) -> f64 {
        if self.kelvin.is_none() && self.sigma_flux_exponent.is_none() {
            return field.density(point, &self.excess_drivers(drivers, shift));
        }
        if point.altitude <= BOUNDARY_ALTITUDE {
            return field.boundary_scale() * boundary_density();
        }
        let t_inf = self.exospheric_temperature(field, point, drivers, shift);
        let sigma = self.sigma(field, drivers.f107a);
        field.boundary_scale() * profile_density(t_inf, sigma, geopotential_height(point.altitude))
    }
}

/// The density of `sdtm`'s Bates profile at geopotential height `zeta`, its arithmetic in its order.
///
/// A copy, because the profile is private to the frozen module; a test holds it to
/// [`Thermosphere::density`] bit for bit.
fn profile_density(t_inf: f64, sigma: f64, zeta: f64) -> f64 {
    let t = t_inf - (t_inf - BOUNDARY_TEMPERATURE) * libm::exp(-sigma * zeta);
    let integral = (sigma * zeta + libm::log(t / BOUNDARY_TEMPERATURE)) / (sigma * t_inf);
    let ratio = BOUNDARY_TEMPERATURE / t;
    let mut rho = 0.0;
    for s in &BOUNDARY {
        let barometric = s.mass * BOUNDARY_GRAVITY / BOLTZMANN;
        rho += s.mass
            * s.number_density
            * libm::pow(ratio, 1.0 + s.thermal_diffusion)
            * libm::exp(-barometric * integral);
    }
    rho
}

/// The daily flux through `dG/dt = (F − G)/τ`, `F` held over each day, `G = F` on the first day:
/// `G ← (1 − a) F + a G`, `a = e^{−1 day/τ}`, `tau` in seconds (`derivations/sdtm_flux_memory.mac` 1, 4).
/// scipy's `lfilter([1 − a], [1, −a], F, zi = [a F₀])`, the generator's, in its order.
pub(crate) fn flux_memory(daily: &[f64], tau: f64) -> Vec<f64> {
    let a = libm::exp(-DAY / tau);
    let gain = 1.0 - a;
    let mut state = daily.first().map_or(0.0, |&f| a * f);
    daily
        .iter()
        .map(|&f| {
            let g = gain * f + state;
            state = a * g;
            g
        })
        .collect()
}

/// `0, x₀, x₀ + x₁, …`: the running sum the generator's trailing means difference.
pub(crate) fn running_sum(daily: &[f64]) -> Vec<f64> {
    let mut total = 0.0;
    core::iter::once(0.0)
        .chain(daily.iter().map(|&x| {
            total += x;
            total
        }))
        .collect()
}

/// `M_W − M₈₁` on day `j` of `daily`, flux units (`derivations/sdtm_two_scale_excess.mac` 5): `M_W` the
/// mean of the flux held over the `W` days that end on day `j`, the oldest weighted `W − ⌊W⌋`, and
/// `sum` [`running_sum`] of `daily`. `NaN` when day `j` has fewer than 81 days behind it or is past
/// the series. At `W` = 81 it is 0 bit for bit.
pub(crate) fn window_shift(sum: &[f64], daily: &[f64], j: usize, window: f64) -> f64 {
    if j + 1 < MEAN_DAYS || j >= daily.len() {
        return f64::NAN;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "W is in [1, 81] (CandidateForm::usable), so its floor is a small whole number"
    )]
    let n = libm::floor(window) as usize;
    let whole = sum[j + 1] - sum[j + 1 - n];
    // `n` is at most 81 and `j` at least 80, so day `j − n` exists whenever `W` exceeds `n`.
    #[expect(clippy::cast_precision_loss, reason = "n is at most 81")]
    let part = if window > n as f64 {
        (window - n as f64) * daily[j - n]
    } else {
        0.0
    };
    (whole + part) / window - (sum[j + 1] - sum[j + 1 - MEAN_DAYS]) / 81.0
}

/// `F̄₈₁ L/L̄₈₁` for a row on day number `day`: `L` the series on the day before, `L̄₈₁` its mean over
/// the 81 days that end on `day`, by `sum`, the series' [`running_sum`]
/// (`derivations/sdtm_lyman_excess.mac`). `NaN` where the series lacks a day the row reads.
pub(crate) fn lyman_alpha_flux(series: &DailySeries, sum: &[f64], day: i64, f107a: f64) -> f64 {
    let Some(j) = usize::try_from(day - series.first_day())
        .ok()
        .filter(|&j| j + 1 >= MEAN_DAYS && j < series.values.len())
    else {
        return f64::NAN;
    };
    let mean = (sum[j + 1] - sum[j + 1 - MEAN_DAYS]) / 81.0;
    f107a * (series.values[j - 1] / mean)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::unwrap_used,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]

    use super::*;
    use crate::sdtm::coefficients::{FIELD, HARMONICS};
    use crate::sdtm::{FluxExcess, StormResponse};

    fn shipped_cooling() -> NitricOxideCooling {
        let StormResponse::Cooling(c) = FIELD.storm() else {
            panic!("the shipped field cools");
        };
        *c
    }

    /// A storm-shaped index, a quiet stretch, a rise to `ap` 300 and the recovery, and a flux that
    /// moves with it.
    fn series(n: usize) -> (Vec<f64>, Vec<f64>) {
        let ap = (0..n)
            .map(|i| {
                let x = i as f64;
                let z = (x - 60.0) / 6.0;
                5.0 + 290.0 * libm::exp(-z * z) + 3.0 * libm::sin(x / 7.0)
            })
            .collect();
        let flux = (0..n)
            .map(|i| 70.0 + 140.0 * (i as f64 / n as f64))
            .collect();
        (ap, flux)
    }

    fn points() -> impl Iterator<Item = (SdtmPoint, SdtmDrivers)> {
        (0..40).map(|i| {
            let x = f64::from(i);
            (
                SdtmPoint {
                    altitude: 150.0e3 + 15.0e3 * x,
                    latitude: -1.3 + 0.065 * x,
                    local_solar_time: (0.61 * x) % 24.0,
                    day_of_year: 1.0 + 9.1 * x,
                },
                SdtmDrivers {
                    f107: 68.0 + 7.3 * x,
                    f107a: 72.0 + 4.1 * x,
                    storm: 3.0 + 9.0 * x,
                },
            )
        })
    }

    #[test]
    fn the_shipped_form_is_the_shipped_field_bit_for_bit() {
        let (ap, flux) = series(160);
        let cooling = shipped_cooling();
        for k in [1, 17, 80, 160] {
            let window = &ap[..k];
            assert_eq!(
                CandidateForm::SHIPPED
                    .storm_state(&cooling, window, &flux[..k], 10_800.0)
                    .to_bits(),
                FIELD.storm().response(window, 10_800.0).to_bits()
            );
        }
        // Each state of one pass is the response on the history up to its interval.
        let states = CandidateForm::SHIPPED.storm_states(&cooling, &ap, &flux, 10_800.0);
        for (k, state) in states.iter().enumerate() {
            assert_eq!(
                state.to_bits(),
                FIELD.storm().response(&ap[..=k], 10_800.0).to_bits(),
                "{k}"
            );
        }
        for (point, drivers) in points() {
            let form = CandidateForm::SHIPPED;
            assert_eq!(
                form.density(&FIELD, &point, &drivers, 0.0).to_bits(),
                FIELD.density(&point, &drivers).to_bits()
            );
            assert_eq!(
                form.exospheric_temperature(&FIELD, &point, &drivers, 0.0)
                    .to_bits(),
                FIELD.exospheric_temperature(&point, &drivers).to_bits()
            );
        }
    }

    /// The copy of the profile is the frozen one's: `p = 0` reads `σ₀` (`sdtm_sigma_flux.mac` 1), and
    /// the density is then [`Thermosphere::density`]'s to the bit.
    #[test]
    fn the_profile_copy_is_the_frozen_profile_bit_for_bit() {
        let form = CandidateForm {
            sigma_flux_exponent: Some(0.0),
            ..CandidateForm::SHIPPED
        };
        for (point, drivers) in points() {
            assert_eq!(
                form.density(&FIELD, &point, &drivers, 0.0).to_bits(),
                FIELD.density(&point, &drivers).to_bits(),
                "{point:?}"
            );
        }
    }

    /// `sdtm_sigma_flux.mac` 3 and 4: at 150 sfu the shape is `σ₀` whatever `p`, and `∂ln ρ/∂p` is
    /// `c_σ ln(F̄/150)`, `c_σ = ∂ln ρ/∂ln σ`, both by central differences.
    #[test]
    fn the_flux_dependent_shape_is_its_derivation() {
        let at = |p: f64, sigma_scale: f64, f107a: f64| {
            let field = Thermosphere::<HARMONICS>::from_coefficients(
                *FIELD.coefficients(),
                FIELD.sigma() * sigma_scale,
                FIELD.boundary_scale(),
                *FIELD.storm(),
            )
            .and_then(|f| f.with_flux_excess(*FIELD.flux_excess()))
            .and_then(|f| f.with_storm_gain(*FIELD.storm_gain()))
            .unwrap();
            let form = CandidateForm {
                sigma_flux_exponent: Some(p),
                ..CandidateForm::SHIPPED
            };
            let point = SdtmPoint {
                altitude: 420.0e3,
                latitude: 0.4,
                local_solar_time: 15.0,
                day_of_year: 80.0,
            };
            let drivers = SdtmDrivers {
                f107: f107a + 12.0,
                f107a,
                storm: 9.0,
            };
            libm::log(form.density(&field, &point, &drivers, 0.0))
        };
        for p in [-2.0, 0.7] {
            assert_eq!(at(p, 1.0, 150.0).to_bits(), at(0.0, 1.0, 150.0).to_bits());
        }
        let (f107a, p, h) = (95.0, 0.4, 1.0e-5);
        let d_p = (at(p + h, 1.0, f107a) - at(p - h, 1.0, f107a)) / (2.0 * h);
        let scale = libm::pow(f107a / 150.0, p);
        let c_sigma = (at(0.0, scale * libm::exp(h), f107a)
            - at(0.0, scale * libm::exp(-h), f107a))
            / (2.0 * h);
        let want = c_sigma * libm::log(f107a / 150.0);
        assert!((d_p - want).abs() < 1.0e-6 * want.abs(), "{d_p} {want}");
    }

    /// `sdtm_storm_kelvin.mac` 1 and 2: at no storm the candidate is the quiet field, and `T∞` moves by
    /// `D Y_k` per kelvin of `θ_k`; the fit's floor holds it a kelvin above `T₀`.
    #[test]
    fn the_storm_in_kelvins_is_its_derivation() {
        let theta = [1.0, -0.2, 0.3, 0.1];
        let form = CandidateForm {
            kelvin: Some(theta),
            ..CandidateForm::SHIPPED
        };
        for (point, drivers) in points() {
            let quiet = FIELD.exospheric_temperature(&point, &drivers);
            let calm = SdtmDrivers {
                storm: 0.0,
                ..drivers
            };
            assert_eq!(
                form.exospheric_temperature(&FIELD, &point, &calm, 0.0),
                FIELD.exospheric_temperature(&point, &calm)
            );
            let y = DensityCorrection::<HARMONICS>::basis(point.latitude, point.local_solar_time);
            for k in 0..4 {
                let mut moved = theta;
                moved[k] += 1.0;
                let step = CandidateForm {
                    kelvin: Some(moved),
                    ..form
                }
                .exospheric_temperature(&FIELD, &point, &drivers, 0.0)
                    - form.exospheric_temperature(&FIELD, &point, &drivers, 0.0);
                assert!(
                    (step - drivers.storm * y[k]).abs() < 1.0e-9 * quiet,
                    "{k} {step} {}",
                    drivers.storm * y[k]
                );
            }
        }
        let cold = CandidateForm {
            kelvin: Some([-1.0e4, 0.0, 0.0, 0.0]),
            ..CandidateForm::SHIPPED
        };
        let (point, drivers) = points().nth(5).unwrap();
        assert_eq!(
            cold.exospheric_temperature(&FIELD, &point, &drivers, 0.0),
            BOUNDARY_TEMPERATURE + 1.0
        );
        let lost = SdtmDrivers {
            storm: f64::NAN,
            ..drivers
        };
        assert!(
            cold.exospheric_temperature(&FIELD, &point, &lost, 0.0)
                .is_nan()
        );
    }

    /// The sub-steps are the frozen step taken `k` times with the drive held: the shipped step over
    /// the series with each value repeated `k` times at `h/k`, bit for bit. And the error of the peak
    /// falls about four times from one to two (`derivations/sdtm_no_step.mac`).
    #[test]
    fn sub_steps_are_the_frozen_step_taken_k_times() {
        let (ap, flux) = series(120);
        let cooling = shipped_cooling();
        let shipped = StormResponse::Cooling(cooling);
        for k in [2_u32, 3, 4] {
            let form = CandidateForm {
                substeps: k,
                ..CandidateForm::SHIPPED
            };
            let repeated: Vec<f64> = ap
                .iter()
                .flat_map(|&x| core::iter::repeat_n(x, k as usize))
                .collect();
            for end in [30, 61, 120] {
                assert_eq!(
                    form.storm_state(&cooling, &ap[..end], &flux[..end], 10_800.0)
                        .to_bits(),
                    shipped
                        .response(&repeated[..end * k as usize], 10_800.0 / f64::from(k))
                        .to_bits(),
                    "{k} {end}"
                );
            }
        }
        let at = |k: u32| {
            CandidateForm {
                substeps: k,
                ..CandidateForm::SHIPPED
            }
            .storm_state(&cooling, &ap[..62], &flux[..62], 10_800.0)
        };
        let fine = at(256);
        let ratio = (at(1) - fine) / (at(2) - fine);
        assert!((3.0..5.0).contains(&ratio), "{ratio}");
    }

    /// `sdtm_nitric_flux.mac` 1, 4 and 5: `kn` = 0 and a flux of 150 are the constant time, the time
    /// at a held flux is `τ (F/150)^(−kn)`, and a held drive stays at the steady state whatever `kn`.
    #[test]
    fn the_nitric_oxide_time_by_the_flux_is_its_derivation() {
        let (ap, flux) = series(100);
        let cooling = shipped_cooling();
        let kn = 1.193_3;
        let with = |kn| CandidateForm {
            nitric_flux_exponent: Some(kn),
            ..CandidateForm::SHIPPED
        };
        let shipped = CandidateForm::SHIPPED.storm_state(&cooling, &ap, &flux, 10_800.0);
        assert_eq!(
            with(0.0).storm_state(&cooling, &ap, &flux, 10_800.0),
            shipped
        );
        assert_eq!(
            with(kn).storm_state(&cooling, &ap, &[150.0; 100], 10_800.0),
            shipped
        );
        let held = NitricOxideCooling {
            nitric_oxide: cooling.nitric_oxide * libm::pow(80.0 / 150.0, -kn),
            ..cooling
        };
        assert_eq!(
            with(kn).storm_state(&cooling, &ap, &[80.0; 100], 10_800.0),
            CandidateForm::SHIPPED.storm_state(&held, &ap, &[80.0; 100], 10_800.0)
        );
        let moved = with(kn).storm_state(&cooling, &ap, &flux, 10_800.0);
        assert!((moved / shipped - 1.0).abs() > 1.0e-3, "{moved} {shipped}");
        let steady = with(kn).storm_state(&cooling, &[120.0; 50], &flux[..50], 10_800.0);
        let want = 120.0 / (1.0 + 120.0 / cooling.saturation);
        assert!((steady / want - 1.0).abs() < 1.0e-14, "{steady} {want}");
    }

    fn weimer(floor: f64) -> CandidateForm {
        CandidateForm {
            kelvin: Some([0.692, 0.1, 0.0, -0.2]),
            weimer: Some(WeimerLoss {
                quiet: [libm::log(620.0), 0.5, -0.1],
                floor,
            }),
            ..CandidateForm::SHIPPED
        }
    }

    /// `sdtm_weimer_loss.mac` 4, 5 and 7: at `ε = T_q` it is the shipped cooling; under a held drive
    /// it settles at `H (H_s − δ)/(H_s + H)`; after the drive stops it overcools below zero iff
    /// `T_q > ε`.
    #[test]
    fn weimer_s_loss_is_its_derivation() {
        let cooling = shipped_cooling();
        // At 150 sfu `f` is 0 and `T_g = T₀ + e^{c₀}`: `ln 620 → 620`, a rounding off exactly 1000 K.
        let quiet = BOUNDARY_TEMPERATURE + libm::exp(libm::log(620.0));
        let (ap, _) = series(90);
        let flat = [150.0; 90];
        assert_eq!(
            weimer(quiet).storm_state(&cooling, &ap, &flat, 10_800.0),
            CandidateForm::SHIPPED.storm_state(&cooling, &ap, &flat, 10_800.0)
        );
        // `δ` = ±5 in index units, below the shipped `H_s` of about 25, so the storm's state is positive.
        let (warm, cool) = (quiet - 5.0 * 0.692, quiet + 5.0 * 0.692);
        let delta = (quiet - warm) / 0.692;
        let h = 150.0;
        let want = h * (cooling.saturation - delta) / (cooling.saturation + h);
        // The series starts in that steady state (`sdtm_weimer_loss.mac` 5), so every interval holds it.
        for steady in weimer(warm).storm_states(&cooling, &[h; 400], &[150.0; 400], 10_800.0) {
            assert!((steady / want - 1.0).abs() < 1.0e-12, "{steady} {want}");
        }
        assert!(want > 0.0);
        let mut storm = alloc::vec![h; 40];
        storm.extend([0.0; 4]);
        let after = |floor| weimer(floor).storm_state(&cooling, &storm, &[150.0; 44], 10_800.0);
        assert!(after(warm) < 0.0, "{}", after(warm));
        assert!(after(cool) > 0.0, "{}", after(cool));
    }

    /// R1 P1 (b)'s `δ` at its printed digits, as `tools/test_batch_forms.py` holds the generator's.
    #[test]
    fn weimer_s_offset_is_r1_s() {
        let theta = 708e-6 * 60.0 * 16.3;
        for (quiet, want) in [(700.0, 225.0), (1000.0, 659.0), (1200.0, 947.0)] {
            let form = CandidateForm {
                kelvin: Some([theta, 0.0, 0.0, 0.0]),
                weimer: Some(WeimerLoss {
                    quiet: [libm::log(quiet - BOUNDARY_TEMPERATURE), 0.4, -0.2],
                    floor: 544.0,
                }),
                ..CandidateForm::SHIPPED
            };
            assert_eq!(libm::round(form.offset(150.0)), want, "{quiet}");
        }
    }

    /// `sdtm_flux_memory.mac` 2, 3, 5 and 6: a time far below a day returns the flux, a held flux is a
    /// fixed point, a spike's excess sums to its height, and a step reaches `A (1 − a^(n+1))`.
    #[test]
    fn the_flux_memory_is_its_derivation() {
        let daily: Vec<f64> = (0..60).map(|i| 70.0 + 3.0 * f64::from(i % 11)).collect();
        assert_eq!(flux_memory(&daily, 1.0), daily);
        assert!(
            flux_memory(&[132.0; 30], 36.0 * 3600.0)
                .iter()
                .all(|&g| (g - 132.0).abs() < 1.0e-12)
        );
        let tau = 30.0 * 3600.0;
        let a = libm::exp(-DAY / tau);
        let mut spike = alloc::vec![100.0; 400];
        spike[10] += 50.0;
        let excess: f64 = flux_memory(&spike, tau).iter().map(|g| g - 100.0).sum();
        assert!((excess - 50.0).abs() < 1.0e-9, "{excess}");
        let mut step = alloc::vec![0.0; 20];
        step[5..].fill(40.0);
        let out = flux_memory(&step, tau);
        for n in 0..10 {
            let want = 40.0 * (1.0 - libm::pow(a, f64::from(n + 1)));
            assert!((out[5 + n as usize] - want).abs() < 1.0e-12, "{n}");
        }
    }

    /// `sdtm_two_scale_excess.mac` 1, 3, 5, 6 and 7: the slow part vanishes at `W` = 81 bit for bit
    /// and for a constant flux; `M_W` is the held flux's mean over the last `W` days, continuous at a
    /// whole `W`; and the two parts add to the shipped excess, so that at a large `D` the candidate
    /// is the linear excess.
    #[test]
    fn the_two_scale_excess_is_its_derivation() {
        let daily: Vec<f64> = (0..200)
            .map(|i| 70.0 + 150.0 * libm::sin(f64::from(i) / 9.0).abs())
            .collect();
        let sum = running_sum(&daily);
        for j in [80, 123, 199] {
            assert_eq!(window_shift(&sum, &daily, j, 81.0), 0.0);
            for window in [1.0, 7.0, 7.5, 30.25, 80.9] {
                let n = libm::floor(window) as usize;
                let held = (daily[j + 1 - n..=j].iter().sum::<f64>()
                    + (window - n as f64) * daily[j - n])
                    / window;
                let mean = daily[j - 80..=j].iter().sum::<f64>() / 81.0;
                let got = window_shift(&sum, &daily, j, window);
                assert!((got - (held - mean)).abs() < 1.0e-10, "{j} {window}");
            }
            let below = window_shift(&sum, &daily, j, 7.0 - 1.0e-9);
            assert!((below - window_shift(&sum, &daily, j, 7.0)).abs() < 1.0e-6);
        }
        assert!(window_shift(&sum, &daily, 79, 7.0).is_nan());
        let flat = [150.0; 120];
        assert!(window_shift(&running_sum(&flat), &flat, 100, 9.5).abs() < 1.0e-11);

        let linear = FIELD.with_flux_excess(FluxExcess::Linear).unwrap();
        let form = |scale| CandidateForm {
            two_scale: Some(TwoScaleExcess {
                window_days: 9.0,
                scale,
            }),
            ..CandidateForm::SHIPPED
        };
        for (point, drivers) in points() {
            let shift = 0.3 * (drivers.f107 - drivers.f107a) + 4.0;
            let wide = form(1.0e6).exospheric_temperature(&linear, &point, &drivers, shift);
            let want = linear.exospheric_temperature(&point, &drivers);
            assert!((wide / want - 1.0).abs() < 1.0e-12, "{wide} {want}");
            let FluxExcess::Saturated { scale } = *FIELD.flux_excess() else {
                panic!("the shipped excess saturates");
            };
            let split = form(scale).exospheric_temperature(&linear, &point, &drivers, 0.0);
            let shipped = FIELD.exospheric_temperature(&point, &drivers);
            assert!((split / shipped - 1.0).abs() < 1.0e-13, "{split} {shipped}");
        }
    }

    /// `sdtm_lyman_excess.mac` 1, 2 and 4: a proxy proportional to the flux gives back the day before's
    /// flux, the composite's units cancel, and a day at its own mean reads its 81-day flux.
    #[test]
    fn the_lyman_alpha_flux_is_its_derivation() {
        let flux: Vec<f64> = (0..300)
            .map(|i| 65.0 + 120.0 * libm::cos(f64::from(i) / 13.0).abs())
            .collect();
        let series = |k: f64| DailySeries {
            epoch: (2000, 1, 1),
            first: 0,
            values: flux.iter().map(|f| k * f).collect(),
        };
        let first = days_from_civil(2000, 1, 1);
        let on = |j: usize| first + i64::try_from(j).unwrap();
        let proxy = series(4.0e-5);
        let sum = running_sum(&proxy.values);
        for j in [81_usize, 150, 299] {
            let f107a = flux[j - 80..=j].iter().sum::<f64>() / 81.0;
            let got = lyman_alpha_flux(&proxy, &sum, on(j), f107a);
            assert!((got / flux[j - 1] - 1.0).abs() < 1.0e-13, "{j}");
            let scaled = series(4.0e-5 * 1024.0);
            assert_eq!(
                lyman_alpha_flux(&scaled, &running_sum(&scaled.values), on(j), f107a),
                got
            );
        }
        let flat = DailySeries {
            epoch: (2000, 1, 1),
            first: 0,
            values: alloc::vec![6.0e-3; 100],
        };
        let at_mean = lyman_alpha_flux(&flat, &running_sum(&flat.values), on(90), 131.0);
        assert!((at_mean - 131.0).abs() < 1.0e-12);
        assert!(lyman_alpha_flux(&proxy, &sum, on(79), 100.0).is_nan());
        assert!(lyman_alpha_flux(&proxy, &sum, on(300), 100.0).is_nan());
        assert!(lyman_alpha_flux(&proxy, &sum, first - 100, 100.0).is_nan());
    }

    #[test]
    fn a_form_that_is_no_form_is_refused() {
        let ok = CandidateForm {
            substeps: 2,
            nitric_flux_exponent: Some(1.19),
            flux_memory: Some(2.2e4),
            two_scale: Some(TwoScaleExcess {
                window_days: 7.0,
                scale: 0.4,
            }),
            kelvin: Some([1.0, 0.0, 0.0, 0.0]),
            weimer: Some(WeimerLoss {
                quiet: [6.0, 0.4, 0.0],
                floor: 600.0,
            }),
            sigma_flux_exponent: Some(0.3),
            lyman_alpha: true,
        };
        let ok_lyman = CandidateForm {
            flux_memory: None,
            ..ok
        };
        assert!(!ok.usable::<9>(), "the memory and the Lyman-α arm both");
        let ok = ok_lyman;
        assert!(ok.usable::<9>() && CandidateForm::SHIPPED.usable::<1>());
        for bad in [
            CandidateForm { substeps: 0, ..ok },
            CandidateForm {
                nitric_flux_exponent: Some(f64::NAN),
                ..ok
            },
            CandidateForm {
                flux_memory: Some(0.0),
                ..ok
            },
            CandidateForm {
                two_scale: Some(TwoScaleExcess {
                    window_days: 0.5,
                    scale: 0.4,
                }),
                ..ok
            },
            CandidateForm {
                two_scale: Some(TwoScaleExcess {
                    window_days: 81.5,
                    scale: 0.4,
                }),
                ..ok
            },
            CandidateForm {
                two_scale: Some(TwoScaleExcess {
                    window_days: 7.0,
                    scale: 0.0,
                }),
                ..ok
            },
            CandidateForm {
                kelvin: Some([0.0, 0.0, 0.0, 0.0]),
                ..ok
            },
            CandidateForm { kelvin: None, ..ok },
            CandidateForm {
                sigma_flux_exponent: Some(f64::INFINITY),
                ..ok
            },
        ] {
            assert!(!bad.usable::<9>(), "{bad:?}");
        }
        assert!(!ok.usable::<1>());
        assert!(!ok.shipped_flux() && !ok.shipped_state());
        assert!(CandidateForm::SHIPPED.shipped_flux() && CandidateForm::SHIPPED.shipped_state());
    }
}
