//! SAR design: resolutions, noise-equivalent sigma zero and the pulse-timing window.
//!
//! The platform flies a circular orbit at `r_s = R + h` over a sphere of radius `R` that does not
//! turn; the antenna looks `η` off nadir, broadside, and meets the ground at incidence `θ` after the
//! slant range `ρ` (the look geometry of [`super`]). `derivations/sar_design.mac` derives each form:
//!
//! * **Range.** A chirp of bandwidth `B` resolves `c/(2B)` in slant range ([`slant_range_resolution`])
//!   and `c/(2B sin θ)` on the ground, because `R dλ/dρ = 1/sin θ` on the sphere (1)
//!   ([`ground_range_resolution`]). At nadir the ground resolution has no finite value: refused.
//! * **Azimuth.** The zero-Doppler line crosses the ground at `v_g = v_s R cos λ/r_s`; the range
//!   history's curvature is `v_s v_g/ρ` (2). A stationary target's Doppler is `(2v_s/λ) sin ψ`, so a
//!   beam of full width `θ_a` spans `B_D = 4 v_s sin(θ_a/2)/λ` ([`doppler_bandwidth`]) and resolves
//!   `v_g/B_D` along the track; with `θ_a = λ/L_a` that tends to `(L_a/2)(v_g/v_s)` (3)
//!   ([`azimuth_resolution`]). The resolutions are the inverse bandwidths of ideal rectangular
//!   spectra: no window, no broadening factor.
//! * **NESZ.** The single-pulse SNR of the range equation, times the compression gain `τB`, times
//!   the `PRF·B_D/f_R` pulses of the aperture, on a cell `c/(2B sin θ)` by `v_g/B_D`, is 1 at
//!   `σ⁰ = 4(4π)³ρ³ k T L B v_s sin θ/(P̄ G² λ³ c)` (4) ([`nesz`]); `B_D` cancels. `T` is the system
//!   noise temperature, `L ≥ 1` the losses, `G` the one-way gain towards the cell, `P̄` the average
//!   power. With `T = 0` the NESZ is 0 and a target's SNR is [`Snr::NoiseFree`], a value, not `inf`.
//! * **Pulse timing.** The swath's echo `[t_n, t_f + τ]` (`t = 2ρ/c`) must fall between two
//!   transmitted pulses, and must not meet the nadir echo `[t_h, t_h + τ_n]` of any earlier pulse
//!   (5) ([`PulseTiming`]). Together with `PRF ≥ B_D` (azimuth ambiguity) this is the PRF window;
//!   the antenna-area rule of thumb is the condition that the window not be empty.
//!
//! What is not here: the ambiguity-to-signal ratios (pattern integrals), the Earth's rotation, which
//! changes `v_g` and the Doppler centroid, and burst-mode (`ScanSAR`, `TOPS`) or spotlight timing.

use super::{
    BOLTZMANN, DesignError, SPEED_OF_LIGHT, Scaled, finite, in_half_open, look, non_negative,
    positive,
};

/// `4π`, the solid angle of the sphere in the range equation.
const FOUR_PI: f64 = 4.0 * core::f64::consts::PI;

/// The slant-range resolution `c/(2B)` of a pulse of bandwidth `bandwidth` Hz, metres.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless the bandwidth is finite and positive;
/// [`DesignError::Overflow`] if the resolution exceeds the largest double.
pub fn slant_range_resolution(bandwidth: f64) -> Result<f64, DesignError> {
    let twice = Scaled::of(2.0).times(positive("bandwidth", bandwidth)?);
    finite(
        "slant_range_resolution",
        Scaled::of(SPEED_OF_LIGHT).over(twice).value(),
    )
}

/// The ground-range resolution `c/(2B sin θ)`, metres, of a look `look_angle` radians off nadir
/// from `altitude` metres over a sphere of radius `re`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] for a bad bandwidth, radius or altitude, or a look angle that is
/// zero (nadir) or not inside `(−π/2, π/2)`; [`DesignError::BeyondLimb`] past the limb;
/// [`DesignError::Overflow`] if the resolution exceeds the largest double.
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::sar::{ground_range_resolution, slant_range_resolution};
/// // 100 MHz: 1.5 m in slant range; at 30° off nadir from 600 km the incidence is about 33°.
/// let slant = slant_range_resolution(1.0e8)?;
/// let ground = ground_range_resolution(6_378_137.0, 6.0e5, 30f64.to_radians(), 1.0e8)?;
/// assert!(ground > slant / 33.5f64.to_radians().sin() && ground < slant / 32.5f64.to_radians().sin());
/// assert!(ground_range_resolution(6_378_137.0, 6.0e5, 0.0, 1.0e8).is_err());
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn ground_range_resolution(
    re: f64,
    altitude: f64,
    look_angle: f64,
    bandwidth: f64,
) -> Result<f64, DesignError> {
    let slant = slant_range_resolution(bandwidth)?;
    let sin_incidence = off_nadir(re, altitude, look_angle)?.sin_incidence.abs();
    finite("ground_range_resolution", slant / sin_incidence)
}

/// The look geometry, refusing nadir, where the ground cell is unbounded across the track.
fn off_nadir(re: f64, altitude: f64, look_angle: f64) -> Result<super::Look, DesignError> {
    if look_angle == 0.0 {
        return Err(DesignError::OutOfDomain {
            quantity: "look_angle",
            value: look_angle,
        });
    }
    look(re, altitude, look_angle, true)
}

/// The Doppler bandwidth `4v sin(θ_a/2)/λ`, Hz, of stationary targets crossing a beam of full width
/// `beamwidth` radians, `0 < θ_a ≤ π`, from a platform at `platform_speed` m/s.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] for a non-positive or non-finite speed or wavelength, or a beam
/// outside `(0, π]`; [`DesignError::Overflow`] if the bandwidth exceeds the largest double.
pub fn doppler_bandwidth(
    platform_speed: f64,
    wavelength: f64,
    beamwidth: f64,
) -> Result<f64, DesignError> {
    let v = positive("platform_speed", platform_speed)?;
    let lambda = positive("wavelength", wavelength)?;
    let theta = in_half_open("beamwidth", beamwidth, 0.0, core::f64::consts::PI)?;
    let bandwidth = Scaled::of(4.0)
        .times(v)
        .times(libm::sin(0.5 * theta))
        .over(Scaled::of(lambda));
    finite("doppler_bandwidth", bandwidth.value())
}

/// The stripmap azimuth resolution `v_g/B_D`, metres, of an antenna of length `antenna_length`
/// metres (beam `λ/L_a`) looking `look_angle` radians off nadir from `altitude` metres over a
/// sphere of radius `re`: `(R cos λ/r_s) · λ/(4 sin(λ/(2L_a)))`, which does not depend on the
/// platform's speed and tends to `L_a/2` on the flat Earth with a narrow beam.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] for a bad radius, altitude, look angle, wavelength or length, or a
/// beam `λ/L_a` wider than `π`; [`DesignError::BeyondLimb`] past the limb.
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::sar::azimuth_resolution;
/// // A 3.2 m C-band antenna: a little finer than L/2 = 1.6 m, because the beam's footprint
/// // crosses the ground slower than the platform flies.
/// let da = azimuth_resolution(6_378_137.0, 6.93e5, 0.5, 0.0555, 3.2)?;
/// assert!(da < 1.6 && da > 1.4);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn azimuth_resolution(
    re: f64,
    altitude: f64,
    look_angle: f64,
    wavelength: f64,
    antenna_length: f64,
) -> Result<f64, DesignError> {
    let l = look(re, altitude, look_angle, true)?;
    let lambda = positive("wavelength", wavelength)?;
    let beam = lambda / positive("antenna_length", antenna_length)?;
    if beam > core::f64::consts::PI {
        return Err(DesignError::OutOfDomain {
            quantity: "wavelength / antenna_length",
            value: beam,
        });
    }
    let ground_speed_ratio = re * libm::cos(l.central_angle) / (re + altitude);
    let half = 0.5 * beam;
    if half < f64::MIN_POSITIVE {
        // λ/L underflowed: λ/(4 sin(λ/2L)) = (L/2)(x/sin x), x = λ/2L < 2⁻¹⁰²², and x/sin x − 1
        // < x²/5 is far below the rounding.
        return Ok(ground_speed_ratio * (0.5 * antenna_length));
    }
    Ok(ground_speed_ratio * lambda / (4.0 * libm::sin(half)))
}

/// A SAR's radar-equation parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarRadar {
    /// Average transmitted power `P̄ = P_t τ PRF`, watts.
    pub average_power: f64,
    /// One-way antenna gain towards the cell, linear (not dB).
    pub antenna_gain: f64,
    /// Wavelength, metres.
    pub wavelength: f64,
    /// Chirp (and receiver) bandwidth, Hz.
    pub bandwidth: f64,
    /// System noise temperature, kelvin (≥ 0).
    pub system_temperature: f64,
    /// Product of all losses, linear, ≥ 1.
    pub losses: f64,
    /// Platform speed on its circular orbit, m/s.
    pub platform_speed: f64,
}

/// The noise-equivalent sigma zero, linear (m²/m²), of `radar` looking `look_angle` radians off
/// nadir from `altitude` metres over a sphere of radius `re`:
/// `4(4π)³ρ³ k T L B v_s sin θ/(P̄ G² λ³ c)`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] for a non-finite or non-positive power, gain, wavelength,
/// bandwidth or speed, a negative temperature, losses below 1, a bad radius or altitude, or a look
/// angle that is zero (nadir) or not inside `(−π/2, π/2)`; [`DesignError::BeyondLimb`] past the
/// limb; [`DesignError::Overflow`] if the NESZ exceeds the largest double.
pub fn nesz(radar: &SarRadar, re: f64, altitude: f64, look_angle: f64) -> Result<f64, DesignError> {
    let power = positive("average_power", radar.average_power)?;
    let gain = positive("antenna_gain", radar.antenna_gain)?;
    let lambda = positive("wavelength", radar.wavelength)?;
    let bandwidth = positive("bandwidth", radar.bandwidth)?;
    let temperature = non_negative("system_temperature", radar.system_temperature)?;
    let losses = radar.losses;
    if !(losses.is_finite() && losses >= 1.0) {
        return Err(DesignError::OutOfDomain {
            quantity: "losses",
            value: losses,
        });
    }
    let speed = positive("platform_speed", radar.platform_speed)?;
    let l = off_nadir(re, altitude, look_angle)?;
    let rho = l.slant_range;
    let geometry = Scaled::of(FOUR_PI)
        .times(FOUR_PI)
        .times(FOUR_PI)
        .times(rho)
        .times(rho)
        .times(rho)
        .times(l.sin_incidence.abs());
    let noise = Scaled::of(4.0)
        .times_scaled(geometry)
        .times(BOLTZMANN)
        .times(temperature)
        .times(losses)
        .times(bandwidth)
        .times(speed);
    let signal = Scaled::of(power)
        .times(gain)
        .times(gain)
        .times(lambda)
        .times(lambda)
        .times(lambda)
        .times(SPEED_OF_LIGHT);
    finite("nesz", noise.over(signal).value())
}

/// A signal-to-noise ratio that may be unbounded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Snr {
    /// A finite ratio, linear.
    Finite(f64),
    /// No noise and a positive signal: the ratio is unbounded.
    NoiseFree,
}

/// The image SNR `σ⁰/NESZ` of a distributed target of backscatter `sigma0` (linear, ≥ 0).
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] for a negative or non-finite `sigma0` or `nesz`;
/// [`DesignError::NoSignalNoNoise`] when both are zero; [`DesignError::Overflow`] if the ratio
/// exceeds the largest double.
pub fn distributed_target_snr(sigma0: f64, nesz: f64) -> Result<Snr, DesignError> {
    let s = non_negative("sigma0", sigma0)?;
    let n = non_negative("nesz", nesz)?;
    match (s > 0.0, n > 0.0) {
        (_, true) => Ok(Snr::Finite(finite("distributed_target_snr", s / n)?)),
        (true, false) => Ok(Snr::NoiseFree),
        (false, false) => Err(DesignError::NoSignalNoNoise),
    }
}

/// Where the swath's echo falls in the pulse train at a given PRF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Timing {
    /// The echo falls between two pulses and clear of every nadir echo; `pulses_in_flight` pulses
    /// are transmitted between a pulse and the start of its echo.
    Clear {
        /// Pulses transmitted after the one whose echo is being received, before the echo starts.
        pulses_in_flight: u32,
    },
    /// A transmitted pulse falls inside the echo window (or within the margin of its edges).
    TransmitInWindow,
    /// The nadir echo of the pulse `pulses_back` pulses before the echo's own falls inside the
    /// window (or within the margin); `0` is the echo's own pulse, which no PRF can clear.
    NadirInWindow {
        /// How many pulses before the echo's own pulse.
        pulses_back: u32,
    },
}

/// The echo and nadir-return times of a swath, from which the admissible PRFs follow.
///
/// The bands are exact functions of the four times held here, each `2ρ/c` of the look geometry;
/// [`PulseTiming::echo_band`] and [`PulseTiming::nadir_band`] return them as one quotient each,
/// whose relative error is `4u` times the sum of the times over their difference.
/// [`PulseTiming::timing`] decides in time rather than in PRF, with every window widened and every
/// clearance shrunk by `8u·(t_f + τ)` (`u = 2⁻⁵³`), more than the rounding of any of its sums: it may
/// refuse a PRF that close to an edge, and never accepts one inside a forbidden band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulseTiming {
    near: f64,
    far: f64,
    nadir: f64,
    pulse_length: f64,
    nadir_length: f64,
}

/// The relative margin of [`PulseTiming::timing`].
const MARGIN: f64 = 8.0 * f64::EPSILON / 2.0;

impl PulseTiming {
    /// The timing of a swath between the looks `near_look < far_look` (radians off nadir, both
    /// `≥ 0`, the far one at the limb at most) from `altitude` metres over a sphere of radius `re`,
    /// for a pulse of `pulse_length` seconds and a nadir return lasting `nadir_length` seconds from
    /// its leading edge.
    ///
    /// # Errors
    ///
    /// [`DesignError::OutOfDomain`] for a bad radius or altitude, a look order other than
    /// `0 ≤ near < far < π/2`, a non-positive pulse or a negative nadir length;
    /// [`DesignError::BeyondLimb`] if the far look passes the limb.
    pub fn new(
        re: f64,
        altitude: f64,
        near_look: f64,
        far_look: f64,
        pulse_length: f64,
        nadir_length: f64,
    ) -> Result<Self, DesignError> {
        if !(near_look >= 0.0 && near_look < far_look) {
            return Err(DesignError::OutOfDomain {
                quantity: "near_look",
                value: near_look,
            });
        }
        let near = look(re, altitude, near_look, true)?;
        let far = look(re, altitude, far_look, true)?;
        let two_over_c = 2.0 / SPEED_OF_LIGHT;
        Ok(Self {
            near: two_over_c * near.slant_range,
            far: two_over_c * far.slant_range,
            nadir: two_over_c * altitude,
            pulse_length: positive("pulse_length", pulse_length)?,
            nadir_length: non_negative("nadir_length", nadir_length)?,
        })
    }

    /// The echo's start `t_n`, end of reception `t_f + τ`, and nadir echo `t_h`, seconds after
    /// the pulse's leading edge.
    #[must_use]
    pub fn times(&self) -> (f64, f64, f64) {
        (self.near, self.far + self.pulse_length, self.nadir)
    }

    /// The PRFs `[k/(t_n − τ), (k + 1)/(t_f + τ)]` at which the echo falls between the pulses `k`
    /// and `k + 1` after its own; `None` when that band is empty (and so are all after it).
    #[must_use]
    pub fn echo_band(&self, pulses_in_flight: u32) -> Option<(f64, f64)> {
        let k = f64::from(pulses_in_flight);
        let open = self.near - self.pulse_length;
        if open <= 0.0 {
            return None;
        }
        let (lo, hi) = (k / open, (k + 1.0) / (self.far + self.pulse_length));
        (lo <= hi).then_some((lo, hi))
    }

    /// The open band of PRFs `(j/(t_f + τ − t_h), j/(t_n − τ_n − t_h))` at which the nadir echo of
    /// the pulse `j ≥ 1` before the echo's own meets the echo window; `None` for `j = 0` or when the
    /// echo window starts before the own nadir echo ends (then no PRF is clear).
    #[must_use]
    pub fn nadir_band(&self, pulses_back: u32) -> Option<(f64, f64)> {
        let start = self.near - self.nadir_length - self.nadir;
        if pulses_back == 0 || start <= 0.0 {
            return None;
        }
        let j = f64::from(pulses_back);
        Some((j / (self.far + self.pulse_length - self.nadir), j / start))
    }

    /// Where the echo falls at `prf` Hz, decided with the margin of the type.
    ///
    /// The nadir scan visits at most three pulses: it starts at `⌊prf (t_n − τ_n − t_h)⌋`, and if
    /// the pulse after that one already misses the window's end, the period exceeds
    /// `t_f + τ − t_n + τ_n` and the scan's last pulse is the one after.
    ///
    /// # Errors
    ///
    /// [`DesignError::OutOfDomain`] unless `prf` is finite and positive, and for a `prf` at which
    /// the pulses in flight or the nadir echo's pulses back exceed `u32::MAX`, which the verdict
    /// cannot carry.
    pub fn timing(&self, prf: f64) -> Result<Timing, DesignError> {
        let prf = positive("prf", prf)?;
        if self.near - self.nadir_length - self.nadir <= 0.0 {
            return Ok(Timing::NadirInWindow { pulses_back: 0 });
        }
        let open = self.near - self.pulse_length;
        if open <= 0.0 {
            return Ok(Timing::TransmitInWindow);
        }
        let (pri, end) = (1.0 / prf, self.far + self.pulse_length);
        let margin = MARGIN * end;
        // Pulse m clears the window's start when m·T + τ ≤ t_n, and pulse m + 1 its end when
        // (m + 1)·T ≥ t_f + τ; the candidates surround ⌊(t_n − τ)/T⌋.
        let k = libm::floor(prf * open);
        let clears = |m: f64| {
            m >= 0.0
                && m * pri + self.pulse_length + margin <= self.near
                && (m + 1.0) * pri >= end + margin
        };
        let Some(k) = [k - 1.0, k, k + 1.0].into_iter().find(|&m| clears(m)) else {
            return Ok(Timing::TransmitInWindow);
        };
        // The nadir echo of the pulse j before meets the window when t_h + j·T < t_f + τ and
        // t_h + j·T + τ_n > t_n, which bounds j by prf (t_n − τ_n − t_h) < j < prf (t_f + τ − t_h).
        let mut j = libm::floor(prf * (self.near - self.nadir_length - self.nadir)).max(1.0);
        let last = libm::ceil(prf * (end - self.nadir));
        while j <= last {
            let echo = self.nadir + j * pri;
            if echo < end + margin && echo + self.nadir_length + margin > self.near {
                return Ok(Timing::NadirInWindow {
                    pulses_back: count(j, prf)?,
                });
            }
            j += 1.0;
        }
        Ok(Timing::Clear {
            pulses_in_flight: count(k, prf)?,
        })
    }
}

/// A count of pulses as `u32`, or the PRF refused when the count passes `u32::MAX`; every count
/// here is a non-negative integer.
fn count(x: f64, prf: f64) -> Result<u32, DesignError> {
    if x > f64::from(u32::MAX) {
        Err(DesignError::OutOfDomain {
            quantity: "prf",
            value: prf,
        })
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "x is a non-negative integer at most u32::MAX, checked above"
        )]
        let n = x as u32;
        Ok(n)
    }
}
