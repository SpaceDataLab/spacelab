//! Optical imager design: ground sample distance, swath, MTF chain and pixel SNR.
//!
//! # Ground sample distance
//!
//! A pixel of angular size `ifov` (pitch over focal length) looking `η` off nadir in the plane of
//! nadir spans, on a sphere, `ρ·ifov/cos θ` across the track and `ρ·ifov` along it
//! ([`ground_sample_distance`]). These are the local scales — the derivative of the ground point in
//! the look angle times `ifov` (`derivations/optical_design.mac` (2), (3)) — not the arc between the
//! pixel's edges, which differs from them by a part in `ifov²`. At nadir both are `h·ifov` (4); on
//! the flat Earth they are `h·ifov/cos²η` and `h·ifov/cos η` (5). On any surface, an ellipsoid
//! included, a small change `δ` of the unit line of sight `u` moves the ground point by
//! `ρ(δ − (n·δ)/(n·u) u)`, `n` the surface normal there ([`ground_displacement`], (3)).
//!
//! # Swath
//!
//! A field of view `2α` about a boresight `η₀` off nadir reaches the ground arcs `R λ(η₀ ± α)` from
//! the sub-satellite point; the swath is their difference ([`swath`]), `h(tan(η₀ + α) − tan(η₀ − α))`
//! on the flat Earth (5).
//!
//! # MTF chain
//!
//! In the focal plane, at spatial frequency `f` (cycles per metre): the diffraction MTF of a clear
//! circular pupil, `(2/π)(acos ν − ν√(1 − ν²))`, `ν = f/f_c`, `f_c = 1/(λN)` — 1 at `ν = 0`, 0 at
//! and beyond the cutoff (6); a box of width `w`, the detector's footprint or a linear smear,
//! `|sin(πwf)/(πwf)|`; random jitter of standard deviation `σ`, `exp(−2π²σ²f²)` (7); the system MTF
//! is their product ([`MtfChain`]). The angular cutoff of the same pupil is `D/λ` cycles per radian.
//!
//! # SNR
//!
//! A Lambertian scene of band radiance `L` lights the axial pixel through a clear circular aperture
//! with `πLτ/(1 + 4N²)` (the camera equation, (8)); over the pixel's area `p²` and the integration
//! time `t`, at quantum efficiency `η` and photon energy `hc/λ`, that is `S` electrons. With dark
//! current `I_d` and read noise `σ_r`, `SNR = S/√(S + I_d t + σ_r²)` ([`imaging_snr`]). Shot noise is
//! the signal's own: with no dark current and no read noise the SNR is `√S`, finite, never infinite
//! (8).

use spacelab_core::Vec3;

use super::{DesignError, PLANCK, SPEED_OF_LIGHT, in_half_open, look, non_negative, positive};

/// The ground footprint of one pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundSample {
    /// Ground distance per pixel across the track, in the plane of the look, metres.
    pub cross_track: f64,
    /// Ground distance per pixel along the track, perpendicular to the plane of the look, metres.
    pub along_track: f64,
    /// Slant range to the ground point, metres.
    pub slant_range: f64,
    /// Incidence of the line of sight at the ground point, radians.
    pub incidence: f64,
}

/// The ground sample distance of a pixel of angular size `ifov` (radians), looking `look_angle`
/// radians off nadir in the plane of nadir, from `altitude` metres over a sphere of radius `re`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless `re`, `altitude` and `ifov` are finite and positive and
/// `|look_angle| < π/2`; [`DesignError::BeyondLimb`] if the line of sight does not cross the
/// sphere (at the limb itself the cross-track distance has no finite value).
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::optical::ground_sample_distance;
/// // 10 µrad from 500 km: 5 m at nadir, in both directions.
/// let g = ground_sample_distance(6_371_000.0, 5.0e5, 0.0, 1.0e-5)?;
/// assert!((g.cross_track - 5.0).abs() < 1e-12 && (g.along_track - 5.0).abs() < 1e-12);
/// // 30° off nadir the incidence is steeper than the look, and the pixel stretches across the track
/// // by 1/cos θ more than along it.
/// let g = ground_sample_distance(6_371_000.0, 5.0e5, 30f64.to_radians(), 1.0e-5)?;
/// assert!(g.incidence > 30f64.to_radians());
/// assert!((g.cross_track - g.along_track / g.incidence.cos()).abs() < 1e-12);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn ground_sample_distance(
    re: f64,
    altitude: f64,
    look_angle: f64,
    ifov: f64,
) -> Result<GroundSample, DesignError> {
    let ifov = positive("ifov", ifov)?;
    let l = look(re, altitude, look_angle, false)?;
    let along = l.slant_range * ifov;
    Ok(GroundSample {
        cross_track: along / l.cos_incidence,
        along_track: along,
        slant_range: l.slant_range,
        incidence: libm::atan2(l.sin_incidence.abs(), l.cos_incidence),
    })
}

/// How far the ground point moves when the unit line of sight changes by `offset`: on a surface
/// with normal `normal` at the point the ray meets after `slant_range` metres,
/// `ρ(δ − (n·δ)/(n·u) u)`. Only the part of `offset` perpendicular to the line of sight matters,
/// and neither `line_of_sight` nor `normal` need be of unit length. For a pixel, `offset` is the
/// detector axis times `ifov`, and the result's length is the ground sample distance along that
/// axis — on an ellipsoid with the geodetic normal at the hit (`crate::geoloc`), exactly to first
/// order in `ifov`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] if any input is not finite, `slant_range ≤ 0`, either direction
/// has no length, or the ray does not enter the surface from outside (`n·u ≥ 0`).
pub fn ground_displacement(
    line_of_sight: Vec3,
    normal: Vec3,
    slant_range: f64,
    offset: Vec3,
) -> Result<Vec3, DesignError> {
    let rho = positive("slant_range", slant_range)?;
    let u = line_of_sight.scale(1.0 / positive("line_of_sight", line_of_sight.norm())?);
    positive("normal", normal.norm())?;
    let offset_size = offset.norm();
    if !offset_size.is_finite() {
        return Err(DesignError::OutOfDomain {
            quantity: "offset",
            value: offset_size,
        });
    }
    let nu = normal.dot(u);
    if nu >= 0.0 {
        return Err(DesignError::OutOfDomain {
            quantity: "normal . line_of_sight",
            value: nu,
        });
    }
    Ok((offset - u.scale(normal.dot(offset) / nu)).scale(rho))
}

/// The ground footprint of a field of view across the track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Swath {
    /// Signed ground arc from the sub-satellite point to the edge at `η₀ − α`, metres.
    pub lower_edge: f64,
    /// Signed ground arc from the sub-satellite point to the edge at `η₀ + α`, metres.
    pub upper_edge: f64,
    /// `upper_edge − lower_edge`, metres.
    pub width: f64,
}

/// The swath of a field of view of half-angle `half_field_of_view` about a boresight
/// `boresight_look_angle` radians off nadir (signed, in the plane of nadir), from `altitude`
/// metres over a sphere of radius `re`, with the Earth's curvature.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless `re` and `altitude` are finite and positive,
/// `0 < half_field_of_view` and both edges lie inside `(−π/2, π/2)`;
/// [`DesignError::BeyondLimb`] if an edge passes the limb (an edge on the limb itself is accepted).
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::optical::swath;
/// // ±10° about nadir from 700 km: a little wider than the flat Earth's 2h tan 10°.
/// let s = swath(6_378_137.0, 7.0e5, 0.0, 10f64.to_radians())?;
/// let flat = 2.0 * 7.0e5 * 10f64.to_radians().tan();
/// assert!(s.width > flat && s.width < 1.01 * flat);
/// assert_eq!(s.lower_edge, -s.upper_edge);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn swath(
    re: f64,
    altitude: f64,
    boresight_look_angle: f64,
    half_field_of_view: f64,
) -> Result<Swath, DesignError> {
    let alpha = positive("half_field_of_view", half_field_of_view)?;
    let lo = look(re, altitude, boresight_look_angle - alpha, true)?;
    let hi = look(re, altitude, boresight_look_angle + alpha, true)?;
    let (lower_edge, upper_edge) = (re * lo.central_angle, re * hi.central_angle);
    Ok(Swath {
        lower_edge,
        upper_edge,
        width: upper_edge - lower_edge,
    })
}

/// The diffraction cutoff `1/(λN)` of a clear circular pupil in the focal plane, cycles per metre,
/// for a wavelength `wavelength` metres and a focal ratio `f_number`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless both are finite and positive.
pub fn diffraction_cutoff(wavelength: f64, f_number: f64) -> Result<f64, DesignError> {
    Ok(1.0 / (positive("wavelength", wavelength)? * positive("f_number", f_number)?))
}

/// The diffraction MTF of a clear circular pupil, `(2/π)(acos ν − ν√(1 − ν²))` with
/// `ν = frequency/cutoff`, and 0 for `ν ≥ 1`.
///
/// Evaluated as `(x − sin x)/π`, `x = 2 acos ν`, with `acos ν = 2 asin(√((1 − ν)/2))` above
/// `ν = 1/2` and `x − sin x` by its series below `x = 2`, so the value keeps its relative accuracy up
/// to the cutoff, where the closed form cancels.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless `frequency ≥ 0` and `cutoff > 0`, both finite.
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::optical::diffraction_mtf;
/// assert_eq!(diffraction_mtf(0.0, 2.0e5)?, 1.0);
/// assert_eq!(diffraction_mtf(2.0e5, 2.0e5)?, 0.0);
/// // At half the cutoff: (2/π)(π/3 − √3/4).
/// let want = (2.0 / core::f64::consts::PI) * (core::f64::consts::FRAC_PI_3 - 3f64.sqrt() / 4.0);
/// assert!((diffraction_mtf(1.0e5, 2.0e5)? - want).abs() < 1e-15);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn diffraction_mtf(frequency: f64, cutoff: f64) -> Result<f64, DesignError> {
    let f = non_negative("frequency", frequency)?;
    let nu = f / positive("cutoff", cutoff)?;
    if nu >= 1.0 {
        return Ok(0.0);
    }
    let phi = if nu > 0.5 {
        2.0 * libm::asin(libm::sqrt((1.0 - nu) * 0.5))
    } else {
        libm::acos(nu)
    };
    let x = 2.0 * phi;
    let g = if x < 2.0 {
        // x − sin x = Σ_{j≥1} (−1)^{j+1} x^{2j+1}/(2j+1)!, fourteen terms; at x < 2 the terms fall
        // and alternate, so the tail is below the first omitted, x³¹/31! < 2.6e-25 · x³/6, against
        // a sum of at least x³/6 · (1 − x²/20) > 0.8 · x³/6.
        let x2 = x * x;
        let mut term = x * x2 / 6.0;
        let mut sum = term;
        for j in 1..14_u32 {
            let k = f64::from(2 * j);
            term *= -x2 / ((k + 2.0) * (k + 3.0));
            sum += term;
        }
        sum
    } else {
        x - libm::sin(x)
    };
    Ok(g / core::f64::consts::PI)
}

/// The MTF of a box of width `width` metres in the focal plane — a detector's footprint, or a
/// linear smear of that length — at `frequency` cycles per metre: `|sin(πwf)/(πwf)|`, and 1 for
/// `w = 0`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless both are finite and not negative.
pub fn box_mtf(frequency: f64, width: f64) -> Result<f64, DesignError> {
    let x = core::f64::consts::PI
        * non_negative("width", width)?
        * non_negative("frequency", frequency)?;
    if x == 0.0 {
        return Ok(1.0);
    }
    Ok((libm::sin(x) / x).abs())
}

/// The MTF of random jitter of standard deviation `sigma` metres in the focal plane, at
/// `frequency` cycles per metre: `exp(−2π²σ²f²)`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless both are finite and not negative.
pub fn jitter_mtf(frequency: f64, sigma: f64) -> Result<f64, DesignError> {
    let a = core::f64::consts::PI
        * non_negative("sigma", sigma)?
        * non_negative("frequency", frequency)?;
    Ok(libm::exp(-2.0 * a * a))
}

/// The system MTF as the product of its independent parts, every length in the focal plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtfChain {
    /// Diffraction cutoff `1/(λN)`, cycles per metre ([`diffraction_cutoff`]).
    pub cutoff: f64,
    /// Width of the detector's sensitive footprint, metres (the pitch at a fill factor of 1).
    pub detector_width: f64,
    /// Length of the image's linear motion during the integration, metres.
    pub smear_length: f64,
    /// Standard deviation of the random line-of-sight jitter, metres.
    pub jitter_sigma: f64,
}

impl MtfChain {
    /// `diffraction · detector box · smear box · jitter` at `frequency` cycles per metre.
    ///
    /// # Errors
    ///
    /// The first error of [`diffraction_mtf`], [`box_mtf`] or [`jitter_mtf`] on the fields.
    pub fn mtf(&self, frequency: f64) -> Result<f64, DesignError> {
        Ok(diffraction_mtf(frequency, self.cutoff)?
            * box_mtf(frequency, self.detector_width)?
            * box_mtf(frequency, self.smear_length)?
            * jitter_mtf(frequency, self.jitter_sigma)?)
    }
}

/// What light reaches one pixel on the optical axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Radiometry {
    /// Band radiance of the scene at the aperture, W m⁻² sr⁻¹ (≥ 0).
    pub radiance: f64,
    /// The band's effective wavelength, metres, at which a photon carries `hc/λ`.
    pub wavelength: f64,
    /// Focal ratio `N = F/D` of a clear circular aperture.
    pub f_number: f64,
    /// Side of the square pixel, metres.
    pub pixel_pitch: f64,
    /// Transmission of the optics, in `(0, 1]`.
    pub transmission: f64,
    /// Quantum efficiency of the detector, electrons per photon, in `(0, 1]`.
    pub quantum_efficiency: f64,
    /// Integration time, seconds.
    pub integration_time: f64,
}

/// The detector's own noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectorNoise {
    /// Dark current, electrons per second (≥ 0); its electrons carry shot noise of their own.
    pub dark_current: f64,
    /// Read noise, electrons rms (≥ 0).
    pub read_noise: f64,
}

/// A pixel's signal and noise, in electrons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImagingSnr {
    /// Signal electrons `S`.
    pub signal: f64,
    /// Noise electrons rms, `√(S + I_d t + σ_r²)`.
    pub noise: f64,
    /// `S/noise`.
    pub snr: f64,
}

/// The signal electrons of an axial pixel: `πLτ/(1 + 4N²) · p² · t · η · λ/(hc)`.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] for a negative or non-finite radiance, a non-positive or
/// non-finite wavelength, focal ratio, pitch or integration time, or a transmission or quantum
/// efficiency outside `(0, 1]`.
pub fn signal_electrons(r: &Radiometry) -> Result<f64, DesignError> {
    let radiance = non_negative("radiance", r.radiance)?;
    let lambda = positive("wavelength", r.wavelength)?;
    let n = positive("f_number", r.f_number)?;
    let p = positive("pixel_pitch", r.pixel_pitch)?;
    let tau = in_half_open("transmission", r.transmission, 0.0, 1.0)?;
    let qe = in_half_open("quantum_efficiency", r.quantum_efficiency, 0.0, 1.0)?;
    let t = positive("integration_time", r.integration_time)?;
    let power = core::f64::consts::PI * radiance * tau * p * p / (1.0 + 4.0 * n * n);
    Ok(power * t * qe * lambda / (PLANCK * SPEED_OF_LIGHT))
}

/// The signal-to-noise ratio of an axial pixel with shot, dark-current and read noise.
///
/// # Errors
///
/// Those of [`signal_electrons`]; [`DesignError::OutOfDomain`] for a negative or non-finite dark
/// current or read noise; [`DesignError::NoSignalNoNoise`] when the radiance, the dark current and
/// the read noise are all zero.
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::optical::{DetectorNoise, Radiometry, imaging_snr};
/// let r = Radiometry {
///     radiance: 100.0, wavelength: 0.65e-6, f_number: 8.0, pixel_pitch: 6.5e-6,
///     transmission: 0.8, quantum_efficiency: 0.6, integration_time: 1.0e-3,
/// };
/// let quiet = imaging_snr(&r, &DetectorNoise { dark_current: 0.0, read_noise: 0.0 })?;
/// // With no detector noise the photons' own shot noise is left: SNR = √S.
/// assert!((quiet.snr - quiet.signal.sqrt()).abs() < 1e-9 * quiet.snr);
/// let noisy = imaging_snr(&r, &DetectorNoise { dark_current: 50.0, read_noise: 30.0 })?;
/// assert!(noisy.snr < quiet.snr);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn imaging_snr(r: &Radiometry, noise: &DetectorNoise) -> Result<ImagingSnr, DesignError> {
    let signal = signal_electrons(r)?;
    let dark = non_negative("dark_current", noise.dark_current)? * r.integration_time;
    let read = non_negative("read_noise", noise.read_noise)?;
    let variance = signal + dark + read * read;
    if variance == 0.0 {
        return Err(DesignError::NoSignalNoNoise);
    }
    let sigma = libm::sqrt(variance);
    Ok(ImagingSnr {
        signal,
        noise: sigma,
        snr: signal / sigma,
    })
}
