//! Optical imager design: ground sample distance, swath, MTF chain, pixel SNR and GIQE 5's NIIRS.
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
//!
//! # Image quality: GIQE 5
//!
//! NGA's *General Image Quality Equation (GIQE) Version 5.0* (16 September 2015, Harrington,
//! Blanchard, Salacain, Smith and Amanik) predicts the NIIRS of a well-enhanced panchromatic image
//! from its un-enhanced quality: its equation (2) with Table 2,
//! `9.57 − 3.32 log₁₀ GSD + 3.32 (1 − e^(−1.9/SNR)) log₁₀ RER − 2 (log₁₀ RER)⁴ − 1.8/SNR`, the GSD in
//! inches ([`giqe5_niirs`]). The GSD is the weighted one of its equation (5),
//! `GSD_W = GSD/sin(elevation)^(1/4)` ([`giqe5_weighted_gsd`]), where `GSD` is the pitch over the
//! focal length times the slant range — [`GroundSample::along_track`] — and the elevation, the
//! angle between the ground plane and the line of sight, is `π/2 − θ`. `GSD_W` is the geometric
//! mean of that normal-plane GSD and the ground-plane one, which is itself the geometric mean of
//! [`GroundSample`]'s two. The RER is the weighted one of its equation (7),
//! `(RER_cs · RER_as²)^(1/3)` ([`giqe5_weighted_rer`]). `derivations/giqe5.mac` derives what the
//! code does to the coefficients; the coefficients themselves are a regression's, with a standard
//! error of 0.28 NIIRS over the document's 469 rated images.
//!
//! The RER and the SNR are the caller's. The document defines neither from the MTF or the
//! radiometry — it computes the RER "from the system MTF" and defers both definitions to its
//! reference \[6\] — so the module's [`MtfChain`] and [`imaging_snr`] do not feed them: the SNR of
//! GIQE is not the SNR of one pixel under a given radiance.

use spacelab_core::Vec3;

use super::{
    DesignError, PLANCK, SPEED_OF_LIGHT, Scaled, finite, in_half_open, look, non_negative, positive,
};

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
/// [`DesignError::OutOfDomain`] unless `re` and `altitude` lie in `[2⁻⁵¹⁰, 2⁵¹⁰]` m, `ifov` is
/// finite and positive and `|look_angle| < π/2`; [`DesignError::BeyondLimb`] if the line of sight
/// does not cross the sphere (at the limb itself the cross-track distance has no finite value);
/// [`DesignError::Overflow`] if a distance exceeds the largest double.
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
    let along = finite("along_track", l.slant_range * ifov)?;
    Ok(GroundSample {
        cross_track: finite("cross_track", along / l.cos_incidence)?,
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
/// has no length, or the ray does not enter the surface from outside (`n·u ≥ 0`);
/// [`DesignError::Overflow`] if `(n·δ)/(n·u)` or a component of the result exceeds the largest
/// double.
pub fn ground_displacement(
    line_of_sight: Vec3,
    normal: Vec3,
    slant_range: f64,
    offset: Vec3,
) -> Result<Vec3, DesignError> {
    let rho = positive("slant_range", slant_range)?;
    // Both directions enter only through their own length or a ratio, so a power of two may
    // scale them: exactly, and no length of a finite vector overflows after it.
    let los = power_of_two_scaled(line_of_sight);
    let u = los.scale(1.0 / positive("line_of_sight", los.norm())?);
    let normal = power_of_two_scaled(normal);
    positive("normal", normal.norm())?;
    for (x, quantity) in [
        (offset.x, "offset.x"),
        (offset.y, "offset.y"),
        (offset.z, "offset.z"),
    ] {
        if !x.is_finite() {
            return Err(DesignError::OutOfDomain { quantity, value: x });
        }
    }
    let nu = normal.dot(u);
    if nu >= 0.0 {
        return Err(DesignError::OutOfDomain {
            quantity: "normal . line_of_sight",
            value: nu,
        });
    }
    let ratio = finite("ground_displacement", normal.dot(offset) / nu)?;
    let shift = (offset - u.scale(ratio)).scale(rho);
    for x in [shift.x, shift.y, shift.z] {
        finite("ground_displacement", x)?;
    }
    Ok(shift)
}

/// `v` times the power of two that brings its largest component into `[1/2, 1)`; `v` itself when
/// that component is 0 or not finite.
fn power_of_two_scaled(v: Vec3) -> Vec3 {
    let big = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if big == 0.0 || !big.is_finite() {
        return v;
    }
    let (_, e) = libm::frexp(big);
    Vec3::new(
        libm::scalbn(v.x, -e),
        libm::scalbn(v.y, -e),
        libm::scalbn(v.z, -e),
    )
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
/// [`DesignError::OutOfDomain`] unless `re` and `altitude` lie in `[2⁻⁵¹⁰, 2⁵¹⁰]` m,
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
/// [`DesignError::OutOfDomain`] unless both are finite and positive; [`DesignError::Overflow`]
/// if the cutoff exceeds the largest double.
pub fn diffraction_cutoff(wavelength: f64, f_number: f64) -> Result<f64, DesignError> {
    let product =
        Scaled::of(positive("wavelength", wavelength)?).times(positive("f_number", f_number)?);
    finite("diffraction_cutoff", Scaled::of(1.0).over(product).value())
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
/// `w = 0`. Where `πwf` exceeds the largest double the MTF, at most `1/(πwf) < 2⁻¹⁰²⁴`, is 0.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless both are finite and not negative.
pub fn box_mtf(frequency: f64, width: f64) -> Result<f64, DesignError> {
    let x = Scaled::of(core::f64::consts::PI)
        .times(non_negative("width", width)?)
        .times(non_negative("frequency", frequency)?)
        .value();
    if x == 0.0 {
        return Ok(1.0);
    }
    if x.is_infinite() {
        return Ok(0.0);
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
    // Held apart from its exponent, πσf is `+∞` only when it exceeds the largest double, never
    // `∞ · 0`; the MTF is then `exp(−∞) = 0`.
    let a = Scaled::of(core::f64::consts::PI)
        .times(non_negative("sigma", sigma)?)
        .times(non_negative("frequency", frequency)?)
        .value();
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
/// efficiency outside `(0, 1]`; [`DesignError::Overflow`] if the count exceeds the largest double.
pub fn signal_electrons(r: &Radiometry) -> Result<f64, DesignError> {
    let radiance = non_negative("radiance", r.radiance)?;
    let lambda = positive("wavelength", r.wavelength)?;
    let n = positive("f_number", r.f_number)?;
    let p = positive("pixel_pitch", r.pixel_pitch)?;
    let tau = in_half_open("transmission", r.transmission, 0.0, 1.0)?;
    let qe = in_half_open("quantum_efficiency", r.quantum_efficiency, 0.0, 1.0)?;
    let t = positive("integration_time", r.integration_time)?;
    let aperture = 1.0 + 4.0 * n * n;
    // Past 2⁵⁴ the 1 is below half an ulp of 4N², so 1 + 4N² rounds to 4N², finite or not.
    let aperture = if aperture.is_finite() {
        Scaled::of(aperture)
    } else {
        Scaled::of(4.0).times(n).times(n)
    };
    let power = Scaled::of(core::f64::consts::PI)
        .times(radiance)
        .times(tau)
        .times(p)
        .times(p)
        .over(aperture);
    let electrons = power
        .times(t)
        .times(qe)
        .times(lambda)
        .over(Scaled::of(PLANCK * SPEED_OF_LIGHT));
    finite("signal_electrons", electrons.value())
}

/// The signal-to-noise ratio of an axial pixel with shot, dark-current and read noise.
///
/// # Errors
///
/// Those of [`signal_electrons`]; [`DesignError::OutOfDomain`] for a negative or non-finite dark
/// current or read noise; [`DesignError::NoSignalNoNoise`] when the radiance, the dark current and
/// the read noise are all zero; [`DesignError::Overflow`] if the noise exceeds the largest double.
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
    let sigma = if variance.is_finite() {
        libm::sqrt(variance)
    } else {
        // The variance overflowed: the same sum on every term scaled by 2⁻¹⁰²⁴, whose root is
        // scaled back by 2⁵¹² (a term too small to stay normal there is below the sum's rounding).
        let dark = libm::scalbn(noise.dark_current, -512) * libm::scalbn(r.integration_time, -512);
        let read = libm::scalbn(read, -512);
        let scaled = libm::scalbn(signal, -1024) + dark + read * read;
        finite("noise", libm::scalbn(libm::sqrt(scaled), 512))?
    };
    Ok(ImagingSnr {
        signal,
        noise: sigma,
        snr: signal / sigma,
    })
}

/// GIQE 5's `A0` … `A5`: NGA, *GIQE Version 5.0*, 2015, Table 2.
const GIQE5_A0: f64 = 9.57;
const GIQE5_A1: f64 = -3.32;
const GIQE5_A2: f64 = 3.32;
const GIQE5_A3: f64 = -1.9;
const GIQE5_A4: f64 = -2.0;
const GIQE5_A5: f64 = -1.8;
/// One inch in metres, exact by the international yard and pound agreement (1959).
const INCH: f64 = 0.0254;

/// The lowest target elevation GIQE 5 was estimated on, 8.9° in radians: NGA, *GIQE Version 5.0*,
/// 2015, §2.1, and the least elevation of its §3.1 validation set. Its §5 says "8.5 to 90
/// degrees"; the data's own minimum is taken.
pub const GIQE5_MIN_ELEVATION: f64 = 8.9 * core::f64::consts::PI / 180.0;

/// `Ok(elevation)` inside `[GIQE5_MIN_ELEVATION, π/2]`.
fn giqe5_elevation(elevation: f64) -> Result<f64, DesignError> {
    if (GIQE5_MIN_ELEVATION..=core::f64::consts::FRAC_PI_2).contains(&elevation) {
        Ok(elevation)
    } else {
        Err(DesignError::OutOfDomain {
            quantity: "elevation",
            value: elevation,
        })
    }
}

/// GIQE 5's weighted GSD, `gsd/sin(elevation)^(1/4)` (NGA 2015, eq. (5)): the geometric mean of the
/// normal-plane `gsd` and the ground-plane `gsd/sin(elevation)^(1/2)`. `gsd` is the pixel's pitch
/// over the focal length times the slant range, in any unit, which the result keeps —
/// [`GroundSample::along_track`] on the sphere — and `elevation` the target's, radians,
/// `π/2 − GroundSample::incidence` on the sphere.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless `gsd` is finite and positive and `elevation` lies in
/// `[GIQE5_MIN_ELEVATION, π/2]`; [`DesignError::Overflow`] if the result exceeds the largest double.
pub fn giqe5_weighted_gsd(gsd: f64, elevation: f64) -> Result<f64, DesignError> {
    let gsd = positive("gsd", gsd)?;
    let s = libm::sin(giqe5_elevation(elevation)?);
    finite("giqe5_weighted_gsd", gsd / libm::sqrt(libm::sqrt(s)))
}

/// GIQE 5's weighted RER, `(RER_cs · RER_as²)^(1/3)` (NGA 2015, eq. (7)), from the relative edge
/// responses across and along the scan. The document has the along-scan one the lesser and gives
/// it twice the weight; the lesser takes that weight here whichever it is, as the document's
/// rotation of a smear into the along-scan direction does.
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless both lie in `(0, 1]`: an un-enhanced edge's response to a
/// unit step over one pixel, with a point spread that is nowhere negative.
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::optical::giqe5_weighted_rer;
/// // NGA 2015, Table 3: 0.329 across the scan, 0.302 along it after one pixel of smear.
/// assert_eq!((giqe5_weighted_rer(0.329, 0.302)? * 1e3).round(), 311.0);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn giqe5_weighted_rer(cross_scan: f64, along_scan: f64) -> Result<f64, DesignError> {
    let a = in_half_open("cross_scan_rer", cross_scan, 0.0, 1.0)?;
    let b = in_half_open("along_scan_rer", along_scan, 0.0, 1.0)?;
    let (greater, lesser) = if a >= b { (a, b) } else { (b, a) };
    // By cube roots, so that no product underflows: the result is at least the lesser input.
    let c = libm::cbrt(lesser);
    Ok(libm::cbrt(greater) * c * c)
}

/// GIQE 5's predicted NIIRS (NGA 2015, eq. (2), Table 2) of an image of normal-plane ground sample
/// distance `gsd` metres seen at target elevation `elevation` radians, with the weighted relative
/// edge response `rer` ([`giqe5_weighted_rer`]) and the signal-to-noise ratio `snr` of the
/// un-enhanced image. The GSD enters as [`giqe5_weighted_gsd`] in inches; its logarithm is taken by
/// parts, so a GSD whose value in inches would overflow still has a NIIRS.
///
/// The equation is a regression on images with elevations from 8.9° to 90° and `Q = λN/p` from 1
/// to 2; the document's figures and tables span RER 0.1 to about 0.5, and it finds the equation
/// less precise below an SNR of 5. It is a design estimate with a standard error of 0.28 to 0.40
/// NIIRS, not a measurement. It increases with the RER and with the SNR over the whole domain
/// (`derivations/giqe5.mac` (6)).
///
/// # Errors
///
/// [`DesignError::OutOfDomain`] unless `gsd` and `snr` are finite and positive, `elevation` lies in
/// `[GIQE5_MIN_ELEVATION, π/2]` and `rer` in `(0, 1]`; [`DesignError::Overflow`] if `1.8/snr`
/// exceeds the largest double.
///
/// # Example
///
/// ```
/// use spacelab_sensors::design::optical::giqe5_niirs;
/// // NIIRS 5 is defined at a GSD of 20.8 inches; at RER 1 and an SNR past every noise, GIQE 5
/// // gives 9.57 − 3.32 log₁₀ 20.8 there.
/// let n = giqe5_niirs(20.8 * 0.0254, core::f64::consts::FRAC_PI_2, 1.0, 1e300)?;
/// assert!((n - (9.57 - 3.32 * 20.8f64.log10())).abs() < 1e-14);
/// // Doubling the GSD costs 3.32 log₁₀ 2 ≈ 0.9994 NIIRS, at any RER and SNR.
/// let a = giqe5_niirs(0.5, 1.2, 0.33, 12.0)?;
/// let b = giqe5_niirs(1.0, 1.2, 0.33, 12.0)?;
/// assert!((a - b - 3.32 * 2f64.log10()).abs() < 1e-14);
/// # Ok::<(), spacelab_sensors::design::DesignError>(())
/// ```
pub fn giqe5_niirs(gsd: f64, elevation: f64, rer: f64, snr: f64) -> Result<f64, DesignError> {
    let gsd = positive("gsd", gsd)?;
    let elevation = giqe5_elevation(elevation)?;
    let rer = in_half_open("rer", rer, 0.0, 1.0)?;
    let snr = positive("snr", snr)?;
    let log_gsd = libm::log10(gsd) - libm::log10(INCH) - 0.25 * libm::log10(libm::sin(elevation));
    let l = libm::log10(rer);
    let l2 = l * l;
    // 1 − e^x as −expm1(x): exact where e^x rounds to 1, at a large SNR.
    let interaction = GIQE5_A2 * -libm::expm1(GIQE5_A3 / snr) * l;
    finite(
        "giqe5_niirs",
        GIQE5_A0 + GIQE5_A1 * log_gsd + interaction + GIQE5_A4 * l2 * l2 + GIQE5_A5 / snr,
    )
}
