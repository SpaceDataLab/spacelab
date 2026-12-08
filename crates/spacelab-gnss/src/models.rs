//! Single-frequency propagation-delay models — the ionospheric and tropospheric corrections a
//! receiver applies to a pseudorange, completing the GNSS error budget alongside the orbits.
//!
//! [`klobuchar_iono_delay`] is the broadcast ionosphere model of IS-GPS-200 §20.3.3.5.2.5, the
//! eight α/β coefficients GPS, QZSS and NavIC broadcast in their navigation messages. NavIC's user
//! algorithm (ISRO-IRNSS-ICD-SPS-1.1, Appendix H) is the GPS one step for step; what differs is the
//! carrier the delay is referred to, L1 for GPS and QZSS and L5 for NavIC, so the function takes the
//! constellation and the frequency the delay is wanted at, and scales by `(f_ref/f)²`. Gates:
//! `derivations/klobuchar_reference.mac` (γ₅₁ = (115/154)² exactly, the scaling from the
//! first-order dispersion law, Appendix H against IS-GPS-200 symbolically, and the goldens the
//! module tests hold; `.gp` the second engine) and `derivations/navic_klobuchar_icd.mac`, which
//! reads the pinned ICD: the reference carrier, Appendix H's constants and Table 17's scale factors.
//! [`saastamoinen_zenith_hydrostatic`] and [`saastamoinen_zenith_wet`] are the classic tropospheric
//! zenith delays, projected to a slant path by [`obliquity_mapping`].
//!
//! # Example
//!
//! A mapping function turns a zenith delay into a slant one, so at the zenith it is 1 whatever
//! its coefficients: each Marini continued fraction here is normalised by its own value at
//! `sin ε = 1`, and the Niell height correction is a multiple of `1/sin ε − 1`.
//!
//! ```
//! use core::f64::consts::FRAC_PI_2 as ZENITH;
//! use spacelab_gnss::{gmf_mapping, ionospheric_mapping_factor, niell_mapping, obliquity_mapping};
//! use spacelab_gnss::{vmf1_mapping, vmf3_mapping};
//!
//! let (lat, lon, height, doy) = (0.8, 0.2, 300.0, 150.5);
//! let (ah, aw) = (0.001_21, 0.000_58);
//! let mut factors = vec![obliquity_mapping(ZENITH), ionospheric_mapping_factor(ZENITH, 3.5e5, 6.4e6)];
//! for (hydrostatic, wet) in [
//!     niell_mapping(lat, height, doy, ZENITH),
//!     gmf_mapping(lat, lon, height, doy, ZENITH),
//!     vmf1_mapping(ah, aw, lat, height, doy, ZENITH),
//!     vmf3_mapping(ah, aw, lat, lon, height, doy, ZENITH),
//! ] {
//!     factors.extend([hydrostatic, wet]);
//! }
//! assert!(factors.iter().all(|m| (m - 1.0).abs() < 1e-15));
//! ```

// The Klobuchar/Saastamoinen notation uses single letters; the doc allow covers spec/author names;
// the Niell/GMF coefficient tables are kept byte-identical to the primary source (no digit
// separators); the Niell latitude segment is a small bounded integer index; the GMF `c0h`/`c10h`/
// `c11h` names are the paper's own; the GMF harmonic loops index by degree `n` and order `m`, which
// are also used as arithmetic quantities (m·λ, factorials, powers) alongside a running index `j`.
#![allow(
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::needless_range_loop
)]

use spacelab_autodiff::Scalar;

use crate::combinations::{L1_HZ, L5_HZ};
use crate::gps::GnssSystem;

const PI: f64 = core::f64::consts::PI;
const TAU: f64 = core::f64::consts::TAU;
/// Speed of light, m/s (IS-GPS-200 §20.3.4.3).
const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Reduce `x` into `[0, 86400)` seconds without `f64::rem_euclid` (a `std` method).
fn wrap_day(x: f64) -> f64 {
    x - 86_400.0 * libm::floor(x / 86_400.0)
}

/// A refusal of [`klobuchar_iono_delay`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KlobucharError {
    /// The constellation broadcasts no coefficient set this algorithm evaluates. Galileo broadcasts
    /// NeQuick-G's effective ionisation level instead; BeiDou's D1/D2 coefficients belong to the BDS
    /// user algorithm, which differs from this one and is referred to B1I.
    NoKlobuchar(GnssSystem),
    /// The frequency the delay was asked at is not finite and positive.
    NonPositiveFrequency,
}

impl core::fmt::Display for KlobucharError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoKlobuchar(system) => write!(
                f,
                "{system:?} broadcasts no coefficient set the Klobuchar algorithm of IS-GPS-200 evaluates"
            ),
            Self::NonPositiveFrequency => write!(f, "the frequency is not finite and positive"),
        }
    }
}

impl core::error::Error for KlobucharError {}

/// The carrier a constellation's broadcast Klobuchar delay is referred to, Hz.
///
/// * GPS and QZSS: L1, 1575.42 MHz (IS-GPS-200 §20.3.3.5.2.5).
/// * NavIC: **L5**, 1176.45 MHz. ISRO-IRNSS-ICD-SPS-1.1 (August 2017) addresses the coefficients
///   to single-frequency L5 users (§6.2.5.2) and refers the delay of its Appendix H to L5, an
///   S-band user scaling it by `(f_L5/f_S)²`. The NavIC L1 message's set (`L1NV KLOB`) is taken
///   the same way, unread at source: its ICD, ISRO-NAVIC-ICD-SPS-L1-1.0, is not pinned here.
///
/// # Errors
///
/// [`KlobucharError::NoKlobuchar`] for Galileo and BeiDou.
pub const fn klobuchar_reference_frequency(system: GnssSystem) -> Result<f64, KlobucharError> {
    match system {
        GnssSystem::Gps | GnssSystem::Qzss => Ok(L1_HZ),
        GnssSystem::Navic => Ok(L5_HZ),
        GnssSystem::Galileo | GnssSystem::Beidou => Err(KlobucharError::NoKlobuchar(system)),
    }
}

/// The broadcast (Klobuchar) ionospheric slant delay at `frequency_hz`, **metres**.
///
/// `system` is the constellation that broadcast `alpha`/`beta`. It fixes the carrier the delay is
/// referred to ([`klobuchar_reference_frequency`]), and the delay there is scaled to `frequency_hz`
/// by `(f_ref/f)²`, the first-order dispersion law. The scale is what keeps a NavIC set honest: its
/// delay is an L5 delay, and at L1 it is `γ₅₁ = (115/154)² = 0.5576` of it, not equal to it.
/// At the reference itself the scale is exactly 1, so the value is the algorithm's own, to the bit.
///
/// `lat`/`lon` are the receiver geodetic latitude and longitude, `elevation`/`azimuth` the
/// satellite look angles, all radians; `sod` the broadcasting system's time, seconds of the day
/// (GPS time for GPS and QZSS, NavIC time for NavIC).
///
/// # Errors
///
/// [`KlobucharError::NoKlobuchar`] for a constellation that broadcasts no set this algorithm takes,
/// and [`KlobucharError::NonPositiveFrequency`] when `frequency_hz` is not finite and positive.
#[expect(
    clippy::too_many_arguments,
    reason = "the model's seven inputs, the constellation that fixes its reference and the frequency \
              it is asked at; the C ABI and the Python bridge take the same list"
)]
pub fn klobuchar_iono_delay(
    system: GnssSystem,
    alpha: [f64; 4],
    beta: [f64; 4],
    lat: f64,
    lon: f64,
    elevation: f64,
    azimuth: f64,
    sod: f64,
    frequency_hz: f64,
) -> Result<f64, KlobucharError> {
    let reference = klobuchar_reference_frequency(system)?;
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(KlobucharError::NonPositiveFrequency);
    }
    let ratio = reference / frequency_hz;
    Ok(klobuchar_at_reference(alpha, beta, lat, lon, elevation, azimuth, sod) * (ratio * ratio))
}

/// IS-GPS-200 §20.3.3.5.2.5's delay at the carrier the coefficients are referred to, metres.
fn klobuchar_at_reference(
    alpha: [f64; 4],
    beta: [f64; 4],
    lat: f64,
    lon: f64,
    elevation: f64,
    azimuth: f64,
    sod: f64,
) -> f64 {
    // The algorithm works in semicircles (1 sc = π rad); azimuth stays in radians for sin/cos.
    let e = elevation / PI;
    let phi_u = lat / PI;
    let lam_u = lon / PI;

    let psi = 0.0137 / (e + 0.11) - 0.022; // Earth-centred angle, sc
    let phi_i = (phi_u + psi * libm::cos(azimuth)).clamp(-0.416, 0.416); // sub-ionospheric lat
    let lam_i = lam_u + psi * libm::sin(azimuth) / libm::cos(phi_i * PI); // sub-ionospheric lon
    let phi_m = phi_i + 0.064 * libm::cos((lam_i - 1.617) * PI); // geomagnetic lat

    let t = wrap_day(43_200.0 * lam_i + sod); // local time, s
    let f = 1.0 + 16.0 * libm::pow(0.53 - e, 3.0); // obliquity factor

    let amp = (alpha[0] + phi_m * (alpha[1] + phi_m * (alpha[2] + phi_m * alpha[3]))).max(0.0);
    let per = (beta[0] + phi_m * (beta[1] + phi_m * (beta[2] + phi_m * beta[3]))).max(72_000.0);
    let x = 2.0 * PI * (t - 50_400.0) / per;

    let seconds = if libm::fabs(x) < 1.57 {
        f * (5.0e-9 + amp * (1.0 - x * x / 2.0 + x * x * x * x / 24.0))
    } else {
        f * 5.0e-9
    };
    seconds * SPEED_OF_LIGHT
}

/// The Saastamoinen zenith **hydrostatic** (dry) tropospheric delay, metres. `pressure` is the total
/// surface pressure in hPa, `lat` the geodetic latitude (rad), `height` the ellipsoidal height (m).
/// At sea level and mid-latitude this is ≈ 2.3 m — the bulk of the tropospheric delay.
#[must_use]
pub fn saastamoinen_zenith_hydrostatic(pressure: f64, lat: f64, height: f64) -> f64 {
    0.002_276_8 * pressure / (1.0 - 0.002_66 * libm::cos(2.0 * lat) - 0.000_000_28 * height)
}

/// The Saastamoinen zenith **wet** tropospheric delay, metres, from the surface temperature `temp_k`
/// (K) and the partial pressure of water vapour `e_hpa` (hPa). Small (cm–dm) and highly variable.
#[must_use]
pub fn saastamoinen_zenith_wet(temp_k: f64, e_hpa: f64) -> f64 {
    0.002_277 * (1255.0 / temp_k + 0.05) * e_hpa
}

/// The simple obliquity mapping `1/sin(elevation)` that projects a zenith delay onto a slant path
/// (Saastamoinen's own cosecant projection). `elevation` in radians.
///
/// Generic over [`Scalar`] like every mapping function in this module: see `niell_fraction` for
/// why the elevation argument, and only the elevation argument, carries the type parameter.
#[must_use]
pub fn obliquity_mapping<S: Scalar>(elevation: S) -> S {
    S::from_f64(1.0) / elevation.sin()
}

// Niell (1996) mapping-function coefficient tables at latitudes 15°/30°/45°/60°/75°.
// Source: A. E. Niell, "Global mapping functions for the atmosphere delay at radio wavelengths",
// J. Geophys. Res. 101(B2), 3227–3246 (1996), doi:10.1029/95JB03048.
const NIELL_AH_AVG: [f64; 5] = [
    1.2769934e-3,
    1.2683230e-3,
    1.2465397e-3,
    1.2196049e-3,
    1.2045996e-3,
];
const NIELL_BH_AVG: [f64; 5] = [
    2.9153695e-3,
    2.9152299e-3,
    2.9288445e-3,
    2.9022565e-3,
    2.9024912e-3,
];
const NIELL_CH_AVG: [f64; 5] = [
    62.610505e-3,
    62.837393e-3,
    63.721774e-3,
    63.824265e-3,
    64.258455e-3,
];
const NIELL_AH_AMP: [f64; 5] = [0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5];
const NIELL_BH_AMP: [f64; 5] = [0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5];
const NIELL_CH_AMP: [f64; 5] = [0.0, 9.0128400e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5];
const NIELL_AW: [f64; 5] = [
    5.8021897e-4,
    5.6794847e-4,
    5.8118019e-4,
    5.9727542e-4,
    6.1641693e-4,
];
const NIELL_BW: [f64; 5] = [
    1.4275268e-3,
    1.5138625e-3,
    1.4572752e-3,
    1.5007428e-3,
    1.7599082e-3,
];
const NIELL_CW: [f64; 5] = [
    4.3472961e-2,
    4.6729510e-2,
    4.3908931e-2,
    4.4626982e-2,
    5.4736038e-2,
];

/// Piecewise-linear interpolation of a Niell table over the 15°…75° latitude nodes (15° spacing),
/// clamped to the table range. `lat_deg` is the absolute geodetic latitude in degrees.
fn niell_interp(table: &[f64; 5], lat_deg: f64) -> f64 {
    let x = lat_deg.clamp(15.0, 75.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "(x - 15) / 15 is in [0, 4] after the clamp, and NaN casts to 0"
    )]
    let seg = (((x - 15.0) / 15.0) as usize).min(3);
    let x0 = 15.0 + 15.0 * seg as f64;
    let frac = (x - x0) / 15.0;
    table[seg] + frac * (table[seg + 1] - table[seg])
}

/// The normalized Marini/Herring continued fraction `m(a,b,c,ε)` shared by every Niell factor.
///
/// **Only `elevation` is generic.** The `a`, `b` and `c` coefficients come from a table, a
/// spherical-harmonic expansion or a numerical weather model — they are constants of the
/// observation, not functions of the satellite state, and lifting them into the dual would carry
/// derivative slots that are structurally zero through every one of these evaluations.
///
/// The elevation is the one argument that moves with the orbit, and it is the reason this signature
/// changed at all: `spacelab_estimation::SlantDelay` is stated over [`Scalar`] because a delay
/// evaluated at `f64` enters a filter with a **zero** elevation partial, and `∂m/∂ε` at 10° is the
/// largest term in a tropospheric correction's own Jacobian. At `S = f64` every operation below is
/// the one that was here before, in the same order, so the published-value tests are unchanged.
fn niell_fraction<S: Scalar>(a: f64, b: f64, c: f64, elevation: S) -> S {
    let sin_e = elevation.sin();
    let num = 1.0 + a / (1.0 + b / (1.0 + c));
    let den = sin_e + S::from_f64(a) / (sin_e + S::from_f64(b) / (sin_e + S::from_f64(c)));
    S::from_f64(num) / den
}

/// The Niell (1996) tropospheric mapping functions `(hydrostatic, wet)` — the accurate replacement
/// for [`obliquity_mapping`]. `latitude` (geodetic, rad), `height` (ellipsoidal, m), `day_of_year`
/// (counted from January 0.0 UTC: 1.0 at 1 January 0h, fraction allowed), `elevation` (rad).
///
/// The hydrostatic factor is latitude- and season-dependent (a cosine of day-of-year about day 28,
/// shifted half a year in the southern hemisphere) with a height correction; the wet factor is
/// latitude-dependent only. Ported from Orekit's `NiellMappingFunctionModel`.
#[must_use]
pub fn niell_mapping<S: Scalar>(
    latitude: f64,
    height: f64,
    day_of_year: f64,
    elevation: S,
) -> (S, S) {
    let lat_deg = libm::fabs(latitude) * 180.0 / PI;
    let t0 = if latitude < 0.0 { 28.0 + 183.0 } else { 28.0 };
    let cos_coef = libm::cos(2.0 * PI * (day_of_year - t0) / 365.25);

    let ah = niell_interp(&NIELL_AH_AVG, lat_deg) - niell_interp(&NIELL_AH_AMP, lat_deg) * cos_coef;
    let bh = niell_interp(&NIELL_BH_AVG, lat_deg) - niell_interp(&NIELL_BH_AMP, lat_deg) * cos_coef;
    let ch = niell_interp(&NIELL_CH_AVG, lat_deg) - niell_interp(&NIELL_CH_AMP, lat_deg) * cos_coef;

    // Height correction (Niell Eqs. 4/6/7): the coefficients are fixed, height in km.
    let sin_e = elevation.sin();
    let correction = (S::from_f64(1.0) / sin_e
        - niell_fraction(2.53e-5, 5.49e-3, 1.14e-3, elevation))
        * S::from_f64(height.max(0.0) / 1000.0);

    let hydrostatic = niell_fraction(ah, bh, ch, elevation) + correction;
    let wet = niell_fraction(
        niell_interp(&NIELL_AW, lat_deg),
        niell_interp(&NIELL_BW, lat_deg),
        niell_interp(&NIELL_CW, lat_deg),
        elevation,
    );
    (hydrostatic, wet)
}

/// GMF multiplicative factor applied to every spherical-harmonic coefficient (Böhm et al. 2006).
const GMF_FACTOR: f64 = 1.0e-5;

const GMF_AH_MEAN: [f64; 55] = [
    1.2517e02, 8.503e-01, 6.936e-02, -6.760e+00, 1.771e-01, 1.130e-02, 5.963e-01, 1.808e-02,
    2.801e-03, -1.414e-03, -1.212e+00, 9.300e-02, 3.683e-03, 1.095e-03, 4.671e-05, 3.959e-01,
    -3.867e-02, 5.413e-03, -5.289e-04, 3.229e-04, 2.067e-05, 3.000e-01, 2.031e-02, 5.900e-03,
    4.573e-04, -7.619e-05, 2.327e-06, 3.845e-06, 1.182e-01, 1.158e-02, 5.445e-03, 6.219e-05,
    4.204e-06, -2.093e-06, 1.540e-07, -4.280e-08, -4.751e-01, -3.490e-02, 1.758e-03, 4.019e-04,
    -2.799e-06, -1.287e-06, 5.468e-07, 7.580e-08, -6.300e-09, -1.160e-01, 8.301e-03, 8.771e-04,
    9.955e-05, -1.718e-06, -2.012e-06, 1.170e-08, 1.790e-08, -1.300e-09, 1.000e-10,
];

const GMF_BH_MEAN: [f64; 55] = [
    0.000e+00, 0.000e+00, 3.249e-02, 0.000e+00, 3.324e-02, 1.850e-02, 0.000e+00, -1.115e-01,
    2.519e-02, 4.923e-03, 0.000e+00, 2.737e-02, 1.595e-02, -7.332e-04, 1.933e-04, 0.000e+00,
    -4.796e-02, 6.381e-03, -1.599e-04, -3.685e-04, 1.815e-05, 0.000e+00, 7.033e-02, 2.426e-03,
    -1.111e-03, -1.357e-04, -7.828e-06, 2.547e-06, 0.000e+00, 5.779e-03, 3.133e-03, -5.312e-04,
    -2.028e-05, 2.323e-07, -9.100e-08, -1.650e-08, 0.000e+00, 3.688e-02, -8.638e-04, -8.514e-05,
    -2.828e-05, 5.403e-07, 4.390e-07, 1.350e-08, 1.800e-09, 0.000e+00, -2.736e-02, -2.977e-04,
    8.113e-05, 2.329e-07, 8.451e-07, 4.490e-08, -8.100e-09, -1.500e-09, 2.000e-10,
];

const GMF_AH_AMPL: [f64; 55] = [
    -2.738e-01, -2.837e+00, 1.298e-02, -3.588e-01, 2.413e-02, 3.427e-02, -7.624e-01, 7.272e-02,
    2.160e-02, -3.385e-03, 4.424e-01, 3.722e-02, 2.195e-02, -1.503e-03, 2.426e-04, 3.013e-01,
    5.762e-02, 1.019e-02, -4.476e-04, 6.790e-05, 3.227e-05, 3.123e-01, -3.535e-02, 4.840e-03,
    3.025e-06, -4.363e-05, 2.854e-07, -1.286e-06, -6.725e-01, -3.730e-02, 8.964e-04, 1.399e-04,
    -3.990e-06, 7.431e-06, -2.796e-07, -1.601e-07, 4.068e-02, -1.352e-02, 7.282e-04, 9.594e-05,
    2.070e-06, -9.620e-08, -2.742e-07, -6.370e-08, -6.300e-09, 8.625e-02, -5.971e-03, 4.705e-04,
    2.335e-05, 4.226e-06, 2.475e-07, -8.850e-08, -3.600e-08, -2.900e-09, 0.000e+00,
];

const GMF_BH_AMPL: [f64; 55] = [
    0.000e+00, 0.000e+00, -1.136e-01, 0.000e+00, -1.868e-01, -1.399e-02, 0.000e+00, -1.043e-01,
    1.175e-02, -2.240e-03, 0.000e+00, -3.222e-02, 1.333e-02, -2.647e-03, -2.316e-05, 0.000e+00,
    5.339e-02, 1.107e-02, -3.116e-03, -1.079e-04, -1.299e-05, 0.000e+00, 4.861e-03, 8.891e-03,
    -6.448e-04, -1.279e-05, 6.358e-06, -1.417e-07, 0.000e+00, 3.041e-02, 1.150e-03, -8.743e-04,
    -2.781e-05, 6.367e-07, -1.140e-08, -4.200e-08, 0.000e+00, -2.982e-02, -3.000e-03, 1.394e-05,
    -3.290e-05, -1.705e-07, 7.440e-08, 2.720e-08, -6.600e-09, 0.000e+00, 1.236e-02, -9.981e-04,
    -3.792e-05, -1.355e-05, 1.162e-06, -1.789e-07, 1.470e-08, -2.400e-09, -4.000e-10,
];

const GMF_AW_MEAN: [f64; 55] = [
    5.640e+01, 1.555e+00, -1.011e+00, -3.975e+00, 3.171e-02, 1.065e-01, 6.175e-01, 1.376e-01,
    4.229e-02, 3.028e-03, 1.688e+00, -1.692e-01, 5.478e-02, 2.473e-02, 6.059e-04, 2.278e+00,
    6.614e-03, -3.505e-04, -6.697e-03, 8.402e-04, 7.033e-04, -3.236e+00, 2.184e-01, -4.611e-02,
    -1.613e-02, -1.604e-03, 5.420e-05, 7.922e-05, -2.711e-01, -4.406e-01, -3.376e-02, -2.801e-03,
    -4.090e-04, -2.056e-05, 6.894e-06, 2.317e-06, 1.941e+00, -2.562e-01, 1.598e-02, 5.449e-03,
    3.544e-04, 1.148e-05, 7.503e-06, -5.667e-07, -3.660e-08, 8.683e-01, -5.931e-02, -1.864e-03,
    -1.277e-04, 2.029e-04, 1.269e-05, 1.629e-06, 9.660e-08, -1.015e-07, -5.000e-10,
];

const GMF_BW_MEAN: [f64; 55] = [
    0.000e+00, 0.000e+00, 2.592e-01, 0.000e+00, 2.974e-02, -5.471e-01, 0.000e+00, -5.926e-01,
    -1.030e-01, -1.567e-02, 0.000e+00, 1.710e-01, 9.025e-02, 2.689e-02, 2.243e-03, 0.000e+00,
    3.439e-01, 2.402e-02, 5.410e-03, 1.601e-03, 9.669e-05, 0.000e+00, 9.502e-02, -3.063e-02,
    -1.055e-03, -1.067e-04, -1.130e-04, 2.124e-05, 0.000e+00, -3.129e-01, 8.463e-03, 2.253e-04,
    7.413e-05, -9.376e-05, -1.606e-06, 2.060e-06, 0.000e+00, 2.739e-01, 1.167e-03, -2.246e-05,
    -1.287e-04, -2.438e-05, -7.561e-07, 1.158e-06, 4.950e-08, 0.000e+00, -1.344e-01, 5.342e-03,
    3.775e-04, -6.756e-05, -1.686e-06, -1.184e-06, 2.768e-07, 2.730e-08, 5.700e-09,
];

const GMF_AW_AMPL: [f64; 55] = [
    1.023e-01, -2.695e+00, 3.417e-01, -1.405e-01, 3.175e-01, 2.116e-01, 3.536e+00, -1.505e-01,
    -1.660e-02, 2.967e-02, 3.819e-01, -1.695e-01, -7.444e-02, 7.409e-03, -6.262e-03, -1.836e+00,
    -1.759e-02, -6.256e-02, -2.371e-03, 7.947e-04, 1.501e-04, -8.603e-01, -1.360e-01, -3.629e-02,
    -3.706e-03, -2.976e-04, 1.857e-05, 3.021e-05, 2.248e+00, -1.178e-01, 1.255e-02, 1.134e-03,
    -2.161e-04, -5.817e-06, 8.836e-07, -1.769e-07, 7.313e-01, -1.188e-01, 1.145e-02, 1.011e-03,
    1.083e-04, 2.570e-06, -2.140e-06, -5.710e-08, 2.000e-08, -1.632e+00, -6.948e-03, -3.893e-03,
    8.592e-04, 7.577e-05, 4.539e-06, -3.852e-07, -2.213e-07, -1.370e-08, 5.800e-09,
];

const GMF_BW_AMPL: [f64; 55] = [
    0.000e+00, 0.000e+00, -8.865e-02, 0.000e+00, -4.309e-01, 6.340e-02, 0.000e+00, 1.162e-01,
    6.176e-02, -4.234e-03, 0.000e+00, 2.530e-01, 4.017e-02, -6.204e-03, 4.977e-03, 0.000e+00,
    -1.737e-01, -5.638e-03, 1.488e-04, 4.857e-04, -1.809e-04, 0.000e+00, -1.514e-01, -1.685e-02,
    5.333e-03, -7.611e-05, 2.394e-05, 8.195e-06, 0.000e+00, 9.326e-02, -1.275e-02, -3.071e-04,
    5.374e-05, -3.391e-05, -7.436e-06, 6.747e-07, 0.000e+00, -8.637e-02, -3.807e-03, -6.833e-04,
    -3.861e-05, -2.268e-05, 1.454e-06, 3.860e-07, -1.068e-07, 0.000e+00, -2.658e-02, -1.947e-03,
    7.131e-04, -3.506e-05, 1.885e-07, 5.792e-07, 3.990e-08, 2.000e-08, -5.700e-09,
];

/// Exact factorial in `f64` (all arguments here are `<= 18`, representable without rounding).
fn gmf_factorial(n: usize) -> f64 {
    // A range iterator, not a hand-incremented counter: `i += 1` mutated to `i *= 1` pins the
    // index at 2 and the loop never ends. `gmf_ipow` below already has the safe form.
    (2..=n).map(|i| i as f64).product()
}

/// Integer power by repeated multiplication — matches Orekit's `FastMath.pow(double, int)` and keeps
/// the correct sign for a negative base (southern-hemisphere `sin(latitude) < 0`).
fn gmf_ipow(base: f64, exp: u32) -> f64 {
    let mut acc = 1.0;
    for _ in 0..exp {
        acc *= base;
    }
    acc
}

/// Unnormalized associated Legendre functions `P(n,m)(t)` for `n, m <= 9`, in the Heiskanen & Moritz
/// (1967, eq. 1-62) closed form used by Orekit's `LegendrePolynomials`. Returned as `p[n][m]`.
fn gmf_legendre(t: f64) -> [[f64; 10]; 10] {
    let t2 = t * t;
    let mut p = [[0.0_f64; 10]; 10];
    for n in 0..=9usize {
        for m in 0..=n {
            let r = (n - m) / 2;
            let mut sum = 0.0;
            for k in 0..=r {
                let sign = if k & 1 == 0 { 1.0 } else { -1.0 };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "n is at most 9 by the loop bounds, so the exponent is at most 9"
                )]
                let term = sign * gmf_factorial(2 * n - 2 * k)
                    / (gmf_factorial(k) * gmf_factorial(n - k) * gmf_factorial(n - m - 2 * k))
                    * gmf_ipow(t, (n - m - 2 * k) as u32);
                sum += term;
            }
            p[n][m] = libm::pow(2.0, -(n as f64)) * libm::pow(1.0 - t2, 0.5 * m as f64) * sum;
        }
    }
    p
}

/// The Global Mapping Function (GMF) tropospheric mapping factors `(hydrostatic, wet)` of
/// Böhm et al. 2006 — a spherical-harmonic (degree/order 9) empirical model, consistent with VMF1,
/// needing only station location and date. `latitude`/`longitude` are geodetic radians, `height` the
/// height above the ellipsoid (m), `day_of_year` the day of year counted from January 0.0 UTC (1.0 at
/// 1 January 0h, fraction allowed), `elevation` radians.
///
/// As the IERS Conventions (2010) routine `GMF.F` writes it, with the phase `u = 2π(doy − 28)/365.25`:
/// each `a` coefficient is `Σ (mean + ampl·cos u)·P(n,m)(sin φ)·(cos mλ + sin mλ)` over the harmonics,
/// one phase on both hemispheres since the expansion is global, and the hydrostatic `c` is
/// `c0h + ((cos(u + ψ) + 1)·c11h/2 + c10h)(1 − cos φ)` with `ψ = π` south of the equator. The factors
/// then follow the Marini continued fraction with the Niell hydrostatic height correction. `GMF.F`
/// counts its days from 28 January 1980, so its phase runs ahead of this calendar one by the part of a
/// day the 365.25-day cycle has drifted (0.75 day in 2009). `derivations/gnss_mapping.mac`.
#[must_use]
pub fn gmf_mapping<S: Scalar>(
    latitude: f64,
    longitude: f64,
    height: f64,
    day_of_year: f64,
    elevation: S,
) -> (S, S) {
    // Hydrostatic b and c coefficients (Böhm et al. 2006); c depends on hemisphere and season.
    let bh = 0.0029;
    let c0h = 0.062;
    let (c10h, c11h, psi) = if latitude < 0.0 {
        (0.002, 0.007, PI) // southern hemisphere
    } else {
        (0.001, 0.005, 0.0) // northern hemisphere
    };
    let phase = (day_of_year - 28.0) / 365.25 * TAU;
    let ch =
        c0h + ((libm::cos(phase + psi) + 1.0) * (c11h / 2.0) + c10h) * (1.0 - libm::cos(latitude));

    // Wet b and c coefficients (Böhm et al. 2006), fixed.
    let bw = 0.00146;
    let cw = 0.04391;

    // Spherical-harmonic series for the a coefficients, Pnm(sin φ) to degree/order 9.
    let p = gmf_legendre(libm::sin(latitude));
    let mut a0_hydro = 0.0;
    let mut ampl_hydro = 0.0;
    let mut a0_wet = 0.0;
    let mut ampl_wet = 0.0;
    let mut j = 0;
    for n in 0..=9usize {
        for m in 0..=n {
            let arg = m as f64 * longitude;
            let (sin_ml, cos_ml) = (libm::sin(arg), libm::cos(arg));
            let pnm = p[n][m];
            a0_hydro +=
                (GMF_AH_MEAN[j] * pnm * cos_ml + GMF_BH_MEAN[j] * pnm * sin_ml) * GMF_FACTOR;
            a0_wet += (GMF_AW_MEAN[j] * pnm * cos_ml + GMF_BW_MEAN[j] * pnm * sin_ml) * GMF_FACTOR;
            ampl_hydro +=
                (GMF_AH_AMPL[j] * pnm * cos_ml + GMF_BH_AMPL[j] * pnm * sin_ml) * GMF_FACTOR;
            ampl_wet +=
                (GMF_AW_AMPL[j] * pnm * cos_ml + GMF_BW_AMPL[j] * pnm * sin_ml) * GMF_FACTOR;
            j += 1;
        }
    }
    let seasonal = libm::cos(phase);
    let ah = a0_hydro + ampl_hydro * seasonal;
    let aw = a0_wet + ampl_wet * seasonal;

    // Marini continued fraction (shared with Niell) plus the Niell hydrostatic height correction.
    let sin_e = elevation.sin();
    let correction = (S::from_f64(1.0) / sin_e
        - niell_fraction(2.53e-5, 5.49e-3, 1.14e-3, elevation))
        * S::from_f64(height.max(0.0) / 1000.0);
    let hydrostatic = niell_fraction(ah, bh, ch, elevation) + correction;
    let wet = niell_fraction(aw, bw, cw, elevation);
    (hydrostatic, wet)
}

/// The Vienna Mapping Function VMF1 tropospheric mapping factors `(hydrostatic, wet)` of
/// Böhm et al. (2006). The `ah`/`aw` a-coefficients are **caller-supplied** (they come from numerical
/// weather models — Orekit's `ViennaACoefficients` / `ConstantViennaAProvider`), while the `b`/`c`
/// coefficients are fixed: the hydrostatic `c` is [`gmf_mapping`]'s, `c0h + ((cos(u + ψ) + 1)·c11h/2 +
/// c10h)(1 − cos φ)` with `u = 2π(doy − 28)/365.25` and `ψ = π` south of the equator, and the
/// hydrostatic factor carries the Niell (1996) height correction (the wet factor does not), as the
/// IERS Conventions (2010) routine `VMF1_HT.F` writes it. `latitude` (geodetic, rad), `height` (m
/// above the ellipsoid), `day_of_year` (counted from January 0.0 UTC: 1.0 at 1 January 0h, fraction
/// allowed), `elevation` (rad). `derivations/gnss_mapping.mac`.
#[must_use]
pub fn vmf1_mapping<S: Scalar>(
    ah: f64,
    aw: f64,
    latitude: f64,
    height: f64,
    day_of_year: f64,
    elevation: S,
) -> (S, S) {
    // Hydrostatic b and c coefficients; c depends on hemisphere and season.
    let bh = 0.0029;
    let c0h = 0.062;
    let (c10h, c11h, psi) = if latitude < 0.0 {
        (0.002, 0.007, PI) // southern hemisphere
    } else {
        (0.001, 0.005, 0.0) // northern hemisphere
    };
    let phase = (day_of_year - 28.0) / 365.25 * TAU;
    let ch =
        c0h + ((libm::cos(phase + psi) + 1.0) * (c11h / 2.0) + c10h) * (1.0 - libm::cos(latitude));

    // Wet b and c coefficients, fixed.
    let bw = 0.00146;
    let cw = 0.04391;

    // Shared continued fraction, plus the Niell hydrostatic height correction (Eqs. 4/6/7).
    let sin_e = elevation.sin();
    let correction = (S::from_f64(1.0) / sin_e
        - niell_fraction(2.53e-5, 5.49e-3, 1.14e-3, elevation))
        * S::from_f64(height.max(0.0) / 1000.0);
    let hydrostatic = niell_fraction(ah, bh, ch, elevation) + correction;
    let wet = niell_fraction(aw, bw, cw, elevation);
    (hydrostatic, wet)
}

// VMF3 empirical coefficient tables (Landskron & Böhm 2018): a Legendre-in-latitude,
// Fourier-in-longitude spherical-harmonic expansion to degree/order 12. `*_A` hold the a_nm (cosine)
// coefficients, `*_B` the b_nm (sine) coefficients; each of the 91 rows (n = 0..12, m = 0..n) carries
// the five seasonal components (A0, A1, B1, A2, B2). Transcribed byte-identical from Orekit's
// ViennaThree `LegendreFunctions` (BH/BW/CH/CW arrays); Java's bare `0` is written as Rust `0.0`.
/// One VMF3 coefficient table: 91 spherical-harmonic rows (n = 0..12, m = 0..n), each with the five
/// seasonal components (A0, A1, B1, A2, B2).
type Vmf3Table = [[f64; 5]; 91];

const BH_A: [[f64; 5]; 91] = [
    [
        0.00271285863109945,
        -1.39197786008938e-06,
        1.34955672002719e-06,
        2.71686279717968e-07,
        1.56659301773925e-06,
    ],
    [
        9.80476624811974e-06,
        -5.83922611260673e-05,
        -2.07307023860417e-05,
        1.14628726961148e-06,
        4.93610283608719e-06,
    ],
    [
        -1.03443106534268e-05,
        -2.05536138785961e-06,
        2.09692641914244e-06,
        -1.55491034130965e-08,
        -1.89706404675801e-07,
    ],
    [
        -3.00353961749658e-05,
        2.37284447073503e-05,
        2.02236885378918e-05,
        1.69276006349609e-06,
        8.72156681243892e-07,
    ],
    [
        -7.99121077044035e-07,
        -5.39048313389504e-06,
        -4.21234502039861e-06,
        -2.70944149806894e-06,
        -6.80894455531746e-07,
    ],
    [
        7.51439609883296e-07,
        3.85509708865520e-07,
        4.41508016098164e-08,
        -2.07507808307757e-08,
        4.95354985050743e-08,
    ],
    [
        2.21790962160087e-05,
        -5.56986238775212e-05,
        -1.81287885563308e-05,
        -4.41076013532589e-06,
        4.93573223917278e-06,
    ],
    [
        -4.47639989737328e-06,
        -2.60452893072120e-06,
        2.56376320011189e-06,
        4.41600992220479e-07,
        2.93437730332869e-07,
    ],
    [
        8.14992682244945e-07,
        2.03945571424434e-07,
        1.11832498659806e-08,
        3.25756664234497e-08,
        3.01029040414968e-08,
    ],
    [
        -7.96927680907488e-08,
        -3.66953150925865e-08,
        -6.74742632186619e-09,
        -1.30315731273651e-08,
        -2.00748924306947e-09,
    ],
    [
        -2.16138375166934e-05,
        1.67350317962556e-05,
        1.93768260076821e-05,
        1.99595120161850e-06,
        -2.42463528222014e-06,
    ],
    [
        5.34360283708044e-07,
        -3.64189022040600e-06,
        -2.99935375194279e-06,
        -2.06880962903922e-06,
        -9.40815692626002e-07,
    ],
    [
        6.80235884441822e-07,
        1.33023436079845e-07,
        -1.80349593705226e-08,
        2.51276252565192e-08,
        -1.43240592002794e-09,
    ],
    [
        -7.13790897253802e-08,
        7.81998506267559e-09,
        1.13826909570178e-09,
        -5.89629600214654e-09,
        -4.20760865522804e-09,
    ],
    [
        -5.80109372399116e-09,
        1.13702284491976e-09,
        7.29046067602764e-10,
        -9.10468988754012e-10,
        -2.58814364808642e-10,
    ],
    [
        1.75558618192965e-05,
        -2.85579168876063e-05,
        -1.47442190284602e-05,
        -6.29300414335248e-06,
        -5.12204538913460e-07,
    ],
    [
        -1.90788558291310e-06,
        -1.62144845155361e-06,
        7.57239241641566e-07,
        6.93365788711348e-07,
        6.88855644570695e-07,
    ],
    [
        2.27050351488552e-07,
        1.03925791277660e-07,
        -3.31105076632079e-09,
        2.88065761026675e-08,
        -8.00256848229136e-09,
    ],
    [
        -2.77028851807614e-08,
        -5.96251132206930e-09,
        2.95987495527251e-10,
        -5.87644249625625e-09,
        -3.28803981542337e-09,
    ],
    [
        -1.89918479865558e-08,
        3.54083436578857e-09,
        8.10617835854935e-10,
        4.99207055948336e-10,
        -1.52691648387663e-10,
    ],
    [
        1.04022499586096e-09,
        -2.36437143845013e-10,
        -2.25110813484842e-10,
        -7.39850069252329e-11,
        7.95929405440911e-11,
    ],
    [
        -3.11579421267630e-05,
        -3.43576336877494e-06,
        5.81663608263384e-06,
        8.31534700351802e-07,
        4.02619520312154e-06,
    ],
    [
        6.00037066879001e-07,
        -1.12538760056168e-07,
        -3.86745332115590e-07,
        -3.88218746020826e-07,
        -6.83764967176388e-07,
    ],
    [
        -9.79583981249316e-08,
        9.14964449851003e-08,
        4.77779838549237e-09,
        2.44283811750703e-09,
        -6.26361079345158e-09,
    ],
    [
        -2.37742207548109e-08,
        -5.53336301671633e-09,
        -3.73625445257115e-09,
        -1.92304189572886e-09,
        -7.18681390197449e-09,
    ],
    [
        -6.58203463929583e-09,
        9.28456148541896e-10,
        2.47218904311077e-10,
        1.10664919110218e-10,
        -4.20390976974043e-11,
    ],
    [
        9.45857603373426e-10,
        -3.29683402990254e-11,
        -8.15440375865127e-11,
        -1.21615589356628e-12,
        -9.70713008848085e-12,
    ],
    [
        1.61377382316176e-10,
        6.84326027598147e-12,
        -4.66898885683671e-12,
        2.31211355085535e-12,
        2.39195112937346e-12,
    ],
    [
        2.99634365075821e-07,
        8.14391615472128e-06,
        6.70458490942443e-06,
        -9.92542646762000e-07,
        -3.04078064992750e-06,
    ],
    [
        -6.52697933801393e-07,
        2.87255329776428e-07,
        -1.78227609772085e-08,
        2.65525429849935e-07,
        8.60650570551813e-08,
    ],
    [
        -1.62727164011710e-07,
        1.09102479325892e-07,
        4.97827431850001e-09,
        7.86649963082937e-11,
        -6.67193813407656e-09,
    ],
    [
        -2.96370000987760e-09,
        1.20008401576557e-09,
        1.75885448022883e-09,
        -1.74756709684384e-09,
        3.21963061454248e-09,
    ],
    [
        -9.91101697778560e-10,
        7.54541713140752e-10,
        -2.95880967800875e-10,
        1.81009160501278e-10,
        8.31547411640954e-11,
    ],
    [
        1.21268051949609e-10,
        -5.93572774509587e-11,
        -5.03295034994351e-11,
        3.05383430975252e-11,
        3.56280438509939e-11,
    ],
    [
        6.92012970333794e-11,
        -9.02885345797597e-12,
        -3.44151832744880e-12,
        2.03164894681921e-12,
        -5.44852265137606e-12,
    ],
    [
        5.56731263672800e-12,
        3.57272150106101e-12,
        2.25885622368678e-12,
        -2.44508240047675e-13,
        -6.83314378535235e-13,
    ],
    [
        3.96883487797254e-06,
        -4.57100506169608e-06,
        -3.30208117813256e-06,
        3.32599719134845e-06,
        4.26539325549339e-06,
    ],
    [
        1.10123151770973e-06,
        4.58046760144882e-07,
        1.86831972581926e-07,
        -1.60092770735081e-07,
        -5.58956114867062e-07,
    ],
    [
        -3.40344900506653e-08,
        2.87649741373047e-08,
        -1.83929753066251e-08,
        -9.74179203885847e-09,
        -2.42064137485043e-09,
    ],
    [
        -6.49731596932566e-09,
        -3.07048108404447e-09,
        -2.84380614669848e-09,
        1.55123146524283e-09,
        4.53694984588346e-10,
    ],
    [
        5.45175793803325e-10,
        -3.73287624700125e-10,
        -1.16293122618336e-10,
        7.25845618602690e-11,
        -4.34112440021627e-11,
    ],
    [
        1.89481447552805e-10,
        3.67431482211078e-12,
        -1.72180065021194e-11,
        1.47046319023226e-11,
        1.31920481414062e-11,
    ],
    [
        2.10125915737167e-12,
        -3.08420783495975e-12,
        -4.87748712363020e-12,
        1.16363599902490e-14,
        1.26698255558605e-13,
    ],
    [
        -8.07894928696254e-12,
        9.19344620512607e-13,
        3.26929173307443e-13,
        2.00438149416495e-13,
        -9.57035765212079e-15,
    ],
    [
        1.38737151773284e-12,
        1.09340178371420e-13,
        5.15714202449053e-14,
        -5.92156438588931e-14,
        -3.29586752336143e-14,
    ],
    [
        6.38137197198254e-06,
        4.62426300749908e-06,
        4.42334454191034e-06,
        1.15374736092349e-06,
        -2.61859702227253e-06,
    ],
    [
        -2.25320619636149e-07,
        3.21907705479353e-07,
        -3.34834530764823e-07,
        -4.82132753601810e-07,
        -3.22410936343355e-07,
    ],
    [
        3.48894515496995e-09,
        3.49951261408458e-08,
        -6.01128959281142e-09,
        4.78213900943443e-09,
        1.46012816168576e-08,
    ],
    [
        -9.66682871952083e-11,
        3.75806627535317e-09,
        2.38984004956705e-09,
        2.07545049877203e-09,
        1.58573595632766e-09,
    ],
    [
        1.06834370693917e-09,
        -4.07975055112153e-10,
        -2.37598937943957e-10,
        5.89327007480137e-11,
        1.18891820437634e-10,
    ],
    [
        5.22433722695807e-11,
        6.02011995016293e-12,
        -7.80605402956048e-12,
        1.50873145627341e-11,
        -1.40550093106311e-12,
    ],
    [
        2.13396242187279e-13,
        -1.71939313965536e-12,
        -3.57625378660975e-14,
        -5.01675184988446e-14,
        -1.07805487368797e-12,
    ],
    [
        -1.24352330043311e-12,
        8.26105883301606e-13,
        4.63606970128517e-13,
        6.39517888984486e-14,
        -7.35135439920086e-14,
    ],
    [
        -5.39023859065631e-13,
        2.54188315588243e-14,
        1.30933833278664e-14,
        6.06153473304781e-15,
        -4.24722717533726e-14,
    ],
    [
        3.12767756884813e-14,
        -2.29517847871632e-15,
        2.53117304424948e-16,
        7.07504914138118e-16,
        -1.20089065310688e-15,
    ],
    [
        2.08311178819214e-06,
        -1.22179185044174e-06,
        -2.98842190131044e-06,
        3.07310218974299e-06,
        2.27100346036619e-06,
    ],
    [
        -3.94601643855452e-07,
        -5.44014825116083e-07,
        -6.16955333162507e-08,
        -2.31954821580670e-07,
        1.14010813005310e-07,
    ],
    [
        6.11067575043044e-08,
        -3.93240193194272e-08,
        -1.62979132528933e-08,
        1.01339204652581e-08,
        1.97319601566071e-08,
    ],
    [
        2.57770508710055e-09,
        1.87799543582899e-09,
        1.95407654714372e-09,
        1.15276419281270e-09,
        2.25397005402120e-09,
    ],
    [
        7.16926338026236e-10,
        -3.65857693313858e-10,
        -1.54864067050915e-11,
        6.50770211276549e-11,
        -7.85160007413546e-12,
    ],
    [
        4.90007693914221e-12,
        3.31649396536340e-12,
        4.81664871165640e-13,
        7.26080745617085e-12,
        2.30960953372164e-12,
    ],
    [
        9.75489202240545e-13,
        -1.68967954531421e-13,
        7.38383391334110e-13,
        -3.58435515913239e-13,
        -3.01564710027450e-13,
    ],
    [
        -3.79533601922805e-13,
        2.76681830946617e-13,
        1.21480375553803e-13,
        -1.57729077644850e-14,
        -8.87664977818700e-14,
    ],
    [
        -3.96462845480288e-14,
        2.94155690934610e-14,
        6.78413205760717e-15,
        -4.12135802787361e-15,
        -1.46373307795619e-14,
    ],
    [
        -8.64941937408121e-15,
        -1.91822620970386e-15,
        -8.01725413560744e-16,
        5.02941051180784e-16,
        -1.07572628474344e-15,
    ],
    [
        -4.13816294742758e-15,
        -7.43602019785880e-17,
        -5.54248556346072e-17,
        -4.83999456005158e-17,
        -1.19622559730466e-16,
    ],
    [
        -8.34852132750364e-07,
        -7.45794677612056e-06,
        -6.58132648865533e-06,
        -1.38608110346732e-06,
        5.32326534882584e-07,
    ],
    [
        -2.75513802414150e-07,
        3.64713745106279e-08,
        -7.12385417940442e-08,
        -7.86206067228882e-08,
        2.28048393207161e-08,
    ],
    [
        -4.26696415431918e-08,
        -4.65599668635087e-09,
        7.35037936327566e-09,
        1.17098354115804e-08,
        1.44594777658035e-08,
    ],
    [
        1.12407689274199e-09,
        7.62142529563709e-10,
        -6.72563708415472e-10,
        -1.18094592485992e-10,
        -1.17043815733292e-09,
    ],
    [
        1.76612225246125e-10,
        -1.01188552503192e-10,
        7.32546072616968e-11,
        1.79542821801610e-11,
        -2.23264859965402e-11,
    ],
    [
        -9.35960722512375e-12,
        1.90894283812231e-12,
        -6.34792824525760e-13,
        3.98597963877826e-12,
        -4.47591409078971e-12,
    ],
    [
        -3.34623858556099e-12,
        4.56384903915853e-14,
        2.72561108521416e-13,
        -3.57942733300468e-15,
        1.99794810657713e-13,
    ],
    [
        -6.16775522568954e-14,
        8.25316968328823e-14,
        7.19845814260518e-14,
        -2.92415710855106e-14,
        -5.49570017444031e-15,
    ],
    [
        -8.50728802453217e-15,
        8.38161600916267e-15,
        3.43651657459983e-15,
        -8.19429434115910e-16,
        -4.08905746461100e-15,
    ],
    [
        4.39042894275548e-15,
        -3.69440485320477e-16,
        1.22249256876779e-16,
        -2.09359444520984e-16,
        -3.34211740264257e-16,
    ],
    [
        -5.36054548134225e-16,
        3.29794204041989e-17,
        2.13564354374585e-17,
        -1.37838993720865e-18,
        -1.29188342867753e-17,
    ],
    [
        -3.26421841529845e-17,
        7.38235405234126e-18,
        2.49291659676210e-18,
        8.18252735459593e-19,
        1.73824952279230e-20,
    ],
    [
        4.67237509268208e-06,
        1.93611283787239e-06,
        9.39035455627622e-07,
        -5.84565118072823e-07,
        -1.76198705802101e-07,
    ],
    [
        -3.33739157421993e-07,
        4.12139555299163e-07,
        1.58754695700856e-07,
        1.37448753329669e-07,
        1.04722936936873e-07,
    ],
    [
        6.64200603076386e-09,
        1.45412222625734e-08,
        1.82498796118030e-08,
        2.86633517581614e-09,
        1.06066984548100e-09,
    ],
    [
        5.25549696746655e-09,
        -1.33677183394083e-09,
        7.60804375937931e-11,
        -1.07918624219037e-10,
        8.09178898247941e-10,
    ],
    [
        1.89318454110039e-10,
        9.23092164791765e-11,
        5.51434573131180e-11,
        3.86696392289240e-11,
        -1.15208165047149e-11,
    ],
    [
        -1.02252706006226e-12,
        -7.25921015411136e-13,
        -1.98110126887620e-12,
        -2.18964868282672e-13,
        -7.18834476685625e-13,
    ],
    [
        -2.69770025318548e-12,
        -2.17850340796321e-14,
        4.73040820865871e-13,
        1.57947421572149e-13,
        1.86925164972766e-13,
    ],
    [
        1.07831718354771e-13,
        2.26681841611017e-14,
        2.56046087047783e-14,
        -1.14995851659554e-14,
        -2.27056907624485e-14,
    ],
    [
        6.29825154734712e-15,
        8.04458225889001e-16,
        9.53173540411138e-16,
        1.16892301877735e-15,
        -1.04324684545047e-15,
    ],
    [
        -5.57345639727027e-16,
        -2.93949227634932e-16,
        7.47621406284534e-18,
        -5.36416885470756e-17,
        -2.87213280230513e-16,
    ],
    [
        1.73219775047208e-16,
        2.05017387523061e-17,
        9.08873886345587e-18,
        -2.86881547225742e-18,
        -1.25303645304992e-17,
    ],
    [
        -7.30829109684568e-18,
        2.03711261415353e-18,
        7.62162636124024e-19,
        -7.54847922012517e-19,
        -8.85105098195030e-19,
    ],
    [
        5.62039968280587e-18,
        -1.38144206573507e-19,
        1.68028711767211e-20,
        1.81223858251981e-19,
        -8.50245194985878e-20,
    ],
];

const BW_A: [[f64; 5]; 91] = [
    [
        0.00136127467401223,
        -6.83476317823061e-07,
        -1.37211986707674e-06,
        7.02561866200582e-07,
        -2.16342338010651e-07,
    ],
    [
        -9.53197486400299e-06,
        6.58703762338336e-06,
        2.42000663952044e-06,
        -6.04283463108935e-07,
        2.02144424676990e-07,
    ],
    [
        -6.76728911259359e-06,
        6.03830755085583e-07,
        -8.72568628835897e-08,
        2.21750344140938e-06,
        1.05146032931020e-06,
    ],
    [
        -3.21102832397338e-05,
        -7.88685357568093e-06,
        -2.55495673641049e-06,
        -1.99601934456719e-06,
        -4.62005252198027e-07,
    ],
    [
        -7.84639263523250e-07,
        3.11624739733849e-06,
        9.02170019697389e-07,
        6.37066632506008e-07,
        -9.44485038780872e-09,
    ],
    [
        2.19476873575507e-06,
        -2.20580510638233e-07,
        6.94761415598378e-07,
        4.80770865279717e-07,
        -1.34357837196401e-07,
    ],
    [
        2.18469215148328e-05,
        -1.80674174262038e-06,
        -1.52754285605060e-06,
        -3.51212288219241e-07,
        2.73741237656351e-06,
    ],
    [
        2.85579058479116e-06,
        1.57201369332361e-07,
        -2.80599072875081e-07,
        -4.91267304946072e-07,
        -2.11648188821805e-07,
    ],
    [
        2.81729255594770e-06,
        3.02487362536122e-07,
        -1.64836481475431e-07,
        -2.11607615408593e-07,
        -6.47817762225366e-08,
    ],
    [
        1.31809947620223e-07,
        -1.58289524114549e-07,
        -7.05580919885505e-08,
        5.56781440550867e-08,
        1.23403290710365e-08,
    ],
    [
        -1.29252282695869e-05,
        -1.07247072037590e-05,
        -3.31109519638196e-06,
        2.13776673779736e-06,
        -1.49519398373391e-07,
    ],
    [
        1.81685152305722e-06,
        -1.17362204417861e-06,
        -3.19205277136370e-08,
        4.09166457255416e-07,
        1.53286667406152e-07,
    ],
    [
        1.63477723125362e-06,
        -2.68584775517243e-08,
        4.94662064805191e-09,
        -7.09027987928288e-08,
        4.44353430574937e-08,
    ],
    [
        -2.13090618917978e-07,
        4.05836983493219e-08,
        2.94495876336549e-08,
        -1.75005469063176e-08,
        -3.03015988647002e-09,
    ],
    [
        -2.16074435298006e-09,
        9.37631708987675e-09,
        -2.05996036369828e-08,
        6.97068002894092e-09,
        -8.90988987979604e-09,
    ],
    [
        1.38047798906967e-05,
        2.05528261553901e-05,
        1.59072148872708e-05,
        7.34088731264443e-07,
        1.28226710383580e-06,
    ],
    [
        7.08175753966264e-07,
        -9.27988276636505e-07,
        1.60535820026081e-07,
        -3.27296675122065e-07,
        -2.20518321170684e-07,
    ],
    [
        1.90932483086199e-07,
        -7.44215272759193e-08,
        1.81330673333187e-08,
        4.37149649043616e-08,
        4.18884335594172e-08,
    ],
    [
        -5.37009063880924e-08,
        2.22870057779431e-08,
        1.73740123037651e-08,
        -4.45137302235032e-09,
        9.44721910524571e-09,
    ],
    [
        -6.83406949047909e-08,
        -1.95046676795923e-10,
        2.57535903049686e-09,
        4.82643164083020e-09,
        3.37657333705158e-09,
    ],
    [
        3.96128688448981e-09,
        -6.63809403270686e-10,
        2.44781464212534e-10,
        5.92280853590699e-11,
        -4.78502591970721e-10,
    ],
    [
        1.75859399041414e-05,
        -2.81238050668481e-06,
        -2.43670534594848e-06,
        3.58244562699714e-06,
        -1.76547446732691e-06,
    ],
    [
        -1.06451311473304e-07,
        1.54336689617184e-06,
        -2.00690000442673e-07,
        1.38790047911880e-09,
        -1.62490619890017e-07,
    ],
    [
        -2.72757421686155e-07,
        1.71139266205398e-07,
        -2.55080309401917e-08,
        -8.40793079489831e-09,
        -1.01129447760167e-08,
    ],
    [
        2.92966025844079e-08,
        -2.07556718857313e-08,
        5.45985315647905e-09,
        8.76857690274150e-09,
        1.06785510440474e-08,
    ],
    [
        -1.22059608941331e-08,
        6.52491630264276e-09,
        -1.79332492326928e-10,
        3.75921793745396e-10,
        -7.06416506254786e-10,
    ],
    [
        1.63224355776652e-09,
        4.95586028736232e-10,
        -3.07879011759040e-10,
        -7.78354087544277e-11,
        1.43959047067250e-10,
    ],
    [
        3.86319414653663e-10,
        -2.06467134617933e-10,
        4.37330971382694e-11,
        -5.00421056263711e-11,
        -9.40237773015723e-12,
    ],
    [
        -1.23856142706451e-05,
        7.61047394008415e-06,
        -1.99104114578138e-07,
        6.86177748886858e-07,
        -1.09466747592827e-07,
    ],
    [
        2.99866062403128e-07,
        1.87525561397390e-07,
        4.99374806994715e-08,
        4.86229763781404e-07,
        4.46570575517658e-07,
    ],
    [
        -5.05748332368430e-07,
        1.95523624722285e-08,
        -9.17535435911345e-08,
        -2.56671607433547e-08,
        -7.11896201616653e-08,
    ],
    [
        -2.66062200406494e-08,
        -5.40470019739274e-09,
        -2.29718660244954e-09,
        -3.73328592264404e-09,
        3.38748313712376e-09,
    ],
    [
        5.30855327954894e-10,
        5.28851845648032e-10,
        -2.22278913745418e-10,
        -5.52628653064771e-11,
        -9.24825145219684e-10,
    ],
    [
        6.03737227573716e-10,
        -3.52190673510919e-12,
        -1.30371720641414e-10,
        -9.12787239944822e-12,
        6.42187285537238e-12,
    ],
    [
        1.78081862458539e-10,
        2.93772078656037e-12,
        -1.04698379945322e-11,
        -2.82260024833024e-11,
        -5.61810459067525e-12,
    ],
    [
        9.35003092299580e-12,
        -8.23133834521577e-13,
        5.54878414224198e-13,
        -3.62943215777181e-13,
        2.38858933771653e-12,
    ],
    [
        -1.31216096107331e-05,
        -5.70451670731759e-06,
        -5.11598683573971e-06,
        -4.99990779887599e-06,
        1.27389320221511e-07,
    ],
    [
        -1.23108260369048e-06,
        5.53093245213587e-07,
        8.60093183929302e-07,
        2.65569700925696e-07,
        1.95485134805575e-07,
    ],
    [
        -2.29647072638049e-07,
        -5.45266515081825e-08,
        2.85298129762263e-08,
        1.98167939680185e-08,
        5.52227340898335e-09,
    ],
    [
        -2.73844745019857e-08,
        -4.48345173291362e-10,
        -1.93967347049382e-09,
        -1.41508853776629e-09,
        -1.75456962391145e-09,
    ],
    [
        -2.68863184376108e-11,
        -2.20546981683293e-09,
        6.56116990576877e-10,
        1.27129855674922e-10,
        -2.32334506413213e-10,
    ],
    [
        1.98303136881156e-10,
        6.04782006047075e-11,
        2.91291115431570e-11,
        6.18098615782757e-11,
        -3.82682292530379e-11,
    ],
    [
        9.48294455071158e-12,
        -3.05873596453015e-13,
        5.31539408055057e-13,
        -7.31016438665600e-12,
        -1.19921002209198e-11,
    ],
    [
        -2.25188050845725e-11,
        -3.91627574966393e-13,
        -6.80217235976769e-13,
        5.91033607278405e-13,
        5.02991534452191e-13,
    ],
    [
        1.29532063896247e-12,
        1.66337285851564e-13,
        3.25543028344555e-13,
        1.89143357962363e-13,
        3.32288378169726e-13,
    ],
    [
        -2.45864358781728e-06,
        4.49460524898260e-06,
        1.03890496648813e-06,
        -2.73783420376785e-06,
        7.12695730642593e-07,
    ],
    [
        -9.27805078535168e-07,
        -4.97733876686731e-07,
        9.18680298906510e-08,
        -2.47200617423980e-07,
        6.16163630140379e-08,
    ],
    [
        -1.39623661883136e-08,
        -1.12580495666505e-07,
        2.61821435950379e-08,
        -2.31875562002885e-08,
        5.72679835033659e-08,
    ],
    [
        -9.52538983318497e-09,
        -5.40909215302433e-09,
        1.88698793952475e-09,
        -4.08127746406372e-09,
        1.09534895853812e-10,
    ],
    [
        3.79767457525741e-09,
        1.11549801373366e-10,
        -6.45504957274111e-10,
        3.05477141010356e-10,
        1.26261210565856e-10,
    ],
    [
        5.08813577945300e-11,
        1.43250547678637e-11,
        8.81616572082448e-12,
        2.58968878880804e-11,
        3.83421818249954e-11,
    ],
    [
        8.95094368142044e-12,
        -3.26220304555971e-12,
        -1.28047847191896e-12,
        2.67562170258942e-12,
        2.72195031576670e-12,
    ],
    [
        -6.47181697409757e-12,
        1.13776457455685e-12,
        2.84856274334969e-13,
        -7.63667272085395e-14,
        -1.34451657758826e-13,
    ],
    [
        -1.25291265888343e-12,
        8.63500441050317e-14,
        -1.21307856635548e-13,
        5.12570529540511e-14,
        3.32389276976573e-14,
    ],
    [
        3.73573418085813e-14,
        -5.37808783042784e-16,
        -4.23430408270850e-16,
        -4.75110565740493e-15,
        6.02553212780166e-15,
    ],
    [
        8.95483987262751e-06,
        -3.90778212666235e-06,
        -1.12115019808259e-06,
        1.78678942093383e-06,
        1.46806344157962e-06,
    ],
    [
        -4.59185232678613e-07,
        1.09497995905419e-07,
        1.31663977640045e-07,
        4.20525791073626e-08,
        -9.71470741607431e-08,
    ],
    [
        1.63399802579572e-07,
        1.50909360648645e-08,
        -1.11480472593347e-08,
        -1.84000857674573e-08,
        7.82124614794256e-09,
    ],
    [
        1.22887452385094e-08,
        -4.06647399822746e-10,
        -6.49120327585597e-10,
        8.63651225791194e-10,
        -2.73440085913102e-09,
    ],
    [
        2.51748630889583e-09,
        4.79895880425564e-10,
        -2.44908073860844e-10,
        2.56735882664876e-10,
        -1.64815306286912e-10,
    ],
    [
        4.85671381736718e-11,
        -2.51742732115131e-11,
        -2.60819437993179e-11,
        6.12728324086123e-12,
        2.16833310896138e-11,
    ],
    [
        4.11389702320298e-12,
        -8.09433180989935e-13,
        -1.19812498226024e-12,
        1.46885737888520e-12,
        3.15807685137836e-12,
    ],
    [
        -1.47614580597013e-12,
        4.66726413909320e-13,
        1.72089709006255e-13,
        1.13854935381418e-13,
        2.77741161317003e-13,
    ],
    [
        -1.02257724967727e-13,
        1.10394382923502e-13,
        -3.14153505370805e-15,
        2.41103099110106e-14,
        2.13853053149771e-14,
    ],
    [
        -3.19080885842786e-14,
        -9.53904307973447e-15,
        2.74542788156379e-15,
        2.33797859107844e-15,
        -2.53192474907304e-15,
    ],
    [
        -5.87702222126367e-15,
        -1.80133850930249e-15,
        -3.09793125614454e-16,
        -1.04197538975295e-16,
        3.72781664701327e-16,
    ],
    [
        1.86187054729085e-06,
        8.33098045333428e-06,
        3.18277735484232e-06,
        -7.68273797022231e-07,
        -1.52337222261696e-06,
    ],
    [
        -5.07076646593648e-07,
        -8.61959553442156e-07,
        -3.51690005432816e-07,
        -4.20797082902431e-07,
        -3.07652993252673e-07,
    ],
    [
        -7.38992472164147e-08,
        -8.39473083080280e-08,
        -2.51587083298935e-08,
        7.30691259725451e-09,
        -3.19457155958983e-08,
    ],
    [
        -1.99777182012924e-09,
        -3.21265085916022e-09,
        -4.84477421865675e-10,
        -1.82924814205799e-09,
        -3.46664344655997e-10,
    ],
    [
        -7.05788559634927e-11,
        1.21840735569025e-10,
        7.97347726425926e-11,
        1.08275679614409e-10,
        -1.17891254809785e-10,
    ],
    [
        1.10299718947774e-11,
        -3.22958261390263e-11,
        -1.43535798209229e-11,
        6.87096504209595e-12,
        -6.64963212272352e-12,
    ],
    [
        -6.47393639740084e-12,
        1.03156978325120e-12,
        -9.20099775082358e-14,
        -2.40150316641949e-13,
        1.14008812047857e-12,
    ],
    [
        -1.23957846397250e-13,
        2.85996703969692e-13,
        1.91579874982553e-13,
        5.20597174693064e-14,
        -4.06741434883370e-14,
    ],
    [
        -2.35479068911236e-14,
        1.97847338186993e-14,
        1.58935977518516e-15,
        -2.32217195254742e-15,
        -8.48611789490575e-15,
    ],
    [
        1.03992320391626e-14,
        1.54017082092642e-15,
        1.05950035082788e-16,
        -1.17870898461353e-15,
        -1.10937420707372e-15,
    ],
    [
        -1.09011948374520e-15,
        -6.04168007633584e-16,
        -9.10901998157436e-17,
        1.98379116989461e-16,
        -1.03715496658498e-16,
    ],
    [
        -1.38171942108278e-16,
        -6.33037999097522e-17,
        -1.38777695011470e-17,
        1.94191397045401e-17,
        5.70055906754485e-18,
    ],
    [
        1.92989406002085e-06,
        -3.82662130483128e-06,
        -4.60189561036048e-07,
        2.24290587856309e-06,
        1.40544379451550e-06,
    ],
    [
        6.49033717633394e-08,
        2.41396114435326e-07,
        2.73948898223321e-07,
        1.10633664439332e-07,
        -3.19555270171075e-08,
    ],
    [
        -2.91988966963297e-08,
        -6.03828192816571e-09,
        1.18462386444840e-08,
        1.32095545004128e-08,
        -5.06572721528914e-09,
    ],
    [
        7.31079058474148e-09,
        -8.42775299751834e-10,
        1.10190810090667e-09,
        1.96592273424306e-09,
        -2.13135932785688e-09,
    ],
    [
        7.06656405314388e-11,
        1.43441125783756e-10,
        1.46962246686924e-10,
        7.44592776425197e-11,
        -3.64331892799173e-11,
    ],
    [
        -2.52393942119372e-11,
        1.07520964869263e-11,
        5.84669886072094e-12,
        6.52029744217103e-12,
        1.82947123132059e-12,
    ],
    [
        -4.15669940115121e-12,
        -1.95963254053648e-13,
        2.16977822834301e-13,
        -2.84701408462031e-13,
        4.27194601040231e-13,
    ],
    [
        3.07891105454129e-13,
        1.91523190672955e-13,
        1.05367297580989e-13,
        -5.28136363920236e-14,
        -3.53364110005917e-14,
    ],
    [
        7.02156663274738e-15,
        9.52230536780849e-15,
        -3.41019408682733e-15,
        -3.59825303352899e-15,
        -2.62576411636150e-15,
    ],
    [
        -1.75110277413804e-15,
        5.29265220719483e-16,
        4.45015980897919e-16,
        -3.80179856341347e-16,
        -4.32917763829695e-16,
    ],
    [
        1.16038609651443e-16,
        -6.69643574373352e-17,
        2.65667154817303e-17,
        -9.76010333683956e-17,
        4.07312981076655e-17,
    ],
    [
        5.72659246346386e-18,
        1.30357528108671e-18,
        2.49193258417535e-18,
        1.76247014075584e-18,
        7.59614374197688e-19,
    ],
    [
        1.03352170833303e-17,
        -2.30633516638829e-18,
        2.84777940620193e-18,
        -7.72161347944693e-19,
        6.07028034506380e-19,
    ],
];

const CH_A: [[f64; 5]; 91] = [
    [
        0.0571481238161787,
        3.35402081801137e-05,
        3.15988141788728e-05,
        -1.34477341887086e-05,
        -2.61831023577773e-07,
    ],
    [
        5.77367395845715e-05,
        -0.000669057185209558,
        -6.51057691648904e-05,
        -1.61830149147091e-06,
        8.96771209464758e-05,
    ],
    [
        -8.50773002452907e-05,
        -4.87106614880272e-05,
        4.03431160775277e-05,
        2.54090162741464e-06,
        -5.59109319864264e-06,
    ],
    [
        0.00150536423187709,
        0.000611682258892697,
        0.000369730024614855,
        -1.95658439780282e-05,
        -3.46246726553700e-05,
    ],
    [
        -2.32168718433966e-05,
        -0.000127478686553809,
        -9.00292451740728e-05,
        -6.07834315901830e-05,
        -1.04628419422714e-05,
    ],
    [
        -1.38607250922551e-06,
        -3.97271603842309e-06,
        -8.16155320152118e-07,
        5.73266706046665e-07,
        2.00366060212696e-07,
    ],
    [
        6.52491559188663e-05,
        -0.00112224323460183,
        -0.000344967958304075,
        -7.67282640947300e-05,
        0.000107907110551939,
    ],
    [
        -0.000138870461448036,
        -7.29995695401936e-05,
        5.35986591445824e-05,
        9.03804869703890e-06,
        8.61370129482732e-06,
    ],
    [
        -9.98524443968768e-07,
        -6.84966792665998e-08,
        1.47478021860771e-07,
        1.94857794008064e-06,
        7.17176852732910e-07,
    ],
    [
        1.27066367911720e-06,
        1.12113289164288e-06,
        2.71525688515375e-07,
        -2.76125723009239e-07,
        -1.05429690305013e-07,
    ],
    [
        -0.000377264999981652,
        0.000262691217024294,
        0.000183639785837590,
        3.93177048515576e-06,
        -6.66187081899168e-06,
    ],
    [
        -4.93720951871921e-05,
        -0.000102820030405771,
        -5.69904376301748e-05,
        -3.79603438055116e-05,
        -3.96726017834930e-06,
    ],
    [
        -2.21881958961135e-06,
        -1.40207117987894e-06,
        1.60956630798516e-07,
        2.06121145135022e-06,
        6.50944708093149e-07,
    ],
    [
        2.21876332411271e-07,
        1.92272880430386e-07,
        -6.44016558013941e-09,
        -1.40954921332410e-07,
        -4.26742169137667e-07,
    ],
    [
        -3.51738525149881e-08,
        2.89616194332516e-08,
        -3.40343352397886e-08,
        -2.89763392721812e-08,
        -6.40980581663785e-10,
    ],
    [
        3.51240856823468e-05,
        -0.000725895015345786,
        -0.000322514037108045,
        -0.000106143759981636,
        4.08153152459337e-05,
    ],
    [
        -2.36269716929413e-05,
        -4.20691836557932e-05,
        1.43926743222922e-05,
        2.61811210631784e-05,
        2.09610762194903e-05,
    ],
    [
        -7.91765756673890e-07,
        1.64556789159745e-06,
        -9.43930166276555e-07,
        6.46641738736139e-07,
        -5.91509547299176e-07,
    ],
    [
        3.92768838766879e-07,
        -1.98027731703690e-07,
        -5.41303590057253e-08,
        -4.21705797874207e-07,
        -6.06042329660681e-08,
    ],
    [
        -1.56650141024305e-08,
        7.61808165752027e-08,
        -1.81900460250934e-08,
        1.30196216971675e-08,
        1.08616031342379e-08,
    ],
    [
        -2.80964779829242e-08,
        -7.25951488826103e-09,
        -2.59789823306225e-09,
        -2.79271942407154e-09,
        4.10558774868586e-09,
    ],
    [
        -0.000638227857648286,
        -0.000154814045363391,
        7.78518327501759e-05,
        -2.95961469342381e-05,
        1.15965225055757e-06,
    ],
    [
        4.47833146915112e-06,
        1.33712284237555e-05,
        3.61048816552123e-06,
        -2.50717844073547e-06,
        -1.28100822021734e-05,
    ],
    [
        -2.26958070007455e-06,
        2.57779960912242e-06,
        1.08395653197976e-06,
        1.29403393862805e-07,
        -1.04854652812567e-06,
    ],
    [
        -3.98954043463392e-07,
        -2.26931182815454e-07,
        -1.09169545045028e-07,
        -1.49509536031939e-07,
        -3.98376793949903e-07,
    ],
    [
        2.30418911071110e-08,
        1.23098508481555e-08,
        -1.71161401463708e-08,
        2.35829696577657e-09,
        1.31136164162040e-08,
    ],
    [
        3.69423793101582e-09,
        3.49231027561927e-10,
        -1.18581468768647e-09,
        5.43180735828820e-10,
        5.43192337651588e-10,
    ],
    [
        -1.38608847117992e-09,
        -1.86719145546559e-10,
        -8.13477384765498e-10,
        2.01919878240491e-10,
        1.00067892622287e-10,
    ],
    [
        -4.35499078415956e-05,
        0.000450727967957804,
        0.000328978494268850,
        -3.05249478582848e-05,
        -3.21914834544310e-05,
    ],
    [
        1.24887940973241e-05,
        1.34275239548403e-05,
        1.11275518344713e-06,
        7.46733554562851e-06,
        -2.12458664760353e-06,
    ],
    [
        9.50250784948476e-07,
        2.34367372695203e-06,
        -5.43099244798980e-07,
        -4.35196904508734e-07,
        -8.31852234345897e-07,
    ],
    [
        5.91775478636535e-09,
        -1.48970922508592e-07,
        2.99840061173840e-08,
        -1.30595933407792e-07,
        1.27136765045597e-07,
    ],
    [
        -1.78491083554475e-08,
        1.76864919393085e-08,
        -1.96740493482011e-08,
        1.21096708004261e-08,
        2.95518703155064e-10,
    ],
    [
        1.75053510088658e-09,
        -1.31414287871615e-09,
        -1.44689439791928e-09,
        1.14682483668460e-09,
        1.74488616540169e-09,
    ],
    [
        1.08152964586251e-09,
        -3.85678162063266e-10,
        -2.77851016629979e-10,
        3.89890578625590e-11,
        -2.54627365853495e-10,
    ],
    [
        -1.88340955578221e-10,
        5.19645384002867e-11,
        2.14131326027631e-11,
        1.24027770392728e-11,
        -9.42818962431967e-12,
    ],
    [
        0.000359777729843898,
        -0.000111692619996219,
        -6.87103418744904e-05,
        0.000115128973879551,
        7.59796247722486e-05,
    ],
    [
        5.23717968000879e-05,
        1.32279078116467e-05,
        -5.72277317139479e-07,
        -7.56326558610214e-06,
        -1.95749622214651e-05,
    ],
    [
        1.00109213210139e-06,
        -2.75515216592735e-07,
        -1.13393194050846e-06,
        -4.75049734870663e-07,
        -3.21499480530932e-07,
    ],
    [
        -2.07013716598890e-07,
        -7.31392258077707e-08,
        -3.96445714084160e-08,
        3.21390452929387e-08,
        -1.43738764991525e-08,
    ],
    [
        2.03081434931767e-09,
        -1.35423687136122e-08,
        -4.47637454261816e-09,
        2.18409121726643e-09,
        -3.74845286805217e-09,
    ],
    [
        3.17469255318367e-09,
        2.44221027314129e-10,
        -2.46820614760019e-10,
        7.55851003884434e-10,
        6.98980592550891e-10,
    ],
    [
        9.89541493531067e-11,
        -2.78762878057315e-11,
        -2.10947962916771e-10,
        3.77882267360636e-11,
        -1.20009542671532e-12,
    ],
    [
        5.01720575730940e-11,
        1.66470417102135e-11,
        -7.50624817938091e-12,
        9.97880221482238e-12,
        4.87141864438892e-12,
    ],
    [
        2.53137945301589e-11,
        1.93030083090772e-12,
        -1.44708804231290e-12,
        -1.77837100743423e-12,
        -8.10068935490951e-13,
    ],
    [
        0.000115735341520738,
        0.000116910591048350,
        8.36315620479475e-05,
        1.61095702669207e-05,
        -7.53084853489862e-05,
    ],
    [
        -9.76879433427199e-06,
        9.16968438003335e-06,
        -8.72755127288830e-06,
        -1.30077933880053e-05,
        -9.78841937993320e-06,
    ],
    [
        1.04902782517565e-07,
        2.14036988364936e-07,
        -7.19358686652888e-07,
        1.12529592946332e-07,
        7.07316352860448e-07,
    ],
    [
        7.63177265285080e-08,
        1.22781974434290e-07,
        8.99971272969286e-08,
        5.63482239352990e-08,
        4.31054352285547e-08,
    ],
    [
        3.29855763107355e-09,
        -6.95004336734441e-09,
        -6.52491370576354e-09,
        1.97749180391742e-09,
        3.51941791940498e-09,
    ],
    [
        3.85373745846559e-10,
        1.65754130924183e-10,
        -3.31326088103057e-10,
        5.93256024580436e-10,
        1.27725220636915e-10,
    ],
    [
        -1.08840956376565e-10,
        -4.56042860268189e-11,
        -4.77254322645633e-12,
        -2.94405398621875e-12,
        -3.07199979999475e-11,
    ],
    [
        2.07389879095010e-11,
        1.51186798732451e-11,
        9.28139802941848e-12,
        5.92738269687687e-12,
        9.70337402306505e-13,
    ],
    [
        -2.85879708060306e-12,
        1.92164314717053e-13,
        4.02664678967890e-14,
        5.18246319204277e-13,
        -7.91438726419423e-13,
    ],
    [
        6.91890667590734e-13,
        -8.49442290988352e-14,
        -5.54404947212402e-15,
        9.71093377538790e-15,
        -5.33714333415971e-14,
    ],
    [
        -5.06132972789792e-05,
        -4.28348772058883e-05,
        -6.90746551020305e-05,
        8.48380415176836e-05,
        7.04135614675053e-05,
    ],
    [
        -1.27945598849788e-05,
        -1.92362865537803e-05,
        -2.30971771867138e-06,
        -8.98515975724166e-06,
        5.25675205004752e-06,
    ],
    [
        -8.71907027470177e-07,
        -1.02091512861164e-06,
        -1.69548051683864e-07,
        4.87239045855761e-07,
        9.13163249899837e-07,
    ],
    [
        -6.23651943425918e-08,
        6.98993315829649e-08,
        5.91597766733390e-08,
        4.36227124230661e-08,
        6.45321798431575e-08,
    ],
    [
        -1.46315079552637e-10,
        -7.85142670184337e-09,
        1.48788168857903e-09,
        2.16870499912160e-09,
        -1.16723047065545e-09,
    ],
    [
        3.31888494450352e-10,
        1.90931898336457e-10,
        -3.13671901557599e-11,
        2.60711798190524e-10,
        8.45240112207997e-11,
    ],
    [
        1.36645682588537e-11,
        -5.68830303783976e-12,
        1.57518923848140e-11,
        -1.61935794656758e-11,
        -4.16568077748351e-12,
    ],
    [
        9.44684950971905e-13,
        7.30313977131995e-12,
        3.14451447892684e-12,
        6.49029875639842e-13,
        -9.66911019905919e-13,
    ],
    [
        -8.13097374090024e-13,
        5.23351897822186e-13,
        8.94349188113951e-14,
        -1.33327759673270e-13,
        -4.04549450989029e-13,
    ],
    [
        -3.76176467005839e-14,
        -6.19953702289713e-14,
        -3.74537190139726e-14,
        1.71275486301958e-14,
        -3.81946773167132e-14,
    ],
    [
        -4.81393385544160e-14,
        3.66084990006325e-15,
        3.10432030972253e-15,
        -4.10964475657416e-15,
        -6.58644244242900e-15,
    ],
    [
        -7.81077363746945e-05,
        -0.000254773632197303,
        -0.000214538508009518,
        -3.80780934346726e-05,
        1.83495359193990e-05,
    ],
    [
        5.89140224113144e-06,
        -3.17312632433258e-06,
        -3.81872516710791e-06,
        -2.27592226861647e-06,
        1.57044619888023e-06,
    ],
    [
        -1.44272505088690e-06,
        -1.10236588903758e-07,
        2.64336813084693e-07,
        4.76074163332460e-07,
        4.28623587694570e-07,
    ],
    [
        3.98889120733904e-08,
        -1.29638005554027e-08,
        -4.13668481273828e-08,
        1.27686793719542e-09,
        -3.54202962042383e-08,
    ],
    [
        1.60726837551750e-09,
        -2.70750776726156e-09,
        2.79387092681070e-09,
        -3.01419734793998e-10,
        -1.29101669438296e-10,
    ],
    [
        -2.55708290234943e-10,
        2.27878015173471e-11,
        -6.43063443462716e-12,
        1.26531554846856e-10,
        -1.65822147437220e-10,
    ],
    [
        -3.35886470557484e-11,
        -3.51895009091595e-12,
        5.80698399963198e-12,
        -2.84881487149207e-12,
        8.91708061745902e-12,
    ],
    [
        -3.12788523950588e-12,
        3.35366912964637e-12,
        2.52236848033838e-12,
        -8.12801050709184e-13,
        -2.63510394773892e-13,
    ],
    [
        6.83791881183142e-14,
        2.41583263270381e-13,
        8.58807794189356e-14,
        -5.12528492761045e-14,
        -1.40961725631276e-13,
    ],
    [
        -1.28585349115321e-14,
        -2.11049721804969e-14,
        5.26409596614749e-15,
        -4.31736582588616e-15,
        -1.60991602619068e-14,
    ],
    [
        -9.35623261461309e-15,
        -3.94384886372442e-16,
        5.04633016896942e-16,
        -5.40268998456055e-16,
        -1.07857944298104e-15,
    ],
    [
        8.79756791888023e-16,
        4.52529935675330e-16,
        1.36886341163227e-16,
        -1.12984402980452e-16,
        6.30354561057224e-18,
    ],
    [
        0.000117829256884757,
        2.67013591698442e-05,
        2.57913446775250e-05,
        -4.40766244878807e-05,
        -1.60651761172523e-06,
    ],
    [
        -1.87058092029105e-05,
        1.34371169060024e-05,
        5.59131416451555e-06,
        4.50960364635647e-06,
        2.87612873904633e-06,
    ],
    [
        2.79835536517287e-07,
        8.93092708148293e-07,
        8.37294601021795e-07,
        -1.99029785860896e-08,
        -8.87240405168977e-08,
    ],
    [
        4.95854313394905e-08,
        -1.44694570735912e-08,
        2.51662229339375e-08,
        -3.87086600452258e-09,
        2.29741919071270e-08,
    ],
    [
        4.71497840986162e-09,
        2.47509999454076e-09,
        1.67323845102824e-09,
        8.14196768283530e-10,
        -3.71467396944165e-10,
    ],
    [
        -1.07340743907054e-10,
        -8.07691657949326e-11,
        -5.99381660248133e-11,
        2.33173929639378e-12,
        -2.26994195544563e-11,
    ],
    [
        -3.83130441984224e-11,
        -5.82499946138714e-12,
        1.43286311435124e-11,
        3.15150503353387e-12,
        5.97891025146774e-12,
    ],
    [
        -5.64389191072230e-13,
        9.57258316335954e-13,
        1.12055192185939e-12,
        -4.42417706775420e-13,
        -9.93190361616481e-13,
    ],
    [
        1.78188860269677e-13,
        7.82582024904950e-14,
        5.18061650118009e-14,
        2.13456507353387e-14,
        -5.26202113779510e-14,
    ],
    [
        -8.18481324740893e-15,
        -3.71256746886786e-15,
        4.23508855164371e-16,
        -2.91292502923102e-15,
        -1.15454205389350e-14,
    ],
    [
        6.16578691696810e-15,
        6.74087154080877e-16,
        5.71628946437034e-16,
        -2.05251213979975e-16,
        -7.25999138903781e-16,
    ],
    [
        9.35481959699383e-17,
        6.23535830498083e-17,
        3.18076728802060e-18,
        -2.92353209354587e-17,
        7.65216088665263e-19,
    ],
    [
        2.34173078531701e-17,
        -8.30342420281772e-18,
        -4.33602329912952e-18,
        1.90226281379981e-18,
        -7.85507922718903e-19,
    ],
];

const CW_A: [[f64; 5]; 91] = [
    [
        0.0395329695826997,
        -0.000131114380761895,
        -0.000116331009006233,
        6.23548420410646e-05,
        5.72641113425116e-05,
    ],
    [
        -0.000441837640880650,
        0.000701288648654908,
        0.000338489802858270,
        3.76700309908602e-05,
        -8.70889013574699e-06,
    ],
    [
        1.30418530496887e-05,
        -0.000185046547597376,
        4.31032103066723e-05,
        0.000105583334124319,
        3.23045436993589e-05,
    ],
    [
        3.68918433448519e-05,
        -0.000219433014681503,
        3.46768613485000e-06,
        -9.17185187163528e-05,
        -3.69243242456081e-05,
    ],
    [
        -6.50227201116778e-06,
        2.07614874282187e-05,
        -5.09131314798362e-05,
        -3.08053225174359e-05,
        -4.18483655873918e-05,
    ],
    [
        2.67879176459056e-05,
        -6.89303730743691e-05,
        2.11046783217168e-06,
        1.93163912538178e-05,
        -1.97877143887704e-06,
    ],
    [
        0.000393937595007422,
        -0.000452948381236406,
        -0.000136517846073846,
        0.000138239247989489,
        0.000133175232977863,
    ],
    [
        5.00214539435002e-05,
        3.57229726719727e-05,
        -9.38010547535432e-07,
        -3.52586798317563e-05,
        -7.01218677681254e-06,
    ],
    [
        3.91965314099929e-05,
        1.02236686806489e-05,
        -1.95710695226022e-05,
        -5.93904795230695e-06,
        3.24339769876093e-06,
    ],
    [
        6.68158778290653e-06,
        -8.10468752307024e-06,
        -9.91192994096109e-06,
        -1.89755520007723e-07,
        -3.26799467595579e-06,
    ],
    [
        0.000314196817753895,
        -0.000296548447162009,
        -0.000218410153263575,
        -1.57318389871000e-05,
        4.69789570185785e-05,
    ],
    [
        0.000104597721123977,
        -3.31000119089319e-05,
        5.60326793626348e-05,
        4.71895007710715e-05,
        3.57432326236664e-05,
    ],
    [
        8.95483021572039e-06,
        1.44019305383365e-05,
        4.87912790492931e-06,
        -3.45826387853503e-06,
        3.23960320438157e-06,
    ],
    [
        -1.35249651009930e-05,
        -2.49349762695977e-06,
        -2.51509483521132e-06,
        -9.14254874104858e-07,
        -8.57897406100890e-07,
    ],
    [
        -1.68143325235195e-06,
        1.72073417594235e-06,
        1.38765993969565e-06,
        4.09770982137530e-07,
        -6.60908742097123e-07,
    ],
    [
        -0.000639889366487161,
        0.00120194042474696,
        0.000753258598887703,
        3.87356377414663e-05,
        1.31231811175345e-05,
    ],
    [
        2.77062763606783e-05,
        -9.51425270178477e-06,
        -6.61068056107547e-06,
        -1.38713669012109e-05,
        9.84662092961671e-06,
    ],
    [
        -2.69398078539471e-06,
        6.50860676783123e-06,
        3.80855926988090e-06,
        -1.98076068364785e-06,
        1.17187335666772e-06,
    ],
    [
        -2.63719028151905e-06,
        5.03149473656743e-07,
        7.38964893399716e-07,
        -8.38892485369078e-07,
        1.30943917775613e-06,
    ],
    [
        -1.56634992245479e-06,
        -2.97026487417045e-08,
        5.06602801102463e-08,
        -4.60436007958792e-08,
        -1.62536449440997e-07,
    ],
    [
        -2.37493912770935e-07,
        1.69781593069938e-08,
        8.35178275224265e-08,
        -4.83564044549811e-08,
        -4.96448864199318e-08,
    ],
    [
        0.00134012259587597,
        -0.000250989369253194,
        -2.97647945512547e-05,
        -6.47889968094926e-05,
        8.41302130716859e-05,
    ],
    [
        -0.000113287184900929,
        4.78918993866293e-05,
        -3.14572113583139e-05,
        -2.10518256626847e-05,
        -2.03933633847417e-05,
    ],
    [
        -4.97413321312139e-07,
        3.72599822034753e-06,
        -3.53221588399266e-06,
        -1.05232048036416e-06,
        -2.74821498198519e-06,
    ],
    [
        4.81988542428155e-06,
        4.21400219782474e-07,
        1.02814808667637e-06,
        4.40299068486188e-09,
        3.37103399036634e-09,
    ],
    [
        1.10140301678818e-08,
        1.90257670180182e-07,
        -1.00831353341885e-08,
        1.44860642389714e-08,
        -5.29882089987747e-08,
    ],
    [
        6.12420414245775e-08,
        -4.48953461152996e-09,
        -1.38837603709003e-08,
        -2.05533675904779e-08,
        1.49517908802329e-09,
    ],
    [
        9.17090243673643e-10,
        -9.24878857867367e-09,
        -2.30856560363943e-09,
        -4.36348789716735e-09,
        -4.45808881183025e-10,
    ],
    [
        -0.000424912699609112,
        -0.000114365438471564,
        -0.000403200981827193,
        4.19949560550194e-05,
        -3.02068483713739e-05,
    ],
    [
        3.85435472851225e-05,
        -5.70726887668306e-05,
        4.96313706308613e-07,
        1.02395703617082e-05,
        5.85550000567006e-06,
    ],
    [
        -7.38204470183331e-06,
        -4.56638770109511e-06,
        -3.94007992121367e-06,
        -2.16666812189101e-06,
        -4.55694264113194e-06,
    ],
    [
        5.89841165408527e-07,
        1.40862905173449e-08,
        1.08149086563211e-07,
        -2.18592601537944e-07,
        -3.78927431428119e-07,
    ],
    [
        4.85164687450468e-08,
        8.34273921293655e-08,
        1.47489605513673e-08,
        6.01494125001291e-08,
        6.43812884159484e-09,
    ],
    [
        1.13055580655363e-08,
        3.50568765400469e-09,
        -5.09396162501750e-09,
        -1.83362063152411e-09,
        -4.11227251553035e-09,
    ],
    [
        3.16454132867156e-09,
        -1.39634794131087e-09,
        -7.34085003895929e-10,
        -7.55541371271796e-10,
        -1.57568747643705e-10,
    ],
    [
        1.27572900992112e-09,
        -3.51625955080441e-10,
        -4.84132020565098e-10,
        1.52427274930711e-10,
        1.27466120431317e-10,
    ],
    [
        -0.000481655666236529,
        -0.000245423313903835,
        -0.000239499902816719,
        -0.000157132947351028,
        5.54583099258017e-05,
    ],
    [
        -1.52987254785589e-05,
        2.78383892116245e-05,
        4.32299123991860e-05,
        1.70981319744327e-05,
        -1.35090841769225e-06,
    ],
    [
        -8.65400907717798e-06,
        -6.51882656990376e-06,
        -2.43810171017369e-07,
        8.54348785752623e-07,
        2.98371863248143e-07,
    ],
    [
        -1.68155571776752e-06,
        -3.53602587563318e-07,
        -1.00404435881759e-07,
        -2.14162249012859e-08,
        -2.42131535531526e-07,
    ],
    [
        -1.08048603277187e-08,
        -9.78850785763030e-08,
        -2.32906554437417e-08,
        2.22003630858805e-08,
        -2.27230368089683e-09,
    ],
    [
        -5.98864391551041e-09,
        7.38970926486848e-09,
        3.61322835311957e-09,
        3.70037329172919e-09,
        -3.41121137081362e-09,
    ],
    [
        -7.33113754909726e-10,
        -9.08374249335220e-11,
        -1.78204392133739e-10,
        8.28618491929026e-11,
        -1.32966817912373e-10,
    ],
    [
        -5.23340481314676e-10,
        1.36403528233346e-10,
        -7.04478837151279e-11,
        -6.83175201536443e-12,
        -2.86040864071134e-12,
    ],
    [
        3.75347503578356e-11,
        -1.08518134138781e-11,
        -2.53583751744508e-12,
        1.00168232812303e-11,
        1.74929602713312e-11,
    ],
    [
        -0.000686805336370570,
        0.000591849814585706,
        0.000475117378328026,
        -2.59339398048415e-05,
        3.74825110514968e-05,
    ],
    [
        3.35231363034093e-05,
        2.38331521146909e-05,
        7.43545963794093e-06,
        -3.41430817541849e-06,
        7.20180957675353e-06,
    ],
    [
        3.60564374432978e-07,
        -3.13300039589662e-06,
        -6.38974746108020e-07,
        -8.63985524672024e-07,
        2.43367665208655e-06,
    ],
    [
        -4.09605238516094e-07,
        -2.51158699554904e-07,
        -1.29359217235188e-07,
        -2.27744642483133e-07,
        7.04065989970205e-08,
    ],
    [
        6.74886341820129e-08,
        -1.02009407061935e-08,
        -3.30790296448812e-08,
        1.64959795655031e-08,
        1.40641779998855e-08,
    ],
    [
        1.31706886235108e-09,
        -1.06243701278671e-09,
        -2.85573799673944e-09,
        3.72566568681289e-09,
        2.48402582003925e-09,
    ],
    [
        -3.68427463251097e-11,
        -1.90028122983781e-10,
        -3.98586561768697e-11,
        1.14458831693287e-11,
        -2.27722300377854e-12,
    ],
    [
        -7.90029729611056e-11,
        3.81213646526419e-11,
        4.63303426711788e-11,
        1.52294835905903e-11,
        -2.99094751490726e-12,
    ],
    [
        -2.36146602045017e-11,
        1.03852674709985e-11,
        -4.47242126307100e-12,
        5.30884113537806e-12,
        1.68499023262969e-12,
    ],
    [
        -3.30107358134527e-13,
        -4.73989085379655e-13,
        5.17199549822684e-13,
        2.34951744478255e-13,
        2.05931351608192e-13,
    ],
    [
        0.000430215687511780,
        -0.000132831373000014,
        -3.41830835017045e-05,
        4.70312161436033e-06,
        -3.84807179340006e-05,
    ],
    [
        1.66861163032403e-05,
        -8.10092908523550e-06,
        8.20658107437905e-06,
        6.12399025026683e-06,
        -1.85536495631911e-06,
    ],
    [
        1.53552093641337e-06,
        2.19486495660361e-06,
        -1.07253805120137e-06,
        -4.72141767909137e-07,
        4.00744581573216e-07,
    ],
    [
        2.56647305130757e-07,
        -8.07492046592274e-08,
        -2.05858469296168e-07,
        1.09784168930599e-07,
        -7.76823030181225e-08,
    ],
    [
        1.77744008115031e-08,
        1.64134677817420e-08,
        4.86163044879020e-09,
        1.13334251800856e-08,
        -7.17260621115426e-09,
    ],
    [
        1.61133063219326e-09,
        -1.85414677057024e-09,
        -2.13798537812651e-09,
        1.15255123229679e-09,
        2.24504700129464e-09,
    ],
    [
        1.23344223096739e-10,
        -1.20385012169848e-10,
        -2.18038256346433e-12,
        3.23033120628279e-11,
        8.01179568213400e-11,
    ],
    [
        -6.55745274387847e-12,
        1.22127104697198e-11,
        5.83805016355883e-12,
        -8.31201582509817e-12,
        1.90985373872656e-12,
    ],
    [
        -2.89199983667265e-12,
        5.05962500506667e-12,
        1.28092925110279e-12,
        5.60353813743813e-13,
        1.76753731968770e-12,
    ],
    [
        -1.61678729774956e-13,
        -3.92206170988615e-13,
        -9.04941327579237e-14,
        1.89847694200763e-13,
        4.10008676756463e-14,
    ],
    [
        -1.16808369005656e-13,
        -9.97464591430510e-14,
        7.46366550245722e-15,
        2.53398578153179e-14,
        1.06510689748906e-14,
    ],
    [
        -0.000113716921384790,
        -0.000131902722651488,
        -0.000162844886485788,
        7.90171538739454e-06,
        -0.000178768066961413,
    ],
    [
        -2.13146535366500e-06,
        -3.57818705543597e-05,
        -1.50825855069298e-05,
        -2.17909259570022e-05,
        -8.19332236308581e-06,
    ],
    [
        -2.88001138617357e-06,
        -2.09957465440793e-06,
        6.81466526687552e-08,
        3.58308906974448e-07,
        -4.18502067223724e-07,
    ],
    [
        -1.10761444317605e-07,
        6.91773860777929e-08,
        8.17125372450372e-08,
        -2.16476237959181e-08,
        7.59221970502074e-08,
    ],
    [
        -9.56994224818941e-09,
        6.64104921728432e-09,
        6.33077902928348e-09,
        2.85721181743727e-09,
        -6.39666681678123e-09,
    ],
    [
        4.62558627839842e-10,
        -1.69014863754621e-09,
        -2.80260429599733e-10,
        4.27558937623863e-11,
        -1.66926133269027e-10,
    ],
    [
        -7.23385132663753e-11,
        5.51961193545280e-11,
        3.04070791942335e-11,
        3.23227055919062e-12,
        8.47312431934829e-11,
    ],
    [
        -1.61189613765486e-11,
        1.66868155925172e-11,
        1.05370341694715e-11,
        -4.41495859079592e-12,
        -2.24939051401750e-12,
    ],
    [
        -8.72229568056267e-13,
        1.88613726203286e-12,
        1.21711137534390e-14,
        -1.13342372297867e-12,
        -6.87151975256052e-13,
    ],
    [
        7.99311988544090e-15,
        4.46150979586709e-14,
        7.50406779454998e-14,
        -3.20385428942275e-14,
        -1.26543636054393e-14,
    ],
    [
        4.80503817699514e-14,
        -3.35545623603729e-14,
        -1.18546423610485e-14,
        4.19419209985980e-15,
        -1.73525614436880e-14,
    ],
    [
        -1.20464898830163e-15,
        -8.80752065000456e-16,
        -1.22214298993313e-15,
        1.69928513019657e-15,
        1.93593051311405e-16,
    ],
    [
        1.68528879784841e-05,
        3.57144412031081e-05,
        -1.65999910125077e-05,
        5.40370336805755e-05,
        0.000118138122851376,
    ],
    [
        -3.28151779115881e-05,
        1.04231790790798e-05,
        -2.80761862890640e-06,
        2.98996152515593e-06,
        -2.67641158709985e-06,
    ],
    [
        -2.08664816151978e-06,
        -1.64463884697475e-06,
        6.79099429284834e-08,
        7.23955842946495e-07,
        -6.86378427465657e-07,
    ],
    [
        -2.88205823027255e-09,
        2.38319699493291e-09,
        1.14169347509045e-07,
        8.12981074994402e-08,
        -1.56957943666988e-07,
    ],
    [
        -7.09711403570189e-09,
        6.29470515502988e-09,
        3.50833306577579e-09,
        8.31289199649054e-09,
        -2.14221463168338e-09,
    ],
    [
        -8.11910123910038e-10,
        3.34047829618955e-10,
        3.70619377446490e-10,
        3.30426088213373e-10,
        4.86297305597865e-11,
    ],
    [
        1.98628160424161e-11,
        -4.98557831380098e-12,
        -5.90523187802174e-12,
        -1.27027116925122e-12,
        1.49982368570355e-11,
    ],
    [
        2.62289263262748e-12,
        3.91242360693861e-12,
        6.56035499387192e-12,
        -1.17412941089401e-12,
        -9.40878197853394e-13,
    ],
    [
        -3.37805010124487e-13,
        5.39454874299593e-13,
        -2.41569839991525e-13,
        -2.41572016820792e-13,
        -3.01983673057198e-13,
    ],
    [
        -1.85034053857964e-13,
        4.31132161871815e-14,
        4.13497222026824e-15,
        -4.60075514595980e-14,
        -1.92454846400146e-14,
    ],
    [
        2.96113888929854e-15,
        -1.11688534391626e-14,
        3.76275373238932e-15,
        -3.72593295948136e-15,
        1.98205490249604e-16,
    ],
    [
        1.40074667864629e-15,
        -5.15564234798333e-16,
        3.56287382196512e-16,
        5.07242777691587e-16,
        -2.30405782826134e-17,
    ],
    [
        2.96822530176851e-16,
        -4.77029898301223e-17,
        1.12782285532775e-16,
        1.58443229778573e-18,
        8.22141904662969e-17,
    ],
];

const BH_B: [[f64; 5]; 91] = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -2.29210587053658e-06,
        -2.33805004374529e-06,
        -7.49312880102168e-07,
        -5.12022747852006e-07,
        5.88926055066172e-07,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -4.63382754843690e-06,
        -2.23853015662938e-06,
        8.14830531656518e-07,
        1.15453269407116e-06,
        -4.53555450927571e-07,
    ],
    [
        -6.92432096320778e-07,
        -2.98734455136141e-07,
        1.48085153955641e-08,
        1.37881746148773e-07,
        -6.92492118460215e-09,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -1.91507979850310e-06,
        -1.83614825459598e-06,
        -7.46807436870647e-07,
        -1.28329122348007e-06,
        5.04937180063059e-07,
    ],
    [
        -8.07527103916713e-07,
        2.83997840574570e-08,
        -6.01890498063025e-08,
        -2.48339507554546e-08,
        2.46284627824308e-08,
    ],
    [
        -2.82995069303093e-07,
        1.38818274596408e-09,
        3.22731214161408e-09,
        2.87731153972404e-10,
        1.53895537278496e-08,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -6.68210270956800e-07,
        -2.19104833297845e-06,
        1.30116691657253e-07,
        4.78445730433450e-07,
        -4.40344300914051e-07,
    ],
    [
        -2.36946755740436e-07,
        -1.32730991878204e-07,
        1.83669593693860e-08,
        7.90218931983569e-08,
        -4.70161979232584e-08,
    ],
    [
        1.07746083292179e-07,
        -4.17088637760330e-09,
        -1.83296035841109e-09,
        -5.80243971371211e-09,
        -2.11682361167439e-09,
    ],
    [
        -5.44712355496109e-08,
        1.89717032256923e-09,
        2.27327316287804e-10,
        7.78400728280038e-10,
        8.82380487618991e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -5.61707049615673e-08,
        -1.09066447089585e-06,
        -2.25742250174119e-07,
        -8.64367795924377e-07,
        1.06411275240680e-08,
    ],
    [
        2.41782935157918e-08,
        -3.65762298303819e-08,
        -6.93420659586875e-08,
        -3.97316214341991e-08,
        -2.08767816486390e-08,
    ],
    [
        6.38293030383436e-08,
        1.11377936334470e-08,
        6.91424941454782e-09,
        1.39887159955004e-09,
        5.25428749022906e-09,
    ],
    [
        1.09291268489958e-08,
        1.23935926756516e-10,
        3.92917259954515e-10,
        -1.79144682483562e-10,
        -9.11802874917597e-10,
    ],
    [
        -4.40957607823325e-09,
        1.45751390560667e-10,
        1.24641258165301e-10,
        -6.45810339804674e-11,
        -8.92894658893326e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        1.54754294162102e-08,
        -1.60154742388847e-06,
        -4.08425188394881e-07,
        6.18170290113531e-09,
        -2.58919765162122e-07,
    ],
    [
        1.37130642286873e-08,
        -6.67813955828458e-08,
        -7.01410996605609e-09,
        3.82732572660461e-08,
        -2.73381870915135e-08,
    ],
    [
        2.19113155379218e-08,
        4.11027496396868e-09,
        6.33816020485226e-09,
        -1.49242411327524e-09,
        -6.14224941851705e-10,
    ],
    [
        6.26573021218961e-09,
        5.17137416480052e-10,
        -3.49784328298676e-10,
        1.13578756343208e-10,
        2.80414613398411e-10,
    ],
    [
        1.65048133258794e-11,
        1.00047239417239e-10,
        1.05124654878499e-10,
        -3.03826002621926e-11,
        4.57155388334682e-11,
    ],
    [
        6.20221691418381e-11,
        9.75852610098156e-12,
        -5.46716005756984e-12,
        1.31643349569537e-11,
        3.61618775715470e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -1.03938913012708e-06,
        -1.78417431315664e-07,
        2.86040141364439e-07,
        1.83508599345952e-08,
        -1.34452220464346e-07,
    ],
    [
        -4.36557481393662e-08,
        7.49780206868834e-09,
        -8.62829428674082e-09,
        5.50577793039009e-09,
        -9.46897502333254e-09,
    ],
    [
        3.43193738406672e-10,
        1.13545447306468e-08,
        1.25242388852214e-09,
        6.03221501959620e-10,
        1.57172070361180e-09,
    ],
    [
        -4.73307591021391e-10,
        1.70855824051391e-10,
        -2.62470421477037e-11,
        2.04525835988874e-10,
        -1.17859695928164e-10,
    ],
    [
        -3.36185995299839e-10,
        3.19243054562183e-11,
        1.17589412418126e-10,
        -1.35478747434514e-12,
        5.11192214558542e-11,
    ],
    [
        3.19640547592136e-11,
        2.94297823804643e-12,
        -1.00651526276990e-11,
        -1.67028733953153e-12,
        3.03938833625503e-12,
    ],
    [
        1.68928641118173e-11,
        -7.90032886682002e-13,
        -1.40899773539137e-12,
        7.76937592393354e-13,
        7.32539820298651e-13,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        2.32949756055277e-07,
        1.46237594908093e-07,
        -1.07770884952484e-07,
        1.26824870644476e-07,
        -2.36345735961108e-08,
    ],
    [
        8.89572676497766e-08,
        7.24810004121931e-08,
        2.67583556180119e-08,
        2.48434796111361e-08,
        -3.55004782858686e-09,
    ],
    [
        -1.00823909773603e-08,
        8.84433929029076e-10,
        -2.55502517594511e-10,
        -5.48034274059119e-10,
        -8.50241938494079e-10,
    ],
    [
        1.13259819566467e-09,
        5.55186945221216e-10,
        7.63679807785295e-11,
        -1.70067998092043e-11,
        1.57081965572493e-10,
    ],
    [
        -2.37748192185353e-10,
        2.45463764948000e-11,
        3.23208414802860e-11,
        -2.72624834520723e-12,
        8.14449183666500e-12,
    ],
    [
        -1.54977633126025e-11,
        4.58754903157884e-12,
        -1.25864665839074e-12,
        2.44139868157872e-12,
        -1.82827441958193e-12,
    ],
    [
        3.28285563794513e-12,
        -1.10072329225465e-12,
        -7.23470501810935e-13,
        5.85309745620389e-13,
        4.11317589687125e-13,
    ],
    [
        4.57596974384170e-13,
        9.84198128213558e-14,
        3.34503817702830e-14,
        7.08431086558307e-15,
        2.79891177268807e-14,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -3.67820719155580e-07,
        6.98497901205902e-07,
        1.83397388750300e-07,
        2.39730262495372e-07,
        -2.58441984368194e-07,
    ],
    [
        5.17793954077994e-08,
        5.54614175977835e-08,
        1.75026214305232e-09,
        -2.55518450411346e-09,
        -6.12272723006537e-09,
    ],
    [
        -7.94292648157198e-09,
        -1.01709107852895e-09,
        -1.49251241812310e-09,
        9.32827213605682e-10,
        -8.24490722043118e-10,
    ],
    [
        1.36410408475679e-11,
        2.16390220454971e-10,
        1.24934806872235e-10,
        -6.82507825145903e-11,
        -4.01575177719668e-11,
    ],
    [
        -1.41619917600555e-11,
        -1.54733230409082e-11,
        1.36792829351538e-11,
        1.11157862104733e-12,
        2.08548465892268e-11,
    ],
    [
        -3.56521723755846e-12,
        4.47877185884557e-12,
        -6.34096209274637e-16,
        -1.13010624512348e-12,
        -2.82018136861041e-13,
    ],
    [
        2.22758955943441e-12,
        -4.63876465559380e-13,
        -5.80688019272507e-13,
        2.45878690598655e-13,
        1.49997666808106e-13,
    ],
    [
        -6.26833903786958e-14,
        2.73416335780807e-14,
        1.91842340758425e-14,
        1.67405061129010e-14,
        -2.45268543953704e-17,
    ],
    [
        1.81972870222228e-14,
        5.43036245069085e-15,
        1.92476637107321e-15,
        8.78498602508626e-17,
        -1.42581647227657e-15,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        9.74322164613392e-07,
        -5.23101820582724e-07,
        -2.81997898176227e-07,
        4.54762451707384e-08,
        -3.34645078118827e-08,
    ],
    [
        -6.75813194549663e-09,
        3.49744702199583e-08,
        -5.09170419895883e-09,
        5.24359476874755e-09,
        4.96664262534662e-09,
    ],
    [
        4.53858847892396e-10,
        -1.49347392165963e-09,
        -2.00939511362154e-09,
        9.30987163387955e-10,
        9.74450200826854e-11,
    ],
    [
        -4.92900885858693e-10,
        5.34223033225688e-12,
        1.08501839729368e-10,
        -6.43526142089173e-11,
        -3.11063319142619e-11,
    ],
    [
        1.38469246386690e-11,
        -7.91180584906922e-12,
        2.26641656746936e-13,
        4.55251515177956e-12,
        6.05270575117769e-12,
    ],
    [
        4.02247935664225e-12,
        1.82776657951829e-12,
        -1.28348801405445e-13,
        -2.16257301300350e-13,
        -5.54363979435025e-14,
    ],
    [
        4.15005914461687e-13,
        -2.00647573581168e-13,
        -1.67278251942946e-13,
        1.30332398257985e-13,
        1.52742363652434e-13,
    ],
    [
        6.36376500056974e-14,
        1.65794532815776e-14,
        -3.80832559052662e-15,
        -6.40262894005341e-16,
        2.42577181848072e-15,
    ],
    [
        -5.55273521249151e-15,
        3.69725182221479e-15,
        2.02114207545759e-15,
        -4.50870833392161e-16,
        9.62950493696677e-17,
    ],
    [
        1.00935904205024e-17,
        6.54751873609395e-17,
        -1.09138810997186e-16,
        -8.62396750098759e-17,
        -3.82788257844306e-17,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        4.21958510903678e-07,
        -8.30678271007705e-08,
        -3.47006439555247e-07,
        -3.36442823712421e-08,
        9.90739768222027e-08,
    ],
    [
        2.64389033612742e-08,
        2.65825090066479e-09,
        -1.28895513428522e-08,
        -7.07182694980098e-10,
        7.10907165301180e-09,
    ],
    [
        6.31203524153492e-09,
        -1.67038260990134e-09,
        1.33104703539822e-09,
        8.34376495185149e-10,
        -2.52478613522612e-10,
    ],
    [
        1.18414896299279e-10,
        -2.57745052288455e-11,
        2.88295935685818e-11,
        -3.27782977418354e-11,
        -1.05705000036156e-11,
    ],
    [
        -4.20826459055091e-12,
        -6.97430607432268e-12,
        -3.90660545970607e-12,
        -3.90449239948755e-13,
        -4.60384797517466e-13,
    ],
    [
        -9.47668356558200e-13,
        6.53305025354881e-13,
        2.63240185434960e-13,
        1.40129115015734e-13,
        3.85788887132074e-14,
    ],
    [
        2.23947810407291e-13,
        7.35262771548253e-15,
        -3.83348211931292e-14,
        4.20376514344176e-14,
        4.26445836468461e-14,
    ],
    [
        -3.88008154470596e-16,
        2.28561424667750e-15,
        -8.73599966653373e-16,
        2.14321147947665e-15,
        6.38631825071920e-16,
    ],
    [
        -8.62165565535721e-15,
        1.79742912149810e-15,
        1.01541125038661e-15,
        -7.91027655831866e-17,
        -4.06505132825230e-16,
    ],
    [
        -2.35355054392189e-16,
        -6.13997759731013e-17,
        -2.73490528665965e-17,
        2.63895177155121e-17,
        -4.47531057245187e-18,
    ],
    [
        6.01909706823530e-17,
        5.35520010856833e-18,
        -2.15530106132531e-18,
        -2.46778496746231e-18,
        -7.09947296442799e-19,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -3.75005956318736e-07,
        -5.39872297906819e-07,
        -1.19929654883034e-07,
        4.52771083775007e-08,
        1.82790552943564e-07,
    ],
    [
        7.82606642505646e-09,
        -1.68890832383153e-08,
        -8.45995188378997e-09,
        1.42958730598502e-09,
        3.21075754133531e-09,
    ],
    [
        4.28818421913782e-09,
        -1.07501469928219e-09,
        8.84086350297418e-10,
        9.74171228764155e-10,
        8.59877149602304e-12,
    ],
    [
        1.28983712172521e-10,
        -6.96375160373676e-11,
        -2.13481436408896e-11,
        1.33516375568179e-11,
        -1.65864626508258e-11,
    ],
    [
        -4.48914384622368e-12,
        9.68953616831263e-13,
        -1.61372463422897e-12,
        -2.09683563440448e-12,
        -1.90096826314068e-12,
    ],
    [
        -1.12626619779175e-13,
        3.34903159106509e-14,
        -1.21721528343657e-13,
        7.46246339290354e-14,
        3.68424909859186e-13,
    ],
    [
        5.08294274367790e-14,
        2.83036159977090e-14,
        1.48074873486387e-14,
        -9.59633528834945e-15,
        -1.26231060951100e-14,
    ],
    [
        -4.01464098583541e-16,
        1.97047929526674e-15,
        -5.29967950447497e-16,
        -3.59120406619931e-16,
        1.69690933982683e-16,
    ],
    [
        -1.73919209873841e-15,
        7.52792462841274e-16,
        3.65589287101147e-16,
        -7.79247612043812e-17,
        -8.24599670368999e-17,
    ],
    [
        -4.61555616150128e-17,
        4.94529746019753e-19,
        -1.09858157212270e-17,
        3.95550811124928e-18,
        3.23972399884100e-18,
    ],
    [
        -2.27040686655766e-17,
        -3.27855689001215e-18,
        -3.30649011116861e-19,
        9.08748546536849e-19,
        8.92197599890994e-19,
    ],
    [
        5.67241944733762e-18,
        3.84449400209976e-19,
        1.77668058015537e-19,
        2.00432838283455e-20,
        -2.00801461564767e-19,
    ],
];

const BW_B: [[f64; 5]; 91] = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -9.56715196386889e-06,
        -3.68040633020420e-08,
        1.27846786489883e-07,
        1.32525487755973e-06,
        1.53075361125066e-06,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -7.17682617983607e-06,
        2.89994188119445e-06,
        -2.97763578173405e-07,
        8.95742089134942e-07,
        3.44416325304006e-07,
    ],
    [
        -8.02661132285210e-07,
        3.66738692077244e-07,
        -3.02880965723280e-07,
        3.54144282036103e-07,
        -1.68873066391463e-07,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -2.89640569283461e-06,
        -7.83566373343614e-07,
        -8.36667214682577e-07,
        -7.41891843549121e-07,
        -9.23922655636489e-08,
    ],
    [
        -1.06144662284862e-06,
        1.57709930505924e-07,
        1.04203025714319e-07,
        1.20783300488461e-07,
        -1.38726055821134e-07,
    ],
    [
        -4.16549018672265e-07,
        -1.35220897698872e-07,
        -6.40269964829901e-08,
        1.63258283210837e-08,
        -2.57958025095959e-08,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        3.52324885892419e-06,
        -2.26705543513814e-07,
        1.53835589488292e-06,
        -3.75263061267433e-07,
        3.69384057396017e-07,
    ],
    [
        -2.06569149157664e-07,
        -9.36260183227175e-08,
        -3.55985284353048e-08,
        -9.13671163891094e-08,
        6.93156256562600e-09,
    ],
    [
        1.32437594740782e-07,
        4.44349887272663e-08,
        -3.38192451721674e-08,
        -3.97263855781102e-08,
        -1.93087822995800e-09,
    ],
    [
        -1.29595244818942e-07,
        -1.40852985547683e-08,
        1.42587592939760e-09,
        7.05779876554001e-09,
        -1.00996269264535e-08,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        4.06960756215938e-06,
        -1.97898540226986e-06,
        7.21905857553588e-08,
        -1.19908881538755e-06,
        -5.67561861536903e-08,
    ],
    [
        6.53369660286999e-08,
        -2.42818687866392e-07,
        -1.66203004559493e-08,
        -2.41512414151897e-08,
        4.45426333411018e-08,
    ],
    [
        1.44650670663281e-07,
        8.50666367433859e-09,
        -4.61165612004307e-09,
        4.88527987491045e-09,
        1.06277326713172e-08,
    ],
    [
        1.86770937103513e-08,
        -6.44197940288930e-10,
        -7.60456736846174e-09,
        -9.97186468682689e-10,
        8.73229752697716e-10,
    ],
    [
        -1.00206566229113e-08,
        1.33934372663121e-09,
        1.41691503439220e-09,
        8.72352590578753e-10,
        -8.04561626629829e-10,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        3.07161843116618e-06,
        1.82962085656470e-06,
        1.87728623016069e-07,
        7.10611617623261e-07,
        2.26499092250481e-07,
    ],
    [
        4.50766403064905e-08,
        -1.67752393078256e-07,
        2.47844723639070e-08,
        -3.56484348424869e-09,
        -1.56634836636584e-08,
    ],
    [
        3.77011651881090e-08,
        -7.23045828480496e-09,
        5.22995988863761e-09,
        -1.03740320341306e-09,
        4.57839777217789e-09,
    ],
    [
        8.09495635883121e-09,
        -3.01977244420529e-10,
        -2.30104544933093e-09,
        3.63658580939428e-10,
        4.39320811714867e-10,
    ],
    [
        9.37087629961269e-11,
        1.00780920426635e-09,
        1.28140539913350e-10,
        -6.65795285522138e-12,
        4.71732796198631e-11,
    ],
    [
        -8.88504487069155e-11,
        -1.63253810435461e-10,
        7.22669710644299e-11,
        5.64715132584527e-11,
        -1.08949308197617e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -2.64054293284174e-07,
        -2.37611606117256e-06,
        -1.83671059706264e-06,
        -3.12199354841993e-07,
        -1.05598289276114e-07,
    ],
    [
        7.41706968747147e-08,
        -1.64359098062646e-08,
        -3.09750224040234e-08,
        -9.68640079410317e-09,
        -7.90399057863403e-08,
    ],
    [
        -1.00254376564271e-08,
        1.12528248631191e-08,
        -2.67841549174100e-09,
        -2.69481819323647e-09,
        1.56550607475331e-09,
    ],
    [
        -2.18568129350729e-09,
        6.26422056977450e-10,
        1.95007291427316e-09,
        3.14226463591125e-10,
        -3.62000388344482e-10,
    ],
    [
        -9.30451291747549e-10,
        5.62175549482704e-11,
        1.01022849902012e-10,
        5.18675856498499e-11,
        5.37561696283235e-11,
    ],
    [
        5.33151334468794e-11,
        1.07571307336725e-10,
        -1.31714567944652e-11,
        -4.17524405900018e-11,
        -2.16737797893502e-12,
    ],
    [
        4.69916869001309e-11,
        -4.34516364859583e-12,
        -6.61054225868897e-12,
        -5.75845818545368e-12,
        -2.32180293529175e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -3.50305843086926e-06,
        1.76085131953403e-06,
        8.16661224478572e-07,
        4.09111042640801e-07,
        -9.85414469804995e-08,
    ],
    [
        1.44670876127274e-07,
        -1.41331228923029e-08,
        -3.06530152369269e-08,
        -1.46732098927996e-08,
        -2.30660839364244e-08,
    ],
    [
        -2.00043052422933e-08,
        1.72145861031776e-09,
        2.13714615094209e-09,
        1.02982676689194e-09,
        -1.64945224692217e-10,
    ],
    [
        1.23552540016991e-09,
        1.42028470911613e-09,
        8.79622616627508e-10,
        -7.44465600265154e-10,
        -7.17124672589442e-11,
    ],
    [
        -6.67749524914644e-10,
        -5.77722874934050e-11,
        3.40077806879472e-11,
        4.26176076541840e-11,
        8.23189659748212e-11,
    ],
    [
        -4.62771648935992e-11,
        -7.24005305716782e-13,
        1.18233730497485e-12,
        5.18156973532267e-12,
        -1.53329687155297e-12,
    ],
    [
        4.75581699468619e-12,
        -3.79782291469732e-12,
        1.33077109836853e-12,
        -1.02426020107120e-12,
        3.10385019249130e-13,
    ],
    [
        1.66486090578792e-12,
        1.08573672403649e-12,
        1.26268044166279e-13,
        -1.23509297742757e-13,
        -1.81842007284038e-13,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        9.93870680202303e-08,
        -1.85264736035628e-06,
        -5.58942734710854e-07,
        -5.54183448316270e-07,
        -3.95581289689398e-08,
    ],
    [
        7.88329069002365e-08,
        2.04810091451078e-08,
        3.74588851000076e-09,
        3.42429296613803e-08,
        -2.00840228416712e-08,
    ],
    [
        -5.93700447329696e-10,
        -6.57499436973459e-10,
        -6.90560448220751e-09,
        3.56586371051089e-09,
        7.33310245621566e-11,
    ],
    [
        -6.38101662363634e-11,
        4.23668020216529e-10,
        -2.43764895979202e-10,
        -9.31466610703172e-11,
        -3.17491457845975e-10,
    ],
    [
        1.50943725382470e-11,
        -6.11641188685078e-11,
        -4.37018785685645e-11,
        -2.32871158949602e-11,
        4.19757251950526e-11,
    ],
    [
        -1.18165328825853e-11,
        -9.91299557532438e-13,
        6.40908678055865e-14,
        2.41049422936434e-12,
        -8.20746054454953e-14,
    ],
    [
        6.01892101914838e-12,
        -8.78487122873450e-13,
        -1.58887481332294e-12,
        -3.13556902469604e-13,
        5.14523727801645e-14,
    ],
    [
        -1.50791729401891e-13,
        -1.45234807159695e-13,
        1.65302377570887e-13,
        -5.77094211651483e-15,
        9.22218953528393e-14,
    ],
    [
        -1.85618902787381e-14,
        5.64333811864051e-14,
        -9.94311377945570e-15,
        -2.40992156199999e-15,
        -2.19196760659665e-14,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -8.16252352075899e-08,
        1.61725487723444e-06,
        9.55522506715921e-07,
        4.02436267433511e-07,
        -2.80682052597712e-07,
    ],
    [
        7.68684790328630e-09,
        -5.00940723761353e-09,
        -2.43640127974386e-08,
        -2.59119930503129e-08,
        3.35015169182094e-08,
    ],
    [
        7.97903115186673e-09,
        3.73803883416618e-09,
        3.27888334636662e-09,
        1.37481300578804e-09,
        -1.10677168734482e-10,
    ],
    [
        -1.67853012769912e-09,
        -1.61405252173139e-10,
        -1.98841576520056e-10,
        -1.46591506832192e-11,
        9.35710487804660e-11,
    ],
    [
        4.08807084343221e-11,
        -3.74514169689568e-11,
        -3.03638493323910e-11,
        -5.02332555734577e-12,
        -8.03417498408344e-12,
    ],
    [
        6.48922619024579e-12,
        1.96166891023817e-12,
        -1.96968755122868e-12,
        -5.20970156382361e-12,
        -1.62656885103402e-12,
    ],
    [
        1.28603518902875e-12,
        -4.88146958435109e-13,
        -3.37034886991840e-13,
        1.37393696103000e-14,
        4.41398325716943e-14,
    ],
    [
        1.48670014793021e-13,
        4.41636026364555e-14,
        2.06210477976005e-14,
        -3.43717583585390e-14,
        -1.21693704024213e-14,
    ],
    [
        -1.67624180330244e-14,
        6.59317111144238e-15,
        2.57238525440646e-15,
        -3.21568425020512e-17,
        5.29659568026553e-15,
    ],
    [
        7.85453466393227e-16,
        6.91252183915939e-16,
        -1.20540764178454e-15,
        -3.85803892583301e-16,
        3.46606994632006e-16,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        2.86710087625579e-06,
        -1.68179842305865e-06,
        -8.48306772016870e-07,
        -7.08798062479598e-07,
        -1.27469453733635e-07,
    ],
    [
        2.11824305734993e-09,
        2.02274279084379e-08,
        1.61862253091554e-08,
        3.25597167111807e-08,
        3.40868964045822e-09,
    ],
    [
        1.21757111431438e-08,
        1.68405530472906e-09,
        1.55379338018638e-09,
        -3.81467795805531e-10,
        2.53316405545058e-09,
    ],
    [
        -9.98413758659768e-11,
        5.38382145421318e-10,
        3.92629628330704e-10,
        -1.43067134097778e-10,
        3.74959329667113e-12,
    ],
    [
        -1.57270407028909e-11,
        -9.02797202317592e-12,
        8.45997059887690e-12,
        4.71474382524218e-12,
        5.41880986596427e-12,
    ],
    [
        -1.20658618702054e-12,
        7.12940685593433e-13,
        1.02148613026937e-12,
        1.63063852348169e-13,
        1.74048793197708e-13,
    ],
    [
        3.80559390991789e-13,
        1.19678271353485e-13,
        9.72859455604188e-14,
        5.42642400031729e-14,
        8.18796710714586e-14,
    ],
    [
        -4.69629218656902e-14,
        5.59889038686206e-15,
        2.05363292795059e-15,
        5.38599403288686e-15,
        -2.68929559474202e-15,
    ],
    [
        -1.88759348081742e-14,
        5.20975954705924e-15,
        -4.43585653096395e-16,
        5.57436617793556e-16,
        -3.95922805817677e-16,
    ],
    [
        -9.80871456373282e-16,
        2.50857658461759e-17,
        -1.24253000050963e-16,
        6.00857065211394e-17,
        3.53799635311500e-18,
    ],
    [
        2.49370713054872e-16,
        -1.49119714269816e-17,
        -3.12276052640583e-17,
        -2.42001662334001e-17,
        -1.69766504318143e-17,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -1.69222102455713e-06,
        1.64277906173064e-06,
        5.28855114364096e-07,
        4.28159853268650e-07,
        -1.57362445882665e-07,
    ],
    [
        1.67656782413678e-08,
        -3.77746114074055e-08,
        -2.21564555842165e-08,
        -3.37071806992217e-08,
        1.47454008739800e-08,
    ],
    [
        1.06080499491408e-08,
        3.21990403709678e-09,
        3.87301757435359e-09,
        2.92241827834347e-10,
        -1.86619473655742e-11,
    ],
    [
        1.62399669665839e-10,
        3.51322865845172e-10,
        2.67086377702958e-11,
        -1.31596563625491e-10,
        3.14164569507034e-11,
    ],
    [
        -2.02180016657259e-11,
        2.03305178342732e-11,
        6.34969032565839e-12,
        5.99522296668787e-12,
        -4.46275273451008e-12,
    ],
    [
        -9.88409290158885e-13,
        -1.47692750858224e-13,
        3.14655550730530e-13,
        -2.41857189187879e-13,
        4.47727504501486e-13,
    ],
    [
        1.71430777754854e-13,
        1.73950835042486e-13,
        5.92323956541558e-14,
        8.06625710171825e-15,
        2.33252485755634e-14,
    ],
    [
        -1.74184545690134e-15,
        -8.18003353124179e-16,
        -6.62369006497819e-16,
        4.16303374396147e-15,
        7.06513748014024e-15,
    ],
    [
        -6.02936238677014e-15,
        1.89241084885229e-15,
        1.99097881944270e-17,
        -6.99974290696640e-16,
        -2.69504942597709e-17,
    ],
    [
        -4.65632962602379e-16,
        3.70281995445114e-18,
        -9.04232973763345e-17,
        2.20847370761932e-17,
        7.62909453726566e-17,
    ],
    [
        -6.25921477907943e-17,
        -2.10532795609842e-17,
        -1.03808073867183e-17,
        1.15091380049019e-18,
        4.66794445408388e-19,
    ],
    [
        9.39427013576903e-18,
        9.17044662931859e-19,
        2.04132745117549e-18,
        -1.72364063154625e-19,
        -1.18098896532163e-18,
    ],
];

const CH_B: [[f64; 5]; 91] = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        3.44092035729033e-05,
        -1.21876825440561e-05,
        -1.87490665238967e-05,
        -2.60980336247863e-05,
        4.31639313264615e-06,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -2.60125613000133e-05,
        1.70570295762269e-05,
        3.08331896996832e-05,
        1.66256596588688e-05,
        -1.07841055501996e-05,
    ],
    [
        8.74011641844073e-06,
        -2.25874169896607e-06,
        6.50985196673747e-07,
        1.30424765493752e-06,
        -1.85081244549542e-07,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        3.77496505484964e-05,
        -1.08198973553337e-05,
        -1.67717574544937e-05,
        -3.22476096673598e-05,
        1.12281888201134e-05,
    ],
    [
        -7.68623378647958e-07,
        -4.01400837153063e-06,
        -2.16390246700835e-06,
        -1.76912959937924e-06,
        -1.12740084951955e-06,
    ],
    [
        -2.37092815818895e-06,
        -9.52317223759653e-07,
        -2.22722065579131e-07,
        -6.25157619772530e-08,
        1.86582003894639e-08,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -6.10254317785872e-05,
        -2.51815503068494e-05,
        2.01046207874667e-05,
        7.21107723367308e-06,
        -1.30692058660457e-05,
    ],
    [
        -9.60655417241537e-06,
        -7.31381721742373e-06,
        -2.52767927589636e-06,
        9.09039973214621e-07,
        -6.76454911344246e-07,
    ],
    [
        -2.25743206384908e-08,
        2.33058746737575e-07,
        2.24746779293445e-07,
        6.78551351968876e-08,
        1.25076011387284e-07,
    ],
    [
        -2.25744112770133e-07,
        -1.44429560891636e-07,
        -2.96810417448652e-08,
        -5.93858519742856e-08,
        -2.43210229455420e-08,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        7.45721015256308e-06,
        -3.81396821676410e-05,
        -1.41086198468687e-05,
        -2.28514517574713e-05,
        7.28638705683277e-06,
    ],
    [
        -5.77517778169692e-06,
        -3.93061211403839e-06,
        -2.17369763310752e-06,
        -1.48060935583664e-07,
        -2.74200485662814e-07,
    ],
    [
        4.52962035878238e-07,
        9.80990375495214e-07,
        4.67492045269286e-07,
        -8.31032252212116e-09,
        1.69426023427740e-07,
    ],
    [
        7.20536791795515e-10,
        2.75612253452141e-09,
        2.47772119382536e-09,
        4.30621825021233e-09,
        -2.86498479499428e-08,
    ],
    [
        -2.46253956492716e-08,
        -3.10300833499669e-09,
        8.06559148724445e-09,
        2.98197408430123e-10,
        6.32503656532846e-09,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -6.01147094179306e-05,
        -3.16631758509869e-05,
        4.10038115100010e-06,
        3.55215057231403e-07,
        -2.23606515237408e-06,
    ],
    [
        -2.85937516921923e-06,
        -3.67775706610630e-06,
        -5.06445540401637e-07,
        8.21776759711184e-07,
        -5.98690271725558e-07,
    ],
    [
        7.77122595418965e-07,
        3.60896376754085e-07,
        3.88610487893381e-07,
        -4.39533892679537e-08,
        -6.26882227849174e-08,
    ],
    [
        1.05759993661891e-07,
        2.58009912408833e-08,
        -1.51356049060972e-08,
        -1.13335813107412e-09,
        5.37470857850370e-10,
    ],
    [
        7.99831506181984e-09,
        1.67423735327465e-09,
        2.94736760548677e-09,
        -1.56727133704788e-09,
        8.46186800849124e-10,
    ],
    [
        3.07727104043851e-09,
        3.93584215798484e-10,
        3.86721562770643e-11,
        1.72181091277391e-10,
        -2.16915737920145e-10,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -1.16335389078126e-05,
        -1.39864676661484e-05,
        2.52546278407717e-06,
        -8.79152625440188e-06,
        -8.97665132187974e-06,
    ],
    [
        -3.95874550504316e-06,
        -1.17976262528730e-07,
        7.03189926369300e-07,
        3.38907065351535e-07,
        -3.67714052493558e-07,
    ],
    [
        2.29082449370440e-07,
        5.72961531093329e-07,
        4.21969662578894e-08,
        1.24112958141431e-08,
        9.56404486571888e-08,
    ],
    [
        1.44631865298671e-09,
        6.19368473895584e-09,
        1.67110424041236e-09,
        2.57979463602951e-09,
        -6.90806907510366e-09,
    ],
    [
        1.77235802019153e-09,
        -8.14388846228970e-10,
        4.50421956523579e-09,
        5.67452314909707e-10,
        2.47610443675560e-09,
    ],
    [
        4.85932343880617e-10,
        2.24864117422804e-10,
        -2.22534534468511e-10,
        -7.96395824973477e-11,
        3.12587399902493e-12,
    ],
    [
        -3.20173937255409e-11,
        -1.29872402028088e-11,
        -4.24092901203818e-11,
        2.66570185704416e-11,
        -5.25164954403909e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -1.36010179191872e-05,
        1.77873053642413e-05,
        4.80988546657119e-06,
        3.46859608161212e-06,
        -1.73247520896541e-06,
    ],
    [
        2.00020483116258e-06,
        2.43393064079673e-06,
        1.21478843695862e-06,
        1.95582820041644e-07,
        -3.11847995109088e-07,
    ],
    [
        -8.13287218979310e-09,
        1.05206830238665e-08,
        6.54040136224164e-09,
        -1.96402660575990e-08,
        -1.40379796070732e-08,
    ],
    [
        4.01291020310740e-08,
        2.92634301047947e-08,
        6.04179709273169e-09,
        8.61849065020545e-10,
        5.98065429697245e-09,
    ],
    [
        -1.06149335032911e-09,
        -4.39748495862323e-10,
        8.83040310269353e-10,
        3.49392227277679e-10,
        8.57722299002622e-10,
    ],
    [
        -1.25049888909390e-11,
        2.05203288281631e-10,
        1.37817670505319e-11,
        6.82057794430145e-11,
        -9.41515631694254e-11,
    ],
    [
        7.47196022644130e-12,
        -2.51369898528782e-11,
        -2.12196687809200e-11,
        1.55282119505201e-11,
        9.99224438231805e-12,
    ],
    [
        -7.90534019004874e-13,
        3.55824506982589e-12,
        8.00835777767281e-13,
        8.73460019069655e-13,
        1.34176126600106e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        3.12855262465316e-05,
        1.31629386003608e-05,
        2.65598119437581e-06,
        8.68923340949135e-06,
        -7.51164082949678e-06,
    ],
    [
        1.56870792650533e-06,
        1.89227301685370e-06,
        4.15620385341985e-07,
        -2.74253787880603e-07,
        -4.28826210119200e-07,
    ],
    [
        -9.99176994565587e-08,
        -1.10785129426286e-07,
        -1.10318125091182e-07,
        6.22726507350764e-09,
        -3.39214566386250e-08,
    ],
    [
        1.24872975018433e-08,
        1.10663206077249e-08,
        5.40658975901469e-09,
        -2.79119137105115e-09,
        -2.47500096192502e-09,
    ],
    [
        1.11518917154060e-10,
        -4.21965763244849e-10,
        3.26786005211229e-10,
        1.93488254914545e-10,
        7.00774679999972e-10,
    ],
    [
        1.50889220040757e-10,
        1.03130002661366e-10,
        -3.09481760816903e-11,
        -4.47656630703759e-11,
        -7.36245021803800e-12,
    ],
    [
        -1.91144562110285e-12,
        -1.11355583995978e-11,
        -1.76207323352556e-11,
        8.15289793192265e-12,
        3.45078925412654e-12,
    ],
    [
        -2.73248710476019e-12,
        -1.65089342283056e-13,
        -2.20125355220819e-13,
        5.32589191504356e-13,
        5.70008982140874e-13,
    ],
    [
        8.06636928368811e-13,
        1.30893069976672e-13,
        9.72079137767479e-14,
        3.87410156264322e-14,
        -5.56410013263563e-14,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        2.02454485403216e-05,
        -9.77720471118669e-06,
        -4.35467548126223e-06,
        2.19599868869063e-06,
        -3.26670819043690e-06,
    ],
    [
        -3.21839256310540e-08,
        8.38760368015005e-07,
        -5.08058835724060e-07,
        4.16177282491396e-08,
        1.53842592762120e-07,
    ],
    [
        -1.57377633165313e-07,
        -7.86803586842404e-08,
        -7.40444711426898e-08,
        3.15259864117954e-08,
        5.60536231567172e-09,
    ],
    [
        -3.26080428920229e-10,
        -3.14576780695439e-09,
        8.46796096612981e-10,
        -2.59329379174262e-09,
        -8.01054756588382e-10,
    ],
    [
        -4.58725236153576e-11,
        -6.87847958546571e-11,
        8.18226480126754e-12,
        1.81082075625897e-10,
        1.74510532938256e-10,
    ],
    [
        7.60233505328792e-11,
        4.76463939581321e-11,
        -2.47198455442033e-11,
        -8.83439688929965e-12,
        5.93967446277316e-13,
    ],
    [
        -8.92919292558887e-12,
        -4.38524572312029e-12,
        -4.02709146060896e-12,
        4.84344426425295e-12,
        5.12869042781520e-12,
    ],
    [
        1.91518361809952e-12,
        3.06846255371817e-13,
        -2.44830265306345e-13,
        7.86297493099244e-14,
        2.72347805801980e-13,
    ],
    [
        9.09936624159538e-14,
        7.20650818861447e-15,
        2.45383991578283e-14,
        -4.79580974186462e-15,
        3.64604724046944e-14,
    ],
    [
        -4.63611142770709e-14,
        1.73908246420636e-15,
        -4.41651410674801e-15,
        -6.61409045306922e-16,
        -1.60016049099639e-15,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        6.17105245892845e-06,
        -1.04342983738457e-05,
        -1.72711741097994e-05,
        -8.16815967888426e-07,
        3.42789959967593e-06,
    ],
    [
        -2.44014060833825e-07,
        2.06991837444652e-07,
        -3.85805819475679e-07,
        1.67162359832166e-08,
        4.15139610402483e-07,
    ],
    [
        8.18199006804020e-08,
        -3.20013409049159e-08,
        5.94000906771151e-08,
        2.24122167188946e-08,
        -1.33796186160409e-08,
    ],
    [
        7.66269294674338e-11,
        -6.07862178874828e-10,
        4.95795757186248e-10,
        -3.07589245481422e-10,
        3.44456287710689e-10,
    ],
    [
        -1.84076250254929e-10,
        -1.30985312312781e-10,
        -1.52547325533276e-10,
        -2.51000125929512e-11,
        -1.93924012590455e-11,
    ],
    [
        -2.93307452197665e-11,
        2.88627386757582e-11,
        5.58812021182217e-12,
        -1.68692874069187e-13,
        1.80464313900575e-12,
    ],
    [
        -9.59053874473003e-13,
        6.04803122874761e-13,
        -9.80015608958536e-13,
        1.70530372034214e-12,
        1.70458664160775e-12,
    ],
    [
        2.80169588226043e-13,
        9.09573148053551e-14,
        2.16449186617004e-14,
        1.15550091496353e-13,
        4.97772796761321e-14,
    ],
    [
        -3.04524400761371e-14,
        3.42845631349694e-14,
        2.44230630602064e-14,
        5.76017546103056e-16,
        -9.74409465961093e-15,
    ],
    [
        5.98765340844291e-15,
        -2.63942474859535e-15,
        -1.80204805804437e-15,
        -1.84981819321183e-16,
        -5.85073392163660e-16,
    ],
    [
        -2.37069441910133e-15,
        2.87429226086856e-16,
        -1.67055963193389e-16,
        2.72110684914090e-18,
        8.46646962667892e-17,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -2.71386164105722e-05,
        -1.41834938338454e-05,
        -2.00777928859929e-07,
        5.94329804681196e-07,
        8.61856994375586e-06,
    ],
    [
        -3.93656495458664e-08,
        -6.36432821807576e-07,
        -2.47887475106438e-07,
        -2.64906446204966e-08,
        1.10689794197004e-07,
    ],
    [
        5.25319489188562e-08,
        9.00866357158695e-09,
        5.00693379572512e-08,
        2.47269011056404e-08,
        -7.27648556194598e-09,
    ],
    [
        1.87207107149043e-09,
        -1.46428282396138e-09,
        -2.71812237167257e-10,
        8.44902265891466e-10,
        -5.62683870906027e-10,
    ],
    [
        -1.08295119666184e-10,
        4.75553388543793e-11,
        -5.49429386495686e-11,
        -6.60907871731611e-11,
        -5.97347322824822e-11,
    ],
    [
        -4.95118306815571e-12,
        5.31083735234970e-13,
        -1.93679746327378e-12,
        -1.61770521840510e-12,
        1.23276727202510e-11,
    ],
    [
        6.68582682909900e-13,
        7.38288575160449e-13,
        5.47630483499201e-13,
        -1.00770258118914e-13,
        -1.65564928475981e-13,
    ],
    [
        5.80963409268471e-14,
        6.93474288078737e-14,
        6.60728092794315e-15,
        -5.21029056725202e-15,
        -1.11283532854883e-16,
    ],
    [
        -4.10567742688903e-15,
        1.62252646805882e-14,
        1.00774699865989e-14,
        -2.44793214897877e-16,
        -1.59283906414563e-15,
    ],
    [
        1.84669506619904e-17,
        8.28473337813919e-17,
        -1.53400662078899e-16,
        -5.01060672199689e-17,
        -2.20727935766132e-16,
    ],
    [
        2.65355116203636e-16,
        -3.70233146147684e-17,
        3.52689394451586e-18,
        -8.62215942516328e-18,
        9.26909361974526e-18,
    ],
    [
        9.94266950643135e-17,
        4.17028699663441e-18,
        -7.65153491125819e-21,
        -5.62131270981041e-18,
        -3.03732817297438e-18,
    ],
];

const CW_B: [[f64; 5]; 91] = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -0.000209104872912563,
        -1.41530274973540e-05,
        3.00318745764815e-05,
        -1.82864291318284e-05,
        -7.62965409959238e-06,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -0.000186336519900275,
        0.000191256553935638,
        7.28356195304996e-05,
        3.59637869639906e-05,
        -2.53927226167388e-05,
    ],
    [
        0.000108195343799485,
        -6.97050977217619e-05,
        -6.68037133871099e-05,
        2.30387653190503e-05,
        -1.22735483925784e-05,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        0.000119941091277039,
        -7.70547844186875e-05,
        -8.15376297964528e-05,
        1.06005789545203e-05,
        2.31177232268720e-05,
    ],
    [
        -1.77494760217164e-05,
        -1.37061385686605e-05,
        -1.74805936475816e-05,
        -6.91745900867532e-07,
        -7.10231790947787e-06,
    ],
    [
        -1.47564103733219e-05,
        2.08890785485260e-06,
        3.19876879447867e-06,
        9.43984664503715e-07,
        -4.90480527577521e-06,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        4.93300138389457e-05,
        -6.77641298460617e-05,
        -3.25043347246397e-05,
        8.33226714911921e-06,
        8.11499972792905e-06,
    ],
    [
        -2.80449863471272e-05,
        -1.04367606414606e-05,
        1.64473584641163e-07,
        -3.57420965807816e-06,
        2.95887156564038e-06,
    ],
    [
        1.88835280111533e-06,
        5.69125761193702e-07,
        -2.22757382799409e-06,
        -1.96699131032252e-07,
        -2.91861219283659e-07,
    ],
    [
        -4.69918971436680e-06,
        -7.00778948636735e-07,
        2.97544157334673e-09,
        3.86100512544410e-07,
        2.30939653701027e-07,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        1.77050610394149e-05,
        -3.18353071311574e-05,
        3.04232260950316e-05,
        -6.26821316488169e-05,
        -1.75094810002378e-06,
    ],
    [
        9.25605901565775e-06,
        -8.25179123302247e-06,
        6.74032752408358e-06,
        3.22192289084524e-06,
        6.09414500075259e-06,
    ],
    [
        4.28233825242200e-06,
        2.10470570087927e-07,
        -4.75050074985668e-07,
        -4.89382663470592e-07,
        8.75232347469207e-07,
    ],
    [
        8.50393520366934e-07,
        1.58764911467186e-07,
        -2.16267638321210e-07,
        -7.43341300487416e-10,
        1.75131729813230e-07,
    ],
    [
        -2.87064111623119e-07,
        4.50393893102830e-08,
        6.63315044416690e-08,
        7.61199387418853e-08,
        -6.05694385243652e-09,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -1.95692079507947e-05,
        5.15486098887851e-05,
        3.00852761598173e-05,
        1.21485028343416e-05,
        -6.72450521493428e-06,
    ],
    [
        5.34496867088158e-06,
        3.90973451680699e-06,
        3.70148924718425e-06,
        5.73731499938212e-08,
        5.52258220288780e-07,
    ],
    [
        3.39950838185315e-07,
        -5.63443976772634e-07,
        4.52082211980595e-07,
        -2.57094645806243e-07,
        -6.84885762924729e-08,
    ],
    [
        2.15793276880684e-07,
        2.05911354090873e-07,
        1.33747872341142e-08,
        -2.07997626478952e-08,
        -3.69812938736019e-08,
    ],
    [
        2.11952749403224e-09,
        4.04317822544732e-08,
        2.40972024883650e-09,
        8.56289126938059e-09,
        2.31035283490200e-08,
    ],
    [
        -2.08402298813248e-09,
        -8.50243600879112e-09,
        2.60895410117768e-09,
        -6.69156841738591e-10,
        -5.16280278087006e-09,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        0.000124901291436683,
        -5.70770326719086e-05,
        -8.44887248105015e-05,
        -3.11442665354698e-05,
        -1.12982893252046e-05,
    ],
    [
        -8.38934444233944e-06,
        1.56860091415414e-06,
        -1.77704563531825e-06,
        -5.70219068898717e-08,
        -4.30377735031244e-06,
    ],
    [
        3.72965318017681e-07,
        6.98175439446187e-07,
        1.75760544807919e-08,
        1.59731284857151e-07,
        3.62363848767891e-07,
    ],
    [
        -2.32148850787091e-07,
        -4.21888751852973e-08,
        8.35926113952108e-08,
        -2.24572480575674e-08,
        -6.92114100904503e-08,
    ],
    [
        -2.92635642210745e-09,
        3.38086229163415e-09,
        4.72186694662901e-09,
        -8.32354437305758e-11,
        4.19673890995627e-09,
    ],
    [
        -1.26452887692900e-09,
        1.91309690886864e-09,
        1.54755631983655e-09,
        -1.09865169400249e-09,
        1.83645326319994e-10,
    ],
    [
        9.92539437011905e-10,
        -2.96318203488300e-10,
        1.17466020823486e-10,
        -5.00185957995526e-10,
        -8.54777591408537e-11,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -0.000182885335404854,
        7.27424724520089e-05,
        3.05286278023427e-05,
        2.55324463432562e-05,
        -6.39859510763234e-06,
    ],
    [
        -5.21449265232557e-06,
        -6.70572386081398e-06,
        -3.95473351292738e-06,
        -6.41023334372861e-07,
        -3.11616331059009e-06,
    ],
    [
        2.37090789071727e-07,
        3.58427517014705e-07,
        2.55709192777007e-07,
        8.44593804408541e-08,
        9.27243162355359e-09,
    ],
    [
        7.24370898432057e-08,
        -7.43945120337710e-09,
        8.61751911975683e-10,
        -2.34651212610623e-08,
        2.94052921681456e-09,
    ],
    [
        -1.22127317934425e-08,
        -3.89758984276768e-09,
        4.12890383904924e-11,
        2.06528068002723e-09,
        1.73488696972270e-09,
    ],
    [
        -5.44137406907620e-10,
        -4.81034553189921e-10,
        -2.56101759039694e-11,
        3.21880564410154e-10,
        -2.70195343165250e-11,
    ],
    [
        1.08394225300546e-10,
        -7.99525492688661e-11,
        1.73850287030654e-10,
        -8.06390014426271e-11,
        -7.63143364291160e-13,
    ],
    [
        -3.41446959267441e-11,
        2.72675729042792e-11,
        5.69674704865345e-12,
        -3.38402998344892e-12,
        -2.96732381931007e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        2.91161315987250e-05,
        -7.24641166590735e-05,
        -8.58323519857884e-06,
        -1.14037444255820e-05,
        1.32244819451517e-05,
    ],
    [
        1.24266748259826e-06,
        -4.13127038469802e-06,
        -8.47496394492885e-07,
        5.48722958754267e-07,
        -1.98288551821205e-06,
    ],
    [
        -1.70671245196917e-08,
        1.36891127083540e-08,
        -2.80901972249870e-07,
        -5.45369793946222e-09,
        -9.58796303763498e-08,
    ],
    [
        1.14115335901746e-08,
        2.79308166429178e-08,
        -1.71144803132413e-08,
        4.86116243565380e-09,
        -8.13061459952280e-09,
    ],
    [
        -1.19144311035824e-09,
        -1.28197815211763e-09,
        -1.22313592972373e-09,
        6.23116336753674e-10,
        2.11527825898689e-09,
    ],
    [
        4.94618645030426e-10,
        -1.01554483531252e-10,
        -3.58808808952276e-10,
        1.23499783028794e-10,
        -1.21017599361833e-10,
    ],
    [
        1.33959569836451e-10,
        -1.87140898812283e-11,
        -3.04265350158941e-11,
        -1.42907553051431e-11,
        -1.09873858099638e-11,
    ],
    [
        1.30277419203512e-11,
        -4.95312627777245e-12,
        2.23070215544358e-12,
        1.66450226016423e-12,
        6.26222944728474e-12,
    ],
    [
        -4.40721204874728e-12,
        2.99575133064885e-12,
        -1.54917262009097e-12,
        8.90015664527060e-14,
        -1.59135267012937e-12,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -4.17667211323160e-05,
        1.39005215116294e-05,
        1.46521361817829e-05,
        3.23485458024416e-05,
        -8.57936261085263e-06,
    ],
    [
        9.48491026524450e-07,
        1.67749735481991e-06,
        6.80159475477603e-07,
        -1.34558044496631e-06,
        1.62108231492249e-06,
    ],
    [
        -2.67545753355631e-07,
        -3.31848493018159e-08,
        1.05837219557465e-07,
        1.55587655479400e-07,
        -2.84996014386667e-08,
    ],
    [
        -5.15113778734878e-08,
        8.83630725241303e-09,
        3.36579455982772e-09,
        -6.22350102096402e-09,
        5.03959133095369e-09,
    ],
    [
        2.04635880823035e-11,
        -1.07923589059151e-09,
        -6.96482137669712e-10,
        -4.70238500452793e-10,
        -6.60277903598297e-10,
    ],
    [
        -2.41897168749189e-11,
        1.33547763615216e-10,
        -5.13534673658908e-11,
        -8.32767177662817e-11,
        5.72614717082428e-11,
    ],
    [
        7.55170562359940e-12,
        -1.57123461699055e-11,
        -1.48874069619124e-11,
        -7.10529462981252e-13,
        -7.99006335025107e-12,
    ],
    [
        2.41883156738960e-12,
        2.97346980183361e-12,
        1.28719977731450e-12,
        -2.49240876894143e-12,
        6.71155595793198e-13,
    ],
    [
        4.16995565336914e-13,
        -1.71584521275288e-13,
        -7.23064067359978e-14,
        2.45405880599037e-13,
        4.43532934905830e-13,
    ],
    [
        3.56937508828997e-14,
        2.43012511260300e-14,
        -7.96090778289326e-14,
        -1.59548529636358e-14,
        8.99103763000507e-15,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        0.000117579258399489,
        -4.52648448635772e-05,
        -2.69130037097862e-05,
        -3.82266335794366e-05,
        -4.36549257701084e-06,
    ],
    [
        -1.43270371215502e-06,
        1.21565440183855e-06,
        8.53701136074284e-07,
        1.52709810023665e-06,
        1.22382663462904e-06,
    ],
    [
        3.06089147519664e-07,
        9.79084123751975e-08,
        7.96524661441178e-08,
        4.54770947973458e-08,
        2.22842369458882e-07,
    ],
    [
        -9.94254707745127e-09,
        1.43251376378012e-08,
        1.93911753685160e-08,
        -6.52214645690987e-09,
        -1.97114016452408e-09,
    ],
    [
        -9.20751919828404e-10,
        -9.44312829629076e-10,
        7.24196738163952e-11,
        -6.71801072324561e-11,
        2.33146774065873e-10,
    ],
    [
        -1.43544298956410e-11,
        1.78464235318769e-10,
        7.69950023012326e-11,
        -4.22390057304453e-12,
        3.05176324574816e-11,
    ],
    [
        -7.88053753973990e-12,
        -3.20207793051003e-12,
        1.01527407317625e-12,
        6.02788185858449e-12,
        1.14919530900453e-11,
    ],
    [
        -1.21558899266069e-12,
        5.31300597882986e-13,
        3.44023865079264e-13,
        -6.22598216726224e-14,
        -5.47031650765402e-14,
    ],
    [
        -4.15627948750943e-13,
        2.77620907292721e-13,
        -8.99784134364011e-14,
        1.07254247320864e-13,
        6.85990080564196e-14,
    ],
    [
        -3.91837863922901e-14,
        9.74714976816180e-15,
        6.79982450963903e-15,
        -2.41420876658572e-15,
        -2.20889384455344e-15,
    ],
    [
        9.25912068402776e-15,
        -4.02621719248224e-15,
        -2.43952036351187e-15,
        -1.97006876049866e-15,
        1.03065621527869e-16,
    ],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [
        -0.000103762036940193,
        4.38145356960292e-05,
        2.43406920349913e-05,
        7.89103527673736e-06,
        -1.66841465339160e-05,
    ],
    [
        -1.18428449371744e-06,
        -1.30188721737259e-06,
        -1.88013557116650e-06,
        -1.01342046295303e-06,
        9.21813037802502e-07,
    ],
    [
        1.51836068712460e-07,
        1.11362553803933e-07,
        1.55375052233052e-07,
        1.94450910788747e-09,
        -1.73093755828342e-08,
    ],
    [
        -3.77758211813121e-09,
        1.23323969583610e-08,
        1.72510045250302e-09,
        -1.88609789458597e-09,
        1.28937597985937e-09,
    ],
    [
        -1.07947760393523e-09,
        5.26051570105365e-10,
        -3.67657536332496e-11,
        3.16110123523840e-10,
        -3.24273198242170e-10,
    ],
    [
        -2.00385649209820e-12,
        2.54703869682390e-11,
        4.08563622440851e-12,
        -4.83350348928636e-11,
        -3.98153443845079e-13,
    ],
    [
        2.73094467727215e-12,
        5.08900664114903e-12,
        -7.66669089075134e-13,
        2.50015592643012e-12,
        4.29763262853853e-12,
    ],
    [
        6.53946487537890e-13,
        -2.24958413781008e-13,
        6.74638861781238e-15,
        3.28537647613903e-14,
        2.54199700290116e-13,
    ],
    [
        -1.09122051193505e-13,
        8.36362392931501e-14,
        -3.90750153912300e-14,
        -5.44915910741950e-14,
        2.43816947219217e-14,
    ],
    [
        -1.41882561550134e-14,
        1.00455397812713e-14,
        2.63347255121581e-15,
        1.53043256823601e-15,
        2.49081021428095e-15,
    ],
    [
        -1.17256193152654e-15,
        1.05648985031971e-16,
        1.31778372453016e-16,
        1.44815198666577e-16,
        -3.72532768618480e-16,
    ],
    [
        2.66203457773766e-16,
        -7.67224608659658e-17,
        3.51487351031864e-18,
        4.10287131339291e-17,
        -6.72171711728514e-17,
    ],
];

/// Unnormalized associated Legendre functions `P(n,m)(t)` for `n, m <= 12`, in the same Heiskanen &
/// Moritz (1967, eq. 1-62) closed form as [`gmf_legendre`] but carried to degree/order 12 as VMF3
/// requires. Matches Orekit's `LegendrePolynomials`.
fn vmf3_legendre(t: f64) -> [[f64; 13]; 13] {
    let t2 = t * t;
    let mut p = [[0.0_f64; 13]; 13];
    for n in 0..=12usize {
        for m in 0..=n {
            let r = (n - m) / 2;
            let mut sum = 0.0;
            for k in 0..=r {
                let sign = if k & 1 == 0 { 1.0 } else { -1.0 };
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "n is at most 12 by the loop bounds, so the exponent is at most 12"
                )]
                let term = sign * gmf_factorial(2 * n - 2 * k)
                    / (gmf_factorial(k) * gmf_factorial(n - k) * gmf_factorial(n - m - 2 * k))
                    * gmf_ipow(t, (n - m - 2 * k) as u32);
                sum += term;
            }
            p[n][m] = libm::pow(2.0, -(n as f64)) * libm::pow(1.0 - t2, 0.5 * m as f64) * sum;
        }
    }
    p
}

/// The VMF3 seasonal fit (Landskron & Böhm 2018, Eq. 6): a mean plus annual and semi-annual harmonics
/// of the day of year. Argument order mirrors Orekit's `computeSeasonalFit(doy, A0, A1, A2, B1, B2)`.
fn vmf3_seasonal_fit(doy: f64, a0: f64, a1: f64, a2: f64, b1: f64, b2: f64) -> f64 {
    let coef = (doy / 365.25) * 2.0 * PI;
    let (s1, c1) = (libm::sin(coef), libm::cos(coef));
    let (s2, c2) = (libm::sin(2.0 * coef), libm::cos(2.0 * coef));
    a0 + a1 * c1 + b1 * s1 + a2 * c2 + b2 * s2
}

/// The Vienna Mapping Function VMF3 tropospheric mapping factors `(hydrostatic, wet)` of
/// Landskron & Böhm (2018) — a spherical-harmonic (degree/order 12) refinement of VMF1 whose `b`/`c`
/// coefficients come from a Legendre-in-latitude, Fourier-in-longitude expansion with a seasonal fit.
/// The `ah`/`aw` a-coefficients are **caller-supplied** (numerical weather models). `latitude`/
/// `longitude` are geodetic radians, `height` is metres above the ellipsoid, `day_of_year` is counted
/// from January 0.0 UTC (1.0 at 1 January 0h, fraction allowed) as TU Wien's `vmf3.m` takes it from the
/// MJD, `elevation` radians. Tables from Orekit's `ViennaThree`; `derivations/gnss_mapping.mac` holds
/// the formulas to `vmf3.m`.
#[must_use]
pub fn vmf3_mapping<S: Scalar>(
    ah: f64,
    aw: f64,
    latitude: f64,
    longitude: f64,
    height: f64,
    day_of_year: f64,
    elevation: S,
) -> (S, S) {
    // VMF3 (unlike VMF1) applies no Niell height correction; Orekit's ViennaThree omits it. The
    // parameter is kept for API symmetry with `vmf1_mapping`.
    let _ = height;

    // Legendre Pnm(sin φ) to degree/order 12.
    let p = vmf3_legendre(libm::sin(latitude));

    // sin(mλ)/cos(mλ) for m = 0..=12 via the angle-sum recurrence (Orekit builds these with SinCos.sum).
    let mut sc_sin = [0.0_f64; 13];
    let mut sc_cos = [0.0_f64; 13];
    sc_cos[0] = 1.0;
    sc_sin[1] = libm::sin(longitude);
    sc_cos[1] = libm::cos(longitude);
    for m in 2..13 {
        sc_sin[m] = sc_sin[1] * sc_cos[m - 1] + sc_cos[1] * sc_sin[m - 1];
        sc_cos[m] = sc_cos[1] * sc_cos[m - 1] - sc_sin[1] * sc_sin[m - 1];
    }

    // Accumulate the five seasonal components (A0, A1, B1, A2, B2) of each coefficient (bh, bw, ch, cw)
    // over the spherical-harmonic expansion.
    let tables: [(&Vmf3Table, &Vmf3Table); 4] = [
        (&BH_A, &BH_B),
        (&BW_A, &BW_B),
        (&CH_A, &CH_B),
        (&CW_A, &CW_B),
    ];
    let mut season = [[0.0_f64; 5]; 4];
    let mut j = 0;
    for n in 0..=12usize {
        for m in 0..=n {
            let p_cos = p[n][m] * sc_cos[m];
            let p_sin = p[n][m] * sc_sin[m];
            for (acc, &(anm, bnm)) in season.iter_mut().zip(tables.iter()) {
                for s in 0..5 {
                    acc[s] += anm[j][s] * p_cos + bnm[j][s] * p_sin;
                }
            }
            j += 1;
        }
    }

    // Eq. 6 seasonal fit (note the A2/B1 argument order matching Orekit) → b/c coefficients.
    let bh = vmf3_seasonal_fit(
        day_of_year,
        season[0][0],
        season[0][1],
        season[0][3],
        season[0][2],
        season[0][4],
    );
    let bw = vmf3_seasonal_fit(
        day_of_year,
        season[1][0],
        season[1][1],
        season[1][3],
        season[1][2],
        season[1][4],
    );
    let ch = vmf3_seasonal_fit(
        day_of_year,
        season[2][0],
        season[2][1],
        season[2][3],
        season[2][2],
        season[2][4],
    );
    let cw = vmf3_seasonal_fit(
        day_of_year,
        season[3][0],
        season[3][1],
        season[3][3],
        season[3][2],
        season[3][4],
    );

    // Eq. 4 mapping via the shared continued fraction; no height correction.
    let hydrostatic = niell_fraction(ah, bh, ch, elevation);
    let wet = niell_fraction(aw, bw, cw, elevation);
    (hydrostatic, wet)
}

/// The single-layer (thin-shell) ionospheric mapping factor, mapping a zenith delay/TEC to the slant
/// path: `1/√(1 − (Rₑ cos ε / (Rₑ + h_ion))²)`. `elevation` (rad), `ionosphere_height` and `re` (m).
/// Unity at the zenith; grows toward the horizon. The geometric obliquity every GNSS ionosphere model
/// uses to relate vertical to slant.
#[must_use]
pub fn ionospheric_mapping_factor<S: Scalar>(elevation: S, ionosphere_height: f64, re: f64) -> S {
    let ratio = S::from_f64(re) * elevation.cos() / S::from_f64(re + ionosphere_height);
    S::from_f64(1.0) / (S::from_f64(1.0) - ratio * ratio).sqrt()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::excessive_precision)]

    use proptest::prelude::*;

    use super::*;

    proptest! {
        /// `wrap_day` lands in the day and stays there.
        ///
        /// This is the shape of #230, where JB2008's local-solar-time wrap was written as a
        /// subtraction that happened to land in range for the arguments the fixtures used and did
        /// not for the rest. A fixture cannot find that; a range spanning ±1e12 s finds it on the
        /// first run. Idempotence is the half a range check misses: a wrap that shifts a value
        /// already inside the day is in range and still wrong.
        ///
        /// Both assertions are exact — `==`, no tolerance — because both claims are exact.
        #[test]
        #[expect(clippy::float_cmp, reason = "idempotence is a bit-exact claim, not an approximate one")]
        fn the_day_wrap_lands_in_the_day_and_stays_there(x in -1e12_f64..1e12) {
            let r = wrap_day(x);
            prop_assert!((0.0..86_400.0).contains(&r), "wrap_day({x}) = {r} is outside [0, 86400)");
            prop_assert_eq!(wrap_day(r), r, "wrap_day is not idempotent at {}", x);
        }

        /// …and it is the *same* time of day, not merely some time of day.
        ///
        /// The obvious way to check that — compare `sin`/`cos` of the day fraction before and
        /// after — cannot be written honestly here. `f64::EPSILON * 1e12 s` is 0.2 ms, so at the
        /// top of the range the reference angle `τ·x/86400` is itself only good to ~1e-8 rad
        /// (measured worst 1.565e-8 over 200 000 draws). The tolerance would be describing the
        /// test's own arithmetic, not the function's, which is the failure mode where a number
        /// gets chosen until it passes.
        ///
        /// So the claim is made where it costs nothing. Whole seconds up to 8.64e10 are exactly
        /// representable, and on that sublattice the subtraction `x − 86400·⌊x/86400⌋` is exact —
        /// `86400·n` needs 34 significand bits and the difference cancels — so shifting the
        /// argument by any whole number of days must return the identical bit pattern. Checked
        /// exhaustively at construction time: over all 2.3e7 day boundaries in `|x| ≤ 1e12` and
        /// both neighbouring ulps of each, the result never left `[0, 86400)` and never differed
        /// from `fmod`.
        #[test]
        #[expect(clippy::float_cmp, reason = "the reduction is exact here, so equality is the claim")]
        fn the_day_wrap_is_invariant_under_whole_days(
            second in 0_i64..86_400,
            days in -1_000_000_i64..1_000_000,
        ) {
            #[expect(clippy::cast_precision_loss, reason = "|value| < 2^53, exact in f64")]
            let (s, shifted) = (second as f64, (second + 86_400 * days) as f64);
            prop_assert_eq!(
                wrap_day(shifted), s,
                "wrap_day lost {} whole days at second {}", days, second
            );
        }
    }

    // Representative broadcast coefficients (single leading terms are enough to exercise the model).
    const ALPHA: [f64; 4] = [1.0e-8, 0.0, 0.0, 0.0];
    const BETA: [f64; 4] = [9.0e4, 0.0, 0.0, 0.0];

    /// A GPS set at L1, its own reference: the scale is exactly 1, so this is the algorithm's value
    /// to the bit, which is what the IS-GPS-200 tests below hold.
    #[expect(
        clippy::expect_used,
        reason = "GPS at L1 is inside the domain by construction"
    )]
    fn gps_l1(
        alpha: [f64; 4],
        beta: [f64; 4],
        lat: f64,
        lon: f64,
        elevation: f64,
        azimuth: f64,
        sod: f64,
    ) -> f64 {
        klobuchar_iono_delay(
            GnssSystem::Gps,
            alpha,
            beta,
            lat,
            lon,
            elevation,
            azimuth,
            sod,
            L1_HZ,
        )
        .expect("GPS at L1")
    }

    #[test]
    fn klobuchar_night_zenith_is_the_five_nanosecond_floor() {
        // Midnight, zenith, on the equator: the local time falls in the night branch, so the delay is
        // the 5 ns floor × obliquity × c ≈ 1.5 m.
        let d = gps_l1(ALPHA, BETA, 0.0, 0.0, PI / 2.0, 0.0, 0.0);
        let f = 1.0 + 16.0 * (0.53 - 0.5f64).powi(3);
        let expect = f * 5.0e-9 * SPEED_OF_LIGHT;
        assert!((d - expect).abs() < 1e-6, "{d} vs {expect}");
        assert!((1.4..1.6).contains(&d), "night zenith delay {d}");
    }

    #[test]
    fn klobuchar_delay_is_positive_and_grows_toward_the_horizon() {
        // A daytime local time so the cosine term is active; lower elevation ⇒ larger obliquity ⇒
        // larger delay.
        let high = gps_l1(ALPHA, BETA, 0.5, 0.3, 80.0_f64.to_radians(), 1.0, 50_400.0);
        let low = gps_l1(ALPHA, BETA, 0.5, 0.3, 10.0_f64.to_radians(), 1.0, 50_400.0);
        assert!(high > 0.0 && low > 0.0);
        assert!(
            low > high,
            "low-elevation {low} should exceed high-elevation {high}"
        );
    }

    /// The obliquity factor, read straight off the night branch.
    ///
    /// `IS-GPS-200` fixes `F = 1 + 16(0.53 − E)³` with `E` the elevation in semicircles, and at
    /// night the delay is exactly `F · 5 ns · c` — no amplitude, no cosine, no local time. Sweeping
    /// the elevation therefore recovers `F` to the last bit, which pins the semicircle conversion,
    /// the 0.53, the 16, the cube, the 5 ns floor and the metres conversion at once.
    #[test]
    fn the_night_branch_is_the_five_nanosecond_floor_times_the_obliquity() {
        // Equator, prime meridian, azimuth 0: the sub-ionospheric longitude is 0, so the local time
        // is `gps_sod`. At `gps_sod = 0` the phase is 2π·(−50400)/72000 = −4.4, well past the 1.57
        // that selects the night branch, for every elevation.
        for deg in [5.0_f64, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0] {
            let got = gps_l1(ALPHA, BETA, 0.0, 0.0, deg.to_radians(), 0.0, 0.0);
            // The reference divides degrees by 180 where the code divides radians by pi, and it
            // cubes rather than calling `pow`. Both are the same real number and neither is the
            // same double, so the comparison is at the width of that difference, not exact.
            let e = deg / 180.0; // semicircles
            let want = (1.0 + 16.0 * (0.53 - e).powi(3)) * 5.0e-9 * SPEED_OF_LIGHT;
            spacelab_testkit::assert_within_ulps(
                got,
                want,
                4,
                &format!("night delay at {deg} deg"),
            );
        }
    }

    /// The day/night cutoff is `|x| < 1.57`, and the boundary itself belongs to the night.
    ///
    /// IS-GPS-200 puts the cosine expansion strictly inside `|x| < 1.57`, where the truncated
    /// series is still `0.0207` rather than zero — so the two branches differ by 41% of the floor
    /// exactly at the cutoff and the choice of `<` over `<=` is a real one. Only an input that
    /// lands on `1.57` as a double can tell them apart: at zero latitude, longitude and azimuth
    /// the sub-ionospheric longitude vanishes, the local time is the clock itself, and a period of
    /// 72036.51944537106 s makes `2π(68400 − 50400)/P` exactly 1.57.
    // Exact by construction: the night branch is `f · 5e-9 · c` with no dependence on the clock, so
    // the two calls evaluate the same expression on the same doubles.
    #[allow(clippy::float_cmp)]
    #[test]
    fn the_day_night_cutoff_puts_its_own_boundary_in_the_night() {
        const ALPHA_BIG: [f64; 4] = [1.0e-7, 0.0, 0.0, 0.0];
        const BETA_TIE: [f64; 4] = [72_036.519_445_371_06, 0.0, 0.0, 0.0];
        let el = 45.0_f64.to_radians();
        let at_cutoff = gps_l1(ALPHA_BIG, BETA_TIE, 0.0, 0.0, el, 0.0, 68_400.0);
        // The night value depends on the elevation alone, so any clock past the cutoff gives it.
        let night = gps_l1(ALPHA_BIG, BETA_TIE, 0.0, 0.0, el, 0.0, 86_000.0);
        assert_eq!(
            at_cutoff, night,
            "|x| = 1.57 exactly was treated as daytime"
        );
        // One second earlier is inside the cutoff, and the truncated cosine has not decayed there,
        // so the two branches really do disagree at the boundary.
        let inside = gps_l1(ALPHA_BIG, BETA_TIE, 0.0, 0.0, el, 0.0, 68_399.0);
        assert!(
            (inside / night - 1.0).abs() > 0.3,
            "the branches agree at the cutoff, so the test proves nothing: {inside} vs {night}"
        );
    }

    /// The whole sub-ionospheric geometry, inverted out of the amplitude.
    ///
    /// With `α = [0, a₁, 0, 0]` the amplitude is `a₁·φ_m` and nothing else, so a daytime delay
    /// divided by its (independently known) obliquity and cosine factors returns `φ_m` itself. That
    /// makes every step from the look angles to the geomagnetic latitude observable: the
    /// Earth-centred angle ψ, the ±0.416 sc latitude clamp, the `cos(φ_i)` longitude stretch, and
    /// the 0.064/1.617 geomagnetic offset. The fixtures the module had used latitude, longitude and
    /// azimuth all zero, which collapses ψ·sin(az), λ_i and the clamp to nothing at once.
    #[test]
    fn the_sub_ionospheric_geometry_is_recoverable_from_the_amplitude() {
        const A1: f64 = 1.0e-7;
        let alpha = [0.0, A1, 0.0, 0.0];
        let beta = [72_000.0, 0.0, 0.0, 0.0]; // constant period, so the phase is known

        for (lat_deg, lon_deg, el_deg, az_deg) in [
            (48.0_f64, 11.0_f64, 25.0_f64, 130.0_f64),
            (-33.9, 151.2, 65.0, 300.0),
            (78.0, -20.0, 8.0, 45.0), // clamps the sub-ionospheric latitude
            (-78.0, 200.0, 8.0, 225.0), // clamps it the other way
            (0.0, -179.0, 40.0, 90.0), // pushes λ_i past the anti-meridian
        ] {
            let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
            let (el, az) = (el_deg.to_radians(), az_deg.to_radians());

            // The spec's chain, in semicircles, written from IS-GPS-200 §20.3.3.5.2.5.
            let e = el_deg / 180.0;
            let psi = 0.0137 / (e + 0.11) - 0.022;
            let phi_i = (lat_deg / 180.0 + psi * az.cos()).clamp(-0.416, 0.416);
            let lam_i = lon_deg / 180.0 + psi * az.sin() / (phi_i * PI).cos();
            let phi_m = phi_i + 0.064 * ((lam_i - 1.617) * PI).cos();
            let f = 1.0 + 16.0 * (0.53 - e).powi(3);

            // Pick the clock so local time lands mid-afternoon: at gps_sod = 0 the western cases
            // fall in the night branch, where the amplitude cancels out and the test proves nothing.
            let shift = 43_200.0 * lam_i;
            let wrap = |x: f64| x - 86_400.0 * (x / 86_400.0).floor();
            let sod = wrap(56_400.0 - shift);
            let t = wrap(shift + sod);
            let x = TAU * (t - 50_400.0) / 72_000.0;
            assert!(x.abs() < 1.57, "case needs the daytime branch, x = {x}");
            let cosine = 1.0 - x * x / 2.0 + x * x * x * x / 24.0;

            let got = gps_l1(alpha, beta, lat, lon, el, az, sod);
            let want = f * (5.0e-9 + (A1 * phi_m).max(0.0) * cosine) * SPEED_OF_LIGHT;
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-13,
                "lat {lat_deg} lon {lon_deg} el {el_deg} az {az_deg}: \
                 {got:.15e} vs {want:.15e} (phi_m {phi_m:.6}, rel {rel:.2e})"
            );
        }
    }

    /// The broadcast amplitude and period are the cubics the message carries.
    ///
    /// `A = Σ αₙ φ_mⁿ` and `P = Σ βₙ φ_mⁿ` are evaluated by Horner, and the fixture that used only
    /// α₀/β₀ could not see a single one of the nested multiplications. Sampling four geomagnetic
    /// latitudes and solving the 4×4 Vandermonde returns the broadcast coefficients themselves.
    #[test]
    fn the_amplitude_and_period_are_the_broadcast_cubics_in_the_geomagnetic_latitude() {
        let alpha = [2.0e-8, 6.0e-8, -4.0e-8, 9.0e-8];
        let beta = [90_000.0, 30_000.0, -20_000.0, 40_000.0];

        // Latitude is the only free variable; azimuth 0 keeps λ_i at 0, so the local time is
        // `gps_sod` and the geomagnetic latitude is an affine function of the geodetic one.
        let el_deg = 30.0_f64;
        let e = el_deg / 180.0;
        let psi = 0.0137 / (e + 0.11) - 0.022;
        let f = 1.0 + 16.0 * (0.53 - e).powi(3);
        let offset = 0.064 * ((0.0 - 1.617) * PI).cos();

        let sample = |lat_deg: f64, sod: f64| {
            let phi_m = (lat_deg / 180.0 + psi).clamp(-0.416, 0.416) + offset;
            let d = gps_l1(
                alpha,
                beta,
                lat_deg.to_radians(),
                0.0,
                el_deg.to_radians(),
                0.0,
                sod,
            );
            (phi_m, d / (f * SPEED_OF_LIGHT) - 5.0e-9)
        };

        // At the 14:00 peak the cosine factor is exactly 1, so the residual *is* the amplitude,
        // whatever the period happens to be.
        for lat_deg in [-40.0_f64, -10.0, 20.0, 50.0] {
            let (phi_m, amp) = sample(lat_deg, 50_400.0);
            let want =
                alpha[0] + phi_m * (alpha[1] + phi_m * (alpha[2] + phi_m * alpha[3])).max(0.0);
            let want = want.max(0.0);
            assert!(
                (amp - want).abs() <= 1e-13 * want.abs().max(1e-9),
                "lat {lat_deg}: amplitude {amp:.15e} vs {want:.15e}"
            );
        }

        // Then hold the latitude and move the clock: the residual over the amplitude is the
        // four-term cosine of `2π(t − 50400)/P`, which determines `P`.
        for lat_deg in [-40.0_f64, 20.0] {
            let (phi_m, amp) = sample(lat_deg, 50_400.0);
            let per =
                (beta[0] + phi_m * (beta[1] + phi_m * (beta[2] + phi_m * beta[3]))).max(72_000.0);
            for sod in [40_000.0_f64, 46_000.0, 55_000.0, 61_000.0] {
                let (_, got) = sample(lat_deg, sod);
                let x = TAU * (sod - 50_400.0) / per;
                assert!(x.abs() < 1.57, "case needs the daytime branch, x = {x}");
                let want = amp * (1.0 - x * x / 2.0 + x * x * x * x / 24.0);
                assert!(
                    (got - want).abs() <= 1e-12 * want.abs(),
                    "lat {lat_deg} sod {sod}: {got:.15e} vs {want:.15e} (period {per})"
                );
            }
        }
    }

    /// Local time is the sub-ionospheric longitude plus GPS time of day, wrapped into one day.
    ///
    /// `wrap_day` exists for the two ways `43200·λ_i + t_GPS` leaves `[0, 86400)`: λ_i is up to a
    /// semicircle either side, so the sum runs over `[−43200, 129600)`. Both ends are reached here,
    /// and the delay at a wrapped time must equal the delay at the unwrapped one.
    #[test]
    fn the_local_time_wraps_the_day_around_the_sub_ionospheric_longitude() {
        let alpha = [3.0e-8, 0.0, 0.0, 0.0];
        let beta = [72_000.0, 0.0, 0.0, 0.0];
        let (el, az) = (60.0_f64.to_radians(), 0.0);

        for (lon_deg, sod) in [
            (-170.0_f64, 1_000.0_f64),
            (170.0, 85_000.0),
            (0.0, 50_400.0),
        ] {
            let d = gps_l1(alpha, beta, 0.0, lon_deg.to_radians(), el, az, sod);
            let raw = 43_200.0 * (lon_deg / 180.0) + sod;
            let t = raw - 86_400.0 * (raw / 86_400.0).floor();
            assert!(
                (0.0..86_400.0).contains(&t),
                "the fixture must exercise a wrap: raw {raw}"
            );
            let e = 60.0_f64 / 180.0;
            let f = 1.0 + 16.0 * (0.53 - e).powi(3);
            let x = TAU * (t - 50_400.0) / 72_000.0;
            let inner = if x.abs() < 1.57 {
                5.0e-9 + 3.0e-8 * (1.0 - x * x / 2.0 + x * x * x * x / 24.0)
            } else {
                5.0e-9
            };
            let want = f * inner * SPEED_OF_LIGHT;
            assert!(
                (d - want).abs() <= 1e-12 * want,
                "lon {lon_deg} sod {sod}: {d:.15e} vs {want:.15e} (t {t})"
            );
        }
    }

    /// The fixture's NavIC set (`I02 LNAV`, 2026-07-19) as the integers ISRO-IRNSS-ICD-SPS-1.1
    /// Table 17 scales: α by 2⁻³⁰, 2⁻²⁷, 2⁻²⁴, 2⁻²⁴ and β by 2¹¹, 2¹⁴, 2¹⁶, 2¹⁶, so each is exact.
    fn navic_set() -> ([f64; 4], [f64; 4]) {
        let p = |k: f64, e: i32| k * 2.0_f64.powi(e);
        (
            [p(45.0, -30), p(35.0, -27), p(-52.0, -24), p(16.0, -24)],
            [p(82.0, 11), p(22.0, 14), p(-127.0, 16), p(127.0, 16)],
        )
    }

    /// A NavIC set is an L5 delay, against values computed exactly (G3).
    ///
    /// `derivations/klobuchar_reference.mac` evaluates ISRO-IRNSS-ICD-SPS-1.1 Appendix H on
    /// `navic_set` at 50 digits, and `klobuchar_reference.gp` again at 60: three geometries over
    /// India with dyadic inputs, so the doubles here are its inputs exactly -- an afternoon, a night
    /// past the day wrap, and a high latitude where the sub-ionospheric latitude clamps and the
    /// amplitude and the period sit at their floors. The delay at L5 is the document's; the delay at
    /// L1 is γ₅₁ = 13225/23716 of it. Measured: within 1 ulp of the goldens at both carriers;
    /// asserted at 2. Asked for the L5 delay, the GPS reading of the same eight numbers at L1 is
    /// the same double: one algorithm, two references (difference 0).
    #[test]
    fn the_navic_set_is_an_l5_delay_at_the_goldens() {
        let (alpha, beta) = navic_set();
        // (lat, lon, elevation, azimuth) rad, NavIC time of day s; then the L5 and L1 goldens, m.
        let cases = [
            (
                "day",
                29.0 / 128.0,
                173.0 / 128.0,
                0.75,
                2.5,
                31_000.0,
                20.020698501816227779266241,
                11.164350551801299223342724,
            ),
            (
                "night",
                29.0 / 128.0,
                173.0 / 128.0,
                0.75,
                2.5,
                70_000.0,
                2.0915970986383946187995605,
                1.1663590668532960378488863,
            ),
            (
                "clamped",
                1.25,
                0.5,
                0.125,
                0.25,
                50_000.0,
                4.3242361354253647655566185,
                2.4113688181396714886357851,
            ),
        ];
        for (what, lat, lon, el, az, sod, want_l5, want_l1) in cases {
            let at = |system, f| {
                klobuchar_iono_delay(system, alpha, beta, lat, lon, el, az, sod, f)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let (l5, l1) = (at(GnssSystem::Navic, L5_HZ), at(GnssSystem::Navic, L1_HZ));
            spacelab_testkit::assert_within_ulps(l5, want_l5, 2, &format!("{what} at L5"));
            spacelab_testkit::assert_within_ulps(l1, want_l1, 2, &format!("{what} at L1"));
            assert_eq!(
                l5,
                at(GnssSystem::Gps, L1_HZ),
                "{what}: Appendix H is not IS-GPS-200's"
            );
        }
    }

    /// The scale is the first-order dispersion law: a delay at `f` is the reference delay times
    /// `(f_ref/f)²` (G1; `derivations/klobuchar_reference.mac` derives it from `40.3·N/f²`).
    ///
    /// Over a grid of geometries and both day and night: a NavIC set at L1 is γ₅₁ = 13225/23716 of
    /// its L5 delay; at S it is the ICD's own S-band factor, `(f_L5/f_S)²`, of it; a GPS set at L5 is
    /// 1/γ₅₁ of its L1 delay; and each set at its own reference is the algorithm's value, unscaled.
    #[test]
    fn a_delay_moves_between_carriers_by_the_squared_frequency_ratio() {
        use crate::combinations::NAVIC_S_HZ;
        const GAMMA_51: f64 = 13_225.0 / 23_716.0;
        const S_FACTOR: f64 = 330_625.0 / 1_483_524.0;
        let (alpha, beta) = navic_set();
        for lat_deg in [-30.0_f64, 0.0, 13.0, 45.0, 70.0] {
            for el_deg in [5.0_f64, 30.0, 60.0, 90.0] {
                for sod in [0.0_f64, 21_600.0, 50_400.0, 72_000.0] {
                    let geometry = (lat_deg.to_radians(), 1.35, el_deg.to_radians(), 2.0, sod);
                    let at = |system, f| {
                        let (lat, lon, el, az, t) = geometry;
                        klobuchar_iono_delay(system, alpha, beta, lat, lon, el, az, t, f)
                            .unwrap_or_else(|e| panic!("{geometry:?}: {e}"))
                    };
                    let what = format!("lat {lat_deg} el {el_deg} sod {sod}");
                    let navic_l5 = at(GnssSystem::Navic, L5_HZ);
                    let gps_l1 = at(GnssSystem::Gps, L1_HZ);
                    assert_eq!(
                        navic_l5,
                        klobuchar_at_reference(
                            alpha, beta, geometry.0, geometry.1, geometry.2, geometry.3, geometry.4
                        ),
                        "{what}"
                    );
                    assert_eq!(gps_l1, navic_l5, "{what}");
                    spacelab_testkit::assert_within_ulps(
                        at(GnssSystem::Navic, L1_HZ),
                        GAMMA_51 * navic_l5,
                        4,
                        &format!("{what}: NavIC at L1"),
                    );
                    spacelab_testkit::assert_within_ulps(
                        at(GnssSystem::Navic, NAVIC_S_HZ),
                        S_FACTOR * navic_l5,
                        4,
                        &format!("{what}: NavIC at S"),
                    );
                    spacelab_testkit::assert_within_ulps(
                        at(GnssSystem::Gps, L5_HZ),
                        gps_l1 / GAMMA_51,
                        4,
                        &format!("{what}: GPS at L5"),
                    );
                    assert_eq!(
                        at(GnssSystem::Qzss, L1_HZ),
                        gps_l1,
                        "{what}: QZSS is referred to L1"
                    );
                }
            }
        }
    }

    /// Rule 23: a constellation with no set this algorithm takes, or a frequency that is not
    /// finite and positive, is a typed refusal, never a number (S2).
    #[test]
    fn a_constellation_without_a_klobuchar_set_or_a_bad_frequency_is_refused() {
        let call =
            |system, f| klobuchar_iono_delay(system, ALPHA, BETA, 0.2, 1.3, 0.8, 1.0, 40_000.0, f);
        assert_eq!(klobuchar_reference_frequency(GnssSystem::Gps), Ok(L1_HZ));
        assert_eq!(klobuchar_reference_frequency(GnssSystem::Qzss), Ok(L1_HZ));
        assert_eq!(klobuchar_reference_frequency(GnssSystem::Navic), Ok(L5_HZ));
        for system in [GnssSystem::Galileo, GnssSystem::Beidou] {
            assert_eq!(
                klobuchar_reference_frequency(system),
                Err(KlobucharError::NoKlobuchar(system))
            );
            assert_eq!(
                call(system, L1_HZ),
                Err(KlobucharError::NoKlobuchar(system))
            );
        }
        for f in [
            0.0,
            -0.0,
            -L1_HZ,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(
                call(GnssSystem::Navic, f),
                Err(KlobucharError::NonPositiveFrequency),
                "frequency {f}"
            );
        }
        // The smallest positive double is a frequency: the refusal is the domain, not a range.
        assert!(call(GnssSystem::Gps, f64::MIN_POSITIVE).is_ok());
        let messages = [
            KlobucharError::NoKlobuchar(GnssSystem::Galileo).to_string(),
            KlobucharError::NoKlobuchar(GnssSystem::Beidou).to_string(),
            KlobucharError::NonPositiveFrequency.to_string(),
        ];
        assert!(messages[0].contains("Galileo") && messages[1].contains("Beidou"));
        assert!(messages[2].contains("finite and positive"));
    }

    #[test]
    fn saastamoinen_hydrostatic_is_about_two_point_three_metres_at_sea_level() {
        let zhd = saastamoinen_zenith_hydrostatic(1013.25, 45.0_f64.to_radians(), 0.0);
        assert!((2.28..2.32).contains(&zhd), "ZHD {zhd}");
    }

    #[test]
    fn saastamoinen_wet_is_a_small_positive_delay() {
        let zwd = saastamoinen_zenith_wet(288.0, 10.0);
        assert!((0.05..0.20).contains(&zwd), "ZWD {zwd}");
    }

    /// The zenith hydrostatic delay returns the three constants of Davis et al. (1985) Eq. A11.
    ///
    /// The range check above stands at 1013.25 hPa, 45° and sea level — the one point that
    /// annihilates both correction terms at once, since `cos 2φ` is zero there and the height is
    /// zero, so the denominator collapses to 1 and no mutation of it is visible. Sampling at the
    /// two latitudes where `cos 2φ` is exactly ±1 and once well off the ellipsoid instead inverts
    /// the model: `1/δ` is affine in the denominator, so three samples separate the three
    /// published constants and pin each of them.
    #[test]
    fn the_hydrostatic_delay_returns_the_three_published_constants() {
        const P: f64 = 900.0;
        const H: f64 = 2_500.0;
        let equator = saastamoinen_zenith_hydrostatic(P, 0.0, 0.0); // denominator 1 − a
        let pole = saastamoinen_zenith_hydrostatic(P, PI / 2.0, 0.0); // denominator 1 + a
        let raised = saastamoinen_zenith_hydrostatic(P, 0.0, H); // denominator 1 − a − b·H

        let a = (1.0 / pole - 1.0 / equator) / (1.0 / pole + 1.0 / equator);
        let k = 2.0 / (P * (1.0 / equator + 1.0 / pole));
        let b = (1.0 / equator - 1.0 / raised) * k * P / H;

        // The differences cancel about eight bits, so the recovery is good to ~1e-13 relative.
        for (got, want, what) in [
            (k, 0.002_276_8, "pressure scale factor"),
            (a, 0.002_66, "latitude coefficient"),
            (b, 0.000_000_28, "height coefficient"),
        ] {
            assert!(
                (got / want - 1.0).abs() < 1e-11,
                "{what}: recovered {got:.17e}, published {want:.17e}"
            );
        }
    }

    /// The zenith wet delay returns the two constants of its published form.
    ///
    /// `δ = k (1255/T + c) e` is affine in `1/T`, so two temperatures at one vapour pressure give
    /// the slope `k·1255·e` and the intercept `k·c·e`. Their ratio is `1255/c = 25100`, which no
    /// scaling of the delay can fake and which changes sign if the two terms are subtracted rather
    /// than added — the range check above admits both.
    #[test]
    fn the_wet_delay_returns_its_two_published_constants() {
        const E_HPA: f64 = 12.0;
        let (t1, t2) = (250.0_f64, 310.0_f64);
        let (d1, d2) = (
            saastamoinen_zenith_wet(t1, E_HPA),
            saastamoinen_zenith_wet(t2, E_HPA),
        );
        let slope = (d1 - d2) / (1.0 / t1 - 1.0 / t2);
        let intercept = d1 - slope / t1;

        assert!(
            (slope / intercept / 25_100.0 - 1.0).abs() < 1e-11,
            "1255/0.05 recovered as {:.17e}",
            slope / intercept
        );
        let k = slope / (1255.0 * E_HPA);
        assert!(
            (k / 0.002_277 - 1.0).abs() < 1e-11,
            "the scale factor recovered as {k:.17e}"
        );
    }

    #[test]
    fn obliquity_mapping_is_one_at_zenith_and_grows_at_low_elevation() {
        assert!((obliquity_mapping(PI / 2.0) - 1.0).abs() < 1e-12);
        assert!(obliquity_mapping(10.0_f64.to_radians()) > 5.0);
    }

    /// `derivations/gnss_mapping.mac` (6) at 40 digits, `(hydrostatic, wet)` pairs: Niell at 48° N,
    /// 68 m, day 1, 5° elevation; GMF and VMF1 at the IERS routines' test cases and their southern
    /// mirrors; VMF3 at 37.5° N 277.5° E, 2018-11-25 12h (day 329.5), at 38°, 5° and 85°.
    const NIELL_MAXIMA: [f64; 2] = [1.015_645_975_476_051_841_1e1, 1.074_751_386_753_790_008_2e1];
    const GMF_MAXIMA: [f64; 4] = [
        3.425_245_519_339_136_858_4e0,
        3.449_589_116_182_418_39e0,
        3.426_611_275_391_242_902_8e0,
        3.450_709_541_784_632_399_1e0,
    ];
    const VMF1_MAXIMA: [f64; 4] = [
        3.425_088_087_972_571_545_8e0,
        3.448_299_714_692_571_926_5e0,
        3.425_081_317_979_232_311_9e0,
        3.448_299_714_692_571_926_5e0,
    ];
    const VMF3_MAXIMA: [f64; 6] = [
        1.621_023_722_917_122_971_8e0,
        1.623_023_296_301_598_602_1e0,
        1.013_279_091_361_455_063_9e1,
        1.087_915_360_644_627_225_8e1,
        1.003_810_410_985_008_976_7e0,
        1.003_816_229_746_941_519_9e0,
    ];
    /// The IERS routines' test case (`GMF.F`, `VMF1_HT.F`): NRAO Green Bank, MJD 55055. Their day count
    /// `MJD − 44239 + 1 − 28` is this crate's `day_of_year − 28` less 29 turns of 365.25 days when
    /// `day_of_year` is 224.75: the 365.25-day cycle runs 0.75 day ahead of the 2009 calendar.
    const IERS_LATITUDE: f64 = 0.6708665767;
    const IERS_LONGITUDE: f64 = -1.393397187;
    const IERS_ZENITH_DISTANCE: f64 = 1.278564131;
    const IERS_DAY_OF_YEAR: f64 = 224.75;

    fn relative(got: f64, want: f64) -> f64 {
        (got - want).abs() / want.abs()
    }

    /// One `comparison | ...` row of `tools/compare.py`: the relative distances to the reference
    /// values of Orekit's own unit tests, whose Orekit version the fixtures do not record.
    fn comparison_row(quantity: &str, distances: &[f64]) {
        let max = distances
            .iter()
            .copied()
            .fold(0.0, spacelab_testkit::nan_max);
        let rms = libm::sqrt(distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64);
        std::println!(
            "comparison | Orekit | not recorded | {quantity} | relative | {} | {max:.3e} | {rms:.3e}",
            distances.len()
        );
    }

    /// The distance to Orekit's `NiellMappingFunctionModelTest` reference (48° N, 68 m, day 1, 5°),
    /// printed to three decimals. [`niell_is_its_definition_at_the_reference_point`] decides.
    #[test]
    #[ignore = "comparator: the distance to Orekit, not a verdict"]
    fn niell_distance_to_orekit() {
        let (hydro, wet) = niell_mapping(48.0_f64.to_radians(), 68.0, 1.0, 5.0_f64.to_radians());
        comparison_row(
            "Niell mapping, 48 deg N, 5 deg elevation, (hydrostatic, wet)",
            &[relative(hydro, 10.156), relative(wet, 10.748)],
        );
    }

    /// Niell (1996) at its reference point: the tables interpolated in latitude, the hydrostatic
    /// season, the height correction and the continued fraction, at 40 digits by
    /// `derivations/gnss_mapping.mac` (6). (G3)
    #[test]
    fn niell_is_its_definition_at_the_reference_point() {
        let (hydro, wet) = niell_mapping(48.0_f64.to_radians(), 68.0, 1.0, 5.0_f64.to_radians());
        let worst = relative(hydro, NIELL_MAXIMA[0]).max(relative(wet, NIELL_MAXIMA[1]));
        println!("Niell against 40 digits: {worst:.3e}");
        // Measured 0: both factors round to the nearest double. Two ulps.
        assert!(
            worst < 5e-16,
            "Niell ({hydro}, {wet}) against {NIELL_MAXIMA:?}: {worst:.3e}"
        );
    }

    /// The southern hemisphere is the northern one, 183 days later.
    ///
    /// `t0` is 28 in the north and `28 + 183` in the south, and the latitude enters the
    /// coefficient tables only through its absolute value, so a southern site on day `d` must land
    /// on exactly the same doubles as its northern mirror on day `d − 183`. The single 48° N
    /// reference point cannot reach the southern branch at all, nor see the 183 that defines it.
    #[test]
    fn the_southern_niell_season_is_the_northern_one_shifted_by_183_days() {
        for lat_deg in [8.0_f64, 33.0, 62.0, 81.0] {
            let lat = lat_deg.to_radians();
            for doy in [1.0_f64, 97.5, 200.0, 364.0] {
                for el_deg in [5.0_f64, 25.0, 70.0] {
                    let el = el_deg.to_radians();
                    assert_eq!(
                        niell_mapping(-lat, 300.0, doy, el),
                        niell_mapping(lat, 300.0, doy - 183.0, el),
                        "lat {lat_deg}, day {doy}, elevation {el_deg}"
                    );
                }
            }
        }
    }

    /// Every Niell coefficient is affine in `cos 2π(d − t0)/365.25`.
    ///
    /// `a, b, c` are each `avg − amp·cos`, so the quarter-phase day, where the cosine passes
    /// through zero, carries the annual mean and must sit midway between the two solstitial
    /// values up to the curvature of the continued fraction — measured at `1.1e-5` relative.
    /// Dividing by the cosine instead of multiplying leaves both solstices untouched, since
    /// `amp·(±1) = amp/(±1)`, but sends the quarter-phase day to `avg ∓ amp/1e-17`: the two such
    /// mutants move the mapping factor by 13% and 2.6%, and nothing else here sees them.
    #[test]
    fn the_niell_season_is_affine_in_the_cosine_of_the_day() {
        let el = 5.0_f64.to_radians();
        for lat_deg in [-71.0_f64, -22.0, 39.0, 66.0] {
            let lat = lat_deg.to_radians();
            let t0 = if lat_deg < 0.0 { 28.0 + 183.0 } else { 28.0 };
            let m = |doy: f64| niell_mapping(lat, 0.0, doy, el);
            let (winter, summer, mean) = (m(t0), m(t0 + 365.25 / 2.0), m(t0 + 365.25 / 4.0));
            for (mid, lo, hi, what) in [
                (mean.0, winter.0, summer.0, "hydrostatic"),
                (mean.1, winter.1, summer.1, "wet"),
            ] {
                let midpoint = f64::midpoint(lo, hi);
                assert!(
                    (mid / midpoint - 1.0).abs() < 1e-4,
                    "{what} at {lat_deg}°: quarter phase {mid} against the solstitial mean \
                     {midpoint} ({lo}, {hi})"
                );
            }
        }
    }

    /// At a table-node latitude and zero height the hydrostatic factor is the bare continued
    /// fraction of `(ah, bh, ch)`, so the single seasonal factor that produced all three can be
    /// bisected back out of the public mapping and compared with the day it was asked for. That
    /// pins the *sign* of the season, which no magnitude check above can: flipping the `ch` season
    /// alone moves the 75° factor by 4.4e-4 relative, inside the 2e-3 the quoted 10.156 allows,
    /// but moves the recovered phase from 1.000000000000 to 0.867.
    ///
    /// The subtraction is independently the right direction. A ray-trace of an exponential
    /// atmosphere -- `m = ∫exp(−z(s)/H) ds / H` with `z(s)` the spherical slant geometry and no
    /// bending -- gives 10.269 at `H` = 7 km against 10.081 at 8.5 km for 5° elevation, so the
    /// factor is largest when the atmosphere is most compressed. Day 28 is northern midwinter and
    /// is where `cos` is +1, and `m` rises with the recovered phase, so that is where this puts it.
    #[test]
    fn the_niell_hydrostatic_season_is_subtracted_at_the_table_nodes() {
        let el = 5.0_f64.to_radians();
        // Node 0 (15°) has zero amplitude in all three coefficients: no season to recover.
        for (node, lat_deg) in [(1_usize, 30.0_f64), (2, 45.0), (3, 60.0), (4, 75.0)] {
            for hemisphere in [1.0_f64, -1.0] {
                let lat = (hemisphere * lat_deg).to_radians();
                let t0 = if hemisphere < 0.0 { 28.0 + 183.0 } else { 28.0 };
                for doy in [28.0_f64, 120.0, 210.0, 300.0] {
                    let want = niell_mapping(lat, 0.0, doy, el).0;
                    // Every coefficient falls as the phase rises and the fraction falls with each
                    // of them, so `m` is monotone increasing in it -- checked over [−4, 4].
                    let (mut lo, mut hi) = (-4.0_f64, 4.0);
                    for _ in 0..100 {
                        let k = f64::midpoint(lo, hi);
                        let m = niell_fraction(
                            NIELL_AH_AVG[node] - NIELL_AH_AMP[node] * k,
                            NIELL_BH_AVG[node] - NIELL_BH_AMP[node] * k,
                            NIELL_CH_AVG[node] - NIELL_CH_AMP[node] * k,
                            el,
                        );
                        if m < want { lo = k } else { hi = k }
                    }
                    let phase = f64::midpoint(lo, hi);
                    let expect = libm::cos(2.0 * PI * (doy - t0) / 365.25);
                    assert!(
                        (phase - expect).abs() < 1e-9,
                        "{lat_deg}° day {doy}: recovered phase {phase} against cos {expect}"
                    );
                }
            }
        }
    }

    #[test]
    fn niell_is_near_unity_at_the_zenith() {
        // At the zenith the continued fraction is 1 and the height correction vanishes (1/sin − 1 → 0).
        let (hydro, wet) = niell_mapping(45.0_f64.to_radians(), 0.0, 100.0, PI / 2.0);
        assert!(
            (hydro - 1.0).abs() < 1e-6 && (wet - 1.0).abs() < 1e-6,
            "{hydro} {wet}"
        );
    }

    #[test]
    fn ionospheric_mapping_is_one_at_zenith_and_grows_toward_the_horizon() {
        let (re, h) = (6_378_137.0, 350_000.0); // 350 km single-layer height
        assert!((ionospheric_mapping_factor(PI / 2.0, h, re) - 1.0).abs() < 1e-12);
        let low = ionospheric_mapping_factor(10.0_f64.to_radians(), h, re);
        let high = ionospheric_mapping_factor(60.0_f64.to_radians(), h, re);
        assert!(low > high && high > 1.0, "low {low} high {high}");
        assert!((2.0..4.0).contains(&low), "10° factor {low}"); // ~3 at low elevation
    }

    /// The distance to Orekit's `GlobalMappingFunctionModelTest` (Green Bank, 2009-08-12 12h UTC, day
    /// 224.5 here), whose expectations are `GMF.F`'s test output rounded to six decimals.
    /// [`gmf_is_the_iers_routine_at_its_test_case`] decides.
    #[test]
    #[ignore = "comparator: the distance to Orekit, not a verdict"]
    fn gmf_distance_to_orekit() {
        let elevation = 0.5 * PI - IERS_ZENITH_DISTANCE;
        let (hydro, wet) = gmf_mapping(IERS_LATITUDE, IERS_LONGITUDE, 844.715, 224.5, elevation);
        comparison_row(
            "GMF mapping, Green Bank, 2009-08-12 12h, (hydrostatic, wet)",
            &[relative(hydro, 3.425246), relative(wet, 3.449589)],
        );
    }

    /// GMF is the IERS Conventions routine `GMF.F` at its own test case, and at the same site mirrored
    /// south of the equator, where the routine keeps the `a` season and shifts `c`'s by π:
    /// `derivations/gnss_mapping.mac` (2) and (4) at 40 digits; (2) also holds the 40-digit value to
    /// the routine's printed output. (G3)
    #[test]
    fn gmf_is_the_iers_routine_at_its_test_case() {
        let elevation = 0.5 * PI - IERS_ZENITH_DISTANCE;
        let mut worst = 0.0_f64;
        for (latitude, want) in [
            (IERS_LATITUDE, &GMF_MAXIMA[0..2]),
            (-IERS_LATITUDE, &GMF_MAXIMA[2..4]),
        ] {
            let (hydro, wet) = gmf_mapping(
                latitude,
                IERS_LONGITUDE,
                844.715,
                IERS_DAY_OF_YEAR,
                elevation,
            );
            worst = worst
                .max(relative(hydro, want[0]))
                .max(relative(wet, want[1]));
        }
        println!("GMF against GMF.F at 40 digits: {worst:.3e}");
        // Measured 5.2e-16.
        assert!(worst < 2e-15, "GMF against GMF.F: {worst:.3e}");
    }

    /// GMF and VMF1 are continuous across the equator, from either side.
    ///
    /// The routines' only hemisphere switch is `c`'s: `ψ = π` and the southern `c10h`, `c11h`, all
    /// inside the term multiplied by `1 − cos φ`, which is exactly zero at the equator. The `a`
    /// season does not switch, and the spherical-harmonic `a` coefficients are continuous in
    /// `sin φ`. The neighbours are the smallest doubles either side, so a disagreement can only be
    /// a seasonal phase that changes with the hemisphere, as the former `t0 = 28 + 183` did for
    /// half a year.
    #[test]
    fn the_gmf_and_vmf1_seasons_are_continuous_across_the_equator() {
        let el = 12.0_f64.to_radians();
        let same = |a: (f64, f64), b: (f64, f64)| {
            (a.0 / b.0 - 1.0).abs() < 1e-14 && (a.1 / b.1 - 1.0).abs() < 1e-14
        };
        for doy in [1.0_f64, 88.0, 205.0, 331.0] {
            for side in [f64::MIN_POSITIVE, -f64::MIN_POSITIVE] {
                let (equator, neighbour) = (
                    gmf_mapping(0.0, 0.3, 400.0, doy, el),
                    gmf_mapping(side, 0.3, 400.0, doy, el),
                );
                assert!(
                    same(equator, neighbour),
                    "GMF day {doy}: the equator {equator:?} against {side:e}'s {neighbour:?}"
                );
                let (equator, neighbour) = (
                    vmf1_mapping(0.001_276_83, 0.000_609_55, 0.0, 400.0, doy, el),
                    vmf1_mapping(0.001_276_83, 0.000_609_55, side, 400.0, doy, el),
                );
                assert!(
                    same(equator, neighbour),
                    "VMF1 day {doy}: the equator {equator:?} against {side:e}'s {neighbour:?}"
                );
            }
        }
    }

    /// GMF and VMF1 are affine in the cosine of the seasonal phase, on both hemispheres. (G3)
    ///
    /// GMF's `a` coefficients are `mean + ampl·cos u` and both models' hydrostatic `c` is
    /// `c0h + [(cos(u + ψ) + 1)·c11h/2 + c10h]·(1 − cos φ)` with `cos(u + ψ) = ±cos u`, so every
    /// coefficient is affine in the same `cos u`, `u = 2π(d − 28)/365.25`, on both hemispheres. The
    /// quarter-phase day, where that cosine vanishes, must therefore sit midway between the two
    /// extremes up to the curvature of the continued fraction.
    #[test]
    fn the_gmf_and_vmf1_seasons_are_affine_in_the_cosine_of_the_day() {
        let el = 7.0_f64.to_radians();
        let midway = |(mid, lo, hi): (f64, f64, f64), what: &str, at: f64| {
            let midpoint = f64::midpoint(lo, hi);
            // The floor is the continued fraction's own curvature, measured at 1.24e-5 over these
            // cases; a mutant that quadruples the seasonal swing of `c` quadruples it squared.
            assert!(
                (mid / midpoint - 1.0).abs() < 3e-5,
                "{what} at {at} deg: quarter phase {mid} against the extremal mean {midpoint} \
                 ({lo}, {hi})"
            );
        };
        let (t0, year) = (28.0, 365.25);
        for lat_deg in [-64.0_f64, -19.0, 24.0, 57.0] {
            let lat = lat_deg.to_radians();

            let g = |doy: f64| gmf_mapping(lat, 0.7, 600.0, doy, el);
            let (peak, trough, mean) = (g(t0), g(t0 + year / 2.0), g(t0 + year / 4.0));
            midway((mean.0, peak.0, trough.0), "GMF hydrostatic", lat_deg);
            midway((mean.1, peak.1, trough.1), "GMF wet", lat_deg);

            // VMF1's `a` coefficients are caller-supplied, so only the hydrostatic `c` carries the
            // season.
            let v = |doy: f64| vmf1_mapping(0.001_276_83, 0.000_609_55, lat, 600.0, doy, el);
            let (peak, trough, mean) = (v(t0), v(t0 + year / 2.0), v(t0 + year / 4.0));
            midway((mean.0, peak.0, trough.0), "VMF1 hydrostatic", lat_deg);
        }
    }

    /// The distance to Orekit's `ViennaOneMappingFunctionTest` (ah 0.00127683, aw 0.00060955, 38° N,
    /// 824.17 m, 2009-08-12 0h, day 224.0 here), whose expectations are `VMF1_HT.F`'s test output, at
    /// the routine's latitude 0.6708665767, rounded to six decimals.
    /// [`vmf1_is_the_iers_routine_at_its_test_case`] decides.
    #[test]
    #[ignore = "comparator: the distance to Orekit, not a verdict"]
    fn vmf1_distance_to_orekit() {
        let elevation = 0.5 * PI - IERS_ZENITH_DISTANCE;
        let (hydro, wet) = vmf1_mapping(
            0.00127683,
            0.00060955,
            38.0_f64.to_radians(),
            824.17,
            224.0,
            elevation,
        );
        comparison_row(
            "VMF1 mapping, Green Bank, 2009-08-12 0h, (hydrostatic, wet)",
            &[relative(hydro, 3.425088), relative(wet, 3.448300)],
        );
    }

    /// VMF1 is the IERS Conventions routine `VMF1_HT.F` at its own test case and at its southern
    /// mirror, `derivations/gnss_mapping.mac` (3) and (4) at 40 digits. (G3)
    #[test]
    fn vmf1_is_the_iers_routine_at_its_test_case() {
        let elevation = 0.5 * PI - IERS_ZENITH_DISTANCE;
        let mut worst = 0.0_f64;
        for (latitude, want) in [
            (IERS_LATITUDE, &VMF1_MAXIMA[0..2]),
            (-IERS_LATITUDE, &VMF1_MAXIMA[2..4]),
        ] {
            let (hydro, wet) = vmf1_mapping(
                0.00127683,
                0.00060955,
                latitude,
                824.17,
                IERS_DAY_OF_YEAR,
                elevation,
            );
            worst = worst
                .max(relative(hydro, want[0]))
                .max(relative(wet, want[1]));
        }
        println!("VMF1 against VMF1_HT.F at 40 digits: {worst:.3e}");
        // Measured 3.9e-16.
        assert!(worst < 1.5e-15, "VMF1 against VMF1_HT.F: {worst:.3e}");
    }

    /// The three published VMF1 hydrostatic `c` constants, recovered by inverting the model.
    ///
    /// VMF1 takes its `a` coefficients from the caller and its height correction vanishes at
    /// `h = 0`, so `ch` is the single unknown left in the Marini fraction and bisection recovers it
    /// outright -- the fraction is strictly decreasing in `ch` at low elevation (measured
    /// `d(m)/m = -0.143 dc` at 5 degrees). What is asserted is Boehm et al. (2006) `c0h = 0.062`,
    /// `c10h = 0.001` north and `0.002` south, `c11h = 0.005` and `0.007`, with no restatement of
    /// the seasonal formula. Recovery is good to about thirteen significant digits.
    ///
    /// The inversion calls [`niell_fraction`] itself, which cancels exactly on both sides and so
    /// says nothing about the fraction; the published reference values above are what pin that.
    #[test]
    fn the_vmf1_hydrostatic_c_recovers_its_three_published_constants() {
        const AH: f64 = 0.001_276_83;
        const AW: f64 = 0.000_609_55;
        let el = 5.0_f64.to_radians();
        let recover_ch = |lat: f64, day: f64| {
            let want = vmf1_mapping(AH, AW, lat, 0.0, day, el).0;
            let (mut lo, mut hi) = (0.03_f64, 0.12_f64);
            for _ in 0..100 {
                let mid = f64::midpoint(lo, hi);
                if niell_fraction(AH, 0.0029, mid, el) > want {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            f64::midpoint(lo, hi)
        };
        // `c`'s extrema sit on day 28 and half a 365.25-day year later; in the south `psi = PI`
        // swaps which of the two is the peak.
        let (t0, half) = (28.0, 365.25 / 2.0);
        for lat_deg in [-70.0_f64, -31.0, 18.0, 47.0] {
            let north = lat_deg > 0.0;
            let (c10h, c11h) = if north {
                (0.001, 0.005)
            } else {
                (0.002, 0.007)
            };
            let (peak, trough) = if north {
                (t0, t0 + half)
            } else {
                (t0 + half, t0)
            };
            let lat = lat_deg.to_radians();
            let k = 1.0 - libm::cos(lat);
            let (cp, ct) = (recover_ch(lat, peak), recover_ch(lat, trough));
            for (got, want, what) in [
                ((ct - 0.062) / k, c10h, "c10h"),
                ((cp - ct) / k, c11h, "c11h"),
            ] {
                assert!(
                    (got / want - 1.0).abs() < 1e-9,
                    "{what} at {lat_deg} deg: {got} against the published {want} \
                     (c recovered as {cp} on day {peak} and {ct} on day {trough})"
                );
            }
            // The season has one peak a year, not many: a single day past it the coefficient has
            // already fallen, by `c11h/2 (1 - cos(TAU/365.25))` per unit `k`, 3.7e-7 north and
            // 5.2e-7 south.
            let day_after = (cp - recover_ch(lat, peak + 1.0)) / k;
            assert!(
                day_after > 2e-7,
                "at {lat_deg} deg the day after the peak is not below it: {day_after} per unit k"
            );
            // The whole seasonal term is multiplied by `1 - cos(latitude)`, so the equator keeps the
            // mean value on every day of the year.
            let equator = recover_ch(0.0, peak);
            assert!(
                (equator - 0.062).abs() < 1e-11,
                "c0h recovered as {equator} on day {peak}"
            );
        }
    }

    /// The three published GMF hydrostatic `c` constants, recovered by inverting the model.
    ///
    /// At `h = 0` the height correction vanishes and the hydrostatic factor is the Marini fraction
    /// `m(ah, bh, ch, e)` alone, with `bh` a fixed constant. Solving that fraction for `ah` at an
    /// assumed `ch` gives `ah = (1 - m sin e) / (m Q - P)` with `P = 1/(1 + bh/(1 + ch))` and
    /// `Q = 1/(sin e + bh/(sin e + ch))`, so the `ch` at which two elevations agree on `ah` is the
    /// one the model used -- the residual is monotone in `ch` over the whole plausible range.
    /// Neither the degree-9 spherical-harmonic series behind `ah` nor the seasonal formula for `ch`
    /// is restated here: both are measured out of the model, and what is asserted is Boehm et al.
    /// (2006) `c0h = 0.062`, `c10h = 0.001` north and `0.002` south, `c11h = 0.005` and `0.007`.
    /// Recovery is good to about thirteen significant digits.
    #[test]
    fn the_gmf_hydrostatic_c_recovers_its_three_published_constants() {
        const BH: f64 = 0.0029;
        let (e1, e2) = (4.0_f64.to_radians(), 20.0_f64.to_radians());
        let ah_at = |m: f64, ch: f64, e: f64| {
            let se = libm::sin(e);
            (1.0 - m * se) / (m / (se + BH / (se + ch)) - 1.0 / (1.0 + BH / (1.0 + ch)))
        };
        let recover_ch = |lat: f64, day: f64| {
            let m = |e: f64| gmf_mapping(lat, 0.7, 0.0, day, e).0;
            let (m1, m2) = (m(e1), m(e2));
            let (mut lo, mut hi) = (0.03_f64, 0.12_f64);
            for _ in 0..100 {
                let mid = f64::midpoint(lo, hi);
                if ah_at(m1, mid, e1) - ah_at(m2, mid, e2) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            f64::midpoint(lo, hi)
        };
        // `c`'s extrema sit on day 28 and half a 365.25-day year later; in the south `psi = PI`
        // swaps which of the two is the peak.
        let (t0, half) = (28.0, 365.25 / 2.0);
        for lat_deg in [-70.0_f64, -31.0, 18.0, 47.0] {
            let north = lat_deg > 0.0;
            let (c10h, c11h) = if north {
                (0.001, 0.005)
            } else {
                (0.002, 0.007)
            };
            let (peak, trough) = if north {
                (t0, t0 + half)
            } else {
                (t0 + half, t0)
            };
            let lat = lat_deg.to_radians();
            let k = 1.0 - libm::cos(lat);
            let (cp, ct) = (recover_ch(lat, peak), recover_ch(lat, trough));
            for (got, want, what) in [
                ((ct - 0.062) / k, c10h, "c10h"),
                ((cp - ct) / k, c11h, "c11h"),
            ] {
                assert!(
                    (got / want - 1.0).abs() < 1e-9,
                    "{what} at {lat_deg} deg: {got} against the published {want} \
                     (c recovered as {cp} on day {peak} and {ct} on day {trough})"
                );
            }
            // The whole seasonal term is multiplied by `1 - cos(latitude)`, so the equator keeps the
            // mean value on every day of the year.
            let equator = recover_ch(0.0, peak);
            assert!(
                (equator - 0.062).abs() < 1e-11,
                "c0h recovered as {equator} on day {peak}"
            );
        }
    }

    /// The distance to Orekit's `ViennaThreeMappingFunctionTest` (ah 0.00123462, aw 0.00047101,
    /// 37.5° N 277.5° E, 824 m, 2018-11-25 12h, day 329.5 here) at 38°, 5° and 85°, printed to six
    /// decimals. Orekit feeds its noon-based `getDayOfYear`, 329.0, where `vmf3.m` takes 329.5.
    /// [`vmf3_is_the_tu_wien_routine`] decides.
    #[test]
    #[ignore = "comparator: the distance to Orekit, not a verdict"]
    fn vmf3_distance_to_orekit() {
        let orekit = [
            (38.0, 1.621024, 1.623023),
            (5.0, 10.132802, 10.879154),
            (85.0, 1.003810, 1.003816),
        ];
        let distances: std::vec::Vec<f64> = orekit
            .iter()
            .flat_map(|&(el, h, w)| {
                let (hydro, wet) = vmf3_mapping(
                    0.00123462,
                    0.00047101,
                    37.5_f64.to_radians(),
                    277.5_f64.to_radians(),
                    824.0,
                    329.5,
                    f64::to_radians(el),
                );
                [relative(hydro, h), relative(wet, w)]
            })
            .collect();
        comparison_row(
            "VMF3 mapping, 2018-11-25 12h, 38, 5 and 85 deg, (hydrostatic, wet)",
            &distances,
        );
    }

    /// VMF3 is TU Wien's `vmf3.m` over the shipped tables at three elevations,
    /// `derivations/gnss_mapping.mac` (5) and (6) at 40 digits. (G3)
    #[test]
    fn vmf3_is_the_tu_wien_routine() {
        let mut worst = 0.0_f64;
        for (i, el) in [38.0_f64, 5.0, 85.0].into_iter().enumerate() {
            let (hydro, wet) = vmf3_mapping(
                0.00123462,
                0.00047101,
                37.5_f64.to_radians(),
                277.5_f64.to_radians(),
                824.0,
                329.5,
                el.to_radians(),
            );
            worst = worst
                .max(relative(hydro, VMF3_MAXIMA[2 * i]))
                .max(relative(wet, VMF3_MAXIMA[2 * i + 1]));
        }
        println!("VMF3 against vmf3.m at 40 digits: {worst:.3e}");
        // Measured 2.2e-16.
        assert!(worst < 1e-15, "VMF3 against vmf3.m: {worst:.3e}");
    }

    /// The Niell, GMF and VMF3 coefficient tables, sealed.
    ///
    /// The mapping factors these tables drive are smooth functions of a few thousand harmonic
    /// coefficients, and the accuracy assertions above hold them to ~1e-6 — far above what a single
    /// flipped sign at degree 11 moves the answer by. `cargo mutants` makes that concrete: 426 of
    /// the module's survivors are `delete -` on a table entry, and not one existing test can see
    /// any of them. What a test *can* see is that the bytes are no longer the ones that were
    /// transcribed. The constant comes from `derivations/table_seals.py`, which reads the same file
    /// with Python's float parser, so the two sides are independent parses of the same text rather
    /// than one checked against itself.
    #[test]
    fn the_mapping_coefficient_tables_are_the_ones_that_were_transcribed() {
        let niell = [
            NIELL_AH_AVG,
            NIELL_BH_AVG,
            NIELL_CH_AVG,
            NIELL_AH_AMP,
            NIELL_BH_AMP,
            NIELL_CH_AMP,
            NIELL_AW,
            NIELL_BW,
            NIELL_CW,
        ];
        let gmf = [
            GMF_AH_MEAN,
            GMF_BH_MEAN,
            GMF_AH_AMPL,
            GMF_BH_AMPL,
            GMF_AW_MEAN,
            GMF_BW_MEAN,
            GMF_AW_AMPL,
            GMF_BW_AMPL,
        ];
        let vmf3: [&Vmf3Table; 8] = [&BH_A, &BW_A, &CH_A, &CW_A, &BH_B, &BW_B, &CH_B, &CW_B];
        let flat: Vec<f64> = niell
            .iter()
            .flatten()
            .chain(gmf.iter().flatten())
            .chain(vmf3.iter().copied().flatten().flatten())
            .copied()
            .collect();
        assert_eq!(flat.len(), 9 * 5 + 8 * 55 + 8 * 91 * 5, "table sizes moved");
        let seal = spacelab_testkit::fnv1a_f64(flat);
        assert_eq!(
            seal, 0xa6ba_046e_48bd_170b,
            "Niell/GMF/VMF3 coefficients moved"
        );
    }
}
