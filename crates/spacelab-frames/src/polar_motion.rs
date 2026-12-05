//! Polar motion: the wobble of the crust about the rotation axis.
//!
//! What checks it: `derivations/frame_transform.mac` proves the transpose identity
//! [`pef_to_itrf`] asserts, and derives the commutator its own rejection test measures;
//! `derivations/gcrf_itrf_chain.mac` (7) writes `Wᵀ` in 40-digit arithmetic at eight poles, which
//! `tests/frames.rs` holds the matrix and its three rejected orderings to (G3), and (8) reads the
//! TIO locator's rate back as eq (5.13)'s.
//! `derivations/polar_motion_rate.py` measures how fast the pole actually moves, which is what
//! [`crate::teme::teme_to_itrf`] neglects.

use spacelab_core::{Angle, Epoch, Mat3, Tt};

use crate::rotation::{Itrf, Pef, Rotation};

/// The TIO locator `s'`, the tiny angle positioning the Terrestrial Intermediate
/// Origin on the equator of the Celestial Intermediate Pole.
///
/// Dominated by the secular drift of the pole. Lambert & Bizouard (2002) show the
/// remaining terms are below a microarcsecond, so the IERS Conventions give simply
///
/// ```text
/// s' = −47 µas · t
/// ```
///
/// with `t` in Julian centuries of TT since J2000 (IERS Conventions 2010, eq 5.13).
/// `pyerfa`'s `sp00` agrees to the last bit at every epoch tested.
///
/// A microarcsecond is three millimetres at the Earth's surface. It is included
/// because it costs one multiplication, not because anything we do yet can see it.
#[must_use]
pub fn tio_locator(tt: Epoch<Tt>) -> Angle {
    Angle::from_arcseconds(-47e-6 * tt.julian_centuries())
}

/// The polar-motion matrix, taking a pseudo-Earth-fixed vector into the ITRF.
///
/// The IERS Conventions define `W(t) = R₃(−s′)·R₂(x_p)·R₁(y_p)` as the matrix
/// carrying the ITRS into the intermediate frame. What we want is its inverse:
///
/// ```text
/// W(t)ᵀ = R₁(−y_p)·R₂(−x_p)·R₃(s′)
/// ```
///
/// # Provenance
///
/// The sign convention was not taken on faith. Four candidate orderings were built
/// and compared element-wise against `Wᵀ` in exact arithmetic. This one agrees to an
/// ulp in every element; the two that get a sign or a transpose wrong miss by
/// `5.9e-6`, which is twice the largest `|x_p|` or `|y_p|` of the poles tried — a wrong
/// convention does not look wrong, it looks like a different pole.
///
/// The fourth candidate is the dangerous one. Keeping every factor and every sign but
/// reversing the product misses by only `6.2e-12`: rotations through microradians
/// almost commute, so the error is the commutator, second order in the angles and
/// four hundredths of a millimetre on the ground. All four are rebuilt and separated
/// by `the_polar_motion_matrix_is_w_transposed_and_no_other_ordering`, so these numbers
/// are enforced rather than remembered.
///
/// `derivations/frame_transform.mac` turns both halves of that paragraph into algebra.
/// The transpose identity is exact at every angle — `R₁(−y_p)·R₂(−x_p)·R₃(s′) − W(t)ᵀ`
/// simplifies to the zero matrix, not to something small. And the reversed product's
/// first-order term cancels identically; the second-order term, reversed minus shipped, is
/// antisymmetric: `x_p·y_p` in `(1,2)`, `−y_p·s′` in `(1,3)` and `−x_p·s′` in `(2,3)`, with
/// the opposite signs across the diagonal. `s′` is 47 µas, 2.3e-10 rad, per century against
/// pole coordinates of microradians, so the `x_p·y_p` elements set the miss: 9e-12 at
/// `|x_p| = |y_p| = 3 µrad` and `s′ = −2.3e-10`, where the `s′` elements are 6.9e-16. The
/// fixture's measured `6.2e-12` is `|x_p·y_p|` at its largest pole, to 2e-23.
///
/// # Example
///
/// ```
/// use spacelab_core::{Angle, Epoch, Mat3, Tt, Vec3};
/// use spacelab_frames::{Pef, Position, pef_to_itrf, tio_locator};
///
/// // s′ = −47 µas per Julian century of TT (IERS Conventions 2010, eq 5.13).
/// let century = Epoch::<Tt>::from_ns_since_j2000(36_525 * 86_400_000_000_000).unwrap();
/// assert!((tio_locator(century).arcseconds() + 47e-6).abs() < 1e-18);
///
/// // No polar motion: the identity.
/// let zero = Angle::from_radians(0.0);
/// assert_eq!(pef_to_itrf(zero, zero, zero).matrix(), Mat3::IDENTITY);
///
/// // The pole lies at (x_p, −y_p) in the ITRF, y_p counted toward 90° W:
/// // Wᵀẑ = (sin x_p, −sin y_p cos x_p, cos y_p cos x_p).
/// let (xp, yp) = (Angle::from_arcseconds(0.16), Angle::from_arcseconds(0.35));
/// let pole = (pef_to_itrf(xp, yp, zero) * Position::<Pef>::new(Vec3::new(0.0, 0.0, 1.0))).vector;
/// let (x, y) = (xp.radians(), yp.radians());
/// assert!((pole.x - x.sin()).abs() < 1e-20);
/// assert!((pole.y + y.sin() * x.cos()).abs() < 1e-20);
/// ```
#[must_use]
pub fn pef_to_itrf(xp: Angle, yp: Angle, sp: Angle) -> Rotation<Pef, Itrf> {
    Rotation::from_matrix(
        Mat3::rot1(-yp.radians()) * Mat3::rot2(-xp.radians()) * Mat3::rot3(sp.radians()),
    )
}
