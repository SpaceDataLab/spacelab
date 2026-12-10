//! Continuous low-thrust propagation — the primitive electric-propulsion transfers are built on.
//!
//! A low-thrust arc is two-body gravity plus a small continuous acceleration along a steering law.
//! This module supplies the equations of motion and a fixed-step propagator for the common steering
//! laws (tangential for orbit raising/lowering, or a fixed inertial direction). It is the foundation
//! for an optimal-control layer — indirect (Pontryagin costates) or direct (collocation) — which is a
//! later extension. Units are the caller's, consistent; the thrust is given as an acceleration
//! `T/m` (constant here — a mass-depleting variant is a refinement).
//!
//! Gate: `derivations/lowthrust.mac` shows that along the coded field the specific energy changes
//! at exactly the thrust power `a_T v·û`, that tangential steering is the energy-optimal unit
//! direction, that coasting conserves energy and angular momentum, and that a quasi-circular
//! tangential spiral loses circular speed at exactly `a_T` (Edelbaum's `Δv = v₀ − v₁`);
//! `derivations/lowthrust.gp` evaluates the accelerations at 100 digits. The module tests
//! `the_acceleration_is_its_closed_form_under_every_steering_law` (G1),
//! `the_energy_rate_is_the_thrust_power` (G1) and
//! `a_tangential_spiral_falls_in_circular_speed_at_the_thrust_acceleration` (G3) hold the code to
//! them.
//!
//! [`edelbaum_delta_v`] is the budget of a whole circle-to-circle spiral with a plane change
//! (plan 18 Ф31.L). `derivations/delta_v_budget.mac` §7 derives it from the averaged equations
//! `dV/dt = −f cos β`, `di/dt = 2f sin β/(πV)`: Pontryagin's stationarity holds `V sin β` constant,
//! the yaw family solves both equations, and its end points give the closed form, with the
//! limits `|V₀ − V₁|` at `Δi = 0` and `2V₀ sin(πΔi/4)` at `V₀ = V₁`;
//! `derivations/delta_v_budget.gp` re-derives each row by integrating the yaw family from a
//! root-found initial yaw at 60 digits, and `edelbaum_rows_are_the_averaged_optimum` (G2) and
//! `edelbaum_limits` (G3) hold the code to it.

#![allow(clippy::many_single_char_names, clippy::cast_precision_loss)]

use core::f64::consts::FRAC_PI_4;

use spacelab_core::Vec3;

/// Why [`edelbaum_delta_v`] refused its arguments.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EdelbaumError {
    /// A circular speed is not positive and finite.
    Speed,
    /// `|Δi|` is not finite, or is not below 2 rad (114.59°).
    PlaneChange,
}

impl core::fmt::Display for EdelbaumError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Speed => write!(f, "a circular speed is not positive and finite"),
            Self::PlaneChange => write!(f, "the plane change is not finite and below 2 rad"),
        }
    }
}

impl core::error::Error for EdelbaumError {}

/// Edelbaum's Δv of a low-thrust spiral between circular orbits of speeds `v0` and `v1` with a
/// plane change `plane_change` (radians, either sign): `√(V₀² − 2V₀V₁ cos(πΔi/2) + V₁²)`, in the
/// caller's speed unit.
///
/// The optimum of the problem averaged over each revolution, with a constant thrust acceleration
/// `f` and a yaw `β` that switches sign at the antinodes; the time of flight is `Δv/f`. Evaluated
/// as `hypot(V₀ − V₁, 2√(V₀V₁) sin(π|Δi|/4))`, the same quantity with no cancellation, so
/// `Δi = 0` returns `|V₀ − V₁|` exactly. Averaging needs many revolutions: the law is a budget for
/// a long spiral, not a rendezvous. At a plane change of 2 rad the optimal yaw reaches `π`, where
/// the yaw family of the derivation ends; from there on the answer is refused.
///
/// # Errors
///
/// [`EdelbaumError::Speed`] and [`EdelbaumError::PlaneChange`].
///
/// # Example
///
/// ```
/// use spacelab_astro::lowthrust::edelbaum_delta_v;
///
/// // Without a plane change the spiral costs the difference of the circular speeds.
/// assert_eq!(edelbaum_delta_v(7.5, 3.1, 0.0)?, 7.5 - 3.1);
/// // At one speed a plane change costs 2V sin(πΔi/4): π/2 times the impulsive 2V sin(Δi/2) as Δi → 0.
/// let dv = edelbaum_delta_v(7.5, 7.5, 0.1)?;
/// assert!((dv - 15.0 * (core::f64::consts::PI * 0.1 / 4.0).sin()).abs() < 1e-14);
/// # Ok::<(), spacelab_astro::lowthrust::EdelbaumError>(())
/// ```
pub fn edelbaum_delta_v(v0: f64, v1: f64, plane_change: f64) -> Result<f64, EdelbaumError> {
    if !(v0.is_finite() && v0 > 0.0 && v1.is_finite() && v1 > 0.0) {
        return Err(EdelbaumError::Speed);
    }
    let di = plane_change.abs();
    if di.is_nan() || di >= 2.0 {
        return Err(EdelbaumError::PlaneChange);
    }
    Ok(libm::hypot(
        v0 - v1,
        2.0 * libm::sqrt(v0 * v1) * libm::sin(FRAC_PI_4 * di),
    ))
}

/// A continuous low-thrust steering law: the unit thrust direction at the current state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Steering {
    /// Along the velocity — maximises specific-energy gain (orbit raising).
    Tangential,
    /// Opposite the velocity — orbit lowering / de-orbit.
    Retrograde,
    /// A fixed inertial direction (need not be unit; it is normalised).
    Inertial(Vec3),
}

impl Steering {
    fn direction(self, v: Vec3) -> Vec3 {
        match self {
            Self::Tangential => v.scale(1.0 / v.norm()),
            Self::Retrograde => v.scale(-1.0 / v.norm()),
            Self::Inertial(d) => d.scale(1.0 / d.norm()),
        }
    }
}

/// Acceleration under two-body gravity plus the low thrust: `−μ r/|r|³ + a_T·û`.
#[must_use]
pub fn acceleration(r: Vec3, v: Vec3, mu: f64, thrust_accel: f64, steering: Steering) -> Vec3 {
    let rn = r.norm();
    let g = -mu / (rn * rn * rn);
    let u = steering.direction(v);
    Vec3::new(
        g * r.x + thrust_accel * u.x,
        g * r.y + thrust_accel * u.y,
        g * r.z + thrust_accel * u.z,
    )
}

/// Propagate `(r, v)` under two-body gravity plus a constant-magnitude low thrust for time `dt`, in
/// `steps` fixed RK4 steps. Returns the final `(r, v)`.
///
/// # Example
///
/// ```
/// # use spacelab_astro::{Steering, propagate_lowthrust};
/// # use spacelab_core::Vec3;
/// // With μ = 0 and a fixed inertial thrust direction û the motion is uniform acceleration,
/// // r(t) = r₀ + v₀t + ½a_T t²û — a quadratic in t, which RK4 integrates exactly.
/// let (r0, v0, a_t, t) = (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 0.1, 2.0);
/// let up = Steering::Inertial(Vec3::new(0.0, 0.0, 2.0)); // normalised to ẑ
/// let (r, v) = propagate_lowthrust(r0, v0, 0.0, a_t, up, t, 10);
/// assert!((r - Vec3::new(1.0, 2.0, 0.5 * a_t * t * t)).norm() < 1e-14);
/// assert!((v - Vec3::new(0.0, 1.0, a_t * t)).norm() < 1e-14);
/// ```
#[must_use]
pub fn propagate_lowthrust(
    r: Vec3,
    v: Vec3,
    mu: f64,
    thrust_accel: f64,
    steering: Steering,
    dt: f64,
    steps: usize,
) -> (Vec3, Vec3) {
    let h = dt / steps as f64;
    let (mut r, mut v) = (r, v);
    let deriv = |r: Vec3, v: Vec3| (v, acceleration(r, v, mu, thrust_accel, steering));
    let add = |a: Vec3, b: Vec3, s: f64| Vec3::new(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s);
    for _ in 0..steps {
        let (k1r, k1v) = deriv(r, v);
        let (k2r, k2v) = deriv(add(r, k1r, h / 2.0), add(v, k1v, h / 2.0));
        let (k3r, k3v) = deriv(add(r, k2r, h / 2.0), add(v, k2v, h / 2.0));
        let (k4r, k4v) = deriv(add(r, k3r, h), add(v, k3v, h));
        r = Vec3::new(
            r.x + h / 6.0 * (k1r.x + 2.0 * k2r.x + 2.0 * k3r.x + k4r.x),
            r.y + h / 6.0 * (k1r.y + 2.0 * k2r.y + 2.0 * k3r.y + k4r.y),
            r.z + h / 6.0 * (k1r.z + 2.0 * k2r.z + 2.0 * k3r.z + k4r.z),
        );
        v = Vec3::new(
            v.x + h / 6.0 * (k1v.x + 2.0 * k2v.x + 2.0 * k3v.x + k4v.x),
            v.y + h / 6.0 * (k1v.y + 2.0 * k2v.y + 2.0 * k3v.y + k4v.y),
            v.z + h / 6.0 * (k1v.z + 2.0 * k2v.z + 2.0 * k3v.z + k4v.z),
        );
    }
    (r, v)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss, clippy::excessive_precision)]
    use super::*;
    use spacelab_testkit::assert_within_ulps;

    const MU_EARTH_KM: f64 = 398_600.0;

    /// An inclined, eccentric state and an off-axis thrust direction — nothing at zero, nothing
    /// parallel to an axis, and the thrust direction not a unit vector, so the normalisation is
    /// exercised rather than assumed.
    const R: Vec3 = Vec3 {
        x: 6811.0,
        y: -2743.0,
        z: 1902.0,
    };
    const V: Vec3 = Vec3 {
        x: 1.734,
        y: 6.219,
        z: -2.845,
    };
    const DIRECTION: Vec3 = Vec3 {
        x: 0.41,
        y: -0.72,
        z: 0.56,
    };
    const THRUST: f64 = 3.7e-5;

    /// `-mu r/|r|^3 + a_T*u` at `(R, V)` for each steering law, evaluated at 60 decimal digits.
    const ACCELERATION: [[f64; 3]; 3] = [
        [
            -0.006_212_348_343_026_272_914_044_675,
            0.002_538_181_155_593_251_958_807_047,
            -0.001_752_283_544_005_648_307_675_690,
        ],
        [
            -0.006_230_535_615_742_461_862_434_361,
            0.002_472_952_407_599_031_038_092_380,
            -0.001_722_443_410_858_267_937_348_995,
        ],
        [
            -0.006_206_272_737_827_484_630_136_448,
            0.002_478_928_113_496_249_825_082_230,
            -0.001_716_644_513_354_264_596_043_664,
        ],
    ];

    /// (G1) Every steering law against the closed form, at a state with no symmetry to hide behind,
    /// the references evaluated at 100 digits in `derivations/lowthrust.gp`. `Inertial` is the one
    /// the spiral tests never reach at all.
    #[test]
    fn the_acceleration_is_its_closed_form_under_every_steering_law() {
        let laws = [
            Steering::Tangential,
            Steering::Retrograde,
            Steering::Inertial(DIRECTION),
        ];
        for (law, want) in laws.into_iter().zip(ACCELERATION) {
            let got = acceleration(R, V, MU_EARTH_KM, THRUST, law);
            for (axis, (name, got)) in [("x", got.x), ("y", got.y), ("z", got.z)]
                .into_iter()
                .enumerate()
            {
                assert_within_ulps(got, want[axis], 8, &format!("{law:?} {name}"));
            }
        }
    }

    /// The steering direction is a unit vector whichever law produced it, retrograde is tangential
    /// reversed exactly, and an inertial command is scale-invariant.
    #[test]
    fn every_steering_law_returns_a_unit_direction() {
        let unit = |law: Steering| {
            let a = acceleration(R, V, MU_EARTH_KM, 1.0, law);
            let g = acceleration(R, V, MU_EARTH_KM, 0.0, law);
            Vec3::new(a.x - g.x, a.y - g.y, a.z - g.z)
        };
        for law in [
            Steering::Tangential,
            Steering::Retrograde,
            Steering::Inertial(DIRECTION),
        ] {
            let d = unit(law);
            assert_within_ulps(d.norm(), 1.0, 4, &format!("|{law:?}|"));
        }
        let (fwd, back) = (unit(Steering::Tangential), unit(Steering::Retrograde));
        assert_eq!(
            (fwd.x, fwd.y, fwd.z),
            (-back.x, -back.y, -back.z),
            "retrograde is not tangential reversed"
        );
        let scaled = unit(Steering::Inertial(DIRECTION.scale(1000.0)));
        let plain = unit(Steering::Inertial(DIRECTION));
        assert!(
            (scaled - plain).norm() < 8.0 * f64::EPSILON,
            "an inertial command is not scale invariant"
        );
    }

    /// (G1) The specific energy changes at exactly the thrust power, `dE/dt = a_T v·û`, along the
    /// shipped field (`energy_rate_is_thrust_power` in `derivations/lowthrust.mac`): `+a_T|v|`
    /// tangential, `−a_T|v|` retrograde, `a_T v·d̂` inertial. The rate is formed from `acceleration`
    /// alone as `v·a + μ(r·v)/|r|³`, so gravity has to cancel out of it to rounding — a few ulps of
    /// `|v||g|`, the size of the two terms that cancel, against a thrust power four decades below.
    #[test]
    fn the_energy_rate_is_the_thrust_power() {
        let rn = R.norm();
        let gravity = MU_EARTH_KM / (rn * rn * rn);
        let floor = 8.0 * f64::EPSILON * V.norm() * gravity * rn;
        for (law, want) in [
            (Steering::Tangential, THRUST * V.norm()),
            (Steering::Retrograde, -THRUST * V.norm()),
            (
                Steering::Inertial(DIRECTION),
                THRUST * V.dot(DIRECTION) / DIRECTION.norm(),
            ),
        ] {
            let a = acceleration(R, V, MU_EARTH_KM, THRUST, law);
            let rate = V.dot(a) + gravity * R.dot(V);
            let miss = (rate - want).abs();
            println!(
                "{law:?}: dE/dt {rate:.17e}, want {want:.17e}, miss {miss:.3e} (floor {floor:.3e})"
            );
            assert!(
                miss <= floor,
                "{law:?}: dE/dt = {rate:.17e}, want {want:.17e}"
            );
        }
    }

    /// (G3) Edelbaum's quasi-circular limit: under tangential thrust a circular orbit spirals with
    /// its circular speed `√(μ/a)` falling at exactly `a_T`, so after `t` the speed is `v₀ − a_T t`
    /// and the spiral costs `Δv = a_T t` (`circular_speed_falls_at_the_thrust_acceleration` in
    /// `derivations/lowthrust.mac`). The limit is `ε = a_T r²/μ → 0`, the thrust against gravity;
    /// at finite `ε` the orbit carries a forced eccentricity of order `ε`, and `|v|/√(μ/a)`
    /// oscillates about one by as much, so the miss is bounded by `ε` of the Δv — with `ε` taken
    /// on the final, widest orbit, since `ε` grows as `r²` along the spiral. Measured over a day
    /// from 7000 km at three thrust levels, the miss is 0.04 to 0.07 of `ε·Δv`, and as a fraction
    /// of `Δv` it falls from 4.3e-3 to 7.8e-5 as `a_T` halves twice; the bound is a half.
    #[test]
    fn a_tangential_spiral_falls_in_circular_speed_at_the_thrust_acceleration() {
        let r0 = Vec3::new(7000.0, 0.0, 0.0);
        let v0 = (MU_EARTH_KM / 7000.0).sqrt();
        let span = 86_400.0;
        let mut previous = f64::INFINITY;
        for thrust in [4e-5, 2e-5, 1e-5] {
            let (r, v) = propagate_lowthrust(
                r0,
                Vec3::new(0.0, v0, 0.0),
                MU_EARTH_KM,
                thrust,
                Steering::Tangential,
                span,
                8640,
            );
            let speed = (-2.0 * (v.dot(v) / 2.0 - MU_EARTH_KM / r.norm())).sqrt();
            let a = MU_EARTH_KM / (speed * speed);
            let eps = thrust * a * a / MU_EARTH_KM;
            let dv = thrust * span;
            let miss = (speed - (v0 - dv)).abs() / dv;
            println!(
                "a_T {thrust:e}: final ε {eps:.3e}, √(μ/a) {speed:.9}, miss {miss:.3e} of Δv, {:.3e} of ε·Δv",
                miss / eps
            );
            assert!(
                miss < 0.5 * eps,
                "a_T {thrust:e}: miss {miss:.3e} of Δv at ε {eps:.3e}"
            );
            assert!(
                miss < previous,
                "a_T {thrust:e}: the miss did not fall with ε"
            );
            previous = miss;
        }
    }

    /// Runge-Kutta is fourth order, so halving the step over a fixed span must cut the difference
    /// between successive solutions by sixteen. A wrong stage weight lowers the order — which no
    /// energy or monotonicity assertion would notice.
    #[test]
    fn the_low_thrust_propagator_converges_at_fourth_order() {
        let span = 600.0;
        let solutions: Vec<Vec3> = [5usize, 10, 20, 40, 80]
            .iter()
            .map(|&n| {
                propagate_lowthrust(
                    R,
                    V,
                    MU_EARTH_KM,
                    THRUST,
                    Steering::Inertial(DIRECTION),
                    span,
                    n,
                )
                .0
            })
            .collect();
        for (k, w) in solutions.windows(3).enumerate() {
            let ratio = (w[0] - w[1]).norm() / (w[1] - w[2]).norm();
            assert!(
                (13.0..19.0).contains(&ratio),
                "halving {k} converged at a ratio of {ratio:.2}, not 16"
            );
        }
    }

    /// Tangential thrust raises the orbit: specific energy increases monotonically and the
    /// semi-major axis grows.
    #[test]
    fn tangential_thrust_raises_the_orbit() {
        let r0 = Vec3::new(7000.0, 0.0, 0.0);
        let vc = (MU_EARTH_KM / 7000.0).sqrt();
        let v0 = Vec3::new(0.0, vc, 0.0);
        let energy = |r: Vec3, v: Vec3| v.dot(v) / 2.0 - MU_EARTH_KM / r.norm();
        let sma = |r: Vec3, v: Vec3| -MU_EARTH_KM / (2.0 * energy(r, v));

        let a0 = sma(r0, v0);
        let e0 = energy(r0, v0);
        // Step through the spiral, checking energy never decreases.
        let (mut r, mut v) = (r0, v0);
        let mut prev_e = e0;
        for _ in 0..40 {
            let (rn, vn) =
                propagate_lowthrust(r, v, MU_EARTH_KM, 1e-4, Steering::Tangential, 250.0, 250);
            r = rn;
            v = vn;
            let e = energy(r, v);
            assert!(e >= prev_e - 1e-9, "energy dropped under tangential thrust");
            prev_e = e;
        }
        assert!(energy(r, v) > e0, "orbit energy did not rise");
        assert!(
            sma(r, v) > a0 + 100.0,
            "semi-major axis did not grow (from {a0:.0} km)"
        );
    }

    /// Retrograde thrust lowers the orbit; zero thrust conserves energy (two-body).
    #[test]
    fn retrograde_lowers_and_coasting_conserves() {
        let r0 = Vec3::new(8000.0, 0.0, 200.0);
        let vc = (MU_EARTH_KM / r0.norm()).sqrt();
        let v0 = Vec3::new(0.0, vc, 0.0);
        let energy = |r: Vec3, v: Vec3| v.dot(v) / 2.0 - MU_EARTH_KM / r.norm();

        let (rr, vr) = propagate_lowthrust(
            r0,
            v0,
            MU_EARTH_KM,
            1e-4,
            Steering::Retrograde,
            2000.0,
            2000,
        );
        assert!(
            energy(rr, vr) < energy(r0, v0),
            "retrograde thrust did not lower the orbit"
        );

        let (rc, vc2) =
            propagate_lowthrust(r0, v0, MU_EARTH_KM, 0.0, Steering::Tangential, 2000.0, 4000);
        assert!(
            (energy(rc, vc2) - energy(r0, v0)).abs() < 1e-6,
            "coasting did not conserve energy"
        );
    }

    /// (G2) Edelbaum's Δv against `derivations/delta_v_budget.gp`, which finds the initial yaw as
    /// the root of `V₀ sin β₀ = V₁ sin(β₀ + πΔi/2)` and integrates the yaw family's `f·dt =
    /// c dβ/sin²β` at 60 digits — the averaged optimum, not the closed form. LEO to GEO with
    /// 28.5°, a pure 10° plane change, 1.9 rad near the edge of the domain, and unit speeds.
    #[test]
    fn edelbaum_rows_are_the_averaged_optimum() -> Result<(), EdelbaumError> {
        #[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
        #[rustfmt::skip]
        const ROWS: [(f64, f64, f64, f64); 4] = [
        (7.726e3, 3.0746e3, 4.9741883681838395e-1, 5.951014615139328e3),
        (7.6126e3, 7.6126e3, 1.7453292519943295e-1, 2.0805076288753808e3),
        (7.8e0, 3.07e0, 1.9e0, 1.0842844184427918e1),
        (1e0, 5e-1, 3e-1, 5.99160642742522e-1),
        ];
        for (v0, v1, di, dv) in ROWS {
            let got = edelbaum_delta_v(v0, v1, di)?;
            let ulps = spacelab_testkit::ulps_between(got, dv);
            println!("V0 {v0} V1 {v1} Δi {di}: {ulps} ulps");
            assert_within_ulps(got, dv, 4, &format!("V0 {v0} V1 {v1} Δi {di}"));
            assert_eq!(edelbaum_delta_v(v0, v1, -di), Ok(got), "the sign of Δi");
            assert_eq!(edelbaum_delta_v(v1, v0, di), Ok(got), "the direction");
        }
        Ok(())
    }

    /// (G3) At `Δi = 0` the spiral costs `|V₀ − V₁|` exactly, Edelbaum's coplanar limit that
    /// `a_tangential_spiral_falls_in_circular_speed_at_the_thrust_acceleration` flies; at one speed
    /// a plane change costs `2V₀ sin(πΔi/4)`; and outside the domain the answer is refused.
    #[test]
    fn edelbaum_limits() -> Result<(), EdelbaumError> {
        for (v0, v1) in [(7726.0, 3074.6), (1.0, 0.5), (7.5, 7.5)] {
            assert_eq!(edelbaum_delta_v(v0, v1, 0.0), Ok((v0 - v1).abs()));
        }
        for di in [1e-9, 0.1, 1.0, 1.999] {
            let got = edelbaum_delta_v(7612.6, 7612.6, di)?;
            let want = 2.0 * 7612.6 * libm::sin(core::f64::consts::FRAC_PI_4 * di);
            assert_within_ulps(got, want, 4, &format!("Δi {di}"));
        }
        assert_eq!(
            edelbaum_delta_v(7.0, 3.0, 2.0),
            Err(EdelbaumError::PlaneChange)
        );
        assert_eq!(
            edelbaum_delta_v(7.0, 3.0, f64::NAN),
            Err(EdelbaumError::PlaneChange)
        );
        assert_eq!(edelbaum_delta_v(0.0, 3.0, 0.1), Err(EdelbaumError::Speed));
        assert_eq!(
            edelbaum_delta_v(7.0, f64::INFINITY, 0.1),
            Err(EdelbaumError::Speed)
        );
        Ok(())
    }
}
