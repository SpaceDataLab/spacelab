//! `delta_v` against values that decide. Every item against `derivations/delta_v_budget.gp`'s
//! 60-digit values on exact binary64 inputs, there computed by routes that share none of the
//! shipped closed forms (G2); the limits `derivations/delta_v_budget.mac` derives (G3); a sign
//! planted in the node rate, which the rows catch (rule 16); the budget's upward rounding against
//! the exact sum (rule 13); refusals outside each domain (rule 23); and each impulsive item flown
//! through the tree's integrator (S1, which supports and does not decide).
//!
//! `derivations/delta_v_budget.gp`, which `derivations/verify.sh` runs, checks that every row here
//! is what it prints.

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]

use core::f64::consts::{PI, TAU};

use spacelab_propagation::delta_v::{
    DeltaV, DeltaVBudget, DeltaVError, DeltaVRate, JULIAN_YEAR, avoidance_allowance,
    circular_node_rate, deorbit, drag_makeup, hohmann, inclination_correction, phasing,
    plane_spread_by_drift_orbit, plane_spread_by_time, semi_major_axis_correction,
};
use spacelab_propagation::driver::{Controls, integrate};
use spacelab_propagation::forces::{Acceleration, J2, Newtonian, Plain, PointMass};
use spacelab_propagation::launch::J2Field;
use spacelab_propagation::maneuver::{Frame, ImpulsiveManeuver};
use spacelab_propagation::{Dop853, Tolerance};
use spacelab_testkit::{assert_within_ulps, ulps_between};

const MU: f64 = 3.986_004_418e14;
const RE: f64 = 6_378_137.0;
const J2_COEFF: f64 = 1.082_626_68e-3;
const FIELD: J2Field = J2Field {
    mu: MU,
    radius: RE,
    j2: J2_COEFF,
};
/// A floor 150 km up, below every orbit of the rows.
const FLOOR: f64 = RE + 150_000.0;

/// (r1, r2, first burn, second burn, transfer time).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const HOHMANN: [(f64, f64, f64, f64, f64); 4] = [
    (6.878137e6, 6.928137e6, 1.37722318863984e1, 1.3747315944431596e1, 2.8539786740441928e3),
    (6.928137e6, 6.678137e6, 7.000680549356771e1, 7.065301750391286e1, 2.792188988143405e3),
    (6.678137e6, 4.2164137e7, 2.425732163901747e3, 1.4668243498882434e3, 1.899021163788041e4),
    (7e6, 7.0000005e6, 1.3475094559339603e-4, 1.3475094318712928e-4, 2.9142584749639905e3),
];

/// (a, δi, Δv).
#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "printed by the script and checked verbatim; π, π/6 and π/4 are rows, not constants"
)]
#[rustfmt::skip]
const INCLINATION: [(f64, f64, f64); 4] = [
    (6.878137e6, 1.7453292519943296e-3, 1.328650604232309e1),
    (7.078137e6, -1.710422666954443e0, 1.1327113814108057e4),
    (4.2164137e7, 3.141592653589793e0, 6.149322578020703e3),
    (6.678137e6, 1e-9, 7.725760232077136e-6),
];

/// (a₀, i, ΔΩ, T, drift axis, Δv).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const SPREAD_BY_TIME: [(f64, f64, f64, f64, f64, f64); 4] = [
    (6.878137e6, 9.250245035569947e-1, 1.7453292519943295e-1, 1.728e6, 7.107787994816837e6, 2.4796440152262073e2),
    (6.878137e6, 9.250245035569947e-1, -8.726646259971647e-2, 2.592e6, 6.808614518600518e6, 7.753410426440045e1),
    (6.978137e6, 1.699950691442477e0, 1.7453292519943295e-1, 5.184e6, 6.659213300778856e6, 3.5768009619733135e2),
    (6.878137e6, 9.250245035569947e-1, 1.7453292519943296e-4, 8.64e7, 6.878141268008754e6, 4.7237592389813045e-3),
];

/// (a₀, i, ΔΩ, drift axis, T, Δv).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const SPREAD_BY_ORBIT: [(f64, f64, f64, f64, f64, f64); 3] = [
    (6.878137e6, 9.250245035569947e-1, 1.7453292519943295e-1, 6.978137e6, 3.8089084262128435e6, 1.0948450773356257e2),
    (6.878137e6, 9.250245035569947e-1, -8.726646259971647e-2, 6.778137e6, 1.7838309677230024e6, 1.1189850429146618e2),
    (7.078137e6, 1.699950691442477e0, 3.490658503988659e-2, 7.058137e6, 1.947827428753486e7, 2.124916023312269e1),
];

/// (a₀, θ, k, phasing axis, other apsis, Δv, time).
#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "printed by the script and checked verbatim; π, π/6 and π/4 are rows, not constants"
)]
#[rustfmt::skip]
const PHASING: [(f64, f64, u32, f64, f64, f64, f64); 4] = [
    (6.878137e6, 1.7453292519943295e-1, 1, 6.750167002896421e6, 6.62219700579284e6, 1.450107680432971e2, 5.51928419440014e3),
    (6.878137e6, 5.235987755982989e-1, 5, 6.8014993794113295e6, 6.724861758822659e6, 8.601999427902415e1, 2.7911808640252137e4),
    (6.878137e6, -7.853981633974483e-1, 3, 7.0678935492913155e6, 7.257650098582631e6, 2.0302719684522188e2, 1.774055633914331e4),
    (7.078137e6, 10e-7, 1, 7.078136248986319e6, 7.078135497972638e6, 7.962296529422837e-4, 5.9263781279219165e3),
];

/// (a, ρ, B, Δv per second).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const DRAG: [(f64, f64, f64, f64); 2] = [
    (6.778137e6, 3e-12, 2.2e-2, 1.9406238881568785e-6),
    (6.878137e6, 10e-13, 1e-2, 2.897590159951743e-7),
];

/// (a₀, `r_p`, Δv).
#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const DEORBIT: [(f64, f64, f64); 3] = [
    (6.878137e6, 6.428137e6, 1.2983112042403397e2),
    (6.928137e6, 6.928137e6, 0.0),
    (4.2164137e7, 6.478137e6, 1.4878312723300405e3),
];

fn ms(dv: DeltaV) -> f64 {
    dv.metres_per_second()
}

/// `assert_within_ulps`, printing the distance so a run records the measured ulps of each row.
fn near(got: f64, want: f64, tolerance: i64, what: &str) {
    println!("{what}: {} ulps", ulps_between(got, want));
    assert_within_ulps(got, want, tolerance, what);
}

// ---------------------------------------------------------------------------------------------
// G2: the rows
// ---------------------------------------------------------------------------------------------

/// (G2) Both Hohmann burns and the transfer time against the angular-momentum route, the last row
/// a half-metre step where the vis-viva difference would cancel nine digits away.
#[test]
fn hohmann_rows_are_the_angular_momentum_route() {
    for (r1, r2, first, second, time) in HOHMANN {
        let h = hohmann(r1, r2, MU).expect("a row");
        near(ms(h.first), first, 4, &format!("first {r1} -> {r2}"));
        near(ms(h.second), second, 4, &format!("second {r1} -> {r2}"));
        near(h.time, time, 4, &format!("time {r1} -> {r2}"));
        let back = semi_major_axis_correction(r1, r2 - r1, MU).expect("a row");
        near(ms(back), first + second, 4, &format!("Δa {r1} -> {r2}"));
    }
}

/// (G2) A plane change at the node against the chord of the rotated velocity, `δi` from 1e-9 rad
/// to π and of either sign.
#[test]
fn inclination_rows_are_the_rotated_chord() {
    for (a, di, dv) in INCLINATION {
        let got = inclination_correction(a, di, MU).expect("a row");
        near(ms(got), dv, 4, &format!("a {a} δi {di}"));
    }
}

/// (G2) The drift orbit against the root, by `solve()`, of `Ω̇(a) − Ω̇(a₀) = ΔΩ/T` with the rate
/// written as a product, and its cost; raising (prograde, east), lowering (prograde, west), a
/// retrograde orbit that lowers to go east, and a slow 0.01° that sits 4.3 m above `a₀`.
#[test]
fn plane_spread_rows_are_the_root_of_the_node_difference() {
    for (a0, i, dw, t, axis, dv) in SPREAD_BY_TIME {
        let got = plane_spread_by_time(a0, i, dw, t, FIELD, FLOOR).expect("a row");
        let tag = format!("a0 {a0} i {i} ΔΩ {dw} T {t}");
        near(got.drift_axis, axis, 4, &format!("axis {tag}"));
        near(ms(got.delta_v), dv, 8, &format!("Δv {tag}"));
        assert_eq!(got.time, t);
    }
    for (a0, i, dw, axis, t, dv) in SPREAD_BY_ORBIT {
        let got = plane_spread_by_drift_orbit(a0, i, dw, axis, FIELD, FLOOR).expect("a row");
        let tag = format!("a0 {a0} i {i} ΔΩ {dw} a_d {axis}");
        near(got.time, t, 8, &format!("time {tag}"));
        near(ms(got.delta_v), dv, 8, &format!("Δv {tag}"));
    }
}

/// (G2) The phasing orbit against the root of its defining condition, `2πk − n₀·k·P(a) = θ`
/// (the phase the satellite gains on a companion left at `a₀`), and the burns from the
/// angular momentum; ahead and behind, one and several revolutions, and a micro-radian.
#[test]
fn phasing_rows_are_the_root_of_the_phase_condition() {
    for (a0, th, k, axis, other, dv, time) in PHASING {
        let got = phasing(a0, th, k, MU, FLOOR).expect("a row");
        let tag = format!("a0 {a0} θ {th} k {k}");
        near(got.semi_major_axis, axis, 4, &format!("axis {tag}"));
        near(got.other_apsis, other, 8, &format!("apsis {tag}"));
        near(ms(got.delta_v), dv, 8, &format!("Δv {tag}"));
        near(got.time, time, 8, &format!("time {tag}"));
    }
}

/// (G2) The drag make-up from the lifetime module's decay rate against the drag acceleration
/// `½ρBµ/a`.
#[test]
fn drag_makeup_rows_are_the_drag_acceleration() {
    for (a, rho, b, rate) in DRAG {
        let got = drag_makeup(a, rho, b, MU).expect("a row");
        near(
            got.metres_per_second_per_second(),
            rate,
            4,
            &format!("a {a}"),
        );
    }
}

/// (G2) The de-orbit burn against the apoapsis speed of the ellipse from its angular momentum; a
/// perigee at the orbit's own radius costs nothing, exactly.
#[test]
fn deorbit_rows_are_the_apoapsis_speed() {
    for (a0, rp, dv) in DEORBIT {
        let got = deorbit(a0, rp, MU).expect("a row");
        near(ms(got), dv, 4, &format!("a0 {a0} rp {rp}"));
    }
    assert_eq!(ms(deorbit(7.0e6, 7.0e6, MU).expect("in the domain")), 0.0);
}

// ---------------------------------------------------------------------------------------------
// G3: the limits
// ---------------------------------------------------------------------------------------------

/// (G3) `δa → 0`: the Hohmann pair is Gauss's `n|δa|/2 ∓ (3/8)n δa²/a`, so `Δv/(n|δa|/2) − 1` is
/// `∓(3/4)δa/a` to second order — raising costs less than the Gauss form, lowering more.
#[test]
fn a_small_axis_correction_is_gauss() {
    let a = 6_878_137.0;
    let n = (MU / (a * a * a)).sqrt();
    for da in [1000.0, 1.0, 1e-3, -1e-3, -1.0, -1000.0] {
        let got = ms(semi_major_axis_correction(a, da, MU).expect("in the domain"));
        let ratio = got / (0.5 * n * da.abs()) - 1.0;
        let second = -0.75 * da / a;
        assert!(
            (ratio - second).abs() <= 2.0 * second.abs() * (da / a).abs() + 1e-15,
            "δa {da}: Δv/(n|δa|/2) − 1 = {ratio:.3e}, second order {second:.3e}"
        );
    }
}

/// (G3) `δi → 0`: `2v sin(|δi|/2) → v|δi|`, never above it.
#[test]
fn a_small_plane_change_is_gauss() {
    let a = 7_078_137.0;
    let v = (MU / a).sqrt();
    for di in [1e-1, 1e-4, 1e-8, -1e-8] {
        let got = ms(inclination_correction(a, di, MU).expect("in the domain"));
        let ratio = got / (v * di.abs());
        assert!(ratio <= 1.0 + 4.0 * f64::EPSILON, "δi {di}: {ratio}");
        assert!(
            (ratio - 1.0).abs() <= di * di / 24.0 + 4.0 * f64::EPSILON,
            "δi {di}: {ratio}"
        );
    }
}

/// (G3) The Hohmann limit of a phasing orbit: each phasing burn is the first Hohmann burn from
/// `a₀` to the phasing ellipse's other apsis; and the phase gained is `t·(n_ph − n₀)`.
#[test]
fn a_phasing_burn_is_the_first_hohmann_burn() {
    for (a0, th, k, ..) in PHASING {
        let p = phasing(a0, th, k, MU, FLOOR).expect("a row");
        let h = hohmann(a0, p.other_apsis, MU).expect("in the domain");
        // The other apsis is rounded, and the burn is proportional to its distance from a₀.
        let bound = 8.0 * f64::EPSILON + 2.0 * (a0.next_up() - a0) / (p.other_apsis - a0).abs();
        assert!(
            (ms(p.delta_v) / (2.0 * ms(h.first)) - 1.0).abs() <= bound,
            "θ {th}: {} against 2 × {}",
            ms(p.delta_v),
            ms(h.first)
        );
        let a = p.semi_major_axis;
        let gained = p.time * ((MU / (a * a * a)).sqrt() - (MU / (a0 * a0 * a0)).sqrt());
        assert!(
            (gained - th).abs() <= 1e-9 * th.abs().max(1e-3),
            "θ {th}: gained {gained}"
        );
    }
}

/// (G3) The trade-off curves' asymptotes: `T·Δv → 2n₀a₀|ΔΩ|/(7|Ω̇(a₀)|)` for plane spreading and
/// `Δv·t → (2/3)a₀|θ|` for phasing, approached at rate `1/T` and `1/k`.
#[test]
fn the_trade_off_curves_reach_their_asymptotes() {
    let (a0, i, dw) = (6_878_137.0, 53_f64.to_radians(), 10_f64.to_radians());
    let rate = circular_node_rate(a0, i, FIELD).expect("in the domain");
    let n0 = (MU / (a0 * a0 * a0)).sqrt();
    let want = 2.0 * n0 * a0 * dw / (7.0 * rate.abs());
    let mut previous = f64::INFINITY;
    for days in [1e3, 1e4, 1e5] {
        let t = days * 86_400.0;
        let s = plane_spread_by_time(a0, i, dw, t, FIELD, FLOOR).expect("in the domain");
        let miss = (t * ms(s.delta_v) / want - 1.0).abs();
        assert!(miss < previous / 5.0, "T {days} d: {miss:.3e}");
        previous = miss;
    }
    assert!(previous < 1e-5, "plane spread: {previous:.3e}");
    let th = 30_f64.to_radians();
    let want = 2.0 / 3.0 * a0 * th;
    let mut previous = f64::INFINITY;
    for k in [10, 100, 1000] {
        let p = phasing(a0, th, k, MU, FLOOR).expect("in the domain");
        let miss = (ms(p.delta_v) * p.time / want - 1.0).abs();
        assert!(miss < previous / 5.0, "k {k}: {miss:.3e}");
        previous = miss;
    }
    assert!(previous < 1e-4, "phasing: {previous:.3e}");
}

// ---------------------------------------------------------------------------------------------
// Rule 16: a planted defect
// ---------------------------------------------------------------------------------------------

/// (rule 16) A sign flipped in the node rate — reached here by flipping `J₂`, which enters the
/// rate once — turns every drift the other way: each row of the gate is then refused or misses
/// its value by far more than its tolerance. Kept, so the rows are known to see the sign.
#[test]
fn a_sign_flipped_in_the_node_rate_fails_the_rows() {
    let flipped = J2Field {
        j2: -J2_COEFF,
        ..FIELD
    };
    for (a0, i, dw, t, axis, _) in SPREAD_BY_TIME {
        match plane_spread_by_time(a0, i, dw, t, flipped, FLOOR) {
            Ok(got) => assert!(
                ulps_between(got.drift_axis, axis).abs() > 1_000_000,
                "a flipped rate passed the row a0 {a0} ΔΩ {dw}: {}",
                got.drift_axis
            ),
            Err(e) => assert!(
                matches!(e, DeltaVError::NoDriftOrbit | DeltaVError::BelowFloor(_)),
                "{e:?}"
            ),
        }
    }
    for (a0, i, dw, axis, _, _) in SPREAD_BY_ORBIT {
        assert_eq!(
            plane_spread_by_drift_orbit(a0, i, dw, axis, flipped, FLOOR),
            Err(DeltaVError::NoDriftOrbit),
            "a flipped rate opened ΔΩ {dw} from {axis}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Rule 13: the sum errs high
// ---------------------------------------------------------------------------------------------

/// The exact `a + b` as an unevaluated pair (Knuth's two-sum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// (rule 13) The total is never below the exact sum: `0.1 + 0.7` rounds to the nearest double
/// below the exact sum of those two doubles, so a capacity equal to that rounded sum is not enough
/// — a round-to-nearest budget would accept it, and this one refuses it. The total is the next
/// double up, the smallest at or above the exact sum, and margins and rates are rounded the same
/// way.
#[test]
fn the_budget_total_errs_high() {
    let (a, b) = (0.1, 0.7);
    let (nearest, error) = two_sum(a, b);
    assert!(error > 0.0, "the case needs a sum that rounds down");
    let mut budget = DeltaVBudget::new();
    budget
        .add(DeltaV::from_metres_per_second(a).expect("finite"), 0.0)
        .expect("finite");
    budget
        .add(DeltaV::from_metres_per_second(b).expect("finite"), 0.0)
        .expect("finite");
    assert_eq!(ms(budget.total()), nearest.next_up());
    assert!(!budget.fits(DeltaV::from_metres_per_second(nearest).expect("finite")));
    assert!(budget.fits(budget.total()));
    assert_eq!(budget.items(), 2);

    // An exact sum stays exact: no item is inflated by a margin of zero.
    let mut exact = DeltaVBudget::new();
    exact
        .add(DeltaV::from_metres_per_second(0.5).expect("finite"), 0.0)
        .expect("finite");
    exact
        .add(DeltaV::from_metres_per_second(0.25).expect("finite"), 0.0)
        .expect("finite");
    assert_eq!(ms(exact.total()), 0.75);

    // A margin of 0.1, which is not 1/10: (1 + 0.1)·x rounded up is at or above the exact product.
    let mut margin = DeltaVBudget::new();
    let x = 3.0;
    margin
        .add(DeltaV::from_metres_per_second(x).expect("finite"), 0.1)
        .expect("finite");
    let up = (1.0 + 0.1_f64).next_up() * x;
    assert!(ms(margin.total()) >= 1.1 * x);
    assert!(ms(margin.total()) <= up.next_up());

    // A rate over a span: 2 m/s per year over 5 years is 10 m/s, to the rounding of the year.
    let mut rate = DeltaVBudget::new();
    rate.add_rate(
        DeltaVRate::from_metres_per_second_per_year(2.0).expect("finite"),
        5.0 * JULIAN_YEAR,
        0.0,
    )
    .expect("finite");
    assert!(ulps_between(ms(rate.total()), 10.0).abs() <= 2);
}

/// An impulse enters a budget as its norm, which is the same in the RTN frame and after rotation
/// into the inertial one: a budget has no frame to get wrong.
#[test]
fn an_impulse_enters_as_its_norm_in_either_frame() {
    let state = [6_878_137.0, 1.0e5, -2.0e4, -10.0, 6_500.0, 3_100.0];
    let rtn = ImpulsiveManeuver {
        delta_v: [1.5, -2.0, 0.25],
        frame: Frame::Rtn,
    };
    let after = rtn.apply(&state);
    let inertial = ImpulsiveManeuver {
        delta_v: [
            after[3] - state[3],
            after[4] - state[4],
            after[5] - state[5],
        ],
        frame: Frame::Inertial,
    };
    let a = ms(DeltaV::of_impulse(&rtn).expect("finite"));
    let b = ms(DeltaV::of_impulse(&inertial).expect("finite"));
    assert_within_ulps(a, 2.0_f64.hypot(1.5).hypot(0.25), 2, "RTN norm");
    assert!((a - b).abs() <= 1e-11, "RTN {a} against inertial {b}");
}

/// The allowance is a count times a Δv, per year.
#[test]
fn the_avoidance_allowance_is_count_times_dv() {
    let per = DeltaV::from_metres_per_second(0.3).expect("finite");
    let rate = avoidance_allowance(4.0, per).expect("in the domain");
    assert_within_ulps(rate.metres_per_second_per_year(), 1.2, 2, "allowance");
    assert_within_ulps(
        ms(rate.over(JULIAN_YEAR).expect("positive")),
        1.2,
        2,
        "a year",
    );
}

// ---------------------------------------------------------------------------------------------
// Rule 23: refusals
// ---------------------------------------------------------------------------------------------

/// Outside its domain every item returns its typed error, never a NaN.
#[test]
fn every_item_refuses_outside_its_domain() {
    let (a, i) = (6_878_137.0, 53_f64.to_radians());
    assert_eq!(hohmann(-1.0, a, MU), Err(DeltaVError::Radius));
    assert_eq!(hohmann(a, a, f64::NAN), Err(DeltaVError::Mu));
    assert_eq!(
        semi_major_axis_correction(a, -a, MU),
        Err(DeltaVError::Radius)
    );
    assert_eq!(
        inclination_correction(a, 3.2, MU),
        Err(DeltaVError::PlaneChange)
    );
    assert_eq!(
        inclination_correction(a, f64::NAN, MU),
        Err(DeltaVError::PlaneChange)
    );
    assert_eq!(
        circular_node_rate(a, -0.1, FIELD),
        Err(DeltaVError::Inclination)
    );
    let bad_field = J2Field { mu: 0.0, ..FIELD };
    assert_eq!(circular_node_rate(a, i, bad_field), Err(DeltaVError::Field));
    let no_j2 = J2Field { j2: 0.0, ..FIELD };
    assert_eq!(
        plane_spread_by_time(a, i, 0.1, 1e6, no_j2, FLOOR),
        Err(DeltaVError::NoPrecession)
    );
    assert_eq!(
        plane_spread_by_time(a, i, 0.1, 0.0, FIELD, FLOOR),
        Err(DeltaVError::Time)
    );
    assert_eq!(
        plane_spread_by_time(a, i, f64::INFINITY, 1e6, FIELD, FLOOR),
        Err(DeltaVError::NodeChange)
    );
    assert_eq!(
        plane_spread_by_time(a, i, 0.1, 1e6, FIELD, a + 1.0),
        Err(DeltaVError::Floor)
    );
    // Westward 10° in a day needs a drift far below the floor.
    assert!(matches!(
        plane_spread_by_time(a, i, -0.17, 86_400.0, FIELD, FLOOR),
        Err(DeltaVError::BelowFloor(_))
    ));
    // Eastward needs a slower rate than Ω̇(a₀) + ΔΩ/T: past `Ω̇ = 0` no circle has it.
    let rate = circular_node_rate(a, i, FIELD).expect("in the domain");
    assert_eq!(
        plane_spread_by_time(a, i, -rate * 1e6 * 1.01, 1e6, FIELD, FLOOR),
        Err(DeltaVError::NoDriftOrbit)
    );
    assert_eq!(
        plane_spread_by_drift_orbit(a, i, 0.1, a, FIELD, FLOOR),
        Err(DeltaVError::NoDriftOrbit)
    );
    assert_eq!(phasing(a, 0.1, 0, MU, FLOOR), Err(DeltaVError::Revolutions));
    assert_eq!(phasing(a, TAU, 1, MU, FLOOR), Err(DeltaVError::Phase));
    assert!(matches!(
        phasing(a, 1.0, 1, MU, FLOOR),
        Err(DeltaVError::BelowFloor(_))
    ));
    assert!(matches!(
        drag_makeup(a, -1e-12, 0.01, MU),
        Err(DeltaVError::Decay(_))
    ));
    assert_eq!(
        avoidance_allowance(f64::NAN, DeltaV::ZERO),
        Err(DeltaVError::Count)
    );
    assert_eq!(deorbit(a, a + 1.0, MU), Err(DeltaVError::Perigee));
    assert_eq!(deorbit(a, 0.0, MU), Err(DeltaVError::Perigee));
    assert_eq!(
        DeltaV::from_metres_per_second(-1.0),
        Err(DeltaVError::Value)
    );
    assert_eq!(
        DeltaVRate::from_metres_per_second_per_year(f64::INFINITY),
        Err(DeltaVError::Value)
    );
    let mut budget = DeltaVBudget::new();
    assert_eq!(budget.add(DeltaV::ZERO, -0.1), Err(DeltaVError::Margin));
    budget
        .add(
            DeltaV::from_metres_per_second(f64::MAX).expect("finite"),
            0.0,
        )
        .expect("finite");
    assert_eq!(
        budget.add(
            DeltaV::from_metres_per_second(f64::MAX).expect("finite"),
            0.0
        ),
        Err(DeltaVError::Value)
    );
    assert_eq!(budget.items(), 1);
}

// ---------------------------------------------------------------------------------------------
// S1: the impulsive items flown
// ---------------------------------------------------------------------------------------------

fn fly<A: Acceleration>(force: A, y0: &[f64; 6], t: f64) -> [f64; 6] {
    integrate(
        &Dop853,
        &Plain(Newtonian(force)),
        0.0,
        y0,
        t,
        30.0,
        Controls::new(Tolerance::new(1e-13, 1e-13), 1e-6),
    )
    .expect("propagated")
    .final_state()
}

fn burn(state: &[f64; 6], transverse: f64) -> [f64; 6] {
    ImpulsiveManeuver {
        delta_v: [0.0, transverse, 0.0],
        frame: Frame::Rtn,
    }
    .apply(state)
}

fn radius(y: &[f64; 6]) -> f64 {
    (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt()
}

fn speed(y: &[f64; 6]) -> f64 {
    (y[3] * y[3] + y[4] * y[4] + y[5] * y[5]).sqrt()
}

/// A circle of radius `a` at inclination `i`, at its ascending node.
fn circle(a: f64, i: f64) -> [f64; 6] {
    let v = (MU / a).sqrt();
    [a, 0.0, 0.0, 0.0, v * i.cos(), v * i.sin()]
}

fn raan(y: &[f64; 6]) -> f64 {
    let hx = y[1] * y[5] - y[2] * y[4];
    let hy = y[2] * y[3] - y[0] * y[5];
    hx.atan2(-hy)
}

/// (S1) The Hohmann pair flown two-body: the first burn, half the transfer ellipse, the second
/// burn, then half a period of the new orbit; the radius holds `r₂` within a millimetre and the
/// speed is circular to 1e-9.
#[test]
fn a_hohmann_pair_flown_reaches_the_circle() {
    for (r1, r2, ..) in HOHMANN.into_iter().take(3) {
        let h = hohmann(r1, r2, MU).expect("a row");
        let sign = (r2 - r1).signum();
        let y = burn(&circle(r1, 0.9), sign * ms(h.first));
        let y = fly(PointMass { mu: MU }, &y, h.time);
        let y = burn(&y, sign * ms(h.second));
        let period = TAU * (r2 * r2 * r2 / MU).sqrt();
        let end = fly(PointMass { mu: MU }, &y, 0.5 * period);
        println!(
            "{r1} -> {r2}: radius {:.3e} m off, speed {:.3e} of circular",
            radius(&end) - r2,
            speed(&end) / (MU / r2).sqrt() - 1.0
        );
        assert!((radius(&y) - r2).abs() < 1e-3 && (radius(&end) - r2).abs() < 1e-3);
        assert!((speed(&end) / (MU / r2).sqrt() - 1.0).abs() < 1e-9);
    }
}

/// (S1) A plane change of the computed magnitude, aimed along the chord at the node, turns the
/// angular momentum by `δi` and keeps the speed.
#[test]
fn a_plane_change_flown_turns_the_plane() {
    let (a, i0) = (7_078_137.0, 0.9);
    for (_, di, _) in INCLINATION.into_iter().take(2) {
        let y = circle(a, i0);
        let dv = ms(inclination_correction(a, di, MU).expect("a row"));
        let v = (MU / a).sqrt();
        let target = [0.0, v * (i0 + di).cos(), v * (i0 + di).sin()];
        let chord = [target[0] - y[3], target[1] - y[4], target[2] - y[5]];
        let norm = (chord[1] * chord[1] + chord[2] * chord[2]).sqrt();
        let impulse = [0.0, chord[1] / norm * dv, chord[2] / norm * dv];
        let after = ImpulsiveManeuver {
            delta_v: impulse,
            frame: Frame::Inertial,
        }
        .apply(&y);
        let end = fly(PointMass { mu: MU }, &after, 1000.0);
        let h = [
            end[1] * end[5] - end[2] * end[4],
            end[2] * end[3] - end[0] * end[5],
            end[0] * end[4] - end[1] * end[3],
        ];
        // A turn past the equator is the plane of inclination |i₀ + δi| with the node opposite.
        let inc = (h[2] / (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt()).acos();
        let want = (i0 + di).abs();
        println!("δi {di}: inclination {:.3e} rad off", inc - want);
        assert!((inc - want).abs() < 1e-12);
        assert!((speed(&after) / v - 1.0).abs() < 1e-14);
    }
}

/// (S1) Plane spreading flown with `J₂`: from one injection, one satellite climbs to the drift
/// orbit of the first row, waits, and comes back; its companion stays. After 20 days their nodes
/// differ by ΔΩ = 10° within 1 % — the bound covers what the closed form leaves out: the node
/// drift during the two transfers, the osculating-to-mean offset of `a` under `J₂` (a few km,
/// common to both but not equal at the two altitudes) and the short-period node terms (~0.02°).
#[test]
fn a_plane_spread_flown_with_j2_opens_the_node() {
    let (a0, i, dw, t, ..) = SPREAD_BY_TIME[0];
    let spread = plane_spread_by_time(a0, i, dw, t, FIELD, FLOOR).expect("a row");
    let up = hohmann(a0, spread.drift_axis, MU).expect("in the domain");
    let force = || {
        (
            PointMass { mu: MU },
            J2 {
                mu: MU,
                re: RE,
                j2: J2_COEFF,
            },
        )
    };
    let sign = (spread.drift_axis - a0).signum();
    let start = circle(a0, i);
    let y = burn(&start, sign * ms(up.first));
    let y = fly(force(), &y, up.time);
    let y = burn(&y, sign * ms(up.second));
    let y = fly(force(), &y, t);
    let y = burn(&y, -sign * ms(up.second));
    let y = fly(force(), &y, up.time);
    let drifter = burn(&y, -sign * ms(up.first));
    let companion = fly(force(), &start, t + 2.0 * up.time);
    let opened = (raan(&drifter) - raan(&companion) + PI).rem_euclid(TAU) - PI;
    let miss = opened / dw - 1.0;
    println!(
        "plane spread: opened {:.4}° for {:.4}°, {miss:.3e} relative, Δv {:.2} m/s",
        opened.to_degrees(),
        dw.to_degrees(),
        ms(spread.delta_v)
    );
    assert!(miss.abs() < 0.01, "opened {opened}, wanted {dw}");
}

/// (S1) Phasing flown two-body: the satellite enters the phasing orbit, flies `k` of its periods
/// and returns to the circle; its argument of latitude then leads a companion left on the circle by
/// `θ` within 1e-9 rad, and it is back on the circle within a millimetre.
#[test]
fn a_phasing_flown_gains_the_phase() {
    for (a0, th, k, ..) in PHASING.into_iter().take(3) {
        let p = phasing(a0, th, k, MU, FLOOR).expect("a row");
        let sign = -th.signum();
        let start = circle(a0, 0.9);
        let y = burn(&start, sign * 0.5 * ms(p.delta_v));
        let y = fly(PointMass { mu: MU }, &y, p.time);
        let back = burn(&y, -sign * 0.5 * ms(p.delta_v));
        let companion = fly(PointMass { mu: MU }, &start, p.time);
        let cos_angle = (back[0] * companion[0] + back[1] * companion[1] + back[2] * companion[2])
            / (radius(&back) * radius(&companion));
        let angle = cos_angle.clamp(-1.0, 1.0).acos();
        let target = th.abs().min(TAU - th.abs());
        println!(
            "θ {th}, k {k}: separation {angle:.12} rad for {target:.12}, radius {:.3e} m off",
            radius(&back) - a0
        );
        assert!((angle - target).abs() < 1e-9, "θ {th}: {angle}");
        assert!((radius(&back) - a0).abs() < 1e-3);
        assert!((speed(&back) / (MU / a0).sqrt() - 1.0).abs() < 1e-9);
    }
}

/// (S1) A de-orbit burn flown two-body: half a transfer period later the radius is the target
/// perigee within a millimetre.
#[test]
fn a_deorbit_flown_reaches_the_perigee() {
    for (a0, rp, _) in [DEORBIT[0], DEORBIT[2]] {
        let dv = ms(deorbit(a0, rp, MU).expect("a row"));
        let time = hohmann(a0, rp, MU).expect("in the domain").time;
        let end = fly(PointMass { mu: MU }, &burn(&circle(a0, 0.9), -dv), time);
        println!("{a0} -> {rp}: perigee {:.3e} m off", radius(&end) - rp);
        assert!((radius(&end) - rp).abs() < 1e-3);
    }
}
