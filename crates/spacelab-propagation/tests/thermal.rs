//! `thermal` against values that decide. The view factor of a tilted plate against
//! `derivations/thermal_balance.gp`'s quadrature over the sphere's disc at 60 digits, on exact
//! binary64 inputs, the limits `γ = 0, π/2, π` and both regime boundaries among them (G2, G3); the
//! orbit means of the albedo weight against the same script's `intnum` (G2); R1's five radiator
//! areas and the orientation spread of plan 20 §2.3 through the shipped `radiator_area_at` (G5).
//! A regime boundary moved to `γ = ρ` fails the rows (rule 16). The albedo enclosure holds the
//! albedo integrated over the visible cap point by point (rule 13).
//!
//! The view rows are `(γ, ρ, F)`, the albedo rows `(β, altitude, lower mean, upper mean)`.
//! `derivations/thermal_balance.gp`, which `derivations/verify.sh` runs, checks that every row
//! here is what it prints.

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]

use core::f64::consts::{FRAC_PI_2, PI};

use libm::{asin, cos, sin, sqrt};
use spacelab_propagation::power::{PanelAttitude, Shadow, illuminated_cosine};
use spacelab_propagation::thermal::{
    ECSS_ALBEDO, ECSS_EARTH_INFRARED, Exposure, Faces, Node, Radiator, STEFAN_BOLTZMANN,
    ThermalBalance, ThermalError, absorbed_flux, mean_absorbed_flux, plate_view_factor,
    radiator_area, radiator_area_at, thermal_balance,
};

const RE: f64 = 6_378_137.0;
const AU: f64 = 1.495_978_707e11;
const U: f64 = f64::EPSILON / 2.0;

#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "printed by the script and checked verbatim; the doubles nearest pi/2 and pi are samples"
)]
#[rustfmt::skip]
static VIEW: [(f64, f64, f64); 40] = [
    (0.0, 1.269920478163388e0, 9.121726332464136e-1),
    (3e-1, 1.269920478163388e0, 8.714318009220878e-1),
    (3.008758486315087e-1, 1.269920478163388e0, 8.711953681837286e-1),
    (3.008758496315087e-1, 1.269920478163388e0, 8.711953679134e-1),
    (1.2e0, 1.269920478163388e0, 4.916306661523853e-1),
    (1.5707963267948966e0, 1.269920478163388e0, 3.141326437666158e-1),
    (2e0, 1.269920478163388e0, 1.4065135762166547e-1),
    (2.8407158049582844e0, 1.269920478163388e0, 4.309977303827127e-16),
    (2.8407168049582845e0, 1.269920478163388e0, 1.2645260700069397e-41),
    (3.141592653589793e0, 1.269920478163388e0, 0.0),
    (0.0, 1.169648952139146e0, 8.475293620060012e-1),
    (3e-1, 1.169648952139146e0, 8.096757251296779e-1),
    (4.011473746557506e-1, 1.169648952139146e0, 7.802470393407159e-1),
    (4.0114737565575065e-1, 1.169648952139146e0, 7.80247039009777e-1),
    (1.2e0, 1.169648952139146e0, 4.2695907415673606e-1),
    (1.5707963267948966e0, 1.169648952139146e0, 2.578859061249591e-1),
    (2e0, 1.169648952139146e0, 1.0223253136628782e-1),
    (2.7404442789340426e0, 1.169648952139146e0, 3.6864257564971604e-16),
    (2.7404452789340428e0, 1.169648952139146e0, 0.0),
    (3.141592653589793e0, 1.169648952139146e0, 0.0),
    (0.0, 8.652901665210818e-1, 5.795524839869036e-1),
    (3e-1, 8.652901665210818e-1, 5.536676353160724e-1),
    (7.055061602738149e-1, 8.652901665210818e-1, 4.4120371170330314e-1),
    (7.055061612738148e-1, 8.652901665210818e-1, 4.412037113275102e-1),
    (1.2e0, 8.652901665210818e-1, 2.4447219168137793e-1),
    (1.5707963267948966e0, 8.652901665210818e-1, 1.1830283918394376e-1),
    (2e0, 8.652901665210818e-1, 2.5868024087172103e-2),
    (2.436085493315978e0, 8.652901665210818e-1, 2.6014101007090044e-16),
    (2.4360864933159783e0, 8.652901665210818e-1, 1.0130629596115183e-40),
    (3.141592653589793e0, 8.652901665210818e-1, 0.0),
    (0.0, 1.5185216366594964e-1, 2.2882383262598848e-2),
    (3e-1, 1.5185216366594964e-1, 2.1860375688917716e-2),
    (1.418944163128947e0, 1.5185216366594964e-1, 3.4614007476392182e-3),
    (1.418944164128947e0, 1.5185216366594964e-1, 3.4614007250201497e-3),
    (1.2e0, 1.5185216366594964e-1, 8.29160901610994e-3),
    (1.5707963267948966e0, 1.5185216366594964e-1, 7.396371484906931e-4),
    (2e0, 1.5185216366594964e-1, 0.0),
    (1.7226474904608464e0, 1.5185216366594964e-1, 9.391871047632377e-17),
    (1.7226484904608463e0, 1.5185216366594964e-1, 0.0),
    (3.141592653589793e0, 1.5185216366594964e-1, 0.0),
];

#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "printed by the script and checked verbatim; the double nearest pi/2 is a sample"
)]
#[rustfmt::skip]
static ALBEDO: [(f64, f64, f64, f64); 14] = [
    (0.0, 5.5e5, 1.940178690939777e-1, 4.4599906135338907e-1),
    (1e-1, 5.5e5, 1.907021094407284e-1, 4.4565127186819165e-1),
    (4.0114737465575057e-1, 5.5e5, 1.5495648313211752e-1, 4.396353881382998e-1),
    (5e-1, 5.5e5, 1.3715918996101034e-1, 4.3501067784510156e-1),
    (1e0, 5.5e5, 2.6861070325952915e-2, 3.870515925764869e-1),
    (1.4e0, 5.5e5, 0.0, 3.876393348693607e-1),
    (1.5707963267948966e0, 5.5e5, 0.0, 3.904748877892134e-1),
    (0.0, 2e6, 1.1191163042098706e-1, 5.428794717625118e-1),
    (1e-1, 2e6, 1.078287372072215e-1, 5.431176345216321e-1),
    (7.055061602738147e-1, 2e6, 1.8246541208041207e-2, 5.587752295496168e-1),
    (5e-1, 2e6, 5.329361933576371e-2, 5.496706096724558e-1),
    (1e0, 2e6, 0.0, 5.981292867834284e-1),
    (1.4e0, 2e6, 0.0, 6.437105492002422e-1),
    (1.5707963267948966e0, 2e6, 0.0, 6.48419244018171e-1),
];

// The orbit-normal plate's periodic extremes, each arc solved exactly; at a capacity of 1 mJ/K
// or 1 nJ/K the cycle is each arc's equilibrium to 60 digits.
#[expect(
    clippy::unreadable_literal,
    reason = "printed by the script and checked verbatim"
)]
#[rustfmt::skip]
static CYCLE: [(f64, f64, f64, f64); 8] = [
    (3e-1, 2e3, 2.4867965499252693e2, 2.720950371463805e2),
    (3e-1, 2e5, 2.637721257381306e2, 2.6457515699126867e2),
    (6e-1, 2e3, 2.4889581698056028e2, 2.8926318977478155e2),
    (6e-1, 2e5, 2.7647829064823003e2, 2.779684855988692e2),
    (3e-1, 1e-9, 2.484844338874116e2, 2.7209570485531003e2),
    (3e-1, 1e-3, 2.484844338874116e2, 2.7209570485531003e2),
    (6e-1, 1e-9, 2.484844338874116e2, 2.892632837008641e2),
    (6e-1, 1e-3, 2.484844338874116e2, 2.892632837008641e2),
];

// R1 (plan 20 §2.3): the areas a..e for 1 kW at 320 K, and c over d.
#[expect(
    clippy::unreadable_literal,
    reason = "printed by the script and checked verbatim"
)]
#[rustfmt::skip]
const R1_AREAS: [f64; 5] = [1.9786520273007404e0, 2.988109254144794e0, 3.7671801717500375e0, 1.1026733103586066e0, 1.1563781882333752e0];
#[expect(
    clippy::unreadable_literal,
    reason = "printed by the script and checked verbatim"
)]
#[rustfmt::skip]
const R1_SPREAD: f64 = 3.4164064155365215e0;

/// The shipped view factor's worst absolute distance from the rows, and how many miss `8u`.
fn view_misses(view: impl Fn(f64, f64) -> f64) -> (usize, f64) {
    let mut worst = 0.0_f64;
    let mut missed = 0;
    for &(gamma, rho, f) in &VIEW {
        let error = (view(gamma, rho) - f).abs();
        worst = worst.max(error);
        if error > 8.0 * U {
            missed += 1;
        }
    }
    (missed, worst)
}

/// G2, G3: the view factor against the quadrature over the disc at 60 digits, on 40 rows at four
/// altitudes (300 km to GEO): `γ = 0`, `π/2`, `π`, both regime boundaries and a point just inside
/// each.
#[test]
fn the_view_factor_holds_the_60_digit_quadrature() {
    let (missed, worst) =
        view_misses(|gamma, rho| plate_view_factor(gamma, rho).expect("in domain"));
    assert_eq!(missed, 0, "worst {worst:e}");
    std::eprintln!("G2 view factor: worst {worst:e} over {} rows", VIEW.len());
}

/// G3: the limits in closed form, on the shipped function.
#[test]
fn the_view_factor_at_its_limits() {
    for h in [300.0e3, 550.0e3, 2.0e6, 35_786.0e3] {
        let rho = asin(RE / (RE + h));
        let s = sin(rho);
        let f = |gamma: f64| plate_view_factor(gamma, rho).expect("in domain");
        assert_eq!(f(0.0), s * s, "nadir is sin^2 rho");
        assert_eq!(f(PI), 0.0, "zenith is 0");
        let edge = (rho - s * cos(rho)) / PI;
        assert!((f(FRAC_PI_2) - edge).abs() <= 4.0 * U, "edge-on");
        // the boundaries from inside each regime meet: the full view's sin^3 rho and 0
        let lower = FRAC_PI_2 - rho;
        assert!((f(lower) - s * s * s).abs() <= 8.0 * U);
        assert!(f(FRAC_PI_2 + rho) <= 8.0 * U);
    }
}

/// G4: a two-faced plate's front less its back is `sin²ρ cos γ`, on a grid of tilts through all
/// three regimes.
#[test]
fn front_less_back_is_the_signed_view() {
    let mut worst = 0.0_f64;
    for h in [300.0e3, 550.0e3, 2.0e6, 35_786.0e3] {
        let rho = asin(RE / (RE + h));
        for k in 0..=200 {
            let gamma = PI * f64::from(k) / 200.0;
            let front = plate_view_factor(gamma, rho).expect("in domain");
            let back = plate_view_factor(PI - gamma, rho).expect("in domain");
            let s = sin(rho);
            worst = worst.max((front - back - s * s * cos(gamma)).abs());
        }
    }
    assert!(worst <= 8.0 * U, "{worst:e}");
}

/// The full view's `sin²ρ cos γ` wherever the disc's centre is in front: the regime boundaries at
/// `γ = π/2` instead of `π/2 ∓ ρ`, the plate's plane cutting nothing.
fn boundary_at_the_centre(gamma: f64, rho: f64) -> f64 {
    let s = sin(rho);
    (s * s * cos(gamma)).max(0.0)
}

/// Rule 16: regime boundaries at the wrong tilt fail the rows.
#[test]
fn a_regime_boundary_at_the_wrong_tilt_fails_the_rows() {
    let (missed, worst) = view_misses(boundary_at_the_centre);
    assert!(
        missed >= 8,
        "the planted boundary missed only {missed} rows"
    );
    std::eprintln!("rule 16: the boundary at gamma = pi/2 misses {missed} rows, worst {worst:e}");
}

fn exposure(normal: [f64; 3], faces: Faces, beta: f64, altitude: f64) -> Exposure {
    Exposure {
        orbit_radius: RE + altitude,
        body_radius: RE,
        sun_distance: AU,
        beta,
        shadow: Shadow::Cylinder,
        albedo: ECSS_ALBEDO,
        earth_infrared: ECSS_EARTH_INFRARED,
        radiator: Radiator {
            normal,
            faces,
            emittance: 0.85,
            absorptance: 0.2,
            drawn_off: 0.0,
        },
    }
}

/// G2: the orbit means of the albedo weight against `intnum` at 60 digits, read off the shipped
/// mean flux of a nadir plate as the albedo's share, `α a S sin²ρ w̄` with `α = a = 1`.
#[test]
fn the_albedo_weight_means_hold_the_60_digit_integrals() {
    let mut worst = 0.0_f64;
    for &(beta, altitude, lower, upper) in &ALBEDO {
        let mut lit = exposure([-1.0, 0.0, 0.0], Faces::One, beta, altitude);
        lit.radiator.absorptance = 1.0;
        lit.albedo = 1.0;
        lit.earth_infrared = 0.0;
        let dark = Exposure { albedo: 0.0, ..lit };
        let with = mean_absorbed_flux(&lit).expect("in domain");
        let without = mean_absorbed_flux(&dark).expect("in domain");
        let s = RE / (RE + altitude);
        let scale = 1361.0 * s * s;
        for (got, want) in [
            (with.lower - without.lower, lower),
            (with.upper - without.upper, upper),
        ] {
            worst = worst.max((got / scale - want).abs());
        }
    }
    assert!(worst < 4e-15, "{worst:e}");
    std::eprintln!(
        "G2 albedo weight means: worst {worst:e} over {} rows",
        ALBEDO.len()
    );
}

/// R1's case: β = 0 at 550 km, `ε = 0.85`, `α = 0.2`, `a = 0.3`, `E_IR = 237`, 1 kW at 320 K.
fn r1(normal: [f64; 3], faces: Faces, absorptance: f64, u: f64) -> f64 {
    let mut e = exposure(normal, faces, 0.0, 550.0e3);
    e.earth_infrared = 237.0;
    e.radiator.absorptance = absorptance;
    radiator_area_at(&e, 1000.0, 320.0, u)
        .expect("in domain")
        .upper
}

/// G5: R1's five areas and the orientation spread `c/d = 3.416`, through the shipped
/// `radiator_area_at`: (a) one side to deep space with no load, a zenith plate in eclipse; (b) a
/// nadir plate in eclipse; (c) the same over the sub-solar point, the albedo's upper end; (d) a
/// two-faced plate edge-on (along-track normal) in eclipse; (e) the same with the orbit normal at
/// orbit noon, the Sun in its plane.
#[test]
fn r1_radiator_areas() {
    let shipped = [
        r1([1.0, 0.0, 0.0], Faces::One, 0.0, PI),
        r1([-1.0, 0.0, 0.0], Faces::One, 0.2, PI),
        r1([-1.0, 0.0, 0.0], Faces::One, 0.2, 0.0),
        r1([0.0, 1.0, 0.0], Faces::Two, 0.2, PI),
        r1([0.0, 0.0, 1.0], Faces::Two, 0.2, 0.0),
    ];
    let mut worst = 0.0_f64;
    for (got, want) in shipped.iter().zip(R1_AREAS) {
        worst = worst.max((got / want - 1.0).abs());
    }
    let spread = shipped[2] / shipped[3];
    worst = worst.max((spread / R1_SPREAD - 1.0).abs());
    assert!(worst < 16.0 * U, "{worst:e}");
    std::eprintln!("G5 R1: areas {shipped:?}, spread {spread}, worst relative {worst:e}");
}

/// G2: the orbit-periodic extremes of a one-faced plate facing the orbit normal, without albedo,
/// whose heat is constant on the sunlit arc and on the shadow's, against each arc's exact
/// solution matched at 60 digits (`derivations/thermal_balance.gp` (e)): the shooting, the
/// variational slope and the time scale `P/(2π C)` all enter, and on the rows whose node relaxes
/// in under a millisecond the quasi-static enclosure.
#[test]
fn the_periodic_extremes_hold_the_exact_cycle() {
    let mut worst = 0.0_f64;
    for &(beta, capacity, minimum, maximum) in &CYCLE {
        let mut e = exposure([0.0, 0.0, 1.0], Faces::One, beta, 550.0e3);
        e.albedo = 0.0;
        let b = thermal_balance(
            &e,
            &Node {
                area: 1.5,
                capacity,
                internal_heat: 200.0,
                period: 5739.0,
            },
        )
        .expect("in domain");
        for got in [b.minimum.lower, b.minimum.upper] {
            worst = worst.max((got - minimum).abs());
        }
        for got in [b.maximum.lower, b.maximum.upper] {
            worst = worst.max((got - maximum).abs());
        }
    }
    assert!(worst < 1e-10, "{worst:e} K");
    std::eprintln!(
        "G2 periodic extremes: worst {worst:e} K over {} rows",
        CYCLE.len()
    );
}

/// The albedo on the plate, `(a S/π) ∫ max(0, ŝ·p̂) max(0, n̂·ω̂) dΩ` over the Earth's disc, by the
/// midpoint rule on `n × 2n` cells in `(α, φ)` about nadir, `a S = 1`.
#[expect(
    clippy::many_single_char_names,
    reason = "u, r, n, m, d, w, p are the geometry's names: anomaly, radius, cells, normal, range, ray, point"
)]
fn albedo_by_quadrature(normal: [f64; 3], beta: f64, u: f64, r: f64, n: u32) -> f64 {
    let rho = asin(RE / r);
    let sun = [cos(beta) * cos(u), -cos(beta) * sin(u), sin(beta)];
    let length = sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    let m = [normal[0] / length, normal[1] / length, normal[2] / length];
    let (da, dp) = (rho / f64::from(n), PI / f64::from(n));
    let mut total = 0.0;
    for i in 0..n {
        let alpha = (f64::from(i) + 0.5) * da;
        let (sa, ca) = (sin(alpha), cos(alpha));
        let d = r * ca - sqrt(RE * RE - r * r * sa * sa);
        for j in 0..2 * n {
            let phi = (f64::from(j) + 0.5) * dp;
            let w = [-ca, sa * cos(phi), sa * sin(phi)];
            let p = [(r + d * w[0]) / RE, d * w[1] / RE, d * w[2] / RE];
            let lit = (sun[0] * p[0] + sun[1] * p[1] + sun[2] * p[2]).max(0.0);
            let seen = (m[0] * w[0] + m[1] * w[1] + m[2] * w[2]).max(0.0);
            total += lit * seen * sa;
        }
    }
    total * da * dp / PI
}

/// Rule 13: the albedo integrated point by point over the visible cap lies inside the shipped
/// enclosure, for plates in all three regimes, from the sub-solar point to past the terminator.
#[test]
fn the_albedo_lies_inside_its_enclosure() {
    let r = RE + 550.0e3;
    let mut cases = 0;
    let mut refinement = 0.0_f64;
    for normal in [
        [-1.0, 0.0, 0.0],
        [-0.3, 0.8, 0.2],
        [0.0, 1.0, 0.0],
        [0.4, -0.5, 0.7],
    ] {
        for (beta, u) in [(0.0, 0.0), (0.3, 0.9), (-0.6, 1.7), (0.0, 1.9), (1.2, 2.6)] {
            let mut e = exposure(normal, Faces::One, beta, 550.0e3);
            e.radiator.absorptance = 1.0;
            e.albedo = 1.0;
            e.earth_infrared = 0.0;
            e.sun_distance = AU;
            let with = absorbed_flux(&e, u).expect("in domain");
            let without = absorbed_flux(&Exposure { albedo: 0.0, ..e }, u).expect("in domain");
            let (lo, hi) = (
                (with.lower - without.lower) / 1361.0,
                (with.upper - without.upper) / 1361.0,
            );
            let exact = albedo_by_quadrature(normal, beta, u, r, 400);
            let finer = albedo_by_quadrature(normal, beta, u, r, 800);
            refinement = refinement.max((finer - exact).abs());
            let slack = 4e-5;
            assert!(
                lo - slack <= exact && exact <= hi + slack,
                "normal {normal:?}, beta {beta}, u {u}: {lo} <= {exact} <= {hi}"
            );
            cases += 1;
        }
    }
    // the slack is ten times what doubling the grid moves the quadrature
    assert!(10.0 * refinement < 4e-5, "{refinement:e}");
    std::eprintln!("rule 13 albedo: {cases} cases inside; the grid doubled moves {refinement:.1e}");
}

/// The power drawn off the front face leaves its absorbed heat: `η S max(0, n̂·ŝ)` exactly, the
/// cosine of the power budget (Ф31.K).
#[test]
fn the_drawn_off_power_leaves_the_heat() {
    let normal = [0.3, -0.8, 0.5];
    let bare = exposure(normal, Faces::Two, 0.4, 550.0e3);
    let mut array = bare;
    array.radiator.drawn_off = 0.15;
    let half = PI
        * spacelab_propagation::eclipse::eclipse_fraction(RE + 550.0e3, RE, 0.4)
            .expect("in domain");
    for u in [-2.5, -1.0, 0.0, 0.7, 2.0, 3.0] {
        let got = absorbed_flux(&bare, u).expect("in domain").upper
            - absorbed_flux(&array, u).expect("in domain").upper;
        let cosine = illuminated_cosine(PanelAttitude::OrbitFixed { normal }, 0.4, half, u)
            .expect("in domain");
        assert!((got - 0.15 * 1361.0 * cosine).abs() < 1e-12, "u {u}");
    }
}

fn node(area: f64, capacity: f64, internal_heat: f64) -> Node {
    Node {
        area,
        capacity,
        internal_heat,
        period: 5739.0,
    }
}

fn ordered(b: &ThermalBalance) -> bool {
    [
        b.mean_absorbed_flux,
        b.equilibrium,
        b.time_constant,
        b.minimum,
        b.maximum,
    ]
    .iter()
    .all(|e| e.lower <= e.upper)
        && b.minimum.upper <= b.maximum.upper
        && b.minimum.lower <= b.maximum.lower
}

/// G3: with no sunlight and no Earth in view the heat is constant and the periodic solution is the
/// equilibrium `(Q/(ε σ A))^{1/4}` throughout; its time constant is `C/(4 ε σ A T³)`.
#[test]
fn a_constant_load_holds_the_equilibrium() {
    let mut e = exposure([1.0, 0.0, 0.0], Faces::One, 0.3, 550.0e3);
    e.radiator.absorptance = 0.0;
    let b = thermal_balance(&e, &node(2.0, 9.0e3, 400.0)).expect("in domain");
    let k = 0.85 * STEFAN_BOLTZMANN * 2.0;
    let t = sqrt(sqrt(400.0 / k));
    for v in [
        b.equilibrium.lower,
        b.equilibrium.upper,
        b.minimum.lower,
        b.maximum.upper,
    ] {
        assert!((v / t - 1.0).abs() < 1e-12, "{v} against {t}");
    }
    let tau = 9.0e3 / (4.0 * k * t * t * t);
    assert!((b.time_constant.lower / tau - 1.0).abs() < 1e-14);
    assert!(b.iterations <= 2);
}

/// The hot and cold ends are ordered, the orbit-average equilibrium lies between the periodic
/// extremes, and a heavier node swings less about the same mean.
#[test]
fn the_balance_is_ordered_and_a_heavier_node_swings_less() {
    for (normal, faces) in [
        ([-1.0, 0.0, 0.0], Faces::One),
        ([0.0, 1.0, 0.0], Faces::Two),
        ([0.4, -0.5, 0.7], Faces::One),
    ] {
        for shadow in [Shadow::Cylinder, Shadow::Cones] {
            let mut e = exposure(normal, faces, 0.35, 550.0e3);
            e.shadow = shadow;
            e.sun_distance = 1.471e11;
            let light = thermal_balance(&e, &node(1.5, 4.0e3, 300.0)).expect("in domain");
            let heavy = thermal_balance(&e, &node(1.5, 4.0e5, 300.0)).expect("in domain");
            for b in [&light, &heavy] {
                assert!(ordered(b), "{b:?}");
                assert!(b.minimum.lower <= b.equilibrium.lower);
                assert!(b.equilibrium.upper <= b.maximum.upper);
            }
            assert_eq!(light.equilibrium, heavy.equilibrium);
            assert!(
                heavy.maximum.upper - heavy.minimum.upper
                    < light.maximum.upper - light.minimum.upper
            );
            assert!(
                light.iterations <= 12 && heavy.iterations <= 12,
                "{light:?} {heavy:?}"
            );
        }
    }
}

fn quick_node(
    beta: f64,
    capacity: f64,
    internal_heat: f64,
    earth_infrared: f64,
) -> Result<ThermalBalance, ThermalError> {
    let mut e = exposure([0.0, 0.0, 1.0], Faces::One, beta, 7_078_137.0 - RE);
    e.shadow = Shadow::Cones;
    e.sun_distance = 1.471e11;
    e.albedo = 0.35;
    e.earth_infrared = earth_infrared;
    thermal_balance(
        &e,
        &Node {
            area: 0.5,
            capacity,
            internal_heat,
            period: 5933.0,
        },
    )
}

/// A node that relaxes in well under a second on a 99-minute orbit is answered, quickly, and its
/// answer is the quasi-static limit: 1 mJ/K and 1 nJ/K agree to far below a kelvin.
#[test]
fn a_node_far_quicker_than_its_orbit_is_answered() {
    let milli = quick_node(1.309, 1e-3, 60.0, 260.0).expect("in domain");
    let nano = quick_node(1.309, 1e-9, 60.0, 260.0).expect("in domain");
    for b in [&milli, &nano] {
        assert!(ordered(b), "{b:?}");
        assert!(b.minimum.lower <= b.equilibrium.lower);
        assert!(b.equilibrium.upper <= b.maximum.upper);
    }
    for (m, n) in [(milli.minimum, nano.minimum), (milli.maximum, nano.maximum)] {
        assert!(
            (m.lower - n.lower).abs() < 1e-3 && (m.upper - n.upper).abs() < 1e-3,
            "{m:?} {n:?}"
        );
    }
}

/// A node with nothing to hold it above 0 K in the shadow, too quick for the shooting to follow,
/// is refused by type within a bounded amount of work, not left to run.
#[test]
fn a_node_the_shooting_cannot_afford_is_refused_by_type() {
    let refused = quick_node(0.3, 1e-3, 0.0, 0.0);
    assert!(
        matches!(refused, Err(ThermalError::Integration(_))),
        "{refused:?}"
    );
}

/// The areas: the orbit average needs less than the instant over the sub-solar point, the
/// sufficient area more than both, and a temperature held at the orbit-average area is the
/// required one.
#[test]
fn the_radiator_area_brackets_the_need() {
    let e = exposure([-1.0, 0.0, 0.0], Faces::One, 0.2, 550.0e3);
    let area = radiator_area(&e, 1000.0, 320.0).expect("in domain");
    let noon = radiator_area_at(&e, 1000.0, 320.0, 0.0).expect("in domain");
    let sufficient = area.sufficient.expect("finite");
    assert!(area.orbit_average.lower <= area.orbit_average.upper);
    assert!(area.orbit_average.upper < noon.upper && noon.upper <= sufficient);
    let held =
        thermal_balance(&e, &node(area.orbit_average.upper, 1.0e4, 1000.0)).expect("in domain");
    assert!((held.equilibrium.upper / 320.0 - 1.0).abs() < 1e-14);
    let worst = thermal_balance(&e, &node(sufficient, 1.0e4, 1000.0)).expect("in domain");
    assert!(worst.maximum.upper <= 320.0);
}

/// S2: every input outside its domain is refused by name.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one refusal per domain, listed rather than tabulated so each names its error"
)]
fn out_of_domain_input_is_refused() {
    let rho = 1.0;
    assert_eq!(
        plate_view_factor(-0.1, rho),
        Err(ThermalError::BadNadirAngle)
    );
    assert_eq!(
        plate_view_factor(3.2, rho),
        Err(ThermalError::BadNadirAngle)
    );
    assert_eq!(
        plate_view_factor(f64::NAN, rho),
        Err(ThermalError::BadNadirAngle)
    );
    for bad in [0.0, -0.1, FRAC_PI_2, f64::INFINITY] {
        assert_eq!(
            plate_view_factor(0.3, bad),
            Err(ThermalError::BadAngularRadius)
        );
    }
    let good = exposure([-1.0, 0.0, 0.0], Faces::One, 0.2, 550.0e3);
    let refused = |e: Exposure| absorbed_flux(&e, 0.0).err();
    assert_eq!(
        refused(Exposure {
            orbit_radius: RE,
            ..good
        }),
        Some(ThermalError::BadOrbit)
    );
    assert_eq!(
        refused(Exposure {
            body_radius: 0.0,
            ..good
        }),
        Some(ThermalError::BadOrbit)
    );
    assert_eq!(
        refused(Exposure {
            albedo: 1.1,
            ..good
        }),
        Some(ThermalError::BadEnvironment)
    );
    assert_eq!(
        refused(Exposure {
            earth_infrared: -1.0,
            ..good
        }),
        Some(ThermalError::BadEnvironment)
    );
    for radiator in [
        Radiator {
            emittance: 0.0,
            ..good.radiator
        },
        Radiator {
            emittance: 1.1,
            ..good.radiator
        },
        Radiator {
            absorptance: -0.1,
            ..good.radiator
        },
        Radiator {
            drawn_off: 0.3,
            ..good.radiator
        },
    ] {
        assert_eq!(
            refused(Exposure { radiator, ..good }),
            Some(ThermalError::BadRadiator)
        );
    }
    assert!(matches!(
        refused(Exposure { beta: 2.0, ..good }),
        Some(ThermalError::Power(_))
    ));
    assert!(matches!(
        refused(Exposure {
            radiator: Radiator {
                normal: [0.0; 3],
                ..good.radiator
            },
            ..good
        }),
        Some(ThermalError::Power(_))
    ));
    assert_eq!(
        absorbed_flux(&good, f64::NAN),
        Err(ThermalError::BadAnomaly)
    );
    for n in [
        node(0.0, 1.0, 1.0),
        node(1.0, -1.0, 1.0),
        node(1.0, 1.0, -1.0),
        Node {
            period: 0.0,
            ..node(1.0, 1.0, 1.0)
        },
    ] {
        assert_eq!(thermal_balance(&good, &n), Err(ThermalError::BadNode));
    }
    let mut dark = good;
    dark.radiator.normal = [1.0, 0.0, 0.0];
    dark.radiator.absorptance = 0.0;
    assert_eq!(
        thermal_balance(&dark, &node(1.0, 1.0, 0.0)),
        Err(ThermalError::NoHeat)
    );
    assert_eq!(
        radiator_area(&good, 0.0, 300.0),
        Err(ThermalError::BadRequirement)
    );
    assert_eq!(
        radiator_area(&good, 100.0, f64::NAN),
        Err(ThermalError::BadRequirement)
    );
    assert_eq!(radiator_area(&good, 100.0, 50.0), Err(ThermalError::NoArea));
}
