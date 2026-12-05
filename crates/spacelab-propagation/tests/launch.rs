//! `launch` against values that decide. The triangle against `derivations/launch_injection.gp`'s
//! 60-digit values on exact binary64 inputs, there taken from the root of `sin u sin i = sin φ` on
//! each pass and the direction of motion of the rotated orbit, not from the closed forms; the special
//! cases in closed form; the site and the azimuth against the orbit rebuilt from the returned node;
//! the local time against the tree's mean Sun; the first-order maps against the exact node rate, the
//! exact decay integral and the tree's own `lifetime`, by Monte Carlo within the sampling error.
//!
//! The launch sites, each a geodetic position read at the source cited beside it and turned into the
//! geocentric latitude on the WGS 84 ellipsoid surface, `tan φ' = (1 − f)² tan φ`:
//!
//! * Kennedy LC-39A, 28°36′30″N 80°36′16″W: Wikipedia, "Kennedy Space Center Launch Complex 39A",
//!   read 2026-11-25.
//! * Baikonur Site 31/6, 45°59′46″N 63°33′51″E: Wikipedia, "Baikonur Cosmodrome Site 31", read
//!   2026-11-25.
//! * Kourou ELA-3, 5°13′56″N 52°46′32″W: Arianespace, *Ariane 5 User's Manual*, Issue 5 Revision 2
//!   (October 2016), Figure 6.1.2.a.
//! * Vandenberg SLC-4, 34°37′59″N 120°36′47″W: Wikipedia, "Vandenberg Space Launch Complex 4", read
//!   2026-11-25 (the complex; SLC-4E is within it).
//! * Māhia LC-1, 39°15′39″S 177°51′57″E: Wikipedia, "Rocket Lab Launch Complex 1", read 2026-11-25.
//!
//! `derivations/launch_injection.gp`, which `derivations/verify.sh` runs, checks that every row here
//! is what it prints.

#![expect(
    clippy::expect_used,
    reason = "a refused input in a test is a failed test"
)]

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use spacelab_core::time::{Epoch, Ut1};
use spacelab_propagation::dsst::drag::{Atmosphere, DsstAtmosphericDrag};
use spacelab_propagation::dsst::zonal::DsstZonal;
use spacelab_propagation::launch::{
    J2Field, LaunchError, MeanOrbit, Pass, ground_relative, launch_azimuth, launch_geometry,
    launch_plane, lifetime_map, local_time_map, reachable_inclinations,
};
use spacelab_propagation::lifetime::{DecayModel, Frozen, Lifetime, lifetime};

const RE: f64 = 6_378_137.0;
const MU: f64 = 3.986_004_418e14;
/// EGM2008's `J₂`, the value the bridges' tests use.
const J2: f64 = 1.082_626_68e-3;
/// The WGS 84 flattening.
const WGS84_F: f64 = 1.0 / 298.257_223_563;
/// The Earth's rotation rate (IERS), rad/s.
const OMEGA: f64 = 7.292_115e-5;
const DEG: f64 = PI / 180.0;
const YEAR: f64 = 365.25 * 86_400.0;

/// `(φ, i, Az ascending, Az descending, Δα ascending, Δα descending, u ascending)`.
type AzimuthRow = (f64, f64, f64, f64, f64, f64, f64);

#[expect(
    clippy::unreadable_literal,
    clippy::approx_constant,
    reason = "printed by the script and checked verbatim; a polar orbit's azimuth is within an ulp \
              of pi, and its inclination is the double nearest pi/2"
)]
#[rustfmt::skip]
const AZIMUTH: [AzimuthRow; 30] = [
    (4.964912285054373e-1, 4.9741883681838395e-1, 1.5390785404567633e0, 1.60251411313303e0, 1.504286259919887e0, 1.6373063936699064e0, 1.5123265243815316e0),
    (4.964912285054373e-1, 9.012880257298718e-1, 7.83582717193836e-1, 2.3580099363959572e0, 4.4313574570991116e-1, 2.698456907879882e0, 6.528873807648546e-1),
    (4.964912285054373e-1, 1.5707963267948966e0, 6.964081745844753e-17, 3.141592653589793e0, 3.3172940774465043e-17, 3.141592653589793e0, 4.964912285054373e-1),
    (4.964912285054373e-1, 1.699950691442477e0, 6.1361744225052295e0, 3.2886035382641503e0, -7.041990733412834e-2, -3.071172746255665e0, 5.010469545561198e-1),
    (4.964912285054373e-1, 4.9649122950543734e-1, 1.570763410074187e0, 1.5708292435156062e0, 1.57072722386697e0, 1.570865429722823e0, 1.570735567399351e0),
    (4.964912285054373e-1, 2.645101424084356e0, 4.71242189710376e0, 4.712356063665619e0, -1.5707272238704106e0, -1.5708654297193825e0, 1.5707355674023762e0),
    (7.994268013811501e-1, 9.012880257298718e-1, 1.0978666780485198e0, 2.0437259755412733e0, 9.50967089347e-1, 2.190625564242793e0, 1.153868843995931e0),
    (7.994268013811501e-1, 1.106538745764405e0, 6.974959706551148e-1, 2.4440966829346786e0, 5.410235039709048e-1, 2.6005691496188885e0, 9.303457040678892e-1),
    (7.994268013811501e-1, 1.7034413499464656e0, 6.092309509986149e0, 3.3324684507832307e0, -1.3766001624959406e-1, -3.003932637340199e0, 8.085845721010652e-1),
    (7.994268013811501e-1, 2.309070600388498e0, 4.976129801460552e0, 4.448648159308828e0, -1.2105928285803633e0, -1.93099982500943e0, 1.3225448711000178e0),
    (7.994268013811501e-1, 7.9942680238115e-1, 1.5707509735514245e0, 1.5708416800383687e0, 1.570733068792855e0, 1.5708595847969384e0, 1.5707522285168098e0),
    (7.994268013811501e-1, 2.342165851208643e0, 4.712434333628422e0, 4.7123436271409584e0, -1.570733068792493e0, -1.5708595847973004e0, 1.5707522285165576e0),
    (9.071153674750106e-2, 1.0471975511965978e-1, 1.5184018674640947e0, 1.6231907861256987e0, 1.0460233360393996e0, 2.0955693175503938e0, 1.048401900906377e0),
    (9.071153674750106e-2, 4.9741883681838395e-1, 1.081035215735849e0, 2.0605574378539444e0, 1.683233488047574e-1, 2.973269304785036e0, 1.9100636178243466e-1),
    (9.071153674750106e-2, 1.710422666954443e0, 6.142978728226566e0, 3.2817992325428134e0, -1.278410663596796e-2, -3.128808546953825e0, 9.160550068389409e-2),
    (9.071153674750106e-2, 3.045599544730105e0, 4.743834296085086e0, 4.6809436646842935e0, -1.236580538825629e0, -1.9050121147641643e0, 1.2380078614435692e0),
    (9.071153674750106e-2, 9.071153774750106e-2, 1.5707828389360592e0, 1.5708098146537341e0, 1.570647433118781e0, 1.5709452204710124e0, 1.5706480452908156e0),
    (9.071153674750106e-2, 3.050881115842292e0, 4.712402468243698e0, 4.712375492525681e0, -1.570647433116896e0, -1.5709452204728973e0, 1.5706480452889382e0),
    (6.013236680015831e-1, 1.2217304763960306e0, 4.2769800253720985e-1, 2.713894651052583e0, 2.523842088729568e-1, 2.8892084447168362e0, 6.460560914235998e-1),
    (6.013236680015831e-1, 1.5707963267948966e0, 7.42581478413647e-17, 3.141592653589793e0, 4.201039233541308e-17, 3.141592653589793e0, 6.013236680015831e-1),
    (6.013236680015831e-1, 1.699950691442477e0, 6.126349159645325e0, 3.298428801124055e0, -8.922480477780233e-2, -3.0523678488119907e0, 6.070973921969104e-1),
    (6.013236680015831e-1, 2.443460952792061e0, 5.091475089600679e0, 4.3333028711687005e0, -9.573005853144937e-1, -2.1842920682752993e0, 1.076128726543133e0),
    (6.013236680015831e-1, 6.013236690015831e-1, 1.5707592840694644e0, 1.570833369520329e0, 1.5707308495635257e0, 1.5708618040262674e0, 1.5707423350888496e0),
    (6.013236680015831e-1, 2.5402689845882103e0, 4.712426023108278e0, 4.712351937661102e0, -1.570730849566786e0, -1.5708618040230073e0, 1.5707423350915377e0),
    (-6.819417559822942e-1, 7.853981633974483e-1, 1.1452393396610467e0, 1.9963533139287464e0, -9.473616032869502e-1, -2.194231050302843e0, -1.100383402062543e0),
    (-6.819417559822942e-1, 1.7016960206944713e0, 6.114255017787876e0, 3.3105229429815037e0, 1.0709033584130376e-1, 3.0345023177484896e0, -6.8896751432071e-1),
    (-6.819417559822942e-1, 2.0943951023931957e0, 5.583418683300637e0, 3.8413592774687424e0, 4.878615190072192e-1, 2.653731134582574e0, -8.151226364149131e-1),
    (-6.819417559822942e-1, 2.443460952792061e0, 4.875509878663139e0, 4.549268082106241e0, 1.3153811313705985e0, 1.8262115222191946e0, -1.3733736827731096e0),
    (-6.819417559822942e-1, 6.819417569822942e-1, 1.5707560309404618e0, 1.5708366226493315e0, -1.570732395736522e0, -1.570860257853271e0, -1.570746693899136e0),
    (-6.819417559822942e-1, 2.459650896607499e0, 4.712429276243829e0, 4.7123486845255504e0, 1.5707323957290584e0, 1.5708602578607347e0, -1.5707466938933417e0),
];

#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const SITES: [(&str, f64, f64); 5] = [
    ("kennedy_lc39a", 4.964912285054373e-1, -1.4068129472964073e0),
    ("baikonur_31", 7.994268013811501e-1, 1.1094039946197622e0),
    ("kourou_ela3", 9.071153674750106e-2, -9.211072090136296e-1),
    ("vandenberg_slc4", 6.013236680015831e-1, -2.1050949403352828e0),
    ("mahia_lc1", -6.819417559822942e-1, 3.1043444184701476e0),
];

/// `(φ, λ, i, UT1 ns since J2000, local time ascending, local time descending)`.
type LocalTimeRow = (f64, f64, f64, i128, f64, f64);

#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const LOCAL_TIME: [LocalTimeRow; 4] = [
    (6.013236680015831e-1, -2.1050949403352828e0, 1.699950691442477e0, 845145000000000000, 2.279994327907275e1, 1.0118315980186512e1),
    (7.994268013811501e-1, 1.1094039946197622e0, 9.012880257298718e-1, 848287545678901234, 1.6034539649758997e1, 1.129939307314878e1),
    (-6.819417559822942e-1, 3.1043444184701476e0, 1.7016960206944713e0, 851812200000000001, 2.194866727086615e1, 1.0766777173578852e1),
    (9.071153674750106e-2, -9.211072090136296e-1, 1.0471975511965978e-1, 0, 4.486114801146146e0, 4.771444581131135e-1),
];

/// `(a, e, i, t, ∂ local time / ∂(a, e, i, Ω))`.
type MapRow = (f64, f64, f64, f64, [f64; 4]);

#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const LOCAL_TIME_MAP: [MapRow; 3] = [
    (7.078137e6, 0.0, 1.7136689793631525e0, 3.15576e7, [-1.1864930351143948e-5, 0.0, 1.6680068260538783e2, 3.819718634205488e0]),
    (7.078137e6, 1e-3, 1.7136689793631525e0, 3.15576e7, [-1.1864954081040245e-5, 9.597926224704735e-2, 1.6680101620725344e2, 3.819718634205488e0]),
    (6.928137e6, 0.0, 9.012880257298718e-1, 3.15576e7, [5.694662223270052e-5, 0.0, 1.4242644138685608e2, 3.819718634205488e0]),
];

#[expect(clippy::unreadable_literal, reason = "printed by the script and checked verbatim")]
#[rustfmt::skip]
const LIFETIME_MAP: [(f64, f64, f64, f64); 2] = [
    (6.878137e6, 2e-12, 4.4e-2, 2.170266311515216e2),
    (6.678137e6, 5e-11, 1e-2, 3.8764433863591044e1),
];

fn field() -> J2Field {
    J2Field {
        mu: MU,
        radius: RE,
        j2: J2,
    }
}

/// The geocentric latitude of a geodetic one on the WGS 84 surface.
fn geocentric(geodetic_degrees: f64) -> f64 {
    let squeeze = (1.0 - WGS84_F) * (1.0 - WGS84_F);
    libm::atan(squeeze * libm::tan(geodetic_degrees * DEG))
}

fn dms(degrees: f64, minutes: f64, seconds: f64) -> f64 {
    degrees + minutes / 60.0 + seconds / 3600.0
}

/// The difference of two angles, reduced into `(−π, π]`.
fn angle_gap(a: f64, b: f64) -> f64 {
    let d = libm::remainder(a - b, TAU);
    d.abs()
}

/// A reproducible stream of uniform `[0, 1)` draws (`SplitMix64`).
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        #[expect(clippy::cast_precision_loss, reason = "53 bits, exact")]
        let x = (z >> 11) as f64 / (1_u64 << 53) as f64;
        x
    }

    /// A standard normal draw, by Box–Muller.
    fn normal(&mut self) -> f64 {
        let u = 1.0 - self.uniform();
        let v = self.uniform();
        libm::sqrt(-2.0 * libm::log(u)) * libm::cos(TAU * v)
    }
}

/// (T3 leg 3) The azimuth, the node offset and the argument of latitude on both passes are the
/// 60-digit values of the triangle on the same doubles, at five cited sites and four inclinations
/// each, the polar orbit included, and both tangencies approached to `10⁻⁹` rad at each site.
#[test]
fn the_triangle_is_the_sixty_digit_triangle() {
    let mut worst = 0.0_f64;
    for (lat, inc, az_up, az_down, off_up, off_down, u_up) in AZIMUTH {
        let up = launch_geometry(lat, inc, Pass::Ascending).expect("a reachable row");
        let down = launch_geometry(lat, inc, Pass::Descending).expect("a reachable row");
        for (got, want, what) in [
            (up.azimuth, az_up, "ascending azimuth"),
            (down.azimuth, az_down, "descending azimuth"),
            (up.node_offset, off_up, "ascending offset"),
            (down.node_offset, off_down, "descending offset"),
            (
                up.argument_of_latitude,
                u_up,
                "ascending argument of latitude",
            ),
        ] {
            let gap = angle_gap(got, want);
            assert!(
                gap <= 2.0e-15,
                "{what} at phi = {lat}, i = {inc}: {got} against {want} ({gap:.2e} rad)"
            );
            worst = worst.max(gap);
        }
        assert_eq!(launch_azimuth(lat, inc, Pass::Ascending), Ok(up.azimuth));
        assert_eq!(launch_azimuth(lat, inc, Pass::Descending), Ok(down.azimuth));
    }
    println!("triangle against 60 digits: worst {worst:.2e} rad");
}

/// The site rows are the cited geodetic coordinates turned geocentric: the `f64` route here lands
/// within a few ulps of the 60-digit doubles the rows carry.
#[test]
fn the_sites_are_their_cited_coordinates() {
    let cited = [
        (
            "kennedy_lc39a",
            dms(28.0, 36.0, 30.0),
            -dms(80.0, 36.0, 16.0),
        ),
        ("baikonur_31", dms(45.0, 59.0, 46.0), dms(63.0, 33.0, 51.0)),
        ("kourou_ela3", dms(5.0, 13.0, 56.0), -dms(52.0, 46.0, 32.0)),
        (
            "vandenberg_slc4",
            dms(34.0, 37.0, 59.0),
            -dms(120.0, 36.0, 47.0),
        ),
        ("mahia_lc1", -dms(39.0, 15.0, 39.0), dms(177.0, 51.0, 57.0)),
    ];
    for ((name, lat, lon), (row_name, row_lat, row_lon)) in cited.into_iter().zip(SITES) {
        assert_eq!(name, row_name);
        assert!(
            (geocentric(lat) - row_lat).abs() <= 4.0e-16,
            "{name}: latitude"
        );
        assert!((lon * DEG - row_lon).abs() <= 8.0e-16, "{name}: longitude");
        // The geocentric latitude is the least inclination the site reaches.
        let [low, high] = reachable_inclinations(row_lat).expect("not a pole");
        assert_eq!(low, row_lat.abs());
        assert!((high - (PI - row_lat.abs())).abs() <= 4.5e-16);
    }
}

/// (G3) From the equator the equatorial orbit is launched due east, and the retrograde one due
/// west, on both passes.
#[test]
fn an_equatorial_site_launches_due_east_onto_the_equator() {
    for pass in [Pass::Ascending, Pass::Descending] {
        assert_eq!(launch_azimuth(0.0, 0.0, pass), Ok(FRAC_PI_2));
        assert_eq!(launch_azimuth(0.0, PI, pass), Ok(3.0 * FRAC_PI_2));
    }
    // From the equator every inclination is reachable.
    assert_eq!(reachable_inclinations(0.0), Ok([0.0, PI]));
}

/// (G3) A polar orbit is launched due north on the northbound pass and due south on the other, from
/// every latitude: `cos i` of the double nearest `π/2` is `6.1e-17`, so the azimuth is
/// `6.1e-17/cos φ` east of north and as far west of south.
#[test]
fn a_polar_orbit_is_launched_due_north_or_due_south() {
    for lat in [0.0, 0.3, -0.7, 1.2, 1.5, -1.57] {
        let up = launch_azimuth(lat, FRAC_PI_2, Pass::Ascending).expect("polar reaches all");
        let down = launch_azimuth(lat, FRAC_PI_2, Pass::Descending).expect("polar reaches all");
        let tiny = libm::cos(FRAC_PI_2) / libm::cos(lat);
        assert!(up.abs() <= 1.01 * tiny, "phi = {lat}: {up}");
        assert!((down - (PI - tiny)).abs() <= 4.5e-16, "phi = {lat}: {down}");
    }
}

/// (G3) Kennedy at 28.5°: the least inclination is 28.5°, reached due east on both passes; the
/// double below it is not reachable; and every reachable inclination is at least the latitude.
#[test]
fn kennedy_at_twenty_eight_and_a_half_degrees_reaches_no_lower() {
    let lat = 28.5 * DEG;
    let [low, high] = reachable_inclinations(lat).expect("not a pole");
    assert_eq!(low, lat);
    assert!((high - 151.5 * DEG).abs() <= 4.5e-16);
    for pass in [Pass::Ascending, Pass::Descending] {
        assert_eq!(launch_azimuth(lat, lat, pass), Ok(FRAC_PI_2));
        assert_eq!(launch_azimuth(-lat, lat, pass), Ok(FRAC_PI_2));
        assert_eq!(
            launch_azimuth(lat, lat.next_down(), pass),
            Err(LaunchError::Unreachable {
                minimum: low,
                maximum: high
            })
        );
    }
    // The ISS from Kennedy, and the textbook relation sin Az cos phi = cos i.
    let az = launch_azimuth(lat, 51.64 * DEG, Pass::Ascending).expect("reachable");
    assert!((libm::sin(az) * libm::cos(lat) - libm::cos(51.64 * DEG)).abs() <= 2.0e-16);
}

/// (S2, rule 13) Over random latitudes and inclinations the verdict accepts exactly the range
/// `reachable_inclinations` returns: its upper end is accepted and the next double refused, and an
/// unreachable inclination is refused with the range.
#[test]
fn the_verdict_accepts_exactly_the_returned_range() {
    let mut draws = Draws(0x0f31_0a5e);
    for _ in 0..20_000 {
        let lat = (draws.uniform() - 0.5) * PI * 0.999;
        let inc = draws.uniform() * PI;
        let [low, high] = reachable_inclinations(lat).expect("not a pole");
        assert_eq!(low, lat.abs());
        let got = launch_azimuth(lat, inc, Pass::Ascending);
        if (low..=high).contains(&inc) {
            assert!(got.is_ok(), "phi = {lat}, i = {inc}: {got:?}");
        } else {
            assert_eq!(
                got,
                Err(LaunchError::Unreachable {
                    minimum: low,
                    maximum: high
                })
            );
        }
        assert!(launch_azimuth(lat, high, Pass::Descending).is_ok());
        if high < PI {
            assert!(launch_azimuth(lat, high.next_up(), Pass::Descending).is_err());
        }
    }
}

/// (Rule 13) The retrograde edge `i + |φ| ≤ π` is decided on the exact sum against `PI`, the double
/// below `π`. `PI + 2e-16` exceeds `π` (by 7.8e-17), and the rounded sum `PI + 2e-16` is `PI`: a test
/// on the rounded sum would accept an orbit no direct ascent reaches. `PI + 1e-16` is below `π` and
/// is refused too: the band `(PI, π]`, 1.2e-16 rad wide, is the side the verdict errs on.
#[test]
fn the_retrograde_edge_errs_on_the_refusing_side() {
    assert_eq!(PI + 2.0e-16, PI, "the rounded sum hides the excess");
    assert!(launch_azimuth(2.0e-16, PI, Pass::Ascending).is_err());
    assert!(launch_azimuth(-2.0e-16, PI, Pass::Descending).is_err());
    assert!(launch_azimuth(1.0e-16, PI, Pass::Ascending).is_err());
    let [_, high] = reachable_inclinations(2.0e-16).expect("not a pole");
    assert_eq!(high, PI.next_down());
    assert!(launch_azimuth(2.0e-16, high, Pass::Ascending).is_ok());
}

/// (S1) The site is on the orbit the returned node and argument of latitude define, and the orbit
/// moves there at the returned azimuth: the point and its direction of motion from the rotation
/// matrices, the azimuth from the local north and east.
#[test]
fn the_site_is_on_the_orbit_and_moves_at_the_azimuth() {
    let mut draws = Draws(0x51_7e);
    let mut worst = [0.0_f64; 2];
    for k in 0..20_000 {
        let lat = (draws.uniform() - 0.5) * PI * 0.99;
        let low = lat.abs();
        let inc = low + draws.uniform() * (PI - 2.0 * low);
        let site_ra = draws.uniform() * TAU;
        let pass = if k % 2 == 0 {
            Pass::Ascending
        } else {
            Pass::Descending
        };
        let g = launch_geometry(lat, inc, pass).expect("inside the range");
        let raan = site_ra - g.node_offset;
        let (so, co) = libm::sincos(raan);
        let (si, ci) = libm::sincos(inc);
        let (su, cu) = libm::sincos(g.argument_of_latitude);
        let point = [co * cu - so * su * ci, so * cu + co * su * ci, su * si];
        let motion = [-co * su - so * cu * ci, -so * su + co * cu * ci, cu * si];
        let (sa, ca) = libm::sincos(site_ra);
        let (sf, cf) = libm::sincos(lat);
        let site = [cf * ca, cf * sa, sf];
        let east = [-sa, ca, 0.0];
        let north = [-sf * ca, -sf * sa, cf];
        let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let miss = (0..3)
            .map(|j| (point[j] - site[j]).abs())
            .fold(0.0, f64::max);
        let az = libm::atan2(dot(motion, east), dot(motion, north));
        worst[0] = worst[0].max(miss);
        worst[1] = worst[1].max(angle_gap(az, g.azimuth));
    }
    assert!(
        worst[0] <= 2.5e-15,
        "the orbit misses the site by {:.2e}",
        worst[0]
    );
    assert!(
        worst[1] <= 1.0e-14,
        "the azimuth is off by {:.2e} rad",
        worst[1]
    );
    println!(
        "site on the orbit: {:.2e}; azimuth from the motion: {:.2e} rad",
        worst[0], worst[1]
    );
}

/// (G3, S1) Over the ground: from the equator due east the speed falls by `ω R`; the azimuth and
/// speed are those of `v_I − ω × r` built from vectors; a polar launch turns west of north.
#[test]
fn the_ground_relative_velocity_subtracts_the_sites_motion() {
    let v = 7_800.0;
    let g = ground_relative(FRAC_PI_2, v, 0.0, RE, OMEGA).expect("well formed");
    assert_eq!(g.azimuth, FRAC_PI_2);
    assert!((g.speed - (v - OMEGA * RE)).abs() <= 1.0e-12);
    let polar = ground_relative(0.0, v, 0.5, RE, OMEGA).expect("well formed");
    assert!(
        polar.azimuth > 1.5 * PI,
        "a polar launch over the ground heads west of north"
    );
    let mut draws = Draws(0x9_70);
    let mut worst = [0.0_f64; 2];
    for _ in 0..2_000 {
        let az = draws.uniform() * TAU;
        let lat = (draws.uniform() - 0.5) * 3.0;
        let lon = draws.uniform() * TAU;
        let r = RE + draws.uniform() * 1.0e6;
        let speed = 7_000.0 + 1_000.0 * draws.uniform();
        let (sf, cf) = libm::sincos(lat);
        let (sl, cl) = libm::sincos(lon);
        let east = [-sl, cl, 0.0];
        let north = [-sf * cl, -sf * sl, cf];
        let site = [r * cf * cl, r * cf * sl, r * sf];
        let (sa, ca) = libm::sincos(az);
        let wr = [-OMEGA * site[1], OMEGA * site[0], 0.0];
        let rel: [f64; 3] =
            core::array::from_fn(|j| speed * (sa * east[j] + ca * north[j]) - wr[j]);
        let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let want_az = libm::atan2(dot(rel, east), dot(rel, north));
        let want_speed = libm::sqrt(dot(rel, rel));
        let got = ground_relative(az, speed, lat, r, OMEGA).expect("well formed");
        worst[0] = worst[0].max(angle_gap(got.azimuth, want_az));
        worst[1] = worst[1].max((got.speed - want_speed).abs() / want_speed);
    }
    assert!(worst[0] <= 1.0e-14 && worst[1] <= 1.0e-14, "{worst:?}");
}

/// (T3 leg 3) The local time of the node from the launch instant is the 60-digit
/// `12 h + 24 h·f + (λ − Δα)·12/π` on the same doubles, for both passes.
#[test]
fn the_local_time_is_the_sixty_digit_local_time() {
    let mut worst = 0.0_f64;
    for (lat, lon, inc, ns, up, down) in LOCAL_TIME {
        let ut1 = Epoch::<Ut1>::from_ns_since_j2000(ns).expect("a row inside the range");
        for (pass, want) in [(Pass::Ascending, up), (Pass::Descending, down)] {
            let plane = launch_plane(ut1, lat, lon, inc, pass).expect("a reachable row");
            let gap = (plane.local_time - want).abs();
            assert!(
                gap <= 1.0e-13,
                "{pass:?} at {ns}: {} h against {want} h",
                plane.local_time
            );
            worst = worst.max(gap);
        }
    }
    println!("local time against 60 digits: worst {worst:.2e} h");
}

/// (S1) The local time is the node's hour angle from the tree's mean Sun: `Ω` from `launch_plane`
/// minus `AnalyticSun`'s mean longitude `280.460° + 36000.771° T` (`ephemeris.rs`), in hours, is the
/// returned local time to within `0.47 s` over a century either side of J2000
/// (`derivations/launch_injection.mac` §5), here with `T` from UT1 on both sides.
#[test]
fn the_local_time_is_the_hour_angle_from_the_trees_mean_sun() {
    let mut draws = Draws(0x1_7a);
    let mut worst = 0.0_f64;
    for _ in 0..5_000 {
        let days = (draws.uniform() - 0.5) * 2.0 * 36_524.0;
        let ut1 = Epoch::<Ut1>::from_days_since_j2000(days).expect("finite");
        let lat = (draws.uniform() - 0.5) * 2.4;
        let lon = (draws.uniform() - 0.5) * TAU;
        let inc = lat.abs() + draws.uniform() * (PI - 2.0 * lat.abs());
        if inc == 0.0 {
            continue;
        }
        let plane = launch_plane(ut1, lat, lon, inc, Pass::Ascending).expect("inside the range");
        let t = ut1.julian_centuries();
        let mean_sun = (280.460 + 36_000.771 * t) * DEG;
        let hours = 12.0 + libm::remainder(plane.raan - mean_sun, TAU) * 12.0 / PI;
        let gap = libm::remainder(hours - plane.local_time, 24.0).abs() * 3600.0;
        worst = worst.max(gap);
    }
    // The bound plus the round-off of a 36 000-degree mean longitude a century out.
    assert!(
        worst <= 0.4687 + 0.01,
        "the two mean Suns differ by {worst:.4} s"
    );
    println!("local time from the tree's mean Sun: worst {worst:.4} s");
}

/// (G3) A polar orbit's node is in the site's meridian on the northbound pass and opposite it on the
/// southbound one, so its local time is the site's mean time, or twelve hours from it: from
/// Vandenberg at 10:30 local mean time on 2026-06-01, the ascending node is at 10:30 or 22:30.
#[test]
fn a_polar_orbits_node_keeps_the_sites_mean_time() {
    let (_, lat, lon) = SITES[3];
    let local_hours = 10.5;
    // 2026-06-01 00:00 UT1 is 9 647.5 days after J2000 noon; the site's mean time leads UT1 by λ/15°.
    let ut1_hours = local_hours - lon / DEG / 15.0;
    let ut1 = Epoch::<Ut1>::from_days_since_j2000(9_647.5 + ut1_hours / 24.0).expect("finite");
    for (pass, want) in [(Pass::Ascending, 10.5), (Pass::Descending, 22.5)] {
        let plane = launch_plane(ut1, lat, lon, FRAC_PI_2, pass).expect("polar reaches all");
        let gap = libm::remainder(plane.local_time - want, 24.0).abs();
        assert!(
            gap <= 1.0e-9,
            "{pass:?}: {} h against {want} h",
            plane.local_time
        );
    }
    // A Sun-synchronous orbit launched southbound at the same instant: its node is the triangle's
    // offset away from the site's meridian.
    let inc = 97.4 * DEG;
    let geometry = launch_geometry(lat, inc, Pass::Descending).expect("reachable");
    let plane = launch_plane(ut1, lat, lon, inc, Pass::Descending).expect("reachable");
    let want = local_hours - geometry.node_offset * 12.0 / PI;
    assert!(libm::remainder(plane.local_time - want, 24.0).abs() <= 1.0e-9);
    println!(
        "Vandenberg 10:30 southbound onto 97.4 deg: ascending node at {:.4} h",
        plane.local_time
    );
}

/// (T3 leg 3) The local-time map is the 60-digit partials of the node rate on the same doubles.
#[test]
fn the_local_time_map_is_the_sixty_digit_map() {
    for (a, e, i, t, want) in LOCAL_TIME_MAP {
        let orbit = MeanOrbit {
            semi_major_axis: a,
            eccentricity: e,
            inclination: i,
        };
        let got = local_time_map(orbit, field(), t).expect("well formed");
        for (g, w) in got.into_iter().zip(want) {
            assert!(
                (g - w).abs() <= 8.0 * f64::EPSILON * w.abs(),
                "{got:?} against {want:?}"
            );
        }
    }
}

/// (T3 leg 3) The lifetime map is the reciprocal decay rate at 60 digits on the same doubles.
#[test]
fn the_lifetime_map_is_the_sixty_digit_map() {
    for (a, rho, b, want) in LIFETIME_MAP {
        let got = lifetime_map(a, rho, b, MU).expect("well formed");
        assert!(
            (got[0] - want).abs() <= 4.0 * f64::EPSILON * want,
            "{got:?} against {want}"
        );
        assert_eq!(got[1..], [0.0, 0.0, 0.0]);
    }
}

/// The node rate `Ω̇(a, e, i)`, rad/s.
fn node_rate(axis: f64, ecc: f64, inc: f64) -> f64 {
    let mean_motion = libm::sqrt(MU / (axis * axis * axis));
    let semi_latus = axis * (1.0 - ecc * ecc);
    -1.5 * mean_motion * J2 * (RE / semi_latus) * (RE / semi_latus) * libm::cos(inc)
}

/// A static exponential atmosphere about the spherical radius, not co-rotating: the configuration
/// in which the decay integral is the lifetime.
#[derive(Clone, Copy)]
struct Exponential {
    rho0: f64,
    r0: f64,
    scale_height: f64,
}

impl Exponential {
    fn at(&self, r: f64) -> f64 {
        self.rho0 * libm::exp(-(r - self.r0) / self.scale_height)
    }
}

impl Atmosphere for Exponential {
    fn density(&self, position: [f64; 3]) -> f64 {
        self.at(libm::sqrt(
            position[0] * position[0] + position[1] * position[1] + position[2] * position[2],
        ))
    }

    fn velocity(&self, _position: [f64; 3]) -> [f64; 3] {
        [0.0, 0.0, 0.0]
    }
}

/// `∫ da / (ρ(a) B √(µa))` from `from` to `to`, by composite Simpson on 256 panels: the exact change
/// of the lifetime when the start moves from `from` to `to`.
fn decay_integral(air: &Exponential, b: f64, from: f64, to: f64) -> f64 {
    let panels = 256;
    let h = (to - from) / f64::from(panels);
    let f = |a: f64| 1.0 / (air.at(a) * b * libm::sqrt(MU * a));
    let mut sum = f(from) + f(to);
    for k in 1..panels {
        let weight = if k % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * f(from + f64::from(k) * h);
    }
    sum * h / 3.0
}

/// (S1) Monte Carlo of the two maps against the exact responses: the node's local time from the
/// exact node rate at the dispersed elements, the lifetime from the exact decay integral. 20 000
/// draws of `δa` (5 km), the eccentricity vector (`10⁻³` per component, so `e ≥ 0`), `δi` (0.05°)
/// and `δΩ` (0.1°) about a 500 km circular orbit at 97.4°, one year on.
///
/// The variances and the correlation of the two responses are the map's `JΣJᵀ` within four
/// sampling errors; each mean is the stated second-order term within four sampling errors of the
/// mean. The lifetime's second-order mean, `½T″σ_a²`, is about six of those errors, so the map's
/// own mean of 0 would fail: the order is visible, not assumed.
#[test]
fn the_maps_hold_to_first_order_within_their_sampling_error() {
    let a0 = RE + 500_000.0;
    let i0 = 97.4 * DEG;
    let (sa, se, si, so) = (5_000.0, 1.0e-3, 0.05 * DEG, 0.1 * DEG);
    let air = Exponential {
        rho0: 2.0e-12,
        r0: a0,
        scale_height: 60_000.0,
    };
    let b = 0.044;
    let orbit = MeanOrbit {
        semi_major_axis: a0,
        eccentricity: 0.0,
        inclination: i0,
    };
    let jl = local_time_map(orbit, field(), YEAR).expect("well formed");
    let jt = lifetime_map(a0, air.at(a0), b, MU).expect("well formed");
    assert_eq!(jl[1], 0.0, "the e column vanishes on a circular orbit");

    let rate0 = node_rate(a0, 0.0, i0);
    let draws_n = 20_000;
    let mut draws = Draws(0x0d15_9e75);
    let (mut lt, mut life) = (Vec::with_capacity(draws_n), Vec::with_capacity(draws_n));
    for _ in 0..draws_n {
        let da = sa * draws.normal();
        let e = libm::hypot(se * draws.normal(), se * draws.normal());
        let di = si * draws.normal();
        let dn = so * draws.normal();
        let rate = node_rate(a0 + da, e, i0 + di);
        lt.push(12.0 / PI * (dn + YEAR * (rate - rate0)));
        life.push(decay_integral(&air, b, a0, a0 + da));
    }
    #[expect(clippy::cast_precision_loss, reason = "a count")]
    let n = draws_n as f64;
    let mean = |x: &[f64]| x.iter().sum::<f64>() / n;
    let (ml, mt) = (mean(&lt), mean(&life));
    let var = |x: &[f64], m: f64| x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0);
    let (vl, vt) = (var(&lt, ml), var(&life, mt));
    let cov = lt
        .iter()
        .zip(&life)
        .map(|(x, y)| (x - ml) * (y - mt))
        .sum::<f64>()
        / (n - 1.0);

    let pl = (jl[0] * sa).powi(2) + (jl[2] * si).powi(2) + (jl[3] * so).powi(2);
    let pt = (jt[0] * sa).powi(2);
    let pc = jl[0] * jt[0] * sa * sa;
    let band = 4.0 * libm::sqrt(2.0 / (n - 1.0));
    assert!(
        (vl / pl - 1.0).abs() <= band,
        "local time variance {vl:.4e} against {pl:.4e}"
    );
    // The lifetime's variance carries the second-order excess ½(T″σ²)², a fraction (σ/H)²/2 here.
    let excess = 0.5 * (sa * (1.0 / air.scale_height - 0.5 / a0)).powi(2);
    assert!(
        (vt / pt - 1.0).abs() <= band + excess,
        "lifetime variance {vt:.4e} against {pt:.4e}"
    );
    let rho_map = pc / libm::sqrt(pl * pt);
    let rho = cov / libm::sqrt(vl * vt);
    assert!(
        (rho - rho_map).abs() <= 4.0 * (1.0 - rho_map * rho_map) / libm::sqrt(n),
        "correlation {rho:.4} against {rho_map:.4}"
    );

    // Second-order means: ½ Σ H_jj σ_j² (the eccentricity vector adds 2Ω̇ E[e²] = 4Ω̇σ_e²).
    let bias_l = 12.0 / PI
        * YEAR
        * (0.5 * 63.0 / 4.0 * rate0 / (a0 * a0) * sa * sa - 0.5 * rate0 * si * si
            + 4.0 * rate0 * se * se);
    let bias_t = 0.5 * (1.0 / air.scale_height - 0.5 / a0) * jt[0] * sa * sa;
    let (sel, set) = (libm::sqrt(vl / n), libm::sqrt(vt / n));
    assert!(
        (ml - bias_l).abs() <= 4.0 * sel,
        "local time mean {ml:.3e} h, second order {bias_l:.3e}"
    );
    assert!(
        (mt - bias_t).abs() <= 4.0 * set,
        "lifetime mean {mt:.4e} s, second order {bias_t:.4e}"
    );
    assert!(
        mt.abs() > 4.0 * set,
        "the lifetime's second-order mean is visible"
    );
    println!(
        "Monte Carlo, {draws_n} draws: local time sd {:.4} h (map {:.4}), mean {ml:.2e} h \
         (second order {bias_l:.2e}, s.e. {sel:.1e}); lifetime sd {:.4e} s (map {:.4e}), mean \
         {mt:.4e} s (second order {bias_t:.4e}, s.e. {set:.2e}); correlation {rho:.4} (map {rho_map:.4})",
        libm::sqrt(vl),
        libm::sqrt(pl),
        libm::sqrt(vt),
        libm::sqrt(pt)
    );
}

/// (S1) The lifetime map is the sensitivity of the tree's own `lifetime`: a central difference of the
/// re-entry epoch of a 400 km circular orbit, `a₀ ± 1 km`, through a static exponential atmosphere
/// with no field (the configuration of the tree's lifetime gate), against `1/(ρ(a₀) B √(µa₀))`. The
/// difference is second order in the step: `(h/H)²/6` relative, 4.6e-5 here.
#[test]
fn the_lifetime_map_is_the_sensitivity_of_the_trees_lifetime() {
    let air = Exponential {
        rho0: 2.0e-11,
        r0: RE + 400_000.0,
        scale_height: 60_000.0,
    };
    let zonal = DsstZonal::new(MU, RE, vec![0.0, 0.0, 0.0]).expect("a field");
    let drag = DsstAtmosphericDrag::new(2.2, 0.02, MU);
    let model = DecayModel {
        zonal: &zonal,
        drag,
        mu: MU,
        body_radius: RE,
        reentry_altitude: 120_000.0,
    };
    let a0 = RE + 400_000.0;
    let h = 1_000.0;
    let epoch = |a: f64| match lifetime(
        &model,
        &Frozen(air),
        [a, 0.0, 0.0, 0.0, 0.0, 0.0],
        40.0 * 86_400.0,
        86_400.0,
        1.0e-3,
    )
    .expect("well formed")
    {
        Lifetime::Reentry { seconds, .. } => seconds,
        other => panic!("no re-entry: {other:?}"),
    };
    let slope = (epoch(a0 + h) - epoch(a0 - h)) / (2.0 * h);
    let map = lifetime_map(a0, air.at(a0), drag.cd * drag.area_over_mass, MU).expect("well formed");
    let relative = (slope / map[0] - 1.0).abs();
    assert!(
        relative <= 2.0e-4,
        "the tree's dT/da0 {slope:.6} s/m against the map {:.6}",
        map[0]
    );
    println!(
        "tree lifetime slope {slope:.6} s/m, map {:.6} s/m, relative {relative:.2e}",
        map[0]
    );
}

/// (S2, rule 23) Every input outside the domain is a typed refusal, never a number.
#[test]
fn input_outside_the_domain_is_refused() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for lat in [nan, inf, -inf, FRAC_PI_2.next_up(), -2.0] {
        assert_eq!(
            launch_azimuth(lat, 1.0, Pass::Ascending),
            Err(LaunchError::BadLatitude)
        );
        assert_eq!(reachable_inclinations(lat), Err(LaunchError::BadLatitude));
    }
    for lat in [FRAC_PI_2, -FRAC_PI_2] {
        assert_eq!(
            launch_azimuth(lat, FRAC_PI_2, Pass::Ascending),
            Err(LaunchError::AtPole)
        );
        assert_eq!(reachable_inclinations(lat), Err(LaunchError::AtPole));
        assert_eq!(
            ground_relative(0.0, 7e3, lat, RE, OMEGA),
            Err(LaunchError::AtPole)
        );
    }
    for inc in [nan, inf, -0.1, PI.next_up()] {
        assert_eq!(
            launch_azimuth(0.1, inc, Pass::Ascending),
            Err(LaunchError::BadInclination)
        );
    }
    assert_eq!(
        launch_geometry(0.0, 0.0, Pass::Ascending),
        Err(LaunchError::EquatorialOrbit)
    );
    let ut1 = Epoch::<Ut1>::J2000;
    assert_eq!(
        launch_plane(ut1, 0.0, 0.0, 0.0, Pass::Ascending),
        Err(LaunchError::EquatorialOrbit)
    );
    for lon in [nan, inf] {
        assert_eq!(
            launch_plane(ut1, 0.1, lon, 1.0, Pass::Ascending),
            Err(LaunchError::BadLongitude)
        );
    }
}

/// (S2, rule 23) The velocity over the ground and the two maps refuse input outside their domain.
#[test]
fn ground_and_map_input_outside_the_domain_is_refused() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for (az, v, r, w) in [
        (nan, 7e3, RE, OMEGA),
        (0.0, 0.0, RE, OMEGA),
        (0.0, -1.0, RE, OMEGA),
        (0.0, 7e3, 0.0, OMEGA),
        (0.0, 7e3, RE, nan),
        (0.0, inf, RE, OMEGA),
    ] {
        assert_eq!(
            ground_relative(az, v, 0.2, r, w),
            Err(LaunchError::BadGroundInput)
        );
    }
    // Zero motion over the ground: due east at the ground's own speed, the north part underflowing.
    assert_eq!(
        ground_relative(FRAC_PI_2, 1.0e-310, 0.0, 1.0, 1.0e-310),
        Err(LaunchError::NoGroundMotion)
    );
    let good = MeanOrbit {
        semi_major_axis: 7.0e6,
        eccentricity: 0.0,
        inclination: 1.7,
    };
    for orbit in [
        MeanOrbit {
            semi_major_axis: 0.0,
            ..good
        },
        MeanOrbit {
            semi_major_axis: nan,
            ..good
        },
        MeanOrbit {
            eccentricity: 1.0,
            ..good
        },
        MeanOrbit {
            eccentricity: -1e-9,
            ..good
        },
        MeanOrbit {
            inclination: 3.2,
            ..good
        },
    ] {
        assert_eq!(
            local_time_map(orbit, field(), YEAR),
            Err(LaunchError::BadOrbit)
        );
    }
    for f in [
        J2Field { mu: 0.0, ..field() },
        J2Field {
            radius: nan,
            ..field()
        },
        J2Field { j2: inf, ..field() },
    ] {
        assert_eq!(local_time_map(good, f, YEAR), Err(LaunchError::BadField));
    }
    assert_eq!(
        local_time_map(good, field(), nan),
        Err(LaunchError::BadElapsed)
    );
    assert_eq!(
        lifetime_map(-1.0, 1e-12, 0.04, MU),
        Err(LaunchError::BadOrbit)
    );
    assert_eq!(
        lifetime_map(7e6, 1e-12, 0.04, 0.0),
        Err(LaunchError::BadField)
    );
    assert_eq!(lifetime_map(7e6, 0.0, 0.04, MU), Err(LaunchError::BadDecay));
    assert_eq!(
        lifetime_map(7e6, 1e-12, nan, MU),
        Err(LaunchError::BadDecay)
    );
}
