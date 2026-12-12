//! The runner: a [`Scenario`] to its [`Study`], deterministically.
//!
//! It composes pieces that exist elsewhere and are gated there; what it adds is the wiring, and that
//! is gated here (`tests/run.rs`).
//!
//! **The satellites.** The orbits of the file in order, then each Walker constellation's satellites
//! from `spacelab_constellation::Walker::generate`, plane-major. Each moves by Kepler's equation
//! (`KeplerianElements::at_mean_anomaly`), under [`ForceModel::TwoBody`] at the mean motion and
//! under [`ForceModel::J2Secular`] with the node, the perigee and the mean anomaly advancing at
//! their first-order secular rates.
//!
//! **The clock.** Times are seconds past the epoch on the naive UTC coordinate, the clock
//! `spacelab::access` scans on: every UTC day is 86 400 s long on it, so a window across a leap
//! second reads one second short. The orbit is advanced by the TAI seconds between the epoch and
//! each instant (`spacelab_fa::utc_to_tai`), so the motion itself is not shortened.
//!
//! **The ground.** A station or a target is a point on WGS 84 with its geodetic zenith
//! (`spacelab::access::Station`). The satellite's GCRF position goes to ITRF through the IAU
//! 2006/2000A CIO chain (`spacelab_frames::gcrf_to_itrf`) with the Earth orientation the file
//! declares; [`crate::EarthOrientation::None`] is `spacelab::EopSource::NoEop`, and
//! [`crate::EarthOrientation::IersFinals2000A`] is `spacelab::EopSource::Series` on the series the
//! caller supplies in [`Inputs`]: `UT1 − UTC`, the pole and `LOD` interpolated to each instant, the
//! celestial-pole offsets `dX`, `dY` not applied.
//!
//! **Access windows.** `spacelab_coverage::windows` on the elevation constraint
//! `g = d·ẑ − sin ε_min |d|`. The scan misses no window longer than its step floor (a billionth of
//! the study) if its rate bound holds (`derivations/step_bound.mac`): `|dg/dt| ≤ (1 + |sin ε|)·|ṙ|`
//! with `ṙ` the ITRF velocity. Under two-body motion `|ṙ| ≤ v_p + ω r_a`, the perigee speed plus
//! the frame's rotation at apogee (`OrbitBound`, `ElevationMask::max_rate`). Under the secular `J2`
//! rates the inertial velocity is `(∂r/∂M) Ṁ + (∂r/∂Ω) Ω̇ + (∂r/∂ω) ω̇`, whose terms are at most
//! `v_p Ṁ/n`, `r_a |Ω̇|` and `r_a |ω̇|` (a turn about an axis moves a point by at most its distance
//! from the axis times the angle); so the bound takes `max(1, Ṁ/n)` on the speed and adds `|Ω̇| +
//! |ω̇|` to the frame rate. [`RATE_MARGIN`] then covers what `ω = ω⊕` leaves out: the CIP's
//! precession–nutation rate, under `10⁻¹⁰` rad/s, against `ω⊕ = 7.3·10⁻⁵` rad/s. Each edge is a
//! Brent root within `tol + 4ε·T` of a zero of the computed `g` (`spacelab_coverage::Bracket`), the
//! [`Kind::Sampled`] error the results carry. An edge the scan cut at the study's start or end is
//! that end, [`Kind::Exact`]: the scan cuts a window there only where `g ≥ 0` holds at it, and a
//! root it located can round to an end bit for bit, so the edge's value alone does not tell them
//! apart; `g` is evaluated once more at each end to tell.
//!
//! **k-fold coverage.** At the epoch, each satellite's footprint on a sphere of radius WGS 84's `a`
//! is the cap whose half-angle, at the orbit radius `p/(1 + e cos ν)` of its elements (a circular
//! orbit's semi-major axis exactly), is the smaller of the sensor cone's and the minimum elevation's
//! (`spacelab_sensors::Reach` on a body with no deflection margin, `derivations/footprint3.mac` and
//! `derivations/cone_footprint.mac`), and `spacelab_constellation::kfold_areas` gives the area
//! covered at least `k` times as an enclosure, outward-rounded under H-libm
//! (`derivations/kfold_coverage_area.mac`, `derivations/outward_rounding.mac`). The footprints are
//! the sphere's, not the ellipsoid's: the enclosure holds the area of those caps. The areas are
//! taken on the GCRF caps; each footprint also carries its satellite's ITRF position at the epoch,
//! so that a map can place it. A rotation of the sphere moves no area, so the two agree; an instant
//! the frame chain refuses at the epoch refuses the output.
//!
//! **Zone access.** `spacelab::access::ZoneConstraint::g` of each zone (Ф31.C), its edges the
//! shortest geodesics on WGS 84 (Ф20.U), scanned by `spacelab_coverage::windows` on the clock and the
//! ITRF positions of the station scan. Its function is a Lipschitz `H` whose rate is at most
//! `(1 + |sin ε_min|)·|ṙ|` for `ANY` and `|ṙ|` for `ALL` (`derivations/access_zone_elevation.mac`),
//! so the scan's bound is the satellite's speed bound above, at the horizon, times
//! `ZoneConstraint::rate_factor`. Each edge is [`Kind::Sampled`] with the station scan's error, or
//! [`Kind::Exact`] where the scan cut it at the study's start or end, as for stations. A
//! zone the geometry refuses (an edge whose geodesic is not unique, or edges that cross) refuses the
//! output, as does an instant at which the satellite is not above the ellipsoid.
//!
//! **Ground tracks.** At `0, step, 2·step, …` seconds past the epoch and at the study's end, each
//! satellite's ITRF position on the clock and Earth orientation of the access scans, and its geodetic
//! latitude, longitude and height on WGS 84 by Vermeille's closed form
//! (`spacelab_earth::itrf_to_geodetic`, `derivations/wgs84_geodesy.mac`). Every number is
//! [`Kind::Exact`]: a closed form at a given instant, nothing sampled toward a root. The track is
//! its samples; how a drawing joins them is the export's business (`crate::export`).
//!
//! **Minimum separation.** `spacelab_constellation::walker_min_separation` of each Walker shell
//! (Ф27.J): the least distance between two of its satellites over all time, in closed form. It
//! depends only on the differences of node and argument of latitude, so it holds under two-body
//! motion and under the secular `J2` rates alike, which turn every node and every argument of
//! latitude of a circular shell at common rates. The angle and the chord are enclosures with the
//! library's first-order round-off allowance, not outward-rounded.
//!
//! **Beta angle and eclipse** (Ф31.G, `spacelab_propagation::eclipse`). Each satellite as a
//! circular orbit: the radius `a`, the node and the inclination of the file read as J2000 mean
//! equator and equinox values (the frame bias, under 0.03″, left out), the node rate 0 under
//! two-body motion and the secular one under `J2`, and one revolution of the argument of latitude,
//! `2π/n` under two-body motion and `2π/(Ṁ + ω̇)` under `J2`. A satellite with `e > 0` refuses the
//! output ([`Refusal::NotCircular`]). The Sun is `AnalyticSun` on the epoch's TT seconds past
//! J2000; an instant `t` of the study is the TAI seconds past the epoch of the access scans' clock,
//! and the Sun and the plane are evaluated there. β is sampled at a ground track's instants, each
//! [`Kind::Exact`]. The eclipse at the epoch (the cylinder's fraction and duration, the two cones'
//! fractions) is exact at its inputs; the mean hidden part of the Sun's disc is the library's
//! quadrature, given as the enclosure its umbra and penumbra fractions make. The seasons are the
//! library's scan on TAI seconds, their edges mapped back to the naive UTC coordinate at the
//! nanosecond, each [`Kind::Sampled`] within the tolerance, the scan's floor and that nanosecond;
//! an edge the scan cut at the study's start or end is that end, [`Kind::Exact`], told from a located
//! edge that rounds to an end by `spacelab_propagation::eclipse::in_eclipse_season` there.
//! The body is WGS 84's `a`, the Sun's distance its distance at the epoch.
//!
//! **Power budget** (Ф31.K, `spacelab_propagation::power`). The same circular orbits, the same Sun
//! and the same instants as the beta angle: at each instant of a ground track of the request's
//! step, β and the Sun's distance there, and `power_budget` of one revolution at them, each of its
//! seven figures an enclosure of the umbra and the penumbra taken as sharp shadows. The results
//! give the budget at the epoch and at the worst sample, the one whose margin has the least lower
//! end, with its time and β [`Kind::Exact`]. The worst sample need not be the study's worst, so the
//! results also bound the study's. Every instant is within `g/2` of a sample, `g` the longest TAI
//! gap between samples; there its β is within `(|Ω̇| + SUN_DIRECTION_RATE)·g/2` of the sample's,
//! since β moves no faster than the plane's normal and the Sun's direction together, and its Sun's
//! distance within `SUN_DISTANCE_RATE·g/2`. `spacelab_propagation::power::margin_floor` bounds how
//! far the margin's lower end can fall over that box of β and distance — the eclipse's square-root
//! onset taken at the box's corners, no monotonicity in β assumed — and the least of the samples'
//! floors is the study's floor, at or below the margin's lower end at every instant: the study's
//! least margin lies between it and the worst sample's. It is [`Kind::Exact`] as a number, a closed
//! form at the samples' inputs, the sum of the two changes rounded upward and the difference
//! downward; as a bound it holds under H-libm and is not outward-rounded. A drawn-off fraction, a
//! temperature term or a battery the library refuses refuses the output ([`Refusal::Domain`]).
//!
//! **Thermal balance** (Ф34.E, `spacelab_propagation::thermal`). Each satellite as the same circular
//! orbit, its radius and revolution the satellite's; the β angle, the Sun's distance, the albedo and
//! the Earth's infrared are the request's, one set for the hot case and one for the cold, so no
//! instant of the study is evaluated. `thermal_balance` gives each figure as an enclosure; the hot
//! case's value is its upper end and the cold case's its lower end, except the time constant, whose
//! value is the end that belongs to that equilibrium (the lower end in the hot case). The orbit-
//! periodic temperature is the library's `DOP853` shooting over one revolution: an iteration that
//! misses its tolerance, or an integrator that gives up, refuses the output
//! ([`Refusal::NoConvergence`]); a radiator, an environment or a node the library refuses, or a
//! node that receives no heat, refuses it as a domain ([`Refusal::Domain`]).
//!
//! **Δv budget** (Ф31.L, `spacelab_propagation::delta_v`). Each item of the scenario is the
//! library's item at its inputs in SI (kilometres times 1 000, degrees through `Angle`, the
//! gravitational parameter of the force model), Edelbaum's spiral `spacelab_astro::lowthrust::
//! edelbaum_delta_v` at the circular speeds `√(µ/r)`, an impulse the Δv stated. Plane spreading
//! takes `J₂` and its reference radius from the force model; under two-body motion `J₂ = 0` on
//! WGS 84's `a`, the node does not precess, and the library refuses the item. A drag make-up or an
//! avoidance allowance is a rate, spent over the item's duration. `DeltaVBudget` sums
//! `(1 + margin)·Δv` with every sum and product rounded upward, so the total is at or above the
//! exact sum of the items as stored and the verdict against a capacity errs on the refusing side.
//! An item the library refuses refuses the output with its index ([`Refusal::Domain`]).
//!
//! **Sensor design** (Ф31.N, `spacelab_sensors::design`). An optical imager or a SAR of the
//! request's parameters, at each satellite's altitude `a − R` over a sphere of WGS 84's `a`, its
//! orbit circular ([`Refusal::NotCircular`] otherwise). The request's units come to SI by one
//! correctly rounded operation each: degrees through `Angle`, millimetres, micrometres and
//! nanometres divided by 1e3, 1e6 and 1e9, cycles per millimetre times 1e3. The pixel's angular
//! size is the pitch over the focal length, and a SAR's platform speed `√(GM/a)` and its beam
//! `λ/L_a`. Every figure is the library's, `EXACT`. An input the library refuses is
//! [`Refusal::Domain`] with the library's own name for it, a line of sight past the limb
//! [`Refusal::BeyondLimb`], a ratio of no signal to no noise [`Refusal::NoSignal`], a figure the
//! library finds past the largest double [`Refusal::Domain`] with the library's name for that
//! figure; a figure that every satellite shares is refused at index 0. The library answers every
//! figure finite, so only the runner's own (the pixel's angular size, the altitude, the platform
//! speed) are checked here.
//!
//! **Collision exposure** (Ф31.M, `spacelab_estimation::exposure`). The request's flux table, one
//! segment of `FLUX_SEGMENT_DURATION` per `FLUX`, falls on its cross-section: `expected_impacts`
//! and `cumulative_collision_probability`, both erring high, and the verdict `BELOW` only when that
//! probability is below the request's limit. The workload reads the catalogue (role `CATALOGUE`,
//! two- or three-line element sets): each set through `spacelab::sgp4::Satellite::from_tle`, which
//! checks its checksums and its fields, then its apsides `a(1 ∓ e)` from the Kozai mean motion the
//! set prints, `a = ∛(GM/n²)` on the scenario's `GM`; a set that does not read is
//! [`InputError::Unreadable`] at its first line. Each satellite, circular, takes the catalogue's
//! `spatial_density` in the shell `[a − w, a + w]`, the `isotropic_mean_relative_speed` at `a`, the
//! `encounter_rate` at its hard body's `πR²`, and the rates at `π·inner²` and `π·outer²` of
//! `pc_threshold_radii` as the enclosure of its manoeuvre rate. An input the library refuses is
//! [`Refusal::Domain`] with its name; one every satellite shares is refused at index 0.
//!
//! **Lifetime screening** (Ф31.J, `spacelab_propagation::lifetime_screening`). The request's mean
//! elements become the mean equinoctial state `[a, e cos(Ω + ω), e sin(Ω + ω), tan(i/2) cos Ω,
//! tan(i/2) sin Ω, M + Ω + ω]` (degrees through `Angle`, kilometres times 1 000); the decay is
//! `lifetime`'s DSST mean-element integration under the force model's zonal field (`J₂` on its
//! reference radius under `J2_SECULAR`, none under `TWO_BODY`), cannonball drag `Cd·S/m`, WGS 84's
//! `a` as the body and `DEFAULT_REENTRY_ALTITUDE`. `cycle_start_epochs` spreads `STARTS` offsets
//! over `CYCLE` from `FIRST_START`, `solar_cycle_sweep` runs one member per start, and
//! `screen_ensemble` judges the sweep against each rule at the percentile the mean eccentricity
//! picks, with the request's conformal radius. `NRLMSISE00` and `SDTM1` read the run's
//! `SPACE_WEATHER` file (the `SW-All.csv` format), each line through the library's
//! `parse_space_weather` and refused at its line if the library drops it, its date is not a
//! calendar date or a value is not finite; the days up to the last observed one must follow each
//! other. They feed `DriverHistory::from_days` with SDTM-1's storm response and its `HISTORY`
//! warm-up, and each member is a `ScenarioAtmosphere` on `Scenario::Observed` from its own start. A
//! decay reads the history only where it is measured: from the table's first day to the end of the
//! 40th day before the last observed one, the last day whose centred 81-day mean holds no forecast.
//! A start whose span `[start, start + HORIZON]` leaves that is [`Refusal::SpaceWeather`] at the
//! first instant it leaves it, never the history's held end value. Under `FORECAST =
//! ANALOG_CYCLES` no start reads the history as measured: the forecast stands at the last observed
//! day, `lifetime_drivers::cycle_minima` names the cycle minima of the observed F10.7, and each
//! start runs once per earlier minimum as `Scenario::Analog`, shifted back by the last minimum less
//! that one, its flux ratio the 81-day trailing means at the present and at the shifted present,
//! relaxed from the present to the start at `ANALOG_RELAXATION`; a cycle whose shifted present or
//! shifted span of any start leaves the readable history is not drawn on, and with none the output
//! is [`Refusal::NoAnalogCycle`] at the first start. The members are screened as the sweep is, each
//! window end `SAMPLED`; each start also runs once under `Scenario::Persistence` at the present, the
//! baseline, which is reported and not screened. `EXPONENTIAL_CYCLE` reads no
//! file: the library test's toy cycle, `ρ₀ (1 + A sin(2π(t₀ + t)/P)) exp(−(r − R − h₀)/H)` with
//! `t₀` the start's offset and `P = CYCLE`. An input the library refuses is [`Refusal::Domain`]
//! with its name and the member's index.
//!
//! **Contact plan** (Ф31.I, `spacelab_sensors::comms`). Each satellite, circular, over each
//! station: a `CommsBudget` on the request's link, its reference altitude the orbit's radius less
//! WGS 84's `a` and its floor the station's mask, gives each `RATE` step's break-even elevation
//! (`step_elevations`, the closing end of each bisection); the steps that close are the first ones,
//! since the margin rises with elevation and the required `C/N₀` with the step. The windows at the
//! first step's elevation are the access scan's over the study; each higher step is scanned the
//! same way inside each of those windows, an edge it cuts at a window's end taking that end's value,
//! so its time nests in the window by construction. Each step's time `D_k` is an enclosure, the sum
//! of its windows' lengths ± the errors of their located edges, and `data_volume` gives each
//! window's and the study's volume `Σ_k (R_k − R_{k−1}) D_k`; the volume per day scales it by
//! `86 400 / DURATION`. A step at `π/2` has no time. An orbit at or below the reference sphere is
//! [`Refusal::Domain`] (`REFERENCE_ALTITUDE`) at the satellite's index.
//!
//! **Long-run coverage** (Ф31.A, through Ф31.F's `spacelab_constellation::long_run_coverage`). Each
//! satellite, circular, over each station and each target. The torus's inclination is the angle
//! between the orbit plane's normal `(sin i sin Ω, −sin i cos Ω, cos i)`, turned into ITRF at the
//! epoch by the access scans' frame chain, and the ITRF pole: the inclination to the equator the
//! Earth turns about, which the J2000 mean equator of the file's elements leaves by the precession
//! since J2000. The ground point's latitude is the geocentric latitude `atan2(z, √(x² + y²))` of its
//! ITRF position, and its footprint the cap of its mask at the orbit's radius on WGS 84's `a`,
//! narrowed by a `SENSOR`'s cap as k-fold coverage takes it. The rate ratio is
//! `κ = (ω⊕ − Ω̇)/(Ṁ + ω̇)` on the satellite's secular rates and the IERS nominal `ω⊕`. Without
//! `REPEAT` the rates are declared incommensurate. With `REPEAT = Np Nd` a satellite whose `κ` is
//! more than `1/(10 Np²)` from `Nd/Np` refuses the output ([`Refusal::Domain`], `REPEAT`): its node
//! crossings would drift by more than a tenth of a slot `2π/Np` a cycle. The ground offset is the
//! point's longitude less `L_Ω + (Nd/Np)·u₀`, `L_Ω` the ITRF longitude of the plane's ascending node
//! and `u₀` the argument of latitude from it at the epoch: the longitude at which the repeating
//! track crossed the equator northward at the start of the revolution through the epoch
//! (`derivations/long_run_scenario.mac`). A statistic in revolutions times the draconitic period
//! `2π/(Ṁ + ω̇)` is in seconds. The library's statistics rest on a sampled search for turns and, for
//! the coverage without `REPEAT`, a fixed quadrature, with no error bound at every input: each is
//! [`Kind::Estimate`] with the tolerance the library's gates meet, a count with one pass, stated as
//! such in the assumptions; the inputs given to the library are [`Kind::Exact`].
//!
//! Nothing here iterates a hash map or a thread pool: the order of every result is the scenario's,
//! and the same scenario gives the same [`crate::write_results`] bytes on every run.

use core::cell::Cell;
use core::convert::Infallible;
use core::fmt;

use spacelab::access::{Station, ZoneConstraint, elevation_mask};
use spacelab::eop::{EopError, EopQuality, EopSeries};
use spacelab::sgp4::Satellite as ElementSet;
use spacelab::zone::Zone;
use spacelab::{EarthOrientationError, EopSource, earth_orientation_at};
use spacelab_astro::lowthrust::{EdelbaumError, edelbaum_delta_v};
use spacelab_constellation::{
    LongRun, LongRunError, LongRunGeometry, Rates as TorusRates, RepeatTrack, SeparationError,
    SphericalCap, Walker, kfold_areas, long_run_coverage, walker_min_separation,
};
use spacelab_core::calendar::{civil_from_days, days_from_civil};
use spacelab_core::time::{tai_to_tt, tt_to_tai};
use spacelab_core::{Angle, Epoch, Tai, Tt, UtcDateTime, Vec3};
use spacelab_earth::{SurfacePoint, itrf_to_geodetic};
use spacelab_elements::KeplerianElements;
use spacelab_estimation::exposure::{
    Apsides, ExposureError, FluxSegment, cumulative_collision_probability, encounter_rate,
    expected_impacts, isotropic_mean_relative_speed, pc_threshold_radii, spatial_density,
};
use spacelab_fa::{LeapError, leap_table_status, tai_to_utc, utc_to_tai};
use spacelab_frames::{EARTH_ROTATION_RATE, Gcrf, Itrf, Position, Transform, gcrf_to_itrf};
use spacelab_propagation::delta_v::{
    self, DeltaV, DeltaVBudget, DeltaVError, DeltaVRate, avoidance_allowance, deorbit, drag_makeup,
    hohmann, inclination_correction, phasing, plane_spread_by_drift_orbit, plane_spread_by_time,
    semi_major_axis_correction,
};
use spacelab_propagation::dsst::drag::DsstAtmosphericDrag;
use spacelab_propagation::dsst::zonal::DsstZonal;
use spacelab_propagation::eclipse::{
    CircularOrbit, EclipseError, SUN_DIRECTION_RATE, beta_at, conical_eclipse, critical_beta,
    eclipse_fraction, eclipse_seasons, in_eclipse_season,
};
use spacelab_propagation::ephemeris::{AnalyticSun, Ephemeris};
use spacelab_propagation::launch::J2Field;
use spacelab_propagation::lifetime::{
    DEFAULT_REENTRY_ALTITUDE, DecayAtmosphere, DecayModel, LifetimeEnsemble, LifetimeError,
    ensemble_lifetime,
};
use spacelab_propagation::lifetime_drivers::{
    ANALOG_RELAXATION, DriverHistory, SCENARIO_TOLERANCE, Scenario as DriverScenario,
    ScenarioAtmosphere, cycle_minima, decay_envelope,
};
use spacelab_propagation::lifetime_screening::{
    self as screening, ScreeningError, Undetermined, cycle_start_epochs, screen_ensemble,
    solar_cycle_sweep,
};
use spacelab_propagation::power::{
    self, Battery, PowerError, PowerInput, SUN_DISTANCE_RATE, SolarArray, margin_floor,
};
use spacelab_propagation::sdtm::coefficients::{ENVELOPE, FIELD, HARMONICS, HISTORY};
use spacelab_propagation::sdtm::{Envelope, Thermosphere};
use spacelab_propagation::space_weather::{FLUX_WINDOW, SpaceWeatherDay, parse_space_weather};
use spacelab_propagation::thermal::{
    self, Exposure, Node, Radiator, ThermalError, thermal_balance,
};
use spacelab_sensors::comms::{ContactError, Enclosure, RateStep, data_volume, step_elevations};
use spacelab_sensors::design::DesignError;
use spacelab_sensors::design::optical::{
    DetectorNoise, MtfChain, Radiometry, box_mtf, diffraction_cutoff, diffraction_mtf,
    ground_sample_distance, imaging_snr, jitter_mtf, swath,
};
use spacelab_sensors::design::sar::{
    PulseTiming, SarRadar, Snr, Timing, azimuth_resolution, distributed_target_snr,
    doppler_bandwidth, ground_range_resolution, nesz, slant_range_resolution,
};
use spacelab_sensors::{
    And, CommsBudget, Cone, Constraint, CullBody, ElevationMask, OrbitBound, Reach,
};

use crate::model::{
    Breach, CollisionRisk, ContactPlan, DeltaVItem, DeltaVKind, EarthOrientation, Faces,
    FieldOfView, ForceModel, GroundPoint, LifetimeAtmosphere, LifetimeForecast, LifetimeRule,
    LifetimeScreening, LongRunCoverage, OpticalDesign, PanelAttitude, PowerBudget, Request,
    SarDesign, Scenario, Sensor, Shadow, ThermalBalance, ThermalCase, TimeSystem, WalkerPattern,
    WalkerShell, ZoneAccess,
};
use crate::results::{
    AnalogCycle, BetaSample, BetaTrack, CollisionRiskResult, ContactPair, ContactWindow,
    DeltaVBudgetResult, DeltaVDetail, DeltaVItemResult, Evidence, EvidenceClass, Footprint,
    GroundRole, GroundTrack, InputRecord, Integrator, KfoldCoverage, Kind, LifetimeForecastResult,
    LifetimeResult, LifetimeWindow, LongRunCycle, LongRunPair, OpticalDesignResult, OutputResult,
    PairWindows, Payload, Record, Refusal, Revision, RevolutionPower, RuleScreening,
    SarDesignResult, SarTiming, SatelliteCollision, SatelliteEclipse, SatelliteElements,
    SatelliteOptical, SatellitePower, SatelliteSar, SatelliteThermal, ScreeningVerdict,
    ShellSeparation, Status, Study, ThermalCaseResult, TrackSample, Value, WindowValue,
    ZoneWindows,
};

/// The factor on an access scan's rate bound: ten per cent over the rotation the bound states,
/// against a precession–nutation rate six orders of magnitude below it (module docs).
pub const RATE_MARGIN: f64 = 1.1;

/// Nanoseconds in a second, as an exact `f64`.
const NS_PER_SECOND: f64 = 1e9;

/// Metres in a kilometre.
const M_PER_KM: f64 = 1000.0;

/// `km³/s²` to `m³/s²`.
const M3_PER_KM3: f64 = 1e9;

/// Joules in a watt-hour.
const J_PER_WH: f64 = 3600.0;

/// What mapping an instant from TAI seconds to the naive UTC coordinate can move it by, s: half a
/// nanosecond of rounding to the clock's nanoseconds, and the two divisions' roundings below it.
const NS_MAPPING: f64 = 1e-9;

/// Why a scenario could not be run at all. An output that fails alone is a [`Refusal`] in its
/// result instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RunError {
    /// The scenario breaks a rule of [`Scenario::validate`].
    Invalid(Breach),
    /// The epoch cannot be placed on UTC: before the leap-second table's era, or outside the
    /// calendar.
    Epoch(LeapError),
    /// A data file the scenario needs is missing or unreadable, or one it does not use was given.
    Input(InputError),
}

/// What is wrong with the data files of a run. Each names the file by its role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InputError {
    /// The scenario declares a source whose file was not supplied.
    Missing(&'static str),
    /// A file was supplied that the scenario does not use; the record lists what was used, so
    /// it is refused rather than ignored.
    Unused(&'static str),
    /// The file is not UTF-8 text.
    NotText(&'static str),
    /// The file did not parse, at this 1-based line where the reader names one.
    Unreadable {
        /// The file's role.
        role: &'static str,
        /// The line.
        line: Option<usize>,
    },
}

/// The data files a run reads, as bytes: the runner reads no file itself.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Inputs<'a> {
    /// The Earth orientation series, for [`EarthOrientation::IersFinals2000A`].
    pub eop: Option<&'a [u8]>,
}

/// The data files beyond the Earth orientation series, as bytes ([`run_with_data`]). A file no
/// output of the scenario reads is refused as unused.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DataFiles<'a> {
    /// The space-weather history in the `SW-All.csv` format, for an output whose atmosphere reads
    /// observed indices ([`Request::Lifetime`] under `NRLMSISE00` or `SDTM1`).
    pub space_weather: Option<&'a [u8]>,
    /// The tracked-object catalogue, two- or three-line element sets, for an output that counts the
    /// objects about an orbit ([`Request::CollisionRisk`]).
    pub catalogue: Option<&'a [u8]>,
}

/// The role [`InputRecord::role`] gives the Earth orientation series.
const EOP_ROLE: &str = "EARTH_ORIENTATION";

/// The role [`InputRecord::role`] gives the space-weather history.
const SPACE_WEATHER_ROLE: &str = "SPACE_WEATHER";

/// The role [`InputRecord::role`] gives the tracked-object catalogue.
const CATALOGUE_ROLE: &str = "CATALOGUE";

/// The format [`InputRecord::format`] gives the catalogue.
const CATALOGUE_FORMAT: &str = "TLE";

/// The format [`InputRecord::format`] gives the space-weather history.
const SPACE_WEATHER_FORMAT: &str = "CELESTRAK_SW_CSV";

/// Unix seconds at J2000's naive noon, 2000-01-01T12:00:00.
const UNIX_AT_J2000: i128 = 946_728_000;

/// The space-weather history's three-hourly intervals in a day.
const INTERVALS_PER_DAY: usize = 8;

/// SDTM-1's shipped field, which `SDTM1` decays through inside its envelope.
static SDTM_FIELD: Thermosphere<HARMONICS> = FIELD;

/// Where a decay reads [`SDTM_FIELD`]: `decay_envelope` of its fitted envelope.
static SDTM_ENVELOPE: Envelope = decay_envelope(&ENVELOPE);

/// Seconds in a day: a TLE's mean motion is revolutions per day.
const SECONDS_PER_DAY: f64 = 86_400.0;

/// MJD of 1970-01-01, the origin of `spacelab_core::calendar`'s day count.
const MJD_OF_1970: i64 = 40_587;

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(b) => write!(
                f,
                "section {} #{}: {} breaks a rule ({:?})",
                b.section.keyword(),
                b.index,
                b.keyword,
                b.rule
            ),
            Self::Epoch(e) => write!(f, "the epoch cannot be placed on UTC: {e}"),
            Self::Input(InputError::Missing(role)) => write!(f, "no {role} file was supplied"),
            Self::Input(InputError::Unused(role)) => {
                write!(
                    f,
                    "a {role} file was supplied and the scenario does not use one"
                )
            }
            Self::Input(InputError::NotText(role)) => write!(f, "the {role} file is not UTF-8"),
            Self::Input(InputError::Unreadable { role, line }) => match line {
                Some(l) => write!(f, "the {role} file does not parse at line {l}"),
                None => write!(f, "the {role} file does not parse"),
            },
        }
    }
}

impl core::error::Error for RunError {}

/// The rates one satellite's elements advance at, rad/s.
#[derive(Clone, Copy)]
struct Rates {
    node: f64,
    perigee: f64,
    mean: f64,
}

/// One satellite: its elements at the epoch, their rates, and its mean anomaly at the epoch.
struct Satellite {
    name: String,
    elements: KeplerianElements,
    rates: Rates,
    mean_anomaly: f64,
}

impl Satellite {
    fn new(name: String, elements: KeplerianElements, force: ForceModel) -> Self {
        let rates = match force {
            ForceModel::TwoBody { .. } => Rates {
                node: 0.0,
                perigee: 0.0,
                mean: elements.mean_motion(),
            },
            ForceModel::J2Secular {
                j2,
                reference_radius_km,
                ..
            } => {
                let re = reference_radius_km * M_PER_KM;
                Rates {
                    node: elements.nodal_regression_rate(re, j2),
                    perigee: elements.apsidal_precession_rate(re, j2),
                    mean: elements.anomalistic_mean_motion(re, j2),
                }
            }
        };
        Self {
            name,
            mean_anomaly: elements.mean_anomaly().radians(),
            elements,
            rates,
        }
    }

    /// The osculating elements `dt` seconds of TAI after the epoch.
    fn elements_at(&self, dt: f64) -> KeplerianElements {
        let e = &self.elements;
        let moved = KeplerianElements {
            raan: Angle::from_radians(e.raan.radians() + self.rates.node * dt),
            arg_periapsis: Angle::from_radians(e.arg_periapsis.radians() + self.rates.perigee * dt),
            ..*e
        };
        moved.at_mean_anomaly(Angle::from_radians(
            self.mean_anomaly + self.rates.mean * dt,
        ))
    }

    /// The GCRF position `dt` seconds of TAI after the epoch.
    fn position(&self, dt: f64) -> Vec3 {
        self.elements_at(dt).to_state().0
    }

    /// A bound on `|dg/dt|` of the elevation constraint under `mask` (module docs).
    fn rate_bound(&self, mask: ElevationMask) -> f64 {
        let e = &self.elements;
        let orbit = OrbitBound {
            semi_major_axis: e.semi_major_axis,
            eccentricity: e.eccentricity,
            mu: e.mu,
        };
        let speed_scale = (self.rates.mean / e.mean_motion()).max(1.0);
        let frame = EARTH_ROTATION_RATE + self.rates.node.abs() + self.rates.perigee.abs();
        RATE_MARGIN * speed_scale * mask.max_rate(&orbit, frame)
    }
}

/// The naive UTC clock of the study, its TAI origin, the Earth orientation source, and the Sun on
/// the epoch's TT.
struct Clock<'a> {
    start_naive_ns: i128,
    tai0_ns: i128,
    eop: EopSource<'a>,
    sun: AnalyticSun,
}

/// Where an instant of the study could not be taken.
#[derive(Clone, Copy)]
enum Fault {
    Time,
    Frame,
    EarthOrientation,
    /// The satellite is not above the ellipsoid, where a zone's function is not defined.
    BelowSurface,
}

impl Clock<'_> {
    /// The UTC label `t` seconds past the epoch on the naive coordinate, and the TAI seconds since
    /// the epoch.
    fn at(&self, t: f64) -> Result<(UtcDateTime, f64), Fault> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a validated study keeps t·1e9 far inside i128; the cast saturates otherwise"
        )]
        let ns = self.start_naive_ns + (t * NS_PER_SECOND).round() as i128;
        let label = UtcDateTime::from_naive_ns_since_j2000(ns, false).ok_or(Fault::Time)?;
        let tai = utc_to_tai(label).map_err(|_| Fault::Time)?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "a study's span in ns is far below 2^63; the quotient keeps 53 bits of it"
        )]
        let dt = (tai.ns_since_j2000() - self.tai0_ns) as f64 / NS_PER_SECOND;
        Ok((label, dt))
    }

    /// The instant `dt` TAI seconds past the epoch on the naive UTC coordinate, at the nanosecond.
    fn naive(&self, dt: f64) -> Result<f64, Fault> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a validated study keeps dt·1e9 far inside i128; the cast saturates otherwise"
        )]
        let ns = self.tai0_ns + (dt * NS_PER_SECOND).round() as i128;
        let tai = Epoch::<Tai>::from_ns_since_j2000(ns).ok_or(Fault::Time)?;
        let label = tai_to_utc(tai).map_err(|_| Fault::Time)?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "a study's span in ns is far below 2^63; the quotient keeps 53 bits of it"
        )]
        let t = (label.naive_ns_since_j2000() - self.start_naive_ns) as f64 / NS_PER_SECOND;
        Ok(t)
    }

    /// The GCRF to ITRF transform `t` seconds past the epoch, and the TAI seconds since the epoch.
    fn frame(&self, t: f64) -> Result<(Transform<Gcrf, Itrf>, f64), Fault> {
        let (label, dt) = self.at(t)?;
        let eo = earth_orientation_at(label, self.eop).map_err(|e| match e {
            EarthOrientationError::Eop(_) => Fault::EarthOrientation,
            _ => Fault::Time,
        })?;
        let o = eo.orientation;
        let zero = Angle::from_radians(0.0);
        let transform =
            gcrf_to_itrf(o.ut1, o.tt, o.xp, o.yp, zero, zero, o.lod_seconds).ok_or(Fault::Frame)?;
        Ok((transform, dt))
    }

    /// The satellite's ITRF position `t` seconds past the epoch.
    fn itrf(&self, satellite: &Satellite, t: f64) -> Result<Vec3, Fault> {
        let (transform, dt) = self.frame(t)?;
        Ok(transform
            .position(Position::<Gcrf>::new(satellite.position(dt)))
            .vector)
    }
}

/// The epoch as a UTC label, from its label on the scenario's time scale.
fn epoch_utc(scenario: &Scenario) -> Result<UtcDateTime, LeapError> {
    let naive = scenario.epoch.naive_ns_since_j2000();
    let tai = match scenario.time_system {
        TimeSystem::Utc => return Ok(scenario.epoch),
        TimeSystem::Tai => Epoch::<Tai>::from_ns_since_j2000(naive),
        TimeSystem::Tt => Epoch::<Tt>::from_ns_since_j2000(naive).map(tt_to_tai),
    }
    .ok_or(LeapError::OutsideCalendar)?;
    tai_to_utc(tai)
}

fn satellites(scenario: &Scenario) -> Vec<Satellite> {
    let force = scenario.force_model;
    let mu = force.gm_km3_s2() * M3_PER_KM3;
    let names = scenario.satellite_names();
    let mut out = Vec::with_capacity(names.len());
    let mut names = names.into_iter();
    let mut push = |elements| {
        // `satellite_names` lists one name per satellite, in this same order.
        let name = names.next().unwrap_or_default();
        out.push(Satellite::new(name, elements, force));
    };
    for o in &scenario.orbits {
        push(KeplerianElements {
            semi_major_axis: o.semi_major_axis_km * M_PER_KM,
            eccentricity: o.eccentricity,
            inclination: Angle::from_degrees(o.inclination_deg),
            raan: Angle::from_degrees(o.raan_deg),
            arg_periapsis: Angle::from_degrees(o.arg_of_pericenter_deg),
            true_anomaly: Angle::from_degrees(o.true_anomaly_deg),
            mu,
        });
    }
    for w in &scenario.walkers {
        walker(w, mu).generate(&mut push);
    }
    out
}

/// The generator of a Walker section, under the gravitational parameter `mu`, m³/s².
fn walker(w: &WalkerShell, mu: f64) -> Walker {
    Walker {
        pattern: match w.pattern {
            WalkerPattern::Delta => spacelab_constellation::WalkerPattern::Delta,
            WalkerPattern::Star => spacelab_constellation::WalkerPattern::Star,
        },
        inclination: Angle::from_degrees(w.inclination_deg),
        planes: w.planes,
        per_plane: w.per_plane,
        phasing: w.phasing,
        semi_major_axis: w.semi_major_axis_km * M_PER_KM,
        mu,
    }
}

/// Run `scenario`, which reads no data file: [`run_with`] and no [`Inputs`].
///
/// # Errors
///
/// [`RunError::Invalid`] if it breaks a rule of [`Scenario::validate`], [`RunError::Epoch`] if
/// its epoch cannot be placed on UTC, and [`RunError::Input`] if it declares a data file. Everything
/// that fails later fails one output, as a [`Refusal`] in its result.
///
/// ```
/// use spacelab_scenario::{Kind, Payload, Status, parse_scenario, run};
///
/// let scenario = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = One camera
/// EPOCH = 2026-01-01T00:00:00
/// TIME_SYSTEM = UTC
/// DURATION = 60 [s]
/// FORCE_MODEL = TWO_BODY
/// GM = 398600.4418 [km**3/s**2]
/// EARTH_ORIENTATION = NONE
///
/// ORBIT_START
/// NAME = SAT-A
/// SEMI_MAJOR_AXIS = 7000 [km]
/// ECCENTRICITY = 0
/// INCLINATION = 98 [deg]
/// RA_OF_ASC_NODE = 0 [deg]
/// ARG_OF_PERICENTER = 0 [deg]
/// TRUE_ANOMALY = 0 [deg]
/// ORBIT_STOP
///
/// SENSOR_START
/// NAME = CAM
/// FOV = CONE
/// HALF_ANGLE = 30 [deg]
/// SENSOR_STOP
///
/// OUTPUT_START
/// TYPE = KFOLD_COVERAGE
/// SENSOR = CAM
/// OUTPUT_STOP
/// ",
/// )?;
/// let study = run(&scenario)?;
/// let Status::Done { payload: Payload::KfoldCoverage(k), .. } = &study.outputs[0].status else {
///     panic!("the coverage was not computed");
/// };
/// // One satellite: the area seen at least once is its footprint's cap, inside an enclosure.
/// let area = k.at_least_sr[0];
/// let Kind::Enclosure { lower, upper } = area.kind else {
///     panic!("an area is an enclosure");
/// };
/// assert!(lower <= area.value && area.value <= upper);
/// Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn run(scenario: &Scenario) -> Result<Study, RunError> {
    run_with(scenario, &Inputs::default())
}

/// Run `scenario` on the Earth orientation series in `inputs`: [`run_with_data`] and no
/// [`DataFiles`].
///
/// # Errors
///
/// As [`run`], and [`RunError::Input`] if a file the scenario declares is missing or does not
/// parse, or a file it does not use was given.
pub fn run_with(scenario: &Scenario, inputs: &Inputs<'_>) -> Result<Study, RunError> {
    run_with_data(scenario, inputs, &DataFiles::default())
}

/// Run `scenario` on the data files in `inputs` and `data`; the record names each by its SHA-256,
/// in the order Earth orientation, space weather, catalogue.
///
/// # Errors
///
/// As [`run_with`], for the files of `data` as for the series of `inputs`.
pub fn run_with_data(
    scenario: &Scenario,
    inputs: &Inputs<'_>,
    data: &DataFiles<'_>,
) -> Result<Study, RunError> {
    scenario.validate().map_err(RunError::Invalid)?;
    let epoch = epoch_utc(scenario).map_err(RunError::Epoch)?;
    let tai0 = utc_to_tai(epoch).map_err(RunError::Epoch)?;
    let eop =
        earth_orientation_input(scenario.earth_orientation, inputs).map_err(RunError::Input)?;
    let space_weather = data_file(scenario, SPACE_WEATHER_ROLE, data.space_weather)
        .and_then(|bytes| bytes.map(space_weather_input).transpose())
        .map_err(RunError::Input)?;
    let mu = scenario.force_model.gm_km3_s2() * M3_PER_KM3;
    let catalogue = data_file(scenario, CATALOGUE_ROLE, data.catalogue)
        .and_then(|bytes| bytes.map(|b| catalogue_input(b, mu)).transpose())
        .map_err(RunError::Input)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "TT ns past J2000 within the calendar; the quotient keeps 53 bits of it"
    )]
    let tt0_s = tai_to_tt(tai0).ns_since_j2000() as f64 / NS_PER_SECOND;
    let clock = Clock {
        start_naive_ns: epoch.naive_ns_since_j2000(),
        tai0_ns: tai0.ns_since_j2000(),
        eop: eop
            .as_ref()
            .map_or(EopSource::NoEop, |(s, _)| EopSource::Series(s)),
        sun: AnalyticSun {
            epoch_j2000_seconds: tt0_s,
        },
    };
    let leap = leap_table_status();
    let record = Record {
        scenario_sha256: crate::digest::sha256(crate::write_scenario(scenario).as_bytes()),
        library: env!("CARGO_PKG_NAME"),
        library_version: env!("CARGO_PKG_VERSION"),
        library_revision: Revision::of_this_build(),
        epoch_utc: epoch,
        leap_seconds: (leap.list_updated, leap.list_expires),
        earth_orientation: scenario.earth_orientation,
        integrator: INTEGRATOR,
        inputs: eop
            .iter()
            .map(|(_, r)| *r)
            .chain(space_weather.iter().map(|(_, r)| *r))
            .chain(catalogue.iter().map(|(_, r)| *r))
            .collect(),
    };
    let sats = satellites(scenario);
    let orbits = catalogue.as_ref().map_or(&[][..], |(o, _)| o.as_slice());
    let data = Data {
        catalogue: orbits,
        drivers: space_weather.as_ref().and_then(|(d, _)| d.as_ref()),
    };
    let outputs = scenario
        .outputs
        .iter()
        .map(|o| output(scenario, &clock, &sats, &data, &o.request))
        .collect();
    Ok(Study { record, outputs })
}

/// The day an MJD at 0h names; `None` off the day or outside the calendar.
fn mjd_day(mjd: f64) -> Option<(i32, u8, u8)> {
    if mjd.fract() != 0.0 || !mjd.is_finite() || mjd.abs() > 1e9 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a whole number of magnitude at most 1e9, checked above"
    )]
    let day = mjd as i64;
    civil_from_days(day - MJD_OF_1970)
}

/// The role of the data file `request` reads besides the Earth orientation series, if any.
const fn reads(request: &Request) -> Option<&'static str> {
    match request {
        Request::CollisionRisk(_) => Some(CATALOGUE_ROLE),
        Request::Lifetime(l) if l.atmosphere.reads_space_weather() => Some(SPACE_WEATHER_ROLE),
        _ => None,
    }
}

/// The bytes of the data file of `role` for a reader, if an output of `scenario` reads one; a file
/// it reads and was not given is missing, one given that nothing reads is unused.
fn data_file<'a>(
    scenario: &Scenario,
    role: &'static str,
    bytes: Option<&'a [u8]>,
) -> Result<Option<&'a [u8]>, InputError> {
    let read = scenario
        .outputs
        .iter()
        .any(|o| reads(&o.request) == Some(role));
    match (read, bytes) {
        (false, None) => Ok(None),
        (false, Some(_)) => Err(InputError::Unused(role)),
        (true, None) => Err(InputError::Missing(role)),
        (true, Some(b)) => Ok(Some(b)),
    }
}

/// The Earth orientation series the scenario declares, parsed, with its record entry.
fn earth_orientation_input(
    declared: EarthOrientation,
    inputs: &Inputs<'_>,
) -> Result<Option<(EopSeries, InputRecord)>, InputError> {
    let bytes = match (declared, inputs.eop) {
        (EarthOrientation::None, None) => return Ok(None),
        (EarthOrientation::None, Some(_)) => return Err(InputError::Unused(EOP_ROLE)),
        (EarthOrientation::IersFinals2000A, None) => return Err(InputError::Missing(EOP_ROLE)),
        (EarthOrientation::IersFinals2000A, Some(bytes)) => bytes,
    };
    let unreadable = |line| InputError::Unreadable {
        role: EOP_ROLE,
        line,
    };
    let text = core::str::from_utf8(bytes).map_err(|_| InputError::NotText(EOP_ROLE))?;
    let series = EopSeries::parse_finals2000a(text).map_err(|e| {
        unreadable(match e {
            EopError::Field { line, .. } | EopError::NotMonotonic { line } => Some(line),
            _ => None,
        })
    })?;
    let samples = series.samples();
    let day = |s: Option<&spacelab::eop::EopSample>| s.and_then(|s| mjd_day(s.mjd));
    // `parse_finals2000a` refuses an empty series, so both ends exist; a row off 0h is refused.
    let (Some(first_day), Some(last_day)) = (day(samples.first()), day(samples.last())) else {
        return Err(unreadable(None));
    };
    let observed = samples
        .iter()
        .rev()
        .find(|s| s.bulletin_a.quality == EopQuality::Final);
    let record = InputRecord {
        role: EOP_ROLE,
        format: declared.keyword(),
        sha256: crate::digest::sha256(bytes),
        first_day,
        last_day,
        last_observed_day: day(observed),
    };
    Ok(Some((series, record)))
}

/// The catalogue's orbits by their apsides on the gravitational parameter `mu` (m³/s²), with its
/// record entry: the days of its earliest and latest element set, every one of which is fitted to
/// observations, so the last is also the last observed. A line that is not a set's first or second
/// is a three-line set's name, unless it opens with `2 `; blank lines are skipped.
fn catalogue_input(bytes: &[u8], mu: f64) -> Result<(Vec<Apsides>, InputRecord), InputError> {
    let unreadable = |line| InputError::Unreadable {
        role: CATALOGUE_ROLE,
        line,
    };
    let text = core::str::from_utf8(bytes).map_err(|_| InputError::NotText(CATALOGUE_ROLE))?;
    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(k, l)| (k + 1, l))
        .collect();
    let mut orbits = Vec::new();
    let mut epochs = Vec::new();
    let mut k = 0;
    while let Some(&(at, first)) = lines.get(k) {
        if first.starts_with("2 ") {
            return Err(unreadable(Some(at)));
        }
        let name = !first.starts_with("1 ");
        k += usize::from(name);
        let (Some(&(at1, one)), Some(&(at2, two))) = (lines.get(k), lines.get(k + 1)) else {
            return Err(unreadable(Some(lines.get(k).map_or(at, |l| l.0))));
        };
        if !one.starts_with("1 ") {
            return Err(unreadable(Some(at1)));
        }
        let set = ElementSet::from_tle(one, two).map_err(|_| unreadable(Some(at1)))?;
        // `from_tle` has read the Kozai mean motion, revolutions per day, from these columns.
        let revolutions_per_day: f64 = two
            .get(52..63)
            .and_then(|f| f.trim().parse().ok())
            .ok_or_else(|| unreadable(Some(at2)))?;
        let n = revolutions_per_day * core::f64::consts::TAU / SECONDS_PER_DAY;
        let a = libm::cbrt(mu / (n * n));
        if !(a.is_finite() && a > 0.0) {
            return Err(unreadable(Some(at2)));
        }
        let e = set.eccentricity();
        orbits.push(Apsides {
            perigee: a * (1.0 - e),
            apogee: a * (1.0 + e),
        });
        epochs.push(set.epoch());
        k += 2;
    }
    let ns = |d: &&UtcDateTime| d.naive_ns_since_j2000();
    let (Some(&first), Some(&last)) = (epochs.iter().min_by_key(ns), epochs.iter().max_by_key(ns))
    else {
        return Err(unreadable(None));
    };
    let day = |d: UtcDateTime| (d.year(), d.month(), d.day());
    let record = InputRecord {
        role: CATALOGUE_ROLE,
        format: CATALOGUE_FORMAT,
        sha256: crate::digest::sha256(bytes),
        first_day: day(first),
        last_day: day(last),
        last_observed_day: Some(day(last)),
    };
    Ok((orbits, record))
}

/// What the data files of a run hold, for the outputs that read them.
struct Data<'a> {
    /// The catalogue's orbits, empty when no output reads one.
    catalogue: &'a [Apsides],
    /// The measured space-weather history, when an output reads one and it is long enough to warm
    /// up.
    drivers: Option<&'a Drivers>,
}

/// The measured space-weather history as a decay reads it, and the Unix seconds `[from, to)` a decay
/// may read it over.
struct Drivers {
    history: DriverHistory,
    from_unix: f64,
    to_unix: f64,
    /// The last observed day, days since 1970-01-01: the present a forecast stands on.
    present_day: i64,
    /// The solar-cycle minima the observed flux names, days since 1970-01-01, oldest first.
    minima_days: Vec<i64>,
}

/// The day number since 1970-01-01 of a calendar date and the date, or `None` for a date the
/// calendar does not have.
fn calendar_day(year: i32, month: u32, day: u32) -> Option<(i64, (i32, u8, u8))> {
    let date = (year, u8::try_from(month).ok()?, u8::try_from(day).ok()?);
    let number = days_from_civil(date.0, date.1, date.2);
    (civil_from_days(number) == Some(date)).then_some((number, date))
}

/// The date in a space-weather line's `DATE` column, `YYYY-MM-DD`, if the calendar has it.
fn line_date(line: &str) -> Option<(i32, u8, u8)> {
    let mut parts = line.split(',').next()?.split('-');
    let year = parts.next()?.trim().parse().ok()?;
    let month = parts.next()?.trim().parse().ok()?;
    let day = parts.next()?.trim().parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    calendar_day(year, month, day).map(|(_, date)| date)
}

/// A space-weather row with its line, its day number since 1970-01-01 and its date.
struct Row {
    line: usize,
    day: SpaceWeatherDay,
    number: i64,
    date: (i32, u8, u8),
}

/// The space-weather history, with its record entry: the days of its first and last row and of its
/// last observed one (`F10.7_DATA_TYPE` `OBS`; forecast rows follow it).
///
/// Each line up to the last observed one, other than a blank one or a `DATE` header, goes through
/// `parse_space_weather` alone and must give one row, on a calendar date, with every index a decay
/// reads finite, and those rows must be consecutive days. The lines after it are forecasts no decay
/// reads, each read for its date alone: the monthly `PRM` rows carry no `Ap`. The rows are
/// the history, warmed up over SDTM-1's `HISTORY`; the instants a decay may read run from the
/// table's first day to the end of the day whose centred 81-day mean is the last with no forecast
/// day in it. `None` for the history when no instant is left.
fn space_weather_input(bytes: &[u8]) -> Result<(Option<Drivers>, InputRecord), InputError> {
    let unreadable = |line| InputError::Unreadable {
        role: SPACE_WEATHER_ROLE,
        line,
    };
    let text = core::str::from_utf8(bytes).map_err(|_| InputError::NotText(SPACE_WEATHER_ROLE))?;
    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .map(|(k, l)| (k + 1, l.trim()))
        .filter(|(_, l)| !l.is_empty() && !l.starts_with("DATE"))
        .collect();
    // `F10.7_DATA_TYPE` is column 26.
    let read = lines
        .iter()
        .rposition(|(_, l)| l.split(',').nth(26).is_some_and(|q| q.trim() == "OBS"))
        .map_or(0, |i| i + 1);
    let mut measured: Vec<Row> = Vec::with_capacity(read);
    for &(at, line) in &lines[..read] {
        let parsed = parse_space_weather(line);
        let [day] = parsed.as_slice() else {
            return Err(unreadable(Some(at)));
        };
        let finite = [
            day.ap,
            day.f107_observed,
            day.f107_center81,
            day.f107_last81,
        ]
        .iter()
        .chain(&day.ap3h)
        .all(|x| x.is_finite());
        let Some((number, date)) = calendar_day(day.year, day.month, day.day).filter(|_| finite)
        else {
            return Err(unreadable(Some(at)));
        };
        measured.push(Row {
            line: at,
            day: *day,
            number,
            date,
        });
    }
    let mut forecast = Vec::with_capacity(lines.len() - read);
    for &(at, line) in &lines[read..] {
        forecast.push(line_date(line).ok_or_else(|| unreadable(Some(at)))?);
    }
    let mut dates = measured.iter().map(|r| r.date).chain(forecast);
    let Some(first_day) = dates.next() else {
        return Err(unreadable(None));
    };
    let last_day = dates.last().unwrap_or(first_day);
    if let Some(gap) = measured.windows(2).find(|w| w[1].number != w[0].number + 1) {
        return Err(unreadable(Some(gap[1].line)));
    }
    let record = InputRecord {
        role: SPACE_WEATHER_ROLE,
        format: SPACE_WEATHER_FORMAT,
        sha256: crate::digest::sha256(bytes),
        first_day,
        last_day,
        last_observed_day: measured.last().map(|r| r.date),
    };
    let days: Vec<SpaceWeatherDay> = measured.iter().map(|r| r.day).collect();
    // `DriverHistory::from_days`'s table opens after the days its warm-up takes: at least one,
    // whose flux its first day reads as the day before's.
    let warm = HISTORY.div_ceil(INTERVALS_PER_DAY).max(1);
    let drivers =
        DriverHistory::from_days(&days, SDTM_FIELD.storm(), HISTORY).and_then(|history| {
            let from = measured.get(warm)?.number;
            let to = measured.last()?.number - (FLUX_WINDOW - 1) / 2 + 1;
            #[expect(
                clippy::cast_precision_loss,
                reason = "a day number, far below 2^53 seconds when times 86 400"
            )]
            let (from_unix, to_unix) = (from as f64 * SECONDS_PER_DAY, to as f64 * SECONDS_PER_DAY);
            let flux: Vec<f64> = days.iter().map(|d| d.f107_observed).collect();
            let present_day = measured.last()?.number;
            (from_unix < to_unix).then(|| Drivers {
                history,
                from_unix,
                to_unix,
                present_day,
                minima_days: cycle_minima(&flux)
                    .into_iter()
                    .map(|k| measured[k].number)
                    .collect(),
            })
        });
    Ok((drivers, record))
}

impl Record {
    /// Whether this record describes a run of `scenario` on `inputs` and no other data file:
    /// [`Record::check_data`] and no [`DataFiles`].
    ///
    /// # Errors
    ///
    /// The first [`RecordMismatch`] found.
    pub fn check(&self, scenario: &Scenario, inputs: &Inputs<'_>) -> Result<(), RecordMismatch> {
        self.check_data(scenario, inputs, &DataFiles::default())
    }

    /// Whether this record describes a run of `scenario` on `inputs` and `data` by this build: the
    /// same scenario digest, the same library, version and revision, and the same digest for every
    /// data file, none missing and none extra. Re-running such a scenario gives the same results
    /// bytes.
    ///
    /// # Errors
    ///
    /// The first [`RecordMismatch`] found, the data files in the record's order.
    pub fn check_data(
        &self,
        scenario: &Scenario,
        inputs: &Inputs<'_>,
        data: &DataFiles<'_>,
    ) -> Result<(), RecordMismatch> {
        if self.scenario_sha256 != crate::digest::sha256(crate::write_scenario(scenario).as_bytes())
        {
            return Err(RecordMismatch::Scenario);
        }
        if (self.library, self.library_version, self.library_revision)
            != (
                env!("CARGO_PKG_NAME"),
                env!("CARGO_PKG_VERSION"),
                Revision::of_this_build(),
            )
        {
            return Err(RecordMismatch::Library);
        }
        for (role, bytes) in [
            (EOP_ROLE, inputs.eop),
            (SPACE_WEATHER_ROLE, data.space_weather),
            (CATALOGUE_ROLE, data.catalogue),
        ] {
            let recorded = self.inputs.iter().find(|i| i.role == role);
            match (recorded, bytes) {
                (None, None) => {}
                (Some(r), Some(b)) if r.sha256 == crate::digest::sha256(b) => {}
                _ => return Err(RecordMismatch::Input(role)),
            }
        }
        Ok(())
    }
}

/// Why a [`Record`] does not describe a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecordMismatch {
    /// The scenario's digest differs.
    Scenario,
    /// The library, its version or its revision differs.
    Library,
    /// A data file's digest differs, or the file is missing on one side.
    Input(&'static str),
}

/// The runner integrates nothing: every output is in closed form or scans a closed form.
const INTEGRATOR: Integrator = Integrator::None {
    reason: "Each satellite moves by Kepler's equation at its epoch elements, advanced at the secular J2 rates when the force model has them, solved in closed form at each instant.",
};

const ORBITS_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/keplerian_elements.mac",
        "derivations/walker_phasing.mac",
        "crates/spacelab-scenario/tests/run.rs",
    ],
    assumptions: &[
        "The elements are osculating in GCRF at the epoch, as the scenario states them.",
    ],
    limitations: &[],
};

const ACCESS_GATES: &[&str] = &[
    "derivations/step_bound.mac",
    "derivations/access_station_geometry.mac",
    "derivations/root_reference_roots.mac",
    "crates/spacelab-scenario/tests/run.rs",
];

const ACCESS_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: ACCESS_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate.",
        "A window edge cut at the study's start or end is that end, EXACT.",
        "The elevation is geometric: no refraction.",
        "No Earth orientation data: UT1 = UTC, xp = yp = 0.",
    ],
    limitations: &[
        "docs/limitations.md#lim-eop-zeroed",
        "docs/limitations.md#lim-refraction",
        "docs/limitations.md#lim-light-time",
        "docs/limitations.md#lim-scan-floor",
    ],
};

const ACCESS_EOP_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: ACCESS_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate.",
        "A window edge cut at the study's start or end is that end, EXACT.",
        "The elevation is geometric: no refraction.",
        "UT1 - UTC, the pole and LOD are interpolated from the supplied IERS series; the celestial-pole offsets dX, dY are not applied.",
    ],
    limitations: &[
        "docs/limitations.md#lim-refraction",
        "docs/limitations.md#lim-light-time",
        "docs/limitations.md#lim-scan-floor",
    ],
};

const KFOLD_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/footprint3.mac",
        "derivations/cone_footprint.mac",
        "derivations/kfold_coverage_area.mac",
        "derivations/outward_rounding.mac",
        "crates/spacelab-scenario/tests/run.rs",
    ],
    assumptions: &[
        "Footprints are caps on a sphere of radius 6378137 m, not on the ellipsoid.",
        "The footprint half-angles are under H-libm, not outward-rounded; the enclosure holds the area of those caps.",
        "Each footprint's position is its satellite's ITRF position at the epoch, under the run's Earth orientation; the areas do not depend on it.",
    ],
    limitations: &["docs/limitations.md#lim-two-nadirs"],
};

const ZONE_GATES: &[&str] = &[
    "derivations/step_bound.mac",
    "derivations/access_zone_elevation.mac",
    "derivations/zone_meridian_crossing.mac",
    "derivations/ellipsoid_geodesic.mac",
    "derivations/root_reference_roots.mac",
    "crates/spacelab-scenario/tests/zones.rs",
];

const ZONE_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: ZONE_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate.",
        "A window edge cut at the study's start or end is that end, EXACT.",
        "The elevation is geometric: no refraction.",
        "No Earth orientation data: UT1 = UTC, xp = yp = 0.",
        "Zone edges are the shortest geodesics on WGS 84; a point within 1e-6 m of an edge is in the zone.",
    ],
    limitations: &[
        "docs/limitations.md#lim-eop-zeroed",
        "docs/limitations.md#lim-refraction",
        "docs/limitations.md#lim-light-time",
        "docs/limitations.md#lim-scan-floor",
        "docs/limitations.md#lim-zone-boundary",
    ],
};

const ZONE_EOP_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: ZONE_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate.",
        "A window edge cut at the study's start or end is that end, EXACT.",
        "The elevation is geometric: no refraction.",
        "UT1 - UTC, the pole and LOD are interpolated from the supplied IERS series; the celestial-pole offsets dX, dY are not applied.",
        "Zone edges are the shortest geodesics on WGS 84; a point within 1e-6 m of an edge is in the zone.",
    ],
    limitations: &[
        "docs/limitations.md#lim-refraction",
        "docs/limitations.md#lim-light-time",
        "docs/limitations.md#lim-scan-floor",
        "docs/limitations.md#lim-zone-boundary",
    ],
};

const TRACK_GATES: &[&str] = &[
    "derivations/keplerian_elements.mac",
    "derivations/gcrf_itrf_chain.mac",
    "derivations/wgs84_geodesy.mac",
    "crates/spacelab-scenario/tests/exports.rs",
];

const TRACK_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: TRACK_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate.",
        "No Earth orientation data: UT1 = UTC, xp = yp = 0.",
        "Latitude and height are geodetic on WGS 84.",
    ],
    limitations: &["docs/limitations.md#lim-eop-zeroed"],
};

const TRACK_EOP_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: TRACK_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate.",
        "UT1 - UTC, the pole and LOD are interpolated from the supplied IERS series; the celestial-pole offsets dX, dY are not applied.",
        "Latitude and height are geodetic on WGS 84.",
    ],
    limitations: &[],
};

const SEPARATION_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/walker_min_separation.mac",
        "crates/spacelab-scenario/tests/zones.rs",
    ],
    assumptions: &[
        "Every node and every argument of latitude of a shell turns at common rates, as two-body and secular J2 motion turn them.",
        "The enclosures carry a first-order round-off allowance under H-libm, not outward rounding: their ends are rounded to nearest; each value is its enclosure's midpoint.",
    ],
    limitations: &["docs/limitations.md#lim-separation-scope"],
};

const ECLIPSE_GATES: &[&str] = &[
    "derivations/eclipse_beta.mac",
    "derivations/eclipse_beta.gp",
    "derivations/analytic_ephemeris.mac",
    "crates/spacelab-propagation/tests/eclipse.rs",
    "crates/spacelab-scenario/tests/feasibility.rs",
];

const BETA_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: ECLIPSE_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate; the Sun and the orbit plane are evaluated at the TAI seconds past the epoch.",
        "Each orbit is circular; its plane turns about the pole of date at the epoch at the force model's secular node rate, zero under TWO_BODY.",
        "The node and the inclination are read as J2000 mean equator and equinox values; the frame bias, under 0.03 arcsec, is left out.",
        "The Sun is the analytic series AnalyticSun, good to 0.0132 deg, on TT seconds past J2000.",
        "Every value is under H-libm, not outward-rounded.",
    ],
    limitations: &["docs/limitations.md#lim-eclipse-beta"],
};

const ECLIPSE_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: ECLIPSE_GATES,
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate; the Sun and the orbit plane are evaluated at the TAI seconds past the epoch.",
        "Each orbit is circular; its plane turns about the pole of date at the epoch at the force model's secular node rate, zero under TWO_BODY.",
        "A revolution is one turn of the argument of latitude: 2 pi/n under TWO_BODY, 2 pi/(Mdot + omegadot) under J2_SECULAR.",
        "The node and the inclination are read as J2000 mean equator and equinox values; the frame bias, under 0.03 arcsec, is left out.",
        "The Sun is the analytic series AnalyticSun, good to 0.0132 deg, on TT seconds past J2000; the cones take its distance at the epoch.",
        "The Earth is a sphere of radius 6378137 m: a cylinder of that radius, and the umbra and penumbra cones of that sphere and the Sun.",
        "MEAN_SHADOW is the library's 40-point quadrature, given as the enclosure of the umbra and penumbra fractions it lies between; it has no error bound of its own.",
        "Season edges are scanned on TAI seconds past the epoch and mapped back to the naive UTC coordinate at the nanosecond; their error adds 1e-9 s for that mapping. An edge cut at the study's start or end is that end, EXACT.",
        "LEAST_BETA's value is its lower end and LONGEST_ECLIPSE's its upper end: the safe side for a battery.",
        "Every value is under H-libm, not outward-rounded: each enclosure's ends are rounded to nearest, not outward.",
    ],
    limitations: &["docs/limitations.md#lim-eclipse-beta"],
};

const POWER_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/power_budget.mac",
        "derivations/power_budget.gp",
        "derivations/power_margin_floor.mac",
        "derivations/power_margin_floor.gp",
        "derivations/eclipse_beta.mac",
        "derivations/eclipse_beta.gp",
        "derivations/analytic_ephemeris.mac",
        "crates/spacelab-propagation/tests/power.rs",
        "crates/spacelab-propagation/tests/eclipse.rs",
        "crates/spacelab-scenario/tests/feasibility.rs",
    ],
    assumptions: &[
        "Times are seconds past the epoch on the naive UTC coordinate; the Sun and the orbit plane are evaluated at the TAI seconds past the epoch.",
        "Each orbit is circular; its plane turns about the pole of date at the epoch at the force model's secular node rate, zero under TWO_BODY.",
        "A revolution is one turn of the argument of latitude: 2 pi/n under TWO_BODY, 2 pi/(Mdot + omegadot) under J2_SECULAR.",
        "The node and the inclination are read as J2000 mean equator and equinox values; the frame bias, under 0.03 arcsec, is left out.",
        "The Sun is the analytic series AnalyticSun, good to 0.0132 deg, on TT seconds past J2000; the irradiance is 1361 W/m**2 at 1 au over the square of its distance in au.",
        "Over each revolution the orbit plane, the Sun and the load are fixed; one flat panel, unshadowed by the body, with no albedo or Earth infrared on it.",
        "The Earth is a sphere of radius 6378137 m; under CONES each figure is the enclosure of the umbra and the penumbra taken as sharp shadows, under CYLINDER its ends coincide.",
        "Each value is its enclosure's safe end: the lower end of MEAN_COSINE, MEAN_ARRAY_POWER, ARRAY_ENERGY and MARGIN, the upper end of ECLIPSE_HALF_ANGLE, ECLIPSE_DURATION and DEPTH_OF_DISCHARGE.",
        "The worst sample is the least lower end of MARGIN over the samples and the first of equals; the study's worst may lie between samples, and is bounded below by STUDY_MARGIN_FLOOR.",
        "Every instant of the study is within half the longest TAI gap between samples of one sample: its beta is within BETA_NET_RADIUS of that sample's, (|Omegadot| + 37300 deg per Julian century) times the half gap, and its Sun's distance within SUN_DISTANCE_NET_RADIUS, 510 m/s times the half gap, the rate of AnalyticSun's distance series bounded by its coefficients.",
        "STUDY_MARGIN_FLOOR is at or below the lower end of MARGIN at every instant of the study: the least over the samples of that lower end less the library's bound of its change over the two nets, T/(2 pi eta_d) [(k+ - k) 2 pi mu + k+ (Lambda h + 2 de (c + h))], the sum rounded upward and the difference downward; the eclipse onset's square root enters through de, the half-angle's change taken at the net's corners, and no monotonicity in beta is assumed. The study's least lower end of MARGIN lies between STUDY_MARGIN_FLOOR and WORST_MARGIN.",
        "CAPACITY is taken at 3600 J per W*h.",
        "Every value is under H-libm, not outward-rounded: each enclosure's ends are rounded to nearest, not outward.",
    ],
    limitations: &[
        "docs/limitations.md#lim-power-budget",
        "docs/limitations.md#lim-eclipse-beta",
    ],
};

const THERMAL_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/thermal_balance.mac",
        "derivations/thermal_balance.gp",
        "derivations/power_budget.mac",
        "derivations/eclipse_beta.mac",
        "crates/spacelab-propagation/tests/thermal.rs",
        "crates/spacelab-propagation/src/thermal.rs",
        "crates/spacelab-scenario/tests/feasibility.rs",
    ],
    assumptions: &[
        "Each orbit is circular; its radius and its revolution, one turn of the argument of latitude, are the satellite's: 2 pi/n under TWO_BODY, 2 pi/(Mdot + omegadot) under J2_SECULAR.",
        "The beta angle, the Sun's distance, the albedo and the Earth's infrared of each case are the request's, fixed over the revolution; no instant of the study is evaluated.",
        "One isothermal node with one flat radiator fixed in RSW, grey and diffuse, no conduction and no view of the plate to the body.",
        "The Earth is a sphere of radius 6378137 m with uniform albedo and infrared exitance; the albedo on the plate is bounded between the visible cap's least and greatest solar zenith, not modelled.",
        "The irradiance is 1361 W/m**2 at 1 au over the square of the Sun's distance in au; under CONES the lower end takes the penumbra as dark and the upper end the umbra, under CYLINDER they coincide.",
        "Each value is the end its case reads: the upper end in the hot case and the lower end in the cold, except TIME_CONSTANT, whose value is the end belonging to that case's EQUILIBRIUM, the lower end in the hot case.",
        "MINIMUM and MAXIMUM are the orbit-periodic solution's, found by the library's DOP853 shooting over one revolution within 1e-12 of the bracket's top and the integrator's 1e-15 tolerance; that integration is the node's temperature, not the satellites' motion, which the INTEGRATOR line describes.",
        "TIME_CONSTANT is linearised about the orbit-average equilibrium; ITERATIONS is the shooting's, the greater of the two ends'.",
        "Every value is under H-libm, not outward-rounded: each enclosure's ends are rounded to nearest, not outward.",
    ],
    limitations: &["docs/limitations.md#lim-thermal-one-node"],
};

const DELTA_V_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/delta_v_budget.mac",
        "derivations/delta_v_budget.gp",
        "crates/spacelab-propagation/tests/delta_v.rs",
        "crates/spacelab-astro/src/lowthrust.rs",
        "crates/spacelab-scenario/tests/feasibility.rs",
    ],
    assumptions: &[
        "Each item is the library's at its inputs in SI: kilometres times 1000, degrees through Angle::from_degrees, GM in km**3/s**2 times 1e9.",
        "Impulsive burns between circular orbits and the transfer and phasing ellipses that join them, about a point mass; no launch-vehicle performance, finite-burn loss or mass ratio.",
        "Plane spreading takes GM, J2 and its reference radius from the force model, with the first-order secular node rate only; under TWO_BODY J2 is 0 on a radius of 6378137 m, the node does not precess and the item is refused (NO_PRECESSION).",
        "EDELBAUM's circular speeds are sqrt(GM/r) at its two radii; the spiral is the averaged optimum at constant acceleration.",
        "A DRAG_MAKEUP or AVOIDANCE item is a rate, RATE, spent over its DURATION: its DELTA_V is the product rounded to nearest, and TOTAL adds the product rounded upward.",
        "TOTAL is the sum of (1 + MARGIN) DELTA_V over the items with every sum and product rounded upward: at or above the exact sum of the items as stored. FITS = YES only when TOTAL is at most CAPACITY, so the verdict errs on the refusing side.",
        "Every item is under H-libm, not outward-rounded.",
    ],
    limitations: &["docs/limitations.md#lim-delta-v-budget"],
};

/// The assumptions every lifetime screening shares, whatever its atmosphere, with the sentence on
/// its window, `WINDOW` unless the screening is a forecast.
macro_rules! lifetime_assumptions {
    ($($atmosphere:literal),* $(,)?) => {
        lifetime_assumptions![
            window: "WINDOW encloses [T exp(-r), T exp(r)], T the percentile's lifetime and r the request's CONFORMAL_RADIUS from CONFORMAL_SOURCE, valued at T, its ends rounded to nearest under H-libm, not outward; its coverage at the rule's horizon and percentile is the caller's assumption, not a measurement; a percentile past the survivors is censored, its window [HORIZON exp(-r), infinity), written as its lower end under CENSORED; an unresolved member leaves the percentile, and the window, undetermined.",
            $($atmosphere),*
        ]
    };
    (window: $window:literal, $($atmosphere:literal),* $(,)?) => {
        &[
            "SCREENING, not a certificate (D-48): each VERDICT judges the window's conservative end against the rule's limit read as n*365 to n*366 days, and only the lifetime part of each clause is screened.",
            "The MEAN_* elements are mean elements on the force model's zonal field (J2 on its reference radius under J2_SECULAR, none under TWO_BODY), turned into the mean equinoctial state [a, e cos(raan + argp), e sin(raan + argp), tan(i/2) cos raan, tan(i/2) sin raan, M + raan + argp]; the decay integrates the DSST zonal and cannonball drag mean-element rates with DOP853 (spacelab_propagation::lifetime), no third body, no radiation pressure, no short-period terms; drag is neglected 1000 km above WGS 84's a.",
            "A member has re-entered when its mean perigee altitude a(1 - e) - R, R WGS 84's a, falls to 120 km; each LIFETIME is that epoch from the member's own start, a bisection root within TOLERANCE of the integrated crossing, ascending over the members that re-entered; the integration's own error is not in that bound.",
            "The STARTS starts are FIRST_START + j CYCLE/STARTS, j = 0 .. STARTS - 1 (START_OFFSET), every member the same orbit and spacecraft, so the spread is the atmosphere's alone; the end-of-life eccentricity is MEAN_ECCENTRICITY, which picks the 50th percentile below 0.3 and the 90th at and above it (ESSB-ST-U-007 6.2 g), the nearest rank over all members, survivors and unresolved ones counted.",
            $window,
            $($atmosphere),*
        ]
    };
}

const LIFETIME_GATES: &[&str] = &[
    "derivations/lifetime_exponential_decay.mac",
    "derivations/lifetime_exponential_decay.gp",
    "derivations/split_conformal_coverage.mac",
    "crates/spacelab-propagation/src/lifetime.rs",
    "crates/spacelab-propagation/src/lifetime_screening.rs",
    "crates/spacelab-scenario/tests/feasibility.rs",
    "crates/spacelab-scenario/tests/lifetime.rs",
];

const LIFETIME_CYCLE_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: LIFETIME_GATES,
    assumptions: lifetime_assumptions![
        "EXPONENTIAL_CYCLE is a test atmosphere, the toy cycle of lifetime_screening's own sweep gate: non-rotating, rho0 (1 + A sin(2 pi (t0 + t)/CYCLE)) exp(-(r - R - h0)/H) with t0 the start's offset from FIRST_START; it reads no space weather. The pinned feasibility scenario gates LIFETIME with it because no in-tree space-weather fixture covers a cycle plus a horizon.",
    ],
    limitations: &["docs/limitations.md#lim-lifetime-screening"],
};

const LIFETIME_MEASURED_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/lifetime_exponential_decay.mac",
        "derivations/lifetime_exponential_decay.gp",
        "derivations/split_conformal_coverage.mac",
        "crates/spacelab-propagation/src/lifetime.rs",
        "crates/spacelab-propagation/src/lifetime_screening.rs",
        "crates/spacelab-propagation/src/lifetime_drivers.rs",
        "crates/spacelab-propagation/tests/nrlmsise00_atmosphere.rs",
        "crates/spacelab-propagation/tests/sdtm_reference.rs",
        "crates/spacelab-scenario/tests/lifetime.rs",
    ],
    assumptions: lifetime_assumptions![
        "NRLMSISE00 is NRLMSISE-00 alone and SDTM1 is SDTM-1's shipped field inside decay_envelope (down to 120 km, its fitted altitude and 81-day flux above) blended over its outer 10 km into NRLMSISE-00 outside; both co-rotate, read geodetic altitude on WGS 84 and the Earth Rotation Angle with UTC for UT1, on the SPACE_WEATHER file's measured history (lifetime_drivers::Scenario::Observed) from each start, warmed up over SDTM-1's HISTORY.",
        "A decay reads the history only from the table's first day to the end of the 40th day before the last observed one, the last day whose centred 81-day mean holds no forecast day; a start whose span runs outside is refused SPACE_WEATHER, never read at the history's held end value. Past the measured history no scenario of the Sun is chosen unless FORECAST = ANALOG_CYCLES asks for one.",
        "Interpolated (INT) rows inside the measured history are read as the file states them; a blank 3-hourly ap is the day's average and a missing 81-day mean the other one, as parse_space_weather reads them.",
    ],
    limitations: &["docs/limitations.md#lim-lifetime-screening"],
};

const LIFETIME_FORECAST_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::Fit,
    gates: &[
        "derivations/lifetime_exponential_decay.mac",
        "derivations/lifetime_exponential_decay.gp",
        "derivations/split_conformal_coverage.mac",
        "crates/spacelab-propagation/src/lifetime.rs",
        "crates/spacelab-propagation/src/lifetime_screening.rs",
        "crates/spacelab-propagation/src/lifetime_drivers.rs",
        "crates/spacelab-propagation/tests/nrlmsise00_atmosphere.rs",
        "crates/spacelab-propagation/tests/sdtm_reference.rs",
        "crates/spacelab-scenario/tests/lifetime.rs",
        "tools/lifetime-campaign.py",
    ],
    assumptions: lifetime_assumptions![
        window: "WINDOW_LOWER and WINDOW_UPPER are T exp(-r) and T exp(r), T the percentile's lifetime over the analog members and r the request's CONFORMAL_RADIUS from CONFORMAL_SOURCE; each is SAMPLED within TOLERANCE exp(-r) or TOLERANCE exp(r), because T is one member of a sample of past cycles: the window encloses neither the members' spread nor the future lifetime, and its coverage is the caller's assumption; a percentile past the survivors is censored, its window [HORIZON exp(-r), infinity), written as its lower end under CENSORED; an unresolved member leaves the percentile, and the window, undetermined.",
        "NRLMSISE00 is NRLMSISE-00 alone and SDTM1 is SDTM-1's shipped field inside decay_envelope (down to 120 km, its fitted altitude and 81-day flux above) blended over its outer 10 km into NRLMSISE-00 outside; both co-rotate, read geodetic altitude on WGS 84 and the Earth Rotation Angle with UTC for UT1, on the SPACE_WEATHER file's measured history, warmed up over SDTM-1's HISTORY.",
        "FORECAST = ANALOG_CYCLES is a guess at the Sun, not a measurement: the forecast stands at PRESENT, the last observed day, and knows nothing after it. Its cycle minima are lifetime_drivers::cycle_minima of the observed daily F10.7: the 361-day centred mean every 30 days from the history's 181st day, a minimum the lowest within 48 samples either side, after at least one sample and before at least 6. Each earlier minimum is a past cycle, ANALOG_SHIFT the last minimum less it, so a start replays the history ANALOG_SHIFT earlier, at the same time from its cycle's minimum as the start is from the last one (lifetime_drivers::Scenario::Analog).",
        "An analog scales F10.7 and both 81-day means by 1 + (rho - 1) exp(-s/RELAXATION), rho = ANALOG_RATIO the 81-day trailing mean at PRESENT over the one ANALOG_SHIFT before it, s the time from PRESENT, 0 before it; Ap and SDTM-1's storm state are the analog's own; RELAXATION is the 730 days tools/lifetime-campaign.py chose on flux before 1990 (docs/verification.md 10.37). A cycle is drawn on only when its shifted PRESENT and every start's shifted span lie in the readable history, from the table's first day to the end of the 40th day before the last observed one; none is NO_ANALOG_CYCLE at the first start.",
        "The members are every start under every past cycle, start by start, so each start weighs the same in the percentile; PERSISTENCE_* is the baseline, each start under the indices of PRESENT held (lifetime_drivers::Scenario::Persistence), and is not screened.",
        "Interpolated (INT) rows inside the measured history are read as the file states them; a blank 3-hourly ap is the day's average and a missing 81-day mean the other one, as parse_space_weather reads them.",
    ],
    limitations: &[
        "docs/limitations.md#lim-lifetime-screening",
        "docs/limitations.md#lim-lifetime-forecast",
    ],
};

const COLLISION_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/collision_exposure.mac",
        "derivations/collision_exposure.gp",
        "crates/spacelab-estimation/tests/collision_exposure.rs",
        "crates/spacelab-scenario/tests/feasibility.rs",
    ],
    assumptions: &[
        "The flux table is the request's: FLUX_SEGMENT_DURATION seconds at each FLUX through CROSS_SECTION, impacts a Poisson process, PROBABILITY = 1 - exp(-EXPECTED_IMPACTS); no debris population model is shipped.",
        "EXPECTED_IMPACTS rounds every product and sum upward and PROBABILITY widens 1 - exp(-lambda) upward by 2**-49 relative, so both err high; VERDICT = BELOW only when PROBABILITY is below PROBABILITY_LIMIT.",
        "The catalogue is read as mean elements at each set's own epoch: apsides a(1 -/+ e) with a = (GM/n**2)**(1/3) from the Kozai mean motion n the set prints and the scenario's GM; no SGP4 propagation, no decay.",
        "Each satellite is a circular orbit of radius a; its shell is [a - SHELL_HALF_WIDTH, a + SHELL_HALF_WIDTH], SPATIAL_DENSITY the catalogue's time-averaged number density there, averaged over latitude and longitude.",
        "RELATIVE_SPEED is (4/pi) sqrt(GM/a), the mean between circular orbits whose normals are uniform on the sphere; COLLISION_RATE is SPATIAL_DENSITY times pi HARD_BODY_RADIUS**2 times RELATIVE_SPEED, a kinetic gas, rounded upward.",
        "MISS_DISTANCE encloses the boundary of the miss distances at which an isotropic Gaussian error of POSITION_SIGMA in the encounter plane gives PC_THRESHOLD on the hard-body disc; MANOEUVRE_RATE's ends are the encounter rates at pi times its ends squared, and each value is its upper end.",
        "SHELL_INNER and SHELL_OUTER are rounded to nearest; RELATIVE_SPEED and SPATIAL_DENSITY (under H-libm) are the library's floating-point forms, not enclosures; the rates are rounded upward and MISS_DISTANCE outward, but MANOEUVRE_RATE's lower end is not rounded downward.",
    ],
    limitations: &["docs/limitations.md#lim-collision-exposure"],
};

const CONTACT_GATES: &[&str] = &[
    "derivations/comms_link_budget.mac",
    "derivations/contact_volume.mac",
    "derivations/contact_volume.gp",
    "derivations/step_bound.mac",
    "derivations/access_station_geometry.mac",
    "derivations/root_reference_roots.mac",
    "crates/spacelab-coverage/tests/contact_volume.rs",
    "crates/spacelab-scenario/tests/contact.rs",
];

/// The contact plan's assumptions under either Earth orientation; the last line of each evidence
/// below is the one that differs.
macro_rules! contact_assumptions {
    ($orientation:literal) => {
        &[
            "Times are seconds past the epoch on the naive UTC coordinate.",
            "The link is one-way, satellite to station: C/N0 = EIRP + G_OVER_T - FSPL(d, FREQUENCY) - ZENITH_ATMOSPHERIC_LOSS/sin(elevation) - 10 log10(Boltzmann's constant), the slant range d on a sphere of radius 6378137 m at the altitude of the satellite's circular orbit above it.",
            "Each STEP_ELEVATION is the closing end of a 60-step bisection of the margin on [max(ELEVATION_MASK, 1e-4 rad), pi/2], where the computed C/N0 meets the step's: the steps are the RATE lines in order from 1, and a step that does not close at zenith, with every step after it, is left out (CLOSING_STEPS counts the rest).",
            "The rate at an instant is that of the highest closing step whose elevation the satellite is at or above, the elevation geometric (no refraction) from the station on the ellipsoid.",
            "The windows are scanned at the first step's elevation over the study as ACCESS_WINDOWS scans; each higher step is scanned inside each of them, an edge cut at a window's end taking that end's value. A window edge cut at the study's start or end is that end, EXACT.",
            "Each STEP_DURATION is the time at or above its step's elevation, an enclosure whose ends are the value -/+ the errors of the SAMPLED edges it counts, the lower end at least 0; each WINDOW_VOLUME and VOLUME is sum_k (R_k - R_(k-1)) D_k on each end, VOLUME_PER_DAY is VOLUME times 86400/DURATION.",
            "The station takes every satellite at once: no scheduling, handover or antenna slew.",
            "Every value is under H-libm, not outward-rounded: each enclosure's ends are rounded to nearest, not outward.",
            $orientation,
        ]
    };
}

const CONTACT_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: CONTACT_GATES,
    assumptions: contact_assumptions!("No Earth orientation data: UT1 = UTC, xp = yp = 0."),
    limitations: &[
        "docs/limitations.md#lim-contact-plan",
        "docs/limitations.md#lim-eop-zeroed",
        "docs/limitations.md#lim-refraction",
        "docs/limitations.md#lim-light-time",
        "docs/limitations.md#lim-scan-floor",
    ],
};

const CONTACT_EOP_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: CONTACT_GATES,
    assumptions: contact_assumptions!(
        "UT1 - UTC, the pole and LOD are interpolated from the supplied IERS series; the celestial-pole offsets dX, dY are not applied."
    ),
    limitations: &[
        "docs/limitations.md#lim-contact-plan",
        "docs/limitations.md#lim-refraction",
        "docs/limitations.md#lim-light-time",
        "docs/limitations.md#lim-scan-floor",
    ],
};

const LONG_RUN_GATES: &[&str] = &[
    "derivations/long_run_coverage.mac",
    "derivations/long_run_coverage.gp",
    "derivations/long_run_scenario.mac",
    "derivations/long_run_scenario.gp",
    "derivations/footprint3.mac",
    "derivations/cone_footprint.mac",
    "crates/spacelab-constellation/tests/long_run.rs",
    "crates/spacelab-scenario/tests/long_run.rs",
];

/// The long-run coverage's assumptions under either Earth orientation; the last line of each
/// evidence below is the one that differs.
macro_rules! long_run_assumptions {
    ($orientation:literal) => {
        &[
            "Each orbit is circular; its inclination is the angle between its plane's normal at the epoch, turned into ITRF by the run's frame chain, and the ITRF pole, held fixed over the study: the torus turns the plane about the axis the Earth spins about. Under J2_SECULAR the runner turns the plane about the GCRF pole, which the CIP leaves by the precession since J2000 (about 0.15 deg in 2026), so the inclination of the runner's own track to the Earth's equator stays within that angle of its inclination to the GCRF equator, and can move by twice that angle from the epoch's over a nodal cycle.",
            "The Earth is a sphere of radius 6378137 m turning at the IERS nominal 7.292115146706979e-5 rad/s, no LOD; a ground point sits on it at the geocentric latitude atan2(z, sqrt(x**2 + y**2)) of its ITRF position, height included, and at its longitude, and its mask is taken above the sphere's horizon there, not the ellipsoid's geodetic one.",
            "FOOTPRINT is the cap half-angle acos(R cos e/r) - e of the point's mask e at the orbit's radius r; with SENSOR, the smaller of that and the cap of the sensor's cone and minimum elevation, as KFOLD_COVERAGE takes it.",
            "RATE_RATIO is kappa = (omega_E - Omegadot)/(Mdot + omegadot) on the force model's secular rates, omega_E/n under TWO_BODY; PERIOD is the draconitic 2 pi/(Mdot + omegadot), 2 pi/n under TWO_BODY, and each *_TIME is its statistic in revolutions times PERIOD.",
            "Without REPEAT the rates are declared incommensurate: COVERAGE and PASSES_PER_REVOLUTION are limits over all time, the same at every longitude, which a finite study reaches only in the limit; near a repeat track of Np revolutions, one cycle at one longitude can sit 1/Np from COVERAGE.",
            "With REPEAT = Np Nd every satellite's track is taken to close after Np revolutions in Nd days, kappa = Nd/Np; a satellite with |kappa - Nd/Np| > 1/(10 Np**2), whose node crossings would drift by more than a tenth of a slot 2 pi/Np a cycle, refuses the output (DOMAIN, REPEAT). The statistics are those of the cycle through the epoch at GROUND_OFFSET = L - (L_node + (Nd/Np) u0): L the point's longitude, L_node the ITRF longitude of the plane's ascending node and u0 the argument of latitude from it, at the epoch.",
            "COVERAGE, PASSES_PER_REVOLUTION, PASSES_PER_CYCLE, MEAN_PASS and MEAN_GAP rest on the library's sampled search for the turns of its boundary curves, 64 samples a piece refined by golden section: between turns it found, a run is exact, and with REPEAT each level crossing is a bisection root to the last bit, but two turns closer than the samples are missed, which lowers the passes, and a level within the refinement's error of a turn can be counted wrongly; without REPEAT COVERAGE is also a 64-point Gauss-Legendre quadrature. No bound covers either at every input, so each is ESTIMATE with the tolerance the library's gates meet against 60-digit values, a stated tolerance, not a bound at these inputs: without REPEAT 1e-14 relative for COVERAGE and PASSES_PER_REVOLUTION; with REPEAT 1e-14 max(COVERAGE, 1e-3) for COVERAGE, and, the gates matching every count exactly and a wrong count being wrong by a whole pass, 1 for PASSES_PER_CYCLE and 1/Np for PASSES_PER_REVOLUTION, the count over Np. A mean carries the tolerances of COVERAGE and, without REPEAT, of PASSES_PER_REVOLUTION through its division, to first order; with REPEAT it is taken at the count, and a pass more or fewer would move it by the factor n/(n + 1) or n/(n - 1).",
            "A pass is an entry into coverage; MEAN_PASS is COVERAGE over PASSES_PER_REVOLUTION and MEAN_GAP is 1 - COVERAGE over it, the word NO_PASSES without passes.",
            "Every value is under H-libm, not outward-rounded.",
            $orientation,
        ]
    };
}

const LONG_RUN_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: LONG_RUN_GATES,
    assumptions: long_run_assumptions!("No Earth orientation data: UT1 = UTC, xp = yp = 0."),
    limitations: &[
        "docs/limitations.md#lim-long-run-coverage",
        "docs/limitations.md#lim-long-run-scenario",
        "docs/limitations.md#lim-eop-zeroed",
    ],
};

const LONG_RUN_EOP_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: LONG_RUN_GATES,
    assumptions: long_run_assumptions!(
        "UT1 - UTC, the pole and LOD are interpolated from the supplied IERS series at the epoch; the celestial-pole offsets dX, dY are not applied."
    ),
    limitations: &[
        "docs/limitations.md#lim-long-run-coverage",
        "docs/limitations.md#lim-long-run-scenario",
    ],
};

const OPTICAL_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/optical_design.mac",
        "derivations/optical_design.gp",
        "derivations/sar_incidence.mac",
        "derivations/sar_incidence.gp",
        "crates/spacelab-sensors/tests/design_gates.rs",
        "crates/spacelab-scenario/tests/feasibility.rs",
    ],
    assumptions: &[
        "Each orbit is circular; the altitude is a - 6378137 m over a sphere of that radius that does not turn, the look in the plane of nadir.",
        "The request comes to SI by one correctly rounded operation each: degrees through Angle::from_degrees, mm, um and nm divided by 1e3, 1e6 and 1e9, cycles per mm times 1e3; IFOV is the pixel pitch over the focal length.",
        "The ground sample distance is the boresight pixel's local scale, its ground point's derivative in the look times IFOV, not the arc between the pixel's edges; the swath's edges are rays to a sphere with no terrain.",
        "The MTF is at FREQUENCY in the focal plane: a clear circular pupil's diffraction, the detector's and the smear's boxes and Gaussian jitter, MTF their product; no obscuration, aberration or defocus.",
        "The SNR is an axial pixel's under a Lambertian scene of band RADIANCE at one effective wavelength, with shot, dark-current and read noise; no cos**4 fall-off, atmosphere or quantisation.",
        "Every value is under H-libm, not outward-rounded.",
    ],
    limitations: &["docs/limitations.md#lim-sensor-calculators"],
};

const SAR_EVIDENCE: Evidence = Evidence {
    class: EvidenceClass::MathematicalGate,
    gates: &[
        "derivations/sar_design.mac",
        "derivations/sar_design.gp",
        "derivations/sar_incidence.mac",
        "derivations/sar_incidence.gp",
        "crates/spacelab-sensors/tests/design_gates.rs",
        "crates/spacelab-scenario/tests/feasibility.rs",
    ],
    assumptions: &[
        "Each orbit is circular; the altitude is a - 6378137 m over a sphere of that radius that does not turn, the platform speed sqrt(GM/a), the look broadside in the plane of nadir.",
        "The request comes to SI by one correctly rounded operation each, degrees through Angle::from_degrees; the beam is WAVELENGTH over ANTENNA_LENGTH.",
        "The resolutions are the inverse bandwidths of ideal rectangular spectra, no weighting window; stripmap only.",
        "NESZ is the processed image's noise-equivalent sigma zero from the range equation with the chirp's compression gain and the aperture's pulses, ANTENNA_GAIN one-way towards the cell; TARGET_SNR is SIGMA0 over NESZ.",
        "TIMING places the echo between the pulses at PRF and clear of every earlier pulse's nadir echo, deciding with a margin of 8u(t_f + tau) that refuses a PRF that close to a band's edge; PRF_BAND is the band of the same pulses in flight; the azimuth ambiguity PRF >= DOPPLER_BANDWIDTH and the ambiguity-to-signal ratios are not checked.",
        "Every value is under H-libm, not outward-rounded.",
    ],
    limitations: &["docs/limitations.md#lim-sensor-calculators"],
};

/// What a computation came to, before its evidence is attached.
enum Outcome {
    Done(Payload),
    Refused(Refusal),
    NotYetSupported(&'static str),
}

impl Outcome {
    fn with(self, evidence: Evidence) -> Status {
        match self {
            Self::Done(payload) => Status::Done { evidence, payload },
            Self::Refused(refusal) => Status::Refused { evidence, refusal },
            Self::NotYetSupported(reason) => Status::NotYetSupported { reason },
        }
    }
}

fn output(
    scenario: &Scenario,
    clock: &Clock<'_>,
    sats: &[Satellite],
    data: &Data<'_>,
    request: &Request,
) -> OutputResult {
    let status = match request {
        Request::Orbits => Outcome::Done(orbits(sats)).with(ORBITS_EVIDENCE),
        Request::AccessWindows { tolerance_s } => {
            access(scenario, clock, sats, *tolerance_s).with(match scenario.earth_orientation {
                EarthOrientation::None => ACCESS_EVIDENCE,
                EarthOrientation::IersFinals2000A => ACCESS_EOP_EVIDENCE,
            })
        }
        Request::ZoneAccess { tolerance_s } => zone_access(scenario, clock, sats, *tolerance_s)
            .with(match scenario.earth_orientation {
                EarthOrientation::None => ZONE_EVIDENCE,
                EarthOrientation::IersFinals2000A => ZONE_EOP_EVIDENCE,
            }),
        Request::MinimumSeparation => separation(scenario).with(SEPARATION_EVIDENCE),
        Request::GroundTrack { step_s } => {
            ground_track(scenario, clock, sats, *step_s).with(match scenario.earth_orientation {
                EarthOrientation::None => TRACK_EVIDENCE,
                EarthOrientation::IersFinals2000A => TRACK_EOP_EVIDENCE,
            })
        }
        Request::BetaAngle { step_s } => {
            beta_angle(scenario, clock, sats, *step_s).with(BETA_EVIDENCE)
        }
        Request::Eclipse { tolerance_s } => {
            eclipse(scenario, clock, sats, *tolerance_s).with(ECLIPSE_EVIDENCE)
        }
        Request::PowerBudget(p) => power(scenario, clock, sats, p).with(POWER_EVIDENCE),
        Request::ThermalBalance(t) => thermal(sats, t).with(THERMAL_EVIDENCE),
        Request::DeltaVBudget { capacity_m_s } => {
            delta_v_budget(scenario, *capacity_m_s).with(DELTA_V_EVIDENCE)
        }
        Request::OpticalDesign(d) => match optical_design(sats, d) {
            Ok(r) => Outcome::Done(Payload::OpticalDesign(Box::new(r))),
            Err(r) => Outcome::Refused(r),
        }
        .with(OPTICAL_EVIDENCE),
        Request::SarDesign(d) => match sar_design(sats, d) {
            Ok(r) => Outcome::Done(Payload::SarDesign(r)),
            Err(r) => Outcome::Refused(r),
        }
        .with(SAR_EVIDENCE),
        Request::CollisionRisk(c) => match collision(sats, data.catalogue, c) {
            Ok(r) => Outcome::Done(Payload::CollisionRisk(r)),
            Err(r) => Outcome::Refused(r),
        }
        .with(COLLISION_EVIDENCE),
        Request::ContactPlan(c) => {
            contact_plan(scenario, clock, sats, c).with(match scenario.earth_orientation {
                EarthOrientation::None => CONTACT_EVIDENCE,
                EarthOrientation::IersFinals2000A => CONTACT_EOP_EVIDENCE,
            })
        }
        Request::Lifetime(l) => match lifetime(scenario, clock, data.drivers, l) {
            Ok(r) => Outcome::Done(Payload::Lifetime(r)),
            Err(r) => Outcome::Refused(r),
        }
        .with(match (l.atmosphere.reads_space_weather(), l.forecast) {
            (true, Some(LifetimeForecast::AnalogCycles)) => LIFETIME_FORECAST_EVIDENCE,
            (true, None) => LIFETIME_MEASURED_EVIDENCE,
            (false, _) => LIFETIME_CYCLE_EVIDENCE,
        }),
        Request::LongRunCoverage(l) => {
            long_run(scenario, clock, sats, l).with(match scenario.earth_orientation {
                EarthOrientation::None => LONG_RUN_EVIDENCE,
                EarthOrientation::IersFinals2000A => LONG_RUN_EOP_EVIDENCE,
            })
        }
        Request::KfoldCoverage { sensor } => {
            // `validate` has checked that the sensor exists.
            match scenario.sensors.iter().find(|s| &s.name == sensor) {
                Some(s) => kfold(s, clock, sats).with(KFOLD_EVIDENCE),
                None => Status::NotYetSupported {
                    reason: "no such sensor",
                },
            }
        }
    };
    OutputResult {
        request: request.clone(),
        status,
    }
}

fn orbits(sats: &[Satellite]) -> Payload {
    Payload::Orbits(
        sats.iter()
            .map(|s| {
                let e = &s.elements;
                SatelliteElements {
                    name: s.name.clone(),
                    semi_major_axis_m: Value::exact(e.semi_major_axis),
                    eccentricity: Value::exact(e.eccentricity),
                    inclination_rad: Value::exact(e.inclination.radians()),
                    raan_rad: Value::exact(e.raan.radians()),
                    arg_of_pericenter_rad: Value::exact(e.arg_periapsis.radians()),
                    true_anomaly_rad: Value::exact(e.true_anomaly.radians()),
                    period_s: Value::exact(e.period()),
                }
            })
            .collect(),
    )
}

fn access(scenario: &Scenario, clock: &Clock<'_>, sats: &[Satellite], tol: f64) -> Outcome {
    let ground = scenario
        .stations
        .iter()
        .map(|p| (GroundRole::Station, p))
        .chain(scenario.targets.iter().map(|p| (GroundRole::Target, p)));
    let ground: Vec<(GroundRole, &GroundPoint)> = ground.collect();
    let span = scenario.duration_s;
    let error = tol + 4.0 * f64::EPSILON * span;
    let mut pairs = Vec::new();
    for sat in sats {
        for &(role, point) in &ground {
            // `validate` holds the coordinates and the mask inside the domains these refuse.
            let (Ok(station), Ok(mask)) = (
                Station::geodetic(
                    Angle::from_degrees(point.latitude_deg).radians(),
                    Angle::from_degrees(point.longitude_deg).radians(),
                    point.height_km * M_PER_KM,
                ),
                elevation_mask(Angle::from_degrees(point.elevation_mask_deg).radians()),
            ) else {
                return Outcome::NotYetSupported("a ground point the access layer refuses");
            };
            let study = (Value::exact(0.0), Value::exact(span));
            let windows = match station_windows(clock, sat, &station, mask, study, tol, error) {
                Ok(w) => w,
                Err(refusal) => return Outcome::Refused(refusal),
            };
            pairs.push(PairWindows {
                satellite: sat.name.clone(),
                role,
                ground: point.name.clone(),
                windows,
            });
        }
    }
    Outcome::Done(Payload::AccessWindows(pairs))
}

fn contact_plan(
    scenario: &Scenario,
    clock: &Clock<'_>,
    sats: &[Satellite],
    c: &ContactPlan,
) -> Outcome {
    let steps: Vec<RateStep> = c
        .rates
        .iter()
        .map(|r| RateStep {
            rate_bps: r.rate_bps,
            required_cn0_dbhz: r.required_cn0_dbhz,
        })
        .collect();
    let scan = ContactScan {
        clock,
        steps: &steps,
        span: scenario.duration_s,
        tol: c.tolerance_s,
        error: c.tolerance_s + 4.0 * f64::EPSILON * scenario.duration_s,
    };
    let mut pairs = Vec::new();
    for (index, sat) in sats.iter().enumerate() {
        let altitude = match circular(index, sat) {
            Ok(orbit) => orbit.radius - spacelab_earth::EQUATORIAL_RADIUS,
            Err(refusal) => return Outcome::Refused(refusal),
        };
        for point in &scenario.stations {
            // `validate` holds the coordinates inside the domain this refuses.
            let Ok(station) = Station::geodetic(
                Angle::from_degrees(point.latitude_deg).radians(),
                Angle::from_degrees(point.longitude_deg).radians(),
                point.height_km * M_PER_KM,
            ) else {
                return Outcome::NotYetSupported("a ground point the access layer refuses");
            };
            let budget = CommsBudget {
                eirp_dbw: c.eirp_dbw,
                g_over_t_db: c.g_over_t_db_k,
                frequency_hz: c.frequency_hz,
                // Each step's replaces it (`step_elevations`); `validate` holds one step at least.
                required_cn0_dbhz: steps[0].required_cn0_dbhz,
                zenith_atmo_db: c.zenith_loss_db,
                reference_altitude_m: altitude,
                floor_elevation_rad: Angle::from_degrees(point.elevation_mask_deg).radians(),
            };
            match scan.pair(index, sat, &station, &budget) {
                Ok(mut pair) => {
                    pair.station.clone_from(&point.name);
                    pairs.push(pair);
                }
                Err(refusal) => return Outcome::Refused(refusal),
            }
        }
    }
    Outcome::Done(Payload::ContactPlan(pairs))
}

/// What every pair of a contact plan shares: the clock, the rate table, the study's span, and its
/// scans' tolerance and edge error.
struct ContactScan<'a> {
    clock: &'a Clock<'a>,
    steps: &'a [RateStep],
    span: f64,
    tol: f64,
    error: f64,
}

impl ContactScan<'_> {
    /// Satellite `index`'s contact plan over `station` on `budget`, the station's name left empty:
    /// the windows at the first closing step's elevation, each higher closing step's time inside
    /// each of them, and the volumes of `data_volume` on those times.
    fn pair(
        &self,
        index: usize,
        sat: &Satellite,
        station: &Station,
        budget: &CommsBudget,
    ) -> Result<ContactPair, Refusal> {
        let refuse = |e| contact_refusal(e, index);
        // The steps that close are the first ones (`step_elevations`).
        let elevations: Vec<f64> = step_elevations(budget, self.steps)
            .map_err(refuse)?
            .map_while(|e| e)
            .collect();
        let closing = &self.steps[..elevations.len()];
        let zero = Enclosure {
            lower: 0.0,
            value: 0.0,
            upper: 0.0,
        };
        let mut totals = vec![zero; closing.len()];
        let mut windows = Vec::new();
        if let Some((&first, higher)) = elevations.split_first() {
            let study = (Value::exact(0.0), Value::exact(self.span));
            for w in self.windows(sat, station, first, study)? {
                let mut durations = vec![time_in(&[w])];
                for &eps in higher {
                    durations.push(time_in(&self.windows(
                        sat,
                        station,
                        eps,
                        (w.rise_s, w.set_s),
                    )?));
                }
                for (total, d) in totals.iter_mut().zip(&durations) {
                    total.lower += d.lower;
                    total.value += d.value;
                    total.upper += d.upper;
                }
                windows.push(ContactWindow {
                    rise_s: w.rise_s,
                    set_s: w.set_s,
                    volume_bits: enclosed(data_volume(closing, &durations).map_err(refuse)?),
                });
            }
        }
        let volume = if closing.is_empty() {
            zero
        } else {
            data_volume(closing, &totals).map_err(refuse)?
        };
        let per_day = |x: f64| x * (SECONDS_PER_DAY / self.span);
        let daily = Enclosure {
            lower: per_day(volume.lower),
            value: per_day(volume.value),
            upper: per_day(volume.upper),
        };
        if !daily.upper.is_finite() {
            return Err(refuse(ContactError::Overflow));
        }
        Ok(ContactPair {
            satellite: sat.name.clone(),
            station: String::new(),
            step_elevations_rad: elevations.into_iter().map(Value::exact).collect(),
            step_durations_s: totals.into_iter().map(enclosed).collect(),
            windows,
            volume_bits: enclosed(volume),
            volume_per_day_bits: enclosed(daily),
        })
    }

    /// The windows over `ends` in which `sat` is at or above `eps` from `station`. At `eps = π/2`,
    /// where the mask is refused, there are none: the instants straight overhead have no length.
    fn windows(
        &self,
        sat: &Satellite,
        station: &Station,
        eps: f64,
        ends: (Value, Value),
    ) -> Result<Vec<WindowValue>, Refusal> {
        match elevation_mask(eps) {
            Ok(mask) => station_windows(self.clock, sat, station, mask, ends, self.tol, self.error),
            Err(_) => Ok(Vec::new()),
        }
    }
}

/// The time inside `windows`, s: the sum of their lengths, its ends that sum -/+ the errors of
/// their SAMPLED edges, the lower end at least 0.
fn time_in(windows: &[WindowValue]) -> Enclosure {
    let error = |v: Value| match v.kind {
        Kind::Sampled { error } => error,
        _ => 0.0,
    };
    let (mut value, mut slack) = (0.0, 0.0);
    for w in windows {
        value += w.set_s.value - w.rise_s.value;
        slack += error(w.rise_s) + error(w.set_s);
    }
    Enclosure {
        lower: (value - slack).max(0.0),
        value,
        upper: value + slack,
    }
}

/// An enclosure as a number with its kind.
const fn enclosed(e: Enclosure) -> Value {
    Value {
        value: e.value,
        kind: Kind::Enclosure {
            lower: e.lower,
            upper: e.upper,
        },
    }
}

/// The refusal of a contact plan for satellite `index`: the input the library names as outside
/// its domain. The request's own numbers `validate` has held; what remains is an orbit at or below
/// the reference sphere, a station's mask, and a volume past the largest double.
fn contact_refusal(e: ContactError, index: usize) -> Refusal {
    let quantity = match e {
        ContactError::OutOfDomain {
            quantity: "reference_altitude_m",
            ..
        } => "REFERENCE_ALTITUDE",
        ContactError::OutOfDomain {
            quantity: "floor_elevation_rad",
            ..
        } => "ELEVATION_MASK",
        ContactError::Overflow => "OVERFLOW",
        _ => "LINK_BUDGET",
    };
    Refusal::Domain { index, quantity }
}

/// The windows over `[from, to]` in which `sat` is above `mask` from `station`: the scan of
/// `access`, on the naive coordinate with the satellite's rate bound, its edges as
/// `naive_windows` gives them. The first fault of the clock is the refusal.
fn station_windows(
    clock: &Clock<'_>,
    sat: &Satellite,
    station: &Station,
    mask: ElevationMask,
    (from, to): (Value, Value),
    tol: f64,
    error: f64,
) -> Result<Vec<WindowValue>, Refusal> {
    let fault: Cell<Option<(Fault, f64)>> = Cell::new(None);
    let g = |t: f64| match clock.itrf(sat, t) {
        Ok(r) => station.g(&mask, r),
        Err(f) => {
            // The first fault is the one reported; minus infinity ends the scan at once.
            let first = fault.take().unwrap_or((f, t));
            fault.set(Some(first));
            f64::NEG_INFINITY
        }
    };
    let mut raw = Vec::new();
    spacelab_coverage::windows(g, sat.rate_bound(mask), from.value, to.value, tol, |w| {
        raw.push(w);
    });
    if let Some(refusal) = refusal(fault.take()) {
        return Err(refusal);
    }
    let holds = (g(from.value) >= 0.0, g(to.value) >= 0.0);
    if let Some(refusal) = refusal(fault.into_inner()) {
        return Err(refusal);
    }
    Ok(naive_windows(&raw, (from, to), holds, error))
}

/// The windows of a scan on the naive coordinate over `[cut.0, cut.1]`, given whether the scanned
/// condition holds at each end: an edge the scan cut at an end is that end's value, the study's
/// end EXACT; one it located is SAMPLED within `error`. The scan cuts a window at an end only where
/// the condition holds there, and a located root can round to an end bit for bit, so the value
/// alone does not tell them apart.
fn naive_windows(
    raw: &[spacelab_coverage::Window],
    cut: (Value, Value),
    holds: (bool, bool),
    error: f64,
) -> Vec<WindowValue> {
    raw.iter()
        .map(|w| {
            let Ok((rise_s, set_s)) = window_ends(w, (cut.0.value, cut.1.value), holds, cut, |t| {
                Ok::<_, Infallible>(Value {
                    value: t,
                    kind: Kind::Sampled { error },
                })
            });
            WindowValue { rise_s, set_s }
        })
        .collect()
}

/// A scanned window's two ends: one the scan cut at `ends` where the condition `holds` there is
/// that end's value in `cut`; any other is `located(t)`.
#[expect(
    clippy::float_cmp,
    reason = "the scan cuts a window to the ends it was given, bit for bit"
)]
fn window_ends<E>(
    w: &spacelab_coverage::Window,
    ends: (f64, f64),
    holds: (bool, bool),
    cut: (Value, Value),
    mut located: impl FnMut(f64) -> Result<Value, E>,
) -> Result<(Value, Value), E> {
    let rise = if holds.0 && w.rise == ends.0 {
        cut.0
    } else {
        located(w.rise)?
    };
    let set = if holds.1 && w.set == ends.1 {
        cut.1
    } else {
        located(w.set)?
    };
    Ok((rise, set))
}

/// The refusal for the first fault of a scan, if there was one.
fn refusal(fault: Option<(Fault, f64)>) -> Option<Refusal> {
    fault.map(|(f, at_s)| refused(f, at_s))
}

/// The refusal for a fault at `at_s`.
const fn refused(f: Fault, at_s: f64) -> Refusal {
    match f {
        Fault::Time => Refusal::Time { at_s },
        Fault::Frame => Refusal::Frame { at_s },
        Fault::EarthOrientation => Refusal::EarthOrientation { at_s },
        Fault::BelowSurface => Refusal::BelowSurface { at_s },
    }
}

fn zone_access(scenario: &Scenario, clock: &Clock<'_>, sats: &[Satellite], tol: f64) -> Outcome {
    let mut zones = Vec::with_capacity(scenario.zones.len());
    for (k, z) in scenario.zones.iter().enumerate() {
        let vertices: Vec<SurfacePoint> = z
            .vertices_deg
            .iter()
            .map(|&(lat, lon)| SurfacePoint {
                latitude: Angle::from_degrees(lat),
                longitude: Angle::from_degrees(lon),
            })
            .collect();
        let Ok(zone) = Zone::new(&vertices) else {
            return Outcome::Refused(Refusal::Zone { zone: k });
        };
        zones.push(zone);
    }
    let span = scenario.duration_s;
    let error = tol + 4.0 * f64::EPSILON * span;
    let mut pairs = Vec::new();
    for sat in sats {
        let speed = sat.rate_bound(ElevationMask::HORIZON);
        for (z, zone) in scenario.zones.iter().zip(&zones) {
            let points = match z.access {
                ZoneAccess::Any => spacelab::access::ZoneAccess::Any,
                ZoneAccess::All => spacelab::access::ZoneAccess::All,
            };
            // `validate` holds the mask inside (−90°, 90°], the domain this refuses.
            let Ok(constraint) = ZoneConstraint::new(
                zone,
                points,
                Angle::from_degrees(z.elevation_mask_deg).radians(),
            ) else {
                return Outcome::NotYetSupported("a zone mask the access layer refuses");
            };
            let fault: Cell<Option<(Fault, f64)>> = Cell::new(None);
            let record = |f: Fault, t: f64| {
                // The first fault is the one reported; minus infinity ends the scan at once.
                let first = fault.take().unwrap_or((f, t));
                fault.set(Some(first));
                f64::NEG_INFINITY
            };
            let g = |t: f64| match clock.itrf(sat, t) {
                Ok(r) => constraint
                    .g(r)
                    .unwrap_or_else(|| record(Fault::BelowSurface, t)),
                Err(f) => record(f, t),
            };
            let mut raw = Vec::new();
            spacelab_coverage::windows(g, constraint.rate_factor() * speed, 0.0, span, tol, |w| {
                raw.push(w);
            });
            if let Some(refusal) = refusal(fault.take()) {
                return Outcome::Refused(refusal);
            }
            let holds = (g(0.0) >= 0.0, g(span) >= 0.0);
            if let Some(refusal) = refusal(fault.into_inner()) {
                return Outcome::Refused(refusal);
            }
            pairs.push(ZoneWindows {
                satellite: sat.name.clone(),
                zone: z.name.clone(),
                windows: naive_windows(&raw, (Value::exact(0.0), Value::exact(span)), holds, error),
            });
        }
    }
    Outcome::Done(Payload::ZoneAccess(pairs))
}

fn separation(scenario: &Scenario) -> Outcome {
    let mu = scenario.force_model.gm_km3_s2() * M3_PER_KM3;
    let enclosure = |lower: f64, upper: f64| Value {
        value: 0.5 * (lower + upper),
        kind: Kind::Enclosure { lower, upper },
    };
    let mut shells = Vec::with_capacity(scenario.walkers.len());
    for (k, w) in scenario.walkers.iter().enumerate() {
        match walker_min_separation(&walker(w, mu)) {
            Ok(s) => shells.push(ShellSeparation {
                shell: w.name.clone(),
                angle_rad: enclosure(s.angle_lower, s.angle_upper),
                chord_m: enclosure(s.chord_lower, s.chord_upper),
                plane_offset: s.plane_offset,
            }),
            Err(SeparationError::NoPair) => {
                return Outcome::Refused(Refusal::NoPair { walker: k });
            }
            // `validate` holds the radius, `mu` and the inclination inside the domain this refuses.
            Err(_) => return Outcome::NotYetSupported("a shell the separation model refuses"),
        }
    }
    Outcome::Done(Payload::MinimumSeparation(shells))
}

/// The instants of a ground track: `k·step` for every `k` that stays inside the study, then the
/// study's end if the last of them falls short of it.
fn track_times(span: f64, step: f64) -> Vec<f64> {
    let mut times = Vec::new();
    let mut k = 0.0;
    loop {
        let t = k * step;
        if t > span {
            break;
        }
        times.push(t);
        k += 1.0;
    }
    if times.last() != Some(&span) {
        times.push(span);
    }
    times
}

fn ground_track(scenario: &Scenario, clock: &Clock<'_>, sats: &[Satellite], step: f64) -> Outcome {
    let times = track_times(scenario.duration_s, step);
    let mut tracks = Vec::with_capacity(sats.len());
    for sat in sats {
        let mut samples = Vec::with_capacity(times.len());
        for &t in &times {
            let r = match clock.itrf(sat, t) {
                Ok(r) => r,
                Err(f) => return Outcome::Refused(refused(f, t)),
            };
            let Ok(g) = itrf_to_geodetic(Position::<Itrf>::new(r)) else {
                return Outcome::Refused(Refusal::BelowSurface { at_s: t });
            };
            samples.push(TrackSample {
                t_s: Value::exact(t),
                latitude_rad: Value::exact(g.latitude.radians()),
                longitude_rad: Value::exact(g.longitude.radians()),
                height_m: Value::exact(g.height.metres()),
            });
        }
        tracks.push(GroundTrack {
            satellite: sat.name.clone(),
            samples,
        });
    }
    Outcome::Done(Payload::GroundTrack(tracks))
}

/// Satellite `index` as the circular orbit of the eclipse module (module docs), or the refusal of
/// an eccentric one.
fn circular(index: usize, sat: &Satellite) -> Result<CircularOrbit, Refusal> {
    let e = &sat.elements;
    if e.eccentricity > 0.0 {
        return Err(Refusal::NotCircular { satellite: index });
    }
    Ok(CircularOrbit {
        radius: e.semi_major_axis,
        inclination: e.inclination.radians(),
        raan: e.raan.radians(),
        node_rate: sat.rates.node,
        period: core::f64::consts::TAU / (sat.rates.mean + sat.rates.perigee),
    })
}

/// The relative tolerance the library's long-run gates hold its statistics to against 60-digit
/// values (`crates/spacelab-constellation/tests/long_run.rs`): the error a long-run statistic
/// states, which is not a bound (module docs).
const LONG_RUN_GATE: f64 = 1e-14;

/// How far `κ` may sit from a repeat cycle's `Nd/Np`: a tenth of a slot `2π/Np` of drift of the
/// node crossings over the cycle's `2πNp` of argument of latitude,
/// `2πNp·|κ − Nd/Np| ≤ (1/10)·2π/Np` (`derivations/long_run_scenario.mac`).
fn repeat_tolerance(revolutions: u32) -> f64 {
    let np = f64::from(revolutions);
    0.1 / (np * np)
}

/// An orbit plane at the epoch in ITRF: its inclination to the ITRF equator, its ascending node's
/// longitude, and the satellite's argument of latitude from that node.
struct EpochPlane {
    inclination: f64,
    node_longitude: f64,
    argument_of_latitude: f64,
}

impl EpochPlane {
    /// The plane of `sat`'s elements at the epoch, turned by `transform`, with its position `dt`
    /// TAI seconds past the epoch (`derivations/long_run_scenario.mac`).
    fn new(sat: &Satellite, transform: Transform<Gcrf, Itrf>, dt: f64) -> Self {
        let e = &sat.elements;
        let (sin_i, cos_i) = libm::sincos(e.inclination.radians());
        let (sin_o, cos_o) = libm::sincos(e.raan.radians());
        let normal = transform
            .position(Position::<Gcrf>::new(Vec3::new(
                sin_i * sin_o,
                -sin_i * cos_o,
                cos_i,
            )))
            .vector;
        let inclination = libm::atan2(libm::hypot(normal.x, normal.y), normal.z);
        let node_longitude = libm::atan2(normal.x, -normal.y);
        let (sin_l, cos_l) = libm::sincos(node_longitude);
        let node = Vec3::new(cos_l, sin_l, 0.0);
        let r = transform
            .position(Position::<Gcrf>::new(sat.position(dt)))
            .vector;
        let argument_of_latitude = libm::atan2(normal.cross(node).dot(r), node.dot(r));
        Self {
            inclination,
            node_longitude,
            argument_of_latitude,
        }
    }
}

/// The name a long-run refusal gives: the library error's in upper case.
const fn long_run_quantity(e: LongRunError) -> &'static str {
    match e {
        LongRunError::BadInclination => "BAD_INCLINATION",
        LongRunError::BadLatitude => "BAD_LATITUDE",
        LongRunError::BadFootprint => "BAD_FOOTPRINT",
        LongRunError::BadRateRatio => "BAD_RATE_RATIO",
        LongRunError::BadOffset => "BAD_OFFSET",
        // `LongRunError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "LONG_RUN",
    }
}

/// A long-run statistic with the tolerance `tolerance` its gates meet.
const fn estimate(value: f64, tolerance: f64) -> Value {
    Value {
        value,
        kind: Kind::Estimate { tolerance },
    }
}

/// A ground point of a long-run output: its role, name, geocentric latitude, longitude and mask.
struct LongRunPoint<'a> {
    role: GroundRole,
    name: &'a str,
    latitude: f64,
    longitude: f64,
    mask: ElevationMask,
}

fn long_run(
    scenario: &Scenario,
    clock: &Clock<'_>,
    sats: &[Satellite],
    request: &LongRunCoverage,
) -> Outcome {
    let sensor = match &request.sensor {
        None => None,
        // `validate` has checked that the sensor exists.
        Some(name) => match scenario.sensors.iter().find(|s| &s.name == name) {
            Some(s) => match sensor_footprint(s) {
                Ok(f) => Some(f),
                Err(reason) => return Outcome::NotYetSupported(reason),
            },
            None => return Outcome::NotYetSupported("no such sensor"),
        },
    };
    let points = match long_run_points(scenario) {
        Ok(p) => p,
        Err(reason) => return Outcome::NotYetSupported(reason),
    };
    let (transform, dt) = match clock.frame(0.0) {
        Ok(f) => f,
        Err(f) => return Outcome::Refused(refused(f, 0.0)),
    };
    let mut pairs = Vec::with_capacity(sats.len() * points.len());
    for (i, sat) in sats.iter().enumerate() {
        let orbit = match circular(i, sat) {
            Ok(o) => o,
            Err(r) => return Outcome::Refused(r),
        };
        let kappa = (EARTH_ROTATION_RATE - sat.rates.node) / (sat.rates.mean + sat.rates.perigee);
        let track = match request.repeat {
            None => None,
            Some(r) => match RepeatTrack::new(r.revolutions, r.days) {
                Ok(t) if (kappa - t.rate_ratio()).abs() <= repeat_tolerance(r.revolutions) => {
                    Some(t)
                }
                _ => {
                    return Outcome::Refused(Refusal::Domain {
                        index: i,
                        quantity: "REPEAT",
                    });
                }
            },
        };
        let plane = EpochPlane::new(sat, transform, dt);
        for p in &points {
            let footprint = match sensor {
                Some(f) => And(f, p.mask).reach(orbit.radius, FOOTPRINT_SPHERE),
                None => p.mask.reach(orbit.radius, FOOTPRINT_SPHERE),
            };
            if !(footprint > 0.0 && footprint < core::f64::consts::PI) {
                return Outcome::Refused(Refusal::Footprint { satellite: i });
            }
            let geometry = LongRunGeometry {
                inclination: plane.inclination,
                latitude: p.latitude,
                footprint,
            };
            let (rates, cycle) = match track {
                None => (TorusRates::Incommensurate { kappa }, None),
                Some(track) => {
                    let ground_offset = p.longitude
                        - (plane.node_longitude + track.rate_ratio() * plane.argument_of_latitude);
                    (
                        TorusRates::Commensurate {
                            track,
                            ground_offset,
                        },
                        Some((ground_offset, track.revolutions())),
                    )
                }
            };
            let answer = match long_run_coverage(&geometry, rates) {
                Ok(a) => a,
                Err(e) => {
                    return Outcome::Refused(Refusal::Domain {
                        index: i,
                        quantity: long_run_quantity(e),
                    });
                }
            };
            let torus = Torus {
                inclination: plane.inclination,
                footprint,
                rate_ratio: kappa,
                period: orbit.period,
            };
            pairs.push(long_run_pair(&sat.name, p, &torus, answer, cycle));
        }
    }
    Outcome::Done(Payload::LongRunCoverage(pairs))
}

/// The stations, then the targets, as long-run ground points; or why one has no footprint.
fn long_run_points(scenario: &Scenario) -> Result<Vec<LongRunPoint<'_>>, &'static str> {
    let ground = scenario
        .stations
        .iter()
        .map(|p| (GroundRole::Station, p))
        .chain(scenario.targets.iter().map(|p| (GroundRole::Target, p)));
    let mut points = Vec::with_capacity(scenario.stations.len() + scenario.targets.len());
    for (role, p) in ground {
        // `validate` holds the coordinates and the mask inside the domains these refuse.
        let (Ok(station), Ok(mask)) = (
            Station::geodetic(
                Angle::from_degrees(p.latitude_deg).radians(),
                Angle::from_degrees(p.longitude_deg).radians(),
                p.height_km * M_PER_KM,
            ),
            ElevationMask::new(Angle::from_degrees(p.elevation_mask_deg).radians()),
        ) else {
            return Err("a ground point the footprint model refuses");
        };
        let r = station.position();
        points.push(LongRunPoint {
            role,
            name: &p.name,
            latitude: libm::atan2(r.z, libm::hypot(r.x, r.y)),
            longitude: Angle::from_degrees(p.longitude_deg).radians(),
            mask,
        });
    }
    Ok(points)
}

/// What a pair hands the library besides the point's latitude, and the draconitic period.
struct Torus {
    inclination: f64,
    footprint: f64,
    rate_ratio: f64,
    period: f64,
}

/// One pair's figures: its inputs exact, the statistics [`Kind::Estimate`] with the tolerances the
/// library's gates meet (module docs), the means also in seconds, and the repeat cycle's offset and
/// count, `cycle` holding the offset and `Np`.
///
/// Without a cycle the gates hold `P` and `ν` to `LONG_RUN_GATE` relative. With one they hold `P`
/// to `LONG_RUN_GATE · max(P, 10⁻³)` and match the count exactly; a count that is wrong is wrong by
/// a whole pass, so it states one pass, and `ν = n/Np` states `1/Np`. A mean carries the tolerances
/// of `P` and, without a cycle, of `ν` through its division to first order; with a cycle it is
/// taken at the count, which the assumptions say.
fn long_run_pair(
    satellite: &str,
    p: &LongRunPoint<'_>,
    torus: &Torus,
    answer: LongRun,
    cycle: Option<(f64, u32)>,
) -> LongRunPair {
    let period = torus.period;
    let s = answer.stats();
    let (p_tolerance, nu_tolerance, nu_stated) = match cycle {
        None => (
            LONG_RUN_GATE * s.coverage,
            LONG_RUN_GATE * s.passes_per_revolution,
            LONG_RUN_GATE * s.passes_per_revolution,
        ),
        Some((_, np)) => (
            LONG_RUN_GATE * s.coverage.max(1e-3),
            0.0,
            1.0 / f64::from(np),
        ),
    };
    let nu = s.passes_per_revolution;
    let mean = |m: f64| estimate(m, (p_tolerance + m * nu_tolerance) / nu);
    let in_seconds = |v: Value| Value {
        value: v.value * period,
        kind: match v.kind {
            Kind::Estimate { tolerance } => Kind::Estimate {
                tolerance: tolerance * period,
            },
            other => other,
        },
    };
    let mean_pass = s.mean_pass.map(mean);
    let mean_gap = s.mean_gap.map(mean);
    #[expect(clippy::cast_precision_loss, reason = "a pass count is far below 2^53")]
    let cycle = match (answer, cycle) {
        (
            LongRun::Commensurate {
                passes_per_cycle, ..
            },
            Some((offset, _)),
        ) => Some(LongRunCycle {
            ground_offset_rad: Value::exact(offset),
            passes_per_cycle: estimate(passes_per_cycle as f64, 1.0),
        }),
        _ => None,
    };
    LongRunPair {
        satellite: satellite.to_owned(),
        role: p.role,
        ground: p.name.to_owned(),
        inclination_rad: Value::exact(torus.inclination),
        latitude_rad: Value::exact(p.latitude),
        footprint_rad: Value::exact(torus.footprint),
        rate_ratio: Value::exact(torus.rate_ratio),
        period_s: Value::exact(period),
        cycle,
        coverage: estimate(s.coverage, p_tolerance),
        passes_per_revolution: estimate(nu, nu_stated),
        mean_pass_rev: mean_pass,
        mean_pass_s: mean_pass.map(in_seconds),
        mean_gap_rev: mean_gap,
        mean_gap_s: mean_gap.map(in_seconds),
    }
}

/// The refusal of an eclipse computation for satellite `index` at `at_s`: the Sun's span, or the
/// input the library names as outside its domain.
const fn eclipse_refusal(e: EclipseError, index: usize, at_s: f64) -> Refusal {
    let quantity = match e {
        EclipseError::OutsideSunSpan => return Refusal::SunSpan { at_s },
        EclipseError::BadRadius => "BAD_RADIUS",
        EclipseError::BadBeta => "BAD_BETA",
        EclipseError::BadPlane => "BAD_PLANE",
        EclipseError::BadSun => "BAD_SUN",
        EclipseError::BadSunDistance => "BAD_SUN_DISTANCE",
        EclipseError::BadRates => "BAD_RATES",
        EclipseError::BadInterval => "BAD_INTERVAL",
        EclipseError::BadTolerance => "BAD_TOLERANCE",
        // `EclipseError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "ECLIPSE",
    };
    Refusal::Domain { index, quantity }
}

fn beta_angle(scenario: &Scenario, clock: &Clock<'_>, sats: &[Satellite], step: f64) -> Outcome {
    let times = track_times(scenario.duration_s, step);
    let mut tracks = Vec::with_capacity(sats.len());
    for (i, sat) in sats.iter().enumerate() {
        let orbit = match circular(i, sat) {
            Ok(o) => o,
            Err(r) => return Outcome::Refused(r),
        };
        let mut samples = Vec::with_capacity(times.len());
        for &t in &times {
            let dt = match clock.at(t) {
                Ok((_, dt)) => dt,
                Err(f) => return Outcome::Refused(refused(f, t)),
            };
            let beta = match beta_at(&orbit, clock.sun, dt) {
                Ok(b) => b,
                Err(e) => return Outcome::Refused(eclipse_refusal(e, i, t)),
            };
            samples.push(BetaSample {
                t_s: Value::exact(t),
                beta_rad: Value::exact(beta),
            });
        }
        tracks.push(BetaTrack {
            satellite: sat.name.clone(),
            samples,
        });
    }
    Outcome::Done(Payload::BetaAngle(tracks))
}

fn eclipse(scenario: &Scenario, clock: &Clock<'_>, sats: &[Satellite], tol: f64) -> Outcome {
    let span = scenario.duration_s;
    let end = match clock.at(span) {
        Ok((_, dt)) => dt,
        Err(f) => return Outcome::Refused(refused(f, span)),
    };
    let body = spacelab_earth::EQUATORIAL_RADIUS;
    let [x, y, z] = clock.sun.position(0.0);
    let sun_distance = Vec3::new(x, y, z).norm();
    let error = tol + 4.0 * f64::EPSILON * end + NS_MAPPING;
    let located = |dt: f64| -> Result<Value, Refusal> {
        Ok(Value {
            value: clock.naive(dt).map_err(|f| refused(f, dt))?,
            kind: Kind::Sampled { error },
        })
    };
    let mapped = |windows: &[spacelab_coverage::Window],
                  holds: (bool, bool)|
     -> Result<Vec<WindowValue>, Refusal> {
        windows
            .iter()
            .map(|w| {
                let (rise_s, set_s) = window_ends(
                    w,
                    (0.0, end),
                    holds,
                    (Value::exact(0.0), Value::exact(span)),
                    located,
                )?;
                Ok(WindowValue { rise_s, set_s })
            })
            .collect()
    };
    let mut out = Vec::with_capacity(sats.len());
    for (i, sat) in sats.iter().enumerate() {
        let one = || -> Result<SatelliteEclipse, Refusal> {
            let orbit = circular(i, sat)?;
            let r = orbit.radius;
            let critical = critical_beta(r, body).map_err(|e| eclipse_refusal(e, i, 0.0))?;
            let beta = beta_at(&orbit, clock.sun, 0.0).map_err(|e| eclipse_refusal(e, i, 0.0))?;
            let fraction =
                eclipse_fraction(r, body, beta).map_err(|e| eclipse_refusal(e, i, 0.0))?;
            let cones = conical_eclipse(r, body, sun_distance, beta)
                .map_err(|e| eclipse_refusal(e, i, 0.0))?;
            // The epoch passed the Sun's span above, so a span refusal here is the study's end.
            let seasons = eclipse_seasons(&orbit, body, clock.sun, 0.0, end, tol)
                .map_err(|e| eclipse_refusal(e, i, span))?;
            let in_season = |dt: f64, at_s: f64| {
                in_eclipse_season(&orbit, body, clock.sun, dt)
                    .map_err(|e| eclipse_refusal(e, i, at_s))
            };
            let season_holds = (in_season(0.0, 0.0)?, in_season(end, span)?);
            Ok(SatelliteEclipse {
                satellite: sat.name.clone(),
                critical_beta_rad: Value::exact(critical),
                beta_rad: Value::exact(beta),
                fraction: Value::exact(fraction),
                duration_s: Value::exact(fraction * orbit.period),
                umbra: Value::exact(cones.umbra),
                penumbra: Value::exact(cones.penumbra),
                mean_shadow: Value {
                    value: cones.mean_shadow,
                    kind: Kind::Enclosure {
                        lower: cones.umbra,
                        upper: cones.penumbra,
                    },
                },
                seasons: mapped(&seasons.seasons, season_holds)?,
                full_sun: mapped(&seasons.full_sun, (!season_holds.0, !season_holds.1))?,
                least_beta_rad: Value {
                    value: seasons.least_beta.lower,
                    kind: Kind::Enclosure {
                        lower: seasons.least_beta.lower,
                        upper: seasons.least_beta.upper,
                    },
                },
                longest_eclipse_s: Value {
                    value: seasons.longest_eclipse.upper,
                    kind: Kind::Enclosure {
                        lower: seasons.longest_eclipse.lower,
                        upper: seasons.longest_eclipse.upper,
                    },
                },
            })
        };
        match one() {
            Ok(e) => out.push(e),
            Err(r) => return Outcome::Refused(r),
        }
    }
    Outcome::Done(Payload::Eclipse(out))
}

/// The refusal of a power computation for satellite `index` at `at_s`: the eclipse module's, or the
/// input the power module names as outside its domain.
const fn power_refusal(e: PowerError, index: usize, at_s: f64) -> Refusal {
    let quantity = match e {
        PowerError::Eclipse(e) => return eclipse_refusal(e, index, at_s),
        PowerError::BadBeta => "BAD_BETA",
        PowerError::BadHalfAngle => "BAD_HALF_ANGLE",
        PowerError::BadAnomaly => "BAD_ANOMALY",
        PowerError::BadNormal => "BAD_NORMAL",
        PowerError::BadArray => "BAD_ARRAY",
        PowerError::BadLoad => "BAD_LOAD",
        PowerError::BadBattery => "BAD_BATTERY",
        PowerError::BadPeriod => "BAD_PERIOD",
        PowerError::BadSunDistance => "BAD_SUN_DISTANCE",
        PowerError::BadNet => "BAD_NET",
        // `PowerError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "POWER",
    };
    Refusal::Domain { index, quantity }
}

const fn shadow(s: Shadow) -> power::Shadow {
    match s {
        Shadow::Cylinder => power::Shadow::Cylinder,
        Shadow::Cones => power::Shadow::Cones,
    }
}

/// The library's enclosure as a value at its `lower` or upper end.
const fn enclosure(e: spacelab_propagation::eclipse::Enclosure, lower: bool) -> Value {
    Value {
        value: if lower { e.lower } else { e.upper },
        kind: Kind::Enclosure {
            lower: e.lower,
            upper: e.upper,
        },
    }
}

/// The seven figures of a budget, each at its safe end.
const fn revolution(b: &power::PowerBudget) -> RevolutionPower {
    RevolutionPower {
        eclipse_half_angle_rad: enclosure(b.eclipse_half_angle, false),
        eclipse_duration_s: enclosure(b.eclipse_duration, false),
        mean_cosine: enclosure(b.mean_cosine, true),
        mean_array_power_w: enclosure(b.mean_array_power, true),
        array_energy_j: enclosure(b.array_energy, true),
        margin_j: enclosure(b.margin, true),
        depth_of_discharge: enclosure(b.depth_of_discharge, false),
    }
}

/// One sample of the β scan: β, the Sun's distance, the budget there and the floor of its box.
struct PowerSample {
    t: f64,
    beta: f64,
    sun_distance: f64,
    budget: power::PowerBudget,
    floor: f64,
}

fn power(scenario: &Scenario, clock: &Clock<'_>, sats: &[Satellite], p: &PowerBudget) -> Outcome {
    let attitude = match p.attitude {
        PanelAttitude::OrbitFixed { normal } => power::PanelAttitude::OrbitFixed { normal },
        PanelAttitude::SingleAxis => power::PanelAttitude::SingleAxisTracking,
        PanelAttitude::TwoAxis => power::PanelAttitude::TwoAxisTracking,
        PanelAttitude::NadirBodyFixed { normal } => power::PanelAttitude::NadirBodyFixed { normal },
        PanelAttitude::Inertial { normal } => power::PanelAttitude::InertiallyFixed { normal },
    };
    let array = SolarArray {
        area: p.array_area_m2,
        efficiency: p.efficiency,
        loss_per_year: p.loss_per_year,
        years: p.years,
        temperature_coefficient: p.temperature_coefficient_per_k,
        temperature_offset: p.temperature_offset_k,
    };
    let battery = Battery {
        capacity: p.capacity_wh * J_PER_WH,
        charge_efficiency: p.charge_efficiency,
        discharge_efficiency: p.discharge_efficiency,
    };
    let times = track_times(scenario.duration_s, p.step_s);
    let mut out = Vec::with_capacity(sats.len());
    for (i, sat) in sats.iter().enumerate() {
        let orbit = match circular(i, sat) {
            Ok(o) => o,
            Err(r) => return Outcome::Refused(r),
        };
        let one = || -> Result<SatellitePower, Refusal> {
            let dts = times
                .iter()
                .map(|&t| clock.at(t).map(|(_, dt)| dt).map_err(|f| refused(f, t)))
                .collect::<Result<Vec<_>, _>>()?;
            let gap = dts.windows(2).map(|w| w[1] - w[0]).fold(0.0_f64, f64::max);
            let beta_net = (orbit.node_rate.abs() + SUN_DIRECTION_RATE) * gap / 2.0;
            let distance_net = SUN_DISTANCE_RATE * gap / 2.0;
            let sample = |t: f64, dt: f64| -> Result<PowerSample, Refusal> {
                let beta = beta_at(&orbit, clock.sun, dt).map_err(|e| eclipse_refusal(e, i, t))?;
                let [x, y, z] = clock.sun.position(dt);
                let sun_distance = Vec3::new(x, y, z).norm();
                let floor = margin_floor(
                    &PowerInput {
                        orbit_radius: orbit.radius,
                        body_radius: spacelab_earth::EQUATORIAL_RADIUS,
                        sun_distance,
                        beta,
                        period: orbit.period,
                        shadow: shadow(p.shadow),
                        attitude,
                        array,
                        load: p.load_w,
                        battery,
                    },
                    beta_net,
                    distance_net,
                )
                .map_err(|e| power_refusal(e, i, t))?;
                Ok(PowerSample {
                    t,
                    beta,
                    sun_distance,
                    budget: floor.budget,
                    floor: floor.floor,
                })
            };
            // `track_times` starts at 0, so the first sample is the epoch.
            let first = sample(0.0, dts[0])?;
            let (mut least, mut worst) = (first.floor, None::<PowerSample>);
            for (&t, &dt) in times.iter().zip(&dts).skip(1) {
                let s = sample(t, dt)?;
                least = least.min(s.floor);
                if s.budget.margin.lower
                    < worst
                        .as_ref()
                        .map_or(first.budget.margin.lower, |w| w.budget.margin.lower)
                {
                    worst = Some(s);
                }
            }
            let worst = worst.as_ref().unwrap_or(&first);
            Ok(SatellitePower {
                satellite: sat.name.clone(),
                period_s: Value::exact(orbit.period),
                beta_rad: Value::exact(first.beta),
                sun_distance_m: Value::exact(first.sun_distance),
                epoch: revolution(&first.budget),
                samples: times.len(),
                beta_net_radius_rad: Value::exact(beta_net),
                sun_distance_net_radius_m: Value::exact(distance_net),
                study_margin_floor_j: Value::exact(least),
                worst_t_s: Value::exact(worst.t),
                worst_beta_rad: Value::exact(worst.beta),
                worst_sun_distance_m: Value::exact(worst.sun_distance),
                worst: revolution(&worst.budget),
            })
        };
        match one() {
            Ok(x) => out.push(x),
            Err(r) => return Outcome::Refused(r),
        }
    }
    Outcome::Done(Payload::PowerBudget(out))
}

/// The refusal of a thermal computation for satellite `index`: an iteration that did not converge,
/// or the input the thermal or the power module names as outside its domain. No instant is
/// evaluated, so a refusal the power module ties to one is placed at the epoch.
const fn thermal_refusal(e: ThermalError, index: usize) -> Refusal {
    let quantity = match e {
        ThermalError::NoConvergence | ThermalError::Integration(_) => {
            return Refusal::NoConvergence { index };
        }
        ThermalError::Power(e) => return power_refusal(e, index, 0.0),
        ThermalError::BadNadirAngle => "BAD_NADIR_ANGLE",
        ThermalError::BadAngularRadius => "BAD_ANGULAR_RADIUS",
        ThermalError::BadOrbit => "BAD_ORBIT",
        ThermalError::BadEnvironment => "BAD_ENVIRONMENT",
        ThermalError::BadRadiator => "BAD_RADIATOR",
        ThermalError::BadNode => "BAD_NODE",
        ThermalError::NoHeat => "NO_HEAT",
        ThermalError::BadRequirement => "BAD_REQUIREMENT",
        ThermalError::BadAnomaly => "BAD_ANOMALY",
        ThermalError::NoArea => "NO_AREA",
        // `ThermalError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "THERMAL",
    };
    Refusal::Domain { index, quantity }
}

/// A case's balance, each figure at the end the case reads (`hot`: upper), the time constant at
/// the end belonging to that equilibrium.
const fn thermal_case(b: &thermal::ThermalBalance, hot: bool) -> ThermalCaseResult {
    ThermalCaseResult {
        mean_absorbed_flux_w_m2: enclosure(b.mean_absorbed_flux, !hot),
        equilibrium_k: enclosure(b.equilibrium, !hot),
        time_constant_s: enclosure(b.time_constant, hot),
        minimum_k: enclosure(b.minimum, !hot),
        maximum_k: enclosure(b.maximum, !hot),
        iterations: b.iterations,
    }
}

fn thermal(sats: &[Satellite], t: &ThermalBalance) -> Outcome {
    let radiator = Radiator {
        normal: t.radiator_normal,
        faces: match t.faces {
            Faces::One => thermal::Faces::One,
            Faces::Two => thermal::Faces::Two,
        },
        emittance: t.emittance,
        absorptance: t.absorptance,
        drawn_off: t.drawn_off,
    };
    let mut out = Vec::with_capacity(sats.len());
    for (i, sat) in sats.iter().enumerate() {
        let orbit = match circular(i, sat) {
            Ok(o) => o,
            Err(r) => return Outcome::Refused(r),
        };
        let node = Node {
            area: t.radiator_area_m2,
            capacity: t.heat_capacity_j_k,
            internal_heat: t.internal_heat_w,
            period: orbit.period,
        };
        let balance = |c: &ThermalCase| {
            thermal_balance(
                &Exposure {
                    orbit_radius: orbit.radius,
                    body_radius: spacelab_earth::EQUATORIAL_RADIUS,
                    sun_distance: c.sun_distance_km * M_PER_KM,
                    beta: Angle::from_degrees(c.beta_deg).radians(),
                    shadow: shadow(t.shadow),
                    albedo: c.albedo,
                    earth_infrared: c.earth_infrared_w_m2,
                    radiator,
                },
                &node,
            )
            .map_err(|e| thermal_refusal(e, i))
        };
        let (hot, cold) = match balance(&t.hot).and_then(|h| Ok((h, balance(&t.cold)?))) {
            Ok(pair) => pair,
            Err(r) => return Outcome::Refused(r),
        };
        out.push(SatelliteThermal {
            satellite: sat.name.clone(),
            period_s: Value::exact(orbit.period),
            hot: thermal_case(&hot, true),
            cold: thermal_case(&cold, false),
        });
    }
    Outcome::Done(Payload::ThermalBalance(out))
}

/// The refusal of a design figure of satellite `index`: the input the library names, the limb, or
/// no signal and no noise.
const fn design_refusal(e: DesignError, index: usize) -> Refusal {
    match e {
        DesignError::OutOfDomain { quantity, .. } | DesignError::Overflow { quantity } => {
            Refusal::Domain { index, quantity }
        }
        DesignError::BeyondLimb { look_angle, limb } => Refusal::BeyondLimb {
            satellite: index,
            look_angle_rad: look_angle,
            limb_rad: limb,
        },
        DesignError::NoSignalNoNoise => Refusal::NoSignal,
        // `DesignError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => Refusal::Domain {
            index,
            quantity: "DESIGN",
        },
    }
}

/// `x` as an exact figure of satellite `index`, or the refusal of one that overflowed, named by
/// its results keyword.
fn figure(index: usize, keyword: &'static str, x: f64) -> Result<Value, Refusal> {
    if x.is_finite() {
        Ok(Value::exact(x))
    } else {
        Err(Refusal::Domain {
            index,
            quantity: keyword,
        })
    }
}

/// Degrees to radians, through `Angle`.
fn radians(deg: f64) -> f64 {
    Angle::from_degrees(deg).radians()
}

fn optical_design(sats: &[Satellite], d: &OpticalDesign) -> Result<OpticalDesignResult, Refusal> {
    let shared = |e| design_refusal(e, 0);
    let ifov = (d.pixel_pitch_um / 1e6) / (d.focal_length_mm / 1e3);
    let wavelength = d.wavelength_nm / 1e9;
    let cutoff = diffraction_cutoff(wavelength, d.f_number).map_err(shared)?;
    let frequency = d.frequency_per_mm * 1e3;
    let chain = MtfChain {
        cutoff,
        detector_width: d.detector_width_um / 1e6,
        smear_length: d.smear_length_um / 1e6,
        jitter_sigma: d.jitter_sigma_um / 1e6,
    };
    let snr = imaging_snr(
        &Radiometry {
            radiance: d.radiance_w_m2_sr,
            wavelength,
            f_number: d.f_number,
            pixel_pitch: d.pixel_pitch_um / 1e6,
            transmission: d.transmission,
            quantum_efficiency: d.quantum_efficiency,
            integration_time: d.integration_time_s,
        },
        &DetectorNoise {
            dark_current: d.dark_current_per_s,
            read_noise: d.read_noise,
        },
    )
    .map_err(shared)?;
    let mut result = OpticalDesignResult {
        ifov_rad: figure(0, "IFOV", ifov)?,
        cutoff_per_m: Value::exact(cutoff),
        mtf_diffraction: Value::exact(diffraction_mtf(frequency, cutoff).map_err(shared)?),
        mtf_detector: Value::exact(box_mtf(frequency, chain.detector_width).map_err(shared)?),
        mtf_smear: Value::exact(box_mtf(frequency, chain.smear_length).map_err(shared)?),
        mtf_jitter: Value::exact(jitter_mtf(frequency, chain.jitter_sigma).map_err(shared)?),
        mtf: Value::exact(chain.mtf(frequency).map_err(shared)?),
        signal_electrons: Value::exact(snr.signal),
        noise_electrons: Value::exact(snr.noise),
        snr: Value::exact(snr.snr),
        satellites: Vec::with_capacity(sats.len()),
    };
    let (look, half) = (radians(d.look_angle_deg), radians(d.half_field_of_view_deg));
    for (i, sat) in sats.iter().enumerate() {
        let altitude = circular(i, sat)?.radius - spacelab_earth::EQUATORIAL_RADIUS;
        let refused = |e| design_refusal(e, i);
        let r = spacelab_earth::EQUATORIAL_RADIUS;
        let g = ground_sample_distance(r, altitude, look, ifov).map_err(refused)?;
        let w = swath(r, altitude, look, half).map_err(refused)?;
        result.satellites.push(SatelliteOptical {
            satellite: sat.name.clone(),
            altitude_m: figure(i, "ALTITUDE", altitude)?,
            gsd_cross_track_m: Value::exact(g.cross_track),
            gsd_along_track_m: Value::exact(g.along_track),
            slant_range_m: Value::exact(g.slant_range),
            incidence_rad: Value::exact(g.incidence),
            swath_lower_edge_m: Value::exact(w.lower_edge),
            swath_upper_edge_m: Value::exact(w.upper_edge),
            swath_width_m: Value::exact(w.width),
        });
    }
    Ok(result)
}

fn sar_design(sats: &[Satellite], d: &SarDesign) -> Result<SarDesignResult, Refusal> {
    let slant = slant_range_resolution(d.bandwidth_hz).map_err(|e| design_refusal(e, 0))?;
    let slant = Value::exact(slant);
    let r = spacelab_earth::EQUATORIAL_RADIUS;
    let look = radians(d.look_angle_deg);
    let mut satellites = Vec::with_capacity(sats.len());
    for (i, sat) in sats.iter().enumerate() {
        let a = circular(i, sat)?.radius;
        let altitude = a - r;
        let speed = (sat.elements.mu / a).sqrt();
        let refused = |e| design_refusal(e, i);
        let ground = ground_range_resolution(r, altitude, look, d.bandwidth_hz).map_err(refused)?;
        let azimuth = azimuth_resolution(r, altitude, look, d.wavelength_m, d.antenna_length_m)
            .map_err(refused)?;
        let doppler = doppler_bandwidth(speed, d.wavelength_m, d.wavelength_m / d.antenna_length_m)
            .map_err(refused)?;
        let radar = SarRadar {
            average_power: d.average_power_w,
            antenna_gain: d.antenna_gain,
            wavelength: d.wavelength_m,
            bandwidth: d.bandwidth_hz,
            system_temperature: d.system_temperature_k,
            losses: d.losses,
            platform_speed: speed,
        };
        let noise = Value::exact(nesz(&radar, r, altitude, look).map_err(refused)?);
        let target_snr = match distributed_target_snr(d.sigma0, noise.value).map_err(refused)? {
            Snr::Finite(x) => Some(Value::exact(x)),
            Snr::NoiseFree => None,
        };
        let pulses = PulseTiming::new(
            r,
            altitude,
            radians(d.near_look_angle_deg),
            radians(d.far_look_angle_deg),
            d.pulse_length_s,
            d.nadir_length_s,
        )
        .map_err(refused)?;
        let (onset, close, nadir) = pulses.times();
        let timing = match pulses.timing(d.prf_hz).map_err(refused)? {
            Timing::Clear { pulses_in_flight } => SarTiming::Clear {
                pulses_in_flight,
                prf_band_hz: pulses
                    .echo_band(pulses_in_flight)
                    .map(|(low, high)| (Value::exact(low), Value::exact(high))),
            },
            Timing::NadirInWindow { pulses_back } => SarTiming::NadirInWindow { pulses_back },
            Timing::TransmitInWindow => SarTiming::TransmitInWindow,
        };
        satellites.push(SatelliteSar {
            satellite: sat.name.clone(),
            altitude_m: figure(i, "ALTITUDE", altitude)?,
            platform_speed_m_s: figure(i, "PLATFORM_SPEED", speed)?,
            ground_range_resolution_m: Value::exact(ground),
            azimuth_resolution_m: Value::exact(azimuth),
            doppler_bandwidth_hz: Value::exact(doppler),
            nesz: noise,
            target_snr,
            echo_onset_s: Value::exact(onset),
            reception_close_s: Value::exact(close),
            nadir_onset_s: Value::exact(nadir),
            timing,
        });
    }
    Ok(SarDesignResult {
        slant_range_resolution_m: slant,
        satellites,
    })
}

/// The name a collision refusal gives: the library error's in upper case.
const fn exposure_quantity(e: ExposureError) -> &'static str {
    match e {
        ExposureError::Flux { .. } => "FLUX",
        ExposureError::Duration { .. } => "DURATION",
        ExposureError::Exposure(_) => "EXPOSURE",
        ExposureError::CrossSection(_) => "CROSS_SECTION",
        ExposureError::Density(_) => "DENSITY",
        ExposureError::RelativeSpeed(_) => "RELATIVE_SPEED",
        ExposureError::Orbit { .. } => "ORBIT",
        ExposureError::Shell { .. } => "SHELL",
        ExposureError::Apsides { .. } => "APSIDES",
        ExposureError::Edges => "EDGES",
        ExposureError::Output { .. } => "OUTPUT",
        ExposureError::Encounter { .. } => "ENCOUNTER",
        ExposureError::Threshold(_) => "THRESHOLD",
        // `ExposureError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "COLLISION",
    }
}

/// `[lower, upper]` as an enclosure of satellite `index` whose value is its upper end, or the
/// refusal of an upper end that overflowed, named by its results keyword.
fn upper_end(
    index: usize,
    keyword: &'static str,
    lower: f64,
    upper: f64,
) -> Result<Value, Refusal> {
    figure(index, keyword, upper)?;
    Ok(Value {
        value: upper,
        kind: Kind::Enclosure { lower, upper },
    })
}

fn collision(
    sats: &[Satellite],
    catalogue: &[Apsides],
    c: &CollisionRisk,
) -> Result<CollisionRiskResult, Refusal> {
    use core::f64::consts::PI;
    let shared = |e| Refusal::Domain {
        index: 0,
        quantity: exposure_quantity(e),
    };
    let segments: Vec<FluxSegment> = c
        .fluxes_per_m2_s
        .iter()
        .map(|&flux| FluxSegment {
            flux,
            duration: c.segment_duration_s,
        })
        .collect();
    let expected = expected_impacts(&segments, c.cross_section_m2).map_err(shared)?;
    let probability =
        cumulative_collision_probability(&segments, c.cross_section_m2).map_err(shared)?;
    let radii = pc_threshold_radii(c.hard_body_radius_m, c.position_sigma_m, c.pc_threshold)
        .map_err(shared)?;
    let mut result = CollisionRiskResult {
        expected_impacts: figure(0, "EXPECTED_IMPACTS", expected)?,
        probability: figure(0, "PROBABILITY", probability)?,
        below_limit: probability < c.probability_limit,
        miss_distance_m: upper_end(0, "MISS_DISTANCE", radii.inner, radii.outer)?,
        catalogue_objects: catalogue.len(),
        satellites: Vec::with_capacity(sats.len()),
    };
    let hard_body = PI * c.hard_body_radius_m * c.hard_body_radius_m;
    let (near, far) = (
        PI * radii.inner * radii.inner,
        PI * radii.outer * radii.outer,
    );
    let w = c.shell_half_width_km * M_PER_KM;
    for (i, sat) in sats.iter().enumerate() {
        let r = circular(i, sat)?.radius;
        let refused = |e| Refusal::Domain {
            index: i,
            quantity: exposure_quantity(e),
        };
        let (inner, outer) = (r - w, r + w);
        let mut density = [0.0];
        let held = spatial_density(catalogue, &[inner, outer], &mut density).map_err(refused)?;
        let speed = isotropic_mean_relative_speed(r, sat.elements.mu).map_err(refused)?;
        let rate = |area| encounter_rate(density[0], area, speed).map_err(refused);
        result.satellites.push(SatelliteCollision {
            satellite: sat.name.clone(),
            shell_inner_m: figure(i, "SHELL_INNER", inner)?,
            shell_outer_m: figure(i, "SHELL_OUTER", outer)?,
            objects_in_shell: figure(i, "OBJECTS_IN_SHELL", held)?,
            spatial_density_per_m3: figure(i, "SPATIAL_DENSITY", density[0])?,
            relative_speed_m_s: figure(i, "RELATIVE_SPEED", speed)?,
            collision_rate_per_s: figure(i, "COLLISION_RATE", rate(hard_body)?)?,
            manoeuvre_rate_per_s: upper_end(i, "MANOEUVRE_RATE", rate(near)?, rate(far)?)?,
        });
    }
    Ok(result)
}

/// The name a lifetime refusal gives: the library error's in upper case.
const fn lifetime_quantity(e: LifetimeError) -> &'static str {
    match e {
        LifetimeError::Horizon(_) => "HORIZON",
        LifetimeError::Chunk(_) => "CHUNK",
        LifetimeError::TooManyChunks { .. } => "TOO_MANY_CHUNKS",
        LifetimeError::Tolerance(_) => "TOLERANCE",
        LifetimeError::InitialState(_) => "INITIAL_STATE",
        LifetimeError::NoLifetime(_) => "NO_LIFETIME",
        LifetimeError::DecayParameters(_) => "DECAY_PARAMETERS",
        // `LifetimeError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "LIFETIME",
    }
}

/// The name a screening refusal gives: the library error's in upper case.
const fn screening_quantity(e: ScreeningError) -> &'static str {
    match e {
        ScreeningError::Horizon(_) => "HORIZON",
        ScreeningError::Tolerance(_) => "TOLERANCE",
        ScreeningError::Interval(_) => "INTERVAL",
        ScreeningError::Sweep(_) => "SWEEP",
        ScreeningError::EndOfLifeEccentricity(_) => "END_OF_LIFE_ECCENTRICITY",
        // King-Hele's refusals and any the library learns later: still a domain refusal.
        _ => "SCREENING",
    }
}

/// The library's record of `rule`.
const fn library_rule(rule: LifetimeRule) -> screening::Rule {
    match rule {
        LifetimeRule::EsaLeoClearance => screening::ESA_LEO_CLEARANCE,
        LifetimeRule::EsaLeoCrossing => screening::ESA_LEO_CROSSING,
        LifetimeRule::IadcLeoDisposal => screening::IADC_LEO_DISPOSAL,
        LifetimeRule::FccFiveYear => screening::FCC_FIVE_YEAR,
        LifetimeRule::EuSpaceActLeo => screening::EU_SPACE_ACT_LEO,
    }
}

/// The library's verdict as the results word's.
const fn verdict(v: screening::ScreeningVerdict) -> ScreeningVerdict {
    match v {
        screening::ScreeningVerdict::Pass => ScreeningVerdict::Pass,
        screening::ScreeningVerdict::Fail => ScreeningVerdict::Fail,
        screening::ScreeningVerdict::Undetermined(why) => match why {
            Undetermined::Straddles => ScreeningVerdict::Straddles,
            Undetermined::NoLimit => ScreeningVerdict::NoLimit,
            Undetermined::UnresolvedMembers => ScreeningVerdict::UnresolvedMembers,
            Undetermined::EmptySweep => ScreeningVerdict::EmptySweep,
        },
    }
}

/// The request's mean elements as the mean equinoctial state `[a, k, h, q, p, λ]` the decay starts
/// from, SI.
fn mean_equinoctial(l: &LifetimeScreening) -> [f64; 6] {
    let a = l.mean_semi_major_axis_km * M_PER_KM;
    let e = l.mean_eccentricity;
    let raan = radians(l.mean_raan_deg);
    let longitude = raan + radians(l.mean_arg_of_pericenter_deg);
    let half = libm::tan(radians(l.mean_inclination_deg) / 2.0);
    [
        a,
        e * libm::cos(longitude),
        e * libm::sin(longitude),
        half * libm::cos(raan),
        half * libm::sin(raan),
        radians(l.mean_anomaly_deg) + longitude,
    ]
}

/// Unix seconds of a naive UTC instant, `ns` nanoseconds past J2000's naive noon.
#[expect(
    clippy::cast_precision_loss,
    reason = "whole seconds of a calendar date are far below 2^53, and the nanoseconds below 1e9"
)]
fn unix_seconds(ns: i128) -> f64 {
    let ns_per_s = 1_000_000_000;
    (ns.div_euclid(ns_per_s) + UNIX_AT_J2000) as f64
        + ns.rem_euclid(ns_per_s) as f64 / NS_PER_SECOND
}

/// The toy cycle of `lifetime_screening`'s tests as a [`DecayAtmosphere`]: a non-rotating
/// exponential atmosphere whose level is `1 + A sin(2π(t₀ + t)/P)`.
struct CycleAtmosphere {
    /// `ρ₀`, kg/m³.
    density: f64,
    /// `R + h₀`, m.
    radius: f64,
    /// `H`, m.
    scale: f64,
    /// `A`.
    amplitude: f64,
    /// `P`, s.
    period: f64,
    /// `t₀`, s.
    t0: f64,
}

impl DecayAtmosphere for CycleAtmosphere {
    fn density(&self, elapsed: f64, position: [f64; 3]) -> f64 {
        let [x, y, z] = position;
        let distance = libm::sqrt(x * x + y * y + z * z);
        let phase = core::f64::consts::TAU * (self.t0 + elapsed) / self.period;
        self.density
            * (1.0 + self.amplitude * libm::sin(phase))
            * libm::exp(-(distance - self.radius) / self.scale)
    }

    fn velocity(&self, _position: [f64; 3]) -> [f64; 3] {
        [0.0; 3]
    }
}

/// The first instant, Unix seconds, of the first start's span `[start, start + horizon]` that
/// `drivers`' `[from, to)` does not cover, or `None` when it covers every span.
fn uncovered(drivers: &Drivers, first_unix: f64, offsets: &[f64], horizon: f64) -> Option<f64> {
    offsets.iter().find_map(|&offset| {
        let start = first_unix + offset;
        if start < drivers.from_unix {
            Some(start)
        } else if start + horizon >= drivers.to_unix {
            Some(drivers.to_unix.max(start))
        } else {
            None
        }
    })
}

/// The past cycles of an analog-cycle forecast, each with its shift and flux ratio. A cycle is
/// drawn on when its shifted present and every start's shifted span lie in the measured history.
fn analog_cycles(
    d: &Drivers,
    first_unix: f64,
    offsets: &[f64],
    horizon: f64,
    epoch_unix: f64,
) -> Result<Vec<AnalogCycle>, Refusal> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "day numbers and their differences are far below 2^53"
    )]
    let seconds = |day: i64| day as f64 * SECONDS_PER_DAY;
    let present = seconds(d.present_day);
    let now = d.history.state(present).f107a_trailing;
    let Some((&last, past)) = d.minima_days.split_last() else {
        return Err(Refusal::NoAnalogCycle {
            at_s: first_unix - epoch_unix,
        });
    };
    let mut cycles = Vec::new();
    for &minimum in past {
        let shift = seconds(last - minimum);
        let inside = |start: f64| start >= d.from_unix && start + horizon < d.to_unix;
        if present - shift < d.from_unix || !offsets.iter().all(|o| inside(first_unix + o - shift))
        {
            continue;
        }
        let ratio = now / d.history.state(present - shift).f107a_trailing;
        if !(ratio.is_finite() && ratio > 0.0) {
            return Err(Refusal::Domain {
                index: 0,
                quantity: "ANALOG_RATIO",
            });
        }
        cycles.push(AnalogCycle {
            minimum_s: Value::exact(seconds(minimum) - epoch_unix),
            shift_s: Value::exact(shift),
            ratio: Value::exact(ratio),
        });
    }
    if cycles.is_empty() {
        return Err(Refusal::NoAnalogCycle {
            at_s: first_unix - epoch_unix,
        });
    }
    Ok(cycles)
}

#[allow(
    clippy::too_many_lines,
    reason = "the model, the sweep under one of three atmospheres and the screenings: one chain"
)]
fn lifetime(
    scenario: &Scenario,
    clock: &Clock<'_>,
    drivers: Option<&Drivers>,
    l: &LifetimeScreening,
) -> Result<LifetimeResult, Refusal> {
    let domain = |index, quantity| Refusal::Domain { index, quantity };
    let mu = scenario.force_model.gm_km3_s2() * M3_PER_KM3;
    let body = spacelab_earth::EQUATORIAL_RADIUS;
    let zonal = match scenario.force_model {
        ForceModel::TwoBody { .. } => DsstZonal::new(mu, body, vec![0.0; 3]),
        ForceModel::J2Secular {
            j2,
            reference_radius_km,
            ..
        } => DsstZonal::from_j(mu, reference_radius_km * M_PER_KM, &[j2]),
    }
    .map_err(|_| domain(0, "ZONAL_FIELD"))?;
    let model = DecayModel {
        zonal: &zonal,
        drag: DsstAtmosphericDrag::new(l.drag_coefficient, l.area_to_mass_m2_kg, mu),
        mu,
        body_radius: body,
        reentry_altitude: DEFAULT_REENTRY_ALTITUDE,
    };
    let initial = mean_equinoctial(l);
    let count = usize::try_from(l.starts).map_err(|_| domain(0, "STARTS"))?;
    let offsets =
        cycle_start_epochs(0.0, l.cycle_s, count).map_err(|e| domain(0, screening_quantity(e)))?;
    let (horizon, chunk, tolerance) = (l.horizon_s, l.chunk_s, l.tolerance_s);
    let mut forecast = None;
    let ensemble = match l.atmosphere {
        LifetimeAtmosphere::ExponentialCycle {
            reference_density_kg_m3,
            reference_altitude_km,
            scale_height_km,
            cycle_amplitude,
        } => {
            let member = |t0| CycleAtmosphere {
                density: reference_density_kg_m3,
                radius: body + reference_altitude_km * M_PER_KM,
                scale: scale_height_km * M_PER_KM,
                amplitude: cycle_amplitude,
                period: l.cycle_s,
                t0,
            };
            solar_cycle_sweep(&model, member, &offsets, initial, horizon, chunk, tolerance)
        }
        LifetimeAtmosphere::Nrlmsise00 | LifetimeAtmosphere::Sdtm1 => {
            let first_unix = unix_seconds(l.first_start.naive_ns_since_j2000());
            let epoch_unix = unix_seconds(clock.start_naive_ns);
            let refused = |unix: f64| Refusal::SpaceWeather {
                at_s: unix - epoch_unix,
            };
            // A history too short to warm up covers nothing, from the first start on.
            let d = drivers.ok_or_else(|| refused(first_unix))?;
            let field = matches!(l.atmosphere, LifetimeAtmosphere::Sdtm1)
                .then_some((&SDTM_FIELD, &SDTM_ENVELOPE));
            let member = |scenario, offset| ScenarioAtmosphere {
                history: &d.history,
                scenario,
                epoch: first_unix + offset,
                field,
                tolerance: SCENARIO_TOLERANCE,
            };
            match l.forecast {
                None => {
                    if let Some(at) = uncovered(d, first_unix, &offsets, horizon) {
                        return Err(refused(at));
                    }
                    solar_cycle_sweep(
                        &model,
                        |offset| member(DriverScenario::Observed, offset),
                        &offsets,
                        initial,
                        horizon,
                        chunk,
                        tolerance,
                    )
                }
                Some(LifetimeForecast::AnalogCycles) => {
                    let cycles = analog_cycles(d, first_unix, &offsets, horizon, epoch_unix)?;
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "a day number, far below 2^53 seconds when times 86 400"
                    )]
                    let present = d.present_day as f64 * SECONDS_PER_DAY;
                    // The start's ratio has relaxed from the present to the start already.
                    let analog = |i: usize| {
                        let (offset, cycle) = (offsets[i / cycles.len()], cycles[i % cycles.len()]);
                        let (shift, ratio) = (cycle.shift_s.value, cycle.ratio.value);
                        let since = (first_unix + offset - present).max(0.0);
                        let scenario = DriverScenario::Analog {
                            shift_days: shift / SECONDS_PER_DAY,
                            ratio: 1.0 + (ratio - 1.0) * libm::exp(-since / ANALOG_RELAXATION),
                            tau: ANALOG_RELAXATION,
                        };
                        member(scenario, offset)
                    };
                    let members = offsets.len() * cycles.len();
                    let ensemble = ensemble_lifetime(
                        &model, analog, members, initial, horizon, chunk, tolerance,
                    );
                    if ensemble.is_ok() {
                        let held = DriverScenario::Persistence(d.history.state(present));
                        let persistence = solar_cycle_sweep(
                            &model,
                            |offset| member(held, offset),
                            &offsets,
                            initial,
                            horizon,
                            chunk,
                            tolerance,
                        )
                        .map_err(|(index, e)| domain(index, lifetime_quantity(e)))?;
                        forecast = Some(LifetimeForecastResult {
                            present_s: Value::exact(present - epoch_unix),
                            relaxation_s: Value::exact(ANALOG_RELAXATION),
                            cycles,
                            persistence_lifetimes_s: sampled(&persistence, tolerance),
                            persistence_survivors: persistence.survivors(),
                            persistence_unresolved: persistence.unresolved(),
                        });
                    }
                    ensemble
                }
            }
        }
    }
    .map_err(|(index, e)| domain(index, lifetime_quantity(e)))?;
    let mut screenings = Vec::with_capacity(l.rules.len());
    for &rule in &l.rules {
        let s = screen_ensemble(
            &library_rule(rule),
            &ensemble,
            l.mean_eccentricity,
            l.conformal_radius,
            horizon,
        )
        .map_err(|e| domain(0, screening_quantity(e)))?;
        let window = match (s.interval, ensemble.quantile(s.percentile)) {
            (None, _) => LifetimeWindow::None,
            (Some(i), None) => LifetimeWindow::Censored {
                lower_s: figure(0, "WINDOW_LOWER", i.lower())?,
            },
            (Some(i), Some(point)) => {
                figure(0, "WINDOW", i.upper())?;
                if forecast.is_some() {
                    let end = |value: f64, sign: f64| Value {
                        value,
                        kind: Kind::Sampled {
                            error: tolerance * libm::exp(sign * l.conformal_radius),
                        },
                    };
                    LifetimeWindow::Sampled {
                        lower_s: end(i.lower(), -1.0),
                        upper_s: end(i.upper(), 1.0),
                    }
                } else {
                    LifetimeWindow::Bounded(Value {
                        value: point,
                        kind: Kind::Enclosure {
                            lower: i.lower(),
                            upper: i.upper(),
                        },
                    })
                }
            }
        };
        screenings.push(RuleScreening {
            rule,
            percentile: Value::exact(s.percentile),
            window,
            verdict: verdict(s.verdict),
        });
    }
    Ok(LifetimeResult {
        forecast,
        start_offsets_s: offsets.iter().map(|&t| Value::exact(t)).collect(),
        lifetimes_s: sampled(&ensemble, tolerance),
        survivors: ensemble.survivors(),
        unresolved: ensemble.unresolved(),
        screenings,
    })
}

/// An ensemble's re-entry epochs, ascending, each a bisection root within `tolerance`.
fn sampled(ensemble: &LifetimeEnsemble, tolerance: f64) -> Vec<Value> {
    ensemble
        .reentry_times()
        .iter()
        .map(|&t| Value {
            value: t,
            kind: Kind::Sampled { error: tolerance },
        })
        .collect()
}

/// The name a Δv item's refusal gives: the library error's in upper case.
const fn delta_v_quantity(e: DeltaVError) -> &'static str {
    match e {
        DeltaVError::Radius => "RADIUS",
        DeltaVError::Mu => "MU",
        DeltaVError::Value => "VALUE",
        DeltaVError::Margin => "MARGIN",
        DeltaVError::Time => "TIME",
        DeltaVError::Count => "COUNT",
        DeltaVError::PlaneChange => "PLANE_CHANGE",
        DeltaVError::Inclination => "INCLINATION",
        DeltaVError::Field => "FIELD",
        DeltaVError::NodeChange => "NODE_CHANGE",
        DeltaVError::NoPrecession => "NO_PRECESSION",
        DeltaVError::NoDriftOrbit => "NO_DRIFT_ORBIT",
        DeltaVError::BelowFloor(_) => "BELOW_FLOOR",
        DeltaVError::Floor => "FLOOR",
        DeltaVError::Phase => "PHASE",
        DeltaVError::Revolutions => "REVOLUTIONS",
        DeltaVError::Perigee => "PERIGEE",
        DeltaVError::Decay(_) => "DECAY",
        // `DeltaVError` is non-exhaustive: a refusal it learns later is still a domain refusal.
        _ => "DELTA_V",
    }
}

/// The name an Edelbaum refusal gives.
const fn edelbaum_quantity(e: EdelbaumError) -> &'static str {
    match e {
        EdelbaumError::Speed => "SPEED",
        EdelbaumError::PlaneChange => "PLANE_CHANGE",
        _ => "EDELBAUM",
    }
}

/// How an item enters the budget: a Δv, or a rate over a duration.
enum Spend {
    Once(DeltaV),
    Over(DeltaVRate, f64),
}

/// One item at its inputs in SI: its result and how it enters the budget.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per item kind: a table of library calls, not logic"
)]
fn delta_v_item(
    item: &DeltaVItem,
    mu: f64,
    field: J2Field,
) -> Result<(DeltaVItemResult, Spend), &'static str> {
    let km = |x: f64| x * M_PER_KM;
    let rad = |deg: f64| Angle::from_degrees(deg).radians();
    let q = delta_v_quantity;
    let x = Value::exact;
    let (spend, detail) = match item.kind {
        DeltaVKind::Hohmann {
            from_radius_km,
            to_radius_km,
        } => {
            let h = hohmann(km(from_radius_km), km(to_radius_km), mu).map_err(q)?;
            let detail = DeltaVDetail::Hohmann {
                first_burn_m_s: x(h.first.metres_per_second()),
                second_burn_m_s: x(h.second.metres_per_second()),
                transfer_time_s: x(h.time),
            };
            (Spend::Once(h.total()), detail)
        }
        DeltaVKind::SemiMajorAxisCorrection {
            semi_major_axis_km,
            delta_semi_major_axis_km,
        } => {
            let dv = semi_major_axis_correction(
                km(semi_major_axis_km),
                km(delta_semi_major_axis_km),
                mu,
            )
            .map_err(q)?;
            (Spend::Once(dv), DeltaVDetail::None)
        }
        DeltaVKind::InclinationCorrection {
            semi_major_axis_km,
            delta_inclination_deg,
        } => {
            let dv = inclination_correction(km(semi_major_axis_km), rad(delta_inclination_deg), mu)
                .map_err(q)?;
            (Spend::Once(dv), DeltaVDetail::None)
        }
        DeltaVKind::PlaneSpreadByTime {
            semi_major_axis_km,
            inclination_deg,
            delta_raan_deg,
            drift_time_s,
            floor_radius_km,
        } => spread(plane_spread_by_time(
            km(semi_major_axis_km),
            rad(inclination_deg),
            rad(delta_raan_deg),
            drift_time_s,
            field,
            km(floor_radius_km),
        ))?,
        DeltaVKind::PlaneSpreadByDriftOrbit {
            semi_major_axis_km,
            inclination_deg,
            delta_raan_deg,
            drift_semi_major_axis_km,
            floor_radius_km,
        } => spread(plane_spread_by_drift_orbit(
            km(semi_major_axis_km),
            rad(inclination_deg),
            rad(delta_raan_deg),
            km(drift_semi_major_axis_km),
            field,
            km(floor_radius_km),
        ))?,
        DeltaVKind::Phasing {
            semi_major_axis_km,
            phase_deg,
            revolutions,
            floor_radius_km,
        } => {
            let p = phasing(
                km(semi_major_axis_km),
                rad(phase_deg),
                revolutions,
                mu,
                km(floor_radius_km),
            )
            .map_err(q)?;
            let detail = DeltaVDetail::Phasing {
                semi_major_axis_m: x(p.semi_major_axis),
                other_apsis_m: x(p.other_apsis),
                time_s: x(p.time),
            };
            (Spend::Once(p.delta_v), detail)
        }
        DeltaVKind::DragMakeup {
            semi_major_axis_km,
            density_kg_m3,
            ballistic_coefficient_m2_kg,
            duration_s,
        } => {
            let rate = drag_makeup(
                km(semi_major_axis_km),
                density_kg_m3,
                ballistic_coefficient_m2_kg,
                mu,
            )
            .map_err(q)?;
            let detail = DeltaVDetail::Rate {
                rate_m_s2: x(rate.metres_per_second_per_second()),
            };
            (Spend::Over(rate, duration_s), detail)
        }
        DeltaVKind::Avoidance {
            manoeuvres_per_year,
            per_manoeuvre_m_s,
            duration_s,
        } => {
            let per = DeltaV::from_metres_per_second(per_manoeuvre_m_s).map_err(q)?;
            let rate = avoidance_allowance(manoeuvres_per_year, per).map_err(q)?;
            let detail = DeltaVDetail::Rate {
                rate_m_s2: x(rate.metres_per_second_per_second()),
            };
            (Spend::Over(rate, duration_s), detail)
        }
        DeltaVKind::Deorbit {
            semi_major_axis_km,
            perigee_radius_km,
        } => {
            let dv = deorbit(km(semi_major_axis_km), km(perigee_radius_km), mu).map_err(q)?;
            (Spend::Once(dv), DeltaVDetail::None)
        }
        DeltaVKind::Edelbaum {
            from_radius_km,
            to_radius_km,
            delta_inclination_deg,
        } => {
            let (v0, v1) = (
                (mu / km(from_radius_km)).sqrt(),
                (mu / km(to_radius_km)).sqrt(),
            );
            let dv =
                edelbaum_delta_v(v0, v1, rad(delta_inclination_deg)).map_err(edelbaum_quantity)?;
            let detail = DeltaVDetail::Edelbaum {
                from_speed_m_s: x(v0),
                to_speed_m_s: x(v1),
            };
            (
                Spend::Once(DeltaV::from_metres_per_second(dv).map_err(q)?),
                detail,
            )
        }
        DeltaVKind::Impulse { delta_v_m_s } => (
            Spend::Once(DeltaV::from_metres_per_second(delta_v_m_s).map_err(q)?),
            DeltaVDetail::None,
        ),
    };
    let delta_v = match spend {
        Spend::Once(dv) => dv,
        Spend::Over(rate, seconds) => rate.over(seconds).map_err(q)?,
    };
    Ok((
        DeltaVItemResult {
            name: item.name.clone(),
            item: item.kind.keyword(),
            delta_v_m_s: x(delta_v.metres_per_second()),
            margin: x(item.margin),
            detail,
        },
        spend,
    ))
}

/// A plane spread's Δv and detail, or its refusal's name.
fn spread(
    s: Result<delta_v::PlaneSpread, DeltaVError>,
) -> Result<(Spend, DeltaVDetail), &'static str> {
    let s = s.map_err(delta_v_quantity)?;
    Ok((
        Spend::Once(s.delta_v),
        DeltaVDetail::PlaneSpread {
            drift_semi_major_axis_m: Value::exact(s.drift_axis),
            drift_time_s: Value::exact(s.time),
        },
    ))
}

fn delta_v_budget(scenario: &Scenario, capacity_m_s: Option<f64>) -> Outcome {
    let mu = scenario.force_model.gm_km3_s2() * M3_PER_KM3;
    let field = match scenario.force_model {
        ForceModel::J2Secular {
            j2,
            reference_radius_km,
            ..
        } => J2Field {
            mu,
            radius: reference_radius_km * M_PER_KM,
            j2,
        },
        ForceModel::TwoBody { .. } => J2Field {
            mu,
            radius: spacelab_earth::EQUATORIAL_RADIUS,
            j2: 0.0,
        },
    };
    let mut budget = DeltaVBudget::new();
    let mut items = Vec::with_capacity(scenario.delta_v_items.len());
    for (index, item) in scenario.delta_v_items.iter().enumerate() {
        let added = delta_v_item(item, mu, field).and_then(|(result, spend)| {
            match spend {
                Spend::Once(dv) => budget.add(dv, item.margin),
                Spend::Over(rate, seconds) => budget.add_rate(rate, seconds, item.margin),
            }
            .map_err(delta_v_quantity)?;
            Ok(result)
        });
        match added {
            Ok(result) => items.push(result),
            Err(quantity) => return Outcome::Refused(Refusal::Domain { index, quantity }),
        }
    }
    // `validate` holds a capacity finite and non-negative, which `DeltaV` takes.
    let fits = capacity_m_s
        .and_then(|c| DeltaV::from_metres_per_second(c).ok())
        .map(|c| budget.fits(c));
    Outcome::Done(Payload::DeltaVBudget(DeltaVBudgetResult {
        items,
        total_m_s: Value::exact(budget.total().metres_per_second()),
        fits,
    }))
}

/// The sphere every footprint cap is taken on: WGS 84's `a`, with no deflection margin.
const FOOTPRINT_SPHERE: CullBody = CullBody {
    min_radius_m: spacelab_earth::EQUATORIAL_RADIUS,
    deflection_margin_rad: 0.0,
};

/// The constraint a sensor's footprint is the cap of: its cone and its minimum elevation, the
/// horizon if it states none; or why it has no cap footprint.
fn sensor_footprint(sensor: &Sensor) -> Result<And<Cone, ElevationMask>, &'static str> {
    let FieldOfView::Cone { half_angle_deg } = sensor.fov else {
        return Err("a rectangular field of view has no cap footprint");
    };
    // `validate` holds both inside the domains these constructors refuse.
    let (Ok(cone), Ok(mask)) = (
        Cone::new(Angle::from_degrees(half_angle_deg).radians()),
        ElevationMask::new(Angle::from_degrees(sensor.min_elevation_deg.unwrap_or(0.0)).radians()),
    ) else {
        return Err("a sensor the footprint model refuses");
    };
    Ok(And(cone, mask))
}

fn kfold(sensor: &Sensor, clock: &Clock<'_>, sats: &[Satellite]) -> Outcome {
    let footprint = match sensor_footprint(sensor) {
        Ok(f) => f,
        Err(reason) => return Outcome::NotYetSupported(reason),
    };
    let mut caps = Vec::with_capacity(sats.len());
    let mut footprints = Vec::with_capacity(sats.len());
    for (i, sat) in sats.iter().enumerate() {
        let at = sat.elements_at(0.0);
        let r = at.to_state().0;
        // The orbit radius from the elements, `p/(1 + e cos ν)`, not the length of `r`: a circular
        // orbit's is its semi-major axis exactly, so the satellites of one shell share one cap.
        let radius =
            at.semi_latus_rectum() / (1.0 + at.eccentricity * libm::cos(at.true_anomaly.radians()));
        let half_angle = footprint.reach(radius, FOOTPRINT_SPHERE);
        if !(radius.is_finite() && half_angle > 0.0 && half_angle < core::f64::consts::PI) {
            return Outcome::Refused(Refusal::Footprint { satellite: i });
        }
        caps.push(SphericalCap {
            centre: r,
            half_angle,
        });
        let fixed = match clock.itrf(sat, 0.0) {
            Ok(p) => p,
            Err(f) => return Outcome::Refused(refused(f, 0.0)),
        };
        footprints.push(Footprint {
            satellite: sat.name.clone(),
            half_angle_rad: Value::exact(half_angle),
            position_itrf_m: [fixed.x, fixed.y, fixed.z].map(Value::exact),
        });
    }
    // Every centre and half-angle was checked above against the domain `kfold_areas` refuses, so
    // this refusal cannot happen; it is kept typed rather than unwrapped.
    let Ok(areas) = kfold_areas(&caps) else {
        return Outcome::Refused(Refusal::Footprint { satellite: 0 });
    };
    let at_least_sr = areas
        .at_least
        .iter()
        .zip(areas.lower.iter().zip(&areas.upper))
        .map(|(&value, (&lower, &upper))| Value {
            value,
            kind: Kind::Enclosure { lower, upper },
        })
        .collect();
    Outcome::Done(Payload::KfoldCoverage(KfoldCoverage {
        sensor: sensor.name.clone(),
        footprints,
        at_least_sr,
    }))
}
