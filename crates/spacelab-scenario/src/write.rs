//! The writer: a [`Scenario`] as its canonical file.
//!
//! Canonical means one text per scenario: the header first, then the sections kind by kind in the
//! order of [`Section::BLOCKS`], each keyword in its table's order, each with the unit the format
//! fixes, and every number in the shortest decimal that reads back to the same `f64`. So
//! `parse_scenario ∘ write_scenario` is the identity on every valid scenario, and
//! `write_scenario ∘ parse_scenario` is the identity on every canonical file (G1,
//! `tests/round_trip.rs`); the digest in a results record is taken of this text.
//!
//! Numbers go through Rust's own `Display` and `LowerExp`, which `core` implements in Rust
//! (Grisu with a Dragon fallback, then shortest round-trip): no platform `printf` is on the path,
//! so the text is the same on every platform.

use core::fmt::Write as _;

use spacelab_ndm::kvn;

use crate::model::{
    CollisionRisk, ContactPlan, DeltaVItem, FORMAT_VERSION, FieldOfView, ForceModel, GroundPoint,
    LifetimeAtmosphere, LifetimeScreening, PowerBudget, Request, Scenario, Section, Sensor,
    ThermalBalance, ThermalCase, VERSION_KEYWORD,
};

/// The shortest decimal that reads back to `x`, without an exponent where the magnitude is between
/// `1e-5` and `1e16`, with one outside. Both forms round-trip exactly; the split only keeps hand
/// written values such as `7000` and `0.001` looking as they were typed.
///
/// ```
/// use spacelab_scenario::format_real;
///
/// assert_eq!(format_real(7000.0), "7000");
/// assert_eq!(format_real(0.001), "0.001");
/// assert_eq!(format_real(2.5e-7), "2.5e-7");
/// ```
#[must_use]
pub fn format_real(x: f64) -> String {
    let magnitude = x.abs();
    if magnitude == 0.0 || (1e-5..1e16).contains(&magnitude) || !x.is_finite() {
        format!("{x}")
    } else {
        format!("{x:e}")
    }
}

struct Out(String);

impl Out {
    fn line(&mut self, keyword: &str, value: &str, unit: Option<&str>) {
        // Writing into a String is infallible; `fmt::Write` returns Result only because the trait
        // must serve sinks that can fail.
        let _ = match unit {
            Some(u) => writeln!(self.0, "{keyword} = {value} [{u}]"),
            None => writeln!(self.0, "{keyword} = {value}"),
        };
    }

    fn real(&mut self, keyword: &str, x: f64, unit: Option<&str>) {
        self.line(keyword, &format_real(x), unit);
    }

    fn triple(&mut self, keyword: &str, [x, y, z]: [f64; 3]) {
        let text = format!("{} {} {}", format_real(x), format_real(y), format_real(z));
        self.line(keyword, &text, None);
    }

    fn comments(&mut self, comments: &[String]) {
        for c in comments {
            if c.is_empty() {
                self.0.push_str("COMMENT\n");
            } else {
                let _ = writeln!(self.0, "COMMENT {c}");
            }
        }
    }

    fn open(&mut self, section: Section) {
        let _ = writeln!(self.0, "\n{}_START", section.keyword());
    }

    fn close(&mut self, section: Section) {
        let _ = writeln!(self.0, "{}_STOP", section.keyword());
    }
}

const KM: Option<&str> = crate::read::KM;
const DEG: Option<&str> = crate::read::DEG;
const S: Option<&str> = crate::read::S;

/// Write `scenario` as its canonical file.
///
/// The writer does not validate: a scenario [`Scenario::validate`] refuses is written as it stands,
/// and the reader then refuses the file at the line of the same keyword.
#[must_use]
pub fn write_scenario(scenario: &Scenario) -> String {
    let mut out = Out(String::new());
    out.line(VERSION_KEYWORD, FORMAT_VERSION, None);
    out.comments(&scenario.comments);
    out.line("NAME", &scenario.name, None);
    let mut epoch = String::new();
    kvn::write_epoch(&mut epoch, scenario.epoch);
    out.line("EPOCH", &epoch, None);
    out.line("TIME_SYSTEM", scenario.time_system.keyword(), None);
    out.real("DURATION", scenario.duration_s, S);
    out.line("FORCE_MODEL", scenario.force_model.keyword(), None);
    out.real("GM", scenario.force_model.gm_km3_s2(), crate::read::GM_UNIT);
    if let ForceModel::J2Secular {
        j2,
        reference_radius_km,
        ..
    } = scenario.force_model
    {
        out.real("J2", j2, None);
        out.real("J2_REFERENCE_RADIUS", reference_radius_km, KM);
    }
    out.line(
        "EARTH_ORIENTATION",
        scenario.earth_orientation.keyword(),
        None,
    );

    for o in &scenario.orbits {
        out.open(Section::Orbit);
        out.comments(&o.comments);
        out.line("NAME", &o.name, None);
        out.real("SEMI_MAJOR_AXIS", o.semi_major_axis_km, KM);
        out.real("ECCENTRICITY", o.eccentricity, None);
        out.real("INCLINATION", o.inclination_deg, DEG);
        out.real("RA_OF_ASC_NODE", o.raan_deg, DEG);
        out.real("ARG_OF_PERICENTER", o.arg_of_pericenter_deg, DEG);
        out.real("TRUE_ANOMALY", o.true_anomaly_deg, DEG);
        out.close(Section::Orbit);
    }
    for w in &scenario.walkers {
        out.open(Section::Walker);
        out.comments(&w.comments);
        out.line("NAME", &w.name, None);
        out.line("PATTERN", w.pattern.keyword(), None);
        out.line("PLANES", &w.planes.to_string(), None);
        out.line("PER_PLANE", &w.per_plane.to_string(), None);
        out.line("PHASING", &w.phasing.to_string(), None);
        out.real("SEMI_MAJOR_AXIS", w.semi_major_axis_km, KM);
        out.real("INCLINATION", w.inclination_deg, DEG);
        out.close(Section::Walker);
    }
    for s in &scenario.sensors {
        sensor(&mut out, s);
    }
    for (section, points) in [
        (Section::Station, &scenario.stations),
        (Section::Target, &scenario.targets),
    ] {
        for p in points {
            ground(&mut out, section, p);
        }
    }
    for z in &scenario.zones {
        out.open(Section::Zone);
        out.comments(&z.comments);
        out.line("NAME", &z.name, None);
        out.line("ACCESS", z.access.keyword(), None);
        out.real("ELEVATION_MASK", z.elevation_mask_deg, DEG);
        for &(lat, lon) in &z.vertices_deg {
            let pair = format!("{} {}", format_real(lat), format_real(lon));
            out.line("VERTEX", &pair, DEG);
        }
        out.close(Section::Zone);
    }
    for d in &scenario.delta_v_items {
        delta_v_item(&mut out, d);
    }
    for o in &scenario.outputs {
        out.open(Section::Output);
        out.comments(&o.comments);
        out.line("TYPE", o.request.keyword(), None);
        request(&mut out, &o.request);
        out.close(Section::Output);
    }
    out.0
}

/// A request's keywords after its `TYPE`.
fn request(out: &mut Out, r: &Request) {
    match r {
        Request::AccessWindows { tolerance_s }
        | Request::ZoneAccess { tolerance_s }
        | Request::Eclipse { tolerance_s } => {
            out.real("TOLERANCE", *tolerance_s, S);
        }
        Request::KfoldCoverage { sensor } => out.line("SENSOR", sensor, None),
        Request::GroundTrack { step_s } | Request::BetaAngle { step_s } => {
            out.real("STEP", *step_s, S);
        }
        Request::PowerBudget(p) => power_budget(out, p),
        Request::ThermalBalance(t) => thermal_balance(out, t),
        Request::DeltaVBudget {
            capacity_m_s: Some(c),
        } => out.real("CAPACITY", *c, crate::read::M_PER_S),
        Request::OpticalDesign(d) => design(out, "OPTICAL_DESIGN", &d.parameters()),
        Request::SarDesign(d) => design(out, "SAR_DESIGN", &d.parameters()),
        Request::CollisionRisk(c) => collision_risk(out, c),
        Request::ContactPlan(c) => contact_plan(out, c),
        Request::Lifetime(l) => lifetime(out, l),
        Request::LongRunCoverage(l) => {
            if let Some(sensor) = &l.sensor {
                out.line("SENSOR", sensor, None);
            }
            if let Some(r) = l.repeat {
                out.line("REPEAT", &format!("{} {}", r.revolutions, r.days), None);
            }
        }
        _ => {}
    }
}

fn power_budget(out: &mut Out, p: &PowerBudget) {
    use crate::read::{K, M2, PER_K, W, WH};
    out.line("SHADOW", p.shadow.keyword(), None);
    out.line("ATTITUDE", p.attitude.keyword(), None);
    if let Some(normal) = p.attitude.normal() {
        out.triple("PANEL_NORMAL", normal);
    }
    out.real("ARRAY_AREA", p.array_area_m2, M2);
    out.real("EFFICIENCY", p.efficiency, None);
    out.real("LOSS_PER_YEAR", p.loss_per_year, None);
    out.real("YEARS", p.years, None);
    out.real(
        "TEMPERATURE_COEFFICIENT",
        p.temperature_coefficient_per_k,
        PER_K,
    );
    out.real("TEMPERATURE_OFFSET", p.temperature_offset_k, K);
    out.real("LOAD", p.load_w, W);
    out.real("CAPACITY", p.capacity_wh, WH);
    out.real("CHARGE_EFFICIENCY", p.charge_efficiency, None);
    out.real("DISCHARGE_EFFICIENCY", p.discharge_efficiency, None);
    out.real("STEP", p.step_s, S);
}

fn thermal_balance(out: &mut Out, t: &ThermalBalance) {
    use crate::read::{J_PER_K, M2, W, W_PER_M2};
    let case = |out: &mut Out, prefix: &str, c: &ThermalCase| {
        out.real(&format!("{prefix}_ALBEDO"), c.albedo, None);
        out.real(
            &format!("{prefix}_EARTH_INFRARED"),
            c.earth_infrared_w_m2,
            W_PER_M2,
        );
        out.real(&format!("{prefix}_BETA"), c.beta_deg, DEG);
        out.real(&format!("{prefix}_SUN_DISTANCE"), c.sun_distance_km, KM);
    };
    out.triple("RADIATOR_NORMAL", t.radiator_normal);
    out.line("FACES", t.faces.keyword(), None);
    out.real("EMITTANCE", t.emittance, None);
    out.real("ABSORPTANCE", t.absorptance, None);
    out.real("DRAWN_OFF", t.drawn_off, None);
    out.real("RADIATOR_AREA", t.radiator_area_m2, M2);
    out.real("HEAT_CAPACITY", t.heat_capacity_j_k, J_PER_K);
    out.real("INTERNAL_HEAT", t.internal_heat_w, W);
    out.line("SHADOW", t.shadow.keyword(), None);
    case(out, "HOT", &t.hot);
    case(out, "COLD", &t.cold);
}

/// A design request's numbers, each with the unit its `TYPE`'s table gives it.
fn design(out: &mut Out, kind: &str, parameters: &[(&'static str, f64)]) {
    for &(keyword, x) in parameters {
        out.real(keyword, x, crate::read::request_unit(kind, keyword));
    }
}

fn collision_risk(out: &mut Out, c: &CollisionRisk) {
    use crate::read::{M, M2, PER_M2_S};
    out.real("FLUX_SEGMENT_DURATION", c.segment_duration_s, S);
    for &flux in &c.fluxes_per_m2_s {
        out.real("FLUX", flux, PER_M2_S);
    }
    out.real("CROSS_SECTION", c.cross_section_m2, M2);
    out.real("PROBABILITY_LIMIT", c.probability_limit, None);
    out.real("SHELL_HALF_WIDTH", c.shell_half_width_km, KM);
    out.real("HARD_BODY_RADIUS", c.hard_body_radius_m, M);
    out.real("POSITION_SIGMA", c.position_sigma_m, M);
    out.real("PC_THRESHOLD", c.pc_threshold, None);
}

fn contact_plan(out: &mut Out, c: &ContactPlan) {
    use crate::read::{DB, DB_PER_K, DBW, HZ};
    out.real("TOLERANCE", c.tolerance_s, S);
    out.real("EIRP", c.eirp_dbw, DBW);
    out.real("G_OVER_T", c.g_over_t_db_k, DB_PER_K);
    out.real("FREQUENCY", c.frequency_hz, HZ);
    out.real("ZENITH_ATMOSPHERIC_LOSS", c.zenith_loss_db, DB);
    for r in &c.rates {
        let pair = format!(
            "{} {}",
            format_real(r.rate_bps),
            format_real(r.required_cn0_dbhz)
        );
        out.line("RATE", &pair, None);
    }
}

fn lifetime(out: &mut Out, l: &LifetimeScreening) {
    use crate::read::{KG_PER_M3, M2_PER_KG};
    out.real("MEAN_SEMI_MAJOR_AXIS", l.mean_semi_major_axis_km, KM);
    out.real("MEAN_ECCENTRICITY", l.mean_eccentricity, None);
    out.real("MEAN_INCLINATION", l.mean_inclination_deg, DEG);
    out.real("MEAN_RA_OF_ASC_NODE", l.mean_raan_deg, DEG);
    out.real("MEAN_ARG_OF_PERICENTER", l.mean_arg_of_pericenter_deg, DEG);
    out.real("MEAN_ANOMALY", l.mean_anomaly_deg, DEG);
    out.real("DRAG_COEFFICIENT", l.drag_coefficient, None);
    out.real("AREA_TO_MASS", l.area_to_mass_m2_kg, M2_PER_KG);
    out.line("ATMOSPHERE", l.atmosphere.keyword(), None);
    if let LifetimeAtmosphere::ExponentialCycle {
        reference_density_kg_m3,
        reference_altitude_km,
        scale_height_km,
        cycle_amplitude,
    } = l.atmosphere
    {
        out.real("REFERENCE_DENSITY", reference_density_kg_m3, KG_PER_M3);
        out.real("REFERENCE_ALTITUDE", reference_altitude_km, KM);
        out.real("SCALE_HEIGHT", scale_height_km, KM);
        out.real("CYCLE_AMPLITUDE", cycle_amplitude, None);
    }
    if let Some(forecast) = l.forecast {
        out.line("FORECAST", forecast.keyword(), None);
    }
    let mut start = String::new();
    kvn::write_epoch(&mut start, l.first_start);
    out.line("FIRST_START", &start, None);
    out.line("STARTS", &l.starts.to_string(), None);
    out.real("CYCLE", l.cycle_s, S);
    out.real("HORIZON", l.horizon_s, S);
    out.real("CHUNK", l.chunk_s, S);
    out.real("TOLERANCE", l.tolerance_s, S);
    out.real("CONFORMAL_RADIUS", l.conformal_radius, None);
    out.line("CONFORMAL_SOURCE", &l.conformal_source, None);
    for rule in &l.rules {
        out.line("RULE", rule.keyword(), None);
    }
}

fn delta_v_item(out: &mut Out, d: &DeltaVItem) {
    out.open(Section::DeltaV);
    out.comments(&d.comments);
    out.line("NAME", &d.name, None);
    out.line("ITEM", d.kind.keyword(), None);
    for (keyword, x) in d.kind.parameters() {
        out.real(keyword, x, crate::read::delta_v_unit(keyword));
    }
    out.real("MARGIN", d.margin, None);
    out.close(Section::DeltaV);
}

fn sensor(out: &mut Out, s: &Sensor) {
    out.open(Section::Sensor);
    out.comments(&s.comments);
    out.line("NAME", &s.name, None);
    out.line("FOV", s.fov.keyword(), None);
    match s.fov {
        FieldOfView::Cone { half_angle_deg } => out.real("HALF_ANGLE", half_angle_deg, DEG),
        FieldOfView::Rectangle {
            cross_track_half_angle_deg,
            along_track_half_angle_deg,
        } => {
            out.real("CROSS_TRACK_HALF_ANGLE", cross_track_half_angle_deg, DEG);
            out.real("ALONG_TRACK_HALF_ANGLE", along_track_half_angle_deg, DEG);
        }
    }
    if let Some(e) = s.min_elevation_deg {
        out.real("MIN_ELEVATION", e, DEG);
    }
    out.close(Section::Sensor);
}

fn ground(out: &mut Out, section: Section, p: &GroundPoint) {
    out.open(section);
    out.comments(&p.comments);
    out.line("NAME", &p.name, None);
    out.real("LATITUDE", p.latitude_deg, DEG);
    out.real("LONGITUDE", p.longitude_deg, DEG);
    out.real("HEIGHT", p.height_km, KM);
    out.real("ELEVATION_MASK", p.elevation_mask_deg, DEG);
    out.close(section);
}
