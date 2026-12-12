//! The report of a study (plan 18 Ф31.Q): one document, written as a self-contained HTML file
//! ([`to_html`]) and as a LaTeX file ([`to_tex`]) that `pdflatex` or `lualatex` turns into a PDF.
//!
//! **Where it is rendered.** Here, in Rust, and exposed through the Python bridge: plan 18 D-44 had
//! the report rendered in Python on the wheel. The `spacedatalab` wheel is one compiled module
//! (plan 18 F138), so a Python renderer would need a mixed maturin layout, a Python package around
//! the extension, which changes how the wheel is imported. Rendering in Rust keeps the wheel's shape
//! and gives the report what the results text has: the same bytes for the same study on every run,
//! every number through [`crate::format_real`] and none through a platform's formatting or `libm`.
//! The cost: no template engine and no plotting package, so the markup and the two figures are
//! written by hand, and a change of layout is a change of this crate.
//!
//! **What it shows.** The whole [`Record`](crate::Record): the scenario's SHA-256, the library, its
//! version, revision and tree, the epoch on UTC, the leap-second table, the Earth orientation source
//! and every data file the run read, and the integrator. The scenario's ground points and zones.
//! Then every output in the scenario's order, under the id the exports give it (`output/<k>`): its
//! status — done, refused with the refusal, or not yet supported with the reason, never dropped —
//! its evidence class, each gate and each `docs/limitations.md` row as a link, its assumptions as
//! the run states them, and its numbers. k-fold coverage adds the area that keeps k-fold coverage
//! after the loss of any one satellite: a point keeps it exactly when at least `k + 1` footprints
//! cover it, so that area is the area covered at least `k + 1` times, the same number with the same
//! kind (`tests/report.rs` checks the identity on every coverage pattern of up to ten satellites).
//!
//! **Numbers.** The document model has one place a number can stand, [`Inline::Number`], and it
//! holds a [`Value`], so a number cannot be written without its [`Kind`]: `EXACT`, `ENCLOSURE`
//! with its bounds, `SAMPLED` with its error, `ESTIMATE` with its tolerance, beside the value. A number that is not finite is
//! refused ([`ExportError::NotFinite`]). Text the report quotes from the study (an assumption, a
//! reason) is quoted as the run wrote it, as the results text writes it. `tests/report.rs` reads
//! every number of both files and fails on one without a kind (rule 16, planted).
//!
//! **Links.** A gate or a limitation is a repository-relative link, `derivations/step_bound.mac` or
//! `docs/limitations.md#lim-refraction`: it resolves when the report sits at the root of a checkout
//! at the recorded revision.
//!
//! **Figures** (`figure.rs`). A ground-track map and a window timeline, inline SVG in the HTML and
//! TikZ in the LaTeX, drawn from the study through the exports' geometry, so they regenerate with
//! the study. A figure is a drawing: its coordinates are rounded to two decimals of the drawing unit
//! and carry no kind (`docs/limitations.md#lim-report-drawing`, linked from the map's caption).
//!
//! **The files.** The HTML loads nothing: no external style sheet, script, font or image. The LaTeX
//! uses `fontenc` (T1), `lmodern`, `geometry`, `xcolor`, `tikz`, `longtable` and `hyperref`, all in
//! a plain TeX Live, no `svg` package and no image file, and it switches off what makes a PDF differ
//! run to run: under `SOURCE_DATE_EPOCH` two compilations are byte-identical (`just report-pdf`).
//! Text from the scenario is escaped for each (`escape.rs`), a trust boundary.

// HTML, LaTeX, TikZ, pdfTeX and LuaTeX are format and program names in prose, not identifiers.
#![allow(clippy::doc_markdown)]

mod escape;
mod figure;
mod html;
mod tex;

use crate::export::geometry::{self, LonLat, Polygon};
use crate::export::{ExportError, FOOTPRINT_VERTICES, origin, output_id, zone_boundary};
use crate::model::{
    CollisionRisk, ContactPlan, GroundPoint, LifetimeAtmosphere, LifetimeScreening,
    LongRunCoverage, Request, Scenario,
};
use crate::results::{
    AnalogCycle, BetaTrack, CollisionRiskResult, ContactPair, DeltaVBudgetResult, DeltaVDetail,
    Evidence, Integrator, KfoldCoverage, Kind, LifetimeForecastResult, LifetimeResult,
    LifetimeWindow, LongRunPair, OpticalDesignResult, Payload, Refusal, Revision, RevolutionPower,
    SarDesignResult, SarTiming, SatelliteEclipse, SatellitePower, SatelliteThermal, Status, Study,
    ThermalCaseResult, Value, WindowValue,
};
use figure::{Figure, Layer, Map, Row};
use spacelab_core::Vec3;
use spacelab_ndm::kvn;

/// The row of `docs/limitations.md` that bounds the report's figures.
const REPORT_LIMITATION: &str = "docs/limitations.md#lim-report-drawing";

/// One piece of text in the report.
#[derive(Debug, Clone)]
pub(crate) enum Inline {
    /// The report's own words: literals of this module.
    Prose(&'static str),
    /// Text from the scenario or the study: a name or the title. Untrusted, escaped.
    Name(String),
    /// A sentence the study states, an assumption or a reason, quoted as the run wrote it.
    Quote(&'static str),
    /// An identifier: a keyword, a digest, a date, a label, an id.
    Code(String),
    /// A path in the repository, linked: a gate, or a row of `docs/limitations.md`.
    Link(&'static str),
    /// A number with its kind, and its unit.
    Number(Value, Option<&'static str>),
    /// A line break inside a cell or a paragraph.
    Break,
}

/// One block of the report.
#[derive(Debug, Clone)]
pub(crate) enum Block {
    /// A heading, levels 2 and 3, with an anchor.
    Heading {
        level: u8,
        id: Option<String>,
        text: Vec<Inline>,
    },
    Para(Vec<Inline>),
    /// Label and content, one row each.
    Fields(Vec<(&'static str, Vec<Inline>)>),
    Table {
        head: Vec<&'static str>,
        rows: Vec<Vec<Vec<Inline>>>,
    },
    Figure {
        figure: Figure,
        caption: Vec<Inline>,
    },
}

/// The report: a title from the scenario, and its blocks.
#[derive(Debug, Clone)]
pub(crate) struct Document {
    pub(crate) title: String,
    pub(crate) blocks: Vec<Block>,
}

use Inline::{Break, Code, Name, Prose, Quote};

fn finite(v: f64) -> Result<(), ExportError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(ExportError::NotFinite)
    }
}

/// A number of the report, refused unless it and its kind's parameters are finite.
fn num(v: Value, unit: Option<&'static str>) -> Result<Inline, ExportError> {
    finite(v.value)?;
    match v.kind {
        Kind::Exact => {}
        Kind::Enclosure { lower, upper } => {
            finite(lower)?;
            finite(upper)?;
        }
        Kind::Sampled { error } => finite(error)?,
        Kind::Estimate { tolerance } => finite(tolerance)?,
    }
    Ok(Inline::Number(v, unit))
}

/// An input of the scenario, or a count or an index of the study: exact.
fn exact(x: f64, unit: Option<&'static str>) -> Result<Inline, ExportError> {
    num(crate::export::exact(x), unit)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "a count or an index is far below 2^53"
)]
fn count(n: usize) -> Result<Inline, ExportError> {
    exact(n as f64, None)
}

fn date((y, m, d): (i32, u8, u8)) -> Inline {
    Code(format!("{y:04}-{m:02}-{d:02}"))
}

fn heading(level: u8, id: Option<String>, text: Vec<Inline>) -> Block {
    Block::Heading { level, id, text }
}

/// `items` joined by line breaks.
fn lines(items: impl IntoIterator<Item = Inline>) -> Vec<Inline> {
    let mut out = Vec::new();
    for (i, item) in items.into_iter().enumerate() {
        if i > 0 {
            out.push(Break);
        }
        out.push(item);
    }
    if out.is_empty() {
        out.push(Prose("none"));
    }
    out
}

/// The report of `study`, the run of `scenario`, as its document.
fn document(scenario: &Scenario, study: &Study) -> Result<Document, ExportError> {
    origin(scenario, study)?;
    let mut b = vec![Block::Para(vec![
        Prose("A feasibility study run by "),
        Code(study.record.library.into()),
        Prose(" "),
        Code(study.record.library_version.into()),
        Prose(". Every number carries its kind: "),
        Code("EXACT".into()),
        Prose(" is a closed form or a finite exact procedure evaluated in binary64, "),
        Code("ENCLOSURE".into()),
        Prose(" an interval that holds the value, "),
        Code("SAMPLED".into()),
        Prose(" a root a scan located within the stated error, "),
        Code("ESTIMATE".into()),
        Prose(
            " a computed value with no error bound at its inputs, beside the tolerance its gates meet, which is not a bound. Times are seconds past the epoch on the naive UTC coordinate. Links are repository-relative: they resolve from the root of a checkout at the recorded revision.",
        ),
    ])];
    record(&mut b, study);
    inputs(&mut b, scenario)?;
    figures(&mut b, scenario, study)?;
    for (k, o) in study.outputs.iter().enumerate() {
        output(&mut b, k, &o.request, &o.status)?;
    }
    Ok(Document {
        title: scenario.name.clone(),
        blocks: b,
    })
}

fn record(b: &mut Vec<Block>, study: &Study) {
    let r = &study.record;
    b.push(heading(2, Some("record".into()), vec![Prose("Record")]));
    let (revision, tree) = match r.library_revision {
        Revision::Git { sha1, modified } => (sha1, if modified { "MODIFIED" } else { "CLEAN" }),
        Revision::Unknown => ("UNKNOWN", "UNKNOWN"),
    };
    let mut epoch = String::new();
    kvn::write_epoch(&mut epoch, r.epoch_utc);
    let integrator = match r.integrator {
        Integrator::None { reason } => vec![Code("NONE".into()), Prose(": "), Quote(reason)],
    };
    b.push(Block::Fields(vec![
        (
            "Scenario SHA-256",
            vec![Code(crate::digest::hex(&r.scenario_sha256))],
        ),
        (
            "Library",
            vec![
                Code(r.library.into()),
                Prose(" "),
                Code(r.library_version.into()),
            ],
        ),
        ("Library revision", vec![Code(revision.into())]),
        ("Library tree", vec![Code(tree.into())]),
        ("Epoch, UTC", vec![Code(epoch)]),
        (
            "Leap-second table",
            vec![
                Prose("updated "),
                date(r.leap_seconds.0),
                Prose(", expires "),
                date(r.leap_seconds.1),
            ],
        ),
        (
            "Earth orientation",
            vec![Code(r.earth_orientation.keyword().into())],
        ),
        ("Integrator", integrator),
    ]));
    if r.inputs.is_empty() {
        b.push(Block::Para(vec![Prose("The run read no data file.")]));
    }
    for i in &r.inputs {
        b.push(heading(
            3,
            None,
            vec![Prose("Data file "), Code(i.role.into())],
        ));
        b.push(Block::Fields(vec![
            ("Format", vec![Code(i.format.into())]),
            ("SHA-256", vec![Code(crate::digest::hex(&i.sha256))]),
            ("First day", vec![date(i.first_day)]),
            ("Last day", vec![date(i.last_day)]),
            (
                "Last observed day",
                vec![
                    i.last_observed_day
                        .map_or_else(|| Code("NONE".into()), date),
                ],
            ),
        ]));
    }
}

fn ground_rows(points: &[GroundPoint]) -> Result<Vec<Vec<Vec<Inline>>>, ExportError> {
    points
        .iter()
        .map(|p| {
            Ok(vec![
                vec![Name(p.name.clone())],
                vec![exact(p.latitude_deg, Some("deg"))?],
                vec![exact(p.longitude_deg, Some("deg"))?],
                vec![exact(p.height_km, Some("km"))?],
                vec![exact(p.elevation_mask_deg, Some("deg"))?],
            ])
        })
        .collect()
}

fn inputs(b: &mut Vec<Block>, s: &Scenario) -> Result<(), ExportError> {
    b.push(heading(2, Some("scenario".into()), vec![Prose("Scenario")]));
    let mut epoch = String::new();
    kvn::write_epoch(&mut epoch, s.epoch);
    b.push(Block::Fields(vec![
        ("Name", vec![Name(s.name.clone())]),
        (
            "Epoch",
            vec![
                Code(epoch),
                Prose(" "),
                Code(s.time_system.keyword().into()),
            ],
        ),
        ("Duration", vec![exact(s.duration_s, Some("s"))?]),
        ("Force model", vec![Code(s.force_model.keyword().into())]),
        (
            "Satellites",
            lines(s.satellite_names().into_iter().map(Name)),
        ),
    ]));
    let head = vec!["Name", "Latitude", "Longitude", "Height", "Elevation mask"];
    for (title, points) in [("Stations", &s.stations), ("Targets", &s.targets)] {
        if !points.is_empty() {
            b.push(heading(3, None, vec![Prose(title)]));
            b.push(Block::Table {
                head: head.clone(),
                rows: ground_rows(points)?,
            });
        }
    }
    if !s.zones.is_empty() {
        b.push(heading(3, None, vec![Prose("Zones")]));
        let rows = s
            .zones
            .iter()
            .map(|z| {
                Ok(vec![
                    vec![Name(z.name.clone())],
                    vec![Code(z.access.keyword().into())],
                    vec![exact(z.elevation_mask_deg, Some("deg"))?],
                    vec![count(z.vertices_deg.len())?],
                ])
            })
            .collect::<Result<_, ExportError>>()?;
        b.push(Block::Table {
            head: vec!["Name", "Access", "Elevation mask", "Vertices"],
            rows,
        });
    }
    if !s.delta_v_items.is_empty() {
        b.push(heading(3, None, vec![Prose("Delta-v items")]));
        let rows = s
            .delta_v_items
            .iter()
            .map(|d| {
                let mut parameters = Vec::new();
                for (i, (keyword, x)) in d.kind.parameters().into_iter().enumerate() {
                    if i > 0 {
                        parameters.push(Break);
                    }
                    parameters.extend([
                        Code(keyword.into()),
                        Prose(" "),
                        exact(x, crate::read::delta_v_unit(keyword))?,
                    ]);
                }
                Ok(vec![
                    vec![Name(d.name.clone())],
                    vec![Code(d.kind.keyword().into())],
                    parameters,
                    vec![exact(d.margin, None)?],
                ])
            })
            .collect::<Result<_, ExportError>>()?;
        b.push(Block::Table {
            head: vec!["Name", "Item", "Parameters", "Margin"],
            rows,
        });
    }
    Ok(())
}

// ── Figures ─────────────────────────────────────────────────────────────────────────────────────

fn footprint_regions(c: &KfoldCoverage, map: &mut Map) -> Result<(), ExportError> {
    for (i, f) in c.footprints.iter().enumerate() {
        let refused = ExportError::Footprint { index: i };
        let [x, y, z] = f.position_itrf_m.map(|v| v.value);
        let boundary = geometry::cap_boundary(
            Vec3::new(x, y, z),
            f.half_angle_rad.value,
            FOOTPRINT_VERTICES,
        )
        .ok_or(refused)?;
        let drawn: Vec<Polygon> = geometry::region(&boundary).map_err(|_| refused)?;
        map.regions
            .push((Layer::Footprint, f.satellite.clone(), drawn));
    }
    Ok(())
}

fn fractions(windows: &[WindowValue], duration: f64) -> Vec<(f64, f64)> {
    windows
        .iter()
        .map(|w| (w.rise_s.value / duration, w.set_s.value / duration))
        .collect()
}

fn figures(b: &mut Vec<Block>, s: &Scenario, study: &Study) -> Result<(), ExportError> {
    let mut map = Map::default();
    for (k, z) in s.zones.iter().enumerate() {
        let refused = ExportError::Zone { zone: k };
        let boundary = zone_boundary(z).ok_or(refused)?;
        let drawn = geometry::region(&boundary).map_err(|_| refused)?;
        map.regions.push((Layer::Zone, z.name.clone(), drawn));
    }
    let mut rows = Vec::new();
    for o in &study.outputs {
        let Status::Done { payload, .. } = &o.status else {
            continue;
        };
        match payload {
            Payload::KfoldCoverage(c) => footprint_regions(c, &mut map)?,
            Payload::GroundTrack(tracks) => {
                for t in tracks {
                    let points: Vec<LonLat> = t
                        .samples
                        .iter()
                        .map(|x| {
                            [
                                x.longitude_rad.value.to_degrees(),
                                x.latitude_rad.value.to_degrees(),
                            ]
                        })
                        .collect();
                    map.tracks
                        .push((t.satellite.clone(), geometry::polyline(&points)));
                }
            }
            Payload::AccessWindows(pairs) => rows.extend(pairs.iter().map(|p| Row {
                layer: Layer::Access,
                satellite: p.satellite.clone(),
                ground: p.ground.clone(),
                windows: fractions(&p.windows, s.duration_s),
            })),
            Payload::ZoneAccess(pairs) => rows.extend(pairs.iter().map(|p| Row {
                layer: Layer::Zone,
                satellite: p.satellite.clone(),
                ground: p.zone.clone(),
                windows: fractions(&p.windows, s.duration_s),
            })),
            _ => {}
        }
    }
    for (layer, points) in [(Layer::Station, &s.stations), (Layer::Target, &s.targets)] {
        for p in points {
            map.points
                .push((layer, p.name.clone(), [p.longitude_deg, p.latitude_deg]));
        }
    }
    b.push(heading(2, Some("figures".into()), vec![Prose("Figures")]));
    b.push(Block::Figure {
        figure: Figure::Map(map),
        caption: vec![
            Prose("Zones, footprints at the epoch, ground tracks, stations and targets on an equirectangular map of geodetic longitude, east to the right, and latitude; graticule every "),
            exact(figure::GRATICULE_DEG, Some("deg"))?,
            Prose(". A drawing, not a result: its coordinates are rounded for drawing and carry no kind, and its lines are straight between their points. The numbers are in the outputs below; the drawing's limits are "),
            Inline::Link(REPORT_LIMITATION),
            Prose("."),
        ],
    });
    if rows.is_empty() {
        b.push(Block::Para(vec![Prose(
            "No access or zone windows were computed, so there is no timeline.",
        )]));
    } else {
        b.push(Block::Figure {
            figure: Figure::Timeline(rows),
            caption: vec![
                Prose("Access windows to stations and targets, and zone windows, from the start of the study to its end at "),
                exact(s.duration_s, Some("s"))?,
                Prose(", one row per satellite and ground point or zone. A drawing, not a result: the window edges are in the outputs below."),
            ],
        });
    }
    Ok(())
}

// ── Outputs ─────────────────────────────────────────────────────────────────────────────────────

fn evidence(e: &Evidence) -> Vec<(&'static str, Vec<Inline>)> {
    vec![
        ("Evidence class", vec![Code(e.class.keyword().into())]),
        ("Gates", lines(e.gates.iter().map(|g| Inline::Link(g)))),
        ("Assumptions", lines(e.assumptions.iter().map(|a| Quote(a)))),
        (
            "Limitations",
            lines(e.limitations.iter().map(|l| Inline::Link(l))),
        ),
    ]
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per request type, each listing its keywords in the table's order"
)]
fn request_fields(r: &Request) -> Result<Vec<(&'static str, Vec<Inline>)>, ExportError> {
    Ok(match r {
        Request::AccessWindows { tolerance_s }
        | Request::ZoneAccess { tolerance_s }
        | Request::Eclipse { tolerance_s } => {
            vec![("Edge tolerance", vec![exact(*tolerance_s, Some("s"))?])]
        }
        Request::GroundTrack { step_s } | Request::BetaAngle { step_s } => {
            vec![("Step", vec![exact(*step_s, Some("s"))?])]
        }
        Request::KfoldCoverage { sensor } => vec![("Sensor", vec![Name(sensor.clone())])],
        Request::DeltaVBudget {
            capacity_m_s: Some(c),
        } => vec![("Capacity", vec![exact(*c, Some("m/s"))?])],
        Request::OpticalDesign(d) => design_fields("OPTICAL_DESIGN", &d.parameters())?,
        Request::SarDesign(d) => design_fields("SAR_DESIGN", &d.parameters())?,
        Request::CollisionRisk(c) => collision_fields(c)?,
        Request::ContactPlan(c) => contact_fields(c)?,
        Request::Lifetime(l) => lifetime_fields(l)?,
        Request::LongRunCoverage(l) => long_run_fields(l)?,
        Request::PowerBudget(p) => {
            let mut f = vec![
                ("Shadow", vec![Code(p.shadow.keyword().into())]),
                ("Attitude", vec![Code(p.attitude.keyword().into())]),
            ];
            if let Some(normal) = p.attitude.normal() {
                f.push(("Panel normal", vector(normal)?));
            }
            f.extend([
                ("Array area", vec![exact(p.array_area_m2, Some("m**2"))?]),
                ("Efficiency", vec![exact(p.efficiency, None)?]),
                ("Loss per year", vec![exact(p.loss_per_year, None)?]),
                ("Years", vec![exact(p.years, None)?]),
                (
                    "Temperature coefficient",
                    vec![exact(p.temperature_coefficient_per_k, Some("1/K"))?],
                ),
                (
                    "Temperature offset",
                    vec![exact(p.temperature_offset_k, Some("K"))?],
                ),
                ("Load", vec![exact(p.load_w, Some("W"))?]),
                ("Capacity", vec![exact(p.capacity_wh, Some("W*h"))?]),
                ("Charge efficiency", vec![exact(p.charge_efficiency, None)?]),
                (
                    "Discharge efficiency",
                    vec![exact(p.discharge_efficiency, None)?],
                ),
                ("Step", vec![exact(p.step_s, Some("s"))?]),
            ]);
            f
        }
        Request::ThermalBalance(t) => {
            let mut f = vec![
                ("Radiator normal", vector(t.radiator_normal)?),
                ("Faces", vec![Code(t.faces.keyword().into())]),
                ("Emittance", vec![exact(t.emittance, None)?]),
                ("Absorptance", vec![exact(t.absorptance, None)?]),
                ("Drawn off", vec![exact(t.drawn_off, None)?]),
                (
                    "Radiator area",
                    vec![exact(t.radiator_area_m2, Some("m**2"))?],
                ),
                (
                    "Heat capacity",
                    vec![exact(t.heat_capacity_j_k, Some("J/K"))?],
                ),
                ("Internal heat", vec![exact(t.internal_heat_w, Some("W"))?]),
                ("Shadow", vec![Code(t.shadow.keyword().into())]),
            ];
            for ([albedo, infrared, beta, distance], c) in [
                (
                    [
                        "Hot albedo",
                        "Hot Earth infrared",
                        "Hot beta angle",
                        "Hot Sun's distance",
                    ],
                    &t.hot,
                ),
                (
                    [
                        "Cold albedo",
                        "Cold Earth infrared",
                        "Cold beta angle",
                        "Cold Sun's distance",
                    ],
                    &t.cold,
                ),
            ] {
                f.extend([
                    (albedo, vec![exact(c.albedo, None)?]),
                    (
                        infrared,
                        vec![exact(c.earth_infrared_w_m2, Some("W/m**2"))?],
                    ),
                    (beta, vec![exact(c.beta_deg, Some("deg"))?]),
                    (distance, vec![exact(c.sun_distance_km, Some("km"))?]),
                ]);
            }
            f
        }
        _ => Vec::new(),
    })
}

/// A long-run request's sensor and repeat cycle, each only when given.
fn long_run_fields(l: &LongRunCoverage) -> Result<Vec<(&'static str, Vec<Inline>)>, ExportError> {
    let mut f = Vec::new();
    if let Some(sensor) = &l.sensor {
        f.push(("Sensor", vec![Name(sensor.clone())]));
    }
    if let Some(r) = l.repeat {
        f.push((
            "Repeat cycle",
            vec![
                exact(f64::from(r.revolutions), Some("rev"))?,
                Prose(" in "),
                exact(f64::from(r.days), Some("d"))?,
            ],
        ));
    }
    Ok(f)
}

/// A collision request's numbers, each flux on its own line.
fn collision_fields(c: &CollisionRisk) -> Result<Vec<(&'static str, Vec<Inline>)>, ExportError> {
    Ok(vec![
        (
            "Flux segment duration",
            vec![exact(c.segment_duration_s, Some("s"))?],
        ),
        (
            "Fluxes",
            c.fluxes_per_m2_s
                .iter()
                .map(|&f| exact(f, Some("1/(m**2*s)")))
                .collect::<Result<Vec<_>, _>>()
                .map(lines)?,
        ),
        (
            "Cross-section",
            vec![exact(c.cross_section_m2, Some("m**2"))?],
        ),
        ("Probability limit", vec![exact(c.probability_limit, None)?]),
        (
            "Shell half-width",
            vec![exact(c.shell_half_width_km, Some("km"))?],
        ),
        (
            "Hard-body radius",
            vec![exact(c.hard_body_radius_m, Some("m"))?],
        ),
        (
            "Position standard deviation",
            vec![exact(c.position_sigma_m, Some("m"))?],
        ),
        ("Manoeuvre threshold", vec![exact(c.pc_threshold, None)?]),
    ])
}

/// A contact plan's parameters: the scans' tolerance, the link, and the rate table, one step a
/// line, its rate and the `C/N₀` it needs.
fn contact_fields(c: &ContactPlan) -> Result<Vec<(&'static str, Vec<Inline>)>, ExportError> {
    Ok(vec![
        ("Edge tolerance", vec![exact(c.tolerance_s, Some("s"))?]),
        ("EIRP", vec![exact(c.eirp_dbw, Some("dBW"))?]),
        ("G/T", vec![exact(c.g_over_t_db_k, Some("dB/K"))?]),
        ("Frequency", vec![exact(c.frequency_hz, Some("Hz"))?]),
        (
            "Atmospheric loss at zenith",
            vec![exact(c.zenith_loss_db, Some("dB"))?],
        ),
        (
            "Rate steps",
            c.rates
                .iter()
                .map(|r| {
                    Ok([
                        exact(r.rate_bps, Some("bit/s"))?,
                        Prose(" at "),
                        exact(r.required_cn0_dbhz, Some("dBHz"))?,
                    ])
                })
                .collect::<Result<Vec<_>, ExportError>>()
                .map(|steps| {
                    let mut out = Vec::new();
                    for (k, step) in steps.into_iter().enumerate() {
                        if k > 0 {
                            out.push(Break);
                        }
                        out.extend(step);
                    }
                    out
                })?,
        ),
    ])
}

/// A lifetime request's parameters: the object, the atmosphere, the sweep and the rules.
fn lifetime_fields(l: &LifetimeScreening) -> Result<Vec<(&'static str, Vec<Inline>)>, ExportError> {
    let mut f = vec![
        (
            "Mean semi-major axis",
            vec![exact(l.mean_semi_major_axis_km, Some("km"))?],
        ),
        ("Mean eccentricity", vec![exact(l.mean_eccentricity, None)?]),
        (
            "Mean inclination",
            vec![exact(l.mean_inclination_deg, Some("deg"))?],
        ),
        (
            "Mean right ascension of the node",
            vec![exact(l.mean_raan_deg, Some("deg"))?],
        ),
        (
            "Mean argument of pericentre",
            vec![exact(l.mean_arg_of_pericenter_deg, Some("deg"))?],
        ),
        (
            "Mean anomaly",
            vec![exact(l.mean_anomaly_deg, Some("deg"))?],
        ),
        ("Drag coefficient", vec![exact(l.drag_coefficient, None)?]),
        (
            "Area-to-mass ratio",
            vec![exact(l.area_to_mass_m2_kg, Some("m**2/kg"))?],
        ),
        ("Atmosphere", vec![Code(l.atmosphere.keyword().into())]),
    ];
    if let LifetimeAtmosphere::ExponentialCycle {
        reference_density_kg_m3,
        reference_altitude_km,
        scale_height_km,
        cycle_amplitude,
    } = l.atmosphere
    {
        f.extend([
            (
                "Reference density",
                vec![exact(reference_density_kg_m3, Some("kg/m**3"))?],
            ),
            (
                "Reference altitude",
                vec![exact(reference_altitude_km, Some("km"))?],
            ),
            ("Scale height", vec![exact(scale_height_km, Some("km"))?]),
            ("Cycle amplitude", vec![exact(cycle_amplitude, None)?]),
        ]);
    }
    if let Some(forecast) = l.forecast {
        f.push(("Forecast", vec![Code(forecast.keyword().into())]));
    }
    let mut start = String::new();
    kvn::write_epoch(&mut start, l.first_start);
    f.extend([
        ("First start (UTC)", vec![Code(start)]),
        ("Starts", vec![exact(f64::from(l.starts), None)?]),
        ("Cycle", vec![exact(l.cycle_s, Some("s"))?]),
        ("Horizon", vec![exact(l.horizon_s, Some("s"))?]),
        ("Chunk", vec![exact(l.chunk_s, Some("s"))?]),
        ("Re-entry tolerance", vec![exact(l.tolerance_s, Some("s"))?]),
        ("Conformal radius", vec![exact(l.conformal_radius, None)?]),
        ("Conformal source", vec![Name(l.conformal_source.clone())]),
        (
            "Rules",
            lines(l.rules.iter().map(|r| Code(r.keyword().into()))),
        ),
    ]);
    Ok(f)
}

/// A design request's numbers, each under its label with the unit its `TYPE`'s table gives it.
fn design_fields(
    kind: &str,
    parameters: &[(&'static str, f64)],
) -> Result<Vec<(&'static str, Vec<Inline>)>, ExportError> {
    parameters
        .iter()
        .map(|&(keyword, x)| {
            let unit = crate::read::request_unit(kind, keyword);
            Ok((design_label(keyword), vec![exact(x, unit)?]))
        })
        .collect()
}

/// The label a design request's keyword is shown under.
fn design_label(keyword: &str) -> &'static str {
    match keyword {
        "LOOK_ANGLE" => "Look angle",
        "HALF_FIELD_OF_VIEW" => "Half field of view",
        "FOCAL_LENGTH" => "Focal length",
        "PIXEL_PITCH" => "Pixel pitch",
        "F_NUMBER" => "Focal ratio",
        "WAVELENGTH" => "Wavelength",
        "DETECTOR_WIDTH" => "Detector width",
        "SMEAR_LENGTH" => "Smear length",
        "JITTER_SIGMA" => "Jitter standard deviation",
        "FREQUENCY" => "MTF frequency",
        "RADIANCE" => "Band radiance",
        "TRANSMISSION" => "Transmission",
        "QUANTUM_EFFICIENCY" => "Quantum efficiency",
        "INTEGRATION_TIME" => "Integration time",
        "DARK_CURRENT" => "Dark current",
        "READ_NOISE" => "Read noise",
        "BANDWIDTH" => "Bandwidth",
        "ANTENNA_LENGTH" => "Antenna length",
        "AVERAGE_POWER" => "Average power",
        "ANTENNA_GAIN" => "Antenna gain",
        "SYSTEM_TEMPERATURE" => "System temperature",
        "LOSSES" => "Losses",
        "SIGMA0" => "Target sigma zero",
        "NEAR_LOOK_ANGLE" => "Near look angle",
        "FAR_LOOK_ANGLE" => "Far look angle",
        "PULSE_LENGTH" => "Pulse length",
        "NADIR_LENGTH" => "Nadir return length",
        "PRF" => "Pulse repetition frequency",
        _ => "Parameter",
    }
}

/// A direction of the scenario, its three components.
fn vector([x, y, z]: [f64; 3]) -> Result<Vec<Inline>, ExportError> {
    Ok(vec![
        exact(x, None)?,
        Prose(", "),
        exact(y, None)?,
        Prose(", "),
        exact(z, None)?,
    ])
}

fn refusal(r: Refusal) -> Result<Vec<Inline>, ExportError> {
    let at = |word: &str, at_s: f64| -> Result<Vec<Inline>, ExportError> {
        Ok(vec![
            Code(word.into()),
            Prose(" at "),
            exact(at_s, Some("s"))?,
        ])
    };
    let index = |word: &str, what: &'static str, i: usize| -> Result<Vec<Inline>, ExportError> {
        Ok(vec![Code(word.into()), Prose(what), count(i)?])
    };
    let word = r.keyword();
    match r {
        Refusal::Time { at_s }
        | Refusal::Frame { at_s }
        | Refusal::EarthOrientation { at_s }
        | Refusal::BelowSurface { at_s }
        | Refusal::SunSpan { at_s }
        | Refusal::SpaceWeather { at_s }
        | Refusal::NoAnalogCycle { at_s } => at(word, at_s),
        Refusal::Footprint { satellite } | Refusal::NotCircular { satellite } => {
            index(word, ", satellite index ", satellite)
        }
        Refusal::Zone { zone } => index(word, ", zone index ", zone),
        Refusal::NoPair { walker } => index(word, ", Walker shell index ", walker),
        Refusal::Domain { index: i, quantity } => {
            let mut text = index(word, ", index ", i)?;
            text.extend([Prose(", quantity "), Code(quantity.into())]);
            Ok(text)
        }
        Refusal::NoConvergence { index: i } => index(word, ", index ", i),
        Refusal::BeyondLimb {
            satellite,
            look_angle_rad,
            limb_rad,
        } => {
            let mut text = index(word, ", satellite index ", satellite)?;
            text.extend([
                Prose(", look angle "),
                exact(look_angle_rad, Some("rad"))?,
                Prose(", limb "),
                exact(limb_rad, Some("rad"))?,
            ]);
            Ok(text)
        }
        Refusal::NoSignal => Ok(vec![Code(word.into())]),
    }
}

fn output(
    b: &mut Vec<Block>,
    k: usize,
    request: &Request,
    status: &Status,
) -> Result<(), ExportError> {
    let id = output_id(k);
    b.push(heading(
        2,
        Some(id.replace('/', "-")),
        vec![Code(id), Prose(" "), Code(request.keyword().into())],
    ));
    let mut fields = request_fields(request)?;
    match status {
        Status::NotYetSupported { reason } => {
            fields.push(("Status", vec![Code("NOT_YET_SUPPORTED".into())]));
            fields.push(("Reason", vec![Quote(reason)]));
            b.push(Block::Fields(fields));
            b.push(Block::Para(vec![Prose(
                "This version of the runner does not compute this output: it has no numbers.",
            )]));
        }
        Status::Refused {
            evidence: e,
            refusal: r,
        } => {
            fields.push(("Status", vec![Code("REFUSED".into())]));
            fields.push(("Refusal", refusal(*r)?));
            fields.extend(evidence(e));
            b.push(Block::Fields(fields));
            b.push(Block::Para(vec![Prose(
                "The computation refused: this output has no numbers.",
            )]));
        }
        Status::Done {
            evidence: e,
            payload,
        } => {
            fields.push(("Status", vec![Code("DONE".into())]));
            fields.extend(evidence(e));
            b.push(Block::Fields(fields));
            payload_blocks(b, payload)?;
        }
    }
    Ok(())
}

fn window_table(windows: &[WindowValue], head: [&'static str; 2]) -> Result<Block, ExportError> {
    let rows = windows
        .iter()
        .map(|w| {
            Ok(vec![
                vec![num(w.rise_s, Some("s"))?],
                vec![num(w.set_s, Some("s"))?],
            ])
        })
        .collect::<Result<_, ExportError>>()?;
    Ok(Block::Table {
        head: head.to_vec(),
        rows,
    })
}

/// One satellite's windows to one station, target or zone: a heading, the count, the table.
fn pair_blocks(
    b: &mut Vec<Block>,
    satellite: &str,
    role: &str,
    ground: &str,
    windows: &[WindowValue],
) -> Result<(), ExportError> {
    b.push(heading(
        3,
        None,
        vec![
            Name(satellite.into()),
            Prose(" to "),
            Code(role.into()),
            Prose(" "),
            Name(ground.into()),
        ],
    ));
    b.push(Block::Para(vec![Prose("Windows: "), count(windows.len())?]));
    if !windows.is_empty() {
        b.push(window_table(windows, ["Rise", "Set"])?);
    }
    Ok(())
}

fn payload_blocks(b: &mut Vec<Block>, payload: &Payload) -> Result<(), ExportError> {
    match payload {
        Payload::Orbits(sats) => {
            for s in sats {
                b.push(heading(3, None, vec![Name(s.name.clone())]));
                b.push(Block::Fields(vec![
                    (
                        "Semi-major axis",
                        vec![num(s.semi_major_axis_m, Some("m"))?],
                    ),
                    ("Eccentricity", vec![num(s.eccentricity, None)?]),
                    ("Inclination", vec![num(s.inclination_rad, Some("rad"))?]),
                    (
                        "Right ascension of the node",
                        vec![num(s.raan_rad, Some("rad"))?],
                    ),
                    (
                        "Argument of pericentre",
                        vec![num(s.arg_of_pericenter_rad, Some("rad"))?],
                    ),
                    ("True anomaly", vec![num(s.true_anomaly_rad, Some("rad"))?]),
                    ("Period", vec![num(s.period_s, Some("s"))?]),
                ]));
            }
        }
        Payload::AccessWindows(pairs) => {
            for p in pairs {
                pair_blocks(b, &p.satellite, p.role.keyword(), &p.ground, &p.windows)?;
            }
        }
        Payload::ZoneAccess(pairs) => {
            for p in pairs {
                pair_blocks(b, &p.satellite, "ZONE", &p.zone, &p.windows)?;
            }
        }
        Payload::MinimumSeparation(shells) => {
            for s in shells {
                b.push(heading(
                    3,
                    None,
                    vec![Prose("Shell "), Name(s.shell.clone())],
                ));
                b.push(Block::Fields(vec![
                    ("Least angle", vec![num(s.angle_rad, Some("rad"))?]),
                    ("Least chord", vec![num(s.chord_m, Some("m"))?]),
                    (
                        "Plane offset",
                        vec![exact(f64::from(s.plane_offset), None)?],
                    ),
                ]));
            }
        }
        Payload::GroundTrack(tracks) => {
            for t in tracks {
                b.push(heading(3, None, vec![Name(t.satellite.clone())]));
                b.push(Block::Para(vec![
                    Prose("Samples: "),
                    count(t.samples.len())?,
                ]));
                let rows = t
                    .samples
                    .iter()
                    .map(|x| {
                        Ok(vec![
                            vec![num(x.t_s, Some("s"))?],
                            vec![num(x.latitude_rad, Some("rad"))?],
                            vec![num(x.longitude_rad, Some("rad"))?],
                            vec![num(x.height_m, Some("m"))?],
                        ])
                    })
                    .collect::<Result<_, ExportError>>()?;
                b.push(Block::Table {
                    head: vec!["Time", "Geodetic latitude", "Longitude", "Height"],
                    rows,
                });
            }
        }
        Payload::KfoldCoverage(c) => kfold_blocks(b, c)?,
        Payload::BetaAngle(tracks) => beta_blocks(b, tracks)?,
        Payload::Eclipse(satellites) => eclipse_blocks(b, satellites)?,
        Payload::PowerBudget(satellites) => power_blocks(b, satellites)?,
        Payload::ThermalBalance(satellites) => thermal_blocks(b, satellites)?,
        Payload::DeltaVBudget(budget) => delta_v_blocks(b, budget)?,
        Payload::OpticalDesign(d) => optical_blocks(b, d)?,
        Payload::SarDesign(d) => sar_blocks(b, d)?,
        Payload::CollisionRisk(c) => collision_blocks(b, c)?,
        Payload::ContactPlan(pairs) => contact_blocks(b, pairs)?,
        Payload::Lifetime(l) => lifetime_blocks(b, l)?,
        Payload::LongRunCoverage(pairs) => long_run_blocks(b, pairs)?,
    }
    Ok(())
}

fn power_blocks(b: &mut Vec<Block>, satellites: &[SatellitePower]) -> Result<(), ExportError> {
    for p in satellites {
        b.push(heading(3, None, vec![Name(p.satellite.clone())]));
        b.push(Block::Fields(vec![
            ("Revolution", vec![num(p.period_s, Some("s"))?]),
            ("Samples", vec![count(p.samples)?]),
            (
                "Every beta angle within",
                vec![num(p.beta_net_radius_rad, Some("rad"))?],
            ),
            (
                "Every Sun's distance within",
                vec![num(p.sun_distance_net_radius_m, Some("m"))?],
            ),
            (
                "Margin at every instant at least",
                vec![num(p.study_margin_floor_j, Some("J"))?],
            ),
        ]));
        let pair = |head: &'static str, at_epoch: Value, at_worst: Value, unit| {
            Ok(vec![
                vec![Prose(head)],
                vec![num(at_epoch, unit)?],
                vec![num(at_worst, unit)?],
            ])
        };
        let figures = |r: &RevolutionPower| {
            [
                (r.eclipse_half_angle_rad, Some("rad")),
                (r.eclipse_duration_s, Some("s")),
                (r.mean_cosine, None),
                (r.mean_array_power_w, Some("W")),
                (r.array_energy_j, Some("J")),
                (r.margin_j, Some("J")),
                (r.depth_of_discharge, None),
            ]
        };
        let mut rows = vec![
            vec![
                vec![Prose("Time")],
                vec![Prose("the epoch")],
                vec![num(p.worst_t_s, Some("s"))?],
            ],
            pair("Beta angle", p.beta_rad, p.worst_beta_rad, Some("rad"))?,
            pair(
                "Sun's distance",
                p.sun_distance_m,
                p.worst_sun_distance_m,
                Some("m"),
            )?,
        ];
        for (head, ((e, unit), (w, _))) in [
            "Eclipse half-angle",
            "Eclipse duration",
            "Mean incidence cosine",
            "Mean array power",
            "Array energy per revolution",
            "Battery margin per revolution",
            "Depth of discharge",
        ]
        .into_iter()
        .zip(figures(&p.epoch).into_iter().zip(figures(&p.worst)))
        {
            rows.push(pair(head, e, w, unit)?);
        }
        b.push(Block::Table {
            head: vec!["Figure", "At the epoch", "At the worst sample"],
            rows,
        });
    }
    Ok(())
}

fn delta_v_blocks(b: &mut Vec<Block>, budget: &DeltaVBudgetResult) -> Result<(), ExportError> {
    let mut rows = Vec::with_capacity(budget.items.len());
    for item in &budget.items {
        let detail: Vec<(&'static str, _, Option<&'static str>)> = match item.detail {
            DeltaVDetail::Hohmann {
                first_burn_m_s,
                second_burn_m_s,
                transfer_time_s,
            } => vec![
                ("first burn ", first_burn_m_s, Some("m/s")),
                ("second burn ", second_burn_m_s, Some("m/s")),
                ("transfer time ", transfer_time_s, Some("s")),
            ],
            DeltaVDetail::PlaneSpread {
                drift_semi_major_axis_m,
                drift_time_s,
            } => vec![
                ("drift orbit ", drift_semi_major_axis_m, Some("m")),
                ("drift time ", drift_time_s, Some("s")),
            ],
            DeltaVDetail::Phasing {
                semi_major_axis_m,
                other_apsis_m,
                time_s,
            } => vec![
                ("phasing orbit ", semi_major_axis_m, Some("m")),
                ("other apsis ", other_apsis_m, Some("m")),
                ("phasing time ", time_s, Some("s")),
            ],
            DeltaVDetail::Rate { rate_m_s2 } => vec![("rate ", rate_m_s2, Some("m/s**2"))],
            DeltaVDetail::Edelbaum {
                from_speed_m_s,
                to_speed_m_s,
            } => vec![
                ("from speed ", from_speed_m_s, Some("m/s")),
                ("to speed ", to_speed_m_s, Some("m/s")),
            ],
            _ => Vec::new(),
        };
        let mut cell = Vec::new();
        for (i, (head, v, unit)) in detail.into_iter().enumerate() {
            if i > 0 {
                cell.push(Break);
            }
            cell.extend([Prose(head), num(v, unit)?]);
        }
        if cell.is_empty() {
            cell.push(Prose("none"));
        }
        rows.push(vec![
            vec![Name(item.name.clone())],
            vec![Code(item.item.into())],
            vec![num(item.delta_v_m_s, Some("m/s"))?],
            vec![num(item.margin, None)?],
            cell,
        ]);
    }
    b.push(Block::Table {
        head: vec!["Item", "Kind", "Delta-v", "Margin", "Details"],
        rows,
    });
    let mut fields = vec![("Total", vec![num(budget.total_m_s, Some("m/s"))?])];
    if let Some(fits) = budget.fits {
        fields.push((
            "Fits the capacity",
            vec![Code(if fits { "YES" } else { "NO" }.into())],
        ));
    }
    b.push(Block::Fields(fields));
    Ok(())
}

/// Each pair of a contact plan: a heading, the totals, each closing step's elevation and time, the
/// windows with their volumes.
fn long_run_blocks(b: &mut Vec<Block>, pairs: &[LongRunPair]) -> Result<(), ExportError> {
    for p in pairs {
        b.push(heading(
            3,
            None,
            vec![
                Name(p.satellite.clone()),
                Prose(" to "),
                Code(p.role.keyword().into()),
                Prose(" "),
                Name(p.ground.clone()),
            ],
        ));
        let mut f = vec![
            ("Inclination", vec![num(p.inclination_rad, Some("rad"))?]),
            (
                "Geocentric latitude",
                vec![num(p.latitude_rad, Some("rad"))?],
            ),
            ("Footprint", vec![num(p.footprint_rad, Some("rad"))?]),
            ("Rate ratio", vec![num(p.rate_ratio, None)?]),
            ("Period", vec![num(p.period_s, Some("s"))?]),
        ];
        if let Some(c) = &p.cycle {
            f.extend([
                (
                    "Ground offset",
                    vec![num(c.ground_offset_rad, Some("rad"))?],
                ),
                ("Passes per cycle", vec![num(c.passes_per_cycle, None)?]),
            ]);
        }
        f.extend([
            ("Coverage", vec![num(p.coverage, None)?]),
            (
                "Passes per revolution",
                vec![num(p.passes_per_revolution, None)?],
            ),
        ]);
        for (head, rev, s) in [
            ("Mean pass", p.mean_pass_rev, p.mean_pass_s),
            ("Mean gap", p.mean_gap_rev, p.mean_gap_s),
        ] {
            f.push((
                head,
                match (rev, s) {
                    (Some(rev), Some(s)) => {
                        vec![num(rev, Some("rev"))?, Prose(", "), num(s, Some("s"))?]
                    }
                    _ => vec![Prose("no passes")],
                },
            ));
        }
        b.push(Block::Fields(f));
    }
    Ok(())
}

fn contact_blocks(b: &mut Vec<Block>, pairs: &[ContactPair]) -> Result<(), ExportError> {
    for p in pairs {
        b.push(heading(
            3,
            None,
            vec![
                Name(p.satellite.clone()),
                Prose(" to "),
                Code("STATION".into()),
                Prose(" "),
                Name(p.station.clone()),
            ],
        ));
        b.push(Block::Fields(vec![
            ("Closing steps", vec![count(p.step_elevations_rad.len())?]),
            ("Volume", vec![num(p.volume_bits, Some("bit"))?]),
            (
                "Volume per day",
                vec![num(p.volume_per_day_bits, Some("bit/d"))?],
            ),
        ]));
        if !p.step_elevations_rad.is_empty() {
            let rows = p
                .step_elevations_rad
                .iter()
                .zip(&p.step_durations_s)
                .enumerate()
                .map(|(k, (&e, &d))| {
                    Ok(vec![
                        vec![count(k + 1)?],
                        vec![num(e, Some("rad"))?],
                        vec![num(d, Some("s"))?],
                    ])
                })
                .collect::<Result<_, ExportError>>()?;
            b.push(Block::Table {
                head: vec!["Step", "Elevation", "Time at or above"],
                rows,
            });
        }
        b.push(Block::Para(vec![
            Prose("Windows: "),
            count(p.windows.len())?,
        ]));
        if !p.windows.is_empty() {
            let rows = p
                .windows
                .iter()
                .map(|w| {
                    Ok(vec![
                        vec![num(w.rise_s, Some("s"))?],
                        vec![num(w.set_s, Some("s"))?],
                        vec![num(w.volume_bits, Some("bit"))?],
                    ])
                })
                .collect::<Result<_, ExportError>>()?;
            b.push(Block::Table {
                head: vec!["Rise", "Set", "Volume"],
                rows,
            });
        }
    }
    Ok(())
}

fn collision_blocks(b: &mut Vec<Block>, c: &CollisionRiskResult) -> Result<(), ExportError> {
    b.push(Block::Fields(vec![
        ("Expected impacts", vec![num(c.expected_impacts, None)?]),
        ("Cumulative probability", vec![num(c.probability, None)?]),
        (
            "Against the limit",
            vec![Code(
                if c.below_limit { "BELOW" } else { "NOT_BELOW" }.into(),
            )],
        ),
        (
            "Miss distance at the manoeuvre threshold",
            vec![num(c.miss_distance_m, Some("m"))?],
        ),
        ("Catalogue element sets", vec![count(c.catalogue_objects)?]),
    ]));
    for x in &c.satellites {
        b.push(heading(3, None, vec![Name(x.satellite.clone())]));
        b.push(Block::Fields(vec![
            (
                "Shell's inner radius",
                vec![num(x.shell_inner_m, Some("m"))?],
            ),
            (
                "Shell's outer radius",
                vec![num(x.shell_outer_m, Some("m"))?],
            ),
            ("Objects in the shell", vec![num(x.objects_in_shell, None)?]),
            (
                "Spatial density",
                vec![num(x.spatial_density_per_m3, Some("1/m**3"))?],
            ),
            (
                "Mean relative speed",
                vec![num(x.relative_speed_m_s, Some("m/s"))?],
            ),
            (
                "Collision rate",
                vec![num(x.collision_rate_per_s, Some("1/s"))?],
            ),
            (
                "Manoeuvre rate",
                vec![num(x.manoeuvre_rate_per_s, Some("1/s"))?],
            ),
        ]));
    }
    Ok(())
}

/// A forecast's present, relaxation, past cycles and persistence baseline.
fn forecast_blocks(b: &mut Vec<Block>, f: &LifetimeForecastResult) -> Result<(), ExportError> {
    b.push(Block::Para(vec![Prose(
        "FORECAST, not a measurement: each member replays an earlier solar cycle at the same phase, its flux scaled to meet the present one; the window is sampled across them.",
    )]));
    let numbers = |pick: fn(&AnalogCycle) -> Value, unit| {
        f.cycles
            .iter()
            .map(|c| num(pick(c), unit))
            .collect::<Result<Vec<_>, _>>()
            .map(lines)
    };
    b.push(Block::Fields(vec![
        ("Forecast", vec![Code("ANALOG_CYCLES".into())]),
        (
            "Present, from the epoch",
            vec![num(f.present_s, Some("s"))?],
        ),
        (
            "Flux ratio relaxation",
            vec![num(f.relaxation_s, Some("s"))?],
        ),
        ("Past cycles", vec![count(f.cycles.len())?]),
        (
            "Cycle minima, from the epoch",
            numbers(|c| c.minimum_s, Some("s"))?,
        ),
        ("Analog shifts", numbers(|c| c.shift_s, Some("s"))?),
        ("Analog flux ratios", numbers(|c| c.ratio, None)?),
        (
            "Persistence lifetimes",
            lines(
                f.persistence_lifetimes_s
                    .iter()
                    .map(|&v| num(v, Some("s")))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ),
        (
            "Persistence survivors at the horizon",
            vec![count(f.persistence_survivors)?],
        ),
        (
            "Persistence unresolved members",
            vec![count(f.persistence_unresolved)?],
        ),
    ]));
    Ok(())
}

fn lifetime_blocks(b: &mut Vec<Block>, l: &LifetimeResult) -> Result<(), ExportError> {
    b.push(Block::Para(vec![Prose(
        "SCREENING, not a certificate (D-48): each verdict judges the window's conservative end against the rule's limit. Lifetimes are seconds from each member's own start.",
    )]));
    if let Some(f) = &l.forecast {
        forecast_blocks(b, f)?;
    }
    b.push(Block::Fields(vec![
        (
            "Members",
            vec![count(l.lifetimes_s.len() + l.survivors + l.unresolved)?],
        ),
        (
            "Start offsets from the first start",
            lines(
                l.start_offsets_s
                    .iter()
                    .map(|&v| num(v, Some("s")))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ),
        (
            "Lifetimes of the members that re-entered",
            lines(
                l.lifetimes_s
                    .iter()
                    .map(|&v| num(v, Some("s")))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ),
        ("Survivors at the horizon", vec![count(l.survivors)?]),
        ("Unresolved members", vec![count(l.unresolved)?]),
    ]));
    let mut rows = Vec::with_capacity(l.screenings.len());
    for s in &l.screenings {
        let window = match s.window {
            LifetimeWindow::Bounded(v) => vec![num(v, Some("s"))?],
            LifetimeWindow::Sampled { lower_s, upper_s } => vec![
                num(lower_s, Some("s"))?,
                Prose(" to "),
                num(upper_s, Some("s"))?,
            ],
            LifetimeWindow::Censored { lower_s } => vec![
                Code("CENSORED".into()),
                Prose(" from "),
                num(lower_s, Some("s"))?,
            ],
            LifetimeWindow::None => vec![Prose("none")],
        };
        rows.push(vec![
            vec![Code(s.rule.keyword().into())],
            vec![num(s.percentile, None)?],
            window,
            vec![Code(s.verdict.keyword().into())],
        ]);
    }
    b.push(Block::Table {
        head: vec!["Rule", "Percentile", "Window", "Screening verdict"],
        rows,
    });
    Ok(())
}

fn optical_blocks(b: &mut Vec<Block>, d: &OpticalDesignResult) -> Result<(), ExportError> {
    b.push(Block::Fields(vec![
        ("Pixel angular size", vec![num(d.ifov_rad, Some("rad"))?]),
        (
            "Diffraction cutoff",
            vec![num(d.cutoff_per_m, Some("1/m"))?],
        ),
        ("MTF of diffraction", vec![num(d.mtf_diffraction, None)?]),
        ("MTF of the detector", vec![num(d.mtf_detector, None)?]),
        ("MTF of the smear", vec![num(d.mtf_smear, None)?]),
        ("MTF of the jitter", vec![num(d.mtf_jitter, None)?]),
        ("System MTF", vec![num(d.mtf, None)?]),
        ("Signal electrons", vec![num(d.signal_electrons, None)?]),
        ("Noise electrons", vec![num(d.noise_electrons, None)?]),
        ("Signal-to-noise ratio", vec![num(d.snr, None)?]),
    ]));
    for x in &d.satellites {
        b.push(heading(3, None, vec![Name(x.satellite.clone())]));
        b.push(Block::Fields(vec![
            ("Altitude", vec![num(x.altitude_m, Some("m"))?]),
            (
                "Ground sample distance across the track",
                vec![num(x.gsd_cross_track_m, Some("m"))?],
            ),
            (
                "Ground sample distance along the track",
                vec![num(x.gsd_along_track_m, Some("m"))?],
            ),
            ("Slant range", vec![num(x.slant_range_m, Some("m"))?]),
            ("Incidence", vec![num(x.incidence_rad, Some("rad"))?]),
            (
                "Swath's lower edge",
                vec![num(x.swath_lower_edge_m, Some("m"))?],
            ),
            (
                "Swath's upper edge",
                vec![num(x.swath_upper_edge_m, Some("m"))?],
            ),
            ("Swath width", vec![num(x.swath_width_m, Some("m"))?]),
        ]));
    }
    Ok(())
}

fn sar_blocks(b: &mut Vec<Block>, d: &SarDesignResult) -> Result<(), ExportError> {
    b.push(Block::Fields(vec![(
        "Slant-range resolution",
        vec![num(d.slant_range_resolution_m, Some("m"))?],
    )]));
    for x in &d.satellites {
        b.push(heading(3, None, vec![Name(x.satellite.clone())]));
        let mut fields = vec![
            ("Altitude", vec![num(x.altitude_m, Some("m"))?]),
            (
                "Platform speed",
                vec![num(x.platform_speed_m_s, Some("m/s"))?],
            ),
            (
                "Ground-range resolution",
                vec![num(x.ground_range_resolution_m, Some("m"))?],
            ),
            (
                "Azimuth resolution",
                vec![num(x.azimuth_resolution_m, Some("m"))?],
            ),
            (
                "Doppler bandwidth",
                vec![num(x.doppler_bandwidth_hz, Some("Hz"))?],
            ),
            ("NESZ", vec![num(x.nesz, None)?]),
            (
                "Distributed-target SNR",
                vec![match x.target_snr {
                    Some(v) => num(v, None)?,
                    None => Code("NOISE_FREE".into()),
                }],
            ),
            ("Echo onset", vec![num(x.echo_onset_s, Some("s"))?]),
            (
                "End of reception",
                vec![num(x.reception_close_s, Some("s"))?],
            ),
            ("Nadir echo onset", vec![num(x.nadir_onset_s, Some("s"))?]),
        ];
        match x.timing {
            SarTiming::Clear {
                pulses_in_flight,
                prf_band_hz,
            } => {
                fields.extend([
                    ("Timing", vec![Code("CLEAR".into())]),
                    ("Pulses in flight", vec![count(pulses_in_flight as usize)?]),
                ]);
                if let Some((low, high)) = prf_band_hz {
                    fields.push((
                        "PRF band",
                        vec![num(low, Some("Hz"))?, Prose(" to "), num(high, Some("Hz"))?],
                    ));
                }
            }
            SarTiming::NadirInWindow { pulses_back } => fields.extend([
                ("Timing", vec![Code("NADIR_IN_WINDOW".into())]),
                ("Pulses back", vec![count(pulses_back as usize)?]),
            ]),
            SarTiming::TransmitInWindow => {
                fields.push(("Timing", vec![Code("TRANSMIT_IN_WINDOW".into())]));
            }
        }
        b.push(Block::Fields(fields));
    }
    Ok(())
}

fn thermal_blocks(b: &mut Vec<Block>, satellites: &[SatelliteThermal]) -> Result<(), ExportError> {
    let figures = |c: &ThermalCaseResult| {
        [
            (c.mean_absorbed_flux_w_m2, Some("W/m**2")),
            (c.equilibrium_k, Some("K")),
            (c.time_constant_s, Some("s")),
            (c.minimum_k, Some("K")),
            (c.maximum_k, Some("K")),
        ]
    };
    for t in satellites {
        b.push(heading(3, None, vec![Name(t.satellite.clone())]));
        b.push(Block::Fields(vec![(
            "Revolution",
            vec![num(t.period_s, Some("s"))?],
        )]));
        let mut rows = Vec::new();
        for (head, ((hot, unit), (cold, _))) in [
            "Mean absorbed flux",
            "Orbit-average equilibrium",
            "Time constant",
            "Least temperature",
            "Greatest temperature",
        ]
        .into_iter()
        .zip(figures(&t.hot).into_iter().zip(figures(&t.cold)))
        {
            rows.push(vec![
                vec![Prose(head)],
                vec![num(hot, unit)?],
                vec![num(cold, unit)?],
            ]);
        }
        rows.push(vec![
            vec![Prose("Shooting iterations")],
            vec![count(t.hot.iterations as usize)?],
            vec![count(t.cold.iterations as usize)?],
        ]);
        b.push(Block::Table {
            head: vec!["Figure", "Hot case", "Cold case"],
            rows,
        });
    }
    Ok(())
}

fn beta_blocks(b: &mut Vec<Block>, tracks: &[BetaTrack]) -> Result<(), ExportError> {
    for t in tracks {
        b.push(heading(3, None, vec![Name(t.satellite.clone())]));
        b.push(Block::Para(vec![
            Prose("Samples: "),
            count(t.samples.len())?,
        ]));
        let rows = t
            .samples
            .iter()
            .map(|x| {
                Ok(vec![
                    vec![num(x.t_s, Some("s"))?],
                    vec![num(x.beta_rad, Some("rad"))?],
                ])
            })
            .collect::<Result<_, ExportError>>()?;
        b.push(Block::Table {
            head: vec!["Time", "Beta angle"],
            rows,
        });
    }
    Ok(())
}

fn eclipse_blocks(b: &mut Vec<Block>, satellites: &[SatelliteEclipse]) -> Result<(), ExportError> {
    for e in satellites {
        b.push(heading(3, None, vec![Name(e.satellite.clone())]));
        b.push(Block::Fields(vec![
            (
                "Critical beta angle",
                vec![num(e.critical_beta_rad, Some("rad"))?],
            ),
            (
                "Beta angle at the epoch",
                vec![num(e.beta_rad, Some("rad"))?],
            ),
            (
                "Fraction in the cylinder's shadow",
                vec![num(e.fraction, None)?],
            ),
            ("Eclipse duration", vec![num(e.duration_s, Some("s"))?]),
            ("Fraction in the umbra", vec![num(e.umbra, None)?]),
            ("Fraction in the penumbra", vec![num(e.penumbra, None)?]),
            (
                "Mean hidden part of the Sun's disc",
                vec![num(e.mean_shadow, None)?],
            ),
            (
                "Least absolute beta angle",
                vec![num(e.least_beta_rad, Some("rad"))?],
            ),
            (
                "Longest eclipse in the study",
                vec![num(e.longest_eclipse_s, Some("s"))?],
            ),
        ]));
        for (title, windows) in [
            ("Eclipse seasons: ", &e.seasons),
            ("Full-sun intervals: ", &e.full_sun),
        ] {
            b.push(Block::Para(vec![Prose(title), count(windows.len())?]));
            if !windows.is_empty() {
                b.push(window_table(windows, ["Start", "End"])?);
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::many_single_char_names,
    reason = "x, y, z are the position's coordinates; b, c, f the blocks, the coverage, a footprint"
)]
fn kfold_blocks(b: &mut Vec<Block>, c: &KfoldCoverage) -> Result<(), ExportError> {
    b.push(heading(3, None, vec![Prose("Footprints at the epoch")]));
    let rows = c
        .footprints
        .iter()
        .map(|f| {
            let [x, y, z] = f.position_itrf_m;
            Ok(vec![
                vec![Name(f.satellite.clone())],
                vec![num(f.half_angle_rad, Some("rad"))?],
                vec![
                    num(x, Some("m"))?,
                    Break,
                    num(y, Some("m"))?,
                    Break,
                    num(z, Some("m"))?,
                ],
            ])
        })
        .collect::<Result<_, ExportError>>()?;
    b.push(Block::Table {
        head: vec!["Satellite", "Half-angle", "ITRF position x, y, z"],
        rows,
    });
    b.push(heading(
        3,
        None,
        vec![Prose("Area covered at least k times")],
    ));
    let rows = c
        .at_least_sr
        .iter()
        .enumerate()
        .map(|(i, a)| Ok(vec![vec![count(i + 1)?], vec![num(*a, Some("sr"))?]]))
        .collect::<Result<_, ExportError>>()?;
    b.push(Block::Table {
        head: vec!["k", "Area"],
        rows,
    });
    b.push(heading(
        3,
        None,
        vec![Prose("After the loss of any one satellite")],
    ));
    b.push(Block::Para(vec![Prose(
        "A point keeps k-fold coverage whichever one satellite is lost exactly when more than k footprints cover it: losing a satellite that covers the point takes one footprint away, and a point covered at all has such a satellite. So the area that keeps k-fold coverage is the area covered more than k times, the next row of the table above, the same number with the same kind.",
    )]));
    let rows = c
        .at_least_sr
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, a)| Ok(vec![vec![count(i)?], vec![num(*a, Some("sr"))?]]))
        .collect::<Result<Vec<_>, ExportError>>()?;
    if rows.is_empty() {
        b.push(Block::Para(vec![Prose(
            "With one satellite no point keeps any coverage after its loss.",
        )]));
    } else {
        b.push(Block::Table {
            head: vec!["k", "Area that keeps k-fold coverage"],
            rows,
        });
    }
    Ok(())
}

/// The study as a self-contained HTML report: no external style sheet, script, font or image, the
/// figures inline SVG (the module docs).
///
/// # Errors
///
/// As [`crate::to_geojson`]: [`ExportError::ScenarioMismatch`] if the study is not `scenario`'s,
/// [`ExportError::Zone`] or [`ExportError::Footprint`] for a region with no drawing, and
/// [`ExportError::NotFinite`] for a number that is not finite.
///
/// ```
/// use spacelab_scenario::{parse_scenario, run, to_html};
///
/// let scenario = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = One orbit <and> 100% of it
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
/// INCLINATION = 0 [deg]
/// RA_OF_ASC_NODE = 0 [deg]
/// ARG_OF_PERICENTER = 0 [deg]
/// TRUE_ANOMALY = 0 [deg]
/// ORBIT_STOP
///
/// OUTPUT_START
/// TYPE = ORBITS
/// OUTPUT_STOP
/// ",
/// )?;
/// let html = to_html(&scenario, &run(&scenario)?)?;
/// assert!(html.starts_with("<!DOCTYPE html>"));
/// // The title is escaped, and each number carries its kind beside it.
/// assert!(html.contains("One orbit &lt;and&gt; 100% of it"));
/// assert!(html.contains("<span class=\"n\" data-kind=\"EXACT\">7000000 m <em class=\"k\">EXACT</em></span>"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_html(scenario: &Scenario, study: &Study) -> Result<String, ExportError> {
    Ok(html::render(&document(scenario, study)?))
}

/// The study as a LaTeX report for `pdflatex` or `lualatex`: one file, the figures TikZ code (the
/// module docs list the packages).
///
/// # Errors
///
/// As [`to_html`].
///
/// ```
/// use spacelab_scenario::{parse_scenario, run, to_tex};
///
/// let scenario = parse_scenario(
///     "SCENARIO_VERS = 1.0
/// NAME = One orbit, 100% & more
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
/// INCLINATION = 0 [deg]
/// RA_OF_ASC_NODE = 0 [deg]
/// ARG_OF_PERICENTER = 0 [deg]
/// TRUE_ANOMALY = 0 [deg]
/// ORBIT_STOP
///
/// OUTPUT_START
/// TYPE = ORBITS
/// OUTPUT_STOP
/// ",
/// )?;
/// let tex = to_tex(&scenario, &run(&scenario)?)?;
/// assert!(tex.starts_with("\\documentclass"));
/// assert!(tex.contains("One orbit, 100\\% \\& more"));
/// assert!(tex.contains("\\slnum{EXACT}{7000000}{\\,m}{}"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn to_tex(scenario: &Scenario, study: &Study) -> Result<String, ExportError> {
    Ok(tex::render(&document(scenario, study)?))
}
