//! The report's two figures, drawn by hand as SVG (HTML) and as TikZ (LaTeX) from one description:
//! (a) a ground-track map, equirectangular, with zones, footprints, tracks, stations and targets;
//! (b) a timeline of access and zone windows.
//!
//! A figure is a drawing, not a result. Its coordinates come from the study's numbers and the
//! scenario's inputs through the export geometry (`crate::export::geometry`), and are written with
//! a fixed rounding, two decimals of the drawing unit (`{:.2}`, `core`'s exact decimal rounding of
//! the double, no platform formatting): an SVG pixel is half a degree of the map, a TikZ unit one
//! degree. They carry no kind. Every number of the study is in the report's tables with its kind.

use core::fmt::Write as _;

use super::escape;
use crate::export::geometry::{LonLat, Polygon};

/// What a mark of a figure stands for; each has its own colour and legend entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layer {
    Zone,
    Footprint,
    Track,
    Station,
    Target,
    Access,
}

impl Layer {
    /// The colour, the reference palette's light steps by role (blue, aqua, orange, near-black,
    /// violet); access windows share the tracks' orange, zone windows the zones' blue.
    const fn colour(self) -> &'static str {
        match self {
            Self::Zone => "257DE0",
            Self::Footprint => "00B894",
            Self::Track | Self::Access => "F47230",
            Self::Station => "191919",
            Self::Target => "6A4CE2",
        }
    }

    const fn tex_colour(self) -> &'static str {
        match self {
            Self::Zone => "slzone",
            Self::Footprint => "slfootprint",
            Self::Track | Self::Access => "sltrack",
            Self::Station => "slstation",
            Self::Target => "sltarget",
        }
    }

    const fn legend(self) -> &'static str {
        match self {
            Self::Zone => "zone",
            Self::Footprint => "footprint at the epoch",
            Self::Track => "ground track",
            Self::Station => "station",
            Self::Target => "target",
            Self::Access => "access window",
        }
    }
}

/// The map: every region and line in `[lon, lat]` degrees, already cut at the antimeridian.
#[derive(Debug, Clone, Default)]
pub(crate) struct Map {
    /// Zones and footprints: the name and its polygons.
    pub(crate) regions: Vec<(Layer, String, Vec<Polygon>)>,
    /// Ground tracks: the satellite and the parts of its line.
    pub(crate) tracks: Vec<(String, Vec<Vec<LonLat>>)>,
    /// Stations and targets.
    pub(crate) points: Vec<(Layer, String, LonLat)>,
}

/// One row of the timeline: its label and its windows as fractions of the study's duration.
#[derive(Debug, Clone)]
pub(crate) struct Row {
    pub(crate) layer: Layer,
    pub(crate) satellite: String,
    pub(crate) ground: String,
    pub(crate) windows: Vec<(f64, f64)>,
}

#[derive(Debug, Clone)]
pub(crate) enum Figure {
    Map(Map),
    Timeline(Vec<Row>),
}

/// The fixed drawing rounding.
fn r(x: f64) -> String {
    format!("{x:.2}")
}

/// The graticule's spacing, degrees.
pub(crate) const GRATICULE_DEG: f64 = 30.0;

fn graticule() -> (Vec<f64>, Vec<f64>) {
    let lons = (1..12)
        .map(|i| -180.0 + GRATICULE_DEG * f64::from(i))
        .collect();
    let lats = (1..6)
        .map(|i| -90.0 + GRATICULE_DEG * f64::from(i))
        .collect();
    (lons, lats)
}

// ── SVG ─────────────────────────────────────────────────────────────────────────────────────────

const MAP_W: f64 = 720.0;
const MAP_H: f64 = 360.0;
const LEGEND_H: f64 = 28.0;

fn px(lon: f64) -> f64 {
    (lon + 180.0) * 2.0
}

fn py(lat: f64) -> f64 {
    (90.0 - lat) * 2.0
}

fn svg_legend(out: &mut String, layers: &[Layer], y: f64) {
    let mut x = 8.0;
    for &l in layers {
        let c = l.colour();
        let _ = write!(
            out,
            "<rect x=\"{}\" y=\"{}\" width=\"14\" height=\"10\" fill=\"#{c}\"/><text x=\"{}\" y=\"{}\" font-size=\"11\" fill=\"#191919\">{}</text>",
            r(x),
            r(y),
            r(x + 18.0),
            r(y + 9.0),
            l.legend()
        );
        #[expect(
            clippy::cast_precision_loss,
            reason = "a legend label is a few dozen characters"
        )]
        let width = 28.0 + 6.5 * l.legend().len() as f64;
        x += width;
    }
}

fn svg_map(m: &Map) -> String {
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"ground-track map\">",
        w = r(MAP_W),
        h = r(MAP_H + LEGEND_H)
    );
    let _ = write!(
        s,
        "<rect width=\"{}\" height=\"{}\" fill=\"#FFFFFF\" stroke=\"#191919\"/>",
        r(MAP_W),
        r(MAP_H)
    );
    let (lons, lats) = graticule();
    for lon in lons {
        let _ = write!(
            s,
            "<line x1=\"{x}\" y1=\"0.00\" x2=\"{x}\" y2=\"{}\" stroke=\"#D9D9D9\"/>",
            r(MAP_H),
            x = r(px(lon))
        );
    }
    for lat in lats {
        let _ = write!(
            s,
            "<line x1=\"0.00\" y1=\"{y}\" x2=\"{}\" y2=\"{y}\" stroke=\"#D9D9D9\"/>",
            r(MAP_W),
            y = r(py(lat))
        );
    }
    svg_regions(&mut s, m);
    svg_points(&mut s, m);
    svg_legend(
        &mut s,
        &[
            Layer::Zone,
            Layer::Footprint,
            Layer::Track,
            Layer::Station,
            Layer::Target,
        ],
        MAP_H + 10.0,
    );
    s.push_str("</svg>");
    s
}

/// Zones, footprints and tracks.
fn svg_regions(s: &mut String, m: &Map) {
    for (layer, name, polygons) in &m.regions {
        let c = layer.colour();
        let opacity = if *layer == Layer::Zone {
            "0.25"
        } else {
            "0.12"
        };
        let mut d = String::new();
        for ring in polygons.iter().flatten() {
            for (i, p) in ring.iter().enumerate() {
                let _ = write!(
                    d,
                    "{}{} {}",
                    if i == 0 { "M" } else { "L" },
                    r(px(p[0])),
                    r(py(p[1]))
                );
            }
            d.push('Z');
        }
        let _ = write!(
            s,
            "<path d=\"{d}\" fill=\"#{c}\" fill-opacity=\"{opacity}\" fill-rule=\"evenodd\" stroke=\"#{c}\"><title>{} {}</title></path>",
            layer.legend(),
            escape::html(name)
        );
    }
    for (name, parts) in &m.tracks {
        let c = Layer::Track.colour();
        for part in parts {
            let points: Vec<String> = part
                .iter()
                .map(|p| format!("{},{}", r(px(p[0])), r(py(p[1]))))
                .collect();
            let _ = write!(
                s,
                "<polyline points=\"{}\" fill=\"none\" stroke=\"#{c}\" stroke-width=\"1.5\"><title>{}</title></polyline>",
                points.join(" "),
                escape::html(name)
            );
        }
    }
}

/// Stations and targets, each with its name.
fn svg_points(s: &mut String, m: &Map) {
    for (layer, name, at) in &m.points {
        let colour = layer.colour();
        let (x, y) = (px(at[0]), py(at[1]));
        if *layer == Layer::Station {
            let _ = write!(
                s,
                "<circle cx=\"{}\" cy=\"{}\" r=\"4\" fill=\"#{colour}\"><title>{}</title></circle>",
                r(x),
                r(y),
                escape::html(name)
            );
        } else {
            let _ = write!(
                s,
                "<rect x=\"{}\" y=\"{}\" width=\"8\" height=\"8\" fill=\"#{colour}\"><title>{}</title></rect>",
                r(x - 4.0),
                r(y - 4.0),
                escape::html(name)
            );
        }
        let _ = write!(
            s,
            "<text x=\"{}\" y=\"{}\" font-size=\"10\" fill=\"#191919\">{}</text>",
            r(x + 6.0),
            r(y - 4.0),
            escape::html(name)
        );
    }
}

const TL_W: f64 = 720.0;
const TL_LABEL: f64 = 220.0;
const TL_ROW: f64 = 18.0;

fn svg_timeline(rows: &[Row]) -> String {
    #[expect(clippy::cast_precision_loss, reason = "a row count is far below 2^53")]
    let plot_h = TL_ROW * rows.len() as f64;
    let (x0, x1) = (TL_LABEL, TL_W - 10.0);
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"window timeline\">",
        w = r(TL_W),
        h = r(plot_h + 8.0 + LEGEND_H)
    );
    let _ = write!(
        s,
        "<rect x=\"{}\" y=\"0.00\" width=\"{}\" height=\"{}\" fill=\"#FFFFFF\" stroke=\"#191919\"/>",
        r(x0),
        r(x1 - x0),
        r(plot_h)
    );
    for (i, row) in rows.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "a row index is far below 2^53")]
        let y = TL_ROW * i as f64;
        let label = format!("{} to {}", row.satellite, row.ground);
        let _ = write!(
            s,
            "<text x=\"{}\" y=\"{}\" font-size=\"11\" text-anchor=\"end\" fill=\"#191919\">{}</text>",
            r(x0 - 6.0),
            r(y + 13.0),
            escape::html(&label)
        );
        if i > 0 {
            let _ = write!(
                s,
                "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#D9D9D9\"/>",
                r(x0),
                r(y),
                r(x1),
                r(y)
            );
        }
        let c = row.layer.colour();
        for &(a, b) in &row.windows {
            let (xa, xb) = (x0 + a * (x1 - x0), x0 + b * (x1 - x0));
            let _ = write!(
                s,
                "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"12\" rx=\"2\" fill=\"#{c}\"><title>{}</title></rect>",
                r(xa),
                r(y + 3.0),
                r(xb - xa),
                escape::html(&label)
            );
        }
    }
    svg_legend(&mut s, &[Layer::Access, Layer::Zone], plot_h + 12.0);
    s.push_str("</svg>");
    s
}

impl Figure {
    pub(crate) fn svg(&self) -> String {
        match self {
            Self::Map(m) => svg_map(m),
            Self::Timeline(rows) => svg_timeline(rows),
        }
    }

    pub(crate) fn tikz(&self) -> String {
        match self {
            Self::Map(m) => tikz_map(m),
            Self::Timeline(rows) => tikz_timeline(rows),
        }
    }
}

// ── TikZ ────────────────────────────────────────────────────────────────────────────────────────

fn tikz_legend(out: &mut String, layers: &[Layer], at: (f64, f64), (ux, uy): (f64, f64)) {
    let mut x = at.0;
    for &l in layers {
        let _ = writeln!(
            out,
            "\\fill[{c}] ({},{}) rectangle ({},{});\\node[anchor=west,font=\\scriptsize] at ({},{}) {{{}}};",
            r(x),
            r(at.1),
            r(x + 6.0 * ux),
            r(at.1 + 4.0 * uy),
            r(x + 7.0 * ux),
            r(at.1 + 2.0 * uy),
            l.legend(),
            c = l.tex_colour()
        );
        #[expect(
            clippy::cast_precision_loss,
            reason = "a legend label is a few dozen characters"
        )]
        let width = (14.0 + 3.6 * l.legend().len() as f64) * ux;
        x += width;
    }
}

fn tikz_map(m: &Map) -> String {
    let mut s = String::from("\\begin{tikzpicture}[x=0.045cm,y=0.045cm]\n");
    s.push_str("\\fill[white] (-180,-90) rectangle (180,90);\n");
    let (lons, lats) = graticule();
    for lon in lons {
        let _ = writeln!(s, "\\draw[slrule] ({x},-90) -- ({x},90);", x = r(lon));
    }
    for lat in lats {
        let _ = writeln!(s, "\\draw[slrule] (-180,{y}) -- (180,{y});", y = r(lat));
    }
    s.push_str("\\begin{scope}\n\\clip (-180,-90) rectangle (180,90);\n");
    for (layer, _, polygons) in &m.regions {
        let opacity = if *layer == Layer::Zone {
            "0.25"
        } else {
            "0.12"
        };
        let _ = write!(
            s,
            "\\filldraw[draw={c},fill={c},fill opacity={opacity},even odd rule]",
            c = layer.tex_colour()
        );
        for ring in polygons.iter().flatten() {
            for (i, p) in ring.iter().enumerate() {
                let _ = write!(
                    s,
                    "{}({},{})",
                    if i == 0 { " " } else { "--" },
                    r(p[0]),
                    r(p[1])
                );
            }
            s.push_str("--cycle");
        }
        s.push_str(";\n");
    }
    for (_, parts) in &m.tracks {
        for part in parts {
            s.push_str("\\draw[sltrack,line width=0.8pt]");
            for (i, p) in part.iter().enumerate() {
                let _ = write!(
                    s,
                    "{}({},{})",
                    if i == 0 { " " } else { "--" },
                    r(p[0]),
                    r(p[1])
                );
            }
            s.push_str(";\n");
        }
    }
    for (layer, name, p) in &m.points {
        let mark = if *layer == Layer::Station {
            format!(
                "\\fill[{}] ({},{}) circle (2pt);",
                layer.tex_colour(),
                r(p[0]),
                r(p[1])
            )
        } else {
            format!(
                "\\fill[{}] ({},{}) rectangle ({},{});",
                layer.tex_colour(),
                r(p[0] - 2.0),
                r(p[1] - 2.0),
                r(p[0] + 2.0),
                r(p[1] + 2.0)
            )
        };
        let _ = writeln!(
            s,
            "{mark}\\node[anchor=south west,font=\\tiny,inner sep=1pt] at ({},{}) {{\\slname{{{}}}}};",
            r(p[0]),
            r(p[1]),
            escape::tex(name)
        );
    }
    s.push_str("\\end{scope}\n\\draw (-180,-90) rectangle (180,90);\n");
    tikz_legend(
        &mut s,
        &[
            Layer::Zone,
            Layer::Footprint,
            Layer::Track,
            Layer::Station,
            Layer::Target,
        ],
        (-180.0, -104.0),
        (1.0, 1.0),
    );
    s.push_str("\\end{tikzpicture}\n");
    s
}

fn tikz_timeline(rows: &[Row]) -> String {
    // x: the study from 0 to 100 units of 0.1 cm; y: one row per 0.5 cm, downwards.
    let mut s = String::from("\\begin{tikzpicture}[x=0.1cm,y=0.5cm]\n");
    #[expect(clippy::cast_precision_loss, reason = "a row count is far below 2^53")]
    let n = rows.len() as f64;
    let _ = writeln!(s, "\\draw (0,0) rectangle (100,{});", r(-n));
    for (i, row) in rows.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "a row index is far below 2^53")]
        let y = -(i as f64);
        if i > 0 {
            let _ = writeln!(s, "\\draw[slrule] (0,{y}) -- (100,{y});", y = r(y));
        }
        let label = format!("{} to {}", row.satellite, row.ground);
        let _ = writeln!(
            s,
            "\\node[anchor=east,font=\\scriptsize] at (-1,{}) {{\\slname{{{}}}}};",
            r(y - 0.5),
            escape::tex(&label)
        );
        for &(a, b) in &row.windows {
            let _ = writeln!(
                s,
                "\\fill[{}] ({},{}) rectangle ({},{});",
                row.layer.tex_colour(),
                r(100.0 * a),
                r(y - 0.2),
                r(100.0 * b),
                r(y - 0.8)
            );
        }
    }
    tikz_legend(
        &mut s,
        &[Layer::Access, Layer::Zone],
        (0.0, -n - 1.2),
        (0.45, 0.09),
    );
    s.push_str("\\end{tikzpicture}\n");
    s
}
