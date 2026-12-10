//! A minimal JSON reader, and the structural rules the exports keep, as checkers that return what
//! they find wrong (`tests/exports.rs`). Test code: the library has no JSON reader and gains none.
//!
//! The reader takes RFC 8259 JSON and reads each number with `str::parse::<f64>`, which rounds the
//! decimal correctly, so a number written as its shortest decimal reads back to its own bits.

#![allow(
    dead_code,
    clippy::missing_panics_doc,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    reason = "test code: GeoJSON and CZML are format names, and the checks read best whole"
)]

use spacelab_core::UtcDateTime;

/// A JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut J> {
        match self {
            J::Obj(m) => m.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn arr(&self) -> &[J] {
        match self {
            J::Arr(a) => a,
            _ => &[],
        }
    }

    pub fn arr_mut(&mut self) -> &mut Vec<J> {
        match self {
            J::Arr(a) => a,
            _ => panic!("not an array: {self:?}"),
        }
    }

    pub fn num(&self) -> Option<f64> {
        match self {
            J::Num(x) => Some(*x),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// Parse a JSON text; `Err` names the byte offset of the first thing that is not JSON.
pub fn parse(text: &str) -> Result<J, usize> {
    let b = text.as_bytes();
    let mut i = 0;
    let v = value(b, &mut i)?;
    skip(b, &mut i);
    if i == b.len() { Ok(v) } else { Err(i) }
}

fn skip(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn value(b: &[u8], i: &mut usize) -> Result<J, usize> {
    skip(b, i);
    match b.get(*i) {
        Some(b'{') => {
            *i += 1;
            let mut members = Vec::new();
            skip(b, i);
            if b.get(*i) == Some(&b'}') {
                *i += 1;
                return Ok(J::Obj(members));
            }
            loop {
                skip(b, i);
                let J::Str(k) = string(b, i)? else {
                    return Err(*i);
                };
                skip(b, i);
                if b.get(*i) != Some(&b':') {
                    return Err(*i);
                }
                *i += 1;
                members.push((k, value(b, i)?));
                skip(b, i);
                match b.get(*i) {
                    Some(b',') => *i += 1,
                    Some(b'}') => {
                        *i += 1;
                        return Ok(J::Obj(members));
                    }
                    _ => return Err(*i),
                }
            }
        }
        Some(b'[') => {
            *i += 1;
            let mut items = Vec::new();
            skip(b, i);
            if b.get(*i) == Some(&b']') {
                *i += 1;
                return Ok(J::Arr(items));
            }
            loop {
                items.push(value(b, i)?);
                skip(b, i);
                match b.get(*i) {
                    Some(b',') => *i += 1,
                    Some(b']') => {
                        *i += 1;
                        return Ok(J::Arr(items));
                    }
                    _ => return Err(*i),
                }
            }
        }
        Some(b'"') => string(b, i),
        Some(b't') if b[*i..].starts_with(b"true") => {
            *i += 4;
            Ok(J::Bool(true))
        }
        Some(b'f') if b[*i..].starts_with(b"false") => {
            *i += 5;
            Ok(J::Bool(false))
        }
        Some(b'n') if b[*i..].starts_with(b"null") => {
            *i += 4;
            Ok(J::Null)
        }
        Some(_) => number(b, i),
        None => Err(*i),
    }
}

fn string(b: &[u8], i: &mut usize) -> Result<J, usize> {
    if b.get(*i) != Some(&b'"') {
        return Err(*i);
    }
    *i += 1;
    let mut out = Vec::new();
    loop {
        match b.get(*i) {
            None => return Err(*i),
            Some(b'"') => {
                *i += 1;
                return String::from_utf8(out).map(J::Str).map_err(|_| *i);
            }
            Some(b'\\') => {
                let c = *b.get(*i + 1).ok_or(*i)?;
                *i += 2;
                match c {
                    b'"' | b'\\' | b'/' => out.push(c),
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'b' => out.push(8),
                    b'f' => out.push(12),
                    b'u' => {
                        let hex =
                            core::str::from_utf8(b.get(*i..*i + 4).ok_or(*i)?).map_err(|_| *i)?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| *i)?;
                        let ch = char::from_u32(code).ok_or(*i)?;
                        let mut buf = [0; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        *i += 4;
                    }
                    _ => return Err(*i),
                }
            }
            Some(&c) if c < 0x20 => return Err(*i),
            Some(&c) => {
                out.push(c);
                *i += 1;
            }
        }
    }
}

/// RFC 8259 §6's number grammar, then the correctly rounded parse.
fn number(b: &[u8], i: &mut usize) -> Result<J, usize> {
    let start = *i;
    let digits = |i: &mut usize| {
        let s = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i > s
    };
    if b.get(*i) == Some(&b'-') {
        *i += 1;
    }
    if b.get(*i) == Some(&b'0') {
        *i += 1;
    } else if !digits(i) {
        return Err(start);
    }
    if b.get(*i) == Some(&b'.') {
        *i += 1;
        if !digits(i) {
            return Err(*i);
        }
    }
    if matches!(b.get(*i), Some(b'e' | b'E')) {
        *i += 1;
        if matches!(b.get(*i), Some(b'+' | b'-')) {
            *i += 1;
        }
        if !digits(i) {
            return Err(*i);
        }
    }
    let text = core::str::from_utf8(&b[start..*i]).map_err(|_| start)?;
    text.parse::<f64>().map(J::Num).map_err(|_| start)
}

// ── Time labels ─────────────────────────────────────────────────────────────────────────────────

/// A label `YYYY-MM-DDThh:mm:ss[.digits]Z` as the naive-coordinate nanoseconds of its whole
/// nanosecond and the digits past the ninth, trailing zeros dropped. `None` if it is not one, or if
/// its second is 60 (a label the exports never write).
pub fn label(s: &str) -> Option<(i128, String)> {
    let s = s.strip_suffix('Z')?;
    let (date, time) = s.split_once('T')?;
    let mut d = date.split('-');
    let (y, mo, da) = (d.next()?, d.next()?, d.next()?);
    if d.next().is_some() || y.len() != 4 || mo.len() != 2 || da.len() != 2 {
        return None;
    }
    let mut t = time.split(':');
    let (h, mi, sec) = (t.next()?, t.next()?, t.next()?);
    if t.next().is_some() || h.len() != 2 || mi.len() != 2 {
        return None;
    }
    let (whole, frac) = sec.split_once('.').unwrap_or((sec, ""));
    if whole.len() != 2 || (sec.contains('.') && frac.is_empty()) {
        return None;
    }
    if !frac.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let whole: i128 = whole.parse().ok()?;
    if whole >= 60 {
        return None;
    }
    let minute = UtcDateTime::new(
        y.parse().ok()?,
        mo.parse().ok()?,
        da.parse().ok()?,
        h.parse().ok()?,
        mi.parse().ok()?,
        0.0,
    )
    .ok()?
    .naive_ns_since_j2000();
    let (nine, tail) = frac.split_at(frac.len().min(9));
    let nine: i128 = format!("{nine:0<9}").parse().ok()?;
    let tail = tail.trim_end_matches('0').to_owned();
    Some((minute + whole * 1_000_000_000 + nine, tail))
}

/// The seconds past `epoch_ns` a label names, read back through its decimal: the bits the exporter
/// wrote it from.
pub fn seconds_past(epoch_ns: i128, s: &str) -> Option<f64> {
    let (ns, tail) = label(s)?;
    let rel = ns - epoch_ns;
    if rel < 0 {
        return None;
    }
    format!("{}.{:09}{tail}", rel / 1_000_000_000, rel % 1_000_000_000)
        .parse()
        .ok()
}

/// Order of two labels.
pub fn label_cmp(a: &(i128, String), b: &(i128, String)) -> core::cmp::Ordering {
    let n = a.1.len().max(b.1.len());
    a.0.cmp(&b.0)
        .then_with(|| format!("{:0<n$}", a.1).cmp(&format!("{:0<n$}", b.1)))
}

// ── GeoJSON rules ───────────────────────────────────────────────────────────────────────────────

fn positions(v: &J) -> Vec<(f64, f64, usize)> {
    v.arr()
        .iter()
        .map(|p| {
            let a = p.arr();
            (
                a.first().and_then(J::num).unwrap_or(f64::NAN),
                a.get(1).and_then(J::num).unwrap_or(f64::NAN),
                a.len(),
            )
        })
        .collect()
}

/// Twice the signed area of a ring in the longitude–latitude plane (the shoelace formula).
pub fn twice_area(ring: &[(f64, f64, usize)]) -> f64 {
    ring.windows(2)
        .map(|w| w[0].0 * w[1].1 - w[1].0 * w[0].1)
        .sum()
}

fn check_positions(path: &str, ps: &[(f64, f64, usize)], out: &mut Vec<String>) {
    for (k, &(lon, lat, n)) in ps.iter().enumerate() {
        if !(2..=3).contains(&n) {
            out.push(format!("{path}[{k}]: a position of {n} numbers"));
        }
        if !((-180.0..=180.0).contains(&lon) && (-90.0..=90.0).contains(&lat)) {
            out.push(format!(
                "{path}[{k}]: [{lon}, {lat}] is not [lon, lat] in range"
            ));
        }
    }
    for (k, w) in ps.windows(2).enumerate() {
        let along_pole = w[0].1.abs() == 90.0 && w[0].1 == w[1].1;
        if (w[1].0 - w[0].0).abs() > 180.0 && !along_pole {
            out.push(format!(
                "{path}[{k}]: a segment crosses the antimeridian unsplit"
            ));
        }
    }
}

fn check_line(path: &str, v: &J, out: &mut Vec<String>) {
    let ps = positions(v);
    if ps.len() < 2 {
        out.push(format!("{path}: a line of {} positions", ps.len()));
    }
    check_positions(path, &ps, out);
}

fn check_polygon(path: &str, v: &J, out: &mut Vec<String>) {
    if v.arr().is_empty() {
        out.push(format!("{path}: a polygon with no ring"));
    }
    for (r, ring) in v.arr().iter().enumerate() {
        let p = format!("{path}[{r}]");
        let ps = positions(ring);
        if ps.len() < 4 {
            out.push(format!("{p}: a ring of {} positions", ps.len()));
            continue;
        }
        let (first, last) = (ps[0], ps[ps.len() - 1]);
        if first.0.to_bits() != last.0.to_bits() || first.1.to_bits() != last.1.to_bits() {
            out.push(format!("{p}: not closed"));
        }
        let a = twice_area(&ps);
        if r == 0 && a <= 0.0 {
            out.push(format!("{p}: the exterior is not counter-clockwise ({a})"));
        }
        if r > 0 && a >= 0.0 {
            out.push(format!("{p}: a hole is not clockwise ({a})"));
        }
        check_positions(&p, &ps, out);
    }
}

/// Every number of `v` sits in an object with a `"kind"` beside it, under `value`, `lower`,
/// `upper` or `error`.
fn check_kinds(path: &str, v: &J, out: &mut Vec<String>) {
    match v {
        J::Num(_) => out.push(format!("{path}: a number without its kind")),
        J::Arr(a) => {
            for (i, x) in a.iter().enumerate() {
                check_kinds(&format!("{path}[{i}]"), x, out);
            }
        }
        J::Obj(m) => {
            let kinded = v.get("kind").and_then(J::str).is_some();
            for (k, x) in m {
                let carried = kinded && matches!(k.as_str(), "value" | "lower" | "upper" | "error");
                if !(carried && x.num().is_some()) {
                    check_kinds(&format!("{path}.{k}"), x, out);
                }
            }
        }
        _ => {}
    }
}

/// What a GeoJSON text breaks of RFC 7946's structural rules and of ours.
pub fn geojson_problems(doc: &J) -> Vec<String> {
    let mut out = Vec::new();
    if doc.get("type").and_then(J::str) != Some("FeatureCollection") {
        out.push("not a FeatureCollection".into());
    }
    for (f, feature) in doc
        .get("features")
        .map_or(&[][..], J::arr)
        .iter()
        .enumerate()
    {
        let path = format!("features[{f}]");
        if feature.get("type").and_then(J::str) != Some("Feature") {
            out.push(format!("{path}: not a Feature"));
        }
        match feature.get("properties") {
            Some(p @ J::Obj(_)) => check_kinds(&format!("{path}.properties"), p, &mut out),
            _ => out.push(format!("{path}: no properties object")),
        }
        let Some(g) = feature.get("geometry") else {
            out.push(format!("{path}: no geometry member"));
            continue;
        };
        if *g == J::Null {
            continue;
        }
        let c = g.get("coordinates").unwrap_or(&J::Null);
        let p = format!("{path}.geometry");
        match g.get("type").and_then(J::str) {
            Some("Point") => check_positions(&p, &positions(&J::Arr(vec![c.clone()])), &mut out),
            Some("LineString") => check_line(&p, c, &mut out),
            Some("MultiLineString") => {
                for (i, l) in c.arr().iter().enumerate() {
                    check_line(&format!("{p}[{i}]"), l, &mut out);
                }
            }
            Some("Polygon") => check_polygon(&p, c, &mut out),
            Some("MultiPolygon") => {
                for (i, l) in c.arr().iter().enumerate() {
                    check_polygon(&format!("{p}[{i}]"), l, &mut out);
                }
            }
            other => out.push(format!("{p}: geometry type {other:?}")),
        }
    }
    out
}

// ── CZML rules ──────────────────────────────────────────────────────────────────────────────────

fn interval(s: &str) -> Option<((i128, String), (i128, String))> {
    let (a, b) = s.split_once('/')?;
    Some((label(a)?, label(b)?))
}

/// What a CZML text breaks of the rules `to_czml` states.
pub fn czml_problems(doc: &J) -> Vec<String> {
    use core::cmp::Ordering::{Greater, Less};
    let mut out = Vec::new();
    let packets = doc.arr();
    let Some(first) = packets.first() else {
        return vec!["no packets".into()];
    };
    if first.get("id").and_then(J::str) != Some("document")
        || first.get("version").and_then(J::str) != Some("1.0")
    {
        out.push("the first packet is not the document packet".into());
    }
    // The clock is the document packet's, wherever it is; that it is first is checked above.
    let document = packets
        .iter()
        .find(|p| p.get("id").and_then(J::str) == Some("document"))
        .unwrap_or(first);
    let clock = document
        .get("clock")
        .and_then(|c| c.get("interval"))
        .and_then(J::str)
        .and_then(interval);
    let Some((start, stop)) = clock else {
        return vec!["the document has no clock interval".into()];
    };
    let inside =
        |x: &(i128, String)| label_cmp(x, &start) != Less && label_cmp(x, &stop) != Greater;
    let mut ids: Vec<&str> = Vec::new();
    for (k, p) in packets.iter().enumerate() {
        let Some(id) = p.get("id").and_then(J::str) else {
            out.push(format!("packet {k}: no id"));
            continue;
        };
        if ids.contains(&id) {
            out.push(format!("packet {k}: id {id} repeats"));
        }
        if k > 0 && id == "document" {
            out.push(format!("packet {k}: a second document packet"));
        }
        if let Some(parent) = p.get("parent").and_then(J::str)
            && !ids.contains(&parent)
        {
            out.push(format!(
                "packet {k}: parent {parent} is not an earlier packet"
            ));
        }
        ids.push(id);
        let mut intervals: Vec<&str> = Vec::new();
        match p.get("availability") {
            Some(J::Str(s)) => intervals.push(s),
            Some(J::Arr(a)) => intervals.extend(a.iter().filter_map(J::str)),
            _ => {}
        }
        let mut previous: Option<(i128, String)> = None;
        for s in intervals {
            match interval(s) {
                None => out.push(format!("packet {id}: {s} is not an interval of labels")),
                Some((a, b)) => {
                    if label_cmp(&a, &b) == Greater {
                        out.push(format!("packet {id}: {s} ends before it starts"));
                    }
                    if !(inside(&a) && inside(&b)) {
                        out.push(format!("packet {id}: {s} is outside the clock"));
                    }
                    if let Some(prev) = &previous
                        && label_cmp(prev, &a) != Less
                    {
                        out.push(format!(
                            "packet {id}: {s} is not after the interval before it"
                        ));
                    }
                    previous = Some(b);
                }
            }
        }
        let tagged = |path: String, a: &[J], stride: usize, out: &mut Vec<String>| {
            let mut previous: Option<(i128, String)> = None;
            for (i, chunk) in a.chunks(stride).enumerate() {
                let Some(t) = chunk[0].str().and_then(label) else {
                    out.push(format!("{path}[{i}]: not a label"));
                    continue;
                };
                if chunk.len() != stride || !chunk[1..].iter().all(|x| x.num().is_some()) {
                    out.push(format!("{path}[{i}]: not a sample"));
                }
                if !inside(&t) {
                    out.push(format!("{path}[{i}]: outside the clock"));
                }
                if let Some(prev) = &previous
                    && label_cmp(prev, &t) != Less
                {
                    out.push(format!("{path}[{i}]: samples not in increasing time"));
                }
                previous = Some(t);
            }
        };
        if let Some(c) = p.get("position").and_then(|x| x.get("cartographicDegrees")) {
            let a = c.arr();
            if a.first().and_then(J::str).is_some() {
                tagged(format!("packet {id} position"), a, 4, &mut out);
            } else if a.len() != 3 || !a.iter().all(|x| x.num().is_some()) {
                out.push(format!(
                    "packet {id}: a fixed position is not three numbers"
                ));
            }
        }
        if let Some(J::Obj(props)) = p.get("properties") {
            for (key, v) in props {
                let path = format!("packet {id} properties.{key}");
                if let Some(n) = v.get("number") {
                    match n {
                        J::Num(_) => {}
                        J::Arr(a) => tagged(path.clone(), a, 2, &mut out),
                        _ => out.push(format!("{path}: a number property that is not one")),
                    }
                    let parameter = ["_error", "_lower", "_upper"]
                        .iter()
                        .any(|s| key.ends_with(s));
                    if !parameter && !props.iter().any(|(k, _)| *k == format!("{key}_kind")) {
                        out.push(format!("{path}: a number without its kind"));
                    }
                }
                if let J::Arr(a) = v {
                    for (i, x) in a.iter().enumerate() {
                        match x.get("interval").and_then(J::str).and_then(interval) {
                            Some((s, e))
                                if label_cmp(&s, &e) != Greater && inside(&s) && inside(&e) => {}
                            _ => out.push(format!("{path}[{i}]: not an interval inside the clock")),
                        }
                    }
                }
            }
        }
    }
    out
}
