//! Lines and regions on the sphere as GeoJSON draws them: straight in longitude and latitude, cut at
//! the antimeridian, a pole closed along its parallel of ±90°.
//!
//! A boundary arrives as points `[lon, lat]` in degrees, the region on the left of each directed
//! edge (counter-clockwise seen from outside, as `spacelab::zone`), each edge the shorter way round
//! in longitude. Each point keeps its longitude in `(−180, 180]` and gets a strip index `m`: the
//! unwrapped longitude is `lon + 360 m`, and an edge whose longitude jumps by more than 180° moves
//! to the next strip. Only the index is integer arithmetic; a vertex's own longitude is written as
//! it came, so a drawing never moves an input vertex.
//!
//! The strips the ring winds through say what it bounds. A ring that comes back to its own strip
//! and turns counter-clockwise bounds what it encloses; one that turns clockwise bounds the
//! complement, which holds both poles. A ring that ends one strip east of where it began has the
//! north pole on its left, one strip west the south pole; it is closed through that pole along the
//! parallel ±90°, which RFC 7946 §5.3 also draws a polar cap with. The region is then cut at every
//! line `180 + 360 k` it spans, and each piece shifted into `[−180, 180]`.
//!
//! A footprint is a cap drawn as an `N`-gon; each chord's dip inside the cap is bounded in
//! `derivations/footprint_ngon_sag.mac`. The cuts and the rules a ring keeps are tested here and in
//! `tests/exports.rs`.

#![allow(
    clippy::many_single_char_names,
    reason = "c, k, u, d are the cut line, its index, the centre and a direction, as in the docs"
)]

use core::cmp::Ordering;

use spacelab_core::{Mat3, Vec3};
use spacelab_earth::{EQUATORIAL_RADIUS, POLAR_RADIUS, itrf_to_geodetic};
use spacelab_frames::{Itrf, Position};

/// A point, `[longitude, latitude]` in degrees.
pub(crate) type LonLat = [f64; 2];

/// A polygon: its exterior ring, then its holes; each ring closed, its last point its first.
pub(crate) type Polygon = Vec<Vec<LonLat>>;

/// Why a boundary has no drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Undrawable {
    /// Fewer than three points, a non-finite coordinate, no area, or a ring that winds round the
    /// pole more than once.
    Degenerate,
    /// The region holds both poles and its complement crosses the antimeridian.
    ComplementAcrossAntimeridian,
}

/// `lon` in `(−180, 180]`, unchanged when it is already there.
pub(crate) fn normal_longitude(lon: f64) -> f64 {
    if lon > -180.0 && lon <= 180.0 {
        lon
    } else {
        let r = (lon + 180.0).rem_euclid(360.0) - 180.0;
        if r <= -180.0 { r + 360.0 } else { r }
    }
}

/// The strip step of the edge from longitude `a` to `b`, both in `(−180, 180]`: 0 if it stays in
/// its strip, +1 if the shorter way runs east over the antimeridian, −1 if west.
fn strip_step(a: f64, b: f64) -> i32 {
    let d = b - a;
    i32::from(d <= -180.0) - i32::from(d > 180.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Node {
    lon: f64,
    lat: f64,
    m: i32,
}

impl Node {
    fn x(self) -> f64 {
        self.lon + 360.0 * f64::from(self.m)
    }
}

/// The latitude at which the drawn edge between `left` and `right` (left of the line `c`, right of
/// it) meets the line, and the edge's slope there, the order of two meetings at one latitude.
fn meeting(left: Node, right: Node, c: f64) -> (f64, f64) {
    let (xl, xr) = (left.x(), right.x());
    let slope = (right.lat - left.lat) / (xr - xl);
    // The left end on the line is the meeting itself, to the bit.
    #[expect(
        clippy::float_cmp,
        reason = "an end exactly on the line is the meeting"
    )]
    let y = if xl == c {
        left.lat
    } else {
        left.lat + (c - xl) * slope
    };
    (y, slope)
}

/// A polyline cut at the antimeridian: its parts, each at least two distinct points.
pub(crate) fn polyline(points: &[LonLat]) -> Vec<Vec<LonLat>> {
    let mut parts: Vec<Vec<LonLat>> = Vec::new();
    let mut part: Vec<LonLat> = Vec::new();
    let mut prev: Option<Node> = None;
    for &[lon, lat] in points {
        let here = Node {
            lon: normal_longitude(lon),
            lat,
            m: 0,
        };
        if let Some(p) = prev {
            let step = strip_step(p.lon, here.lon);
            if step != 0 {
                let q = Node { m: step, ..here };
                let (left, right, east) = if step > 0 {
                    (p, q, true)
                } else {
                    (q, p, false)
                };
                // East, the line is 180° in this strip; west, −180°.
                let (y, _) = meeting(left, right, if east { 180.0 } else { -180.0 });
                let (end, start) = if east {
                    (180.0, -180.0)
                } else {
                    (-180.0, 180.0)
                };
                push_distinct(&mut part, [end, y]);
                parts.push(core::mem::take(&mut part));
                part.push([start, y]);
            }
        }
        push_distinct(&mut part, [here.lon, here.lat]);
        prev = Some(here);
    }
    parts.push(part);
    parts.retain(|p| p.len() >= 2);
    parts
}

#[allow(clippy::float_cmp, reason = "a repeated point is the same two doubles")]
fn push_distinct(v: &mut Vec<LonLat>, p: LonLat) {
    if v.last() != Some(&p) {
        v.push(p);
    }
}

/// Twice the signed area of a closed ring of nodes in the unwrapped plane, positive when it turns
/// counter-clockwise (the shoelace formula).
fn twice_area(ring: &[Node]) -> f64 {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            a.x() * b.lat - b.x() * a.lat
        })
        .sum()
}

/// Twice the signed area of a closed `[lon, lat]` ring, last point equal to the first: positive
/// when it turns counter-clockwise in the longitude–latitude plane, RFC 7946 §3.1.6's exterior.
#[cfg(test)]
pub(crate) fn twice_signed_area(ring: &[LonLat]) -> f64 {
    ring.windows(2)
        .map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1])
        .sum()
}

/// The region on the left of a closed boundary, as polygons whose rings keep RFC 7946's rules:
/// closed, the exterior counter-clockwise and a hole clockwise in the longitude–latitude plane, no
/// edge across the antimeridian.
///
/// `boundary` lists each point once; the edge from the last back to the first is implied.
pub(crate) fn region(boundary: &[LonLat]) -> Result<Vec<Polygon>, Undrawable> {
    if boundary.len() < 3
        || !boundary
            .iter()
            .all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return Err(Undrawable::Degenerate);
    }
    let mut ring: Vec<Node> = Vec::with_capacity(boundary.len() + 3);
    for &[lon, lat] in boundary {
        let lon = normal_longitude(lon);
        let m = ring.last().map_or(0, |p| p.m + strip_step(p.lon, lon));
        ring.push(Node { lon, lat, m });
    }
    let (first, last) = (ring[0], ring[ring.len() - 1]);
    let winding = last.m + strip_step(last.lon, first.lon) - first.m;
    match winding {
        0 => {
            let a = twice_area(&ring);
            if a > 0.0 {
                cut(ring)
            } else if a < 0.0 {
                complement(&ring)
            } else {
                Err(Undrawable::Degenerate)
            }
        }
        1 | -1 => {
            // East with the region on the left: the north pole; west: the south pole.
            let pole = if winding > 0 { 90.0 } else { -90.0 };
            ring.push(Node {
                lon: first.lon,
                lat: first.lat,
                m: winding,
            });
            ring.push(Node {
                lon: first.lon,
                lat: pole,
                m: winding,
            });
            ring.push(Node {
                lon: first.lon,
                lat: pole,
                m: 0,
            });
            if twice_area(&ring) > 0.0 {
                cut(ring)
            } else {
                Err(Undrawable::Degenerate)
            }
        }
        _ => Err(Undrawable::Degenerate),
    }
}

/// The whole map with the ring, which turns clockwise, as its hole; refused when the hole cannot
/// be shifted inside `(−180, 180)`.
fn complement(ring: &[Node]) -> Result<Vec<Polygon>, Undrawable> {
    let lo = ring.iter().map(|p| p.m).min().unwrap_or(0);
    let hi = ring.iter().map(|p| p.m).max().unwrap_or(0);
    if lo != hi || ring.iter().any(|p| p.lon >= 180.0) {
        return Err(Undrawable::ComplementAcrossAntimeridian);
    }
    let mut hole: Vec<LonLat> = ring.iter().map(|p| [p.lon, p.lat]).collect();
    hole.push(hole[0]);
    let world = vec![
        [-180.0, -90.0],
        [180.0, -90.0],
        [180.0, 90.0],
        [-180.0, 90.0],
        [-180.0, -90.0],
    ];
    Ok(vec![vec![world, hole]])
}

/// One point of a ring being cut: a vertex, or where an edge meets the cut line.
#[derive(Clone, Copy)]
struct Cut {
    node: Node,
    /// `Some(left_to_right)` for a meeting with the line.
    crossing: Option<bool>,
}

/// A counter-clockwise ring in the unwrapped plane cut at every strip boundary it spans, each piece
/// shifted into `[−180, 180]` and closed.
fn cut(ring: Vec<Node>) -> Result<Vec<Polygon>, Undrawable> {
    let lo = ring.iter().map(|p| p.m).min().unwrap_or(0);
    let hi = ring.iter().map(|p| p.m).max().unwrap_or(0);
    let mut out = Vec::new();
    let mut rest = vec![ring];
    for k in lo..hi {
        let mut next = Vec::new();
        for piece in rest {
            for left in side(&piece, k, true)? {
                out.push(left);
            }
            next.extend(side(&piece, k, false)?);
        }
        rest = next;
    }
    out.extend(rest);
    Ok(out
        .into_iter()
        .filter_map(|piece| {
            let strip = piece.iter().map(|p| p.m).max().unwrap_or(0);
            closed(&piece, strip).map(|r| vec![r])
        })
        .collect())
}

/// The piece's ring in `[−180, 180]`: each point shifted by its strip's distance from `strip`,
/// repeated points dropped, closed; `None` if fewer than three distinct points or no area remain.
fn closed(piece: &[Node], strip: i32) -> Option<Vec<LonLat>> {
    let mut r: Vec<LonLat> = Vec::with_capacity(piece.len() + 1);
    for p in piece {
        // A crossing at `180 + 360 k` sits in strip `k`; in strip `k + 1` it is −180. Every other
        // point is in its own strip, where the shift is zero and the longitude is the input's.
        let lon = if p.m == strip {
            p.lon
        } else {
            p.lon + 360.0 * f64::from(p.m - strip)
        };
        push_distinct(&mut r, [lon, p.lat]);
    }
    #[allow(clippy::float_cmp, reason = "a repeated point is the same two doubles")]
    while r.len() > 1 && r.first() == r.last() {
        r.pop();
    }
    if r.len() < 3 {
        return None;
    }
    r.push(r[0]);
    let area: f64 = r
        .windows(2)
        .map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1])
        .sum();
    (area > 0.0).then_some(r)
}

/// The pieces of a counter-clockwise ring on one side of the line `180 + 360 k`: the left side
/// (`m ≤ k`) or the right.
///
/// Where the ring meets the line, the meetings sorted by latitude pair up into the intervals of
/// the line inside the region: a counter-clockwise ring runs east at the bottom of each and west at
/// its top. A piece follows the ring on its side and, at a meeting where the ring leaves, runs along
/// the line to the other end of that interval.
fn side(ring: &[Node], k: i32, left: bool) -> Result<Vec<Vec<Node>>, Undrawable> {
    let c = 180.0 + 360.0 * f64::from(k);
    let is_left = |p: Node| p.m <= k;
    let n = ring.len();
    let mut points: Vec<Cut> = Vec::with_capacity(n + 4);
    let mut meetings: Vec<(f64, f64, usize)> = Vec::new();
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        points.push(Cut {
            node: a,
            crossing: None,
        });
        if is_left(a) != is_left(b) {
            let (l, r) = if is_left(a) { (a, b) } else { (b, a) };
            let (y, slope) = meeting(l, r, c);
            meetings.push((y, slope, points.len()));
            points.push(Cut {
                node: Node {
                    lon: 180.0,
                    lat: y,
                    m: k,
                },
                crossing: Some(is_left(a)),
            });
        }
    }
    if meetings.is_empty() {
        return Ok(if ring.iter().all(|&p| is_left(p) == left) {
            vec![ring.to_vec()]
        } else {
            Vec::new()
        });
    }
    meetings.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(Ordering::Equal)
            .then(a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
    });
    let mut partner = vec![usize::MAX; points.len()];
    for pair in meetings.chunks(2) {
        let [(_, _, bottom), (_, _, top)] = pair else {
            return Err(Undrawable::Degenerate);
        };
        // The bottom of an interval runs east (left to right), its top west.
        if points[*bottom].crossing != Some(true) || points[*top].crossing != Some(false) {
            return Err(Undrawable::Degenerate);
        }
        partner[*bottom] = *top;
        partner[*top] = *bottom;
    }
    let len = points.len();
    let mut seen = vec![false; len];
    let mut pieces = Vec::new();
    for start in 0..len {
        if seen[start] || points[start].crossing.is_some() || is_left(points[start].node) != left {
            continue;
        }
        let mut piece = Vec::new();
        let mut at = start;
        for _ in 0..=2 * len {
            seen[at] = true;
            piece.push(points[at].node);
            at = match points[at].crossing {
                // Leaving this side: along the line to the other end of the interval.
                Some(east) if east == left => {
                    let p = partner[at];
                    seen[p] = true;
                    piece.push(points[p].node);
                    (p + 1) % len
                }
                _ => (at + 1) % len,
            };
            if at == start {
                break;
            }
        }
        if at != start {
            return Err(Undrawable::Degenerate);
        }
        pieces.push(piece);
    }
    Ok(pieces)
}

/// `(cos x, sin x)` through the core's rotation, whose first row is `(cos, sin, 0)`: the `libm`
/// route the workspace's numbers take, not the platform's (`tools/check-platform-libm.py`).
fn cos_sin(x: f64) -> (f64, f64) {
    let r = Mat3::rot3(x).rows[0];
    (r[0], r[1])
}

fn unit(v: Vec3) -> Vec3 {
    v.scale(1.0 / v.norm())
}

/// The boundary of the cap of angular radius `half_angle` about the direction of `centre`, as `n`
/// points counter-clockwise seen from outside, each the point of WGS 84 on the ray from the
/// geocentre through the boundary direction, in geodetic `[lon, lat]` degrees. The first point is
/// due east of the centre. `None` if `centre` has no direction.
pub(crate) fn cap_boundary(centre: Vec3, half_angle: f64, n: usize) -> Option<Vec<LonLat>> {
    let norm = centre.norm();
    if !(norm.is_finite() && norm > 0.0) {
        return None;
    }
    let u = centre.scale(1.0 / norm);
    let z = Vec3::new(0.0, 0.0, 1.0);
    let across = z.cross(u);
    // East and north at the centre; on the polar axis any orthonormal pair serves.
    let east = if across.norm() > 0.0 {
        unit(across)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let north = u.cross(east);
    let (ct, st) = cos_sin(half_angle);
    #[expect(
        clippy::cast_precision_loss,
        reason = "a vertex count is far below 2^53"
    )]
    let step = core::f64::consts::TAU / n as f64;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a vertex index is far below 2^53"
        )]
        let (ca, sa) = cos_sin(step * k as f64);
        let d = u.scale(ct) + (east.scale(ca) + north.scale(sa)).scale(st);
        let (a2, b2) = (
            EQUATORIAL_RADIUS * EQUATORIAL_RADIUS,
            POLAR_RADIUS * POLAR_RADIUS,
        );
        let s = 1.0 / ((d.x * d.x + d.y * d.y) / a2 + d.z * d.z / b2).sqrt();
        let g = itrf_to_geodetic(Position::<Itrf>::new(d.scale(s))).ok()?;
        out.push([g.longitude.degrees(), g.latitude.degrees()]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::float_cmp)]

    use super::{LonLat, Undrawable, normal_longitude, polyline, region, twice_signed_area};

    fn rings(polygons: &[Vec<Vec<LonLat>>]) -> Vec<&Vec<LonLat>> {
        polygons.iter().flatten().collect()
    }

    fn rhr_and_no_crossing(polygons: &[Vec<Vec<LonLat>>]) {
        for p in polygons {
            for (i, r) in p.iter().enumerate() {
                assert!(r.len() >= 4);
                assert_eq!(r.first(), r.last());
                let a = twice_signed_area(r);
                assert!(
                    if i == 0 { a > 0.0 } else { a < 0.0 },
                    "ring {i}: {a} {r:?}"
                );
                for w in r.windows(2) {
                    assert!((-180.0..=180.0).contains(&w[0][0]));
                    let along_pole = w[0][1].abs() == 90.0 && w[1][1] == w[0][1];
                    assert!((w[1][0] - w[0][0]).abs() <= 180.0 || along_pole, "{w:?}");
                }
            }
        }
    }

    /// RFC 7946 §3.1.9's own example: the rectangle from 40° N, 170° E across the antimeridian to
    /// 50° N, 170° W is the two rings the RFC writes, point for point.
    #[test]
    fn the_rfc_rectangle_is_cut_as_the_rfc_cuts_it() {
        let p = region(&[[170.0, 40.0], [-170.0, 40.0], [-170.0, 50.0], [170.0, 50.0]]).unwrap();
        rhr_and_no_crossing(&p);
        assert_eq!(
            p,
            vec![
                vec![vec![
                    [170.0, 40.0],
                    [180.0, 40.0],
                    [180.0, 50.0],
                    [170.0, 50.0],
                    [170.0, 40.0]
                ]],
                vec![vec![
                    [-170.0, 40.0],
                    [-170.0, 50.0],
                    [-180.0, 50.0],
                    [-180.0, 40.0],
                    [-170.0, 40.0]
                ]],
            ]
        );
        // §3.1.9's line from 45° N, 170° E to 45° N, 170° W.
        assert_eq!(
            polyline(&[[170.0, 45.0], [-170.0, 45.0]]),
            vec![
                vec![[170.0, 45.0], [180.0, 45.0]],
                vec![[-180.0, 45.0], [-170.0, 45.0]]
            ]
        );
    }

    /// A track crossing westward meets the antimeridian at the latitude between its samples, as one
    /// crossing eastward does.
    #[test]
    fn a_westward_line_is_cut_between_its_samples() {
        assert_eq!(
            polyline(&[[-170.0, 40.0], [170.0, 50.0]]),
            vec![
                vec![[-170.0, 40.0], [-180.0, 45.0]],
                vec![[180.0, 45.0], [170.0, 50.0]]
            ]
        );
        assert_eq!(
            polyline(&[[170.0, 40.0], [-170.0, 50.0]]),
            vec![
                vec![[170.0, 40.0], [180.0, 45.0]],
                vec![[-180.0, 45.0], [-170.0, 50.0]]
            ]
        );
    }

    /// A ring round the north pole, eastward, is closed along 90° N; westward round the south pole
    /// along 90° S; and either cut at the antimeridian keeps every rule.
    #[test]
    fn a_ring_round_a_pole_is_closed_through_it() {
        let north: Vec<LonLat> = (0..12)
            .map(|i| [f64::from(i) * 30.0 - 165.0, 70.0])
            .collect();
        let p = region(&north).unwrap();
        rhr_and_no_crossing(&p);
        assert!(rings(&p).iter().any(|r| r.iter().any(|q| q[1] == 90.0)));
        let south: Vec<LonLat> = north.iter().rev().map(|q| [q[0], -q[1]]).collect();
        let p = region(&south).unwrap();
        rhr_and_no_crossing(&p);
        assert!(rings(&p).iter().any(|r| r.iter().any(|q| q[1] == -90.0)));
    }

    /// A U open to the east straddling the antimeridian is three pieces: the base west of it, the
    /// two arms east of it. A cut that took the strip's intersection as one ring would join them.
    #[test]
    fn a_concave_region_across_the_antimeridian_splits_into_each_piece() {
        let u = [
            [170.0, 0.0],
            [-170.0, 0.0],
            [-170.0, 2.0],
            [175.0, 2.0],
            [175.0, 8.0],
            [-170.0, 8.0],
            [-170.0, 10.0],
            [170.0, 10.0],
        ];
        let p = region(&u).unwrap();
        rhr_and_no_crossing(&p);
        assert_eq!(p.len(), 3, "{p:?}");
        assert_eq!(p.iter().filter(|q| q[0][0][0] < 0.0).count(), 2);
    }

    /// Reversed, a small square bounds everything but itself: the world with a clockwise hole. Moved
    /// across the antimeridian, that complement is refused, typed.
    #[test]
    fn a_reversed_ring_is_the_complement() {
        let square = [[10.0, 10.0], [10.0, 20.0], [20.0, 20.0], [20.0, 10.0]];
        let p = region(&square).unwrap();
        rhr_and_no_crossing(&p);
        assert_eq!(p[0].len(), 2);
        let across = [[175.0, 10.0], [175.0, 20.0], [-175.0, 20.0], [-175.0, 10.0]];
        assert_eq!(
            region(&across),
            Err(Undrawable::ComplementAcrossAntimeridian)
        );
    }

    #[test]
    fn a_longitude_already_in_range_is_kept_to_the_bit() {
        for lon in [1e-300, -179.999_999_999_999_97, 180.0, 0.0, -0.0] {
            assert_eq!(normal_longitude(lon).to_bits(), lon.to_bits());
        }
        assert_eq!(normal_longitude(-180.0), 180.0);
        assert_eq!(normal_longitude(540.0), 180.0);
        assert_eq!(normal_longitude(-190.0), 170.0);
    }
}
