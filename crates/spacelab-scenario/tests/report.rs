//! The report of a study, HTML and LaTeX (plan 18 Ф31.Q).
//!
//! **S2.** The pinned scenario's results text, HTML and LaTeX are byte-identical run to run, through
//! a write and a re-read of the scenario, and to `tests/golden/report_run.results`, `.html` and
//! `.tex`, the build's revision masked. The PDF's own check is `just report-pdf`.
//!
//! **A number without a kind fails.** Each checker reads every number of a file and fails on one
//! that does not stand in a number element carrying its kind; each is shown failing on a planted
//! defect (rule 16). The type has no other place for a number ([`spacelab_scenario::to_html`]).
//!
//! **Escaping.** The pinned scenario's name holds every character HTML or LaTeX gives a meaning to.
//! The HTML checker reads every tag against the elements the report writes and every `&` as a
//! reference; the LaTeX checker finds no unescaped special character and balanced groups. Each is
//! shown failing when the name is written raw (rule 16). The escapers' own property tests are in
//! `src/report/escape.rs`.
//!
//! **Single-satellite failure.** The area the report gives for k-fold coverage after the loss of any
//! one satellite is the area covered more than k times: on every coverage pattern of up to ten
//! satellites, a point keeps k-fold coverage under every single loss exactly when more than k cover
//! it (G1, exhaustive).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::doc_markdown,
    reason = "test code; HTML, LaTeX and TikZ are format names"
)]

use spacelab_scenario::{
    DataFiles, ExportError, Inputs, Refusal, Status, parse_scenario, run, run_with_data, to_html,
    to_tex, write_results, write_scenario,
};

const REPORT_RUN: &str = include_str!("golden/report_run.scn");
const REPORT_RESULTS: &str = include_str!("golden/report_run.results");
const REPORT_HTML: &str = include_str!("golden/report_run.html");
const REPORT_TEX: &str = include_str!("golden/report_run.tex");
/// The feasibility outputs' scenario, whose bytes `tests/feasibility.rs` pins.
const FEASIBILITY_RUN: &str = include_str!("golden/feasibility_run.scn");
/// The catalogue its collision exposure reads.
const FEASIBILITY_CATALOGUE: &[u8] = include_bytes!("golden/feasibility_catalogue.tle");

// ── Helpers ─────────────────────────────────────────────────────────────────────────────────────

/// The value of the build's revision and tree masked: in the results text the two lines; in the
/// HTML and the LaTeX the content of the first identifier on the record's two rows.
fn masked(text: &str) -> String {
    text.lines()
        .map(|l| {
            if l.starts_with("LIBRARY_REVISION = ") {
                "LIBRARY_REVISION = *".to_owned()
            } else if l.starts_with("LIBRARY_TREE = ") {
                "LIBRARY_TREE = *".to_owned()
            } else if l.starts_with("<tr><th>Library revision</th>")
                || l.starts_with("<tr><th>Library tree</th>")
            {
                mask_between(l, "<code>", "</code>")
            } else if l.starts_with("\\textbf{Library revision} & ")
                || l.starts_with("\\textbf{Library tree} & ")
            {
                mask_between(l, "\\sltt{", "}")
            } else {
                l.to_owned()
            }
        })
        .map(|l| l + "\n")
        .collect()
}

fn mask_between(line: &str, open: &str, close: &str) -> String {
    let start = line.find(open).unwrap() + open.len();
    let end = start + line[start..].find(close).unwrap();
    format!("{}*{}", &line[..start], &line[end..])
}

fn assert_pinned(text: &str, golden: &str, name: &str) {
    let text = masked(text);
    if text != golden {
        let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
        std::fs::write(&path, &text).unwrap();
        panic!("the output differs from tests/golden/{name}; this run's is in {path}");
    }
}

fn pinned() -> (String, String, String) {
    let s = parse_scenario(REPORT_RUN).unwrap();
    let study = run(&s).unwrap();
    (
        write_results(&study),
        to_html(&s, &study).unwrap(),
        to_tex(&s, &study).unwrap(),
    )
}

/// `text` with every element `open … close` removed, `close` the first after `open`; each removed
/// element's content handed to `each`.
fn cut(text: &str, open: &str, close: &str, mut each: impl FnMut(&str)) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(open) {
        out.push_str(&rest[..at]);
        let after = &rest[at + open.len()..];
        let end = after.find(close).expect("an element is closed");
        each(&after[..end]);
        rest = &after[end + close.len()..];
    }
    out.push_str(rest);
    out
}

/// The tokens of `text` that are numbers: maximal runs of letters, digits and `_ . + -` that hold
/// a digit and read as a double.
fn numeric_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || "_.+-".contains(c)))
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()) && t.parse::<f64>().is_ok())
        .map(str::to_owned)
        .collect()
}

const KINDS: [&str; 4] = ["EXACT", "ENCLOSURE", "SAMPLED", "ESTIMATE"];

/// The HTML's numbers that stand outside a number element with its kind, and the count of number
/// elements. A number element is `<span class="n" data-kind="K">value … <em class="k">K …</em>`;
/// names, identifiers, quoted sentences and the drawings are not numbers of the study.
fn html_numbers_without_kind(html: &str) -> (Vec<String>, usize) {
    let body = &html[html.find("<body>").unwrap()..];
    let body = cut(body, "<svg ", "</svg>", |_| {});
    let mut bad = Vec::new();
    let mut count = 0;
    let body = cut(
        &body,
        "<span class=\"n\" data-kind=\"",
        "</span>",
        |inner| {
            count += 1;
            let (kind, rest) = inner.split_once("\">").unwrap();
            let value = rest.split(' ').next().unwrap();
            let tagged = rest.contains(&format!("<em class=\"k\">{kind}"));
            if !(KINDS.contains(&kind) && tagged && value.parse::<f64>().is_ok()) {
                bad.push(inner.to_owned());
            }
        },
    );
    let body = cut(&body, "<code>", "</code>", |_| {});
    let body = cut(&body, "<span class=\"id\">", "</span>", |_| {});
    let body = cut(&body, "<span class=\"t\">", "</span>", |_| {});
    // A tag separates words: `<th>…256</th><td>42` is two tokens.
    let text = cut(&body.replace('<', " <"), "<", ">", |_| {});
    // References are markup too: `&#39;` is an apostrophe, not the number 39.
    let text = [
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&amp;", "&"),
    ]
    .iter()
    .fold(text, |t, (reference, c)| t.replace(reference, c));
    bad.extend(numeric_tokens(&text));
    (bad, count)
}

/// `s` from just after an opening `{` to its matching `}`: the group's content and what follows.
fn group(s: &str) -> (&str, &str) {
    let mut depth = 1;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return (&s[..i], &s[i + 1..]);
                }
            }
            _ => {}
        }
    }
    panic!("an unclosed group");
}

/// `text` with every `command` and its `n` arguments removed, the arguments handed to `each`.
fn cut_command(text: &str, command: &str, n: usize, mut each: impl FnMut(&[&str])) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(command) {
        out.push_str(&rest[..at]);
        let mut after = &rest[at + command.len()..];
        let mut args = Vec::new();
        for _ in 0..n {
            after = after.strip_prefix('{').expect("an argument");
            let (arg, next) = group(after);
            args.push(arg);
            after = next;
        }
        each(&args);
        rest = after;
    }
    out.push_str(rest);
    out
}

/// The LaTeX's numbers outside `\slnum{K}{value}{unit}{parameters}`, and the count of `\slnum`.
fn tex_numbers_without_kind(tex: &str) -> (Vec<String>, usize) {
    let body = &tex[tex.find("\\begin{document}").unwrap()..];
    let body = cut(body, "\\begin{tikzpicture}", "\\end{tikzpicture}", |_| {});
    let mut bad = Vec::new();
    let mut count = 0;
    let body = cut_command(&body, "\\slnum", 4, |a| {
        count += 1;
        if !(KINDS.contains(&a[0]) && a[1].parse::<f64>().is_ok()) {
            bad.push(a.join("|"));
        }
    });
    let mut body = body;
    for (command, n) in [
        ("\\sltt", 1),
        ("\\slname", 1),
        ("\\slquote", 1),
        ("\\hypertarget", 2),
        ("\\href", 1),
        ("\\begin{longtable}", 1),
    ] {
        body = cut_command(&body, command, n, |_| {});
    }
    // `-{}` is the escape of `-` (`src/report/escape.rs`): one token, as the text prints it.
    bad.extend(numeric_tokens(&body.replace("-{}", "-")));
    (bad, count)
}

/// The elements the HTML report writes; a void element closes itself.
const ELEMENTS: &[&str] = &[
    "html",
    "head",
    "meta",
    "title",
    "style",
    "body",
    "main",
    "h1",
    "h2",
    "h3",
    "p",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
    "span",
    "em",
    "code",
    "a",
    "br",
    "figure",
    "figcaption",
    "svg",
    "rect",
    "line",
    "path",
    "polyline",
    "circle",
    "text",
];
const VOID: &[&str] = &["meta", "br"];

/// What is wrong with the HTML's markup: a tag the report does not write, a close that does not
/// match its open, an element left open, a `<` or `>` in text, an `&` that opens no reference, or
/// an attribute value that is not quoted.
fn html_markup_problems(html: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let rest = html.strip_prefix("<!DOCTYPE html>\n").unwrap_or_else(|| {
        problems.push("no doctype".into());
        html
    });
    let mut stack: Vec<String> = Vec::new();
    let mut i = 0;
    let b = rest.as_bytes();
    let text_ok = |t: &str, problems: &mut Vec<String>| {
        if t.contains('>') {
            problems.push(format!("a > in text: {t}"));
        }
        let mut s = t;
        while let Some(at) = s.find('&') {
            let after = &s[at + 1..];
            let end = after.find(';').unwrap_or(usize::MAX);
            let name = after.get(..end).unwrap_or("");
            let ok = ["amp", "lt", "gt", "quot", "#39"].contains(&name)
                || name
                    .strip_prefix("#x")
                    .is_some_and(|h| !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit()));
            if !ok {
                problems.push(format!("an & that opens no reference: {}", &s[at..]));
                break;
            }
            s = &after[end + 1..];
        }
    };
    while i < b.len() {
        let next = rest[i..].find('<').map_or(rest.len(), |k| i + k);
        text_ok(&rest[i..next], &mut problems);
        if next == rest.len() {
            break;
        }
        let close = rest[next..].find('>').map(|k| next + k);
        let Some(close) = close else {
            problems.push("a < that opens no tag".into());
            break;
        };
        let tag = &rest[next + 1..close];
        if tag.contains('<') {
            problems.push(format!("a < inside a tag: {tag}"));
        }
        let (closing, tag) = tag.strip_prefix('/').map_or((false, tag), |t| (true, t));
        let self_closing = tag.ends_with('/');
        let name: String = tag
            .chars()
            .take_while(char::is_ascii_alphanumeric)
            .collect();
        if !ELEMENTS.contains(&name.as_str()) {
            problems.push(format!("an element the report does not write: <{tag}>"));
        }
        // Attributes: `name="value"` pairs, each value free of quotes.
        let attrs = tag[name.len()..].trim_end_matches('/').trim();
        let mut a = attrs;
        while !a.is_empty() {
            let Some((key, value)) = a.split_once("=\"") else {
                problems.push(format!("an unquoted attribute: {attrs}"));
                break;
            };
            if !key
                .trim()
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-')
            {
                problems.push(format!("an attribute name: {key}"));
            }
            let Some(end) = value.find('"') else {
                problems.push(format!("an unclosed attribute: {attrs}"));
                break;
            };
            text_ok(&value[..end], &mut problems);
            a = value[end + 1..].trim_start();
        }
        if closing {
            if stack.pop().as_deref() != Some(name.as_str()) {
                problems.push(format!("</{name}> closes another element"));
            }
        } else if !self_closing && !VOID.contains(&name.as_str()) {
            stack.push(name.clone());
        }
        i = close + 1;
        // The style sheet is raw text up to its close.
        if name == "style" && !closing {
            let end = rest[i..].find("</style>").map_or(rest.len(), |k| i + k);
            i = end;
        }
    }
    if !stack.is_empty() {
        problems.push(format!("left open: {stack:?}"));
    }
    problems
}

/// What is wrong with the LaTeX body outside link targets: an unescaped `%`, `#`, `^`, `_` or `~`, an odd count of
/// unescaped `$`, or a group that closes before it opens or never closes.
fn tex_markup_problems(tex: &str) -> Vec<String> {
    let body = &tex[tex.find("\\begin{document}").unwrap()..];
    // A link's target is a URL, which `hyperref` reads as it stands.
    let body = &cut_command(body, "\\href", 1, |_| {});
    let mut problems = Vec::new();
    let mut depth: i64 = 0;
    let mut dollars = 0;
    let mut escaped = false;
    for (line_no, line) in body.lines().enumerate() {
        for c in line.chars() {
            if escaped {
                escaped = false;
                continue;
            }
            match c {
                '\\' => escaped = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth < 0 {
                        problems.push(format!("line {line_no}: a group closed before it opened"));
                        depth = 0;
                    }
                }
                '$' => dollars += 1,
                '%' | '#' | '^' | '_' | '~' => {
                    problems.push(format!("line {line_no}: an unescaped {c}"));
                }
                _ => {}
            }
        }
        escaped = false;
    }
    if depth != 0 {
        problems.push(format!("{depth} groups left open"));
    }
    if dollars % 2 != 0 {
        problems.push("an odd count of $".into());
    }
    problems
}

// ── S2 ──────────────────────────────────────────────────────────────────────────────────────────

/// The same scenario gives the same results, HTML and LaTeX bytes on every run, through a write
/// and a re-read of the scenario too, and they are the pinned files'.
#[test]
fn the_same_scenario_gives_the_same_bytes() {
    let (results, html, tex) = pinned();
    let s = parse_scenario(&write_scenario(&parse_scenario(REPORT_RUN).unwrap())).unwrap();
    let study = run(&s).unwrap();
    assert_eq!(results, write_results(&study));
    assert_eq!(html, to_html(&s, &study).unwrap());
    assert_eq!(tex, to_tex(&s, &study).unwrap());
    assert_pinned(&results, REPORT_RESULTS, "report_run.results");
    assert_pinned(&html, REPORT_HTML, "report_run.html");
    assert_pinned(&tex, REPORT_TEX, "report_run.tex");
}

/// A study of another scenario is refused, as the exports refuse it.
#[test]
fn a_report_of_another_scenario_is_refused() {
    let s = parse_scenario(REPORT_RUN).unwrap();
    let study = run(&s).unwrap();
    let mut other = s.clone();
    other.duration_s = 1201.0;
    assert_eq!(to_html(&other, &study), Err(ExportError::ScenarioMismatch));
    assert_eq!(to_tex(&other, &study), Err(ExportError::ScenarioMismatch));
}

// ── Kinds ───────────────────────────────────────────────────────────────────────────────────────

/// Every number of both files stands in a number element with its kind; the pinned files hold the
/// same count in each. The checkers fail on a planted kindless number, a kind word replaced, and a
/// number element stripped of its kind (rule 16).
#[test]
fn every_number_in_the_report_carries_its_kind() {
    let (_, html, tex) = pinned();
    let (bad, html_count) = html_numbers_without_kind(&html);
    assert!(bad.is_empty(), "{bad:?}");
    let (bad, tex_count) = tex_numbers_without_kind(&tex);
    assert!(bad.is_empty(), "{bad:?}");
    assert_eq!(html_count, tex_count);
    // The results text's 490 number lines (11 for each of the long-run coverage's 9 pairs); the 3 k
    // labels its `AREA_AT_LEAST` lines carry; the 2 rows of k and area after one loss; the 18 step
    // numbers of the contact plan's tables (3 per pair); the scenario's 17 inputs (the duration, 4
    // per ground point, 2 per zone); the 16 request parameters (3, and the contact plan's 5 and its
    // 4 steps of 2); and the 2 figure captions' numbers.
    assert_eq!(html_count, 490 + 3 + 2 * 2 + 18 + 17 + 16 + 2);

    let planted = html.replacen("<td>", "<td>42 ", 1);
    assert_eq!(html_numbers_without_kind(&planted).0, vec!["42"]);
    let planted = html.replacen("data-kind=\"SAMPLED\"", "data-kind=\"ROUGH\"", 1);
    assert_eq!(html_numbers_without_kind(&planted).0.len(), 1);
    let planted = html.replacen("<span class=\"n\" data-kind=\"EXACT\">", "<span>", 1);
    assert_ne!(html_numbers_without_kind(&planted).0, Vec::<String>::new());

    let planted = tex.replacen("\\par\n", " 7.5\\par\n", 1);
    assert_eq!(tex_numbers_without_kind(&planted).0, vec!["7.5"]);
    let planted = tex.replacen("\\slnum{SAMPLED}", "\\slnum{ROUGH}", 1);
    assert_eq!(tex_numbers_without_kind(&planted).0.len(), 1);
    let planted = tex.replacen("\\slnum{EXACT}", "\\sl{EXACT}", 1);
    assert_ne!(tex_numbers_without_kind(&planted).0, Vec::<String>::new());
}

/// Every output appears under its id with its status, the one not computed yet and a refused one
/// included; each refused or unsupported output says it has no numbers.
#[test]
fn every_output_is_shown_with_its_status() {
    let s = parse_scenario(REPORT_RUN).unwrap();
    let study = run(&s).unwrap();
    let html = to_html(&s, &study).unwrap();
    let tex = to_tex(&s, &study).unwrap();
    for (k, o) in study.outputs.iter().enumerate() {
        let id = format!("output/{}", k + 1);
        assert!(html.contains(&format!(
            "<h2 id=\"output-{}\"><code>{id}</code> <code>{}</code></h2>",
            k + 1,
            o.request.keyword()
        )));
        assert!(tex.contains(&format!(
            "\\section*{{\\sltt{{{id}}} \\sltt{{{}}}}}",
            spacelab_scenario_keyword_tex(o.request.keyword())
        )));
    }
    assert!(matches!(
        study.outputs.last().unwrap().status,
        Status::NotYetSupported { .. }
    ));
    assert!(html.contains("<code>NOT_YET_SUPPORTED</code>"));
    assert_eq!(
        html.matches("<h2 id=\"output-").count(),
        study.outputs.len()
    );

    // A Walker shell of one satellite: the minimum separation is refused, and says where.
    let mut one = s.clone();
    one.walkers[0].planes = 1;
    let study = run(&one).unwrap();
    let k = study
        .outputs
        .iter()
        .position(|o| matches!(o.status, Status::Refused { .. }))
        .unwrap();
    let html = to_html(&one, &study).unwrap();
    let section = &html[html.find(&format!("id=\"output-{}\"", k + 1)).unwrap()..];
    let section = &section[..section.find("<h2 id=").unwrap_or(section.len())];
    assert!(section.contains("<code>REFUSED</code>"));
    assert!(section.contains("<code>NO_PAIR</code>, Walker shell index <span class=\"n\" data-kind=\"EXACT\">0 <em class=\"k\">EXACT</em></span>"));
    assert!(section.contains("this output has no numbers"));
    assert_eq!(html_numbers_without_kind(&html).0, Vec::<String>::new());
    assert_eq!(
        tex_numbers_without_kind(&to_tex(&one, &study).unwrap()).0,
        Vec::<String>::new()
    );
}

/// The feasibility outputs' report passes the same checkers: every number in a number element with
/// its kind, the same count in both files, the markup clean; and so does each refusal those outputs
/// add, planted in its first output.
#[test]
fn the_feasibility_report_carries_every_kind() {
    let s = parse_scenario(FEASIBILITY_RUN).unwrap();
    let data = DataFiles {
        space_weather: None,
        catalogue: Some(FEASIBILITY_CATALOGUE),
    };
    let study = run_with_data(&s, &Inputs::default(), &data).unwrap();
    let check = |study: &spacelab_scenario::Study| {
        let html = to_html(&s, study).unwrap();
        let tex = to_tex(&s, study).unwrap();
        let (bad, html_count) = html_numbers_without_kind(&html);
        assert!(bad.is_empty(), "{bad:?}");
        let (bad, tex_count) = tex_numbers_without_kind(&tex);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(html_count, tex_count);
        assert_eq!(html_markup_problems(&html), Vec::<String>::new());
        assert_eq!(tex_markup_problems(&tex), Vec::<String>::new());
        (html, html_count)
    };
    // The results text's 492 number lines; the duration; the 2 request parameters of the beta
    // angle and the eclipse, the power budget's 14 (three normal components and 11 numbers), the
    // thermal balance's 17 (three normal components, 6 numbers and 4 per case), the Δv budget's
    // capacity, the optical and SAR designs' 16 and 14, the collision exposure's 10 (7 numbers and
    // 3 fluxes) and the lifetime screening's 18 (6 elements, 2 drag terms, 4 cycle terms, the
    // starts, 4 times and the conformal radius); the Δv items' 44 inputs (33 parameters and 11
    // margins); the map caption's graticule (no window was computed, so there is no timeline).
    assert_eq!(
        check(&study).1,
        492 + 1 + 2 + 14 + 17 + 1 + 16 + 14 + 10 + 18 + 44 + 1
    );
    let Status::Done { evidence, .. } = study.outputs[0].status else {
        panic!("{:?}", study.outputs[0].status);
    };
    for (refusal, shown) in [
        (
            Refusal::NotCircular { satellite: 1 },
            "<code>NOT_CIRCULAR</code>, satellite index <span class=\"n\" data-kind=\"EXACT\">1 <em class=\"k\">EXACT</em></span>",
        ),
        (
            Refusal::SunSpan { at_s: 1.5 },
            "<code>SUN_SPAN</code> at <span class=\"n\" data-kind=\"EXACT\">1.5 s <em class=\"k\">EXACT</em></span>",
        ),
        (
            Refusal::SpaceWeather { at_s: 1.5 },
            "<code>SPACE_WEATHER</code> at <span class=\"n\" data-kind=\"EXACT\">1.5 s <em class=\"k\">EXACT</em></span>",
        ),
        (
            Refusal::Domain {
                index: 2,
                quantity: "BAD_RADIUS",
            },
            "<code>DOMAIN</code>, index <span class=\"n\" data-kind=\"EXACT\">2 <em class=\"k\">EXACT</em></span>, quantity <code>BAD_RADIUS</code>",
        ),
        (
            Refusal::NoConvergence { index: 1 },
            "<code>NO_CONVERGENCE</code>, index <span class=\"n\" data-kind=\"EXACT\">1 <em class=\"k\">EXACT</em></span>",
        ),
        (
            Refusal::BeyondLimb {
                satellite: 2,
                look_angle_rad: 1.5,
                limb_rad: 1.25,
            },
            "<code>BEYOND_LIMB</code>, satellite index <span class=\"n\" data-kind=\"EXACT\">2 <em class=\"k\">EXACT</em></span>, look angle <span class=\"n\" data-kind=\"EXACT\">1.5 rad <em class=\"k\">EXACT</em></span>, limb <span class=\"n\" data-kind=\"EXACT\">1.25 rad <em class=\"k\">EXACT</em></span>",
        ),
        (Refusal::NoSignal, "<code>NO_SIGNAL</code>"),
    ] {
        let mut refused = study.clone();
        refused.outputs[0].status = Status::Refused { evidence, refusal };
        let (html, _) = check(&refused);
        assert!(html.contains(shown), "{refusal:?}");
    }
}

/// A keyword as the LaTeX writes it: `_` escaped.
fn spacelab_scenario_keyword_tex(k: &str) -> String {
    k.replace('_', "\\_")
}

/// The whole record is shown: each field of the results header has its row.
#[test]
fn the_record_is_shown_whole() {
    let (results, html, _) = pinned();
    for key in [
        "SCENARIO_SHA256",
        "LIBRARY_VERSION",
        "LIBRARY_REVISION",
        "LIBRARY_TREE",
        "EPOCH_UTC",
        "LEAP_SECONDS_UPDATED",
        "LEAP_SECONDS_EXPIRES",
        "EARTH_ORIENTATION",
        "INTEGRATOR_REASON",
    ] {
        let line = results
            .lines()
            .find(|l| l.starts_with(&format!("{key} = ")))
            .unwrap();
        let value = line.split_once(" = ").unwrap().1;
        assert!(html.contains(&value.replace('\'', "&#39;")), "{key}");
    }
}

/// What the report links to exists: each gate a file of the repository, each limitation an anchor
/// of `docs/limitations.md` found once. The checker fails on a planted defect (rule 16).
#[test]
fn every_link_resolves() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/limitations.md")).unwrap();
    let broken = |html: &str| -> Vec<String> {
        let mut bad = Vec::new();
        cut(html, "<a href=\"", "\"", |href| {
            let ok = match href.split_once('#') {
                Some((path, id)) => {
                    path == "docs/limitations.md"
                        && doc.matches(&format!("<a id=\"{id}\"></a>")).count() == 1
                }
                None => root.join(href).is_file(),
            };
            if !ok {
                bad.push(href.to_owned());
            }
        });
        bad
    };
    let (_, html, _) = pinned();
    assert_eq!(broken(&html), Vec::<String>::new());
    // 50, and the long-run coverage's 8 gates and 3 limitation rows.
    assert_eq!(html.matches("<a href=\"").count(), 50 + 11);
    let planted = html
        .replacen("#lim-refraction", "#lim-no-such-row", 1)
        .replacen(
            "derivations/step_bound.mac\"",
            "derivations/no_such.mac\"",
            1,
        );
    assert_eq!(broken(&planted).len(), 2);
}

/// The HTML loads nothing from elsewhere: no script, style sheet, font, image or frame.
#[test]
fn the_html_is_self_contained() {
    let (_, html, _) = pinned();
    for needle in [
        "<script", "<link", "<img", "<iframe", "@import", "url(", " src=", "http://", "https://",
    ] {
        let allowed = usize::from(needle == "http://")
            * html
                .matches("<svg xmlns=\"http://www.w3.org/2000/svg\"")
                .count();
        assert_eq!(html.matches(needle).count(), allowed, "{needle}");
    }
}

// ── Escaping ────────────────────────────────────────────────────────────────────────────────────

/// The scenario's name, every special character of both formats, is escaped in both: the markup
/// checkers find nothing. Written raw — the planted defect — it is caught by each.
#[test]
fn the_scenario_name_is_escaped_in_both_files() {
    let (_, html, tex) = pinned();
    assert_eq!(html_markup_problems(&html), Vec::<String>::new());
    assert_eq!(tex_markup_problems(&tex), Vec::<String>::new());
    let name = parse_scenario(REPORT_RUN).unwrap().name;
    let escaped_html = "Report &lt;one pass&gt; &amp; a &quot;Walker&quot; pair: 100% #1 {x} $5 ~ ^ _ \\ &#39;q&#39; `g` -- end";
    assert_eq!(html.matches(escaped_html).count(), 3); // the title, the heading, the scenario row
    let raw = html.replace(escaped_html, &name);
    assert_ne!(html_markup_problems(&raw), Vec::<String>::new());
    for c in ["<", "&"] {
        let one = html.replacen("&lt;one pass&gt;", &format!("{c}one pass"), 1);
        assert_ne!(html_markup_problems(&one), Vec::<String>::new(), "{c}");
    }

    let escaped_tex = r"Report \textless{}one pass\textgreater{} \& a \textquotedbl{}Walker\textquotedbl{} pair: 100\% \#1 \{x\} \$5 \textasciitilde{} \textasciicircum{} \_ \textbackslash{} \textquotesingle{}q\textquotesingle{} \textasciigrave{}g\textasciigrave{} -{}-{} end";
    assert_eq!(tex.matches(escaped_tex).count(), 2); // the title, the scenario row
    let raw = tex.replace(escaped_tex, &name);
    assert_ne!(tex_markup_problems(&raw), Vec::<String>::new());
    let one = tex.replacen(r"100\%", "100%", 1);
    assert_eq!(tex_markup_problems(&one).len(), 1);
}

// ── Single-satellite failure ────────────────────────────────────────────────────────────────────

/// (G1) Exhaustive: for every set of `n ≤ 10` satellites covering a point and every `k`, the point
/// keeps at least `k`-fold coverage after the loss of any one satellite exactly when more than `k`
/// cover it. The report's row for `k` is the study's area covered at least `k + 1` times.
#[test]
fn single_failure_coverage_is_the_next_fold() {
    for n in 1..=10_u32 {
        for pattern in 0_u32..(1 << n) {
            let m = pattern.count_ones();
            let worst = (0..n)
                .map(|j| (pattern & !(1 << j)).count_ones())
                .min()
                .unwrap();
            for k in 1..=n {
                assert_eq!(worst >= k, m > k, "n {n}, pattern {pattern:b}, k {k}");
            }
        }
    }
    let s = parse_scenario(REPORT_RUN).unwrap();
    let study = run(&s).unwrap();
    let html = to_html(&s, &study).unwrap();
    let after = &html[html.find("After the loss of any one satellite").unwrap()..];
    let table = &after[..after.find("</table>").unwrap()];
    let coverage = study
        .outputs
        .iter()
        .find_map(|o| match &o.status {
            Status::Done {
                payload: spacelab_scenario::Payload::KfoldCoverage(c),
                ..
            } => Some(c),
            _ => None,
        })
        .unwrap();
    let rows: Vec<&str> = table
        .lines()
        .filter(|l| l.starts_with("<tr><td>"))
        .collect();
    assert_eq!(rows.len(), coverage.at_least_sr.len() - 1);
    for (k, row) in rows.iter().enumerate() {
        let area = coverage.at_least_sr[k + 1];
        assert!(row.contains(&format!(
            ">{} sr <em class=\"k\">ENCLOSURE",
            spacelab_scenario::format_real(area.value)
        )));
    }
}
