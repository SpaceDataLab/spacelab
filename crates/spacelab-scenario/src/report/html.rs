//! The report as one self-contained HTML file.

use core::fmt::Write as _;

use super::escape::html as esc;
use super::{Block, Document, Inline};
use crate::export::kind_word;
use crate::results::Kind;
use crate::write::format_real;

const STYLE: &str = "\
:root{--text:#191919;--muted:#666666;--rule:#d9d9d9}
body{font:15px/1.5 system-ui,sans-serif;color:var(--text);background:#ffffff;max-width:62rem;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem;margin:0 0 .5rem}
h2{font-size:1.25rem;margin:2rem 0 .5rem;border-bottom:1px solid var(--rule)}
h3{font-size:1.05rem;margin:1.2rem 0 .4rem}
table{border-collapse:collapse;margin:.4rem 0 1rem}
th,td{text-align:left;vertical-align:top;padding:.2rem .7rem .2rem 0;border-bottom:1px solid var(--rule)}
table.fields th{font-weight:600;white-space:nowrap}
code,.n,.id{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em}
.k{font-style:normal;font-size:.78em;color:var(--muted)}
.t{font-style:italic}
figure{margin:1rem 0}
figure svg{max-width:100%;height:auto}
figcaption{color:var(--muted);font-size:.9em}
";

fn number(out: &mut String, v: crate::Value, unit: Option<&str>) {
    let u = |out: &mut String| {
        if let Some(u) = unit {
            out.push(' ');
            out.push_str(&esc(u));
        }
    };
    let word = kind_word(v.kind);
    let _ = write!(
        out,
        "<span class=\"n\" data-kind=\"{word}\">{}",
        format_real(v.value)
    );
    u(out);
    let _ = write!(out, " <em class=\"k\">{word}");
    match v.kind {
        Kind::Exact => {}
        Kind::Enclosure { lower, upper } => {
            let _ = write!(out, " [{}, {}]", format_real(lower), format_real(upper));
            u(out);
        }
        Kind::Sampled { error } => {
            let _ = write!(out, " \u{b1} {}", format_real(error));
            u(out);
        }
        Kind::Estimate { tolerance } => {
            let _ = write!(out, " tolerance {}", format_real(tolerance));
            u(out);
        }
    }
    out.push_str("</em></span>");
}

fn inlines(out: &mut String, items: &[Inline]) {
    for i in items {
        match i {
            Inline::Prose(s) => out.push_str(&esc(s)),
            Inline::Name(s) => {
                let _ = write!(out, "<span class=\"id\">{}</span>", esc(s));
            }
            Inline::Quote(s) => {
                let _ = write!(out, "<span class=\"t\">{}</span>", esc(s));
            }
            Inline::Code(s) => {
                let _ = write!(out, "<code>{}</code>", esc(s));
            }
            Inline::Link(path) => {
                let _ = write!(out, "<a href=\"{p}\"><code>{p}</code></a>", p = esc(path));
            }
            Inline::Number(v, unit) => number(out, *v, *unit),
            Inline::Break => out.push_str("<br>"),
        }
    }
}

/// The document as HTML: one element per line where an element holds a row or a block.
pub(crate) fn render(doc: &Document) -> String {
    let mut out = String::from(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n",
    );
    let _ = writeln!(out, "<title>{}</title>", esc(&doc.title));
    let _ = write!(out, "<style>\n{STYLE}</style>\n</head>\n<body>\n<main>\n");
    let _ = writeln!(
        out,
        "<h1><span class=\"id\">{}</span></h1>",
        esc(&doc.title)
    );
    for b in &doc.blocks {
        match b {
            Block::Heading { level, id, text } => {
                let _ = write!(out, "<h{level}");
                if let Some(id) = id {
                    let _ = write!(out, " id=\"{}\"", esc(id));
                }
                out.push('>');
                inlines(&mut out, text);
                let _ = writeln!(out, "</h{level}>");
            }
            Block::Para(items) => {
                out.push_str("<p>");
                inlines(&mut out, items);
                out.push_str("</p>\n");
            }
            Block::Fields(rows) => {
                out.push_str("<table class=\"fields\">\n");
                for (label, content) in rows {
                    let _ = write!(out, "<tr><th>{}</th><td>", esc(label));
                    inlines(&mut out, content);
                    out.push_str("</td></tr>\n");
                }
                out.push_str("</table>\n");
            }
            Block::Table { head, rows } => {
                out.push_str("<table>\n<thead><tr>");
                for h in head {
                    let _ = write!(out, "<th>{}</th>", esc(h));
                }
                out.push_str("</tr></thead>\n<tbody>\n");
                for row in rows {
                    out.push_str("<tr>");
                    for cell in row {
                        out.push_str("<td>");
                        inlines(&mut out, cell);
                        out.push_str("</td>");
                    }
                    out.push_str("</tr>\n");
                }
                out.push_str("</tbody>\n</table>\n");
            }
            Block::Figure { figure, caption } => {
                out.push_str("<figure>\n");
                out.push_str(&figure.svg());
                out.push_str("\n<figcaption>");
                inlines(&mut out, caption);
                out.push_str("</figcaption>\n</figure>\n");
            }
        }
    }
    out.push_str("</main>\n</body>\n</html>\n");
    out
}
