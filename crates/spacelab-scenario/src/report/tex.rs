//! The report as one LaTeX file: `article`, the figures TikZ code, every number `\slnum{KIND}…`.

use core::fmt::Write as _;

use super::escape::tex as esc;
use super::{Block, Document, Inline};
use crate::export::kind_word;
use crate::results::Kind;
use crate::write::format_real;

/// The preamble. The block after `hyperref` switches off what makes two compilations of one file
/// differ: the trailer `/ID`, the creation and modification dates (which `SOURCE_DATE_EPOCH` would
/// otherwise fix) and pdfTeX's `PTEX.*` keys, in LuaTeX through `\pdfvariable`, in pdfTeX through
/// its own primitives. A table's columns are a share of the line each: `\sltt` lets a line break
/// after each underscore of an identifier such as `SEMI_MAJOR_AXIS_CORRECTION`, and `\slnum` between
/// a number and its unit, so that neither runs into the next column.
const PREAMBLE: &str = r"\documentclass[a4paper,10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2cm]{geometry}
\usepackage{xcolor}
\usepackage{tikz}
\usepackage{longtable}
\usepackage[hidelinks]{hyperref}
\ifdefined\pdfvariable
  \pdfvariable trailerid {}
  \pdfvariable suppressoptionalinfo 1023
\else
  \ifdefined\pdftrailerid
    \pdftrailerid{}
    \pdfinfoomitdate=1
    \pdfsuppressptexinfo=-1
  \fi
\fi
\definecolor{slzone}{HTML}{257DE0}
\definecolor{slfootprint}{HTML}{00B894}
\definecolor{sltrack}{HTML}{F47230}
\definecolor{slstation}{HTML}{191919}
\definecolor{sltarget}{HTML}{6A4CE2}
\definecolor{slrule}{HTML}{D9D9D9}
\definecolor{slmuted}{HTML}{666666}
\DeclareRobustCommand{\sltt}[1]{{\def\_{\textunderscore\allowbreak}\texttt{#1}}}
\newcommand{\slname}[1]{\texttt{#1}}
\newcommand{\slquote}[1]{\emph{#1}}
\newcommand{\slchar}[1]{\textsf{\footnotesize U+#1}}
\newcommand{\slnum}[4]{\texttt{#2}\allowbreak#3 {\footnotesize\color{slmuted}\textsf{#1}#4}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\LTpre}{2pt}
\setlength{\LTpost}{6pt}
\raggedright
";

fn unit(u: Option<&str>) -> String {
    u.map_or_else(String::new, |u| format!("\\,{}", esc(u)))
}

fn number(out: &mut String, v: crate::Value, u: Option<&str>) {
    let params = match v.kind {
        Kind::Exact => String::new(),
        Kind::Enclosure { lower, upper } => format!(
            " [\\texttt{{{}}}, \\texttt{{{}}}]{}",
            format_real(lower),
            format_real(upper),
            unit(u)
        ),
        Kind::Sampled { error } => format!(" $\\pm$ \\texttt{{{}}}{}", format_real(error), unit(u)),
        Kind::Estimate { tolerance } => format!(
            " tolerance \\texttt{{{}}}{}",
            format_real(tolerance),
            unit(u)
        ),
    };
    let _ = write!(
        out,
        "\\slnum{{{}}}{{{}}}{{{}}}{{{params}}}",
        kind_word(v.kind),
        format_real(v.value),
        unit(u)
    );
}

fn inlines(out: &mut String, items: &[Inline]) {
    for i in items {
        match i {
            Inline::Prose(s) => out.push_str(&esc(s)),
            Inline::Name(s) => {
                let _ = write!(out, "\\slname{{{}}}", esc(s));
            }
            Inline::Quote(s) => {
                let _ = write!(out, "\\slquote{{{}}}", esc(s));
            }
            Inline::Code(s) => {
                let _ = write!(out, "\\sltt{{{}}}", esc(s));
            }
            Inline::Link(path) => {
                // A path holds no special character but the anchor's `#`, which `\href` takes
                // escaped; the printed path is escaped like any text.
                let _ = write!(
                    out,
                    "\\href{{{}}}{{\\sltt{{{}}}}}",
                    path.replace('#', "\\#"),
                    esc(path)
                );
            }
            Inline::Number(v, u) => number(out, *v, *u),
            Inline::Break => out.push_str("\\newline "),
        }
    }
}

/// `n` columns of equal width that, with the space between them, fill the line.
fn columns(n: usize) -> String {
    let gaps = 2 * n.saturating_sub(1);
    let mut spec = String::from("@{}");
    for _ in 0..n {
        let _ = write!(
            spec,
            "p{{\\dimexpr(\\linewidth-{gaps}\\tabcolsep)/{n}\\relax}}"
        );
    }
    spec.push_str("@{}");
    spec
}

/// The document as LaTeX.
pub(crate) fn render(doc: &Document) -> String {
    let mut out = String::from(PREAMBLE);
    out.push_str("\\begin{document}\n");
    let _ = writeln!(
        out,
        "{{\\Large\\bfseries \\slname{{{}}}\\par}}\\medskip",
        esc(&doc.title)
    );
    for b in &doc.blocks {
        match b {
            Block::Heading { level, id, text } => {
                if let Some(id) = id {
                    let _ = write!(out, "\\hypertarget{{{}}}{{}}", esc(id));
                }
                out.push_str(if *level <= 2 {
                    "\\section*{"
                } else {
                    "\\subsection*{"
                });
                inlines(&mut out, text);
                out.push_str("}\n");
            }
            Block::Para(items) => {
                inlines(&mut out, items);
                out.push_str("\\par\n");
            }
            Block::Fields(rows) => {
                out.push_str("{\\small\\begin{longtable}{@{}p{0.31\\linewidth}p{\\dimexpr0.69\\linewidth-2\\tabcolsep\\relax}@{}}\n");
                for (label, content) in rows {
                    let _ = write!(out, "\\textbf{{{}}} & ", esc(label));
                    inlines(&mut out, content);
                    out.push_str("\\\\\n");
                }
                out.push_str("\\end{longtable}}\n");
            }
            Block::Table { head, rows } => {
                let _ = writeln!(
                    out,
                    "{{\\small\\begin{{longtable}}{{{}}}",
                    columns(head.len())
                );
                let head: Vec<String> = head
                    .iter()
                    .map(|h| format!("\\textbf{{{}}}", esc(h)))
                    .collect();
                let _ = writeln!(out, "{}\\\\\n\\hline\n\\endhead", head.join(" & "));
                for row in rows {
                    for (i, cell) in row.iter().enumerate() {
                        if i > 0 {
                            out.push_str(" & ");
                        }
                        inlines(&mut out, cell);
                    }
                    out.push_str("\\\\\n");
                }
                out.push_str("\\end{longtable}}\n");
            }
            Block::Figure { figure, caption } => {
                out.push_str("\\begin{center}\n");
                out.push_str(&figure.tikz());
                out.push_str("\\end{center}\n{\\small ");
                inlines(&mut out, caption);
                out.push_str("\\par}\n");
            }
        }
    }
    out.push_str("\\end{document}\n");
    out
}
