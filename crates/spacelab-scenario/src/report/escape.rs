//! Text from a scenario or a study made safe for HTML and for LaTeX: a trust boundary.
//!
//! A scenario can come from a third party, and its free text (the study's name, a comment) may hold
//! any character a KVN line holds. Each escaper is lossless: [`html`] and [`tex`] map every string
//! to markup whose decoding is the string again, character for character, and which opens nothing
//! it does not close (the property tests below, with a planted defect each, rule 16).

use core::fmt::Write as _;

/// `s` as HTML text or attribute value: the five characters with a meaning in markup as entities,
/// and every control character as a numeric reference, so that none reaches a browser raw.
pub(crate) fn html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c if c.is_control() => {
                let _ = write!(out, "&#x{:X};", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

/// `s` as LaTeX text: the ten special characters `# $ % & ~ _ ^ \ { }` as the commands that print
/// them; `<`, `>`, `"`, `'` and the grave accent as the commands that print them in T1, and `-`
/// followed by `{}`, so that no ligature turns them into other glyphs; every other character outside printable ASCII (a
/// control character, or any letter `pdflatex` has no glyph for) as `\slchar{XXXX}`, its code point
/// in hexadecimal, which the preamble prints as `U+XXXX`.
pub(crate) fn tex(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '#' => out.push_str("\\#"),
            '$' => out.push_str("\\$"),
            '%' => out.push_str("\\%"),
            '&' => out.push_str("\\&"),
            '_' => out.push_str("\\_"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            '\\' => out.push_str("\\textbackslash{}"),
            '<' => out.push_str("\\textless{}"),
            '>' => out.push_str("\\textgreater{}"),
            '"' => out.push_str("\\textquotedbl{}"),
            '\'' => out.push_str("\\textquotesingle{}"),
            '`' => out.push_str("\\textasciigrave{}"),
            '-' => out.push_str("-{}"),
            ' '..='~' => out.push(c),
            c => {
                let _ = write!(out, "\\slchar{{{:04X}}}", u32::from(c));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{html, tex};
    use proptest::prelude::*;

    /// The HTML text `t` decoded, or `None` where it holds a `<` or `>`, or an `&` that does not
    /// open one of the references [`html`] writes: what a browser would read as markup.
    fn html_decode(t: &str) -> Option<String> {
        let mut out = String::new();
        let mut rest = t;
        while let Some(c) = rest.chars().next() {
            match c {
                '<' | '>' | '"' | '\'' => return None,
                '&' => {
                    let end = rest.find(';')?;
                    let name = &rest[1..end];
                    out.push(match name {
                        "amp" => '&',
                        "lt" => '<',
                        "gt" => '>',
                        "quot" => '"',
                        "#39" => '\'',
                        _ => {
                            let hex = name.strip_prefix("#x")?;
                            char::from_u32(u32::from_str_radix(hex, 16).ok()?)?
                        }
                    });
                    rest = &rest[end + 1..];
                    continue;
                }
                c => out.push(c),
            }
            rest = &rest[c.len_utf8()..];
        }
        Some(out)
    }

    /// The commands [`tex`] writes, each with the character it prints.
    const TEX_COMMANDS: &[(&str, char)] = &[
        ("\\#", '#'),
        ("\\$", '$'),
        ("\\%", '%'),
        ("\\&", '&'),
        ("\\_", '_'),
        ("\\{", '{'),
        ("\\}", '}'),
        ("\\textasciitilde{}", '~'),
        ("\\textasciicircum{}", '^'),
        ("\\textbackslash{}", '\\'),
        ("\\textless{}", '<'),
        ("\\textgreater{}", '>'),
        ("\\textquotedbl{}", '"'),
        ("\\textquotesingle{}", '\''),
        ("\\textasciigrave{}", '`'),
        ("-{}", '-'),
    ];

    /// The LaTeX text `t` decoded, or `None` where it holds a special character that is not part
    /// of a command [`tex`] writes — an unescaped `%` ends the line for TeX, a lone `{` or `}`
    /// unbalances the group, `#`, `$`, `&`, `^`, `_` and `~` mean something — or a bare `-`.
    fn tex_decode(t: &str) -> Option<String> {
        let mut out = String::new();
        let mut rest = t;
        'scan: while let Some(c) = rest.chars().next() {
            for (command, printed) in TEX_COMMANDS {
                if let Some(after) = rest.strip_prefix(command) {
                    out.push(*printed);
                    rest = after;
                    continue 'scan;
                }
            }
            if let Some(after) = rest.strip_prefix("\\slchar{") {
                let end = after.find('}')?;
                let code = u32::from_str_radix(&after[..end], 16).ok()?;
                // A printable ASCII character is never written as its code point.
                if (0x20..0x7f).contains(&code) {
                    return None;
                }
                out.push(char::from_u32(code)?);
                rest = &after[end + 1..];
                continue;
            }
            if "#$%&~_^\\{}<>\"'`-".contains(c) || !(' '..='~').contains(&c) {
                return None;
            }
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
        Some(out)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2048))]

        /// Any string, every Unicode scalar value allowed, comes back from its HTML and its LaTeX
        /// to the character, and neither holds markup of its own: decoding after escaping is the
        /// identity (G1).
        #[test]
        fn any_string_survives_both_escapers(s in any::<String>()) {
            prop_assert_eq!(html_decode(&html(&s)), Some(s.clone()));
            prop_assert_eq!(tex_decode(&tex(&s)), Some(s));
        }

        /// The same over the characters that matter, drawn often enough to meet each other.
        #[test]
        fn the_special_characters_survive_both_escapers(
            s in "[#$%&~_^\\\\{}<>\"'`\\- a-z0-9\u{0}\u{1}\u{7f}\u{85}\u{e9}\u{3c0}\u{1f600}]{0,40}"
        ) {
            prop_assert_eq!(html_decode(&html(&s)), Some(s.clone()));
            prop_assert_eq!(tex_decode(&tex(&s)), Some(s));
        }
    }

    /// Rule 16: each decoder refuses what an escaper that forgot one character would write.
    #[test]
    fn a_forgotten_character_is_caught() {
        let forgot = |s: &str, c: char| -> String {
            s.chars()
                .map(|x| {
                    if x == c {
                        x.to_string()
                    } else {
                        html(&x.to_string())
                    }
                })
                .collect()
        };
        for c in ['<', '&', '>', '"', '\''] {
            assert_eq!(html_decode(&forgot("a<b&c>d\"e'f", c)), None, "{c}");
        }
        let forgot_tex = |s: &str, c: char| -> String {
            s.chars()
                .map(|x| {
                    if x == c {
                        x.to_string()
                    } else {
                        tex(&x.to_string())
                    }
                })
                .collect()
        };
        for c in "#$%&~_^\\{}<>\"'`-".chars() {
            assert_eq!(
                tex_decode(&forgot_tex("a#$%&~_^\\{}<>\"'`-z", c)),
                None,
                "{c}"
            );
        }
        // Each escaper as written passes the same strings.
        assert_eq!(
            html(r#"<a href="x">&'"#),
            "&lt;a href=&quot;x&quot;&gt;&amp;&#39;"
        );
        assert_eq!(tex("100% {x}"), "100\\% \\{x\\}");
        assert_eq!(tex("π"), "\\slchar{03C0}");
    }
}
