//! Why a scenario file could not be read.
//!
//! An error names the line and the keyword, never the text, for the reason `spacelab-ndm` gives: a
//! scenario can arrive from a third party, and an error message is a place untrusted bytes end up
//! in a log. The keyword is a `&'static str` from this crate's own tables; a keyword the tables do
//! not hold is reported by its line alone.

use core::fmt;

use crate::model::{Rule, Section};

/// Why a scenario file could not be read. Every variant but the first names the line, counting
/// from 1 in file order.
///
/// ```
/// use spacelab_scenario::{ScenarioError, parse_scenario};
///
/// // A duration in metres: the format fixes seconds, and a stated unit must be the format's.
/// let text = "SCENARIO_VERS = 1.0\nNAME = Typed by hand\nDURATION = 500 [m]\n";
/// assert_eq!(
///     parse_scenario(text).unwrap_err(),
///     ScenarioError::WrongUnit { line: 3, keyword: "DURATION" }
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScenarioError {
    /// The first keyword is not `SCENARIO_VERS`.
    NotAScenario,
    /// `SCENARIO_VERS` names a version this crate does not read.
    UnsupportedVersion {
        /// The line.
        line: usize,
    },
    /// A keyword this section does not hold.
    UnknownKeyword {
        /// The line.
        line: usize,
        /// The section it stands in.
        section: Section,
    },
    /// A keyword that may appear once appears again in the same section.
    DuplicateKeyword {
        /// The line of the second occurrence.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// A section ends without a keyword it requires.
    MissingKeyword {
        /// The line the section ends on, or the last line for the header.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// A value does not parse as its keyword's type: a finite number, a count, or one of the words
    /// the keyword admits.
    MalformedValue {
        /// The line.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// An epoch is not a CCSDS calendar or day-of-year time code naming a calendar instant.
    MalformedEpoch {
        /// The line.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// A unit annotation is present and is not the one the format fixes for the keyword.
    ///
    /// The CCSDS readers strip a unit and apply the standard's (CCSDS 502.0-B-3 §7.4.5). A scenario
    /// is typed by hand, where `HEIGHT = 500 [m]` is a likelier slip than in a generated message, and
    /// the standard's unit would read it as 500 km; so here a stated unit must be the format's.
    WrongUnit {
        /// The line.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// A block marker closes a block that is not open, opens one inside another, or the file ends
    /// inside a block.
    UnbalancedBlock {
        /// The line.
        line: usize,
        /// The block's name, e.g. `ORBIT`.
        section: Section,
    },
    /// A keyword that the value of another keyword of its section rules out, such as `J2` beside
    /// `FORCE_MODEL = TWO_BODY` or `TOLERANCE` in an output whose `TYPE` takes none.
    Inapplicable {
        /// The line.
        line: usize,
        /// The keyword.
        keyword: &'static str,
    },
    /// A line with no `=` that is not a block marker.
    StrayLine {
        /// The line.
        line: usize,
    },
    /// A value breaks a rule of [`crate::Scenario::validate`].
    Invalid {
        /// The line of the keyword, or of the section's opening marker when the rule spans the
        /// section.
        line: usize,
        /// The keyword.
        keyword: &'static str,
        /// Which rule.
        rule: Rule,
    },
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NotAScenario => write!(f, "the file does not open with SCENARIO_VERS"),
            Self::UnsupportedVersion { line } => {
                write!(
                    f,
                    "line {line} names a SCENARIO_VERS this reader does not read"
                )
            }
            Self::UnknownKeyword { line, section } => write!(
                f,
                "line {line} has a keyword the {} section does not hold",
                section.keyword()
            ),
            Self::DuplicateKeyword { line, keyword } => {
                write!(f, "line {line} repeats {keyword}")
            }
            Self::MissingKeyword { line, keyword } => {
                write!(f, "the section ending at line {line} has no {keyword}")
            }
            Self::MalformedValue { line, keyword } => {
                write!(f, "line {line} has an unreadable {keyword}")
            }
            Self::MalformedEpoch { line, keyword } => {
                write!(
                    f,
                    "line {line} has a {keyword} that is not a calendar instant"
                )
            }
            Self::WrongUnit { line, keyword } => {
                write!(f, "line {line} states a unit {keyword} is not given in")
            }
            Self::UnbalancedBlock { line, section } => write!(
                f,
                "line {line} opens or closes a {} block where the grammar does not admit it",
                section.keyword()
            ),
            Self::Inapplicable { line, keyword } => write!(
                f,
                "line {line} has a {keyword} that another keyword of its section rules out"
            ),
            Self::StrayLine { line } => {
                write!(
                    f,
                    "line {line} is neither KEYWORD = VALUE nor a block marker"
                )
            }
            Self::Invalid {
                line,
                keyword,
                rule,
            } => {
                let what = match rule {
                    Rule::Domain => "is outside its domain",
                    Rule::Name => "is not an identifier of 1 to 64 of A-Z a-z 0-9 _ . + -",
                    Rule::Text => "is not text that survives a KVN line",
                    Rule::DuplicateName => "repeats a name already given",
                    Rule::UnknownReference => "names no section of the kind it refers to",
                };
                write!(f, "line {line}: {keyword} {what}")
            }
        }
    }
}

impl core::error::Error for ScenarioError {}
