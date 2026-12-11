//! The case studies (plan 18 Ф31.S): three design studies under `case-studies/`, each a scenario
//! file beside the results text, HTML and LaTeX that this crate writes for it.
//!
//! **S2.** Each study's scenario is read, run on no data file, and its results, HTML and LaTeX are
//! byte-identical to the files beside it, the build's revision masked as `tests/report.rs` masks
//! it. The Earth-observation study's data part (`eo-cubesat-sso-data.scn`) runs on the local
//! space-weather file and catalogue, which are not committed: its results record their SHA-256,
//! and its test fails, never passes, when a file is absent.
//!
//! Both tests are ignored: unoptimised, the access scans take minutes. `just case-studies` runs
//! them optimised (the data part only when both files exist, and it says so when they do not) and
//! then `tools/check-case-studies.py`, which holds every number an article quotes to its study's
//! results or scenario. With `SPACELAB_CASE_STUDIES=write` the tests write the files instead of
//! comparing them; that is how a study is regenerated after a deliberate change, and the diff is
//! then reviewed like any other.

#![allow(clippy::unwrap_used, clippy::expect_used, reason = "test code")]

use std::path::{Path, PathBuf};

use spacelab_scenario::{
    DataFiles, Inputs, parse_scenario, run_with_data, to_html, to_tex, write_results,
    write_scenario,
};

/// The studies, each a directory of `case-studies/` holding `<name>.scn`.
const STUDIES: [&str; 3] = ["eo-cubesat-sso", "iot-walker", "sar-train"];

fn study_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../case-studies")
        .join(name)
}

/// The value of the build's revision and tree masked: in the results text the two lines; in the
/// HTML and the LaTeX the content of the first identifier on the record's two rows.
fn masked(text: &str) -> String {
    let between = |line: &str, open: &str, close: &str| {
        let start = line.find(open).unwrap() + open.len();
        let end = start + line[start..].find(close).unwrap();
        format!("{}*{}", &line[..start], &line[end..])
    };
    text.lines()
        .map(|l| {
            if l.starts_with("LIBRARY_REVISION = ") {
                "LIBRARY_REVISION = *".to_owned()
            } else if l.starts_with("LIBRARY_TREE = ") {
                "LIBRARY_TREE = *".to_owned()
            } else if l.starts_with("<tr><th>Library revision</th>")
                || l.starts_with("<tr><th>Library tree</th>")
            {
                between(l, "<code>", "</code>")
            } else if l.starts_with("\\textbf{Library revision} & ")
                || l.starts_with("\\textbf{Library tree} & ")
            {
                between(l, "\\sltt{", "}")
            } else {
                l.to_owned()
            }
        })
        .map(|l| l + "\n")
        .collect()
}

/// The local data files the data part of the first study reads, from the repository's root: the
/// space-weather history and the tracked-object catalogue. Neither is committed.
const SPACE_WEATHER: &str = "data/validation/density/SW-All.csv";
const CATALOGUE: &str = "data/supgp/gp-active.tle";

/// The scenario `case-studies/<dir>/<stem>.scn`'s results, HTML and LaTeX, masked, keyed by their
/// extension, run on `data`.
fn regenerate(dir: &str, stem: &str, data: &DataFiles<'_>) -> [(&'static str, String); 3] {
    let text = std::fs::read_to_string(study_dir(dir).join(format!("{stem}.scn"))).unwrap();
    let scenario = parse_scenario(&text).unwrap();
    assert_eq!(
        parse_scenario(&write_scenario(&scenario)).unwrap(),
        scenario,
        "{stem}: the scenario does not survive a write and a re-read"
    );
    let study = run_with_data(&scenario, &Inputs::default(), data).unwrap();
    [
        ("results", masked(&write_results(&study))),
        ("html", masked(&to_html(&scenario, &study).unwrap())),
        ("tex", masked(&to_tex(&scenario, &study).unwrap())),
    ]
}

/// Each file of `case-studies/<dir>/<stem>.*` is this run's bytes; under
/// `SPACELAB_CASE_STUDIES=write` this run's bytes are written there instead.
fn check(dir: &str, stem: &str, data: &DataFiles<'_>) -> Vec<String> {
    let write = std::env::var("SPACELAB_CASE_STUDIES").is_ok_and(|v| v == "write");
    let mut differ = Vec::new();
    for (extension, text) in regenerate(dir, stem, data) {
        let path = study_dir(dir).join(format!("{stem}.{extension}"));
        if write {
            std::fs::write(&path, &text).unwrap();
            continue;
        }
        let pinned = std::fs::read_to_string(&path).unwrap_or_default();
        if pinned != text {
            let fresh = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{stem}.{extension}"));
            std::fs::write(&fresh, &text).unwrap();
            differ.push(format!(
                "case-studies/{dir}/{stem}.{extension} differs from this run's {}",
                fresh.display()
            ));
        }
    }
    differ
}

/// Every study's results, HTML and LaTeX are the bytes beside its scenario, run on no data file.
/// Ignored by default: unoptimised, the access scans of the second study take minutes, so
/// `just case-studies` runs it optimised.
#[test]
#[ignore = "minutes unoptimised; run optimised by `just case-studies`"]
fn every_case_study_regenerates_byte_for_byte() {
    let differ: Vec<String> = STUDIES
        .iter()
        .flat_map(|name| check(name, name, &DataFiles::default()))
        .collect();
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// The first study's data part regenerates byte for byte on the local space-weather history and
/// catalogue. Ignored by default because neither file is committed and its lifetime forecast takes
/// minutes; `just case-studies` runs it when both are present and says on its last line that it did
/// not when either is absent. Run without them it fails: it never passes on files it did not read.
#[test]
#[ignore = "reads uncommitted data/ files; run by `just case-studies`"]
fn the_data_part_regenerates_byte_for_byte_on_the_local_files() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |file: &str| {
        std::fs::read(root.join(file))
            .unwrap_or_else(|e| panic!("{file}: {e}; the data part needs it"))
    };
    let (space_weather, catalogue) = (read(SPACE_WEATHER), read(CATALOGUE));
    let data = DataFiles {
        space_weather: Some(&space_weather),
        catalogue: Some(&catalogue),
    };
    let differ = check("eo-cubesat-sso", "eo-cubesat-sso-data", &data);
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}
