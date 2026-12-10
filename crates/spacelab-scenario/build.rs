//! The library's source revision, for the results record (plan 20 Ф34.H).
//!
//! Two routes, no dependency. A crate unpacked from a `cargo package` archive carries
//! `.cargo_vcs_info.json`, which names the commit it was cut from and whether that tree was dirty;
//! it wins, because the archive may sit inside some other repository. Otherwise the crate is built
//! from a checkout, and `git` names `HEAD` and whether the workspace's sources differ from it. With
//! neither, both variables are empty and the record says `UNKNOWN`.
//!
//! The variables are `SPACELAB_SCENARIO_GIT_SHA1` (40 hex digits or empty) and
//! `SPACELAB_SCENARIO_GIT_TREE` (`clean`, `modified` or empty). In a checkout the script re-runs
//! when `HEAD` moves, when a branch ref or `packed-refs` changes, and when any file under the
//! workspace's `crates/` changes, so a tree edited after the last build is seen at the next one.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let vcs_info = manifest_dir.join(".cargo_vcs_info.json");
    // Only when it exists: cargo re-runs a script on every build for a watched path that is missing.
    if vcs_info.exists() {
        println!("cargo::rerun-if-changed={}", vcs_info.display());
    }
    let (sha1, tree) = from_vcs_info(&vcs_info)
        .or_else(|| from_git(&manifest_dir))
        .unwrap_or_default();
    println!("cargo::rustc-env=SPACELAB_SCENARIO_GIT_SHA1={sha1}");
    println!("cargo::rustc-env=SPACELAB_SCENARIO_GIT_TREE={tree}");
}

fn is_sha1(s: &str) -> bool {
    s.len() == 40
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// `{"git": {"sha1": "…", "dirty": true}, "path_in_vcs": "…"}`, as `cargo package` writes it;
/// `dirty` appears only when the tree was dirty.
fn from_vcs_info(path: &Path) -> Option<(String, &'static str)> {
    let text = std::fs::read_to_string(path).ok()?;
    let (_, after) = text.split_once("\"sha1\"")?;
    let after = after
        .trim_start()
        .strip_prefix(':')?
        .trim_start()
        .strip_prefix('"')?;
    let (sha1, _) = after.split_once('"')?;
    is_sha1(sha1).then(|| {
        let dirty = text.split_once("\"dirty\"").is_some_and(|(_, d)| {
            d.trim_start()
                .strip_prefix(':')
                .is_some_and(|d| d.trim_start().starts_with("true"))
        });
        (sha1.to_owned(), if dirty { "modified" } else { "clean" })
    })
}

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8(out.stdout).ok())
        .flatten()
        .map(|s| s.trim_end().to_owned())
}

fn from_git(manifest_dir: &Path) -> Option<(String, &'static str)> {
    // The crate must be tracked by the repository git finds, or that repository is not its source.
    git(manifest_dir, &["ls-files", "--error-unmatch", "Cargo.toml"])?;
    let sha1 = git(manifest_dir, &["rev-parse", "HEAD"])?;
    if !is_sha1(&sha1) {
        return None;
    }
    for name in ["HEAD", "packed-refs"] {
        if let Some(p) = git(manifest_dir, &["rev-parse", "--git-path", name]) {
            println!("cargo::rerun-if-changed={}", manifest_dir.join(p).display());
        }
    }
    if let Some(head_ref) = git(manifest_dir, &["symbolic-ref", "-q", "HEAD"])
        && let Some(p) = git(manifest_dir, &["rev-parse", "--git-path", &head_ref])
    {
        println!("cargo::rerun-if-changed={}", manifest_dir.join(p).display());
    }
    // The workspace's sources: its manifest, its lock file and every crate. Untracked files under
    // `crates/` count, since a module there can be compiled without being committed.
    let root = manifest_dir.parent().and_then(Path::parent)?;
    let scope: Vec<PathBuf> = ["crates", "Cargo.toml", "Cargo.lock"]
        .iter()
        .map(|p| root.join(p))
        .filter(|p| p.exists())
        .collect();
    for p in &scope {
        println!("cargo::rerun-if-changed={}", p.display());
    }
    let mut args = vec![
        "--no-optional-locks".to_owned(),
        "status".to_owned(),
        "--porcelain".to_owned(),
        "--".to_owned(),
    ];
    args.extend(scope.iter().map(|p| p.display().to_string()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let status = git(manifest_dir, &refs)?;
    Some((
        sha1,
        if status.is_empty() {
            "clean"
        } else {
            "modified"
        },
    ))
}
