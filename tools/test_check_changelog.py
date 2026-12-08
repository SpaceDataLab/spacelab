#!/usr/bin/env python3
"""`tools/check-changelog.py` passes a release whose notes explain every commit, and fails each
planted defect (rule 16).

    python3 tools/test_check_changelog.py

Builds a throwaway repository: a release tag, a protocol tag that is not a release, then a `fix`, a
`feat!`, a `feat` with a `BREAKING CHANGE:` footer, a `fix` whose subject holds a pipe, and the
notes of the next release with the changelog generated from them. The clean tree must pass, in the
tagged history and in a copy without tags (the private tree's case). Each defect is planted in a
fresh copy and must fail with its own message: a row left out, a commit landed after the changelog
was written, a `!` commit classified as not breaking, a row naming no commit, a version bumped
without regenerating. The generator's side is checked too: the protocol tag gets no section and the
bumped version titles the release's section. Standard library only.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = ("gen-changelog.py", "check-changelog.py")

NOTES = """# spacelab 0.2.0

<!-- since v0.1.0: feat: first -->

One paragraph of prose.

## Commits

| kind | ticket | subject | what |
|---|---|---|---|
| results | Ф1.A | fix(a): one | `one` returns a different number |
| breaking | — | feat(b)!: two | `two` takes another argument |
| results, breaking | Ф1.B | feat: three | `three` refuses what it took |
| none | — | fix: four \\| pipe | tests only |
"""

STAMP = iter(range(1, 10_000))


def git(repo: Path, *args: str) -> str:
    """git with a fixed identity and a clock that only moves forward, so tag order is fixed."""
    when = f"2026-01-01T00:00:{next(STAMP) % 60:02d}Z"
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@invalid",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@invalid",
        "GIT_AUTHOR_DATE": when,
        "GIT_COMMITTER_DATE": when,
    }
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def commit(repo: Path, message: str) -> None:
    git(repo, "commit", "-q", "--allow-empty", "-m", message)


def run(repo: Path, tool: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(repo / "tools" / tool), *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


def regenerate(repo: Path) -> None:
    done = run(repo, "gen-changelog.py")
    assert done.returncode == 0, done.stderr
    git(repo, "add", "CHANGELOG.md")
    commit(repo, "docs(changelog): project the release")


def version(repo: Path, v: str) -> None:
    (repo / "Cargo.toml").write_text(
        f'[workspace.package]\nversion = "{v}"\n', encoding="utf-8"
    )


def build(repo: Path) -> None:
    (repo / "tools").mkdir()
    for tool in TOOLS:
        shutil.copyfile(HERE / tool, repo / "tools" / tool)
    version(repo, "0.1.0")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", ".")
    commit(repo, "feat: first")
    git(repo, "tag", "-a", "v0.1.0", "-m", "v0.1.0")
    commit(repo, "fix(a): one")
    git(repo, "tag", "-a", "protocol-1", "-m", "a registration, not a release")
    commit(repo, "feat(b)!: two")
    git(
        repo,
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "feat: three",
        "-m",
        "BREAKING CHANGE: three refuses what it took",
    )
    commit(repo, "fix: four | pipe")
    commit(repo, "docs: five")
    (repo / "docs" / "releases").mkdir(parents=True)
    (repo / "docs" / "releases" / "v0.2.0.md").write_text(NOTES, encoding="utf-8")
    git(repo, "add", "docs")
    commit(repo, "docs(release): the notes of 0.2.0")
    regenerate(repo)


def plant(base: Path, name: str, defect) -> tuple[Path, str]:
    repo = base.parent / name
    shutil.copytree(base, repo)
    defect(repo)
    return repo, name


def drop_row(repo: Path) -> None:
    notes = repo / "docs" / "releases" / "v0.2.0.md"
    text = notes.read_text(encoding="utf-8")
    notes.write_text(
        text.replace(
            "| results | Ф1.A | fix(a): one | `one` returns a different number |\n", ""
        ),
        encoding="utf-8",
    )
    git(repo, "commit", "-q", "-am", "docs(release): forget one")
    regenerate(repo)


def land_late(repo: Path) -> None:
    commit(repo, "fix: six")
    notes = repo / "docs" / "releases" / "v0.2.0.md"
    with notes.open("a", encoding="utf-8") as f:
        f.write("| results | — | fix: six | `six` moves |\n")
    git(repo, "commit", "-q", "-am", "docs(release): six, without regenerating")


def unbreak(repo: Path) -> None:
    notes = repo / "docs" / "releases" / "v0.2.0.md"
    text = notes.read_text(encoding="utf-8")
    notes.write_text(
        text.replace(
            "| breaking | — | feat(b)!: two |", "| results | — | feat(b)!: two |"
        ),
        encoding="utf-8",
    )
    git(repo, "commit", "-q", "-am", "docs(release): call two a results change")
    regenerate(repo)


def phantom(repo: Path) -> None:
    notes = repo / "docs" / "releases" / "v0.2.0.md"
    with notes.open("a", encoding="utf-8") as f:
        f.write("| results | — | fix: never committed | nothing |\n")


def bump(repo: Path) -> None:
    version(repo, "0.2.0")
    git(repo, "commit", "-q", "-am", "chore(release): 0.2.0, without regenerating")


def main() -> int:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "clean"
        base.mkdir()
        build(base)

        text = (base / "CHANGELOG.md").read_text(encoding="utf-8")
        if "## protocol-1" in text:
            failures.append(
                "the generator made a section of a tag that is not a release"
            )
        for line in (
            "One paragraph of prose.",
            "### Results changed",
            "### Breaking changes",
        ):
            if line not in text.splitlines():
                failures.append(f"the generator did not render `{line}`")

        done = run(base, "check-changelog.py", "--check")
        if done.returncode != 0:
            failures.append(f"the clean tree fails:\n{done.stderr}")
        first = git(base, "rev-parse", "v0.1.0^{commit}").strip()

        untagged = Path(tmp) / "untagged"
        git(Path(tmp), "clone", "-q", "--no-tags", str(base), str(untagged))
        done = run(untagged, "check-changelog.py", "--check")
        if done.returncode != 0:
            failures.append(f"the clean tree without tags fails:\n{done.stderr}")
        for repo in (base, untagged):
            done = run(repo, "check-changelog.py", "--baseline")
            if done.stdout.strip() != first:
                failures.append(
                    f"--baseline in {repo.name} printed `{done.stdout.strip()}`, not {first}"
                    f"{done.stderr}"
                )

        bumped = Path(tmp) / "bumped"
        shutil.copytree(base, bumped)
        version(bumped, "0.2.0")
        git(bumped, "commit", "-q", "-am", "chore(release): 0.2.0")
        regenerate(bumped)
        if "## v0.2.0" not in (bumped / "CHANGELOG.md").read_text(encoding="utf-8"):
            failures.append("the bumped version did not title the release's section")
        done = run(bumped, "check-changelog.py", "--check")
        if done.returncode != 0:
            failures.append(f"the bumped tree fails:\n{done.stderr}")
        git(bumped, "tag", "-a", "v0.2.0", "-m", "v0.2.0")
        done = run(bumped, "gen-changelog.py", "--check")
        if done.returncode != 0:
            failures.append(
                f"tagging the release changed its projection:\n{done.stderr}"
            )

        planted = [
            (drop_row, "has no row"),
            (land_late, "is not in CHANGELOG.md"),
            (unbreak, "declares itself breaking"),
            (phantom, "match `fix: never committed`"),
            (bump, "has no `## v0.2.0`"),
        ]
        for defect, expected in planted:
            repo, name = plant(base, defect.__name__, defect)
            done = run(repo, "check-changelog.py", "--check")
            if done.returncode == 0:
                failures.append(f"planted `{name}` passed")
            elif expected not in done.stderr:
                failures.append(
                    f"planted `{name}` failed without `{expected}`:\n{done.stderr}"
                )

    for failure in failures:
        print(failure, file=sys.stderr)
    if not failures:
        print(
            f"the clean release passes, tagged and untagged; {len(planted)} planted defects fail"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
