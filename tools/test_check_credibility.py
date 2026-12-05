#!/usr/bin/env python3
"""A floating action tag, a missing `permissions:` block, a missing `SECURITY.md` or an unsigned `HEAD`
fails `tools/check-credibility.py`.

    python3 tools/test_check_credibility.py

Builds a throwaway tree that passes, plants each defect, and runs the check itself. Standard library
only, like the check.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_credibility", Path(__file__).with_name("check-credibility.py")
)
assert spec is not None and spec.loader is not None
credibility = importlib.util.module_from_spec(spec)
sys.modules["check_credibility"] = credibility
spec.loader.exec_module(credibility)

WORKFLOW = ".github/workflows/fast.yml"
HASH = "3d3c42e5aac5ba805825da76410c181273ba90b1"
CLEAN = f"""name: fast
on:
  push:
permissions:
  contents: read
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{HASH} # v7.0.1
      - uses: ./.github/actions/local
      - run: cargo fmt --all --check
"""


def build(root: Path) -> None:
    (root / WORKFLOW).parent.mkdir(parents=True)
    (root / WORKFLOW).write_text(CLEAN, encoding="utf-8")
    (root / credibility.SECURITY).write_text(
        "# Security policy\n\nReport privately.\n", encoding="utf-8"
    )


def problems_after(change, signature: str | None = "G") -> list[str]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        change(root)
        return credibility.problems(root, signature)


def edit(root: Path, name: str, old: str, new: str) -> None:
    text = (root / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    (root / name).write_text(text.replace(old, new), encoding="utf-8")


def test_an_untouched_tree_passes() -> None:
    assert problems_after(lambda _root: None) == []


def test_a_floating_tag_fails() -> None:
    found = problems_after(
        lambda root: edit(root, WORKFLOW, f"@{HASH} # v7.0.1", "@v7")
    )
    assert len(found) == 1 and "actions/checkout@v7" in found[0], found


def test_a_branch_fails() -> None:
    found = problems_after(lambda root: edit(root, WORKFLOW, f"@{HASH}", "@master"))
    assert len(found) == 1 and "40-hex" in found[0], found


def test_a_short_hash_fails() -> None:
    found = problems_after(
        lambda root: edit(root, WORKFLOW, f"@{HASH}", f"@{HASH[:12]}")
    )
    assert len(found) == 1 and "40-hex" in found[0], found


def test_a_hash_without_its_release_comment_fails() -> None:
    found = problems_after(lambda root: edit(root, WORKFLOW, " # v7.0.1", ""))
    assert len(found) == 1 and "comment" in found[0], found


def test_a_quoted_floating_tag_fails() -> None:
    found = problems_after(
        lambda root: edit(
            root, WORKFLOW, f"actions/checkout@{HASH} # v7.0.1", '"actions/checkout@v7"'
        )
    )
    assert len(found) == 1 and "40-hex" in found[0], found


def test_a_missing_permissions_block_fails() -> None:
    found = problems_after(
        lambda root: edit(root, WORKFLOW, "permissions:\n  contents: read\n", "")
    )
    assert len(found) == 1 and "permissions" in found[0], found


def test_a_job_level_block_alone_fails() -> None:
    found = problems_after(
        lambda root: edit(
            root,
            WORKFLOW,
            "permissions:\n  contents: read\njobs:\n  gate:\n",
            "jobs:\n  gate:\n    permissions:\n      contents: read\n",
        )
    )
    assert len(found) == 1 and "top-level" in found[0], found


def test_write_all_fails() -> None:
    found = problems_after(
        lambda root: edit(
            root,
            WORKFLOW,
            "permissions:\n  contents: read\n",
            "permissions: write-all\n",
        )
    )
    assert len(found) == 1 and "write-all" in found[0], found


def test_a_missing_security_file_fails() -> None:
    found = problems_after(lambda root: (root / credibility.SECURITY).unlink())
    assert len(found) == 1 and "SECURITY.md" in found[0], found


def test_an_empty_security_file_fails() -> None:
    found = problems_after(
        lambda root: (root / credibility.SECURITY).write_text("\n", encoding="utf-8")
    )
    assert len(found) == 1 and "SECURITY.md" in found[0], found


def test_no_workflow_fails() -> None:
    found = problems_after(lambda root: (root / WORKFLOW).unlink())
    assert len(found) == 1 and "no workflow" in found[0], found


def test_an_unsigned_head_fails_and_a_skipped_check_names_none() -> None:
    unsigned = problems_after(lambda _root: None, signature="N")
    assert len(unsigned) == 1 and "no signature" in unsigned[0], unsigned
    assert problems_after(lambda _root: None, signature=None) == []


def gate(root: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).with_name("check-credibility.py")
    return subprocess.run(
        [sys.executable, "-I", str(script), "--check", "--root", str(root), *flags],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_command_exits_1_on_a_floating_tag() -> None:
    """Rule 16: the exit code `just gates` reads, green and then red."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        clean = gate(root, "--without-signature")
        edit(root, WORKFLOW, f"@{HASH} # v7.0.1", "@v7")
        planted = gate(root, "--without-signature")
    assert clean.returncode == 0, clean.stdout
    assert planted.returncode == 1 and "@v7" in planted.stdout, planted.stdout


def test_the_command_reads_an_unsigned_commit() -> None:
    """The signature is read from git itself: a commit made with signing off fails."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        git = [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "unsigned"], check=True)
        planted = gate(root)
        skipped = gate(root, "--without-signature")
    assert planted.returncode == 1 and "HEAD: no signature" in planted.stdout, (
        planted.stdout
    )
    assert skipped.returncode == 0, skipped.stdout


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
