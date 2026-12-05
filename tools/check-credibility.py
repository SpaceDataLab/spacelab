#!/usr/bin/env python3
"""The credibility checklist, each item found in the tree rather than promised.

`--check` fails when:

  * `SECURITY.md` is missing or empty, so a reader has no private way to report a vulnerability;
  * a workflow under `.github/workflows` has no top-level `permissions:` block, or grants
    `write-all`: without the block every job's token gets the repository's default, which a setting
    outside the tree decides;
  * a `uses:` names an action by anything but a full 40-hex commit hash with its release in a
    trailing comment (`owner/repo@<hash> # v1.2.3`). A tag or a branch is a pointer its owner can
    move, so the code a job runs would change with no commit here; the comment is what a reader and
    an update tool read the version from;
  * `HEAD`'s commit does not carry a good signature (`git log -1 --format=%G?` is not `G`). Only
    `HEAD`: the first ten commits of the public history are unsigned, and signing them again would
    rewrite the history every clone holds.

    python3 tools/check-credibility.py                               # each item, as found
    python3 tools/check-credibility.py --check                       # exit 1 on a missing item
    python3 tools/check-credibility.py --check --without-signature   # a CI runner: no key to verify with

A CI runner skips the signature by name: it holds no allowed-signers file, so `%G?` cannot be `G`
there, and a pull request's `HEAD` is the merge commit GitHub made. Standard library only.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

SECURITY = "SECURITY.md"
WORKFLOWS = ".github/workflows"
USES = re.compile(
    r"^\s*(?:-\s+)?uses:\s*(?P<ref>[^\s#]+)\s*(?:#\s*(?P<tag>\S.*?))?\s*$"
)
PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
DIGEST = re.compile(r"^docker://\S+@sha256:[0-9a-f]{64}$")
PERMISSIONS = re.compile(r"^permissions:[ \t]*(?P<value>[^#\s]*)", re.M)
STATUS = {
    "G": "a good signature",
    "B": "a bad signature",
    "U": "a good signature of unknown validity",
    "X": "a good signature that has expired",
    "Y": "a good signature by an expired key",
    "R": "a good signature by a revoked key",
    "E": "a signature that cannot be checked",
    "N": "no signature",
}


def head_signature(root: pathlib.Path) -> str:
    """`%G?` of `HEAD`, or an empty string where `root` holds no commit."""
    done = subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%G?"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def workflow_problems(root: pathlib.Path) -> tuple[list[str], int, int]:
    """The workflows' problems, how many workflows were read, and how many `uses:` lines."""
    found: list[str] = []
    files = sorted((root / WORKFLOWS).glob("*.y*ml"))
    if not files:
        found.append(f"{WORKFLOWS}: no workflow, so nothing was checked")
    uses = 0
    for path in files:
        rel = path.relative_to(root)
        text = path.read_text(encoding="utf-8")
        block = PERMISSIONS.search(text)
        if block is None:
            found.append(
                f"{rel}: no top-level `permissions:` block, so the token gets the repository's default"
            )
        elif block["value"] == "write-all":
            found.append(f"{rel}: `permissions: write-all` grants every scope")
        for n, line in enumerate(text.splitlines(), 1):
            m = USES.match(line)
            if m is None:
                continue
            uses += 1
            ref = m["ref"].strip("'\"")
            if ref.startswith("./"):
                continue
            if ref.startswith("docker://"):
                if not DIGEST.match(ref):
                    found.append(f"{rel}:{n}: {ref} is not pinned to a sha256 digest")
            elif not PINNED.match(ref):
                found.append(
                    f"{rel}:{n}: {ref} is not pinned to a full 40-hex commit hash"
                )
            elif not m["tag"]:
                found.append(
                    f"{rel}:{n}: {ref} has no trailing `# <release>` comment naming what the hash is"
                )
    return found, len(files), uses


def problems(root: pathlib.Path, signature: str | None) -> list[str]:
    """Every missing item; `signature` is `HEAD`'s `%G?`, or None where it is not checked."""
    found: list[str] = []
    security = root / SECURITY
    if not security.is_file() or not security.read_text(encoding="utf-8").strip():
        found.append(f"{SECURITY}: missing or empty")
    found += workflow_problems(root)[0]
    if signature is not None and signature != "G":
        what = STATUS.get(signature, f"status {signature!r}") if signature else None
        found.append(
            f"HEAD: {what}, not a good signature (`git log -1 --format=%G?` is not G)"
            if what
            else "HEAD: no commit to read a signature from"
        )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--without-signature", action="store_true")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
    )
    args = parser.parse_args()
    signature = None if args.without_signature else head_signature(args.root)
    _, workflows, uses = workflow_problems(args.root)
    print(
        f"security     {SECURITY} {'present' if (args.root / SECURITY).is_file() else 'absent'}"
    )
    print(f"workflows    {workflows} read, {uses} `uses:` lines")
    print(
        "signature    not checked (--without-signature)"
        if signature is None
        else f"signature    HEAD {signature or '-'}: {STATUS.get(signature, 'no commit')}"
    )
    found = problems(args.root, signature)
    if not args.check:
        return 0
    for p in found:
        print(p)
    print(f"credibility: {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
