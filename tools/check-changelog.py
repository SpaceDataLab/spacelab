#!/usr/bin/env python3
"""Every commit a release must explain has a row in its notes, and the changelog shows it.

    python3 tools/check-changelog.py --check [--release vX.Y.Z]
    python3 tools/check-changelog.py --since | --next   # the versions the next release's notes name
    python3 tools/check-changelog.py --baseline         # the commit the previous release was cut from

The changelog is generated (`tools/gen-changelog.py`), so a `fix:` always lands under `Fixed`. What
a subject cannot carry is whether the fix moves a number a user may have stored, and nothing made
anyone say so: of the first thirty fixes after 0.3.0, nineteen changed a returned number or a
refusal, and none said so. So the notes of a release (`docs/releases/vX.Y.Z.md`) classify commits by subject as
`results`, `breaking`, both, or `none`, and this checks, for the release given or else the next one:

1. **Every commit that must be explained has a row.** That is every `fix`, every subject with `!`,
   and every body with a `BREAKING CHANGE:` footer, since the previous release. A row may also
   classify any other commit; only these are required, because only these can be found by type.
2. **Every row names exactly one such commit, once,** by subject, or by a line of a commit body
   (the public tree lands some private commits as one and lists their subjects in the body).
3. **A commit that declares itself breaking is classified `breaking`.**
4. **`CHANGELOG.md` shows all of it:** each of those commits' hashes, and each `results` and
   `breaking` row as the generator renders it -- so the file was regenerated after the last of
   them, which `gen-changelog.py --check` deliberately does not ask. Once `Cargo.toml` carries the
   release's version in a tagged history, the file has the release's own `## vX.Y.Z` heading.

The previous release is its tag where the history has one. The private tree has no tags (the public
tree is cut from it and tagged), so there the notes' `<!-- since vX.Y.Z: <subject> -->` line finds
it by the subject of the tagged commit; where both exist they must agree.

Not a row of `just gates`: between releases the changelog lags by design (the generator's docstring
says why), and a per-commit rule would make every fix rewrite CHANGELOG.md, which in the public tree
the sync cannot do -- the cut deletes the private file and the public one is generated from the
public history. It is a step of `just release-check`. It reads the whole history since the previous
release, which `fast.yml`'s gate job has (`fetch-depth: 0`); that is not why it stays out.

Standard library and `git` only.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

GENERATOR = Path(__file__).resolve().parent / "gen-changelog.py"

# `fix`, with or without a scope or `!`, and any type with `!`.
MUST_EXPLAIN = re.compile(r"^(?:fix(?:\([^)]*\))?!?|[a-z]+(?:\([^)]*\))?!): ")
DECLARED = re.compile(r"^[a-z]+(?:\([^)]*\))?!: ")
FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ", re.M)
HASH = re.compile(r"\(`([0-9a-f]{7,40})`\)")


def load_generator():
    spec = importlib.util.spec_from_file_location("gen_changelog", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def must_explain(subject: str, body: str) -> bool:
    return bool(MUST_EXPLAIN.match(subject) or FOOTER.search(body))


def declared_breaking(subject: str, body: str) -> bool:
    return bool(DECLARED.match(subject) or FOOTER.search(body))


def problems(gen, release: str | None) -> tuple[list[str], str]:
    notes = gen.read_notes(release) if release else gen.pending()
    if notes is None:
        return [f"no notes for {release or 'the next release'} in docs/releases/"], ""
    where = str(notes.path.relative_to(gen.ROOT))
    base = gen.baseline(notes)
    commits = gen.history(base, "HEAD")
    resolved, out = gen.resolve(notes, commits)

    rows = {row.subject: row for row in notes.rows}
    required = [(h, s, b) for h, s, b in commits if must_explain(s, b)]
    for h, subject, body in required:
        row = rows.get(subject)
        if row is None:
            out.append(f"{h} `{subject}` has no row in {where}")
        elif declared_breaking(subject, body) and "breaking" not in row.kinds:
            out.append(
                f"{where}:{row.line}: {h} declares itself breaking; its row says "
                f"`{', '.join(sorted(row.kinds)) or 'none'}`"
            )

    text = gen.CHANGELOG.read_text(encoding="utf-8")
    listed = set(HASH.findall(text))
    for h, subject, _ in required:
        if not any(h.startswith(t) or t.startswith(h) for t in listed):
            out.append(f"{h} `{subject}` is not in CHANGELOG.md: regenerate it")
    lines = set(text.splitlines())
    for line in gen.render_notes(notes, resolved):
        if line.startswith("- ") and line not in lines:
            out.append(f"CHANGELOG.md lacks the notes' line `{line}`: regenerate it")
    tagged = any(gen.RELEASE_TAG.match(t) for t in gen.git_out("tag").split())
    heading = f"## {notes.tag}"
    if tagged and gen.workspace_version() == notes.tag[1:] and heading not in lines:
        out.append(
            f"Cargo.toml is at {notes.tag[1:]} and CHANGELOG.md has no `{heading}`"
        )

    kinds = [k for row, _ in resolved for k in row.kinds]
    summary = (
        f"{len(commits)} commits since {notes.since_tag} ({base[:12]}); all {len(required)} that "
        f"must be explained have a row; {len(notes.rows)} rows: {kinds.count('results')} results, "
        f"{kinds.count('breaking')} breaking, "
        f"{sum(1 for row in notes.rows if not row.kinds)} none; CHANGELOG.md shows them"
    )
    return out, summary


def main() -> int:
    gen = load_generator()
    if "--baseline" in sys.argv:
        notes = gen.pending()
        if notes is None:
            print("no notes for the next release in docs/releases/", file=sys.stderr)
            return 1
        print(gen.baseline(notes))
        return 0
    if "--since" in sys.argv or "--next" in sys.argv:
        notes = gen.pending()
        if notes is None:
            print("no notes for the next release in docs/releases/", file=sys.stderr)
            return 1
        print((notes.since_tag if "--since" in sys.argv else notes.tag)[1:])
        return 0
    if "--check" not in sys.argv:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    release = None
    if "--release" in sys.argv:
        release = sys.argv[sys.argv.index("--release") + 1]
    try:
        found, summary = problems(gen, release)
    except SystemExit as stop:
        print(stop, file=sys.stderr)
        return 1
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        print(f"{len(found)} problems", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
