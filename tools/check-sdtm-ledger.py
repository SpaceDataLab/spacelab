#!/usr/bin/env python3
"""The selection ledger counts every form the SDTM-1 harness has read (`plans/18` Ф30.P, rules 17 and 24).

The harness reads a form only by name: `tools/evaluate-sdtm.py run --field` accepts a key of `FIELDS` and
nothing else, and `tools/uncertainty-scores.py` scores the methods of `METHODS`. Those two registries are
the harness's log of forms. `docs/sdtm-selection-ledger.md`'s section "Every form the harness has read"
holds one row per key, and its bold count line states how many there are and how many were first read
since 2026-11-11. This check is red when:

* a registry key has no row, or a row names no key, or a key has two rows;
* the count line differs from the rows, or its "since" number from the rows dated on or after that day;
* the sentence that splits the "since" number by registry ("Since then it has read N fields of the density
  and M rival uncertainties") differs from the rows of each registry dated on or after that day;
* a run directory under `data/validation/sdtm-eval/` that holds a fold's `.npz` names no `FIELDS` key
  (`-legacy` stripped). The results are never committed, so where the directory is absent this part is
  skipped and the output says so.

The registries are read from the source text with `ast`, never imported: the tools need numpy, and the
gate does not.

    python3 tools/check-sdtm-ledger.py --check

Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEDGER = "docs/sdtm-selection-ledger.md"
SECTION = "## Every form the harness has read"
# (file, the module-level name of its registry)
REGISTRIES = (
    ("tools/evaluate-sdtm.py", "FIELDS"),
    ("tools/uncertainty-scores.py", "METHODS"),
)
RUNS = "data/validation/sdtm-eval"
SINCE = "2026-11-11"
COUNT = re.compile(
    r"\*\*(\d+) forms in the harness's registries, (\d+) of them read since "
    + re.escape(SINCE)
    + r"\.\*\*"
)
SPLIT = re.compile(
    r"Since\s+then\s+it\s+has\s+read\s+(\d+)\s+fields\s+of\s+the\s+density\s+and\s+(\d+)\s+rival\s+"
    r"uncertainties\."
)
# The split sentence's two numbers, in its order, by the registry file each counts.
SPLIT_REGISTRIES = ("evaluate-sdtm.py", "uncertainty-scores.py")
ROW = re.compile(r"^\| `([\w-]+)` \| `([\w.-]+)` \| (\d{4}-\d{2}-\d{2}) \|")


class Malformed(ValueError):
    """A registry or the ledger section is not in the shape this check reads."""


def registry_keys(source: str, name: str, where: str) -> list[str]:
    """The string keys of the dict, or the strings of the tuple, assigned to `name` at module level."""
    found = None
    for node in ast.parse(source).body:
        target = (
            node.targets[0]
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            else node.target
            if isinstance(node, ast.AnnAssign)
            else None
        )
        if isinstance(target, ast.Name) and target.id == name:
            if found is not None:
                raise Malformed(f"{where}: `{name}` is assigned twice")
            found = node.value
    if found is None:
        raise Malformed(f"{where}: no module-level `{name}`")
    items = (
        found.keys
        if isinstance(found, ast.Dict)
        else found.elts
        if isinstance(found, ast.Tuple)
        else None
    )
    if items is None:
        raise Malformed(f"{where}: `{name}` is not a dict or tuple literal")
    keys = []
    for item in items:
        if not (isinstance(item, ast.Constant) and isinstance(item.value, str)):
            raise Malformed(f"{where}: a key of `{name}` is not a string literal")
        keys.append(item.value)
    return keys


def ledger_rows(
    text: str,
) -> tuple[tuple[int, int], tuple[int, int], list[tuple[str, str, str]]]:
    """The section's count line, its split sentence and its rows: (form, registry file name, first read)."""
    if text.count(SECTION + "\n") != 1:
        raise Malformed(f"{LEDGER}: the section `{SECTION}` must occur exactly once")
    body = text.split(SECTION + "\n", 1)[1].split("\n## ", 1)[0]
    counts = COUNT.findall(body)
    if len(counts) != 1:
        raise Malformed(f"{LEDGER}: one count line of the form {COUNT.pattern}")
    splits = SPLIT.findall(body)
    if len(splits) != 1:
        raise Malformed(f"{LEDGER}: one split sentence of the form {SPLIT.pattern}")
    rows = []
    for line in body.splitlines():
        if not line.startswith("| `"):
            continue
        match = ROW.match(line)
        if match is None:
            raise Malformed(f"{LEDGER}: a row not of the form {ROW.pattern}: {line}")
        rows.append(match.groups())
    total, since = counts[0]
    fields, methods = splits[0]
    return (int(total), int(since)), (int(fields), int(methods)), rows


def check(root: pathlib.Path) -> tuple[list[str], list[str]]:
    """Problems, and notes on what was not checked and why."""
    problems, notes = [], []
    registered: dict[tuple[str, str], None] = {}
    fields: set[str] = set()
    for rel, name in REGISTRIES:
        keys = registry_keys((root / rel).read_text(encoding="utf-8"), name, rel)
        for key in keys:
            registered[(pathlib.PurePosixPath(rel).name, key)] = None
        if name == "FIELDS":
            fields = set(keys)
    (total, since), split, rows = ledger_rows(
        (root / LEDGER).read_text(encoding="utf-8")
    )
    seen: dict[tuple[str, str], int] = {}
    for form, registry, _ in rows:
        seen[(registry, form)] = seen.get((registry, form), 0) + 1
    for key, n in seen.items():
        if n > 1:
            problems.append(f"{LEDGER}: `{key[1]}` ({key[0]}) has {n} rows")
        if key not in registered:
            problems.append(f"{LEDGER}: `{key[1]}` names no key of {key[0]}'s registry")
    for key in registered:
        if key not in seen:
            problems.append(
                f"{LEDGER}: {key[0]}'s `{key[1]}` has no row; a form the harness can read enters the "
                "ledger before its numbers are read"
            )
    if total != len(rows):
        problems.append(
            f"{LEDGER}: the count line says {total} forms, the table holds {len(rows)}"
        )
    dated = sum(first >= SINCE for _, _, first in rows)
    if since != dated:
        problems.append(
            f"{LEDGER}: the count line says {since} read since {SINCE}, the table dates {dated}"
        )
    for stated, registry in zip(split, SPLIT_REGISTRIES, strict=True):
        dated_here = sum(first >= SINCE for _, name, first in rows if name == registry)
        if stated != dated_here:
            problems.append(
                f"{LEDGER}: the split sentence says {stated} of {registry}'s forms read since {SINCE}, "
                f"the table dates {dated_here}"
            )
    runs = root / RUNS
    if runs.is_dir():
        for directory in sorted(p for p in runs.iterdir() if p.is_dir()):
            if not any(directory.glob("*.npz")):
                continue
            name = directory.name.removesuffix("-legacy")
            if name not in fields:
                problems.append(
                    f"{RUNS}/{directory.name}: a harness run of a form that `FIELDS` no longer holds"
                )
    else:
        notes.append(f"{RUNS}: not on disk, so the run directories were not checked")
    return problems, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on any problem")
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    args = parser.parse_args()
    try:
        problems, notes = check(args.root)
    except Malformed as error:
        problems, notes = [str(error)], []
    for line in problems + notes:
        print(line)
    print(f"selection ledger: {len(problems)} problems")
    return 1 if problems and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
