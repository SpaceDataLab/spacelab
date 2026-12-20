#!/usr/bin/env python3
"""Run the commands behind the SDTM-1 paper's numbers and compare every number with the list.

    uv run --no-project python -I tools/paper-numbers.py --out DIR          # every command
    uv run --no-project python -I tools/paper-numbers.py --out DIR --fast   # the slow ones skipped, by name
    uv run --no-project python -I tools/paper-numbers.py --out DIR --id ID [--id ID]
    uv run --no-project python -I tools/paper-numbers.py --reuse DIR        # compare saved outputs, run nothing
    uv run --no-project python -I tools/paper-numbers.py --check            # offline: the list and the sections

The list is `docs/sdtm1-paper-numbers.toml`; its header explains every field. A number has three copies: the
list, the cited section of `docs/verification.md` and the output of its command. This tool holds all three to
each other:

* `--check` reads the list and the sections only, so it needs no data and runs in `just gates`. It refuses a
  malformed entry, and a number whose section does not print it exactly where `stated` says;
* a run executes each distinct command once, saves what it printed under `--out` for `tools/paper-figures.py`,
  and reads every number out of it with its pattern.

A number agrees when the output, rounded to the digits the list prints, is the list's number. A tie counts as
agreement in both directions, because the output is itself rounded. A number with a `tolerance` agrees inside
it, and the list must give the reason.

Nothing passes silently. A command that fails, a pattern with no match or with more than one, and an output
with fewer digits than the list are failures. A command whose data are not on this disk, and a slow command
under `--fast`, are skips, printed by name; `--strict` makes them failures. A run that compared nothing exits 2.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import tomllib
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = "docs/sdtm1-paper-numbers.toml"
VERIFICATION = "docs/verification.md"
RECORD = "record.json"
TIMEOUT = 3 * 3600

STATES = ("baseline", "R1", "solar-wind", "model-free")
EVIDENCE = ("in-sample", "held-out-fold", "frozen-2020", "external", "count")
PENDING = "blind-pending"
# What a baseline number says R1 does, when it names no twin.
R1_NOTES = ("not run: ", "not stated: ", "unchanged: ")
COSTS = ("fast", "slow")
NUMBER_KEYS = {
    "id",
    "value",
    "metric",
    "set",
    "numerator",
    "denominator",
    "state",
    "r1",
    "evidence",
    "section",
    "stated",
    "command",
    "block",
    "pattern",
    "tolerance",
    "reason",
}
REQUIRED = (
    "value",
    "metric",
    "set",
    "state",
    "evidence",
    "section",
    "stated",
    "command",
    "pattern",
)
COMMAND_KEYS = {"id", "run", "cost", "data"}
PENDING_KEYS = {"id", "metric", "set", "evidence", "protocol"}

# The public tree's marker, spelt in two pieces: `tools/cut-public-tree.py` deletes every line that carries it.
PRIVATE = "@" + "private"
# A thousands group is a space and exactly three digits, as the sections print it.
NUMBER = re.compile(r"[+-]?\d{1,3}(?: \d{3})+(?![\d.])|[+-]?\d+(?:\.\d+)?")


@dataclass
class Report:
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def plain(text: str) -> str:
    """Typography out: the minus sign, hard spaces, emphasis, code marks and line breaks."""
    for old, new in (
        ("−", "-"),
        (" ", " "),
        (" ", " "),
        ("**", ""),
        ("`", ""),
        ("\\|", "|"),
    ):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text)


def numbers(text: str) -> list[Decimal]:
    return [Decimal(found.replace(" ", "")) for found in NUMBER.findall(plain(text))]


def cells(value: object) -> list[str]:
    """A value as the texts its `stated` places, one per `{}`."""
    return [str(part) for part in value] if isinstance(value, list) else [str(value)]


def listed(number: dict) -> list[Decimal]:
    return [found for cell in cells(number["value"]) for found in numbers(cell)]


def digits(value: Decimal) -> int:
    return max(0, -int(value.as_tuple().exponent))


def disagreement(
    listed_value: Decimal, printed: Decimal, tolerance: Decimal | None
) -> str | None:
    """Why `printed` is not `listed_value`, or None when it is."""
    if digits(printed) < digits(listed_value):
        return (
            f"the output prints {printed}, fewer digits than the list's {listed_value}"
        )
    allowed = (
        Decimal(1).scaleb(-digits(listed_value)) / 2 if tolerance is None else tolerance
    )
    if digits(printed) == digits(listed_value) and tolerance is None:
        allowed = Decimal(0)
    if abs(printed - listed_value) <= allowed:
        return None
    return f"the list says {listed_value}, the output prints {printed}"


def region(text: str, header: str) -> str:
    """The one block of `text` that starts at the line matching `header`, up to the next blank line."""
    starts = [found.start() for found in re.finditer(header, text, re.MULTILINE)]
    if len(starts) != 1:
        raise LookupError(f"block {header!r} matches {len(starts)} times, not once")
    return re.split(r"\n[ \t]*\n", text[starts[0] :], maxsplit=1)[0]


def read_number(number: dict, output: str) -> str | None:
    """Why the output does not print this number, or None when it does."""
    output = output.replace("−", "-")
    try:
        text = region(output, number["block"]) if "block" in number else output
    except LookupError as error:
        return str(error)
    found = list(re.finditer(number["pattern"], text, re.MULTILINE))
    if len(found) != 1:
        return f"pattern {number['pattern']!r} matches {len(found)} times, not once"
    tolerance = Decimal(str(number["tolerance"])) if "tolerance" in number else None
    wanted = listed(number)
    for want, group in zip(wanted, found[0].groups(), strict=True):
        printed = numbers(group)
        if len(printed) != 1:
            return f"the pattern read {group!r}, which is not one number"
        why = disagreement(want, printed[0], tolerance)
        if why is not None:
            return why
    return None


def sections(text: str) -> dict[str, str]:
    """`10.36` -> its text, without the blocks the public tree does not carry."""
    text = re.sub(
        rf"^[^\n]*{PRIVATE}-begin.*?{PRIVATE}-end[^\n]*$",
        "",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    text = "\n".join(line for line in text.splitlines() if PRIVATE not in line)
    pieces = re.split(r"^(?=#{2,3} )", text, flags=re.MULTILINE)
    found: dict[str, str] = {}
    for piece in pieces:
        name = re.match(r"### (\d+\.\d+) ", piece)
        if name:
            found[name.group(1)] = plain(piece)
    return found


def statement(stated: str, values: list[str] | None) -> re.Pattern[str]:
    """`stated` as a pattern: `{}` is a value (any number when None), `{*}` is any text up to 400 characters."""
    out, taken = "", 0
    for piece in re.split(r"(\{\*?\})", plain(stated)):
        if piece == "{*}":
            out += r".{0,400}?"
        elif piece == "{}":
            wild = r"([+-]?\d[\d .,+\[\]-]*)"
            out += (
                wild
                if values is None
                else r"(?<![\d.])" + re.escape(plain(values[taken])) + r"(?![\d.]*\d)"
            )
            taken += 1
        else:
            out += re.escape(piece)
    return re.compile(out)


def check_statement(number: dict, texts: dict[str, str]) -> str | None:
    section = number["section"]
    if section not in texts:
        return f"{VERIFICATION} has no §{section}"
    count = len(
        statement(number["stated"], cells(number["value"])).findall(texts[section])
    )
    if count == 1:
        return None
    if count > 1:
        return (
            f"§{section} states it {count} times at {number['stated']!r}; say which one"
        )
    other = statement(number["stated"], None).search(texts[section])
    if other is None:
        return f"§{section} has no text {number['stated']!r}"
    said = " / ".join(group.strip() for group in other.groups())
    return f"the list says {' / '.join(cells(number['value']))}, §{section} says {said}"


def check_number(
    number: dict, commands: dict[str, dict], states: dict[str, str]
) -> list[str]:
    problems = [f"no `{key}`" for key in REQUIRED if not number.get(key)]
    problems += [f"unknown key `{key}`" for key in sorted(set(number) - NUMBER_KEYS)]
    if problems:
        return problems
    for key, allowed in (("state", STATES), ("evidence", EVIDENCE)):
        if number[key] not in allowed:
            problems.append(f"{key} {number[key]!r} is not one of {', '.join(allowed)}")
    if number["command"] not in commands:
        problems.append(f"command {number['command']!r} is not listed")
    if ("numerator" in number) != ("denominator" in number):
        problems.append("a ratio names its numerator and its denominator")
    if ("tolerance" in number) != bool(number.get("reason")):
        problems.append("a tolerance and its reason come together")
    if number["state"] == "baseline":
        note = number.get("r1", "")
        twin = re.match(r"twin (\S+)$", note)
        if twin and states.get(twin.group(1)) != "R1":
            problems.append(
                f"r1 names {twin.group(1)!r}, which is not an R1 number of the list"
            )
        elif not twin and not note.startswith(R1_NOTES):
            problems.append(
                "a baseline number says in `r1` what R1 does: twin ID, "
                + ", ".join(f"{prefix}…" for prefix in R1_NOTES)
            )
    elif "r1" in number:
        problems.append("`r1` belongs to a baseline number")
    if number["stated"].count("{}") != len(cells(number["value"])):
        problems.append("`stated` needs one {} per value")
    if not listed(number):
        problems.append("the value holds no number")
    for key in ("pattern", "block"):
        try:
            groups = re.compile(number.get(key, "")).groups
        except re.error as error:
            problems.append(f"{key} does not compile: {error}")
            continue
        if key == "pattern" and groups != len(listed(number)):
            problems.append(
                f"the pattern has {groups} groups for {len(listed(number))} numbers"
            )
    return problems


def expand(path: str, sets: dict[str, list[str]]) -> list[str]:
    for name, members in sets.items():
        if "{" + name + "}" in path:
            return [
                whole
                for member in members
                for whole in expand(path.replace("{" + name + "}", member), sets)
            ]
    return [path]


def check_command(command: dict, sets: dict[str, list[str]], root: Path) -> list[str]:
    problems = [f"no `{key}`" for key in ("run", "cost", "data") if key not in command]
    problems += [f"unknown key `{key}`" for key in sorted(set(command) - COMMAND_KEYS)]
    if problems:
        return problems
    if command["cost"] not in COSTS:
        problems.append(f"cost {command['cost']!r} is not one of {', '.join(COSTS)}")
    scripts = re.findall(r"tools/[\w./-]+\.py", command["run"])
    if not scripts:
        problems.append("the command runs no tool of this repository")
    problems += [
        f"{script} does not exist"
        for script in scripts
        if not (root / script).is_file()
    ]
    for path in command["data"]:
        problems += [
            f"{one!r} names no set" for one in expand(path, sets) if "{" in one
        ]
    return problems


def duplicates(entries: list[dict]) -> list[str]:
    seen: set[str] = set()
    twice = []
    for entry in entries:
        name = entry.get("id", "")
        if not name or name in seen:
            twice.append(f"{name or '(no id)'}: an id is given once")
        seen.add(name)
    return twice


def check(listing: dict, verification: str, root: Path) -> list[str]:
    """Every structural problem of the list, and every number its section does not state."""
    commands, entries = listing.get("commands", []), listing.get("numbers", [])
    pending, sets = listing.get("pending", []), listing.get("sets", {})
    problems = duplicates(commands) + duplicates(entries + pending)
    if problems:
        return problems
    if not entries:
        return [f"{LIST} lists no number"]
    by_id = {command["id"]: command for command in commands}
    for command in commands:
        problems += [
            f"command {command['id']}: {p}" for p in check_command(command, sets, root)
        ]
    for name in sorted(set(by_id) - {number.get("command") for number in entries}):
        problems.append(f"command {name}: no number reads it")
    texts = sections(verification)
    states = {number["id"]: number.get("state", "") for number in entries}
    for number in entries:
        found = check_number(number, by_id, states)
        if not found:
            why = check_statement(number, texts)
            found = [] if why is None else [why]
        problems += [f"{number['id']}: {p}" for p in found]
    for entry in pending:
        if set(entry) != PENDING_KEYS or entry["evidence"] != PENDING:
            keys = ", ".join(sorted(PENDING_KEYS))
            problems.append(
                f"{entry['id']}: a pending entry has exactly {keys}, evidence {PENDING!r} and no value"
            )
    return problems


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commit(root: Path) -> str:
    done = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=12"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() or "not a git checkout"


def run_command(command: dict, out: Path, root: Path) -> tuple[str | None, dict]:
    """Run one command and save what it printed; returns why it failed, if it did, and its record."""
    argv = [part.replace("{out}", str(out)) for part in shlex.split(command["run"])]
    saved = out / f"{command['id']}.txt"
    entry: dict = {"run": command["run"]}
    try:
        with (
            saved.open("wb") as stdout,
            (out / f"{command['id']}.err").open("wb") as stderr,
        ):
            done = subprocess.run(
                argv,
                cwd=root,
                stdout=stdout,
                stderr=stderr,
                timeout=TIMEOUT,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"{type(error).__name__}: {error}", entry
    entry |= {"exit": done.returncode, "sha256": digest(saved)}
    if done.returncode != 0:
        return f"exit {done.returncode}, see {command['id']}.err", entry
    return None, entry


def saved_output(command: dict, out: Path, record: dict) -> str | None:
    """Why the saved output of this command cannot be read, or None when it can."""
    entry = record.get("commands", {}).get(command["id"])
    if entry is None:
        return "no saved output"
    if entry["run"] != command["run"]:
        return "the saved output is another command's: the list has changed since"
    if entry.get("exit") != 0:
        return f"the saved run failed with exit {entry.get('exit')}"
    path = out / f"{command['id']}.txt"
    if not path.is_file() or digest(path) != entry["sha256"]:
        return "the saved output is gone or was edited after the run"
    return None


def compare(listing: dict, args: argparse.Namespace, root: Path, out: Path) -> Report:
    report = Report()
    sets = listing.get("sets", {})
    wanted = [n for n in listing["numbers"] if not args.id or n["id"] in args.id]
    path = out / RECORD
    record: dict = (
        json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    )
    record.setdefault("commands", {})
    for command in listing["commands"]:
        mine = [number for number in wanted if number["command"] == command["id"]]
        if not mine:
            continue
        names = ", ".join(number["id"] for number in mine)
        if args.reuse is not None:
            why = saved_output(command, out, record)
        else:
            if args.fast and command["cost"] == "slow":
                report.skipped.append(
                    f"{command['id']}: slow, and --fast was given ({names})"
                )
                continue
            paths = [one for item in command["data"] for one in expand(item, sets)]
            missing = [one for one in paths if not (root / one).exists()]
            if missing:
                report.skipped.append(
                    f"{command['id']}: no {missing[0]} on this disk ({names})"
                )
                continue
            print(f"run {command['id']}", flush=True)
            why, entry = run_command(command, out, root)
            entry |= {
                "commit": commit(root),
                "data": {
                    one: digest(root / one) for one in paths if (root / one).is_file()
                },
            }
            record["commands"][command["id"]] = entry
            path.write_text(
                json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
        if why is not None:
            report.failed += [
                f"{number['id']}: {command['id']}: {why}" for number in mine
            ]
            continue
        output = (out / f"{command['id']}.txt").read_text(
            encoding="utf-8", errors="replace"
        )
        for number in mine:
            why = read_number(number, output)
            if why is None:
                report.passed.append(number["id"])
            else:
                report.failed.append(f"{number['id']}: {why}")
    return report


def arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--out", type=Path, help="run the commands and save what they print here"
    )
    mode.add_argument(
        "--reuse", type=Path, help="compare the outputs saved here, and run nothing"
    )
    mode.add_argument(
        "--check", action="store_true", help="the list and the sections, offline"
    )
    parser.add_argument(
        "--fast", action="store_true", help="skip the slow commands, by name"
    )
    parser.add_argument(
        "--id", action="append", default=[], help="only this number; repeatable"
    )
    parser.add_argument("--strict", action="store_true", help="a skip is a failure")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    args = arguments(argv)
    listing = tomllib.loads((root / LIST).read_text(encoding="utf-8"))
    problems = check(listing, (root / VERIFICATION).read_text(encoding="utf-8"), root)
    for problem in problems:
        print(f"LIST {problem}")
    pending = len(listing.get("pending", []))
    count = len(listing.get("numbers", []))
    if args.check:
        print(
            f"paper numbers: {count} numbers, {pending} pending, {len(problems)} problems"
        )
        return 1 if problems else 0
    if problems:
        print("the list is not sound, so nothing was run")
        return 1
    unknown = set(args.id) - {number["id"] for number in listing["numbers"]}
    if unknown:
        print(f"no such number: {', '.join(sorted(unknown))}")
        return 2
    out = (args.reuse if args.reuse is not None else args.out).resolve()
    if args.reuse is None:
        out.mkdir(parents=True, exist_ok=True)
    report = compare(listing, args, root, out)
    for line in report.skipped:
        print(f"SKIP {line}")
    for line in report.failed:
        print(f"FAIL {line}")
    source = (
        "saved outputs, nothing run" if args.reuse is not None else f"outputs in {out}"
    )
    print(
        f"paper numbers: {len(report.passed)} agree, {len(report.failed)} fail, "
        f"{len(report.skipped)} commands skipped, {pending} pending the blind data ({source})"
    )
    if report.failed or (args.strict and report.skipped):
        return 1
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
