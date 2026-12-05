#!/usr/bin/env python3
"""Archive GFZ's experimental Hpo forecast, one issue per fetch (plans/18 Ф18.B-7′).

    uv run --no-project python -I tools/archive-hpo-forecast.py fetch  [--archive DIR]
    uv run --no-project python -I tools/archive-hpo-forecast.py verify [--archive DIR]

GFZ issues its 72-hour Hp30, Hp60 and Kp forecast every hour and keeps only the current issue, so an
issue not fetched is lost. Register row `gfz-hpo-forecast` (docs/provenance.md): GFZ states no
licence, so the class is `internal-only`, the archive lives outside both repositories (by default
~/Documents/data/spacelab/gfz-hpo-forecast) and nothing of it is committed. The fetch runs from the
workstation, weekly, by a timer or by hand; never from a public runner.

`fetch` lists the csv and json directories of apo, H, Hpo, Hs and trafficlight under v0102/output,
one request at a time, and downloads every file into a temporary directory that is renamed to
issues/<fetch time> only when complete. It writes the issue's MANIFEST.tsv (path, bytes, sha256,
Last-Modified) and appends a row to log.tsv. A failure leaves no issue directory and logs a `failed`
row; an HTTP 403 or 429 logs `refused` and is not retried. A good fetch more than eight days after
the previous good one first logs a `missed` row with the number of weekly issues lost.

`verify` re-hashes every stored file against its manifest and every manifest against log.tsv. It
exits 1 on a changed, missing or extra file, a partial issue, or a gap between good fetches whose
`missed` rows do not count it. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import math
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE = "https://isdc-data.gfz.de/geomagnetism/HpoForecast/v0102/output/"
DIRS = tuple(
    f"{product}/{form}/"
    for product in ("apo", "H", "Hpo", "Hs", "trafficlight")
    for form in ("csv", "json")
)
DEFAULT_ARCHIVE = Path.home() / "Documents/data/spacelab/gfz-hpo-forecast"
USER_AGENT = "spacelab-hpo-archive/1 (weekly, one request at a time)"
WEEK = dt.timedelta(days=7)
SLACK = dt.timedelta(days=1)
PAUSE_S = 0.5
MANIFEST = "MANIFEST.tsv"
LOG_HEADER = "time_utc\tstatus\tissue\tcount\tmanifest_sha256\tnote\n"
STATUSES = ("ok", "missed", "failed", "refused")
# Apache's listing: a file or directory link is relative; the parent and sort links are not.
HREF = re.compile(r'<a href="([^"?/][^"/]*)">')


class Refused(Exception):
    """The host answered 403 or 429: logged, never retried or worked around."""


@dataclass(frozen=True, slots=True)
class LogRow:
    time: dt.datetime
    status: str
    issue: str
    count: int
    manifest: str
    note: str


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def missed_weeks(gap: dt.timedelta) -> int:
    """Weekly issues lost between two good fetches `gap` apart; a day late is not a loss."""
    return max(0, math.ceil((gap - WEEK - SLACK) / WEEK))


def read_log(path: Path) -> list[LogRow]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] + "\n" != LOG_HEADER:
        raise ValueError(f"{path}: not an archive log (header {lines[:1]})")
    rows = []
    for n, line in enumerate(lines[1:], start=2):
        cells = line.split("\t")
        if len(cells) != 6 or cells[1] not in STATUSES:
            raise ValueError(f"{path}:{n}: malformed row {line!r}")
        rows.append(
            LogRow(
                dt.datetime.fromisoformat(cells[0]),
                cells[1],
                cells[2],
                int(cells[3]),
                cells[4],
                cells[5],
            )
        )
    return rows


def append_log(path: Path, row: LogRow) -> None:
    if not path.exists():
        path.write_text(LOG_HEADER, encoding="utf-8")
    note = row.note.replace("\t", " ").replace("\n", " ")
    with path.open("a", encoding="utf-8") as log:
        log.write(
            f"{row.time.isoformat(timespec='seconds')}\t{row.status}\t{row.issue}\t"
            f"{row.count}\t{row.manifest}\t{note}\n"
        )


def get(url: str) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read(), response.headers.get("Last-Modified", "")
    except urllib.error.HTTPError as error:
        if error.code in (403, 429):
            raise Refused(f"HTTP {error.code} on {url}") from error
        raise


def listing(base: str, directory: str) -> list[str]:
    body, _ = get(base + directory)
    names = sorted(
        {n for n in HREF.findall(body.decode()) if n.endswith((".csv", ".json"))}
    )
    if not names:
        raise ValueError(f"{base + directory}: the listing names no csv or json file")
    return names


def fetch(
    archive: Path,
    base: str = BASE,
    now: dt.datetime | None = None,
    pause_s: float = PAUSE_S,
) -> int:
    now = (now or dt.datetime.now(dt.UTC)).replace(microsecond=0)
    issue = now.strftime("%Y%m%dT%H%M%SZ")
    issues = archive / "issues"
    issues.mkdir(parents=True, exist_ok=True)
    log = archive / "log.tsv"
    last_ok = max((r.time for r in read_log(log) if r.status == "ok"), default=None)
    partial = issues / f".partial-{issue}"
    try:
        rows = []
        size = 0
        for directory in DIRS:
            for name in listing(base, directory):
                body, modified = get(base + directory + name)
                path = partial / directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
                size += len(body)
                rows.append(
                    f"{directory}{name}\t{len(body)}\t{sha256(body)}\t{modified}\n"
                )
                time.sleep(pause_s)
        manifest = ("path\tbytes\tsha256\tlast_modified\n" + "".join(rows)).encode()
        (partial / MANIFEST).write_bytes(manifest)
        partial.rename(issues / issue)
    except Refused as error:
        shutil.rmtree(partial, ignore_errors=True)
        append_log(log, LogRow(now, "refused", "", 0, "", str(error)))
        print(f"refused: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        shutil.rmtree(partial, ignore_errors=True)
        append_log(
            log, LogRow(now, "failed", "", 0, "", f"{type(error).__name__}: {error}")
        )
        print(f"failed: {error}", file=sys.stderr)
        return 1
    if last_ok is not None and (lost := missed_weeks(now - last_ok)):
        note = f"no good fetch between {last_ok.isoformat()} and {now.isoformat()}"
        append_log(log, LogRow(now, "missed", "", lost, "", note))
    append_log(log, LogRow(now, "ok", issue, len(rows), sha256(manifest), ""))
    print(f"issues/{issue}: {len(rows)} files, {size} bytes")
    return 0


def verify(archive: Path) -> list[str]:
    """Every problem of the archive, one line each; an empty list is a sound archive."""
    problems: list[str] = []
    rows = read_log(archive / "log.tsv")
    for a, b in zip(rows, rows[1:]):
        if b.time < a.time:
            problems.append(
                f"log.tsv: {b.time.isoformat()} comes after {a.time.isoformat()}"
            )
    good = [r for r in rows if r.status == "ok"]
    issues = archive / "issues"
    on_disk = {p.name for p in issues.iterdir()} if issues.exists() else set()
    for name in sorted(on_disk - {r.issue for r in good}):
        kind = (
            "an interrupted fetch" if name.startswith(".partial-") else "not in log.tsv"
        )
        problems.append(f"issues/{name}: {kind}")
    for row in good:
        problems += verify_issue(issues / row.issue, row)
    for a, b in zip(good, good[1:]):
        lost = missed_weeks(b.time - a.time)
        logged = sum(
            r.count for r in rows if r.status == "missed" and a.time < r.time <= b.time
        )
        if logged != lost:
            problems.append(
                f"{a.issue} → {b.issue}: {lost} missed week(s) in the gap, "
                f"{logged} in log.tsv"
            )
    return problems


def verify_issue(directory: Path, row: LogRow) -> list[str]:
    manifest = directory / MANIFEST
    if not manifest.is_file():
        return [f"{row.issue}: no {MANIFEST}"]
    text = manifest.read_bytes()
    problems = []
    if sha256(text) != row.manifest:
        problems.append(f"{row.issue}/{MANIFEST}: changed since log.tsv recorded it")
    listed = {}
    for line in text.decode().splitlines()[1:]:
        path, size, digest, _ = line.split("\t")
        listed[path] = (int(size), digest)
    if len(listed) != row.count:
        problems.append(
            f"{row.issue}: {len(listed)} files listed, log.tsv says {row.count}"
        )
    present = {
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    } - {MANIFEST}
    for path in sorted(present - listed.keys()):
        problems.append(f"{row.issue}/{path}: not in the manifest")
    for path, (size, digest) in sorted(listed.items()):
        stored = directory / path
        if not stored.is_file():
            problems.append(f"{row.issue}/{path}: missing")
        elif sha256(body := stored.read_bytes()) != digest or len(body) != size:
            problems.append(f"{row.issue}/{path}: sha256 differs from the manifest")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("fetch", "verify"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    if args.command == "fetch":
        return fetch(args.archive)
    problems = verify(args.archive)
    for line in problems:
        print(line)
    rows = read_log(args.archive / "log.tsv")
    good = [r for r in rows if r.status == "ok"]
    lost = sum(r.count for r in rows if r.status == "missed")
    span = f", {good[0].issue} … {good[-1].issue}" if good else ""
    print(
        f"{len(good)} issues, {sum(r.count for r in good)} files, {lost} missed weeks{span}: "
        + ("FAIL" if problems else "ok")
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
