#!/usr/bin/env python3
"""`tools/archive-hpo-forecast.py` keeps what it fetched, and says what it lost, against a local server.

    uv run --no-project python -I tools/test_archive_hpo_forecast.py

A local server plays GFZ's Apache listings under v0102/output. A good fetch stores every csv and
json file with its manifest and one `ok` row, and `verify` passes. Rule 16 of `plans/18`: each
planted defect fails `verify` — a changed byte, a missing file, a stray file, an edited manifest, a
partial issue left behind, a gap of two weeks whose `missed` row was deleted. A 403 logs `refused`
and a missing directory logs `failed`, and neither leaves an issue directory. Standard library only.
"""

from __future__ import annotations

import datetime as dt
import http.server
import importlib.util
import pathlib
import shutil
import tempfile
import threading

TOOLS = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "archive", TOOLS / "archive-hpo-forecast.py"
)
assert spec is not None and spec.loader is not None
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)

T0 = dt.datetime(2026, 12, 5, 0, 30, tzinfo=dt.UTC)
FILES = {
    f"{d}{stem}.{d.split('/')[1]}": f"{d} {stem} issue\n".encode()
    for d in archive.DIRS
    for stem in ("forecast_a", "forecast_b")
}


def apache_listing(directory: str) -> bytes:
    links = [
        '<a href="?C=N;O=D">Name</a>',
        '<a href="/geomagnetism/HpoForecast/v0102/output/">Parent Directory</a>',
    ]
    links += [
        f'<a href="{path.rsplit("/", 1)[1]}">{path.rsplit("/", 1)[1]}</a>  2026-12-05 00:03  1.0K'
        for path in FILES
        if path.rsplit("/", 1)[0] + "/" == directory
    ]
    return ("<html><body><pre>" + "\n".join(links) + "</pre></body></html>").encode()


class Server:
    def __init__(self) -> None:
        self.refuse: set[str] = set()
        self.absent: set[str] = set()
        state = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
                path = self.path.removeprefix("/out/")
                if path in state.refuse:
                    self.send_error(403, "Forbidden")
                    return
                if path in state.absent:
                    self.send_error(404, "Not Found")
                    return
                if path in archive.DIRS:
                    body = apache_listing(path)
                elif path in FILES:
                    body = FILES[path]
                else:
                    self.send_error(404, "Not Found")
                    return
                self.send_response(200)
                self.send_header("Last-Modified", "Sat, 05 Dec 2026 00:03:00 GMT")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/out/"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def fresh(server: Server, root: pathlib.Path, name: str) -> pathlib.Path:
    """An archive with one good fetch at T0."""
    store = root / name
    assert archive.fetch(store, server.base, T0, pause_s=0) == 0
    return store


def issue_dir(store: pathlib.Path) -> pathlib.Path:
    return store / "issues" / T0.strftime("%Y%m%dT%H%M%SZ")


def expect_fail(store: pathlib.Path, words: str) -> None:
    problems = archive.verify(store)
    assert any(words in p for p in problems), (words, problems)


def main() -> int:
    server = Server()
    root = pathlib.Path(tempfile.mkdtemp())
    try:
        store = fresh(server, root, "good")
        stored = sorted(
            p.relative_to(issue_dir(store)).as_posix()
            for p in issue_dir(store).rglob("*")
            if p.is_file()
        )
        assert stored == sorted([*FILES, archive.MANIFEST]), stored
        rows = archive.read_log(store / "log.tsv")
        assert [(r.status, r.count) for r in rows] == [("ok", len(FILES))], rows
        assert archive.verify(store) == [], archive.verify(store)
        print(f"good fetch: {len(FILES)} files, manifest, one ok row, verify clean")

        first = sorted(FILES)[0]
        store = fresh(server, root, "byte")
        target = issue_dir(store) / first
        target.write_bytes(target.read_bytes().replace(b"issue", b"issuE"))
        expect_fail(store, f"{first}: sha256 differs")

        store = fresh(server, root, "missing")
        (issue_dir(store) / first).unlink()
        expect_fail(store, f"{first}: missing")

        store = fresh(server, root, "stray")
        (issue_dir(store) / "Hpo/csv/extra.csv").write_bytes(b"x\n")
        expect_fail(store, "Hpo/csv/extra.csv: not in the manifest")

        store = fresh(server, root, "manifest")
        manifest = issue_dir(store) / archive.MANIFEST
        lines = manifest.read_text().splitlines(keepends=True)
        manifest.write_text("".join(lines[:-1]))
        expect_fail(store, "MANIFEST.tsv: changed since log.tsv recorded it")

        store = fresh(server, root, "partial")
        (store / "issues" / ".partial-20261212T003000Z").mkdir()
        expect_fail(store, "an interrupted fetch")
        print(
            "planted defects: changed byte, missing, stray, manifest, partial — each fails"
        )

        store = fresh(server, root, "gap")
        later = T0 + dt.timedelta(days=15)
        assert archive.fetch(store, server.base, later, pause_s=0) == 0
        rows = archive.read_log(store / "log.tsv")
        assert [(r.status, r.count) for r in rows] == [
            ("ok", len(FILES)),
            ("missed", 1),
            ("ok", len(FILES)),
        ], rows
        assert archive.verify(store) == [], archive.verify(store)
        log = store / "log.tsv"
        log.write_text(
            "".join(
                line
                for line in log.read_text().splitlines(keepends=True)
                if "\tmissed\t" not in line
            )
        )
        expect_fail(store, "1 missed week(s) in the gap, 0 in log.tsv")
        assert archive.missed_weeks(dt.timedelta(days=8)) == 0
        assert archive.missed_weeks(dt.timedelta(days=9)) == 1
        assert archive.missed_weeks(dt.timedelta(days=16)) == 2
        print("gap of 15 days: one missed row; its deletion fails verify")

        store = fresh(server, root, "refused")
        server.refuse = {first}
        assert archive.fetch(store, server.base, later, pause_s=0) == 1
        server.refuse = set()
        rows = archive.read_log(store / "log.tsv")
        assert rows[-1].status == "refused" and "HTTP 403" in rows[-1].note, rows[-1]
        assert sorted(p.name for p in (store / "issues").iterdir()) == [
            issue_dir(store).name
        ]
        assert archive.verify(store) == [], archive.verify(store)

        store = fresh(server, root, "absent")
        server.absent = {"Hs/json/"}
        assert archive.fetch(store, server.base, later, pause_s=0) == 1
        server.absent = set()
        rows = archive.read_log(store / "log.tsv")
        assert rows[-1].status == "failed" and "404" in rows[-1].note, rows[-1]
        assert sorted(p.name for p in (store / "issues").iterdir()) == [
            issue_dir(store).name
        ]
        print("403 logs refused, 404 logs failed; neither leaves an issue directory")
    finally:
        server.httpd.shutdown()
        shutil.rmtree(root)
    print("archive-hpo-forecast: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
