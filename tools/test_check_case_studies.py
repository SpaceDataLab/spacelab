#!/usr/bin/env python3
"""A drifted number, a number of the wrong kind, a missing article or results file fails
`tools/check-case-studies.py`.

    python3 tools/test_check_case_studies.py

Builds a throwaway study that passes, plants each defect, and runs the check itself. Standard
library only, like the check.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_case_studies", Path(__file__).with_name("check-case-studies.py")
)
assert spec is not None and spec.loader is not None
check = importlib.util.module_from_spec(spec)
sys.modules["check_case_studies"] = check
spec.loader.exec_module(check)

SCENARIO = """SCENARIO_VERS = 1.0
COMMENT The mass is 4 kg.
NAME = A 3U study
EPOCH = 2026-06-21T00:00:00
DURATION = 86400 [s]
"""
RESULTS = """SCENARIO_RESULTS_VERS = 1.0
SCENARIO_SHA256 = 61fa35f305e0e86f28a62362ff74002f0e33f9b2eaa4ef2fd1286217f348c5c3
ALTITUDE = 550000 EXACT [m]
BETA = 0.2752900887937477 ENCLOSURE 0.2752900887937477 0.27957796783155286 [rad]
SEASON_START = 0 SAMPLED 1.0000000290095947 [s]
NESZ = 0.0026534979108181075 EXACT
AREA_AT_LEAST = 1 5.3406869167363125 ENCLOSURE 5.340686916735877 5.340686916736753 [sr]
FRACTION = 0.3664763955428423 EXACT
LIFETIME = 231799218.75 SAMPLED 3600 [s]
EQUILIBRIUM = 299.7608755694145 ENCLOSURE 294.64761975299234 299.7608755694145 [K]
COVERAGE = 0.011612657960428074 ESTIMATE 1.1612657960428075e-16
"""
ARTICLE = """# A study

The 3U of 4 kg flies at 550 km from 2026-06-21 for one day, 86400 s (`ESSB-ST-U-007`, `47 CFR 25.283`).
The least β lies between 15.77° and 16.02°, an ENCLOSURE.
The eclipse covers 36.6 % of a revolution; NESZ is -25.8 dB, EXACT.
The median lifetime is 7.35 years, SAMPLED. It meets the 5-year rule, not ours.
Hot: 26.6 °C.
One satellite or more covers 5.34 sr, 42.5 % of the sphere, an ENCLOSURE.
In the long run the target is in view 1.16 % of the time, an ESTIMATE.

```
ALTITUDE = 123456 EXACT [m]
```
"""


def build(root: Path, article: str = ARTICLE) -> Path:
    study = root / check.STUDIES / "demo"
    study.mkdir(parents=True)
    (study / "demo.scn").write_text(SCENARIO, encoding="utf-8")
    (study / "demo.results").write_text(RESULTS, encoding="utf-8")
    (study / check.ARTICLE).write_text(article, encoding="utf-8")
    return study


def problems(article: str = ARTICLE, plant=None) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        study = build(Path(tmp), article)
        if plant is not None:
            plant(study)
        return check.article_problems(study)[0]


def main() -> int:
    failures = []

    def expect(label: str, found: list[str], fragment: str | None) -> None:
        if fragment is None:
            if found:
                failures.append(f"{label}: expected clean, got {found}")
        elif not any(fragment in p for p in found):
            failures.append(f"{label}: expected {fragment!r}, got {found}")

    expect("clean", problems(), None)
    with tempfile.TemporaryDirectory() as tmp:
        _, quoted, skipped = check.article_problems(build(Path(tmp)))
    if (quoted, skipped) != (13, 2):
        failures.append(
            f"counts: expected 13 quoted and 2 skipped, got {quoted}, {skipped}"
        )
    expect(
        "drifted digit",
        problems(ARTICLE.replace("7.35 years", "7.36 years")),
        "7.36 years is no source number of kind SAMPLED",
    )
    expect(
        "more digits than the source rounds to",
        problems(ARTICLE.replace("550 km", "550.1 km")),
        "550.1 km",
    )
    expect(
        "wrong kind",
        problems(ARTICLE.replace("an ENCLOSURE", "EXACT")),
        "of kind EXACT",
    )
    expect(
        "an estimate quoted as sampled",
        problems(ARTICLE.replace("an ESTIMATE", "SAMPLED")),
        "1.16 % is no source number of kind SAMPLED",
    )
    expect(
        "a share of the sphere",
        problems(ARTICLE.replace("42.5 %", "42.6 %")),
        "42.6 % of the sphere",
    )
    expect("wrong unit", problems(ARTICLE.replace("15.77°", "15.77 km")), "15.77 km")
    expect(
        "a number in no source",
        problems(ARTICLE + "\nThe mass is 9999 kg.\n"),
        "9999 kg is no source number",
    )
    expect(
        "an undated day",
        problems(ARTICLE.replace("2026-06-21", "2026-06-22")),
        "2026-06-22 is in no source",
    )
    expect(
        "missing results",
        problems(plant=lambda s: (s / "demo.results").unlink()),
        "no results beside it",
    )
    expect(
        "missing article",
        problems(plant=lambda s: (s / check.ARTICLE).unlink()),
        "missing",
    )
    for f in failures:
        print(f)
    print(f"test_check_case_studies: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
