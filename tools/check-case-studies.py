#!/usr/bin/env python3
"""Every number a case-study article quotes comes from its study's results or scenario (Ф31.S).

Each directory of `case-studies/` holds one study: one or more scenarios `*.scn`, the results
`*.results` the scenario crate wrote for each, and the article `article.md`. `--check` fails when:

  * a study has no article, no scenario, or a scenario without its results;
  * a number of the article's prose or tables is not a source number rounded to the digits the
    article writes, in the article's unit (below);
  * a line of the article that names one kind (`EXACT`, `ENCLOSURE`, `SAMPLED`, `ESTIMATE`) quotes
    a number that matches no source number of that kind and no input: a table row names the kind of
    its result and may state the conditions it holds under.

**The sources.** A results line `KEY = <number> <KIND> ...` gives every number on it that kind; an
enclosure's ends, a sample's error and an estimate's tolerance are on the same line, so they carry
its kind too. A scenario
line `KEY = value`, and a `COMMENT` line, which states where an input comes from (the mass a
ballistic coefficient was formed with), give their numbers the kind `INPUT`.

**What the article quotes.** Every number outside fenced code, inline code, link targets and HTML
comments, except one glued to a word (`3U`, `J2`, `Ф31.S`, `ESSB-ST-U-007`, `5-year`): those are
names, not quantities. A date `YYYY-MM-DD` is one token and must occur in a source as written.
Citations, times of day and other numbers that are not quantities go in inline code.

**Rounding and units.** A quote `q` written with `d` decimals (`d` of the mantissa in `q × 10ⁿ`)
matches a source value `v` when `|v/f − q| ≤ ½·10⁻ᵈ` for a scale `f` the unit word after the quote
allows: `km` is 10³ of the results' metres or the scenario's kilometres, `deg` and `°` π/180 of a
radian or a scenario degree, `min`, `h`, `days`, `years` (Julian, 365.25 days) of a second, `/yr` a
rate per second over a Julian year, `%` of a fraction, and so on (`UNITS`); `dB` is `10 log₁₀ v`,
`°C` is `v − 273.15` of a kelvin, and `% of the sphere` is `100 v/(4π)` of a steradian. A number
of a list or a range takes the unit the list ends with (`9.09, 11.01 and 11.50 years`); a quote with
no unit word matches at scale 1. A date counts wherever a results or scenario line writes it, kind
or not (an input file's first day).

    python3 tools/check-case-studies.py           # each article's counts
    python3 tools/check-case-studies.py --check   # exit 1 on a number with no source

Standard library only.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys

STUDIES = "case-studies"
ARTICLE = "article.md"
KINDS = ("EXACT", "ENCLOSURE", "SAMPLED", "ESTIMATE")
INPUT = "INPUT"
JULIAN_YEAR = 365.25 * 86_400.0

# The scales a unit word allows: a quote q in that unit is a source value v at v / scale.
UNITS: dict[str, tuple[float, ...]] = {
    "m": (1.0,),
    "km": (1e3, 1.0),
    "mm": (1e-3, 1.0),
    "um": (1e-6, 1.0),
    "µm": (1e-6, 1.0),
    "nm": (1e-9, 1.0),
    "m²": (1.0,),
    "km²": (1e6,),
    "rad": (1.0,),
    "deg": (math.pi / 180.0, 1.0),
    "°": (math.pi / 180.0, 1.0),
    "s": (1.0,),
    "ms": (1e-3,),
    "µs": (1e-6, 1.0),
    "min": (60.0,),
    "h": (3_600.0,),
    "days": (86_400.0,),
    "years": (JULIAN_YEAR,),
    "/yr": (1.0 / JULIAN_YEAR,),
    "Hz": (1.0,),
    "kHz": (1e3,),
    "MHz": (1e6,),
    "GHz": (1e9,),
    "W": (1.0,),
    "J": (1.0,),
    "kJ": (1e3,),
    "Wh": (3_600.0, 1.0),
    "K": (1.0,),
    "m/s": (1.0,),
    "sr": (1.0,),
    "%": (1e-2,),
}
# What may stand between the numbers of a list or a range and the unit they share.
JOINERS = {",", "to", "and", "–", "±"}
LIST_TOKEN = re.compile(r"[-−]?\d+(?:\.\d+)?(?:e[-+]?\d+)?|°C|°|%|[A-Za-zµ²/]+|[,–±]|\S")
# A solid angle as a share of the sphere: `42.5 % of the sphere` is 0.425 · 4π sr.
OF_THE_SPHERE = " of the sphere"
KNOWN = {*UNITS, "dB", "°C"}
SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
NUMBER = (
    r"[-−]?\d+(?:\.\d+)?(?:(?:e[-+]?\d+)|(?: ?× ?10(?:\^?[-−]?\d+|[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?"
)
DATE = r"\d{4}-\d{2}-\d{2}"
# A quote and the unit word after it.
QUOTE = re.compile(
    rf"(?<![\d.])(?P<num>{DATE}|{NUMBER})(?!\d)(?:\s?(?P<unit>°C|°|%|[A-Za-zµ²/]+))?"
)
SOURCE_NUMBER = re.compile(rf"(?<![\w.]){DATE}|(?<![\w.]){NUMBER}(?![\w.])")
LINE = re.compile(r"^(?P<key>[A-Z][A-Z0-9_]*) = (?P<value>.*)$")
FENCE = re.compile(r"^```.*?^```", re.M | re.S)
CODE = re.compile(r"`[^`\n]*`")
LINK_TARGET = re.compile(r"\]\([^)\s]*\)")
COMMENT = re.compile(r"<!--.*?-->", re.S)


def parse(token: str) -> tuple[float, int]:
    """The value of a number as written, and its decimals: of the mantissa when it has an exponent,
    less the exponent."""
    token = token.replace("−", "-").translate(SUPERSCRIPT)
    m = re.fullmatch(
        r"(?P<mant>-?\d+(?:\.(?P<frac>\d+))?)(?:e(?P<e1>[-+]?\d+)| ?× ?10\^?(?P<e2>-?\d+))?",
        token,
    )
    if m is None:
        raise ValueError(token)
    exponent = int(m["e1"] or m["e2"] or 0)
    decimals = len(m["frac"] or "") - exponent
    return float(m["mant"]) * 10.0**exponent, decimals


def sources(study: pathlib.Path) -> tuple[list[tuple[float, str]], set[str], list[str]]:
    """Every number of the study's results and scenarios with its kind, its dates as written, and
    what is missing."""
    numbers: list[tuple[float, str]] = []
    dates: set[str] = set()
    missing: list[str] = []
    scenarios = sorted(study.glob("*.scn"))
    if not scenarios:
        missing.append(f"{study}: no scenario")
    for scn in scenarios:
        results = scn.with_suffix(".results")
        if not results.is_file():
            missing.append(f"{scn}: no results beside it")
            continue
        for path, from_results in ((results, True), (scn, False)):
            for line in path.read_text(encoding="utf-8").splitlines():
                m = LINE.match(line)
                if not from_results and line.startswith("COMMENT "):
                    value = line.removeprefix("COMMENT ")
                elif m is None or m["key"].endswith("SHA256"):
                    continue
                else:
                    value = m["value"]
                dates.update(re.findall(rf"(?<![\w.]){DATE}", value))
                if from_results:
                    kinds = [k for k in KINDS if re.search(rf"\b{k}\b", value)]
                    if not kinds:
                        continue
                    kind = kinds[0]
                else:
                    kind = INPUT
                for token in SOURCE_NUMBER.findall(value):
                    if not re.fullmatch(DATE, token):
                        numbers.append((parse(token)[0], kind))
    return numbers, dates, missing


def prose(text: str) -> str:
    """The article with the parts that quote no number blanked, line for line."""
    blank = lambda m: re.sub(r"[^\n]", " ", m.group(0))  # noqa: E731
    for pattern in (FENCE, COMMENT, CODE, LINK_TARGET):
        text = pattern.sub(blank, text)
    return text


def transforms(unit: str | None):
    """The maps from a source value to the article's unit that `unit` allows."""
    if unit == "dB":
        return [lambda v: 10.0 * math.log10(v) if v > 0 else math.nan]
    if unit == "°C":
        return [lambda v: v - 273.15]
    if unit == "%" + OF_THE_SPHERE:
        return [lambda v: 100.0 * v / (4.0 * math.pi)]
    scales = UNITS.get(unit or "", (1.0,))
    return [lambda v, f=f: v / f for f in scales]


def matches(
    q: float, decimals: int, unit: str | None, numbers, kind: str | None
) -> bool:
    half = 0.5 * 10.0 ** (-decimals) * (1.0 + 1e-12)
    maps = transforms(unit)
    for v, k in numbers:
        if kind is not None and k not in (kind, INPUT):
            continue
        # An input is quoted in the unit its scenario line or comment writes it in, too.
        scaled = (*maps, lambda v: v) if k == INPUT else maps
        if any(abs(t(v) - q) <= half for t in scaled):
            return True
    return False


def unit_after(line: str, end: int) -> str | None:
    """The unit a list or a range ends with, `9.10, 11.01 and 11.50 years` or `5.44 to 9.92 years`,
    for a number at `end` that has none of its own; None when a word other than a number or a joiner
    comes first."""
    for token in LIST_TOKEN.findall(line[end:]):
        if token in KNOWN:
            return token
        if not (token in JOINERS or re.fullmatch(NUMBER, token)):
            return None
    return None


def glued(line: str, start: int, end: int) -> bool:
    """Whether the number `line[start:end]` is part of a name: a letter, or a letter and a hyphen,
    right before it (`J2`, `U-007`), or a letter, or a hyphen and a letter, right after it (`3U`,
    `5-year`)."""
    before = line[max(0, start - 2) : start]
    after = line[end : end + 2]
    return (
        (before[-1:].isalpha())
        or (before[-1:] == "-" and before[:1].isalpha())
        or (after[:1].isalpha())
        or (after[:1] == "-" and after[1:].isalpha())
    )


def article_problems(study: pathlib.Path) -> tuple[list[str], int, int]:
    """The article's numbers that come from no source, how many it quotes, and how many names it
    skips."""
    numbers, dates, found = sources(study)
    article = study / ARTICLE
    if not article.is_file():
        return [*found, f"{article}: missing"], 0, 0
    quoted = skipped = 0
    for n, line in enumerate(
        prose(article.read_text(encoding="utf-8")).splitlines(), 1
    ):
        named = [k for k in KINDS if re.search(rf"\b{k}\b", line)]
        kind = named[0] if len(named) == 1 else None
        for m in QUOTE.finditer(line):
            if glued(line, m.start("num"), m.end("num")):
                skipped += 1
                continue
            quoted += 1
            token = m["num"]
            where = f"{article}:{n}"
            if re.fullmatch(DATE, token):
                if token not in dates:
                    found.append(f"{where}: {token} is in no source")
                continue
            q, decimals = parse(token)
            unit = m["unit"]
            if unit == "%" and line[m.end() :].startswith(OF_THE_SPHERE):
                unit += OF_THE_SPHERE
            elif unit not in KNOWN:
                unit = unit_after(line, m.end("num"))
            if not matches(q, decimals, unit, numbers, kind):
                written = unit or m["unit"]
                what = f"{token} {written}" if written else token
                of = f" of kind {kind}" if kind else ""
                found.append(
                    f"{where}: {what} is no source number{of} at the digits written"
                )
    return found, quoted, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
    )
    args = parser.parse_args()
    studies = sorted(p for p in (args.root / STUDIES).iterdir() if p.is_dir())
    found: list[str] = []
    if not studies:
        found.append(f"{STUDIES}: no study")
    for study in studies:
        problems, quoted, skipped = article_problems(study)
        print(
            f"{study.name:<16} {quoted:4d} numbers quoted, {skipped:3d} names skipped, "
            f"{len(problems)} problems"
        )
        found += problems
    if not args.check:
        return 0
    for p in found:
        print(p)
    print(f"case-studies: {len(studies)} studies, {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
