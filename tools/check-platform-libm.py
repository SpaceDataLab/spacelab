#!/usr/bin/env python3
"""No shipped computation reaches the platform's C math library (`plans/20` Ф34.O, `plans/18` Ф32.C).

In a `std` build, `f64::sin`, `f64::powf` and the other elementary functions of `f64` and `f32` are
LLVM intrinsics that lower to calls into the C library of the target: glibc on Linux, the UCRT on
Windows, libSystem on macOS. Those libraries round differently in the last bit, so a pin of an
evaluation count or of a bit pattern held on Linux fails on Windows (the first `platforms` run,
2026-12-07: 9 tests). `f64::powi` is one of them too: LLVM has no `__powidf2` on a Windows MSVC
target and lowers a `powi` whose exponent is not a constant to the CRT's `pow` (`llc` 23.1 on
`llvm.powi.f64.i32`: `callq pow` for `x86_64-pc-windows-msvc`, `__powidf2` for Linux). A `no_std`
build has no such methods and calls the `libm` crate, which is the same Rust code on every target.

So shipped code -- every `crates/*/src/**/*.rs` outside `#[cfg(test)]`, `#[cfg(kani)]` and `#[test]`
items -- calls `libm::` for these functions, and `powi` through a multiplication chain of its own.
The operations IEEE 754 rounds correctly or exactly are not platform-dependent and are not looked
for: `sqrt`, `mul_add` (fusedMultiplyAdd), `abs`, `floor`, `ceil`, `round`, `trunc`, `fract`,
`min`, `max`, `clamp`, `copysign`, `signum`, `recip`, `to_degrees`, `to_radians` (one product),
`rem_euclid` (`%` is the exact `fmod`) and the bit casts.

What the scan finds, by text, is every method call `.NAME(` and every path `f64::NAME` / `f32::NAME`
of these functions, and every use of `num_traits` (its `Float` methods become the platform's when
anything in the build turns on `num-traits/std`). Text cannot see a receiver's type, so a call on a
`Scalar`, a dual number or a double-double -- whose `f64` impl is `libm` -- is found as well. The
register `derivations/platform_libm_sites.tsv` holds each file's count of what is found, by name,
with its route:

  * `trait` -- the receiver is not `f64`/`f32`: a generic `S: Scalar`, `Dual`, `Jet`,
    `DoubleDouble` or a type's own method;
  * `platform` -- a call into the platform's library that stays, in a crate with no `libm`
    dependency of its own, until a dependency is added to it.

`--check` fails when a file's count of a name is not the register's (a new call, or a stale row), and
when a `platform` row is in a crate whose `Cargo.toml` already depends on `libm`. A count by file and
name, not by line, so the register survives an edit above a call; the `cargo clippy` audit that
proves the `trait` rows are not `f64` is in the register's header.

    uv run --no-project python -I tools/check-platform-libm.py            # the counts, by crate
    uv run --no-project python -I tools/check-platform-libm.py --check    # fail on a mismatch
    uv run --no-project python -I tools/check-platform-libm.py --register # register rows for the tree

Standard library only, like the other `check-*` tools, so it runs under a bare `python3` as well.
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
REGISTER = "derivations/platform_libm_sites.tsv"
ROUTES = ("trait", "platform")
# Below it, the register keeps the audit's per-site inventory, which the check does not read.
INVENTORY = "# inventory"

# Every elementary function of `f64`/`f32` that is a call into the platform's library in a `std`
# build; `powi` because of its Windows lowering. `gamma`, `ln_gamma`, `erf` and `erfc` are unstable
# today and listed so that their stabilisation does not open a hole.
NAMES = (
    "sin cos tan asin acos atan atan2 sin_cos sinh cosh tanh asinh acosh atanh exp exp2 exp_m1 "
    "ln log log2 log10 ln_1p powf powi cbrt hypot gamma ln_gamma erf erfc"
).split()
ALTERNATION = "|".join(sorted(NAMES, key=len, reverse=True))
METHOD = re.compile(r"\.\s*(" + ALTERNATION + r")\s*(?:::\s*<[^>]*>\s*)?\(")
PATH = re.compile(r"\b(?:f64|f32)\s*::\s*(" + ALTERNATION + r")\b")
NUM_TRAITS = re.compile(r"\b(num_traits)\b")
RAW = re.compile(r'b?r(#*)"')
CHAR = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^\\'\n])'")
# An item that is not shipped: a test module, a test, a bounded proof.
NOT_SHIPPED = re.compile(
    r"#\[\s*(?:cfg\s*\(\s*(?:all\s*\(\s*)?(?:test|kani)\b[^\]]*\)|test|kani::proof)\s*\]"
)


def blank(src: str) -> str:
    """`src` with comments, strings, raw strings and char literals turned to spaces, lines kept."""
    out: list[str] = []
    i, n = 0, len(src)
    word = lambda at: at > 0 and (src[at - 1].isalnum() or src[at - 1] == "_")  # noqa: E731
    while i < n:
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
        elif (m := RAW.match(src, i)) and not word(i):
            end = src.find('"' + m.group(1), m.end())
            j = n if end < 0 else end + 1 + len(m.group(1))
        elif src[i] == '"' or (src.startswith('b"', i) and not word(i)):
            j = i + (2 if src[i] == "b" else 1)
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j += 1
        elif src[i] == "'" and (m := CHAR.match(src, i)):
            j = m.end()
        else:
            out.append(src[i])
            i += 1
            continue
        out.append(re.sub(r"[^\n]", " ", src[i:j]))
        i = j
    return "".join(out)


def shipped(code: str) -> str:
    """`code` (already blanked) with every test, test module and proof turned to spaces."""
    chars = list(code)
    for m in NOT_SHIPPED.finditer(code):
        depth, j = 0, m.end()
        while j < len(code):
            if code[j] == ";" and depth == 0:
                break
            if code[j] == "{":
                depth += 1
            elif code[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        for k in range(m.start(), min(j + 1, len(code))):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def calls(root: pathlib.Path) -> list[tuple[str, int, str]]:
    """`(path, line, name)` of every call the scan finds in shipped code."""
    out = []
    for path in sorted(root.glob("crates/*/src/**/*.rs")):
        rel = path.relative_to(root).as_posix()
        code = shipped(blank(path.read_text(encoding="utf-8")))
        for pattern in (METHOD, PATH, NUM_TRAITS):
            for m in pattern.finditer(code):
                out.append((rel, code.count("\n", 0, m.start()) + 1, m.group(1)))
    return sorted(out)


def register(
    root: pathlib.Path,
) -> tuple[dict[tuple[str, str], tuple[int, str]], list[str]]:
    rows: dict[tuple[str, str], tuple[int, str]] = {}
    problems = []
    for number, line in enumerate(
        (root / REGISTER).read_text(encoding="utf-8").splitlines(), 1
    ):
        if line.startswith(INVENTORY):
            break
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != 5 or not cells[2].isdigit() or cells[3] not in ROUTES:
            problems.append(
                f"{REGISTER}:{number}: not `path name count route reason`: {line}"
            )
            continue
        key = (cells[0], cells[1])
        if key in rows:
            problems.append(f"{REGISTER}:{number}: a second row for {key[0]} {key[1]}")
        rows[key] = (int(cells[2]), cells[3])
    return rows, problems


def has_libm(root: pathlib.Path, path: str) -> bool:
    manifest = root / "/".join(path.split("/")[:2]) / "Cargo.toml"
    section = ""
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            section = line.strip()
        elif section == "[dependencies]" and re.match(r"libm\s*=", line):
            return True
    return False


def check(root: pathlib.Path) -> list[str]:
    rows, problems = register(root)
    lines: dict[tuple[str, str], list[int]] = {}
    for path, line, name in calls(root):
        lines.setdefault((path, name), []).append(line)
    found = {key: len(at) for key, at in lines.items()}
    for key in sorted(set(found) | set(rows)):
        have, (want, route) = found.get(key, 0), rows.get(key, (0, "-"))
        if have != want:
            at = ", ".join(map(str, lines.get(key, []))) or "none"
            problems.append(
                f"{key[0]}: {have} `{key[1]}` in shipped code (lines {at}), the register says {want}"
            )
        if route == "platform" and has_libm(root, key[0]):
            problems.append(
                f"{key[0]}: a `platform` row for `{key[1]}` in a crate that depends on `libm`: "
                f"call `libm::` instead"
            )
    return problems


def main() -> int:
    if "--register" in sys.argv[1:]:
        for (path, name), count in sorted(
            Counter((p, n) for p, _, n in calls(ROOT)).items()
        ):
            print(f"{path}\t{name}\t{count}\t?\t?")
        return 0
    if "--check" in sys.argv[1:]:
        problems = check(ROOT)
        for problem in problems:
            print(problem)
        rows, _ = register(ROOT)
        by_route: Counter[str] = Counter()
        for count, route in rows.values():
            by_route[route] += count
        print(
            f"platform-libm: {len(problems)} problems; the register holds "
            f"{by_route['trait']} trait calls and {by_route['platform']} platform calls"
        )
        return 1 if problems else 0
    by_crate = Counter(path.split("/")[1] for path, _, _ in calls(ROOT))
    for crate, count in sorted(by_crate.items()):
        print(f"{count:5d} {crate}")
    print(f"{sum(by_crate.values()):5d} calls found in shipped code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
