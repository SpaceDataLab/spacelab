#!/usr/bin/env python3
"""SDTM-1's two shipped fields as the field files `tools/evaluate-sdtm.py export` writes (`plans/18` Ф30.Q (5)).

The blind protocol's §9 A5 keeps the frozen baseline registered once a re-baseline ships, scored as a rival
row. After the re-emit the library holds the new fields, so the baseline's must be in files first: this tool
reads `sdtm/coefficients.rs` and `sdtm/solar_wind_coefficients.rs` and writes `default.field` and
`solar_wind.field`, which `examples/blind_rows.rs` reads through the checked constructors. Every number is
copied as the literal text the coefficient file holds, so the file parses to the same doubles the compiler
built; `--check` refuses a field file that differs from what the tables would write.

The frozen baseline's fields, emitted at `e06f607`, are in `docs/sdtm1-baseline-fields/`, written before the
re-emit. With them, `examples/blind_rows.rs` printed the same bits as with the shipped tables on 400 rows.

    uv run --project tools --locked python -I tools/export-shipped-fields.py --out DIR [--check]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SDTM = ROOT / "crates" / "spacelab-propagation" / "src" / "sdtm"
NUMBER = r"(-?[0-9][0-9.eE+-]*)"
CODES = {
    "Swarm A": "SA",
    "Swarm B": "SB",
    "Swarm C": "SC",
    "GRACE A": "GA",
    "GRACE B": "GB",
    "CHAMP": "CH",
    "GOCE": "GO",
}


def one(pattern: str, text: str, name: str) -> re.Match:
    found = re.findall(pattern, text, flags=re.S)
    if len(found) != 1:
        sys.exit(f"{name}: {len(found)} matches of {pattern!r}, not one")
    return re.search(pattern, text, flags=re.S)


def numbers(block: str) -> list[str]:
    return re.findall(NUMBER, block)


def field_lines(path: pathlib.Path, wind: bool) -> list[str]:
    text = path.read_text()
    name = path.name
    if re.search(r"\bnitric_flux:|\bsubsteps:", text) and not re.search(
        r"nitric_flux: NitricFlux::Constant,\s*substeps: 1,", text
    ):
        sys.exit(
            f"{name}: a nitric-oxide time per interval or sub-steps, which a field file does not hold"
        )
    rows = one(
        r"const COEFFICIENTS: \[\[f64; HARMONICS\]; DRIVERS\] = \[\n(.*?)\n\];",
        text,
        name,
    )
    coefficients = [numbers(line) for line in rows.group(1).splitlines()]
    field = one(
        r"Thermosphere::from_fitted\(\s*COEFFICIENTS,\s*"
        + NUMBER
        + r",\s*"
        + NUMBER
        + r",\s*"
        r"StormResponse::Cooling\(NitricOxideCooling \{\s*heating: "
        + NUMBER
        + r",\s*nitric_oxide: "
        + NUMBER
        + r",\s*saturation: "
        + NUMBER
        + r",.*?\}\),\s*FluxExcess::Saturated \{\s*scale: "
        + NUMBER
        + r",\s*\},\s*StormGain::FluxPower \{\s*exponent: "
        + NUMBER
        + r",\s*\},\s*\);",
        text,
        name,
    )
    sigma, boundary, heating, nitric, saturation, excess, gain = field.groups()
    scales = one(
        r"pub const SATELLITE_SCALE: \[\(&str, f64\); \d+\] = \[\n(.*?)\n\];",
        text,
        name,
    )
    lines = [
        f"# SDTM-1's shipped {'solar-wind ' if wind else ''}field, from `{path.relative_to(ROOT)}` by "
        "tools/export-shipped-fields.py.",
        f"sigma {sigma}",
        f"boundary_scale {boundary}",
        f"heating_s {heating}",
        f"nitric_oxide_s {nitric}",
        f"saturation {saturation}",
        f"excess_scale {excess}",
        f"gain_exponent {gain}",
        *(f"coefficients {' '.join(row)}" for row in coefficients),
        *(
            f"scale_{CODES[satellite]} {value}"
            for satellite, value in re.findall(
                r'\("([^"]+)", ' + NUMBER + r"\)", scales.group(1)
            )
        ),
    ]
    if wind:
        drive = one(
            r"SolarWindDrive::from_fitted\(\s*"
            + NUMBER
            + r",\s*CouplingMap::from_fitted\(\s*\[(.*?)\],"
            r"\s*\[(.*?)\],\s*\),\s*\);",
            text,
            name,
        )
        share, coupling, ap60 = drive.groups()
        lines += [
            f"share {share}",
            f"knot_coupling {' '.join(numbers(coupling))}",
            f"knot_ap60 {' '.join(numbers(ap60))}",
        ]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--check", action="store_true", help="compare with the files in --out"
    )
    args = parser.parse_args()
    wrong = []
    for out, source, wind in (
        ("default.field", "coefficients.rs", False),
        ("solar_wind.field", "solar_wind_coefficients.rs", True),
    ):
        text = "\n".join(field_lines(SDTM / source, wind)) + "\n"
        target = args.out / out
        if args.check:
            if not target.exists() or target.read_text() != text:
                wrong.append(str(target))
            continue
        args.out.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        print(f"wrote {target}")
    if wrong:
        sys.exit("not what the shipped tables write: " + ", ".join(wrong))
    return 0


if __name__ == "__main__":
    sys.exit(main())
