#!/usr/bin/env python3
"""A silent change to the frozen field, form or data fails `tools/check-sdtm-freeze.py`.

    python3 tools/test_check_sdtm_freeze.py

Builds a throwaway tree holding a baseline, injects each change, and runs the check itself. A rebuilt
corpus is held to the frozen one by its arrays: one changed element, dtype or shape fails it, and other
container bytes for the same arrays do not. Standard library only, like the check.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_sdtm_freeze", Path(__file__).with_name("check-sdtm-freeze.py")
)
assert spec is not None and spec.loader is not None
freeze = importlib.util.module_from_spec(spec)
sys.modules["check_sdtm_freeze"] = freeze
spec.loader.exec_module(freeze)

COEFFICIENTS = "crates/spacelab-propagation/src/sdtm/coefficients.rs"
DRIVER = "data/validation/density/SW-All.csv"
NPZ = "data/validation/tudelft-v02/corpus/corpus_GO.npz"
MANIFEST = "data/validation/tudelft-v02/corpus/manifest.json"
FIELD = "docs/sdtm1-baseline-fields/default.field"
T_MS = struct.pack("<3q", 0, 120_000, 240_000)
RHO = struct.pack("<3d", 1.0e-12, 2.0e-12, 3.0e-12)


def build(root: Path) -> None:
    (root / "docs").mkdir()
    (root / COEFFICIENTS).parent.mkdir(parents=True)
    (root / DRIVER).parent.mkdir(parents=True)
    (root / COEFFICIENTS).write_text(
        "// fitted\nconst A: f64 = 1.5;\n", encoding="utf-8"
    )
    (root / DRIVER).write_text("2003-10-29,150\n", encoding="utf-8")
    (root / FIELD).parent.mkdir(parents=True)
    (root / FIELD).write_text("# frozen\nsigma 0.25\n", encoding="utf-8")
    baseline = {
        "code": {COEFFICIENTS: freeze.code_digest(root / COEFFICIENTS)},
        "fields": {FIELD: freeze.file_digest(root / FIELD)},
        "data": {
            DRIVER: {
                "size": (root / DRIVER).stat().st_size,
                "sha256": freeze.file_digest(root / DRIVER),
            }
        },
    }
    (root / freeze.BASELINE).write_text(json.dumps(baseline), encoding="utf-8")


def problems_after(change) -> list[str]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        change(root)
        return freeze.check(root, need_data=False)


def edit(root: Path, name: str, old: str, new: str) -> None:
    text = (root / name).read_text(encoding="utf-8")
    assert old in text, old
    (root / name).write_text(text.replace(old, new), encoding="utf-8")


def npy(descr: str, shape: tuple, data: bytes) -> bytes:
    """An `.npy` file of format 1.0, as `np.save` writes it."""
    header = repr({"descr": descr, "fortran_order": False, "shape": shape}).encode()
    header += b" " * (-(len(header) + 11) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + data


def members(**change: bytes) -> dict[str, bytes]:
    return {
        "t_ms.npy": npy("<i8", (3,), T_MS),
        "rho.npy": npy("<f8", (3,), RHO),
    } | {f"{name}.npy": data for name, data in change.items()}


def write_npz(
    path: Path,
    content: dict[str, bytes],
    *,
    compression: int = zipfile.ZIP_DEFLATED,
    level: int | None = None,
    date: tuple = (1980, 1, 1, 0, 0, 0),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in content.items():
            info = zipfile.ZipInfo(name, date_time=date)
            archive.writestr(info, data, compress_type=compression, compresslevel=level)


def corpus(root: Path) -> None:
    write_npz(root / NPZ, members())
    (root / MANIFEST).write_text('{"months": []}\n', encoding="utf-8")
    baseline = json.loads((root / freeze.BASELINE).read_text(encoding="utf-8"))
    for name in (NPZ, MANIFEST):
        baseline["data"][name] = {
            "size": (root / name).stat().st_size,
            "sha256": freeze.file_digest(root / name),
        }
    (root / freeze.BASELINE).write_text(json.dumps(baseline), encoding="utf-8")


def rebuild_problems(rebuild) -> tuple[list[str], bool]:
    """The comparison's problems, and whether the rebuilt `.npz` has the frozen file's bytes."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        corpus(root)
        fresh = root / "rebuild"
        (fresh / "manifest.json").parent.mkdir()
        (fresh / "manifest.json").write_bytes((root / MANIFEST).read_bytes())
        rebuild(fresh)
        same = (fresh / "corpus_GO.npz").exists() and (
            fresh / "corpus_GO.npz"
        ).read_bytes() == (root / NPZ).read_bytes()
        return freeze.compare_rebuild(root, fresh), same


def test_a_rebuild_of_the_same_bytes_passes() -> None:
    found, same = rebuild_problems(lambda d: write_npz(d / "corpus_GO.npz", members()))
    assert found == [] and same, found


def test_other_container_bytes_of_the_same_arrays_pass() -> None:
    """The deflate stream, the time stamp and the member order are not the arrays."""
    for rebuild in (
        lambda d: write_npz(d / "corpus_GO.npz", members(), level=1),
        lambda d: write_npz(
            d / "corpus_GO.npz", members(), compression=zipfile.ZIP_STORED
        ),
        lambda d: write_npz(
            d / "corpus_GO.npz", members(), date=(2026, 12, 5, 12, 0, 0)
        ),
        lambda d: write_npz(d / "corpus_GO.npz", dict(reversed(members().items()))),
    ):
        found, same = rebuild_problems(rebuild)
        assert found == [] and not same, found


def test_one_changed_element_fails() -> None:
    rho = struct.pack("<3d", 1.0e-12, 2.0e-12, 3.0000000000000004e-12)
    assert rho != RHO
    found, _ = rebuild_problems(
        lambda d: write_npz(d / "corpus_GO.npz", members(rho=npy("<f8", (3,), rho)))
    )
    assert len(found) == 1 and "rho.npy not the frozen array" in found[0], found


def test_the_same_bytes_under_another_dtype_or_shape_fail() -> None:
    for change in (npy("<i8", (3,), RHO), npy("<f8", (3, 1), RHO)):
        found, _ = rebuild_problems(
            lambda d: write_npz(d / "corpus_GO.npz", members(rho=change))
        )
        assert len(found) == 1 and "rho.npy" in found[0], found


def test_a_missing_extra_or_foreign_member_fails() -> None:
    content = members()
    del content["t_ms.npy"]
    found, _ = rebuild_problems(lambda d: write_npz(d / "corpus_GO.npz", content))
    assert len(found) == 1 and "t_ms.npy absent" in found[0], found
    found, _ = rebuild_problems(
        lambda d: write_npz(d / "corpus_GO.npz", members(lst=npy("<f8", (3,), RHO)))
    )
    assert len(found) == 1 and "lst.npy not in the frozen file" in found[0], found
    found, _ = rebuild_problems(
        lambda d: write_npz(d / "corpus_GO.npz", members(rho=b"not an array"))
    )
    assert len(found) == 1 and "rho.npy" in found[0], found


def test_a_changed_manifest_or_an_absent_file_fails() -> None:
    def manifest(d: Path) -> None:
        write_npz(d / "corpus_GO.npz", members())
        (d / "manifest.json").write_text('{"months": [ ]}\n', encoding="utf-8")

    found, _ = rebuild_problems(manifest)
    assert len(found) == 1 and "manifest.json" in found[0], found
    found, _ = rebuild_problems(lambda d: None)
    assert len(found) == 1 and "corpus_GO.npz: absent" in found[0], found


def test_an_untouched_tree_passes() -> None:
    assert problems_after(lambda _root: None) == []


def test_one_coefficient_fails() -> None:
    found = problems_after(lambda root: edit(root, COEFFICIENTS, "1.5", "1.50001"))
    assert len(found) == 1 and "changed" in found[0], found


def test_one_comment_passes() -> None:
    assert (
        problems_after(
            lambda root: edit(root, COEFFICIENTS, "// fitted", "// refitted")
        )
        == []
    )


def test_a_baseline_field_is_held_by_its_bytes_comments_too() -> None:
    for old, new in (("0.25", "0.26"), ("# frozen", "# Frozen")):
        found = problems_after(lambda root: edit(root, FIELD, old, new))
        assert len(found) == 1 and "changed" in found[0], (old, found)


def test_a_missing_baseline_field_fails() -> None:
    found = problems_after(lambda root: (root / FIELD).unlink())
    assert len(found) == 1 and "gone" in found[0], found


def test_one_driver_row_fails_at_the_same_size() -> None:
    found = problems_after(lambda root: edit(root, DRIVER, "150", "151"))
    assert len(found) == 1 and "changed" in found[0], found


def test_a_longer_driver_file_fails() -> None:
    found = problems_after(lambda root: edit(root, DRIVER, "150", "150.5"))
    assert len(found) == 1 and "size" in found[0], found


def test_absent_data_passes_unless_it_is_required() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        (root / DRIVER).unlink()
        assert freeze.check(root, need_data=False) == []
        assert len(freeze.check(root, need_data=True)) == 1


def test_a_missing_coefficient_file_fails() -> None:
    found = problems_after(lambda root: (root / COEFFICIENTS).unlink())
    assert len(found) == 1 and "gone" in found[0], found


def test_the_command_exits_1_on_a_changed_coefficient() -> None:
    """Rule 16 of `plans/18`: the exit code `just gates` reads, green and then red."""

    def gate(root: Path) -> subprocess.CompletedProcess[str]:
        script = Path(__file__).with_name("check-sdtm-freeze.py")
        return subprocess.run(
            [sys.executable, "-I", str(script), "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        clean = gate(root)
        edit(root, COEFFICIENTS, "1.5", "1.50001")
        planted = gate(root)
    assert clean.returncode == 0, clean.stdout
    assert planted.returncode == 1 and "changed" in planted.stdout, planted.stdout


def test_the_command_exits_1_on_one_rebuilt_element() -> None:
    """Rule 16 of `plans/18`: `--rebuild` green on a recompressed corpus, red on one changed bit."""

    def gate(root: Path) -> subprocess.CompletedProcess[str]:
        script = Path(__file__).with_name("check-sdtm-freeze.py")
        return subprocess.run(
            [sys.executable, "-I", str(script), "--root", str(root)]
            + ["--rebuild", str(root / "rebuild")],
            capture_output=True,
            text=True,
            check=False,
        )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build(root)
        corpus(root)
        fresh = root / "rebuild"
        write_npz(fresh / "corpus_GO.npz", members(), level=9)
        (fresh / "manifest.json").write_bytes((root / MANIFEST).read_bytes())
        clean = gate(root)
        flipped = bytearray(RHO)
        flipped[0] ^= 1
        write_npz(fresh / "corpus_GO.npz", members(rho=npy("<f8", (3,), flipped)))
        planted = gate(root)
    print(planted.stdout, end="")
    assert clean.returncode == 0, clean.stdout
    assert planted.returncode == 1 and "rho.npy" in planted.stdout, planted.stdout


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
