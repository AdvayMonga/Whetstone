"""A model directory as one program text, and back."""
from __future__ import annotations

from pathlib import Path

MARK = "//=== "
SUFFIXES = (".rs", ".cu", ".cuh")


def pack(model: Path) -> str:
    """Every source file under `model`, each after a `//=== path` line."""
    files = sorted(p for p in model.rglob("*") if p.is_file() and p.suffix in SUFFIXES)
    return "".join(f"{MARK}{p.relative_to(model)}\n{p.read_text().rstrip()}\n" for p in files)


def unpack(code: str, model: Path) -> None:
    """Write the files of `code` under `model`, replacing its source files."""
    files, name = {}, None
    for line in code.splitlines(True):
        if line.startswith(MARK):
            name = line[len(MARK):].strip()
            files[name] = []
        elif name is None:
            raise ValueError("text before the first file line")
        else:
            files[name].append(line)
    for p in model.rglob("*"):
        if p.is_file() and p.suffix in SUFFIXES:
            p.unlink()
    for name, lines in files.items():
        dest = (model / name).resolve()
        if not dest.is_relative_to(model.resolve()) or dest.suffix not in SUFFIXES:
            raise ValueError(f"not a source file of the model: {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(lines))
