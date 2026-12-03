import json
import sys
from pathlib import Path


def markdown_line(line):
    if line.startswith("# "):
        return line[2:]
    if line.startswith("#"):
        return line[1:]
    return line


def split_cells(text):
    cells = []
    kind = None
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "# %% [markdown]":
            if kind is not None:
                cells.append((kind, lines))
            kind = "markdown"
            lines = []
        elif stripped == "# %% [code]":
            if kind is not None:
                cells.append((kind, lines))
            kind = "code"
            lines = []
        else:
            if kind is not None:
                lines.append(line)
    if kind is not None:
        cells.append((kind, lines))
    return cells


def to_notebook(cells):
    out = []
    for kind, lines in cells:
        src = [line for line in lines]
        while src and not src[-1].strip():
            src.pop()
        while src and not src[0].strip():
            src.pop(0)
        if not src:
            continue
        if kind == "markdown":
            out.append({"cell_type": "markdown", "metadata": {}, "source": [markdown_line(x) + "\n" for x in src[:-1]] + [markdown_line(src[-1])]})
        else:
            out.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [x + "\n" for x in src[:-1]] + [src[-1]]})
    return {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    source = Path(sys.argv[1]).resolve()
    target = Path(sys.argv[2]).resolve()
    cells = split_cells(source.read_text())
    target.write_text(json.dumps(to_notebook(cells), indent=1))
    print(f"{target} <- {len(cells)} cells")


if __name__ == "__main__":
    main()
