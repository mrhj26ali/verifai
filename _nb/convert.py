import json, sys
from pathlib import Path


def convert(src: Path) -> dict:
    cells, state = [], {"kind": None, "buf": []}

    def flush():
        kind, lines = state["kind"], state["buf"]
        state["buf"] = []
        if kind is None:
            return
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        if not lines:
            return
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            state["kind"] = "markdown" if "[markdown]" in line else "code"
        else:
            state["buf"].append(line)
    flush()
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    src_dir, dst_dir = Path(args[0]), Path(args[1])
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.glob("*.py")):
        if p.name == "convert.py":
            continue
        out = dst_dir / (p.stem + ".ipynb")
        if out.exists() and not force:
            print("skip (exists)", out.name)
            continue
        out.write_text(json.dumps(convert(p), indent=1), encoding="utf-8")
        print("built", out.name)