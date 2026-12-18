"""Запуск ноутбуков из корня проекта: python run.py [lab1 lab2 ... final]."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["lab1", "lab2", "lab3", "lab4", "lab5", "final"]


def execute(name):
    path = ROOT / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    print(f"Запуск {path.name}", flush=True)
    for idx, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        if idx == 0 or notebook.cells[idx - 1].cell_type != "markdown":
            raise ValueError(f"{path.name}: отсутствует пояснение к ячейке {idx + 1}")
    client = NotebookClient(notebook, timeout=600, record_timing=False,
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"{path.name}: готово", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Имена без расширения .ipynb")
    args = parser.parse_args()
    if set(args.names) - set(NOTEBOOKS):
        parser.error("Допустимы: " + ", ".join(NOTEBOOKS))
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[variable] = "1"
    for name in NOTEBOOKS:
        if not args.names or name in args.names:
            execute(name)
