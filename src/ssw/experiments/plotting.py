"""Figures derived only from saved phase-one files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def plot_phase1_results(run_dir: Path, dpi: int) -> list[Path]:
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    first = json.loads((run_dir / "instances/instance_001.json").read_text(encoding="utf-8"))
    files = []
    for name, matrix, xlabel, ylabel in (("01_R_matrix_example", first["R"], "Command", "Sensor"),
                                         ("02_C_matrix_example", first["C"], "Attacker", "Command")):
        fig, ax = plt.subplots(figsize=(7, 4))
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"{name[3]} relation matrix: instance_001")
        ax.set_xticks(range(len(matrix[0])), labels=range(1, len(matrix[0]) + 1))
        ax.set_yticks(range(len(matrix)), labels=range(1, len(matrix) + 1))
        fig.colorbar(image, ax=ax, ticks=[0, 1])
        fig.tight_layout()
        path = figure_dir / f"{name}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        files.append(path)
    capacity = _read_csv(run_dir / "tables/node_capacity_summary.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for category in ("sensor", "command", "attacker"):
        values = [int(row["capacity"]) for row in capacity if row["resource_type"] == category]
        bins = [sum(value == number for value in values) for number in range(2, 11)]
        offset = {"sensor": -.25, "command": 0, "attacker": .25}[category]
        ax.bar([number + offset for number in range(2, 11)], bins, width=.24, label=category)
    ax.set(xlabel="Capacity (tasks per period)", ylabel="Node count", title="Capacity distribution")
    ax.legend()
    fig.tight_layout()
    path = figure_dir / "03_capacity_distribution.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    files.append(path)
    targets = _read_csv(run_dir / "tables/target_candidate_counts.csv")
    margins = [float(row["margin"]) for row in targets]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(margins, bins=20, edgecolor="black")
    ax.axvline(0, color="red", linewidth=1)
    ax.set(xlabel="Witness joint probability minus threshold", ylabel="Target count",
           title="Probability-threshold margins across 10 instances")
    fig.tight_layout()
    path = figure_dir / "04_threshold_margin.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    files.append(path)
    return files
