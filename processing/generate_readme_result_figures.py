#!/usr/bin/env python3
"""Generate the result graphics embedded in the repository README.

The classifier panels use the untouched held-out predictions saved with each
kept model.

Run from the repository root:
    uv run --with numpy --with matplotlib processing/generate_readme_result_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "figures" / "readme"

MODEL_PANELS = (
    (
        "Toe-pick classifier",
        ROOT / "processing/toe_pick_model_outputs_80_20_traincv/test_predictions.csv",
        ("edge_jump", "toe_jump"),
    ),
    (
        "Takeoff-direction classifier",
        ROOT / "processing/forward_backward_model_outputs_80_20/test_predictions.csv",
        ("backward_jump", "forward_jump"),
    ),
    (
        "Takeoff-edge classifier (Flip/Lutz)",
        ROOT / "processing/edge_type_model_outputs_flip_lutz_loso_tuned/test_predictions.csv",
        ("inside_edge", "outside_edge"),
    ),
    (
        "Landing-relation classifier",
        ROOT / "processing/same_foot_model_outputs_best_loso/test_predictions.csv",
        ("different_foot", "same_foot"),
    ),
)


def confusion_counts(path: Path, labels: tuple[str, ...]) -> np.ndarray:
    """Return rows=true labels and columns=predicted labels from a CSV."""
    index = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((len(labels), len(labels)), dtype=int)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                counts[index[row["true_label"]], index[row["predicted_label"]]] += 1
            except KeyError as error:
                raise ValueError(f"Unexpected label in {path}: {error}") from error
    return counts


def draw_matrix(ax, matrix: np.ndarray, row_labels, column_labels, title: str) -> None:
    """Draw a compact annotated count matrix without an extra dependency."""
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title, fontsize=11, weight="bold")
    ax.set_xticks(range(len(column_labels)), column_labels, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=8)
    ax.set_xlabel("Predicted label", fontsize=9)
    ax.set_ylabel("True label", fontsize=9)

    cutoff = matrix.max() / 2 if matrix.size else 0
    for row, column in np.ndindex(matrix.shape):
        color = "white" if matrix[row, column] > cutoff else "#172554"
        ax.text(column, row, str(matrix[row, column]), ha="center", va="center", color=color, fontsize=11)
    return image


def generate_model_figure() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4), constrained_layout=True)
    for ax, (title, path, labels) in zip(axes.flat, MODEL_PANELS, strict=True):
        counts = confusion_counts(path, labels)
        accuracy = np.trace(counts) / counts.sum()
        draw_matrix(ax, counts, labels, labels, f"{title}\nheld-out accuracy: {accuracy:.1%}")

    fig.suptitle("Held-out component-classifier confusion matrices", fontsize=15, weight="bold")
    target = OUTPUT_DIR / "model_confusion_matrices.png"
    fig.savefig(target, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(generate_model_figure().relative_to(ROOT))


if __name__ == "__main__":
    main()
