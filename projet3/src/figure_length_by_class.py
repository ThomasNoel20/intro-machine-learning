"""Figure for section 2.1: vessel length and length/width ratio by class.

Run from the root of projet3 (the folder that contains Data/ and report/):
    python /mnt/c/Users/Thomas/Downloads/figure_length_by_class.py

Writes report/figures/length_by_class.pdf and prints the per-class medians
used in the sentence of the report.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path.cwd()
DATA_DIR = REPO_ROOT / "Data"
FIGURE_PATH = REPO_ROOT / "report" / "figures" / "length_by_class.pdf"

# Same class order as the confusion matrices of the report
CLASSES = ["Cargo", "Fishing", "Passenger", "Recreational", "Service", "Tanker"]


def load_dimensions_with_labels():
    static = pd.read_csv(DATA_DIR / "train_static.csv", index_col="track_id")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv", index_col="track_id")

    # Same rule as common.static_features: non-positive dimensions are missing
    dimensions = static[["length", "width"]].where(static[["length", "width"]] > 0)
    dimensions["length_width_ratio"] = dimensions["length"] / dimensions["width"]
    return dimensions.join(labels["label"])


def values_by_class(table, column):
    return [table.loc[table["label"] == class_name, column].dropna() for class_name in CLASSES]


def draw_boxplot(axis, table, column, ylabel, log_scale):
    axis.boxplot(values_by_class(table, column), whis=(5, 95), showfliers=False)
    axis.set_xticks(range(1, len(CLASSES) + 1), CLASSES, rotation=30, ha="right")
    axis.set_ylabel(ylabel)
    if log_scale:
        axis.set_yscale("log")
    axis.grid(axis="y", alpha=0.25)


def print_medians(table):
    medians = table.groupby("label")[["length", "length_width_ratio"]].median().loc[CLASSES]
    n_missing = table["length_width_ratio"].isna().sum()
    print("Medians by class (training tracks):")
    print(medians.round(1).to_string())
    print(f"Tracks without both dimensions (left out of the figure): {n_missing}")


def main():
    if not DATA_DIR.is_dir():
        raise SystemExit(f"Data/ not found in {REPO_ROOT}: run this script from the root of projet3")

    table = load_dimensions_with_labels()

    figure, (length_axis, ratio_axis) = plt.subplots(1, 2, figsize=(9, 3.4))
    draw_boxplot(length_axis, table, "length", "Length (m, log scale)", log_scale=True)
    draw_boxplot(ratio_axis, table, "length_width_ratio", "Length / width", log_scale=False)
    length_axis.set_title("Length")
    ratio_axis.set_title("Length/width ratio")
    figure.tight_layout()

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH)
    plt.close(figure)
    print(f"Figure saved: {FIGURE_PATH}")

    print_medians(table)


if __name__ == "__main__":
    main()
