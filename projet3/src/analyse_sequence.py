# Error analysis for approach 2: learning curves and out-of-fold confusion matrix.
# Run from projet3/ after src.approach_sequence: python -m src.analyse_sequence
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.common import CLASSES, DATA_DIR, PROBABILITY_COLUMNS, PROJECT_ROOT, RESULTS_DIR

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
SETTINGS_PER_LINE = 3


def settings_text(params, seed):
    items = []
    for name, value in params.items():
        displayed_value = tuple(value) if isinstance(value, list) else value
        items.append(f"{name}={displayed_value}")
    lines = []
    for start in range(0, len(items), SETTINGS_PER_LINE):
        lines.append("   |   ".join(items[start:start + SETTINGS_PER_LINE]))
    lines.append(f"Adam   |   seed={seed}")
    return "\n".join(lines)


def save_learning_curves(histories, params, seed):
    mean_history = histories.mean(axis=0)
    train_loss, val_loss = mean_history.T
    epoch_numbers = np.arange(1, params["epochs"] + 1)

    figure, axis = plt.subplots(figsize=(9, 5.8))
    axis.plot(epoch_numbers, train_loss, "o-", markersize=3, label="Training loss")
    axis.plot(epoch_numbers, val_loss, "o-", markersize=3, label="Validation loss")
    axis.set(title=f"1D-CNN - Mean loss over {len(histories)} folds", xlabel="Epoch", ylabel="Cross-entropy loss")
    axis.xaxis.get_major_locator().set_params(integer=True)
    axis.grid(alpha=0.25)
    axis.legend()
    text_box = dict(facecolor="whitesmoke", edgecolor="lightgray", pad=6)
    figure.text(0.5, 0.025, settings_text(params, seed), ha="center", fontsize=9, bbox=text_box)
    figure.tight_layout(rect=(0, 0.19, 1, 1))
    figure.savefig(FIGURES_DIR / "learning_curves_sequence_cnn.pdf", dpi=180)
    plt.close(figure)


def save_confusion_matrix(y, oof):
    predicted = oof.argmax(axis=1)
    class_indices = np.arange(len(CLASSES))
    figure, axis = plt.subplots(figsize=(7.5, 6))
    ConfusionMatrixDisplay.from_predictions(y, predicted, labels=class_indices, display_labels=CLASSES, normalize="true", values_format=".1%", cmap="Blues", xticks_rotation=45, ax=axis)
    axis.set(title="1D-CNN - Out-of-fold confusion matrix", xlabel="Predicted class", ylabel="True class")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "confusion_sequence_cnn.pdf", dpi=180)
    plt.close(figure)


def main():
    with (RESULTS_DIR / "history_sequence_cnn.json").open() as file:
        history = json.load(file)
    oof = pd.read_csv(RESULTS_DIR / "oof_sequence_cnn.csv", index_col="track_id")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv", index_col="track_id")
    class_index = {name: i for i, name in enumerate(CLASSES)}
    y = labels.loc[oof.index, "label"].map(class_index).to_numpy()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_learning_curves(np.asarray(history["histories"]), history["params"], history["seed"])
    save_confusion_matrix(y, oof[PROBABILITY_COLUMNS].to_numpy())
    print(f"Figures saved: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
