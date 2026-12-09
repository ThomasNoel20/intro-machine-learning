# Error analysis for approach 3: learning curves and out-of-fold confusion matrix.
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


def plot_diagnostics(histories, y, oof, params, seed):
    epochs = params["epochs"]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_loss, val_loss = histories.mean(axis=0).T
    epoch_numbers = np.arange(1, epochs + 1)

    figure, axis = plt.subplots(figsize=(9, 5.8))
    axis.plot(epoch_numbers, train_loss, "o-", markersize=3, label="Training loss")
    axis.plot(epoch_numbers, val_loss, "o-", markersize=3, label="Validation loss")
    axis.set(title=f"1D-CNN - Mean loss over {len(histories)} folds",
             xlabel="Epoch", ylabel="Cross-entropy loss")
    axis.xaxis.get_major_locator().set_params(integer=True)
    axis.grid(alpha=0.25)
    axis.legend()
    items = [f"{name}={tuple(value) if isinstance(value, list) else value}"
             for name, value in params.items()]
    text = "\n".join("   |   ".join(items[i:i + 3]) for i in range(0, len(items), 3))
    figure.text(0.5, 0.025, text + f"\nAdam   |   seed={seed}", ha="center",
                fontsize=9, bbox=dict(facecolor="whitesmoke", edgecolor="lightgray", pad=6))
    figure.tight_layout(rect=(0, 0.19, 1, 1))
    figure.savefig(FIGURES_DIR / "learning_curves_sequence_cnn.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.5, 6))
    ConfusionMatrixDisplay.from_predictions(
        y, oof.argmax(axis=1), labels=np.arange(len(CLASSES)), display_labels=CLASSES,
        normalize="true", values_format=".1%", cmap="Blues", xticks_rotation=45, ax=axis,
    )
    axis.set(title="1D-CNN - Out-of-fold confusion matrix",
             xlabel="Predicted class", ylabel="True class")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "confusion_sequence_cnn.png", dpi=180)
    plt.close(figure)
    print(f"Figures saved: {FIGURES_DIR}")


def main():
    with (RESULTS_DIR / "history_sequence_cnn.json").open() as file:
        history = json.load(file)
    oof = pd.read_csv(RESULTS_DIR / "oof_sequence_cnn.csv", index_col="track_id")
    labels = pd.read_csv(DATA_DIR / "train_labels.csv", index_col="track_id")
    y = labels.loc[oof.index, "label"].map({name: i for i, name in enumerate(CLASSES)})

    plot_diagnostics(np.asarray(history["histories"]), y.to_numpy(),
                     oof[PROBABILITY_COLUMNS].to_numpy(), history["params"], history["seed"])


if __name__ == "__main__":
    main()
