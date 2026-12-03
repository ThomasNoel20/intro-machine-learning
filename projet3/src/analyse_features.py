# Error analysis for approach 1: per-class accuracy, confusion matrix,
# RF + LightGBM average, and permutation importance of the features.
# Run from projet3/ after src.approach_features: python -m src.analyse_features
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance

from src.approach_features import LGBM_PARAMS, build_features
from src.common import (CLASSES, PROJECT_ROOT, RANDOM_SEED, RESULTS_DIR, clean_tracks, evaluate,
                        load_data, load_folds, load_predictions)

APPROACH_NAMES = ["features_rf", "features_extratrees", "features_lgbm"]
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
IMPORTANCE_FOLD = 0
IMPORTANCE_REPEATS = 5


def predicted_labels(probabilities):
    best_columns = probabilities.to_numpy().argmax(axis=1)
    return pd.Series(pd.Index(CLASSES)[best_columns], index=probabilities.index)


def per_class_accuracy(true_labels, predictions):
    is_correct = true_labels == predictions
    return is_correct.groupby(true_labels).mean()


def print_most_confused_pairs(confusion, n_pairs=6):
    pairs = confusion.stack()
    pairs = pairs[pairs.index.get_level_values(0) != pairs.index.get_level_values(1)]
    print("\nMost frequent confusions (true -> predicted, share of the true class):")
    print(pairs.sort_values(ascending=False).head(n_pairs).round(3).to_string())


def save_confusion_figure(confusion, path):
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            value = confusion.iloc[row, column]
            text_color = "white" if value > 0.5 else "black"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=text_color)
    figure.colorbar(image)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def lgbm_permutation_importance(X_train, y_train, folds):
    # Fit on four folds, measure the accuracy drop on the held-out one
    is_validation = (folds == IMPORTANCE_FOLD).to_numpy()
    model = LGBMClassifier(**LGBM_PARAMS)
    model.fit(X_train[~is_validation], y_train[~is_validation])

    result = permutation_importance(model, X_train[is_validation], y_train[is_validation],
                                    scoring="accuracy", n_repeats=IMPORTANCE_REPEATS,
                                    random_state=RANDOM_SEED)
    importance = pd.DataFrame({
        "accuracy_drop_mean": result.importances_mean,
        "accuracy_drop_std": result.importances_std,
    }, index=X_train.columns)
    return importance.sort_values("accuracy_drop_mean", ascending=False)


def main():
    train_tracks, train_static, train_labels, _, _ = load_data()
    true_labels = train_labels["label"]

    print("=== Per-class accuracy (out-of-fold) ===")
    oof_by_approach = {}
    accuracy_table = {}
    for approach_name in APPROACH_NAMES:
        oof_probabilities, _ = load_predictions(approach_name)
        oof_by_approach[approach_name] = oof_probabilities
        predictions = predicted_labels(oof_probabilities)
        accuracy_table[approach_name] = per_class_accuracy(true_labels, predictions)
    accuracy_table = pd.DataFrame(accuracy_table)
    accuracy_table["n_tracks"] = true_labels.value_counts()
    print(accuracy_table.round(3).to_string())

    lgbm_predictions = predicted_labels(oof_by_approach["features_lgbm"])
    confusion = pd.crosstab(true_labels, lgbm_predictions, normalize="index")
    confusion = confusion.reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    confusion = confusion.rename_axis(index="true", columns="predicted")
    print("\n=== LightGBM confusion matrix (rows = true class, share of the row) ===")
    print(confusion.round(3).to_string())
    print_most_confused_pairs(confusion)

    figure_path = FIGURES_DIR / "confusion_features_lgbm.pdf"
    save_confusion_figure(confusion, figure_path)
    print(f"\nFigure saved: {figure_path}")

    print("\n=== Average of RF and LightGBM probabilities ===")
    average_probabilities = (oof_by_approach["features_rf"] + oof_by_approach["features_lgbm"]) / 2
    for name, probabilities in [("lgbm", oof_by_approach["features_lgbm"]),
                                ("rf + lgbm", average_probabilities)]:
        scores = evaluate(probabilities, true_labels.loc[probabilities.index])
        print(f"  {name:10s} accuracy={scores['accuracy']:.4f}  brier={scores['brier']:.4f}")

    print(f"\n=== LightGBM permutation importance (fold {IMPORTANCE_FOLD}, "
          f"{IMPORTANCE_REPEATS} repeats) ===")
    train_tracks = clean_tracks(train_tracks)
    X_train = build_features(train_tracks, train_static)
    y_train = true_labels.loc[X_train.index].to_numpy()
    folds = load_folds(X_train.index)
    importance = lgbm_permutation_importance(X_train, y_train, folds)

    print("Most useful features:")
    print(importance.head(15).round(4).to_string())
    print("\nLeast useful features:")
    print(importance.tail(10).round(4).to_string())

    importance_path = RESULTS_DIR / "feature_importance_lgbm.csv"
    importance.to_csv(importance_path)
    print(f"\nImportance saved: {importance_path}")


if __name__ == "__main__":
    main()
