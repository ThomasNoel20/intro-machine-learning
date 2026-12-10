# Learning curve of approach 1 (LightGBM): CV accuracy when each training part keeps only a
# fraction of its vessels. A curve still rising at 100% means more data would help; a flat one
# means the features are the limit. The log-linear fit also extrapolates the accuracy of the
# final model, trained on all vessels (1 / (1 - 1/N_FOLDS) = 1.25 times a fold's training part).
# Run from projet3/: python -m src.learning_curve_lgbm [--vessel-weight-exponent A]
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.approach_features import LGBM_PARAMS, build_features, vessel_weights
from src.common import (CLASSES, N_FOLDS, PROJECT_ROOT, RANDOM_SEED, RESULTS_DIR, clean_tracks,
                        evaluate, load_data, load_folds)

TRAINING_FRACTIONS = [0.4, 0.6, 0.8, 1.0]
FULL_TRAIN_FRACTION = 1 / (1 - 1 / N_FOLDS)
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
LEARNING_CURVE_PATH = RESULTS_DIR / "learning_curve_lgbm.csv"


def predict_in_class_order(model, X):
    raw_probabilities = model.predict_proba(X)
    probabilities = np.zeros((len(X), len(CLASSES)))
    for k, class_name in enumerate(model.classes_):
        probabilities[:, CLASSES.index(class_name)] = raw_probabilities[:, k]
    return probabilities


def learning_curve(X_train, y_train, vessel_of_track, folds, sample_weight):
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for fold in sorted(folds.unique()):
        is_validation = (folds == fold).to_numpy()
        training_vessels = vessel_of_track[~is_validation].unique()
        # Nested subsets: the 40% vessels are included in the 60%, and so on
        shuffled_vessels = rng.permutation(training_vessels)

        for fraction in TRAINING_FRACTIONS:
            kept_vessels = shuffled_vessels[:int(round(fraction * len(shuffled_vessels)))]
            is_kept = ~is_validation & vessel_of_track.isin(kept_vessels).to_numpy()
            model = LGBMClassifier(**LGBM_PARAMS).fit(X_train[is_kept], y_train[is_kept],
                                                      sample_weight=sample_weight[is_kept])
            probabilities = predict_in_class_order(model, X_train[is_validation])
            metrics = evaluate(probabilities, y_train[is_validation])
            rows.append({"fold": fold, "fraction": fraction, "n_tracks": int(is_kept.sum()),
                         **metrics})
            print(f"  fold {fold}, {fraction:.0%} of the vessels ({is_kept.sum()} tracks): "
                  f"accuracy={metrics['accuracy']:.4f}  brier={metrics['brier']:.4f}")
    return pd.DataFrame(rows)


def summarise(curve):
    return curve.groupby("fraction").agg(accuracy_mean=("accuracy", "mean"),
                                         accuracy_std=("accuracy", "std"),
                                         brier_mean=("brier", "mean"),
                                         n_tracks=("n_tracks", "mean"))


def fit_log_linear(summary):
    slope, intercept = np.polyfit(np.log(summary.index), summary["accuracy_mean"], 1)
    return slope, intercept


def full_train_accuracy_gain(curve):
    # Accuracy expected from the final model (all vessels) minus the CV accuracy (100% of a fold)
    summary = summarise(curve)
    slope, intercept = fit_log_linear(summary)
    return intercept + slope * np.log(FULL_TRAIN_FRACTION) - summary.loc[1.0, "accuracy_mean"]


def save_figure(summary, slope, intercept, path):
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.errorbar(summary.index, summary["accuracy_mean"], yerr=summary["accuracy_std"],
                  fmt="o", capsize=3, label="CV accuracy (mean ± std over folds)")
    fractions = np.linspace(min(TRAINING_FRACTIONS), FULL_TRAIN_FRACTION, 50)
    axis.plot(fractions, intercept + slope * np.log(fractions), "--",
              label="log-linear fit")
    axis.axvline(FULL_TRAIN_FRACTION, color="gray", linewidth=0.8)
    axis.set(xlabel="Fraction of the vessels of a fold's training part",
             ylabel="Accuracy", title="LightGBM learning curve (approach 1)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vessel-weight-exponent", type=float, default=0.0,
                        help="same exponent as the approach 1 model to study (0 = unweighted)")
    args = parser.parse_args()

    train_tracks, train_static, train_labels, _, _ = load_data()
    X_train = build_features(clean_tracks(train_tracks), train_static)
    y_train = train_labels.loc[X_train.index, "label"].to_numpy()
    vessel_of_track = train_labels.loc[X_train.index, "vessel_id"]
    folds = load_folds(X_train.index)
    sample_weight = vessel_weights(vessel_of_track, args.vessel_weight_exponent)

    curve = learning_curve(X_train, y_train, vessel_of_track, folds, sample_weight)
    curve.to_csv(LEARNING_CURVE_PATH, index=False)

    summary = summarise(curve)
    print("\nLearning curve (mean over folds):")
    print(summary.round(4).to_string())

    slope, intercept = fit_log_linear(summary)
    extrapolated_accuracy = intercept + slope * np.log(FULL_TRAIN_FRACTION)
    print(f"\nGain per doubling of the vessels: {slope * np.log(2):+.4f}")
    print(f"Extrapolated accuracy with all training vessels: {extrapolated_accuracy:.4f} "
          f"(CV at 100% of a fold: {summary.loc[1.0, 'accuracy_mean']:.4f})")

    figure_path = FIGURES_DIR / "learning_curve_lgbm.pdf"
    save_figure(summary, slope, intercept, figure_path)
    print(f"Figure saved: {figure_path}")


if __name__ == "__main__":
    main()
