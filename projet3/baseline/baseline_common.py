# Starter baseline (mean speed + length, 1-NN) rewritten on top of src/common.py.
# End-to-end check of the shared contract.
# Run from projet3/: python -m baseline.baseline_common
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import (cross_validate_probabilities, load_data, load_folds, log_experiment,
                        save_predictions, write_submission)

APPROACH_NAME = "baseline_1nn"


def compute_features(tracks, static):
    tracks_by_id = tracks.groupby("track_id")
    features = pd.DataFrame({"sog_mean": tracks_by_id["sog"].mean()})
    return features.join(static[["length"]])


def main():
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()

    X_train = compute_features(train_tracks, train_static)
    X_test = compute_features(test_tracks, test_static)
    y_train = train_labels.loc[X_train.index, "label"].to_numpy()
    folds = load_folds(X_train.index)

    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          KNeighborsClassifier(n_neighbors=1))

    oof_probabilities, test_probabilities, fold_metrics = cross_validate_probabilities(
        model, X_train, y_train, folds, X_test)

    save_predictions(APPROACH_NAME, oof_probabilities, test_probabilities)
    log_experiment(APPROACH_NAME, "starter: sog_mean + length, 1-NN", fold_metrics)
    write_submission(test_probabilities, estimated_accuracy=fold_metrics["accuracy"].mean(),
                     filename=f"{APPROACH_NAME}.csv")


if __name__ == "__main__":
    main()
