"""
Baseline du starter (vitesse moyenne + longueur, 1-NN) réécrite avec le socle commun.
Sert d'exemple d'utilisation de src/common.py et de test du contrat de bout en bout.

Usage (depuis la racine projet3/) :
    python -m baseline.baseline_common
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import (load_data, load_folds, cross_validate_probabilities,
                        save_predictions, log_experiment, write_submission)

APPROACH_NAME = "baseline_1nn"


def compute_features(tracks, static):
    tracks_by_id = tracks.groupby("track_id")
    features = pd.DataFrame({"sog_mean": tracks_by_id["sog"].mean()})
    return features.join(static[["length"]])


if __name__ == "__main__":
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
    write_submission(test_probabilities, estimated_accuracy=fold_metrics.accuracy.mean(),
                     filename=f"{APPROACH_NAME}.csv")
