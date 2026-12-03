# Compare a few LightGBM settings on the shared folds (approach 1 features).
# Run from projet3/: python -m src.tune_lgbm
import pandas as pd
from lightgbm import LGBMClassifier

from src.approach_features import LGBM_PARAMS, build_features
from src.common import clean_tracks, cross_validate_probabilities, load_data, load_folds, log_experiment

# Each setting overrides LGBM_PARAMS; "current" is the setting used so far
SETTINGS = {
    "current": {},
    "fewer_trees": {"n_estimators": 200},
    "smaller_trees": {"num_leaves": 15},
    "medium_regularized": {"num_leaves": 31, "n_estimators": 300, "reg_lambda": 1.0},
    "strong_regularized": {"num_leaves": 31, "n_estimators": 300, "min_child_samples": 50,
                           "reg_lambda": 5.0},
    "slow_learning": {"num_leaves": 31, "n_estimators": 800, "learning_rate": 0.02},
    "slow_small_trees": {"num_leaves": 15, "n_estimators": 1000, "learning_rate": 0.02,
                         "min_child_samples": 50},
    "bigger_trees": {"num_leaves": 63, "n_estimators": 1500, "learning_rate": 0.02},
    "much_bigger_trees": {"num_leaves": 127, "n_estimators": 1500, "learning_rate": 0.02,
                          "min_child_samples": 20},
}


def main():
    train_tracks, train_static, train_labels, _, _ = load_data()
    train_tracks = clean_tracks(train_tracks)
    X_train = build_features(train_tracks, train_static)
    y_train = train_labels.loc[X_train.index, "label"].to_numpy()
    folds = load_folds(X_train.index)

    rows = []
    for setting_name, overrides in SETTINGS.items():
        print(f"\n=== {setting_name}: {overrides} ===")
        params = {**LGBM_PARAMS, **overrides}
        model = LGBMClassifier(**params)
        _, _, fold_metrics = cross_validate_probabilities(model, X_train, y_train, folds)

        log_experiment(f"features_lgbm_{setting_name}", f"lgbm tuning: {overrides}", fold_metrics)
        rows.append({
            "setting": setting_name,
            "accuracy": fold_metrics["accuracy"].mean(),
            "brier": fold_metrics["brier"].mean(),
        })

    summary = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    print("\nSummary (sorted by CV accuracy):")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
