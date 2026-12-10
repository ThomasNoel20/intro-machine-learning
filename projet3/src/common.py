from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"
RESULTS_DIR = PROJECT_ROOT / "results"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
FOLDS_PATH = RESULTS_DIR / "folds.csv"

CLASSES = ["Cargo", "Fishing", "Passenger", "Recreational", "Service", "Tanker"]
PROBABILITY_COLUMNS = [f"P_{class_name}" for class_name in CLASSES]

N_FOLDS = 5
RANDOM_SEED = 42
N_TRAIN_TRACKS = 20559
N_TEST_TRACKS = 8811

# AIS "not available" values
SOG_NOT_AVAILABLE = 102.3
COG_NOT_AVAILABLE = 360.0
HEADING_NOT_AVAILABLE = 511.0

MAX_PLAUSIBLE_SPEED_KNOTS = 50.0
GAP_THRESHOLD_S = 15 * 60
EARTH_RADIUS_KM = 6371.0
KM_PER_NAUTICAL_MILE = 1.852


def load_data(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    train_tracks = pd.read_csv(data_dir / "train_tracks.csv")
    train_static = pd.read_csv(data_dir / "train_static.csv", index_col="track_id")
    train_labels = pd.read_csv(data_dir / "train_labels.csv", index_col="track_id")
    test_tracks = pd.read_csv(data_dir / "test_tracks.csv")
    test_static = pd.read_csv(data_dir / "test_static.csv", index_col="track_id")

    train_tracks = train_tracks.sort_values(["track_id", "t"])
    train_tracks = train_tracks.reset_index(drop=True)
    test_tracks = test_tracks.sort_values(["track_id", "t"])
    test_tracks = test_tracks.reset_index(drop=True)
    train_static = train_static.sort_index()
    train_labels = train_labels.sort_index()
    test_static = test_static.sort_index()
    return train_tracks, train_static, train_labels, test_tracks, test_static


def haversine_km(lat_from, lon_from, lat_to, lon_to):
    lat_from = np.radians(lat_from)
    lon_from = np.radians(lon_from)
    lat_to = np.radians(lat_to)
    lon_to = np.radians(lon_to)

    lat_term = np.sin((lat_to - lat_from) / 2) ** 2
    lon_term = np.sin((lon_to - lon_from) / 2) ** 2
    cos_product = np.cos(lat_from) * np.cos(lat_to)
    a = lat_term + cos_product * lon_term
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_step_columns(tracks):
    # Step from the previous position of the same track (NaN for the first one)
    tracks = tracks.copy()
    previous = tracks.groupby("track_id")[["t", "lat", "lon"]].shift()

    tracks["delta_time_s"] = tracks["t"] - previous["t"]
    tracks["step_distance_km"] = haversine_km(previous["lat"], previous["lon"], tracks["lat"], tracks["lon"])

    step_distance_nm = tracks["step_distance_km"] / KM_PER_NAUTICAL_MILE
    delta_time_h = tracks["delta_time_s"] / 3600
    tracks["implied_speed_kn"] = step_distance_nm / delta_time_h
    tracks["is_after_gap"] = tracks["delta_time_s"] > GAP_THRESHOLD_S
    return tracks


def find_spikes(tracks):
    # Spike: too fast to reach the point AND to leave it (inner points only)
    steps = add_step_columns(tracks)
    too_fast_to_arrive = steps["implied_speed_kn"] > MAX_PLAUSIBLE_SPEED_KNOTS
    too_fast_by_track = too_fast_to_arrive.groupby(steps["track_id"])
    too_fast_to_leave = too_fast_by_track.shift(-1, fill_value=False)
    return too_fast_to_arrive & too_fast_to_leave


def clean_tracks(tracks, verbose=True):
    tracks = tracks.sort_values(["track_id", "t"])
    tracks = tracks.reset_index(drop=True)
    n_positions_before = len(tracks)

    tracks["sog"] = tracks["sog"].mask(tracks["sog"] >= SOG_NOT_AVAILABLE)
    tracks["cog"] = tracks["cog"].mask(tracks["cog"] >= COG_NOT_AVAILABLE)
    tracks["heading"] = tracks["heading"].mask(tracks["heading"] >= HEADING_NOT_AVAILABLE)

    tracks = tracks.drop_duplicates(["track_id", "t"])
    tracks = tracks.reset_index(drop=True)
    n_duplicates = n_positions_before - len(tracks)

    is_spike = find_spikes(tracks)
    n_spikes = is_spike.sum()
    n_tracks_with_spike = tracks.loc[is_spike, "track_id"].nunique()

    tracks = tracks[~is_spike]
    tracks = add_step_columns(tracks)
    tracks = tracks.reset_index(drop=True)

    if verbose:
        n_gaps = tracks["is_after_gap"].sum()
        gap_threshold_min = GAP_THRESHOLD_S // 60
        print(f"clean_tracks: {n_duplicates} duplicates removed, {n_spikes} spikes removed in {n_tracks_with_spike} tracks, {n_gaps} gaps > {gap_threshold_min} min flagged")
    return tracks


def static_features(static):
    # Non-positive dimensions are treated as missing
    dimensions = static[["length", "width"]]
    dimensions = dimensions.where(dimensions > 0)

    features = dimensions.copy()
    features["length_width_ratio"] = dimensions["length"] / dimensions["width"]
    features["hull_area"] = dimensions["length"] * dimensions["width"]
    features["dimensions_missing"] = dimensions.isna().any(axis=1).astype(int)
    return features


def make_folds(train_labels, n_folds=N_FOLDS, random_seed=RANDOM_SEED, path=FOLDS_PATH):
    # Grouped by vessel (like the official split), stratified by class
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    splits = splitter.split(train_labels, train_labels["label"], train_labels["vessel_id"])

    fold_of_track = pd.Series(-1, index=train_labels.index, name="fold")
    for fold_index, (_, validation_positions) in enumerate(splits):
        fold_of_track.iloc[validation_positions] = fold_index
    if (fold_of_track < 0).any():
        raise ValueError("some tracks have no fold")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fold_of_track.to_frame().to_csv(path)
    return fold_of_track


def load_folds(train_index=None, path=FOLDS_PATH):
    folds = pd.read_csv(path, index_col="track_id")["fold"]
    if train_index is None:
        return folds

    missing_tracks = pd.Index(train_index).difference(folds.index)
    if len(missing_tracks) > 0:
        examples = missing_tracks[:5].tolist()
        raise ValueError(f"{len(missing_tracks)} tracks without fold (e.g. {examples})")
    return folds.loc[train_index]


def evaluate(probabilities, true_labels):
    if isinstance(probabilities, pd.DataFrame):
        probabilities = probabilities[PROBABILITY_COLUMNS].to_numpy()
    probabilities = np.asarray(probabilities, dtype=float)
    true_labels = np.asarray(true_labels)

    class_to_column = {class_name: k for k, class_name in enumerate(CLASSES)}
    true_columns = np.array([class_to_column[label] for label in true_labels])
    one_hot_truth = np.zeros_like(probabilities)
    one_hot_truth[np.arange(len(true_columns)), true_columns] = 1.0

    predicted_columns = probabilities.argmax(axis=1)
    accuracy = float((predicted_columns == true_columns).mean())

    squared_errors = (one_hot_truth - probabilities) ** 2
    brier = float(squared_errors.sum(axis=1).mean())
    return {"accuracy": accuracy, "brier": brier}


def evaluate_per_fold(oof_probabilities, true_labels, folds):
    oof_probabilities = np.asarray(oof_probabilities)
    true_labels = np.asarray(true_labels)
    folds = np.asarray(folds)

    rows = []
    for fold_index in sorted(np.unique(folds)):
        in_fold = folds == fold_index
        metrics = evaluate(oof_probabilities[in_fold], true_labels[in_fold])
        rows.append({"fold": fold_index, **metrics})
    return pd.DataFrame(rows)


def probabilities_in_class_order(fitted_model, X):
    # predict_proba columns follow fitted_model.classes_; a class absent from training gets 0
    raw_probabilities = fitted_model.predict_proba(X)
    ordered_probabilities = np.zeros((len(X), len(CLASSES)))
    for k, class_name in enumerate(fitted_model.classes_):
        ordered_probabilities[:, CLASSES.index(class_name)] = raw_probabilities[:, k]
    return ordered_probabilities


def _weight_params(sample_weight, rows):
    # No argument at all when unweighted: Pipeline and kNN reject sample_weight=None
    if sample_weight is None:
        return {}
    return {"sample_weight": np.asarray(sample_weight)[rows]}


def cross_validate_probabilities(model, X_train, y_train, folds, X_test=None, verbose=True, sample_weight=None):
    y_train = np.asarray(y_train)
    fold_values = np.asarray(folds)
    oof_array = np.zeros((len(X_train), len(CLASSES)))

    for fold_index in sorted(np.unique(fold_values)):
        is_validation = fold_values == fold_index
        fold_weights = _weight_params(sample_weight, ~is_validation)
        fold_model = clone(model)
        fold_model.fit(X_train[~is_validation], y_train[~is_validation], **fold_weights)
        oof_array[is_validation] = probabilities_in_class_order(fold_model, X_train[is_validation])

        if verbose:
            fold_score = evaluate(oof_array[is_validation], y_train[is_validation])
            print(f"  fold {fold_index}: accuracy={fold_score['accuracy']:.4f}  brier={fold_score['brier']:.4f}")

    oof_probabilities = pd.DataFrame(oof_array, index=X_train.index, columns=PROBABILITY_COLUMNS)
    fold_metrics = evaluate_per_fold(oof_array, y_train, fold_values)

    if verbose:
        accuracy = fold_metrics["accuracy"]
        brier = fold_metrics["brier"]
        print(f"  CV: accuracy={accuracy.mean():.4f} ± {accuracy.std():.4f}  brier={brier.mean():.4f} ± {brier.std():.4f}")

    if X_test is None:
        return oof_probabilities, None, fold_metrics

    all_weights = _weight_params(sample_weight, slice(None))
    final_model = clone(model).fit(X_train, y_train, **all_weights)
    test_array = probabilities_in_class_order(final_model, X_test)
    test_probabilities = pd.DataFrame(test_array, index=X_test.index, columns=PROBABILITY_COLUMNS)
    return oof_probabilities, test_probabilities, fold_metrics


def check_probabilities(probabilities, expected_n_tracks, name="probabilities"):
    if probabilities.index.name != "track_id":
        raise ValueError(f"{name}: index must be named 'track_id'")
    columns = list(probabilities.columns)
    if columns != PROBABILITY_COLUMNS:
        raise ValueError(f"{name}: expected columns {PROBABILITY_COLUMNS}, got {columns}")
    if len(probabilities) != expected_n_tracks or probabilities.index.has_duplicates:
        raise ValueError(f"{name}: expected {expected_n_tracks} unique tracks, got {len(probabilities)}")

    values = probabilities.to_numpy()
    if np.isnan(values).any():
        raise ValueError(f"{name}: contains NaN")
    if (values < 0).any() or (values > 1).any():
        raise ValueError(f"{name}: probabilities outside [0, 1]")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f"{name}: probabilities do not sum to 1 on every row")


def save_predictions(approach_name, oof_probabilities, test_probabilities, results_dir=RESULTS_DIR):
    oof_probabilities = oof_probabilities.rename_axis("track_id")
    test_probabilities = test_probabilities.rename_axis("track_id")
    check_probabilities(oof_probabilities, N_TRAIN_TRACKS, f"oof_{approach_name}")
    check_probabilities(test_probabilities, N_TEST_TRACKS, f"test_{approach_name}")

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    oof_probabilities.to_csv(results_dir / f"oof_{approach_name}.csv")
    test_probabilities.to_csv(results_dir / f"test_{approach_name}.csv")
    print(f"Predictions saved: results/oof_{approach_name}.csv, results/test_{approach_name}.csv")


def load_predictions(approach_name, results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    oof_probabilities = pd.read_csv(results_dir / f"oof_{approach_name}.csv", index_col="track_id")
    test_probabilities = pd.read_csv(results_dir / f"test_{approach_name}.csv", index_col="track_id")
    return oof_probabilities.sort_index(), test_probabilities.sort_index()


def log_experiment(approach_name, description, fold_metrics, path=RESULTS_DIR / "experiments.csv"):
    accuracy = fold_metrics["accuracy"]
    brier = fold_metrics["brier"]
    row = pd.DataFrame([{
        "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "approach": approach_name,
        "description": description,
        "cv_accuracy_mean": round(accuracy.mean(), 4),
        "cv_accuracy_std": round(accuracy.std(), 4),
        "cv_brier_mean": round(brier.mean(), 4),
        "cv_brier_std": round(brier.std(), 4),
    }])
    path = Path(path)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def write_submission(test_probabilities, estimated_accuracy, filename):
    test_probabilities = test_probabilities.rename_axis("track_id")
    check_probabilities(test_probabilities, N_TEST_TRACKS, "submission")
    if not 0.0 <= estimated_accuracy <= 1.0:
        raise ValueError("estimated_accuracy must be in [0, 1]")

    predicted_columns = test_probabilities.to_numpy().argmax(axis=1)
    predicted_labels = np.array(CLASSES)[predicted_columns]
    submission = pd.DataFrame({"Id": test_probabilities.index, "Predicted": predicted_labels})
    for column in PROBABILITY_COLUMNS:
        submission[column] = test_probabilities[column].to_numpy()

    # Second line of the file: the estimated accuracy, as required by the statement
    header_line = ",".join(submission.columns)
    estimate_line = f"Estimated,{estimated_accuracy:.4f}" + ",0" * len(CLASSES)

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBMISSIONS_DIR / filename
    with open(path, "w") as submission_file:
        submission_file.write(header_line + "\n")
        submission_file.write(estimate_line + "\n")
        submission.to_csv(submission_file, index=False, header=False)

    print(f"Submission written: {path} ({len(submission)} tracks, estimated accuracy {estimated_accuracy:.4f})")
    return path


def main():
    if FOLDS_PATH.exists():
        print(f"{FOLDS_PATH} already exists: not regenerated (delete it to force).")
        return

    _, _, train_labels, _, _ = load_data()
    folds = make_folds(train_labels)

    summary = pd.crosstab(folds, train_labels["label"])
    summary["n_tracks"] = summary.sum(axis=1)
    summary["n_vessels"] = train_labels.groupby(folds)["vessel_id"].nunique()
    print(f"Folds saved to {FOLDS_PATH}\n")
    print(summary)

    vessels_per_fold = folds.groupby(train_labels["vessel_id"]).nunique()
    if (vessels_per_fold > 1).any():
        raise ValueError("a vessel appears in several folds")
    print("\nOK: each vessel is in a single fold.")


if __name__ == "__main__":
    main()
