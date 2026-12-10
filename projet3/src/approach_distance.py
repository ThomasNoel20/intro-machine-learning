# Approach 3: tracks resampled to a fixed length + distance/kernel models (kNN, SVM, logistic regression).
# Run from projet3/: python -m src.approach_distance [--models knn_k10 svm_rbf_c10 ...]
#
# Each track becomes a fixed-size vector made of five blocks:
#   - shape:      the trajectory in a local frame (km), centred and rotated along the direction of travel,
#                 resampled on a regular time grid
#   - speed:      the speed over ground resampled on the same time grid
#   - summary:    global statistics of the movement (speed, extent, straightness, ...)
#   - geography:  where the track is (mean position), lost by the centring of the shape block
#   - static:     ship dimensions from common.static_features()
# After standardisation, each block is rescaled so that it weighs BLOCK_WEIGHTS[block] in the
# Euclidean distance, whatever its number of columns (otherwise the 3 x N_POINTS resampled
# columns would dominate kNN and the RBF kernel).
import argparse

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.common import (RANDOM_SEED, clean_tracks, cross_validate_probabilities, haversine_km,
                        load_data, load_folds, log_experiment, save_predictions,
                        static_features, write_submission)

APPROACH_PREFIX = "distance"

N_POINTS = 20                       # resampling points per series (tracks have 10 to 37 positions)
KM_PER_DEGREE_LAT = 110.57
KM_PER_DEGREE_LON_AT_EQUATOR = 111.32
MIN_NET_DISPLACEMENT_KM = 0.5       # below this, the start->end direction is noise: use the main axis instead

BLOCK_WEIGHTS = {
    "shape": 1.0,
    "speed": 1.0,
    "summary": 1.0,
    "geography": 1.0,
    "static": 1.0,
}


# ----------------------------------------------------------------------------
# One track -> resampled series
# ----------------------------------------------------------------------------

def to_local_km(lat, lon):
    # Equirectangular projection around the mean position (tracks span a few km to a few tens of km)
    lat_center = lat.mean()
    lon_center = lon.mean()
    x_km = (lon - lon_center) * KM_PER_DEGREE_LON_AT_EQUATOR * np.cos(np.radians(lat_center))
    y_km = (lat - lat_center) * KM_PER_DEGREE_LAT
    return x_km, y_km


def travel_direction_angle(x_km, y_km):
    # Angle of the direction of travel: start->end if the vessel really moved, else the main axis
    delta_x = x_km[-1] - x_km[0]
    delta_y = y_km[-1] - y_km[0]
    if np.hypot(delta_x, delta_y) >= MIN_NET_DISPLACEMENT_KM:
        return np.arctan2(delta_y, delta_x)

    positions = np.column_stack([x_km, y_km])
    _, _, principal_axes = np.linalg.svd(positions - positions.mean(axis=0), full_matrices=False)
    main_axis = principal_axes[0]
    return np.arctan2(main_axis[1], main_axis[0])


def rotate_along_travel(x_km, y_km):
    # Rotate so that the direction of travel is the +x axis: the shape no longer depends on the heading
    angle = travel_direction_angle(x_km, y_km)
    cos_angle, sin_angle = np.cos(-angle), np.sin(-angle)
    along_track_km = cos_angle * x_km - sin_angle * y_km
    cross_track_km = sin_angle * x_km + cos_angle * y_km
    return along_track_km, cross_track_km


def resample_on_time_grid(times, values, time_grid):
    # Linear interpolation on a regular time grid (not on the position index: gaps keep their duration).
    # Missing values (e.g. sog not available) are skipped; all-missing -> NaN, imputed later.
    is_valid = ~np.isnan(values)
    if is_valid.sum() == 0:
        return np.full(len(time_grid), np.nan)
    if is_valid.sum() == 1:
        return np.full(len(time_grid), values[is_valid][0])
    return np.interp(time_grid, times[is_valid], values[is_valid])


def track_series(track):
    times = track["t"].to_numpy(dtype=float)
    lat = track["lat"].to_numpy(dtype=float)
    lon = track["lon"].to_numpy(dtype=float)
    sog = track["sog"].to_numpy(dtype=float)

    if len(times) < 2:
        empty = np.full(N_POINTS, np.nan)
        return empty, empty, empty

    x_km, y_km = to_local_km(lat, lon)
    along_track_km, cross_track_km = rotate_along_travel(x_km, y_km)

    time_grid = np.linspace(times[0], times[-1], N_POINTS)
    along_resampled = resample_on_time_grid(times, along_track_km, time_grid)
    cross_resampled = resample_on_time_grid(times, cross_track_km, time_grid)
    sog_resampled = resample_on_time_grid(times, sog, time_grid)
    return along_resampled, cross_resampled, sog_resampled


# ----------------------------------------------------------------------------
# Feature blocks (one row per track)
# ----------------------------------------------------------------------------

def series_blocks(tracks):
    shape_rows = {}
    speed_rows = {}
    for track_id, track in tracks.groupby("track_id", sort=True):
        along_resampled, cross_resampled, sog_resampled = track_series(track)
        shape_rows[track_id] = np.concatenate([along_resampled, cross_resampled])
        speed_rows[track_id] = sog_resampled

    shape_columns = ([f"along_km_{i}" for i in range(N_POINTS)]
                     + [f"cross_km_{i}" for i in range(N_POINTS)])
    speed_columns = [f"sog_{i}" for i in range(N_POINTS)]
    shape = pd.DataFrame.from_dict(shape_rows, orient="index", columns=shape_columns)
    speed = pd.DataFrame.from_dict(speed_rows, orient="index", columns=speed_columns)
    return shape, speed


def summary_block(tracks):
    # tracks come from clean_tracks(): step_distance_km is the distance from the previous position
    by_track = tracks.groupby("track_id")
    sog = by_track["sog"]

    first_positions = by_track[["lat", "lon"]].first()
    last_positions = by_track[["lat", "lon"]].last()
    net_displacement_km = haversine_km(first_positions["lat"], first_positions["lon"],
                                       last_positions["lat"], last_positions["lon"])
    total_distance_km = by_track["step_distance_km"].sum()

    lat_center = by_track["lat"].transform("mean")
    lon_center = by_track["lon"].transform("mean")
    distance_to_center_km = haversine_km(lat_center, lon_center, tracks["lat"], tracks["lon"])
    radius_of_gyration_km = np.sqrt((distance_to_center_km ** 2).groupby(tracks["track_id"]).mean())

    lat_extent_km = (by_track["lat"].max() - by_track["lat"].min()) * KM_PER_DEGREE_LAT
    lon_extent_km = ((by_track["lon"].max() - by_track["lon"].min()) * KM_PER_DEGREE_LON_AT_EQUATOR
                     * np.cos(np.radians(by_track["lat"].mean())))

    return pd.DataFrame({
        "sog_mean": sog.mean(),
        "sog_std": sog.std(),
        "sog_min": sog.min(),
        "sog_max": sog.max(),
        "lat_extent_km": lat_extent_km,
        "lon_extent_km": lon_extent_km,
        "net_displacement_km": net_displacement_km,
        "total_distance_km": total_distance_km,
        "straightness": net_displacement_km / total_distance_km.where(total_distance_km > 0),
        "radius_of_gyration_km": radius_of_gyration_km,
        "n_positions": by_track.size(),
        "duration_min": (by_track["t"].max() - by_track["t"].min()) / 60,
    })


def geography_block(tracks):
    by_track = tracks.groupby("track_id")
    return pd.DataFrame({
        "lat_mean": by_track["lat"].mean(),
        "lon_mean": by_track["lon"].mean(),
    })


def build_features(tracks, static):
    shape, speed = series_blocks(tracks)
    blocks = {
        "shape": shape,
        "speed": speed,
        "summary": summary_block(tracks),
        "geography": geography_block(tracks),
        "static": static_features(static),
    }

    features = pd.concat(blocks.values(), axis=1, join="outer").sort_index()
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.loc[static.index.sort_values()]      # one row per track, even without positions
    block_of_column = {column: name for name, block in blocks.items() for column in block.columns}
    return features, block_of_column


def column_weights(columns, block_of_column):
    # Each block gets a total squared weight of BLOCK_WEIGHTS[block] in the Euclidean distance
    block_sizes = pd.Series(block_of_column).value_counts()
    return np.array([np.sqrt(BLOCK_WEIGHTS[block_of_column[column]] / block_sizes[block_of_column[column]])
                     for column in columns])


def weight_columns(X, weights):
    return X * weights


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

class VesselGroupedKFold:
    # Internal folds of the SVM calibration, grouped by vessel like the outer folds: otherwise
    # the Platt scaling is fitted on tracks of vessels the SVM has already seen, and the
    # probabilities are overconfident. Groups are read from the track_id index, kept by the
    # pipeline with set_output(transform="pandas").
    def __init__(self, vessel_of_track, n_splits=5):
        self.vessel_of_track = vessel_of_track
        self.n_splits = n_splits

    def split(self, X, y, groups=None):
        splitter = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True,
                                        random_state=RANDOM_SEED)
        return splitter.split(X, y, groups=self.vessel_of_track.loc[X.index].to_numpy())

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


def make_models(weights, vessel_of_track):
    def distance_pipeline(model):
        # Impute -> standardise -> weight the blocks -> model
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(),
                             FunctionTransformer(weight_columns, kw_args={"weights": weights}),
                             model)

    models = {}
    for n_neighbors in [10, 15, 30, 50]:
        models[f"knn_k{n_neighbors}"] = distance_pipeline(
            KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance", n_jobs=-1))
    for C, label in [(10.0, "c10")]:  # grid C in {1, 5, 10, 30} already run, plateau from C=5
        # Platt scaling on 5 internal folds (what SVC(probability=True) did, deprecated in sklearn 1.9)
        models[f"svm_rbf_{label}"] = distance_pipeline(
            CalibratedClassifierCV(SVC(kernel="rbf", C=C, gamma="scale"), method="sigmoid",
                                   cv=VesselGroupedKFold(vessel_of_track), ensemble=False)
        ).set_output(transform="pandas")
    models["logreg"] = distance_pipeline(LogisticRegression(max_iter=2000, C=1.0))
    # Not a distance method: kept as a non-linear reference on the same representation
    models["mlp"] = distance_pipeline(
        MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, early_stopping=True,
                      random_state=RANDOM_SEED))
    return models


def describe_representation():
    weights = ", ".join(f"{block}={weight:g}" for block, weight in BLOCK_WEIGHTS.items())
    return (f"along/cross-track km + sog resampled on time ({N_POINTS} pts), summary, geography, "
            f"static; block weights {weights}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None,
                        help="subset of models to run (default: all)")
    parser.add_argument("--no-submission", action="store_true",
                        help="do not write a submission file for the best model")
    args = parser.parse_args()

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    train_tracks = clean_tracks(train_tracks)
    test_tracks = clean_tracks(test_tracks)

    X_train, block_of_column = build_features(train_tracks, train_static)
    X_test, _ = build_features(test_tracks, test_static)
    X_test = X_test[X_train.columns]
    y_train = train_labels.loc[X_train.index, "label"].to_numpy()
    folds = load_folds(X_train.index)

    print(f"\nFeatures: train {X_train.shape}, test {X_test.shape}")
    print("Columns per block:", pd.Series(block_of_column).value_counts().to_dict())

    models = make_models(column_weights(X_train.columns, block_of_column), train_labels["vessel_id"])
    model_names = args.models or list(models)
    unknown_models = set(model_names) - set(models)
    if unknown_models:
        parser.error(f"unknown models {sorted(unknown_models)}; choose among {list(models)}")

    cv_accuracy_by_model = {}
    test_probabilities_by_model = {}
    for model_name in model_names:
        approach_name = f"{APPROACH_PREFIX}_{model_name}"
        print(f"\n{approach_name}")
        oof_probabilities, test_probabilities, fold_metrics = cross_validate_probabilities(
            models[model_name], X_train, y_train, folds, X_test)

        save_predictions(approach_name, oof_probabilities, test_probabilities)
        log_experiment(approach_name, f"{describe_representation()}, {model_name}", fold_metrics)
        cv_accuracy_by_model[model_name] = fold_metrics["accuracy"].mean()
        test_probabilities_by_model[model_name] = test_probabilities

    best_model = max(cv_accuracy_by_model, key=cv_accuracy_by_model.get)
    best_accuracy = cv_accuracy_by_model[best_model]
    print(f"\nBest model: {best_model} (CV accuracy {best_accuracy:.4f})")

    if not args.no_submission:
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        write_submission(test_probabilities_by_model[best_model], best_accuracy,
                         filename=f"{today}_{APPROACH_PREFIX}_{best_model}.csv")


if __name__ == "__main__":
    main()
