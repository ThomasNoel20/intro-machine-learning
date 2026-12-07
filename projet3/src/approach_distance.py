import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from common import load_data, load_folds, cross_validate_probabilities, save_predictions, log_experiment, write_submission

# Define a fixed number of resampling points to ensure exact consistency between train and test sets
N_POINTS = 20

def haversine_km(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance between two points on the earth in kilometers.
    """
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def resample_series(series, n_points):
    """
    Interpolate a time series to a fixed length of n_points using linear interpolation.
    """
    original_length = len(series)
    if original_length < 2:
        return np.zeros(n_points)

    old_indices = np.linspace(0, original_length - 1, original_length)
    new_indices = np.linspace(0, original_length - 1, n_points)

    return np.interp(new_indices, old_indices, series)

def compute_features(tracks, static):
    """
    Transform variable-length tracking trajectories into fixed-size feature vectors
    via spatial centering and resampling, and combine them with comprehensive static
    and geometric ship metadata.
    """
    tracks_by_id = tracks.groupby("track_id")

    features_list = []
    track_ids = []

    for track_id, group in tracks_by_id:
        lat = group["lat"].values
        lon = group["lon"].values
        sog = group["sog"].values

        # Spatial centering: make trajectories translation-invariant
        if len(lat) > 0:
            lat_centered = lat - np.mean(lat)
            lon_centered = lon - np.mean(lon)
        else:
            lat_centered, lon_centered = lat, lon

        # Resample shape (lat/lon) and speed (sog) to fixed N_POINTS each
        lat_resampled = resample_series(lat_centered, n_points=N_POINTS)
        lon_resampled = resample_series(lon_centered, n_points=N_POINTS)
        sog_resampled = resample_series(sog, n_points=N_POINTS)

        # Concatenate resampled profiles into a flat dynamic vector
        dynamic_vector = np.concatenate([lat_resampled, lon_resampled, sog_resampled])

        # Compute complementary global statistical and geometric features
        sog_mean = np.mean(sog) if len(sog) > 0 else 0
        sog_std = np.std(sog) if len(sog) > 0 else 0
        sog_max = np.max(sog) if len(sog) > 0 else 0
        sog_min = np.min(sog) if len(sog) > 0 else 0

        lat_extent = np.max(lat) - np.min(lat) if len(lat) > 0 else 0
        lon_extent = np.max(lon) - np.min(lon) if len(lat) > 0 else 0

        if len(lat) >= 2:
            net_disp = haversine_km(lat[0], lon[0], lat[-1], lon[-1])
            distances = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
            total_dist = np.sum(distances)
            straightness = net_disp / (total_dist + 1e-5)
        else:
            net_disp, total_dist, straightness = 0, 0, 0

        if len(lat) > 0:
            lat_center, lon_center = np.mean(lat), np.mean(lon)
            var_dist = np.mean((lat - lat_center)**2 + (lon - lon_center)**2)
            radius_gyration = np.sqrt(var_dist)
        else:
            radius_gyration = 0

        stat_vector = [
            sog_mean, sog_std, sog_max, sog_min,
            lat_extent, lon_extent,
            net_disp, total_dist, straightness,
            radius_gyration,
            len(lat)
        ]

        # Combine dynamic resampled arrays with global statistical features
        full_vector = np.concatenate([dynamic_vector, stat_vector])

        features_list.append(full_vector)
        track_ids.append(track_id)

    # Build dataframe with explicit column names matching N_POINTS
    col_names = (
        [f"lat_c_{i}" for i in range(N_POINTS)] +
        [f"lon_c_{i}" for i in range(N_POINTS)] +
        [f"sog_r_{i}" for i in range(N_POINTS)] +
        [
            "sog_mean", "sog_std", "sog_max", "sog_min",
            "lat_extent", "lon_extent",
            "net_disp", "total_dist", "straightness",
            "radius_gyration", "n_points"
        ]
    )
    features_df = pd.DataFrame(features_list, index=track_ids, columns=col_names)

    # Handle static index alignment and include all static attributes (length, width, aspect ratio)
    if "track_id" in static.columns:
        static_indexed = static.set_index("track_id")
    else:
        static_indexed = static

    static_features_df = static_indexed[["length", "width"]].copy()
    static_features_df["length_width_ratio"] = static_features_df["length"] / (static_features_df["width"] + 1e-5)

    # Merge dynamic resampled features with comprehensive static ship metadata
    final_features = features_df.join(static_features_df, how="left")

    return final_features

if __name__ == "__main__":
    # Load dataset through the shared common module
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()

    # Compute features for training and test sets using the fixed N_POINTS configuration
    X_train = compute_features(train_tracks, train_static)
    X_test = compute_features(test_tracks, test_static)

    # Align labels with training features index and load grouped cross-validation folds
    y_train = train_labels.loc[X_train.index, "label"].to_numpy()
    folds = load_folds(X_train.index)

    # Define a dictionary of models to test and compare
    models_to_test = {
        "distance_knn_k10": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=10)),
        "distance_knn_k15": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "distance_knn_k30": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=30)),
        "distance_svm_rbf_c01": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, kernel='rbf', C=0.1)),
        "distance_svm_rbf_c1": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, kernel='rbf', C=1.0)),
        "distance_svm_rbf_c2": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, kernel='rbf', C=2.0)),
        "distance_svm_rbf_c5": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, kernel='rbf', C=5.0)),
        "distance_svm_rbf_c10": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, kernel='rbf', C=10.0)),
        "distance_logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
        "distance_mlp": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42))
    }

    # Evaluate each model configuration sequentially
    for approach_name, model in models_to_test.items():
        print(f"\nEvaluating model: {approach_name}")

        # Run cross-validation and get out-of-fold and test probabilities
        oof_probabilities, test_probabilities, fold_metrics = cross_validate_probabilities(
            model, X_train, y_train, folds, X_test)

        # Save predictions, log experiment metrics, and export submission file
        save_predictions(approach_name, oof_probabilities, test_probabilities)

        mean_acc = fold_metrics.accuracy.mean()
        log_experiment(approach_name, f"centered resampled lat/lon/sog ({N_POINTS} pts) + rich static features using {approach_name}", fold_metrics)

        print(f"[{approach_name}] Mean CV Accuracy: {mean_acc:.4f}")

        write_submission(test_probabilities, estimated_accuracy=mean_acc, filename=f"{approach_name}.csv")