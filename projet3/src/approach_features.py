# Approach 1: hand-crafted features per track + tree models (RF, ExtraTrees, LightGBM).
# Run from projet3/: python -m src.approach_features [--models rf extratrees lgbm]
import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.common import (RANDOM_SEED, clean_tracks, cross_validate_probabilities, haversine_km,
                        load_data, load_folds, log_experiment, save_predictions,
                        static_features, write_submission)

STOPPED_MAX_KNOTS = 0.5
SLOW_MAX_KNOTS = 5.0
MOVING_MIN_KNOTS = 1.0   # below this, cog and heading are unreliable
SHARP_TURN_DEG_PER_MIN = 10.0
STRONG_ACCELERATION_KN_PER_MIN = 0.5
KM_PER_DEGREE_LAT = 110.57
KM_PER_DEGREE_LON_AT_EQUATOR = 111.32

# Exponent a of the track weights n_tracks_of_vessel ** -a: 0.5 = vessels weigh sqrt(n_tracks),
# 1 = every vessel weighs the same. The learning curve shows the model is limited by the number
# of distinct vessels, and vessels with many near-identical tracks (ferries) dominate otherwise.
VESSEL_WEIGHT_EXPONENTS = {"lgbm_vessel_sqrt": 0.5, "lgbm_vessel_inverse": 1.0}

# lgbm_seeds averages LightGBM models that differ only by their seed (row and column subsampling):
# lower variance, useful since the learning curve shows the model is limited by the data
N_LGBM_SEEDS = 5

LGBM_PARAMS = {
    "n_estimators": 800,
    "learning_rate": 0.02,
    "num_leaves": 31,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


# ----------------------------------------------------------------------------
# Per-position columns
# ----------------------------------------------------------------------------

def wrap_angle_deg(angle):
    # Map an angle difference to [-180, 180)
    return (angle + 180) % 360 - 180


def add_motion_columns(tracks):
    tracks = tracks.copy()
    by_track = tracks.groupby("track_id")
    delta_time_min = tracks["delta_time_s"] / 60
    is_moving = tracks["sog"] >= MOVING_MIN_KNOTS

    cog_change = tracks["cog"] - by_track["cog"].shift()
    turn_rate = wrap_angle_deg(cog_change).abs() / delta_time_min
    tracks["turn_rate_deg_min"] = turn_rate.where(is_moving)

    sog_change = tracks["sog"] - by_track["sog"].shift()
    tracks["acceleration_kn_min"] = sog_change / delta_time_min

    drift = wrap_angle_deg(tracks["cog"] - tracks["heading"]).abs()
    tracks["drift_deg"] = drift.where(is_moving)

    cog_rad = np.radians(tracks["cog"].where(is_moving))
    tracks["cog_cos"] = np.cos(cog_rad)
    tracks["cog_sin"] = np.sin(cog_rad)

    tracks["is_stopped"] = tracks["sog"] < STOPPED_MAX_KNOTS
    tracks["is_slow"] = tracks["sog"].between(STOPPED_MAX_KNOTS, SLOW_MAX_KNOTS)
    tracks["is_cruising"] = tracks["sog"] > SLOW_MAX_KNOTS

    # A stop starts when the vessel is stopped and was not at the previous position
    was_stopped = tracks.groupby("track_id")["is_stopped"].shift(fill_value=False)
    tracks["is_stop_start"] = tracks["is_stopped"] & ~was_stopped

    is_strong_acceleration = tracks["acceleration_kn_min"].abs() > STRONG_ACCELERATION_KN_PER_MIN
    tracks["is_strong_acceleration"] = is_strong_acceleration
    tracks["cruise_sog"] = tracks["sog"].where(tracks["is_cruising"])
    return tracks


# ----------------------------------------------------------------------------
# Feature families (one row per track)
# ----------------------------------------------------------------------------

def speed_features(tracks):
    tracks = tracks.assign(acceleration_abs=tracks["acceleration_kn_min"].abs())
    by_track = tracks.groupby("track_id")
    sog = by_track["sog"]
    features = pd.DataFrame({
        "sog_mean": sog.mean(),
        "sog_std": sog.std(),
        "sog_median": sog.median(),
        "sog_q10": sog.quantile(0.1),
        "sog_q90": sog.quantile(0.9),
        "sog_max": sog.max(),
        "fraction_stopped": by_track["is_stopped"].mean(),
        "fraction_slow": by_track["is_slow"].mean(),
        "fraction_cruising": by_track["is_cruising"].mean(),
        "acceleration_abs_mean": by_track["acceleration_abs"].mean(),
        "acceleration_std": by_track["acceleration_kn_min"].std(),
        "fraction_strong_acceleration": by_track["is_strong_acceleration"].mean(),
        "n_stops": by_track["is_stop_start"].sum(),
        "cruise_sog_median": by_track["cruise_sog"].median(),
        "cruise_sog_std": by_track["cruise_sog"].std(),
    })
    features["sog_variation_coef"] = features["sog_std"] / features["sog_mean"]
    return features


def turning_features(tracks):
    tracks = tracks.assign(is_sharp_turn=tracks["turn_rate_deg_min"] > SHARP_TURN_DEG_PER_MIN)
    by_track = tracks.groupby("track_id")
    turn_rate = by_track["turn_rate_deg_min"]

    # Mean resultant length of the course: 1 = constant course
    cos_mean = by_track["cog_cos"].mean()
    sin_mean = by_track["cog_sin"].mean()
    cog_consistency = np.sqrt(cos_mean ** 2 + sin_mean ** 2)

    return pd.DataFrame({
        "turn_rate_mean": turn_rate.mean(),
        "turn_rate_std": turn_rate.std(),
        "turn_rate_max": turn_rate.max(),
        "fraction_sharp_turns": by_track["is_sharp_turn"].mean(),
        "cog_consistency": cog_consistency,
    })


def drift_features(tracks):
    tracks = tracks.assign(heading_missing=tracks["heading"].isna())
    by_track = tracks.groupby("track_id")
    return pd.DataFrame({
        "drift_mean": by_track["drift_deg"].mean(),
        "drift_max": by_track["drift_deg"].max(),
        "heading_missing_fraction": by_track["heading_missing"].mean(),
    })


def trajectory_features(tracks):
    by_track = tracks.groupby("track_id")
    first = by_track[["lat", "lon"]].first()
    last = by_track[["lat", "lon"]].last()

    total_distance = by_track["step_distance_km"].sum()
    net_displacement = haversine_km(first["lat"], first["lon"], last["lat"], last["lon"])
    straightness = net_displacement / total_distance.where(total_distance > 0)

    # Local flat projection around the track centroid, in km
    lat_center = by_track["lat"].transform("mean")
    lon_center = by_track["lon"].transform("mean")
    km_per_degree_lon = KM_PER_DEGREE_LON_AT_EQUATOR * np.cos(np.radians(lat_center))
    x_km = (tracks["lon"] - lon_center) * km_per_degree_lon
    y_km = (tracks["lat"] - lat_center) * KM_PER_DEGREE_LAT
    squared_distance_to_center = x_km ** 2 + y_km ** 2
    mean_squared_distance = squared_distance_to_center.groupby(tracks["track_id"]).mean()

    return pd.DataFrame({
        "total_distance_km": total_distance,
        "net_displacement_km": net_displacement,
        "straightness": straightness,
        "radius_of_gyration_km": np.sqrt(mean_squared_distance),
        "lat_extent": by_track["lat"].max() - by_track["lat"].min(),
        "lon_extent": by_track["lon"].max() - by_track["lon"].min(),
    })


def time_features(tracks):
    by_track = tracks.groupby("track_id")
    duration_s = by_track["t"].max() - by_track["t"].min()
    return pd.DataFrame({
        "duration_min": duration_s / 60,
        "n_points": by_track.size(),
        "delta_time_mean_s": by_track["delta_time_s"].mean(),
        "n_gaps": by_track["is_after_gap"].sum(),
    })


def evolution_features(tracks):
    # Change between the first and second half of the track (e.g. transit then fishing)
    by_track = tracks.groupby("track_id")
    t_start = by_track["t"].transform("min")
    t_end = by_track["t"].transform("max")
    is_second_half = tracks["t"] > (t_start + t_end) / 2
    by_track_and_half = tracks.groupby(["track_id", is_second_half])

    sog_by_half = by_track_and_half["sog"].mean().unstack()
    turn_by_half = by_track_and_half["turn_rate_deg_min"].mean().unstack()
    return pd.DataFrame({
        "sog_change_between_halves": sog_by_half[True] - sog_by_half[False],
        "turn_rate_change_between_halves": turn_by_half[True] - turn_by_half[False],
    })


def geography_features(tracks):
    by_track = tracks.groupby("track_id")
    return pd.DataFrame({
        "lat_mean": by_track["lat"].mean(),
        "lon_mean": by_track["lon"].mean(),
        "lat_start": by_track["lat"].first(),
        "lon_start": by_track["lon"].first(),
        "lat_end": by_track["lat"].last(),
        "lon_end": by_track["lon"].last(),
        "lat_min": by_track["lat"].min(),
        "lat_max": by_track["lat"].max(),
        "lon_min": by_track["lon"].min(),
        "lon_max": by_track["lon"].max(),
    })


FEATURE_FAMILIES = [speed_features, turning_features, drift_features, trajectory_features,
                    time_features, evolution_features, geography_features]


def build_features(tracks, static):
    tracks = add_motion_columns(tracks)
    features = static_features(static)
    for family in FEATURE_FAMILIES:
        features = features.join(family(tracks))

    features["speed_length_ratio"] = features["sog_mean"] / np.sqrt(features["length"])
    features = features.replace([np.inf, -np.inf], np.nan)
    return features


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

def vessel_weights(vessel_of_track, exponent):
    n_tracks_of_vessel = vessel_of_track.map(vessel_of_track.value_counts())
    weights = n_tracks_of_vessel ** -exponent
    # Mean 1: same total weight as unweighted training, so LGBM_PARAMS keep their meaning
    return (weights / weights.mean()).to_numpy()


def make_models():
    random_forest = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                           n_jobs=-1, random_state=RANDOM_SEED)
    extra_trees = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2,
                                       n_jobs=-1, random_state=RANDOM_SEED)
    lightgbm = LGBMClassifier(**LGBM_PARAMS)
    lightgbm_seeds = VotingClassifier(
        [(f"seed_{seed}", LGBMClassifier(**{**LGBM_PARAMS, "random_state": seed}))
         for seed in range(RANDOM_SEED, RANDOM_SEED + N_LGBM_SEEDS)],
        voting="soft")
    # RF and ExtraTrees get an imputer; LightGBM handles NaN natively
    return {
        "rf": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), random_forest),
        "extratrees": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), extra_trees),
        "lgbm": lightgbm,
        "lgbm_seeds": lightgbm_seeds,
        **{name: LGBMClassifier(**LGBM_PARAMS) for name in VESSEL_WEIGHT_EXPONENTS},
    }


# ----------------------------------------------------------------------------

def main():
    models = make_models()
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(models), default=list(models))
    args = parser.parse_args()

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    train_tracks = clean_tracks(train_tracks)
    test_tracks = clean_tracks(test_tracks)

    X_train = build_features(train_tracks, train_static)
    X_test = build_features(test_tracks, test_static)
    y_train = train_labels.loc[X_train.index, "label"].to_numpy()
    vessel_of_track = train_labels.loc[X_train.index, "vessel_id"]
    folds = load_folds(X_train.index)

    n_features = X_train.shape[1]
    print(f"\nFeatures: train {X_train.shape}, test {X_test.shape}")
    missing_fraction = X_train.isna().mean().sort_values(ascending=False)
    print("Most missing features:")
    print(missing_fraction.head(5).round(3).to_string())

    cv_accuracy_by_model = {}
    test_probabilities_by_model = {}
    for model_name in args.models:
        approach_name = f"features_{model_name}"
        print(f"\n{approach_name}")
        sample_weight = None
        if model_name in VESSEL_WEIGHT_EXPONENTS:
            sample_weight = vessel_weights(vessel_of_track, VESSEL_WEIGHT_EXPONENTS[model_name])
        oof_probabilities, test_probabilities, fold_metrics = cross_validate_probabilities(
            models[model_name], X_train, y_train, folds, X_test, sample_weight=sample_weight)

        save_predictions(approach_name, oof_probabilities, test_probabilities)
        log_experiment(approach_name, f"{n_features} hand-crafted features, {model_name}", fold_metrics)
        cv_accuracy_by_model[model_name] = fold_metrics["accuracy"].mean()
        test_probabilities_by_model[model_name] = test_probabilities

    best_model = max(cv_accuracy_by_model, key=cv_accuracy_by_model.get)
    best_accuracy = cv_accuracy_by_model[best_model]
    print(f"\nBest model: {best_model} (CV accuracy {best_accuracy:.4f})")

    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    write_submission(test_probabilities_by_model[best_model], best_accuracy,
                     filename=f"{today}_features_{best_model}.csv")


if __name__ == "__main__":
    main()
