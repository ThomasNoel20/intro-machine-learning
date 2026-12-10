# Approach 2: per-position sequences + 1D-CNN (PyTorch).
# Run from projet3/: python -m src.approach_sequence [--epochs N]
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import (CLASSES, PROBABILITY_COLUMNS, RANDOM_SEED, RESULTS_DIR, clean_tracks,
                        evaluate, evaluate_per_fold, load_data, load_folds, log_experiment,
                        save_predictions, static_features, write_submission)

MAX_LEN = 37
CONTINUOUS = [
    "sog", "lat_relative", "lon_relative", "delta_time_s", "step_distance_km",
    "cog_sin", "cog_cos", "heading_sin", "heading_cos",
]
BINARY = ["is_after_gap", "sog_missing", "cog_missing", "heading_missing"]
TEMPORAL_COLUMNS = CONTINUOUS + BINARY

CNN_PARAMS = {
    "epochs": 32,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "conv_channels": (32, 64),
    "kernel_size": 3,
    "static_units": 16,
    "hidden_units": 32,
    "dropout": 0.2,
}


# ----------------------------------------------------------------------------
# Per-position columns
# ----------------------------------------------------------------------------

def add_sequence_columns(tracks):
    tracks = tracks.sort_values(["track_id", "t"]).copy()
    by_track = tracks.groupby("track_id", sort=False)
    tracks["lat_relative"] = tracks["lat"] - by_track["lat"].transform("first")
    tracks["lon_relative"] = tracks["lon"] - by_track["lon"].transform("first")

    # No previous observation exists at the start of each track
    first = by_track.cumcount() == 0
    tracks.loc[first, ["delta_time_s", "step_distance_km"]] = 0.0

    for angle in ("cog", "heading"):
        radians = np.deg2rad(tracks[angle])
        tracks[f"{angle}_sin"] = np.sin(radians)
        tracks[f"{angle}_cos"] = np.cos(radians)
    for col in ("sog", "cog", "heading"):
        tracks[f"{col}_missing"] = tracks[col].isna().astype(np.float32)
    return tracks


# ----------------------------------------------------------------------------
# Sequence features (one sequence per track)
# ----------------------------------------------------------------------------

def build_sequences(tracks, track_ids):
    tracks = add_sequence_columns(tracks)
    position = tracks.groupby("track_id", sort=False).cumcount().to_numpy()
    row = track_ids.get_indexer(tracks["track_id"])
    if (row < 0).any() or (position >= MAX_LEN).any():
        raise ValueError("Unknown track_id or track longer than MAX_LEN")

    X = np.zeros((len(track_ids), MAX_LEN, len(TEMPORAL_COLUMNS)), dtype=np.float32)
    mask = np.zeros((len(track_ids), MAX_LEN), dtype=bool)
    values = tracks[TEMPORAL_COLUMNS].to_numpy(dtype=np.float32)
    values[~np.isfinite(values)] = np.nan
    X[row, position] = values
    mask[row, position] = True
    if not mask.any(axis=1).all():
        raise ValueError("At least one track has no observations")
    return X, mask


def build_features(tracks, static):
    X, mask = build_sequences(tracks, static.index)
    S = static_features(static).replace([np.inf, -np.inf], np.nan).to_numpy()
    return X, S, mask


# ----------------------------------------------------------------------------
# Fold-specific preprocessing
# ----------------------------------------------------------------------------

def fit_temporal_scaler(X, mask):
    # Fit only on real observations from the training portion of a fold
    return StandardScaler().fit(X[mask][:, :len(CONTINUOUS)])


def transform_sequences(X, mask, scaler):
    # Missing continuous values -> normalized zero; padding remains zero
    result = np.zeros_like(X)
    valid = X[mask].copy()
    valid[:, :len(CONTINUOUS)] = scaler.transform(valid[:, :len(CONTINUOUS)])
    result[mask] = np.nan_to_num(valid, nan=0.0, posinf=0.0, neginf=0.0)
    return result


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class SequenceCNN(nn.Module):
    def __init__(self, n_temporal, n_static):
        super().__init__()
        c1, c2 = CNN_PARAMS["conv_channels"]
        kernel_size = CNN_PARAMS["kernel_size"]
        static_units = CNN_PARAMS["static_units"]
        hidden_units = CNN_PARAMS["hidden_units"]

        self.conv1 = nn.Conv1d(n_temporal, c1, kernel_size, padding="same")
        self.conv2 = nn.Conv1d(c1, c2, kernel_size, padding="same")
        self.static_branch = nn.Sequential(nn.Linear(n_static, static_units), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Linear(c2 + static_units, hidden_units), nn.ReLU(),
            nn.Dropout(CNN_PARAMS["dropout"]), nn.Linear(hidden_units, len(CLASSES)),
        )

    def forward(self, temporal, static, mask):
        # PyTorch Conv1d expects (batch, channels, time).
        x = temporal.transpose(1, 2)
        m = mask.unsqueeze(1).to(x.dtype)
        x = torch.relu(self.conv1(x * m)) * m
        x = torch.relu(self.conv2(x)) * m
        # Mean over valid time steps, separately for every filter.
        x = x.sum(dim=2) / m.sum(dim=2).clamp_min(1)
        s = self.static_branch(static)
        return self.classifier(torch.cat((x, s), dim=1))  # logits


# ----------------------------------------------------------------------------
# Training and prediction
# ----------------------------------------------------------------------------

def make_loader(X, S, mask, y=None, shuffle=False):
    arrays = (X, S, mask) if y is None else (X, S, mask, y)
    dataset = TensorDataset(*(torch.from_numpy(a) for a in arrays))
    return DataLoader(dataset, batch_size=CNN_PARAMS["batch_size"], shuffle=shuffle)


def train_epoch(model, loader, optimizer, loss_fn):
    model.train()
    for temporal, static, mask, labels in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(temporal, static, mask), labels)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate_loss(model, loader, loss_fn):
    model.eval()
    total = 0.0
    for temporal, static, mask, labels in loader:
        total += loss_fn(model(temporal, static, mask), labels).item() * len(labels)
    return total / len(loader.dataset)


@torch.no_grad()
def predict_probabilities(model, loader):
    model.eval()
    return np.concatenate([
        torch.softmax(model(temporal, static, mask), dim=1).numpy()
        for temporal, static, mask in loader
    ])


def fit_predict(train_data, y_train, prediction_data, epochs, y_val=None):
    X_train, S_train, mask_train = train_data
    X_pred, S_pred, mask_pred = prediction_data

    # Fit preprocessing only on the training data.
    scaler = fit_temporal_scaler(X_train, mask_train)
    X_train = transform_sequences(X_train, mask_train, scaler)
    X_pred = transform_sequences(X_pred, mask_pred, scaler)
    static_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    S_train = static_pipeline.fit_transform(S_train).astype(np.float32)
    S_pred = static_pipeline.transform(S_pred).astype(np.float32)

    torch.manual_seed(RANDOM_SEED)
    model = SequenceCNN(X_train.shape[2], S_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=CNN_PARAMS["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    train_loader = make_loader(X_train, S_train, mask_train, y_train, shuffle=True)
    history = []
    if y_val is not None:
        train_eval = make_loader(X_train, S_train, mask_train, y_train)
        val_loader = make_loader(X_pred, S_pred, mask_pred, y_val)

    for _ in range(epochs):
        train_epoch(model, train_loader, optimizer, loss_fn)
        if y_val is not None:
            # Measure both losses at the same weights, with dropout disabled.
            # Preserve the training RNG when iterating over evaluation loaders.
            with torch.random.fork_rng(devices=[]):
                history.append((evaluate_loss(model, train_eval, loss_fn),
                                evaluate_loss(model, val_loader, loss_fn)))

    probabilities = predict_probabilities(model, make_loader(X_pred, S_pred, mask_pred))
    return probabilities, history


# ----------------------------------------------------------------------------
# Cross-validation
# ----------------------------------------------------------------------------

def cross_validate(data, y, labels, folds, epochs):
    oof = np.zeros((len(y), len(CLASSES)))
    histories = []
    for fold in sorted(np.unique(folds)):
        val = folds == fold
        train = ~val
        oof[val], history = fit_predict(tuple(a[train] for a in data), y[train],
                                        tuple(a[val] for a in data), epochs, y_val=y[val])
        histories.append(history)
        metrics = evaluate(oof[val], labels[val])
        print(f"  fold {fold}: accuracy={metrics['accuracy']:.4f}  brier={metrics['brier']:.4f}")
    return oof, evaluate_per_fold(oof, labels, folds), np.asarray(histories)


# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=CNN_PARAMS["epochs"])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(2)

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    train_data = build_features(clean_tracks(train_tracks), train_static)
    test_data = build_features(clean_tracks(test_tracks), test_static)
    ids = train_static.index
    labels = train_labels.loc[ids, "label"].to_numpy()
    y = np.array([CLASSES.index(label) for label in labels], dtype=np.int64)
    folds = load_folds(ids).to_numpy()
    if pd.Series(folds, index=ids).groupby(train_labels.loc[ids, "vessel_id"]).nunique().gt(1).any():
        raise ValueError("A vessel appears in multiple folds")

    approach_name = "sequence_cnn"
    print(f"\n{approach_name}")
    oof, fold_metrics, histories = cross_validate(train_data, y, labels, folds, args.epochs)
    accuracy = fold_metrics["accuracy"].mean()
    print(f"  CV: accuracy={accuracy:.4f}  brier={fold_metrics['brier'].mean():.4f}")

    # Refit on all training tracks, as in common.cross_validate_probabilities.
    test, _ = fit_predict(train_data, y, test_data, args.epochs)
    oof_probabilities = pd.DataFrame(oof, index=ids, columns=PROBABILITY_COLUMNS)
    test_probabilities = pd.DataFrame(test, index=test_static.index, columns=PROBABILITY_COLUMNS)
    save_predictions(approach_name, oof_probabilities, test_probabilities)
    params = {**CNN_PARAMS, "epochs": args.epochs}
    # Losses and actual settings, read by analyse_sequence.py
    history = {"params": params, "seed": RANDOM_SEED, "histories": histories.tolist()}
    with (RESULTS_DIR / "history_sequence_cnn.json").open("w") as file:
        json.dump(history, file, indent=2)

    params_description = "_".join(f"{key}={value}".replace(" ", "") for key, value in params.items())
    log_experiment(approach_name, f"1D-CNN, {params_description}", fold_metrics)

    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    write_submission(test_probabilities, accuracy, filename=f"{today}_{approach_name}.csv")


if __name__ == "__main__":
    main()
