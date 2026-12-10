
import os

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

DATA_DIR = "Data"

def load_data(data_dir=DATA_DIR):

    def read(name, **kw):
        return pd.read_csv(os.path.join(data_dir, name), **kw)
    train_tracks = read("train_tracks.csv")
    train_static = read("train_static.csv", index_col="track_id")
    train_labels = read("train_labels.csv", index_col="track_id")
    test_tracks = read("test_tracks.csv")
    test_static = read("test_static.csv", index_col="track_id")
    return train_tracks, train_static, train_labels, test_tracks, test_static


def compute_features(tracks, static):

    g = tracks.groupby("track_id")
    X = pd.DataFrame({
        "sog_mean": g["sog"].mean(),
    })
    X = X.join(static[["length"]])
    return X


def write_submission(track_ids, predictions, probabilities, classes, estimated_score,path="submission.csv"):

    sub = pd.DataFrame({"Id": track_ids, "Predicted": predictions})
    for k, c in enumerate(classes):
        sub[f"P_{c}"] = probabilities[:, k]
    with open(path, "w") as f:
        f.write(",".join(sub.columns) + "\n")
        f.write(f"Estimated,{estimated_score}" + ",0" * len(classes) + "\n")
        sub.to_csv(f, index=False, header=False)
    print(f"Submission written to '{path}' ({len(sub)} tracks).")


if __name__ == "__main__":

    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    print(f"Learning set: {train_labels.shape[0]} tracks, {len(train_tracks)} positions")
    print(f"Test set:     {test_tracks.track_id.nunique()} tracks, {len(test_tracks)} positions")

    X_train = compute_features(train_tracks, train_static)
    train_labels = train_labels.loc[X_train.index]
    y_train = train_labels["label"].values
    groups = train_labels["vessel_id"].values

    estimated_accuracy = 0.0

    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         KNeighborsClassifier(n_neighbors=1))
    
    model.fit(X_train, y_train)
    X_test = compute_features(test_tracks, test_static)
    write_submission(X_test.index, model.predict(X_test), model.predict_proba(X_test),classes=model.classes_, estimated_score=estimated_accuracy)
