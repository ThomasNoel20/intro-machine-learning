"""
Socle commun du projet 3 (ELEN0062) - classification du type de navire.

Ce module est partagé par les trois approches et ne doit plus être modifié
une fois figé (sauf accord du groupe). Il fournit :
    - le chargement des données          : load_data()
    - les folds de validation communs    : make_folds() / load_folds()
    - les métriques officielles          : evaluate()
    - une CV générique pour sklearn      : cross_validate_probabilities()
    - le contrat d'échange entre parties : save_predictions() / load_predictions()
    - l'écriture de la soumission        : write_submission()

Contrat entre les parties
-------------------------
Chaque approche <nom> produit deux fichiers dans results/ :
    oof_<nom>.csv  : probabilités out-of-fold sur le train (une ligne par track du train),
                     calculées avec les folds de results/folds.csv
    test_<nom>.csv : probabilités sur le test (une ligne par track du test)
Colonnes : track_id, P_Cargo, P_Fishing, P_Passenger, P_Recreational, P_Service, P_Tanker

Usage (depuis la racine projet3/) :
    python -m src.common      # génère results/folds.csv (une seule fois, puis on commite)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

# ----------------------------------------------------------------------------
# Constantes
# ----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"
RESULTS_DIR = PROJECT_ROOT / "results"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
FOLDS_PATH = RESULTS_DIR / "folds.csv"

# Ordre alphabétique = ordre des colonnes de sample_submission.csv
CLASSES = ["Cargo", "Fishing", "Passenger", "Recreational", "Service", "Tanker"]
PROBABILITY_COLUMNS = [f"P_{class_name}" for class_name in CLASSES]

N_FOLDS = 5
RANDOM_SEED = 42

N_TRAIN_TRACKS = 20559
N_TEST_TRACKS = 8811


# ----------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    """Charge les cinq fichiers CSV.

    Returns
    -------
    train_tracks : DataFrame, une ligne par position (track_id, t, lat, lon, sog, cog, heading)
    train_static : DataFrame indexé par track_id (length, width)
    train_labels : DataFrame indexé par track_id (vessel_id, label)
    test_tracks  : DataFrame, même format que train_tracks
    test_static  : DataFrame indexé par track_id (length, width)
    """
    data_dir = Path(data_dir)
    train_tracks = pd.read_csv(data_dir / "train_tracks.csv")
    train_static = pd.read_csv(data_dir / "train_static.csv", index_col="track_id")
    train_labels = pd.read_csv(data_dir / "train_labels.csv", index_col="track_id")
    test_tracks = pd.read_csv(data_dir / "test_tracks.csv")
    test_static = pd.read_csv(data_dir / "test_static.csv", index_col="track_id")

    # Ordre garanti : positions triées par track puis par temps
    train_tracks = train_tracks.sort_values(["track_id", "t"]).reset_index(drop=True)
    test_tracks = test_tracks.sort_values(["track_id", "t"]).reset_index(drop=True)
    train_static = train_static.sort_index()
    train_labels = train_labels.sort_index()
    test_static = test_static.sort_index()

    return train_tracks, train_static, train_labels, test_tracks, test_static


# ----------------------------------------------------------------------------
# Folds de validation (communs à tout le groupe)
# ----------------------------------------------------------------------------

def make_folds(train_labels, n_folds=N_FOLDS, random_seed=RANDOM_SEED, path=FOLDS_PATH):
    """Crée les folds de validation et les sauvegarde dans results/folds.csv.

    Les folds sont groupés par vessel_id (comme le split train/test officiel :
    un navire n'apparaît jamais dans deux folds) et stratifiés par classe.
    """
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                    random_state=random_seed)
    fold_of_track = pd.Series(-1, index=train_labels.index, name="fold")
    for fold_index, (_, validation_positions) in enumerate(
            splitter.split(train_labels, train_labels["label"], train_labels["vessel_id"])):
        fold_of_track.iloc[validation_positions] = fold_index

    assert (fold_of_track >= 0).all(), "certaines tracks n'ont pas reçu de fold"
    folds = fold_of_track.to_frame()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path)
    return folds["fold"]


def load_folds(train_index=None, path=FOLDS_PATH):
    """Charge les folds communs (Series track_id -> fold).

    Si train_index est donné, les folds sont réordonnés selon cet index.
    """
    folds = pd.read_csv(path, index_col="track_id")["fold"]
    if train_index is not None:
        missing_tracks = pd.Index(train_index).difference(folds.index)
        if len(missing_tracks) > 0:
            raise ValueError(f"{len(missing_tracks)} tracks sans fold (ex. {missing_tracks[:5].tolist()})")
        folds = folds.loc[train_index]
    return folds


# ----------------------------------------------------------------------------
# Métriques officielles
# ----------------------------------------------------------------------------

def evaluate(probabilities, true_labels):
    """Précision et score de Brier, comme définis dans l'énoncé.

    Parameters
    ----------
    probabilities : array (n_tracks, 6) ou DataFrame avec les colonnes P_<classe>,
                    colonnes dans l'ordre de CLASSES
    true_labels   : array-like de noms de classes

    Returns
    -------
    dict avec "accuracy" et "brier" (Brier : plus bas = meilleur, 0 à 2)
    """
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
    brier = float(((one_hot_truth - probabilities) ** 2).sum(axis=1).mean())
    return {"accuracy": accuracy, "brier": brier}


def evaluate_per_fold(oof_probabilities, true_labels, folds):
    """Métriques par fold (utile pour l'écart-type et l'estimation de la précision test)."""
    rows = []
    for fold_index in sorted(np.unique(folds)):
        in_fold = np.asarray(folds) == fold_index
        metrics = evaluate(np.asarray(oof_probabilities)[in_fold], np.asarray(true_labels)[in_fold])
        rows.append({"fold": fold_index, **metrics})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Validation croisée générique (pour tout modèle au format sklearn)
# ----------------------------------------------------------------------------

def _probabilities_in_class_order(fitted_model, X):
    """predict_proba remis dans l'ordre de CLASSES (une classe absente -> 0)."""
    raw_probabilities = fitted_model.predict_proba(X)
    ordered_probabilities = np.zeros((len(X), len(CLASSES)))
    for k, class_name in enumerate(fitted_model.classes_):
        ordered_probabilities[:, CLASSES.index(class_name)] = raw_probabilities[:, k]
    return ordered_probabilities


def cross_validate_probabilities(model, X_train, y_train, folds, X_test=None, verbose=True):
    """CV sur les folds communs, puis réentraînement sur tout le train.

    Parameters
    ----------
    model   : estimateur sklearn (non entraîné) avec predict_proba
    X_train : DataFrame indexé par track_id
    y_train : array-like de labels, aligné sur X_train
    folds   : Series track_id -> fold (load_folds(X_train.index))
    X_test  : DataFrame indexé par track_id, optionnel

    Returns
    -------
    oof_probabilities  : DataFrame (track_id, P_<classe>) sur le train
    test_probabilities : DataFrame (track_id, P_<classe>) sur le test, ou None
    fold_metrics       : DataFrame des métriques par fold
    """
    y_train = np.asarray(y_train)
    fold_values = np.asarray(folds)
    oof_array = np.zeros((len(X_train), len(CLASSES)))

    for fold_index in sorted(np.unique(fold_values)):
        is_validation = fold_values == fold_index
        fold_model = clone(model)
        fold_model.fit(X_train[~is_validation], y_train[~is_validation])
        oof_array[is_validation] = _probabilities_in_class_order(fold_model, X_train[is_validation])
        if verbose:
            fold_score = evaluate(oof_array[is_validation], y_train[is_validation])
            print(f"  fold {fold_index}: accuracy={fold_score['accuracy']:.4f}  "
                  f"brier={fold_score['brier']:.4f}")

    oof_probabilities = pd.DataFrame(oof_array, index=X_train.index, columns=PROBABILITY_COLUMNS)
    fold_metrics = evaluate_per_fold(oof_array, y_train, fold_values)
    if verbose:
        print(f"  CV: accuracy={fold_metrics.accuracy.mean():.4f} ± {fold_metrics.accuracy.std():.4f}  "
              f"brier={fold_metrics.brier.mean():.4f} ± {fold_metrics.brier.std():.4f}")

    test_probabilities = None
    if X_test is not None:
        final_model = clone(model).fit(X_train, y_train)
        test_probabilities = pd.DataFrame(_probabilities_in_class_order(final_model, X_test),
                                          index=X_test.index, columns=PROBABILITY_COLUMNS)
    return oof_probabilities, test_probabilities, fold_metrics


# ----------------------------------------------------------------------------
# Contrat d'échange entre les parties
# ----------------------------------------------------------------------------

def check_probabilities(probabilities, expected_n_tracks, name="probabilités"):
    """Vérifie le format d'un DataFrame de probabilités (lève une erreur sinon)."""
    if probabilities.index.name != "track_id":
        raise ValueError(f"{name}: l'index doit s'appeler 'track_id'")
    if list(probabilities.columns) != PROBABILITY_COLUMNS:
        raise ValueError(f"{name}: colonnes attendues {PROBABILITY_COLUMNS}, reçu {list(probabilities.columns)}")
    if len(probabilities) != expected_n_tracks or probabilities.index.has_duplicates:
        raise ValueError(f"{name}: {expected_n_tracks} tracks uniques attendues, reçu {len(probabilities)}")
    values = probabilities.to_numpy()
    if np.isnan(values).any():
        raise ValueError(f"{name}: contient des NaN")
    if (values < 0).any() or (values > 1).any():
        raise ValueError(f"{name}: probabilités hors de [0, 1]")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f"{name}: les probabilités ne somment pas à 1 sur chaque ligne")


def save_predictions(approach_name, oof_probabilities, test_probabilities, results_dir=RESULTS_DIR):
    """Sauve results/oof_<nom>.csv et results/test_<nom>.csv après vérification du format."""
    oof_probabilities = oof_probabilities.rename_axis("track_id")
    test_probabilities = test_probabilities.rename_axis("track_id")
    check_probabilities(oof_probabilities, N_TRAIN_TRACKS, f"oof_{approach_name}")
    check_probabilities(test_probabilities, N_TEST_TRACKS, f"test_{approach_name}")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    oof_probabilities.to_csv(results_dir / f"oof_{approach_name}.csv")
    test_probabilities.to_csv(results_dir / f"test_{approach_name}.csv")
    print(f"Prédictions sauvées : results/oof_{approach_name}.csv, results/test_{approach_name}.csv")


def load_predictions(approach_name, results_dir=RESULTS_DIR):
    """Charge (oof, test) d'une approche, triés par track_id."""
    results_dir = Path(results_dir)
    oof_probabilities = pd.read_csv(results_dir / f"oof_{approach_name}.csv", index_col="track_id").sort_index()
    test_probabilities = pd.read_csv(results_dir / f"test_{approach_name}.csv", index_col="track_id").sort_index()
    return oof_probabilities, test_probabilities


def log_experiment(approach_name, description, fold_metrics, path=RESULTS_DIR / "experiments.csv"):
    """Ajoute une ligne au journal des essais (pour le tableau du rapport)."""
    row = pd.DataFrame([{
        "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "approach": approach_name,
        "description": description,
        "cv_accuracy_mean": round(fold_metrics.accuracy.mean(), 4),
        "cv_accuracy_std": round(fold_metrics.accuracy.std(), 4),
        "cv_brier_mean": round(fold_metrics.brier.mean(), 4),
        "cv_brier_std": round(fold_metrics.brier.std(), 4),
    }])
    path = Path(path)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


# ----------------------------------------------------------------------------
# Soumission
# ----------------------------------------------------------------------------

def write_submission(test_probabilities, estimated_accuracy, filename):
    """Écrit un fichier de soumission valide dans submissions/.

    Parameters
    ----------
    test_probabilities : DataFrame (track_id, P_<classe>) sur les 8811 tracks du test
    estimated_accuracy : float dans [0, 1], estimation de la précision sur le test
    filename           : nom du fichier, ex. "2026-12-03_features_lgbm.csv"
    """
    test_probabilities = test_probabilities.rename_axis("track_id")
    check_probabilities(test_probabilities, N_TEST_TRACKS, "soumission")
    if not 0.0 <= estimated_accuracy <= 1.0:
        raise ValueError("estimated_accuracy doit être dans [0, 1]")

    predicted_labels = np.array(CLASSES)[test_probabilities.to_numpy().argmax(axis=1)]
    submission = pd.DataFrame({"Id": test_probabilities.index, "Predicted": predicted_labels})
    for column in PROBABILITY_COLUMNS:
        submission[column] = test_probabilities[column].to_numpy()

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBMISSIONS_DIR / filename
    with open(path, "w") as submission_file:
        submission_file.write(",".join(submission.columns) + "\n")
        submission_file.write(f"Estimated,{estimated_accuracy:.4f}" + ",0" * len(CLASSES) + "\n")
        submission.to_csv(submission_file, index=False, header=False)
    print(f"Soumission écrite : {path} ({len(submission)} tracks, précision estimée {estimated_accuracy:.4f})")
    return path


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    if FOLDS_PATH.exists():
        print(f"{FOLDS_PATH} existe déjà : on ne le régénère pas (supprimer le fichier pour forcer).")
        raise SystemExit(0)

    _, _, train_labels, _, _ = load_data()
    folds = make_folds(train_labels)
    summary = pd.crosstab(folds, train_labels["label"])
    summary["n_tracks"] = summary.sum(axis=1)
    summary["n_vessels"] = train_labels.groupby(folds)["vessel_id"].nunique()
    print(f"Folds sauvés dans {FOLDS_PATH}\n")
    print(summary)

    vessels_per_fold = folds.groupby(train_labels["vessel_id"]).nunique()
    assert (vessels_per_fold == 1).all(), "un navire apparaît dans plusieurs folds"
    print("\nOK : chaque navire est dans un seul fold.")
