# Projet 3 – Classification du type de navire (ELEN0062)

## Installation

```bash
pip install -r requirements.txt
```
Placer les CSV de `data.zip` dans `Data/`. Toutes les commandes se lancent depuis la racine `projet3/`.

## Socle commun : `src/common.py` (ne pas modifier sans accord du groupe)

| Fonction | Rôle |
|---|---|
| `load_data()` | Charge les 5 CSV (positions triées par track puis par temps) |
| `clean_tracks(tracks)` | Nettoyage commun : valeurs AIS « non disponible » → NaN, doublons de temps, pics de position ; ajoute `delta_time_s`, `step_distance_km`, `implied_speed_kn`, `is_after_gap` |
| `static_features(static)` | `length`, `width`, `length_width_ratio`, `hull_area`, `dimensions_missing` |
| `load_folds(index)` | Folds communs (5 folds, groupés par navire, stratifiés par classe) |
| `evaluate(probas, y)` | Précision + Brier (définitions de l'énoncé) |
| `cross_validate_probabilities(model, X, y, folds, X_test, sample_weight=None)` | CV + réentraînement complet pour tout modèle sklearn (poids optionnels par track) |
| `save_predictions(nom, oof, test)` | Sauve `results/oof_<nom>.csv` et `results/test_<nom>.csv` (format vérifié) |
| `log_experiment(nom, description, fold_metrics)` | Ajoute une ligne à `results/experiments.csv` |
| `write_submission(test, estimated_accuracy, filename)` | Écrit `submissions/<filename>` au format Gradescope |

`results/folds.csv` est généré **une seule fois** (`python -m src.common`) puis commité. Ne jamais le régénérer.

## Contrat entre les parties

Chaque approche produit dans `results/` :
- `oof_<nom>.csv` : probabilités out-of-fold sur les 20 559 tracks du train, calculées **avec `folds.csv`** ;
- `test_<nom>.csv` : probabilités sur les 8 811 tracks du test (modèle réentraîné sur tout le train).

Colonnes : `track_id,P_Cargo,P_Fishing,P_Passenger,P_Recreational,P_Service,P_Tanker`.

Un modèle hors sklearn (ex. PyTorch) fait sa propre boucle sur les folds de `load_folds()` et appelle `save_predictions()`.

Toutes les approches partent de `clean_tracks()` et `static_features()`, pour que les écarts de résultats viennent des modèles et pas du prétraitement.

## Approches

| Partie | Fichier | Nom (`<nom>`) |
|---|---|---|
| 1. Features manuelles + arbres | `src/approach_features.py` | `features_*` |
| 2. Modèle séquentiel | `src/approach_sequence.py` | `sequence_*` |
| 3. Séries rééchantillonnées + distance/noyau | `src/approach_distance.py` | `distance_*` |
| Ensemble final | `src/ensemble.py` | `ensemble` |

Exemple complet : `python -m baseline.baseline_common` (CV ≈ 0,497).

## Règles
- **1 soumission Gradescope par jour et par personne** (quota de 3 pour le groupe).
- Noter chaque essai avec `log_experiment()`, y compris ceux qui échouent : le rapport doit tous les décrire.
- Noter l'usage d'outils d'IA (déclaration obligatoire dans le rapport).
