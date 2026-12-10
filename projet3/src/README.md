# Projet 3 : classification du type de navire

Installer les dépendances avec `pip install -r requirements.txt`, puis placer les CSV de `data.zip` dans `Data/`. Toutes les commandes se lancent depuis `projet3/`.

## Fichiers

| Fichier | Contenu |
|---|---|
| `common.py` | Chargement et nettoyage des données, folds communs, évaluation, sauvegarde des prédictions et des soumissions |
| `approach_features.py` | Approche 1 : features calculées à la main + arbres (RF, ExtraTrees, LightGBM) |
| `approach_sequence.py` | Approche 2 : séquences de positions + CNN 1D (PyTorch) |
| `approach_distance.py` | Approche 3 : trajectoires rééchantillonnées + kNN, SVM, régression logistique, MLP |
| `ensemble.py` | Ensemble final des trois approches |
| `analyse_features.py`, `analyse_sequence.py` | Analyse d'erreurs des approches 1 et 2 |
| `learning_curve_lgbm.py` | Courbe d'apprentissage de LightGBM |
| `tune_lgbm.py` | Comparaison de quelques réglages de LightGBM |
| `clean_experiments.py` | Garde seulement le dernier essai de chaque approche dans `results/experiments.csv` |

## Lancer

```bash
python -m src.approach_features
python -m src.approach_sequence
python -m src.approach_distance
python -m src.ensemble
```

Chaque approche écrit ses probabilités dans `results/oof_<nom>.csv` (validation croisée sur `results/folds.csv`) et `results/test_<nom>.csv`. L'ensemble relit ces fichiers et écrit la soumission dans `submissions/`.

`results/folds.csv` est déjà commité : ne pas le régénérer.
