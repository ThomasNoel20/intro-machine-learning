# Clean results/experiments.csv: keep only the latest run of each approach.
# The original file is kept as results/experiments_raw.csv.
# Run from projet3/: python -m src.clean_experiments
import shutil

import pandas as pd

from src.common import RESULTS_DIR

EXPERIMENTS_PATH = RESULTS_DIR / "experiments.csv"
BACKUP_PATH = RESULTS_DIR / "experiments_raw.csv"
# "current" only repeats the setting already in LGBM_PARAMS
DROPPED_APPROACHES = ["features_lgbm_current"]


def main():
    shutil.copy(EXPERIMENTS_PATH, BACKUP_PATH)
    experiments = pd.read_csv(EXPERIMENTS_PATH)
    n_rows_before = len(experiments)

    experiments = experiments.drop_duplicates("approach", keep="last")
    experiments = experiments[~experiments["approach"].isin(DROPPED_APPROACHES)]
    experiments = experiments.sort_values("date")

    experiments.to_csv(EXPERIMENTS_PATH, index=False)
    print(f"{n_rows_before} rows -> {len(experiments)} rows (backup: {BACKUP_PATH})\n")
    print(experiments.drop(columns="description").to_string(index=False))


if __name__ == "__main__":
    main()
