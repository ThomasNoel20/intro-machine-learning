"""Parameter sweeps: averages over [-1, 1]^2 of the noise, squared bias, variance and expected error."""
import json
from pathlib import Path

from bias_variance import estimate_bias_variance, mean_over_input_space
from models import get_factory

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_sweep(cache_name, method, configurations, X_test, n_samples):
    RESULTS_DIR.mkdir(exist_ok=True)
    cache_path = RESULTS_DIR / (cache_name + ".json")

    # If the results were already computed, reload them.
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    rows = []
    for complexity, n_train, beta in configurations:
        make_model = get_factory(method, complexity)
        result = estimate_bias_variance(make_model, X_test, n_samples=n_samples, n_train=n_train, beta=beta)
        means = mean_over_input_space(result)

        row = {"method": method, "complexity": complexity, "n_train": n_train, "beta": beta}
        row.update(means)
        rows.append(row)

        print(f"  {method} c={complexity} N={n_train} beta={beta}"
              f" -> erreur={row['expected_error']:.4f}"
              f" biais2={row['squared_bias']:.4f}"
              f" var={row['variance']:.4f}", flush=True)

    cache_path.write_text(json.dumps(rows, indent=1))
    return rows
