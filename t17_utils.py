"""
t17_utils.py - small helpers shared by the Task 17 notebooks (no TensorFlow import at module level)
  * set_seeds()        reproducibility
  * load_housing()     California Housing (scaled, train/valid/test, targets shaped (N, 1));
                       falls back to a synthetic heavy-tailed regression set when it cannot be downloaded
  * save_results()/load_all_results()   scores saved to ./results_task17/*.json for the summary notebook
"""
import os
import json
import random
import datetime
import numpy as np

RESULTS_DIR = "results_task17"


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def _synthetic_housing(n=20000, seed=0):
    """Fallback ONLY: 8 features, non-linear target with heavy-tailed noise (so Huber vs MSE is meaningful)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    y = 2.0 + 0.8 * X[:, 0] + 0.5 * np.tanh(X[:, 1] * X[:, 2]) - 0.4 * X[:, 3] ** 2 / 3 + 0.3 * X[:, 4]
    noise = rng.standard_t(df=2.5, size=n) * 0.25
    return X, np.clip(y + noise, 0.15, 5.0)


def load_housing(valid_size=0.2, test_size=0.2, seed=42):
    """returns (X_train, y_train), (X_valid, y_valid), (X_test, y_test), source_string.  Features standardized with train stats."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    try:
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        X, y, source = d.data, d.target, "California Housing (real, sklearn)"
    except Exception:
        X, y = _synthetic_housing()
        source = "SYNTHETIC fallback (California Housing could not be downloaded) - do NOT report these numbers as real"
    X_full, X_test, y_full, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
    X_train, X_valid, y_train, y_valid = train_test_split(X_full, y_full, test_size=valid_size, random_state=seed)
    sc = StandardScaler().fit(X_train)
    f = lambda a: sc.transform(a).astype("float32")
    g = lambda a: np.asarray(a, dtype="float32").reshape(-1, 1)
    return (f(X_train), g(y_train)), (f(X_valid), g(y_valid)), (f(X_test), g(y_test)), source


# ----------------------------------------------------------------------------------------------------------
def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def save_results(key, title, metrics, data_source="n/a"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {"phase": key, "title": title, "data_source": data_source,
               "is_synthetic": str(data_source).upper().startswith("SYNTHETIC"),
               "saved_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "metrics": _py(metrics)}
    path = os.path.join(RESULTS_DIR, f"{key}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[saved] {path}")
    return path


def load_all_results():
    import glob
    out = {}
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        with open(p) as f:
            d = json.load(f)
        out[d["phase"]] = d
    return out
