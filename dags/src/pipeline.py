"""Task functions for the handwritten-digit clustering DAG.

Each function does one pipeline step. Instead of pushing pickled DataFrames
through XCom (as the course lab does), every step writes its artifacts into a
per-run folder and returns a small JSON-safe dict (paths, counts, scores).
That keeps XCom light and lets you open every intermediate file after a run.

None of these functions import Airflow, so they can be unit-tested on their own.
"""
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# dags/src/pipeline.py -> repo root locally, /opt/airflow inside the container
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_WORKDIR = PROJECT_ROOT / "working_data"

N_PIXELS = 64          # 8x8 images
PIXEL_MAX = 16         # pixel intensities in this dataset are 0..16
LABEL_COLUMN = "digit"
PIXEL_COLUMNS = [f"pixel_{i}" for i in range(N_PIXELS)]
RANDOM_STATE = 42


# ---------------------------------------------------------------- helpers
def make_run_dir(run_id, workdir=DEFAULT_WORKDIR):
    """Create working_data/runs/<run_id>/ with characters that are safe in folder names."""
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(run_id))
    run_dir = Path(workdir) / "runs" / safe_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _check_k_range(k_min, k_max):
    k_min, k_max = int(k_min), int(k_max)
    if k_min < 2:
        raise ValueError("k_min must be at least 2 (silhouette is undefined for k=1)")
    if k_max <= k_min:
        raise ValueError("k_max must be greater than k_min")
    return k_min, k_max


def find_elbow(k_values, inertias):
    """Return the k at the 'elbow' of the inertia curve.

    Draws a straight line from the first to the last point and picks the point
    furthest below it (the kneedle idea, written out instead of using `kneed`).
    Both axes are normalised to 0..1 first so the units don't skew the result.
    """
    k = np.asarray(k_values, dtype=float)
    y = np.asarray(inertias, dtype=float)
    if len(k) < 3:
        raise ValueError("need at least 3 points to find an elbow")

    k_norm = (k - k.min()) / (k.max() - k.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    line = 1 - k_norm                      # straight line from (0, 1) to (1, 0)
    distance = line - y_norm               # how far each point sits below the line
    return int(k[int(np.argmax(distance))])


# ------------------------------------------------------------ task steps
def load_data(run_id, data_file="digits_train.csv", workdir=DEFAULT_WORKDIR):
    """Read the training CSV, drop exact duplicate rows and save a copy for this run."""
    run_dir = make_run_dir(run_id, workdir)
    df = pd.read_csv(DATA_DIR / data_file)
    n_before = len(df)
    df = df.drop_duplicates()

    raw_path = run_dir / "raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"Loaded {n_before} rows, {n_before - len(df)} duplicates dropped")
    return {
        "run_dir": str(run_dir),
        "raw_path": str(raw_path),
        "n_rows": len(df),
        "duplicates_dropped": n_before - len(df),
    }


def validate_data(load_info, min_rows=100):
    """Fail the task (and stop the DAG) if the data doesn't look like the digits dataset."""
    df = pd.read_csv(load_info["raw_path"])
    problems = []

    missing = [c for c in PIXEL_COLUMNS + [LABEL_COLUMN] if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    else:
        if df[PIXEL_COLUMNS + [LABEL_COLUMN]].isna().any().any():
            problems.append("data contains missing values")
        pixels = df[PIXEL_COLUMNS]
        if (pixels < 0).any().any() or (pixels > PIXEL_MAX).any().any():
            problems.append(f"pixel values must be between 0 and {PIXEL_MAX}")
        if not df[LABEL_COLUMN].isin(range(10)).all():
            problems.append("digit labels must be 0-9")
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows, need at least {min_rows}")

    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))

    class_counts = df[LABEL_COLUMN].value_counts().sort_index()
    print("Validation passed. Images per digit:", class_counts.to_dict())
    return {**load_info, "class_counts": {str(k): int(v) for k, v in class_counts.items()}}


def preprocess(data_info, variance_to_keep=0.90):
    """Standardise the pixels and reduce them with PCA, keeping a share of the variance.

    The fitted scaler + PCA are saved so the final model can apply the exact
    same transformation to new images.
    """
    run_dir = Path(data_info["run_dir"])
    df = pd.read_csv(data_info["raw_path"])
    X = df[PIXEL_COLUMNS].to_numpy(dtype=float)
    y = df[LABEL_COLUMN].to_numpy()

    preprocessor = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=float(variance_to_keep), random_state=RANDOM_STATE)),
    ])
    X_reduced = preprocessor.fit_transform(X)

    np.save(run_dir / "features.npy", X_reduced)
    np.save(run_dir / "labels.npy", y)
    _save_pickle(preprocessor, run_dir / "preprocessor.pkl")

    n_components = int(preprocessor.named_steps["pca"].n_components_)
    print(f"PCA kept {n_components} of {N_PIXELS} dimensions ({variance_to_keep:.0%} variance)")
    return {
        "run_dir": str(run_dir),
        "features_path": str(run_dir / "features.npy"),
        "labels_path": str(run_dir / "labels.npy"),
        "preprocessor_path": str(run_dir / "preprocessor.pkl"),
        "n_components": n_components,
    }


def elbow_search(prep_info, k_min=2, k_max=15):
    """Fit K-Means for each k and locate the elbow of the inertia curve."""
    k_min, k_max = _check_k_range(k_min, k_max)
    X = np.load(prep_info["features_path"])
    k_values = list(range(k_min, k_max + 1))
    inertias = [
        float(KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X).inertia_)
        for k in k_values
    ]
    elbow_k = find_elbow(k_values, inertias)
    print(f"Elbow method suggests k={elbow_k}")
    return {"k_values": k_values, "inertias": inertias, "elbow_k": elbow_k}


def silhouette_search(prep_info, k_min=2, k_max=15):
    """Fit K-Means for each k and pick the k with the highest silhouette score."""
    k_min, k_max = _check_k_range(k_min, k_max)
    X = np.load(prep_info["features_path"])
    k_values = list(range(k_min, k_max + 1))
    scores = []
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
        scores.append(float(silhouette_score(X, labels, random_state=RANDOM_STATE)))
    best_k = k_values[int(np.argmax(scores))]
    print(f"Silhouette score is highest at k={best_k} ({max(scores):.3f})")
    return {"k_values": k_values, "silhouette_scores": scores, "silhouette_k": best_k}


def choose_k(elbow_result, silhouette_result, method="silhouette", k_override=None):
    """Combine the two searches into one k.

    method: "silhouette" or "elbow" picks that search's answer.
    k_override: if set (> 0), use it directly, e.g. k=10 to match the ten digits.
    """
    elbow_k = int(elbow_result["elbow_k"])
    silhouette_k = int(silhouette_result["silhouette_k"])

    if k_override not in (None, "", 0, "0"):
        chosen, reason = int(k_override), "manual override"
    elif method == "elbow":
        chosen, reason = elbow_k, "elbow method"
    elif method == "silhouette":
        chosen, reason = silhouette_k, "highest silhouette score"
    else:
        raise ValueError("method must be 'silhouette' or 'elbow'")

    if chosen < 2:
        raise ValueError("k must be at least 2")
    if elbow_k != silhouette_k:
        print(f"Note: elbow (k={elbow_k}) and silhouette (k={silhouette_k}) disagree")
    print(f"Chosen k={chosen} ({reason})")
    return {"k": chosen, "reason": reason, "elbow_k": elbow_k, "silhouette_k": silhouette_k}


def train_final_model(prep_info, k_choice):
    """Train the final K-Means with the chosen k and save it with its preprocessor.

    (The course lab saves whichever model was fitted last in its loop, k=49.
    Here the saved model is the one actually chosen.)
    """
    run_dir = Path(prep_info["run_dir"])
    X = np.load(prep_info["features_path"])
    k = int(k_choice["k"])

    kmeans = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    bundle = {
        "preprocessor": _load_pickle(prep_info["preprocessor_path"]),
        "kmeans": kmeans,
        "k": k,
    }
    model_path = run_dir / "digit_kmeans.pkl"
    _save_pickle(bundle, model_path)
    print(f"Saved final model (k={k}) to {model_path}")
    return {"model_path": str(model_path), "k": k}


def evaluate_clusters(prep_info, model_info):
    """Compare clusters with the true digits and label each cluster by its majority digit.

    Labels are never used for training, only here to judge how well the
    unsupervised clusters line up with real digits.
    """
    run_dir = Path(prep_info["run_dir"])
    X = np.load(prep_info["features_path"])
    y = np.load(prep_info["labels_path"])
    kmeans = _load_pickle(model_info["model_path"])["kmeans"]
    clusters = kmeans.predict(X)

    cluster_to_digit, cluster_sizes, cluster_purity = {}, {}, {}
    for c in range(int(model_info["k"])):
        members = y[clusters == c]
        if len(members) == 0:
            continue
        digits, counts = np.unique(members, return_counts=True)
        cluster_to_digit[str(c)] = int(digits[np.argmax(counts)])
        cluster_sizes[str(c)] = int(len(members))
        cluster_purity[str(c)] = round(float(counts.max() / len(members)), 4)

    mapped = np.array([cluster_to_digit[str(c)] for c in clusters])
    metrics = {
        "adjusted_rand_index": round(float(adjusted_rand_score(y, clusters)), 4),
        "normalized_mutual_info": round(float(normalized_mutual_info_score(y, clusters)), 4),
        "silhouette": round(float(silhouette_score(X, clusters, random_state=RANDOM_STATE)), 4),
        "overall_purity": round(float((mapped == y).mean()), 4),
        "digits_never_a_majority": sorted(set(range(10)) - set(cluster_to_digit.values())),
    }
    with open(run_dir / "cluster_map.json", "w") as f:
        json.dump(cluster_to_digit, f, indent=2)
    print("Cluster evaluation:", metrics)
    return {
        "metrics": metrics,
        "cluster_to_digit": cluster_to_digit,
        "cluster_sizes": cluster_sizes,
        "cluster_purity": cluster_purity,
    }


def predict_new_samples(model_info, evaluation, new_samples_file="new_samples.csv",
                        run_dir=None):
    """Assign the held-out images to clusters and read off a predicted digit for each."""
    bundle = _load_pickle(model_info["model_path"])
    run_dir = Path(run_dir) if run_dir else Path(model_info["model_path"]).parent
    df = pd.read_csv(DATA_DIR / new_samples_file)

    X_new = bundle["preprocessor"].transform(df[PIXEL_COLUMNS].to_numpy(dtype=float))
    clusters = bundle["kmeans"].predict(X_new)
    mapping = evaluation["cluster_to_digit"]

    out = pd.DataFrame({
        "cluster": clusters,
        "predicted_digit": [mapping.get(str(c), -1) for c in clusters],
    })
    if LABEL_COLUMN in df.columns:
        out["true_digit"] = df[LABEL_COLUMN].to_numpy()
    predictions_path = run_dir / "new_sample_predictions.csv"
    out.to_csv(predictions_path, index=False)

    result = {"predictions_path": str(predictions_path), "n_samples": len(out)}
    if "true_digit" in out:
        result["accuracy"] = round(float((out["predicted_digit"] == out["true_digit"]).mean()), 4)
        print(f"Predicted {len(out)} new images, {result['accuracy']:.0%} match the true digit")
    return result


def write_report(data_info, prep_info, elbow_result, silhouette_result, k_choice,
                 evaluation, prediction):
    """Collect the results of every step into report.json for this run."""
    report = {
        "rows_used": data_info["n_rows"],
        "duplicates_dropped": data_info["duplicates_dropped"],
        "pca_components": prep_info["n_components"],
        "k_search": {
            "k_values": elbow_result["k_values"],
            "inertias": [round(v, 2) for v in elbow_result["inertias"]],
            "silhouette_scores": [round(v, 4) for v in silhouette_result["silhouette_scores"]],
            "elbow_k": k_choice["elbow_k"],
            "silhouette_k": k_choice["silhouette_k"],
        },
        "chosen_k": k_choice["k"],
        "chosen_because": k_choice["reason"],
        "training_metrics": evaluation["metrics"],
        "cluster_to_digit": evaluation["cluster_to_digit"],
        "cluster_purity": evaluation["cluster_purity"],
        "new_samples": prediction,
    }
    report_path = Path(prep_info["run_dir"]) / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return str(report_path)
