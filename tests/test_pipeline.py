import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    PIXEL_COLUMNS,
    choose_k,
    elbow_search,
    evaluate_clusters,
    find_elbow,
    load_data,
    make_run_dir,
    predict_new_samples,
    preprocess,
    silhouette_search,
    train_final_model,
    validate_data,
    write_report,
)


# ---------------------------------------------------------------- helpers
def test_run_dir_name_is_filesystem_safe(tmp_path):
    run_dir = make_run_dir("manual__2026-11-26T10:00:00+00:00", workdir=tmp_path)
    assert run_dir.exists()
    assert ":" not in run_dir.name and "+" not in run_dir.name


def test_find_elbow_on_a_clear_bend():
    # Steep drop until k=4, then almost flat.
    k = [1, 2, 3, 4, 5, 6, 7, 8]
    inertia = [100, 60, 30, 10, 9, 8, 7, 6]
    assert find_elbow(k, inertia) == 4


def test_find_elbow_needs_three_points():
    with pytest.raises(ValueError):
        find_elbow([2, 3], [10, 5])


# ------------------------------------------------------------ load + validate
def test_load_data_saves_a_copy(loaded):
    assert Path(loaded["raw_path"]).exists()
    assert loaded["n_rows"] == 1747
    assert loaded["duplicates_dropped"] == 0


def test_validation_passes_on_real_data(loaded):
    result = validate_data(loaded)
    assert len(result["class_counts"]) == 10


def _write_bad_copy(loaded, change):
    df = pd.read_csv(loaded["raw_path"])
    df = change(df)
    bad_path = Path(loaded["run_dir"]) / "bad.csv"
    df.to_csv(bad_path, index=False)
    return {**loaded, "raw_path": str(bad_path)}


def test_validation_rejects_out_of_range_pixels(loaded):
    def change(df):
        df.loc[0, "pixel_10"] = 99
        return df
    with pytest.raises(ValueError, match="pixel values"):
        validate_data(_write_bad_copy(loaded, change))


def test_validation_rejects_missing_values(loaded):
    def change(df):
        df["pixel_5"] = df["pixel_5"].astype(float)
        df.loc[3, "pixel_5"] = np.nan
        return df
    with pytest.raises(ValueError, match="missing values"):
        validate_data(_write_bad_copy(loaded, change))


def test_validation_rejects_missing_label_column(loaded):
    with pytest.raises(ValueError, match="missing columns"):
        validate_data(_write_bad_copy(loaded, lambda df: df.drop(columns=["digit"])))


def test_validation_rejects_too_few_rows(loaded):
    with pytest.raises(ValueError, match="rows"):
        validate_data(_write_bad_copy(loaded, lambda df: df.head(20)))


# ---------------------------------------------------------------- preprocess
def test_preprocess_reduces_dimensions(prepared):
    X = np.load(prepared["features_path"])
    assert X.shape[0] == 1747
    assert 0 < prepared["n_components"] < len(PIXEL_COLUMNS)
    assert X.shape[1] == prepared["n_components"]


def test_keeping_more_variance_keeps_more_components(loaded):
    info = validate_data(loaded)
    assert preprocess(info, 0.95)["n_components"] > preprocess(info, 0.70)["n_components"]


# ----------------------------------------------------------- k search + choice
def test_searches_cover_the_requested_k_range(prepared):
    elbow = elbow_search(prepared, k_min=2, k_max=6)
    sil = silhouette_search(prepared, k_min=2, k_max=6)
    assert elbow["k_values"] == [2, 3, 4, 5, 6]
    assert 2 <= elbow["elbow_k"] <= 6
    assert sil["silhouette_k"] in sil["k_values"]
    assert all(-1 <= s <= 1 for s in sil["silhouette_scores"])


@pytest.mark.parametrize("k_min,k_max", [(1, 5), (5, 5), (6, 3)])
def test_invalid_k_range_is_rejected(prepared, k_min, k_max):
    with pytest.raises(ValueError):
        elbow_search(prepared, k_min=k_min, k_max=k_max)


ELBOW = {"elbow_k": 7}
SILHOUETTE = {"silhouette_k": 13}


def test_choose_k_by_method():
    assert choose_k(ELBOW, SILHOUETTE, method="silhouette")["k"] == 13
    assert choose_k(ELBOW, SILHOUETTE, method="elbow")["k"] == 7


def test_choose_k_override_wins():
    result = choose_k(ELBOW, SILHOUETTE, method="elbow", k_override=10)
    assert result["k"] == 10 and result["reason"] == "manual override"


def test_choose_k_zero_override_means_automatic():
    assert choose_k(ELBOW, SILHOUETTE, k_override=0)["k"] == 13


def test_choose_k_rejects_unknown_method():
    with pytest.raises(ValueError):
        choose_k(ELBOW, SILHOUETTE, method="random")


# ------------------------------------------------------------- full pipeline
def test_full_pipeline_writes_report(loaded, prepared):
    elbow = elbow_search(prepared, k_min=2, k_max=12)
    sil = silhouette_search(prepared, k_min=2, k_max=12)
    k_choice = choose_k(elbow, sil, k_override=10)

    model = train_final_model(prepared, k_choice)
    assert model["k"] == 10  # the saved model is the chosen one, not the last one fitted

    evaluation = evaluate_clusters(prepared, model)
    metrics = evaluation["metrics"]
    assert 0 < metrics["overall_purity"] <= 1
    assert -1 <= metrics["adjusted_rand_index"] <= 1
    assert set(evaluation["cluster_to_digit"]) <= {str(c) for c in range(10)}

    prediction = predict_new_samples(model, evaluation)
    preds = pd.read_csv(prediction["predictions_path"])
    assert len(preds) == 50
    assert preds["predicted_digit"].between(0, 9).all()
    # Clustering never sees labels, but should still beat guessing (10%) by a wide margin.
    assert prediction["accuracy"] > 0.4

    report_path = write_report(loaded, prepared, elbow, sil, k_choice, evaluation, prediction)
    report = json.loads(Path(report_path).read_text())
    assert report["chosen_k"] == 10
    assert report["new_samples"]["n_samples"] == 50
