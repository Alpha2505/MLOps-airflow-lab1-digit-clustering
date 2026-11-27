"""Checks the DAG's structure. Skipped automatically if Airflow isn't installed."""
from pathlib import Path

import pytest

pytest.importorskip("airflow")

DAGS_DIR = Path(__file__).resolve().parent.parent / "dags"


@pytest.fixture(scope="module")
def dag():
    from airflow.models import DagBag

    bag = DagBag(dag_folder=str(DAGS_DIR), include_examples=False)
    assert bag.import_errors == {}
    return bag.get_dag("digit_clustering_pipeline")


def test_dag_has_all_tasks(dag):
    assert set(dag.task_ids) == {
        "load_data", "validate_data", "preprocess", "elbow_search",
        "silhouette_search", "choose_k", "train_final_model",
        "evaluate_clusters", "predict_new_samples", "write_report",
    }


def test_k_searches_run_in_parallel(dag):
    downstream = dag.get_task("preprocess").downstream_task_ids
    assert {"elbow_search", "silhouette_search"} <= downstream
    assert dag.get_task("choose_k").upstream_task_ids == {"elbow_search", "silhouette_search"}


def test_dag_is_manual_only(dag):
    assert dag.catchup is False
    assert dag.params["k_min"] == 2
