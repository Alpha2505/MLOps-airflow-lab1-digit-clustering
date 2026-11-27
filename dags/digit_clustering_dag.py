"""Airflow DAG: cluster 8x8 handwritten-digit images with K-Means.

load -> validate -> preprocess -> (elbow search || silhouette search)
     -> choose k -> train -> evaluate -> predict new images -> report

The two k searches run in parallel. Every run writes its files to
working_data/runs/<run_id>/.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

try:  # Airflow 3 location
    from airflow.sdk import Param
except ImportError:  # older Airflow
    from airflow.models.param import Param

from src.pipeline import (
    choose_k,
    elbow_search,
    evaluate_clusters,
    load_data,
    predict_new_samples,
    preprocess,
    silhouette_search,
    train_final_model,
    validate_data,
    write_report,
)

default_args = {
    "owner": "Geethanjali Ravichandra",
    "retries": 1,
    "retry_delay": timedelta(seconds=30),
}

with DAG(
    dag_id="digit_clustering_pipeline",
    description="K-Means clustering of handwritten digits with elbow + silhouette k selection",
    default_args=default_args,
    start_date=datetime(2026, 11, 1),
    schedule=None,              # trigger manually from the UI
    catchup=False,
    dagrun_timeout=timedelta(minutes=20),
    tags=["mlops", "lab1", "clustering"],
    # Lets templated params like "{{ params.k_min }}" arrive as ints, not strings.
    render_template_as_native_obj=True,
    params={
        "k_min": Param(2, type="integer", minimum=2, description="Smallest k to try"),
        "k_max": Param(15, type="integer", minimum=3, maximum=30, description="Largest k to try"),
        "variance_to_keep": Param(0.90, type="number", exclusiveMinimum=0, maximum=0.99,
                                  description="Share of variance PCA keeps"),
        "selection_method": Param("silhouette", enum=["silhouette", "elbow"],
                                  description="Which search decides k"),
        "k_override": Param(0, type="integer", minimum=0,
                            description="Set above 0 to force a k (e.g. 10); 0 = automatic"),
    },
    doc_md=__doc__,
) as dag:

    load_task = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
        op_kwargs={"run_id": "{{ run_id }}"},
    )

    validate_task = PythonOperator(
        task_id="validate_data",
        python_callable=validate_data,
        op_kwargs={"load_info": load_task.output},
    )

    preprocess_task = PythonOperator(
        task_id="preprocess",
        python_callable=preprocess,
        op_kwargs={
            "data_info": validate_task.output,
            "variance_to_keep": "{{ params.variance_to_keep }}",
        },
    )

    elbow_task = PythonOperator(
        task_id="elbow_search",
        python_callable=elbow_search,
        op_kwargs={
            "prep_info": preprocess_task.output,
            "k_min": "{{ params.k_min }}",
            "k_max": "{{ params.k_max }}",
        },
    )

    silhouette_task = PythonOperator(
        task_id="silhouette_search",
        python_callable=silhouette_search,
        op_kwargs={
            "prep_info": preprocess_task.output,
            "k_min": "{{ params.k_min }}",
            "k_max": "{{ params.k_max }}",
        },
    )

    choose_k_task = PythonOperator(
        task_id="choose_k",
        python_callable=choose_k,
        op_kwargs={
            "elbow_result": elbow_task.output,
            "silhouette_result": silhouette_task.output,
            "method": "{{ params.selection_method }}",
            "k_override": "{{ params.k_override }}",
        },
    )

    train_task = PythonOperator(
        task_id="train_final_model",
        python_callable=train_final_model,
        op_kwargs={"prep_info": preprocess_task.output, "k_choice": choose_k_task.output},
    )

    evaluate_task = PythonOperator(
        task_id="evaluate_clusters",
        python_callable=evaluate_clusters,
        op_kwargs={"prep_info": preprocess_task.output, "model_info": train_task.output},
    )

    predict_task = PythonOperator(
        task_id="predict_new_samples",
        python_callable=predict_new_samples,
        op_kwargs={"model_info": train_task.output, "evaluation": evaluate_task.output},
    )

    report_task = PythonOperator(
        task_id="write_report",
        python_callable=write_report,
        op_kwargs={
            "data_info": load_task.output,
            "prep_info": preprocess_task.output,
            "elbow_result": elbow_task.output,
            "silhouette_result": silhouette_task.output,
            "k_choice": choose_k_task.output,
            "evaluation": evaluate_task.output,
            "prediction": predict_task.output,
        },
    )

    # Passing .output already creates these links; written out here so the shape is clear.
    load_task >> validate_task >> preprocess_task >> [elbow_task, silhouette_task]
    [elbow_task, silhouette_task] >> choose_k_task >> train_task >> evaluate_task
    evaluate_task >> predict_task >> report_task


if __name__ == "__main__":
    dag.test()
