# MLOps Airflow Lab 1 - Handwritten Digit Clustering Pipeline

This lab is based on the course's Airflow Lab 1, which runs a K-Means clustering workflow as an Airflow DAG in Docker. Instead of clustering credit card customers, I clustered 8x8 images of handwritten digits (0-9) without using their labels. The DAG chooses the number of clusters with two methods that run in parallel, then checks how well the clusters match the real digits.

## Modifications from Original Lab

- **Dataset:** scikit-learn's handwritten digits (1,797 images, 64 pixel features) instead of the credit card customer CSV. 50 images are held back in `new_samples.csv` as unseen data for the last step.
- **Preprocessing:** standard scaling followed by PCA that keeps 90% of the variance (31 of 64 dimensions), instead of MinMax scaling three columns.
- **Data validation task:** a new step that fails the DAG if columns are missing, values are missing, pixels fall outside 0-16, labels aren't 0-9, or there are too few rows.
- **Choosing k:** the elbow search and a new silhouette search run as **parallel tasks**, then a `choose_k` task combines them. The elbow is found with my own function (furthest point below the line joining the curve's ends) instead of the `kneed` library.
- **Bug fix:** the course lab saves the last model fitted in its loop (k=49). My DAG trains and saves a final model with the chosen k.
- **Evaluation:** new tasks that compare clusters with the true digits (adjusted Rand index, normalized mutual information, purity), label each cluster by its majority digit, and use that to predict the held-out images.
- **Run parameters:** k range, PCA variance, selection method and a manual k override can be changed when triggering the DAG, without editing code.
- **XCom:** tasks pass small JSON dicts (file paths and scores) instead of base64-encoded pickled DataFrames. Each run's files go into `working_data/runs/<run_id>/`.
- **DAG file name:** `digit_clustering_dag.py` instead of `airflow.py`, since a file called `airflow.py` can shadow the `airflow` package.
- **Tests:** a pytest suite for the task functions, plus DAG structure tests that run when Airflow is installed.

## Project structure

```
├── assets/                       screenshots
├── dags/
│   ├── digit_clustering_dag.py   the DAG
│   ├── src/pipeline.py           task functions (no Airflow imports, so they're testable)
│   └── data/                     digits_train.csv, new_samples.csv
├── scripts/make_dataset.py       regenerates the CSVs from scikit-learn
├── tests/                        pytest tests
├── working_data/                 run outputs (runs/ is git-ignored)
├── docker-compose.yaml           Airflow's official compose file with the lab's changes
├── setup.sh                      downloads docker-compose.yaml and prepares .env
├── requirements.txt              for running tests locally
└── README.md
```

## Setup

Docker Desktop must be running, with at least 4 GB of memory (8 GB is better).

```bash
bash setup.sh                    # downloads docker-compose.yaml and applies the lab's changes
docker compose up airflow-init   # first time only
```

`setup.sh` turns off Airflow's example DAGs, mounts `working_data/` into the containers, and writes a `.env` that installs scikit-learn in the containers. If it prints a warning, make that change in `docker-compose.yaml` by hand.

## Run the pipeline

```bash
docker compose up
```

Then open http://localhost:8080 (login `airflow` / `airflow`), open `digit_clustering_pipeline`, turn on its toggle, and click **Trigger**. The trigger form shows the run parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `k_min`, `k_max` | 2, 15 | Range of k to search |
| `variance_to_keep` | 0.90 | Share of variance PCA keeps |
| `selection_method` | `silhouette` | Which search decides k (`silhouette` or `elbow`) |
| `k_override` | 0 | Set above 0 to force a k, e.g. 10 for ten digits |

Stop with `docker compose down`.

## Pipeline tasks

```
load_data -> validate_data -> preprocess -> elbow_search ------> choose_k -> train_final_model
                                         \-> silhouette_search -/
          -> evaluate_clusters -> predict_new_samples -> write_report
```

| Task | What it does |
|---|---|
| `load_data` | Reads `digits_train.csv`, drops duplicate rows, saves a copy for the run |
| `validate_data` | Checks columns, missing values, pixel range, labels and row count |
| `preprocess` | Standard scaling + PCA, saves the features and the fitted preprocessor |
| `elbow_search` | K-Means inertia for each k, finds the elbow |
| `silhouette_search` | Silhouette score for each k, finds the best one |
| `choose_k` | Picks k from the chosen method, or uses the manual override |
| `train_final_model` | Trains K-Means with that k, saves it with the preprocessor |
| `evaluate_clusters` | Compares clusters with true digits, maps each cluster to a digit |
| `predict_new_samples` | Predicts the 50 held-out images and measures accuracy |
| `write_report` | Writes `report.json` with the results of every step |

Each run writes these files to `working_data/runs/<run_id>/`:

```
cluster_map.json   digit_kmeans.pkl   features.npy   labels.npy
new_sample_predictions.csv   preprocessor.pkl   raw.csv   report.json
```

## Screenshots

**Graph view after a successful run** (`preprocess` branches into the two k searches, which join at `choose_k`)

![Graph view](assets/graph_view.png)

**Grid view and task instances** (all 10 tasks succeeded on the first try; the run took 17.9 s)

![Grid view](assets/grid_view.png)

<!-- Add these once the screenshots are in assets/:

**Trigger form with run parameters**

![Trigger parameters](assets/trigger_params.png)

**`write_report` log**

![Report log](assets/report_log.png)
-->

## Tests

```bash
python3 -m venv airflow_lab1_env
source airflow_lab1_env/bin/activate
pip install -r requirements.txt
pytest -v     # run from the repo root
```

All 20 tests pass. They cover the elbow function, each validation rule rejecting bad data, PCA keeping more components when more variance is requested, invalid k ranges, every `choose_k` option, and a full pipeline run that checks the saved model uses the chosen k and that the report is written. `tests/test_dag.py` checks the DAG's tasks and the parallel branch, and is skipped if Airflow isn't installed locally.

## Results

With the default settings, the elbow method suggests k=7 and the silhouette score is highest at k=13, so the DAG uses k=13.

| Setting | k | Purity | Adjusted Rand index | Held-out accuracy (50 images) |
|---|---|---|---|---|
| Default (silhouette) | 13 | 0.71 | 0.55 | 72% |
| `k_override = 10` | 10 | 0.62 | 0.46 | 60% |

Picking more clusters than there are digits worked better, because some digits are written in more than one common style and split into several clusters that each map back to the same digit. Even so, 8 and 9 never became the majority in any cluster: most 8s landed in a cluster dominated by 1s, and most 9s in one dominated by 3s, which is where most of the errors come from. The clustering never sees the labels, so about 70% on unseen images is reasonable compared with 10% for random guessing.
