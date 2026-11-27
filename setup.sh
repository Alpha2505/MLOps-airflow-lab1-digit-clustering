#!/bin/bash
# One-time setup: downloads Airflow's official docker-compose.yaml and applies
# the two changes this lab needs. Run from the repo root: bash setup.sh
set -e

if [ ! -f docker-compose.yaml ]; then
  curl -LfO 'https://airflow.apache.org/docs/apache-airflow/stable/docker-compose.yaml'
fi

# 1. Don't load Airflow's ~80 example DAGs.
sed -i.bak "s/AIRFLOW__CORE__LOAD_EXAMPLES: 'true'/AIRFLOW__CORE__LOAD_EXAMPLES: 'false'/" docker-compose.yaml

# 2. Mount working_data/ so each run's outputs show up on your machine.
if ! grep -q "/working_data:/opt/airflow/working_data" docker-compose.yaml; then
  # awk instead of sed so this works the same on macOS and Linux
  awk '{ print } /\/plugins:\/opt\/airflow\/plugins/ { sub(/-.*/, ""); print $0 "- ${AIRFLOW_PROJ_DIR:-.}/working_data:/opt/airflow/working_data" }' \
    docker-compose.yaml > docker-compose.tmp && mv docker-compose.tmp docker-compose.yaml
fi
rm -f docker-compose.yaml.bak

mkdir -p ./logs ./plugins ./config ./working_data

# AIRFLOW_UID stops permission problems on mounted folders.
# _PIP_ADDITIONAL_REQUIREMENTS installs scikit-learn into the containers (fine for a lab, not for production).
cat > .env <<ENV
AIRFLOW_UID=$(id -u)
_PIP_ADDITIONAL_REQUIREMENTS=scikit-learn
ENV

grep -q "LOAD_EXAMPLES: 'false'" docker-compose.yaml || echo "WARNING: set AIRFLOW__CORE__LOAD_EXAMPLES to 'false' in docker-compose.yaml by hand"
grep -q "/working_data:/opt/airflow/working_data" docker-compose.yaml || echo "WARNING: add the working_data volume to docker-compose.yaml by hand (see README)"

echo "Setup done. Next: docker compose up airflow-init, then docker compose up"
