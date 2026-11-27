import sys
from pathlib import Path

import pytest

# Airflow puts dags/ on the path, so `src.pipeline` is imported from there. Do the same here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dags"))


@pytest.fixture
def loaded(tmp_path):
    """Output of the load step, written into a temporary working folder."""
    from src.pipeline import load_data

    return load_data(run_id="test_run", workdir=tmp_path)


@pytest.fixture
def prepared(loaded):
    """Output of validate + preprocess on the real training data."""
    from src.pipeline import preprocess, validate_data

    return preprocess(validate_data(loaded))
