"""TP6 - Verifie que les DAGs Airflow se chargent sans erreur."""
import os
from pathlib import Path

os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")

import pytest

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:  # versions d'Airflow plus anciennes
    from airflow.models.dagbag import DagBag

DAGS = Path(__file__).resolve().parents[1] / "dags"
ATTENDUS = {"dataops_preparation", "mlops_entrainement"}


@pytest.fixture(scope="module")
def bag():
    return DagBag(dag_folder=str(DAGS))


def test_dags_sans_erreur_d_import(bag):
    assert bag.import_errors == {}, bag.import_errors


def test_dags_attendus_presents(bag):
    assert ATTENDUS <= set(bag.dag_ids)


def test_chaque_dag_a_des_taches(bag):
    for dag_id, dag in bag.dags.items():
        assert len(dag.tasks) > 0, dag_id
