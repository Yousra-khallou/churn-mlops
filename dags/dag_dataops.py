"""DAG dataops_preparation : extraire -> nettoyer -> valider -> publier."""
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from airflow.sdk import dag, task

# Racine du projet : permet d'importer src/ depuis le dossier dags/
PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        brut = PROJET / "data" / "raw" / "clients.csv"
        if not brut.exists():
            raise FileNotFoundError(f"{brut} introuvable : lancez 'dvc pull'")
        return str(brut)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        from src.pipeline import nettoyer
        propre = nettoyer(pd.read_csv(chemin_brut))
        sortie = PROJET / "data" / "interim" / "clients_nettoyes.csv"
        sortie.parent.mkdir(parents=True, exist_ok=True)
        propre.to_csv(sortie, index=False)
        return str(sortie)

    @task
    def valider_donnees(chemin_propre: str) -> str:
        from src.schema import schema
        schema.validate(pd.read_csv(chemin_propre), lazy=True)
        return chemin_propre

    @task
    def publier(chemin_valide: str) -> str:
        destination = PROJET / "data" / "processed" / "clients_propres.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(chemin_valide, destination)
        return str(destination)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
