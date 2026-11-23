"""TP5 - DAG d'entrainement MLflow avec dynamic task mapping."""
import sys
from datetime import timedelta
from pathlib import Path

from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))   # pour importer src.*

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]
SEUIL_AUC = 0.75


@dag(
    dag_id="mlops_entrainement",
    schedule=None,            # declenche a la main
    catchup=False,
    tags=["mlops"],
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10)},
)
def mlops_entrainement():

    @task
    def verifier_donnees():
        import pandas as pd
        from src.train import DONNEES, CAT, NUM, CIBLE, preparer_mlflow
        df = pd.read_csv(PROJET / DONNEES)
        manquantes = set(NUM + CAT + [CIBLE]) - set(df.columns)
        if manquantes:
            raise ValueError(f"colonnes manquantes : {manquantes}")
        if df.isna().any().any():
            raise ValueError("valeurs manquantes dans les donnees")
        preparer_mlflow()      # cree experience et modele une seule fois, avant le parallelisme
        return len(df)
    @task
    def entrainer_modele(config: dict):
        from src.train import DONNEES, entrainer
        return entrainer(DONNEES, **config)
    @task
    def porte_qualite(resultats):
        meilleure = max(r["auc"] for r in resultats)
        print(f"meilleure AUC = {meilleure:.4f} (seuil {SEUIL_AUC})")
        if meilleure < SEUIL_AUC:
            raise ValueError(f"AUC {meilleure:.4f} < {SEUIL_AUC} : promotion refusee")
        return meilleure
    @task
    def promouvoir():
        from src.promote import promouvoir_meilleur
        return promouvoir_meilleur()
    @task
    def exporter():
        from src.promote import exporter_champion
        return exporter_champion()

    n = verifier_donnees()
    runs = entrainer_modele.expand(config=CONFIGS)
    gate = porte_qualite(runs)
    n >> runs
    gate >> promouvoir() >> exporter()


mlops_entrainement()
