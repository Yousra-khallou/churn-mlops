"""TP5 - Entrainement d'un modele de churn avec suivi MLflow."""
import hashlib
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJET = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"
DONNEES = "data/processed/clients_propres.csv"

CIBLE = "churn"
NUM = ["anciennete_mois", "nb_appels_service_client", "charges_mensuelles", "data_go_mois"]
CAT = ["contrat", "forfait", "region"]
SEED = 42


def preparer_mlflow():
    """Configure MLflow ; cree l'experience et le modele du registre s'ils n'existent pas."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE, artifact_location=(PROJET / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIENCE)
    client = mlflow.MlflowClient()
    try:
        client.create_registered_model(NOM_MODELE)
    except mlflow.exceptions.MlflowException:
        pass  # le modele existe deja
    return client


def _construire(model, C, n_estimators, max_depth):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=SEED, n_jobs=1)
    else:
        raise ValueError(f"modele inconnu : {model}")
    return Pipeline([("prep", pre), ("clf", clf)])


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=PROJET, text=True).strip()
    except Exception:
        return "inconnu"


def entrainer(data, model, C=1.0, n_estimators=100, max_depth=None):
    """Entraine un modele, le trace dans MLflow et l'inscrit au registre. Retourne un dict."""
    preparer_mlflow()
    chemin = Path(data) if Path(data).is_absolute() else PROJET / data
    df = pd.read_csv(chemin)
    X, y = df[NUM + CAT], df[CIBLE]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipe = _construire(model, C, n_estimators, max_depth)
    nom = f"logreg_C{C}" if model == "logreg" else f"rf_{n_estimators}_prof{max_depth}"

    with mlflow.start_run(run_name=nom) as run:
        mlflow.log_params({"model": model, "C": C, "n_estimators": n_estimators,
                           "max_depth": str(max_depth), "seed": SEED, "test_size": 0.2,
                           "donnees": str(data),
                           "donnees_md5": hashlib.md5(chemin.read_bytes()).hexdigest()})
        mlflow.set_tag("git_commit", _git_commit())
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)
        metriques = {"auc": roc_auc_score(y_te, proba),
                     "f1": f1_score(y_te, pred),
                     "accuracy": accuracy_score(y_te, pred)}
        mlflow.log_metrics(metriques)
        signature = infer_signature(X_tr, pipe.predict_proba(X_tr)[:, 1])
        mlflow.sklearn.log_model(pipe, name="model", signature=signature,
                                 registered_model_name=NOM_MODELE,
                                 serialization_format="cloudpickle")
    print(f"{nom} : AUC={metriques['auc']:.4f}  F1={metriques['f1']:.4f}  "
          f"accuracy={metriques['accuracy']:.4f}")
    return {"run_id": run.info.run_id, "nom": nom, **{k: float(v) for k, v in metriques.items()}}


if __name__ == "__main__":
    entrainer(DONNEES, "logreg", C=1.0)
