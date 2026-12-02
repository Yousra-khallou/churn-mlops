from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from src.train import NOM_MODELE, PROJET, TRACKING_URI
import json 
ALIAS = "champion"
def promouvoir_meilleur():
    """Donne l'alias 'champion' a la version du registre qui a la meilleure AUC."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    meilleure, meilleure_auc = None, -1.0
    for v in client.search_model_versions(f"name='{NOM_MODELE}'"):
        auc = client.get_run(v.run_id).data.metrics.get("auc")
        print(f"version {v.version} : AUC={auc}")
        if auc is not None and auc > meilleure_auc:
            meilleure, meilleure_auc = v, auc
    if meilleure is None:
        raise RuntimeError("aucune version avec une AUC dans le registre")
    client.set_registered_model_alias(NOM_MODELE, ALIAS, meilleure.version)
    print(f"alias '{ALIAS}' -> version {meilleure.version} (AUC={meilleure_auc:.4f})")
    return int(meilleure.version)

def exporter_champion(sortie="model/model.joblib"):
    """Sauvegarde le modele 'champion' (joblib) et ses metadonnees (json)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")
    chemin = Path(sortie) if Path(sortie).is_absolute() else PROJET / sortie
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, chemin)

    client = MlflowClient()
    mv = client.get_model_version_by_alias(NOM_MODELE, ALIAS)
    auc = client.get_run(mv.run_id).data.metrics.get("auc")
    info = {"nom": NOM_MODELE, "version": int(mv.version), "auc": auc}
    (chemin.parent / "model_info.json").write_text(json.dumps(info, indent=2))

    print(f"modele exporte : {chemin} (version {mv.version})")
    return str(chemin)


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
