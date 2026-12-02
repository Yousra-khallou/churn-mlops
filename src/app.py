"""TP6 - API FastAPI de prediction de churn."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "model" / "model.joblib"
INFO = RACINE / "model" / "model_info.json"
SEUIL = 0.5
# meme ordre de colonnes que a l'entrainement
COLONNES = ["anciennete_mois", "nb_appels_service_client", "charges_mensuelles",
            "data_go_mois", "contrat", "forfait", "region"]
etat = {}
@asynccontextmanager
async def lifespan(app: FastAPI):
    etat["modele"] = joblib.load(MODELE)
    if INFO.exists():
        etat["version"] = str(json.loads(INFO.read_text())["version"])
    else:
        etat["version"] = "inconnue"
    yield
    etat.clear()
app = FastAPI(title="Churn API", version="1.0", lifespan=lifespan)
class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")   # refuse les champs inconnus

    anciennete_mois: int = Field(ge=0, le=120)
    nb_appels_service_client: int = Field(ge=0, le=50)
    charges_mensuelles: float = Field(gt=0, le=1000)
    data_go_mois: float = Field(ge=0, le=500)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Centre", "Nord", "Oriental", "Sud"]
class Prediction(BaseModel):
    probabilite_churn: float
    classe: int
    version_modele: str
class Lot(BaseModel):
    clients: list[Client] = Field(min_length=1, max_length=1000)


class PredictionLot(BaseModel):
    version_modele: str
    predictions: list[Prediction]
@app.get("/health")
def health():
    return {"status": "ok", "version_modele": etat.get("version")}

@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    X = pd.DataFrame([client.model_dump()])[COLONNES]
    proba = float(etat["modele"].predict_proba(X)[0, 1])
    return Prediction(probabilite_churn=round(proba, 4),
                      classe=int(proba >= SEUIL),
                      version_modele=etat["version"])

@app.post("/predict_batch", response_model=PredictionLot)
def predict_batch(lot: Lot):
    X = pd.DataFrame([c.model_dump() for c in lot.clients])[COLONNES]
    probas = etat["modele"].predict_proba(X)[:, 1]
    version = etat["version"]
    return PredictionLot(
        version_modele=version,
        predictions=[
            Prediction(probabilite_churn=round(float(p), 4),
                       classe=int(p >= SEUIL),
                       version_modele=version)
            for p in probas
        ],
    )