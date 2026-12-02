"""TP6 - Tests de l'API de prediction de churn."""
import pytest
from fastapi.testclient import TestClient

from src.app import app

CLIENT_TYPE = {
    "anciennete_mois": 3,
    "nb_appels_service_client": 5,
    "charges_mensuelles": 120.5,
    "data_go_mois": 10.0,
    "contrat": "Mensuel",
    "forfait": "Prepaye",
    "region": "Nord",
}


@pytest.fixture(scope="module")
def client():
    # le "with" declenche le chargement du modele (lifespan) au demarrage
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_probabilite_dans_0_1(client):
    r = client.post("/predict", json=CLIENT_TYPE)
    assert r.status_code == 200
    assert 0.0 <= r.json()["probabilite_churn"] <= 1.0


def test_client_a_risque(client):
    # client recent, contrat mensuel, 5 appels au service client
    r = client.post("/predict", json=CLIENT_TYPE)
    corps = r.json()
    assert corps["classe"] == 0
    assert corps["probabilite_churn"] > 0.5


def test_contrat_inconnu_422(client):
    r = client.post("/predict", json={**CLIENT_TYPE, "contrat": "Trimestriel"})
    assert r.status_code == 422


def test_valeur_hors_bornes_422(client):
    r = client.post("/predict", json={**CLIENT_TYPE, "anciennete_mois": -5})
    assert r.status_code == 422