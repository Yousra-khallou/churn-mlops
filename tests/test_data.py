import pandera.pandas as pa
import pytest

from src.generate_data import generate
from src.pipeline import nettoyer
from src.schema import schema


@pytest.fixture(scope="module")
def brut():
    return generate(n=2000, seed=42)


def test_donnees_brutes_violent_le_contrat(brut):
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(brut, lazy=True)


def test_donnees_nettoyees_respectent_le_contrat(brut):
    schema.validate(nettoyer(brut), lazy=True)


def test_taux_de_churn_plausible(brut):
    taux = nettoyer(brut)["churn"].mean()
    assert 0.10 <= taux <= 0.60
