"""Contrat de données : ce que doit respecter un lot de données propres."""
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

schema = DataFrameSchema(
    {
        "client_id": Column(str, unique=True, nullable=False),
        "anciennete_mois": Column(int, Check.ge(0)),
        "contrat": Column(str, Check.isin(["Mensuel", "Annuel", "Biennal"])),
        "forfait": Column(str, Check.isin(["Prepaye", "Postpaye", "Pro"])),
        "region": Column(str, Check.isin(["Nord", "Centre", "Sud", "Oriental"])),
        "charges_mensuelles": Column(float, Check.gt(0)),
        "data_go_mois": Column(float, Check.ge(0)),
        "nb_appels_service_client": Column(int, Check.ge(0)),
        "churn": Column(int, Check.isin([0, 1])),
    },
    strict=True,      # aucune colonne en trop
    coerce=False,
)
