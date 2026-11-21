import pandas as pd
import pandera.pandas as pa

from src.schema import schema

df = pd.read_csv("data/raw/clients.csv")
try:
    schema.validate(df, lazy=True)
    print("Données conformes au contrat")
except pa.errors.SchemaErrors as e:
    print("Règles violées :")
    print(e.failure_cases.groupby(["column", "check"]).size())
