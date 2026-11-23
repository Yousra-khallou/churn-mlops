"""TP5 - Consommer le modele 'champion' depuis le registre."""
import mlflow
import mlflow.sklearn
import pandas as pd

from src.train import CAT, NUM, TRACKING_URI, DONNEES, PROJET

mlflow.set_tracking_uri(TRACKING_URI)
modele = mlflow.sklearn.load_model("models:/churn-model@champion")

df = pd.read_csv(PROJET / DONNEES)
clients = df.sample(3, random_state=1)
proba = modele.predict_proba(clients[NUM + CAT])[:, 1]
for (_, c), p in zip(clients.iterrows(), proba):
    print(f"{c['client_id']} ({c['contrat']}, {c['forfait']}) : P(churn) = {p:.1%}  (reel : {c['churn']})")
