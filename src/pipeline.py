"""Nettoyage des données clients (fonction pure, testable)."""
import sys

import numpy as np
import pandas as pd

COLONNES_NUMERIQUES = ["charges_mensuelles", "data_go_mois"]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les doublons, remplace les négatifs par NaN, impute par la médiane."""
    df = df.drop_duplicates(subset="client_id").copy()
    for col in COLONNES_NUMERIQUES:
        df.loc[df[col] < 0, col] = np.nan
        df[col] = df[col].fillna(df[col].median())
    return df.reset_index(drop=True)


if __name__ == "__main__":
    # Utilisé par l'étape DVC (bonus) : python -m src.pipeline entree.csv sortie.csv
    from src.schema import schema
    entree, sortie = sys.argv[1], sys.argv[2]
    propre = nettoyer(pd.read_csv(entree))
    schema.validate(propre, lazy=True)
    propre.to_csv(sortie, index=False)
    print(f"{len(propre)} lignes propres écrites dans {sortie}")
