"""
Résumé automatique d'articles en français : MLSUM (Le Monde)
Partie 2 : référence extractive simple = les 3 premières phrases de chaque article.

Prérequis : avoir lancé partie1_chargement.py (fichier mlsum_fr_test_200.parquet).

Installation :
    pip install nltk pandas pyarrow
"""

import nltk
import pandas as pd

INPUT = "mlsum_fr_test_200.parquet"
OUTPUT = "mlsum_fr_test_200_lead3.parquet"
K = 3  # nombre de phrases


def telecharger_punkt() -> None:
    # Selon la version de nltk, la ressource s'appelle "punkt" ou "punkt_tab"
    for res in ("punkt", "punkt_tab"):
        try:
            nltk.download(res, quiet=True)
        except Exception as e:
            print(f"Téléchargement de {res} ignoré : {e}")


def lead_k(texte: str, k: int = K) -> str:
    """Retourne les k premières phrases du texte (segmentation française)."""
    phrases = nltk.sent_tokenize(texte.strip(), language="french")
    return " ".join(phrases[:k])


if __name__ == "__main__":
    telecharger_punkt()

    df = pd.read_parquet(INPUT)
    df["lead3"] = df["article"].apply(lead_k)

    # Contrôles
    print(df["lead3"].str.split().str.len().describe())
    print("\nArticle (début) :\n", df.iloc[0]["article"][:400])
    print("\nLead-3 :\n", df.iloc[0]["lead3"])
    print("\nRéférence :\n", df.iloc[0]["reference"])

    df.to_parquet(OUTPUT)
    print(f"\nSauvegardé dans {OUTPUT}")
