"""
Résumé automatique d'articles en français : MLSUM (Le Monde)
Partie 1 : charger 200 articles de test avec leur résumé de référence.

Installation :
    pip install datasets pandas pyarrow
"""

from datasets import load_dataset
import pandas as pd

N = 200
SEED = 42
OUTPUT = "mlsum_fr_test_200.parquet"


def charger_echantillon(n: int = N, seed: int = SEED) -> pd.DataFrame:
    # Copie Parquet de MLSUM (le script de reciTAL/mlsum n'est plus accepté par datasets)
    ds = load_dataset("mteb/mlsum", "fr", split="test")

    print(ds)
    print("Colonnes :", ds.column_names)

    # Échantillon reproductible (les articles peuvent être triés par date ou thème)
    sample = ds.shuffle(seed=seed).select(range(n))

    # Adapter "text" / "summary" si les colonnes affichées ci-dessus diffèrent
    return pd.DataFrame({
        "article": sample["text"],
        "reference": sample["summary"],
    })


def controles(df: pd.DataFrame) -> None:
    print("\nForme :", df.shape)
    print("\nLongueur des articles (mots) :")
    print(df["article"].str.split().str.len().describe())
    print("\nLongueur des résumés de référence (mots) :")
    print(df["reference"].str.split().str.len().describe())
    print("\nExemple d'article :\n", df.iloc[0]["article"][:500])
    print("\nRésumé de référence :\n", df.iloc[0]["reference"])


if __name__ == "__main__":
    df = charger_echantillon()
    controles(df)
    df.to_parquet(OUTPUT)
    print(f"\nSauvegardé dans {OUTPUT}")
