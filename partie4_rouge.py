"""
Résumé automatique d'articles en français : MLSUM (Le Monde)
Partie 4 : ROUGE-1, ROUGE-2 et ROUGE-L pour chaque méthode, et comparaison
de plusieurs configurations (modèles ou températures).

Prérequis :
    - partie2_reference.py exécutée (mlsum_fr_test_200_lead3.parquet)
    - partie3_generation.py exécutée au moins une fois (resumes.jsonl),
      idéalement deux fois (2 températures ou 2 modèles)
    - pip install rouge-score matplotlib pandas pyarrow

Sorties :
    - scores_par_article.csv : scores F1 de chaque résumé (utile pour la partie 6)
    - scores_moyens.csv      : moyennes par configuration
    - scores_rouge.png       : graphique
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rouge_score import rouge_scorer

ECHANTILLON_LEAD3 = Path("mlsum_fr_test_200_lead3.parquet")
RESUMES = Path("resumes.jsonl")
SCORES_PAR_ARTICLE = Path("scores_par_article.csv")
SCORES_MOYENS = Path("scores_moyens.csv")
GRAPHIQUE_ROUGE = Path("scores_rouge.png")

LEAD3 = ECHANTILLON_LEAD3
METRIQUES = ["rouge1", "rouge2", "rougeL"]


class TokenizerFR:
    """Tokenizer pour le français.

    Le tokenizer par défaut de rouge-score ne garde que [a-z0-9] : il coupe donc
    « économie » en « conomie ». On utilise ici \\w+ (accents conservés), en minuscules,
    et sans racinisation (le stemmer de rouge-score est anglais).
    """

    def tokenize(self, texte: str) -> list[str]:
        return re.findall(r"\w+", texte.lower())


def main() -> None:
    scorer = rouge_scorer.RougeScorer(METRIQUES, use_stemmer=False, tokenizer=TokenizerFR())

    base = pd.read_parquet(LEAD3)              # colonnes : article, reference, lead3
    base.index.name = "idx"

    lignes = []

    # 1) Référence extractive : les 3 premières phrases
    for idx, row in base.iterrows():
        s = scorer.score(row["reference"], row["lead3"])
        lignes.append({
            "idx": idx, "config": "lead3", "method": "lead3",
            **{m: s[m].fmeasure for m in METRIQUES},
        })

    # 2) Résumés du LLM
    res = pd.read_json(RESUMES, lines=True)
    for r in res.itertuples():
        if r.idx not in base.index:
            continue
        s = scorer.score(base.loc[r.idx, "reference"], r.summary)
        lignes.append({
            "idx": r.idx,
            "config": f"{r.model} (T={r.temperature})",
            "method": r.method,
            **{m: s[m].fmeasure for m in METRIQUES},
        })

    scores = pd.DataFrame(lignes)
    scores.to_csv(SCORES_PAR_ARTICLE, index=False)

    # Moyennes (F1), en pourcentage
    moy = (
        scores.groupby(["config", "method"])[METRIQUES]
        .agg(["mean", "count"])
    )
    n = moy[("rouge1", "count")].rename("n")
    moyennes = (moy.xs("mean", axis=1, level=1) * 100).round(2)
    moyennes["n"] = n
    moyennes = moyennes.reset_index()
    moyennes.to_csv(SCORES_MOYENS, index=False)

    print(moyennes.to_string(index=False))

    # Graphique : un groupe par (config, méthode), 3 barres (R1, R2, RL)
    moyennes["label"] = moyennes["config"] + "\n" + moyennes["method"]
    ax = moyennes.set_index("label")[METRIQUES].plot(
        kind="bar", figsize=(max(8, 1.3 * len(moyennes)), 5), width=0.8
    )
    ax.set_ylabel("F1 moyen (%)")
    ax.set_title("ROUGE par méthode et par configuration (MLSUM fr, test)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(GRAPHIQUE_ROUGE, dpi=150)
    print(f"\nFichiers écrits dans {SCORES_PAR_ARTICLE.resolve().parent}")


if __name__ == "__main__":
    main()