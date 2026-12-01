"""
Résumé automatique d'articles en français : MLSUM (Le Monde)
Partie 6 : discuter les limites de ROUGE à partir d'exemples.

Ce script produit, dans exemples_limites_rouge.txt :
  A. Des démonstrations contrôlées (phrases écrites à la main) : une paraphrase
     fidèle mal notée, un résumé faux (sens inversé) bien noté, un résumé mélangé.
  B. Des cas réels annotés (partie 5) : résumés fidèles mais à faible ROUGE,
     et résumés avec faits inventés mais à ROUGE élevé.
  C. Des candidats à lire à la main parmi tous les résumés (faible ROUGE-1) :
     à juger vous-même, puis à citer dans le rapport si c'est un bon résumé.
Il produit aussi rouge_vs_faits_inventes.png si la partie 5 est faite.

Prérequis : parties 2 à 5 exécutées (partie 5 : étape 'compter'), partie4_rouge.py
dans le même dossier. Installation : pip install rouge-score matplotlib pandas pyarrow
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rouge_score import rouge_scorer

from partie4_rouge import TokenizerFR

ECHANTILLON_LEAD3 = Path("mlsum_fr_test_200_lead3.parquet")
RESUMES = Path("resumes.jsonl")
SCORES_PAR_ARTICLE = Path("scores_par_article.csv")
VERIF_ROUGE = Path("verification_rouge.csv")
EXEMPLES_LIMITES = Path("exemples_limites_rouge.txt")
GRAPHIQUE_FAITS = Path("rouge_vs_faits_inventes.png")

LEAD3 = ECHANTILLON_LEAD3
SCORES = SCORES_PAR_ARTICLE
VERIF = VERIF_ROUGE
SORTIE = EXEMPLES_LIMITES

TOK = TokenizerFR()
SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False, tokenizer=TOK)


def f1(ref: str, hyp: str) -> dict:
    s = SCORER.score(ref, hyp)
    return {m: round(100 * s[m].fmeasure, 1) for m in s}


def mots_communs(ref: str, hyp: str) -> list[str]:
    return sorted(set(TOK.tokenize(ref)) & set(TOK.tokenize(hyp)))


def bloc(titre: str, ref: str, hyp: str, extra: str = "") -> str:
    s = f1(ref, hyp)
    return (
        f"--- {titre} ---\n"
        f"Référence : {ref}\n"
        f"Résumé    : {hyp}\n"
        f"ROUGE-1 = {s['rouge1']} | ROUGE-2 = {s['rouge2']} | ROUGE-L = {s['rougeL']}\n"
        f"Mots communs : {', '.join(mots_communs(ref, hyp)) or '(aucun)'}\n"
        f"{extra}\n"
    )


def demonstrations() -> str:
    ref = "Le gouvernement a annoncé jeudi une hausse du salaire minimum de 2 % à partir du 1er janvier."
    cas = [
        ("A1. Paraphrase FIDÈLE (même sens, autres mots)",
         "Dès le début de l'année, le smic augmentera de deux pour cent, a déclaré l'exécutif ce jeudi."),
        ("A2. Résumé FAUX (sens inversé, mots presque identiques)",
         "Le gouvernement a annoncé jeudi une baisse du salaire minimum de 2 % à partir du 1er janvier."),
        ("A3. Mots de la référence dans le désordre (illisible)",
         "janvier 1er le du annoncé 2 jeudi de gouvernement salaire hausse a une minimum % partir à Le"),
    ]
    txt = "A. DÉMONSTRATIONS CONTRÔLÉES\n" + "=" * 80 + "\n\n"
    for titre, hyp in cas:
        txt += bloc(titre, ref, hyp)
    txt += (
        "Lecture : A1 est correct mais mal noté (peu de mots exacts en commun : synonymes, "
        "« smic », « exécutif »). A2 est faux mais très bien noté. A3 n'a aucun sens mais "
        "garde un ROUGE-1 maximal (ROUGE-L et ROUGE-2 baissent, ce qui montre l'intérêt "
        "des n-grammes, sans régler le problème du sens).\n\n"
    )
    return txt


def cas_annotes() -> str:
    txt = "B. CAS RÉELS ANNOTÉS (partie 5)\n" + "=" * 80 + "\n\n"
    if not os.path.exists(VERIF):
        return txt + f"{VERIF} introuvable : lancez 'partie5_verification.py compter'.\n\n"

    v = pd.read_csv(VERIF, sep=";", encoding="utf-8-sig")
    base = pd.read_parquet(LEAD3)
    v["reference"] = v["idx"].map(base["reference"])
    v = v.dropna(subset=["nb_faits_inventes", "rouge1"])

    fideles = v[v["nb_faits_inventes"] == 0].sort_values("rouge1").head(3)
    txt += "B1. Résumés SANS fait inventé, mais avec les ROUGE-1 les plus bas\n\n"
    for r in fideles.itertuples():
        txt += bloc(f"fiche {r.id}, méthode {r.method}", r.reference, r.summary,
                    "(à valider par vous : le résumé est-il bon malgré le score ?)")

    fautifs = v[v["nb_faits_inventes"] > 0].sort_values("rouge1", ascending=False).head(3)
    txt += "\nB2. Résumés AVEC faits inventés, mais avec les ROUGE-1 les plus hauts\n\n"
    for r in fautifs.itertuples():
        txt += bloc(f"fiche {r.id}, méthode {r.method}, {int(r.nb_faits_inventes)} fait(s) inventé(s)",
                    r.reference, r.summary)

    # Graphique
    plt.figure(figsize=(6, 4))
    plt.scatter(v["rouge1"] * 100, v["nb_faits_inventes"], alpha=0.7)
    plt.xlabel("ROUGE-1 (F1, %)")
    plt.ylabel("Faits inventés (comptage manuel)")
    plt.title("ROUGE-1 et faits inventés (20 résumés)")
    plt.tight_layout()
    plt.savefig(GRAPHIQUE_FAITS, dpi=150)
    txt += f"\nCorrélation ROUGE-1 / faits inventés : {v['nb_faits_inventes'].corr(v['rouge1']):.2f} "
    txt += f"(graphique : {GRAPHIQUE_FAITS.name})\n\n"
    return txt


def candidats_a_lire(k: int = 10) -> str:
    txt = "C. CANDIDATS À LIRE À LA MAIN (faible ROUGE-1)\n" + "=" * 80 + "\n\n"
    if not (os.path.exists(SCORES) and os.path.exists(RESUMES)):
        return txt + "scores_par_article.csv ou resumes.jsonl introuvable.\n"

    base = pd.read_parquet(LEAD3)
    res = pd.read_json(RESUMES, lines=True)
    sc = pd.read_csv(SCORES)
    sc = sc[sc["method"] != "lead3"]

    sc["model"] = sc["config"].str.extract(r"^(.*) \(T=")[0]
    sc["temperature"] = sc["config"].str.extract(r"T=([\d.]+)\)")[0].astype(float)
    d = sc.merge(res, on=["idx", "method", "model", "temperature"])
    d["reference"] = d["idx"].map(base["reference"])

    # On écarte les résumés vides ou trop courts (ils sont mal notés pour une mauvaise raison)
    d = d[d["summary"].str.split().str.len() >= 15]
    for r in d.sort_values("rouge1").head(k).itertuples():
        txt += bloc(f"idx {r.idx}, {r.config}, {r.method}", r.reference, r.summary)
    txt += (
        "Lisez ces cas : si le résumé est bon (fidèle, bien écrit) malgré un score faible, "
        "c'est un exemple pour le rapport.\n"
    )
    return txt


if __name__ == "__main__":
    contenu = demonstrations() + cas_annotes() + candidats_a_lire()
    with open(SORTIE, "w", encoding="utf-8") as f:
        f.write(contenu)
    print(contenu)
    print(f"\nÉcrit dans {SORTIE}")