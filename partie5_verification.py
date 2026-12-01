"""
Résumé automatique d'articles en français : MLSUM (Le Monde)
Partie 5 : vérifier à la main 20 résumés et compter les faits inventés.

Deux étapes :

  1) Préparer l'échantillon et les fiches de lecture
        python partie5_verification.py preparer --model llama3.1:8b --temp 0.2
     -> annotation_20.csv   : à remplir (colonnes nb_faits_inventes, faits_inventes, remarques)
     -> fiches_lecture.txt  : article complet + référence + résumé, pour vérifier

  2) Après avoir rempli le CSV, compter
        python partie5_verification.py compter

Définition à utiliser (à écrire dans le rapport) : un « fait inventé » est une
information du résumé (nom, chiffre, date, lieu, événement, relation de cause...)
qui n'est pas dans l'article ou qui le contredit. Une reformulation fidèle n'est
pas un fait inventé. Comptez chaque fait inventé séparément.

Prérequis : parties 2 et 3 exécutées. Installation : pip install pandas pyarrow
"""

import argparse
import os

import pandas as pd

ECHANTILLON_LEAD3 = "mlsum_fr_test_200_lead3.parquet"
RESUMES = "resumes.jsonl"
SCORES_PAR_ARTICLE = "scores_par_article.csv"
ANNOTATION = "annotation_20.csv"
FICHES = "fiches_lecture.txt"
FAITS_PAR_METHODE = "faits_par_methode.csv"
VERIF_ROUGE = "verification_rouge.csv"

LEAD3 = ECHANTILLON_LEAD3
SCORES = SCORES_PAR_ARTICLE
METHODES = ["zero_shot", "few_shot", "length"]


def echantillon_equilibre(res: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n résumés répartis à peu près également entre les 3 méthodes."""
    base, reste = divmod(n, len(METHODES))
    parts = []
    for i, m in enumerate(METHODES):
        k = base + (1 if i < reste else 0)
        sous = res[res["method"] == m]
        parts.append(sous.sample(n=min(k, len(sous)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def preparer(args) -> None:
    if os.path.exists(ANNOTATION):
        raise SystemExit(f"{ANNOTATION} existe déjà : il n'est pas écrasé, pour protéger "
                         "vos annotations. Renommez-le pour tirer un nouvel échantillon.")

    base = pd.read_parquet(LEAD3)
    base.index.name = "idx"

    res = pd.read_json(RESUMES, lines=True)
    res = res[(res["model"] == args.model) & (res["temperature"] == args.temp)]
    if res.empty:
        raise SystemExit("Aucun résumé pour cette configuration (vérifiez --model et --temp).")

    ech = echantillon_equilibre(res, args.n, args.seed)
    # Même libellé que dans la partie 4, pour associer les bons scores ROUGE
    ech["config"] = f"{args.model} (T={args.temp})"
    ech.insert(0, "id", range(1, len(ech) + 1))
    ech["reference"] = ech["idx"].map(base["reference"])
    ech["nb_faits_inventes"] = ""
    ech["faits_inventes"] = ""
    ech["remarques"] = ""

    # CSV à remplir (sans l'article complet, trop long pour un tableur)
    colonnes = ["id", "idx", "config", "method", "summary", "nb_faits_inventes", "faits_inventes", "remarques"]
    ech[colonnes].to_csv(ANNOTATION, sep=";", index=False, encoding="utf-8-sig")

    # Fiches de lecture
    with open(FICHES, "w", encoding="utf-8") as f:
        for r in ech.itertuples():
            f.write("=" * 80 + "\n")
            f.write(f"FICHE {r.id}  (article idx={r.idx}, méthode={r.method})\n")
            f.write("=" * 80 + "\n\n")
            f.write("ARTICLE :\n" + base.loc[r.idx, "article"] + "\n\n")
            f.write("RÉFÉRENCE :\n" + r.reference + "\n\n")
            f.write("RÉSUMÉ À VÉRIFIER :\n" + r.summary + "\n\n\n")

    print(f"{len(ech)} résumés tirés. Répartition :")
    print(ech["method"].value_counts().to_string())
    print(f"\nLisez {FICHES}, puis remplissez {ANNOTATION} "
          f"(nb_faits_inventes = 0 si le résumé est fidèle).")


def lire_annotation() -> pd.DataFrame:
    """Lit le CSV, quels que soient le séparateur et l'encodage choisis par Excel."""
    for encodage in ("utf-8-sig", "cp1252"):
        try:
            with open(ANNOTATION, encoding=encodage) as f:
                entete = f.readline()
            sep = ";" if ";" in entete else ","
            return pd.read_csv(ANNOTATION, sep=sep, encoding=encodage)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Impossible de lire {ANNOTATION} : enregistrez-le en CSV UTF-8.")


def compter(_args) -> None:
    if not os.path.exists(ANNOTATION):
        raise SystemExit(f"{ANNOTATION} introuvable : lancez d'abord 'preparer'.")

    df = lire_annotation()
    df["nb_faits_inventes"] = pd.to_numeric(df["nb_faits_inventes"], errors="coerce")

    manquants = df["nb_faits_inventes"].isna().sum()
    if manquants == len(df):
        raise SystemExit("Aucune ligne remplie : complétez la colonne nb_faits_inventes.")
    if manquants:
        print(f"Attention : {manquants} ligne(s) non remplie(s), ignorée(s).\n")
        df = df.dropna(subset=["nb_faits_inventes"])

    df["avec_invention"] = df["nb_faits_inventes"] > 0

    par_methode = df.groupby("method").agg(
        n_resumes=("id", "count"),
        resumes_avec_invention=("avec_invention", "sum"),
        total_faits_inventes=("nb_faits_inventes", "sum"),
        moyenne_par_resume=("nb_faits_inventes", "mean"),
    )
    par_methode["taux_resumes_avec_invention_%"] = (
        100 * par_methode["resumes_avec_invention"] / par_methode["n_resumes"]
    ).round(1)
    par_methode["moyenne_par_resume"] = par_methode["moyenne_par_resume"].round(2)

    total = {
        "n_resumes": len(df),
        "resumes_avec_invention": int(df["avec_invention"].sum()),
        "total_faits_inventes": int(df["nb_faits_inventes"].sum()),
        "moyenne_par_resume": round(df["nb_faits_inventes"].mean(), 2),
        "taux_resumes_avec_invention_%": round(100 * df["avec_invention"].mean(), 1),
    }

    print("Par méthode :")
    print(par_methode.to_string())
    print("\nTotal :")
    for k, v in total.items():
        print(f"  {k} : {v}")

    par_methode.to_csv(FAITS_PAR_METHODE)

    # Lien avec ROUGE (utile pour la partie 6) si les scores existent
    if os.path.exists(SCORES):
        sc = pd.read_csv(SCORES)
        fusion = df.merge(sc, on=["idx", "config", "method"], how="left",
                          validate="many_to_one")
        fusion = fusion[["id", "idx", "method", "nb_faits_inventes",
                         "rouge1", "rouge2", "rougeL", "summary"]]
        fusion.to_csv(VERIF_ROUGE, sep=";", index=False, encoding="utf-8-sig")
        print(f"\nFusion avec ROUGE écrite dans {VERIF_ROUGE}")
        print("Corrélation faits inventés / ROUGE-1 :",
              round(fusion["nb_faits_inventes"].corr(fusion["rouge1"]), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)

    a = sp.add_parser("preparer")
    a.add_argument("--model", default="llama3.1:8b")
    a.add_argument("--temp", type=float, default=0.2)
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--seed", type=int, default=42)
    a.set_defaults(f=preparer)

    b = sp.add_parser("compter")
    b.set_defaults(f=compter)

    args = p.parse_args()
    args.f(args)