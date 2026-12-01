"""
Résumé automatique d'articles en français : MLSUM (Le Monde)
Partie 3 : générer des résumés avec un LLM local (Ollama) de trois façons :
    - zero_shot : sans exemple
    - few_shot  : avec 2 exemples
    - length    : avec une contrainte de longueur

Prérequis :
    - partie1_chargement.py exécutée (mlsum_fr_test_200.parquet)
    - Ollama lancé, modèle téléchargé :  ollama pull llama3.1:8b
    - pip install ollama datasets pandas pyarrow tqdm

Exemples :
    python partie3_generation.py --n 5                       # test rapide sur 5 articles
    python partie3_generation.py --model llama3.1:8b --temp 0.2
    python partie3_generation.py --model mistral --temp 0.2  # 2e modèle (partie 4)
    python partie3_generation.py --model llama3.1:8b --temp 0.8  # 2e température

Les résumés sont ajoutés au fichier resumes.jsonl (format long). Le script reprend là
où il s'est arrêté si on le relance (les combinaisons déjà faites sont ignorées).
"""

import argparse
import json
import os

import ollama
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

INPUT = "mlsum_fr_test_200.parquet"
OUTPUT = "resumes.jsonl"
MAX_WORDS_ARTICLE = 800      # troncature des articles envoyés au modèle
MAX_WORDS_EXAMPLE = 300      # troncature des articles servant d'exemples
METHODS = ["zero_shot", "few_shot", "length"]

SYSTEM = (
    "Tu es un journaliste qui résume des articles de presse en français. "
    "Réponds uniquement avec le résumé, sans introduction ni commentaire. "
    "N'invente aucun fait : n'utilise que les informations présentes dans l'article."
)


def tronquer(texte: str, max_mots: int) -> str:
    mots = texte.split()
    return " ".join(mots[:max_mots])


def charger_exemples() -> list[dict]:
    """2 exemples pris HORS des 200 articles de test (indices 200 et 201 du même
    mélange que la partie 1), pour éviter toute fuite vers l'évaluation."""
    ds = load_dataset("mteb/mlsum", "fr", split="test")
    ex = ds.shuffle(seed=42).select(range(200, 202))
    return [
        {"article": tronquer(a, MAX_WORDS_EXAMPLE), "summary": s}
        for a, s in zip(ex["text"], ex["summary"])
    ]


def construire_messages(methode: str, article: str, exemples: list[dict], n_mots: int):
    article = tronquer(article, MAX_WORDS_ARTICLE)
    messages = [{"role": "system", "content": SYSTEM}]

    if methode == "zero_shot":
        messages.append({
            "role": "user",
            "content": f"Résume l'article suivant en français.\n\nArticle :\n{article}",
        })

    elif methode == "few_shot":
        for ex in exemples:
            messages.append({
                "role": "user",
                "content": f"Résume l'article suivant en français.\n\nArticle :\n{ex['article']}",
            })
            messages.append({"role": "assistant", "content": ex["summary"]})
        messages.append({
            "role": "user",
            "content": f"Résume l'article suivant en français.\n\nArticle :\n{article}",
        })

    elif methode == "length":
        messages.append({
            "role": "user",
            "content": (
                f"Résume l'article suivant en français en {n_mots} mots environ "
                f"(maximum {int(n_mots * 1.2)} mots).\n\nArticle :\n{article}"
            ),
        })

    return messages


def generer(model: str, temperature: float, messages: list[dict]) -> str:
    rep = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature, "num_ctx": 4096, "seed": 42},
    )
    return rep["message"]["content"].strip()


def deja_fait() -> set[tuple]:
    """Lit les résumés déjà enregistrés. Les lignes incomplètes (écriture
    interrompue) sont retirées du fichier pour être générées à nouveau."""
    if not os.path.exists(OUTPUT):
        return set()
    faits, valides, abimees = set(), [], 0
    with open(OUTPUT, encoding="utf-8", errors="replace") as f:
        for ligne in f:
            try:
                r = json.loads(ligne)
                faits.add((r["idx"], r["method"], r["model"], r["temperature"]))
                valides.append(ligne.rstrip("\n") + "\n")
            except (json.JSONDecodeError, KeyError, TypeError):
                abimees += 1
    # Réécriture : supprime les lignes abîmées et garantit le retour à la ligne final
    temporaire = OUTPUT + ".tmp"
    with open(temporaire, "w", encoding="utf-8") as f:
        f.writelines(valides)
    os.replace(temporaire, OUTPUT)
    if abimees:
        print(f"{abimees} ligne(s) abîmée(s) retirée(s) de {OUTPUT}")
    return faits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llama3.1:8b")
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--n", type=int, default=200, help="nombre d'articles à traiter")
    args = p.parse_args()

    if args.n < 1:
        p.error("--n doit être supérieur ou égal à 1")

    df = pd.read_parquet(INPUT)

    # Longueur cible = longueur moyenne des résumés de référence (en mots),
    # calculée sur tous les articles, même pendant un test avec --n
    n_mots = round(df["reference"].str.split().str.len().mean())

    df = df.head(args.n)
    exemples = charger_exemples()

    print(f"Modèle : {args.model} | température : {args.temp} | longueur cible : {n_mots} mots")

    faits = deja_fait()
    erreurs = 0
    with open(OUTPUT, "a", encoding="utf-8") as out:
        for methode in METHODS:
            for idx, row in tqdm(df.iterrows(), total=len(df), desc=methode):
                cle = (int(idx), methode, args.model, args.temp)
                if cle in faits:
                    continue
                msgs = construire_messages(methode, row["article"], exemples, n_mots)
                try:
                    resume = generer(args.model, args.temp, msgs)
                    if not resume:
                        raise ValueError("réponse vide du modèle")
                except Exception as e:
                    erreurs += 1
                    print(f"\nErreur idx={idx} ({methode}) : {e}")
                    continue
                out.write(json.dumps({
                    "idx": int(idx),
                    "method": methode,
                    "model": args.model,
                    "temperature": args.temp,
                    "summary": resume,
                }, ensure_ascii=False) + "\n")
                out.flush()

    if erreurs:
        print(f"\nTerminé avec {erreurs} erreur(s). Relancez la même commande "
              "pour générer les résumés manquants.")
    else:
        print(f"\nTerminé sans erreur. Résultats dans {OUTPUT}")


if __name__ == "__main__":
    main()