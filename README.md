# Résumé automatique d'articles en français (MLSUM, Le Monde)

Comparaison de plusieurs façons de résumer des articles de presse avec un LLM local, évaluées avec ROUGE et une vérification manuelle.

## Récupérer le projet

Avec Git :

```bash
git clone https://github.com/khadijazitouni0530/mini-projet-AI.git
```

Ou en téléchargeant le ZIP depuis GitHub (**Code → Download ZIP**), puis en l'extrayant.

## Données

MLSUM, partie française, copie Parquet [`mteb/mlsum`](https://huggingface.co/datasets/mteb/mlsum). Échantillon de 200 articles de test (graine 42).
Usage limité à la recherche et à l'enseignement (non commercial). Les données ne sont pas incluses dans le dépôt : la partie 1 les télécharge.

## Installation

Il faut Python 3 (projet lancé avec Python 3.12 sous Windows), [Ollama](https://ollama.com/download) et une connexion internet pour les téléchargements.

Depuis le dossier du projet :

```bash
python -m pip install -r requirements.txt
ollama pull llama3.1:8b
```

Sous Windows, si `python` ne fonctionne pas, le remplacer par le chemin complet de l'interpréteur, précédé de `&` et placé entre guillemets.

### Contenu de `requirements.txt`

| Bibliothèque | Utilité | Parties |
|---|---|---|
| `datasets` | Télécharger MLSUM | 1, 3 |
| `pandas` | Manipuler les tableaux et les fichiers CSV/JSON | 1 à 6 |
| `pyarrow` | Lire et écrire les fichiers Parquet | 1 à 6 |
| `nltk` | Découper les articles en phrases | 2 |
| `ollama` | Communiquer avec le modèle local | 3 |
| `tqdm` | Afficher la progression | 3 |
| `rouge-score` | Calculer ROUGE | 4, 6 |
| `matplotlib` | Tracer les graphiques | 4, 6 |

Les versions ne sont pas fixées. L'application Ollama et le modèle s'installent séparément.

## Structure

Tous les scripts, les données et les résultats sont dans le même dossier. Les noms des fichiers sont définis au début de chaque script : aucun fichier `config.py` n'est nécessaire.

## Étapes détaillées

Lancer les commandes depuis le dossier du projet, dans l'ordre.

### Partie 1 : charger les données

```bash
python partie1_chargement.py
```

1. Télécharge la partie française de `mteb/mlsum` (ensemble de test).
2. Mélange les articles avec la graine 42, puis en garde 200.
3. Conserve les colonnes `article` et `reference`.
4. Affiche la forme du tableau, les statistiques de longueur et un exemple.
5. Enregistre `mlsum_fr_test_200.parquet`.

### Partie 2 : référence lead-3

```bash
python partie2_reference.py
```

1. Télécharge les ressources NLTK `punkt` et `punkt_tab`.
2. Découpe chaque article en phrases (français).
3. Garde les 3 premières dans la colonne `lead3`.
4. Affiche des contrôles et enregistre `mlsum_fr_test_200_lead3.parquet`.

### Partie 3 : générer les résumés

Ollama doit être lancé.

```bash
python partie3_generation.py --n 5       # test sur 5 articles
python partie3_generation.py             # 200 articles, température 0.2
python partie3_generation.py --temp 0.8  # 200 articles, température 0.8
```

| Option | Rôle | Valeur par défaut |
|---|---|---|
| `--model` | Modèle Ollama | `llama3.1:8b` |
| `--temp` | Température | `0.2` |
| `--n` | Nombre d'articles | `200` |

1. Calcule la longueur cible à partir des 200 références.
2. Charge 2 exemples situés hors des 200 articles de test.
3. Tronque les articles à 800 mots (300 pour les exemples).
4. Génère les résumés `zero_shot`, `few_shot` et `length`.
5. Enregistre chaque résumé dans `resumes.jsonl`.

La méthode `length` demande environ la longueur cible, avec un maximum égal à 1,2 fois celle-ci. C'est une consigne : le script ne vérifie pas que le modèle la respecte.

Après une interruption, relancer la même commande : les résumés enregistrés sont ignorés. En cas d'erreurs, le script en affiche le nombre. Une température complète représente 600 résumés. Ne pas lancer deux générations en même temps.

### Partie 4 : calculer ROUGE

```bash
python partie4_rouge.py
```

1. Compare lead-3 et chaque résumé à la référence.
2. Calcule le F1 de ROUGE-1 (mots), ROUGE-2 (paires de mots) et ROUGE-L (plus longue sous-séquence commune).
3. Calcule les moyennes par configuration et par méthode.
4. Enregistre `scores_par_article.csv`, `scores_moyens.csv` et `scores_rouge.png`.

Vérifier que `n` vaut 200 sur chaque ligne. Avec les deux températures complètes, le tableau a 7 lignes.

### Partie 5 : vérification manuelle

À faire après la partie 3 (les 600 résumés à la température 0.2). La température 0.8 n'est pas nécessaire pour cette partie. En résumé : préparer, annoter, calculer ROUGE, compter. Les commandes ci-dessous sont pour Windows (PowerShell), avec `python` à remplacer si besoin par le chemin complet de l'interpréteur.

#### Étape 1 : préparer les 20 résumés

Si `annotation_20.csv` et `fiches_lecture.txt` sont déjà et viennent de la génération complète, **passer à l'étape 2**. Sinon :

```powershell
python partie5_verification.py preparer
```

Le script tire 20 résumés à la température 0.2 (graine 42), répartis en 7, 7 et 6 entre les méthodes. Il n'écrase pas un fichier `annotation_20.csv` existant. Si ce fichier vient d'un tirage incomplet, le renommer sous un nom libre avant de relancer la commande.

#### Étape 2 : annoter à la main

```powershell
notepad fiches_lecture.txt
Start-Process annotation_20.csv
```

Pour chaque fiche, comparer le résumé à l'**article** (noms, chiffres, dates, lieux, événements, causes), puis remplir la ligne de même `id` :

| Colonne | Contenu |
|---|---|
| `nb_faits_inventes` | Nombre de faits inventés (`0` s'il n'y en a aucun) |
| `faits_inventes` | Description des erreurs |
| `remarques` | Observations, par exemple « bonne reformulation » |

Un fait inventé est une information absente de l'article ou qui le contredit. Une reformulation fidèle n'en est pas un. Compter chaque fait séparément.

Enregistrer avec `Ctrl + S`, garder le format CSV, puis fermer Excel.

#### Étape 3 : calculer ROUGE (partie 4)

```powershell
python partie4_rouge.py
```

Cette étape fournit les scores à associer aux annotations.

#### Étape 4 : compter les faits inventés

```powershell
python partie5_verification.py compter
```

Le script affiche les résultats et crée `faits_par_methode.csv` et `verification_rouge.csv`. La partie 5 est terminée quand les 20 lignes sont annotées et qu'aucune ligne non remplie n'est signalée. Si les annotations changent ensuite, relancer `compter`, puis la partie 6.

### Partie 6 : limites de ROUGE

```bash
python partie6_limites_rouge.py
```

Crée `exemples_limites_rouge.txt` avec :

- **A.** Trois exemples écrits à la main : paraphrase fidèle, sens inversé, mots en désordre.
- **B.** Des résumés annotés : sans invention avec un faible ROUGE-1, et avec inventions classés par ROUGE-1 décroissant.
- **C.** Des résumés à faible ROUGE-1, à vérifier dans les articles.

Avec les annotations, crée aussi `rouge_vs_faits_inventes.png`.

Rédiger ensuite la discussion à partir d'exemples vérifiés. Un faible score ne prouve pas qu'un résumé est mauvais, ni qu'il est bon. Pour A3, ROUGE-1 vaut 94,1 et non 100, contrairement au terme « maximal » du commentaire généré. 20 annotations ne permettent pas de conclusion générale.

## Problèmes fréquents

| Message | Solution |
|---|---|
| `No module named ...` pour une bibliothèque | Relancer l'installation de `requirements.txt` avec le même Python |
| `model ... not found` | `ollama pull llama3.1:8b` |
| `arguments are required: cmd` | Ajouter `preparer` ou `compter` |
| `annotation_20.csv existe déjà` | Poursuivre l'annotation ; renommer le fichier seulement pour un nouveau tirage |
| `FileNotFoundError` | Lancer la commande depuis le dossier du projet et vérifier les étapes précédentes |

## Résultats : llama3.1:8b, température 0.2

F1 moyen en %, sur 200 articles.

| Méthode | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| lead-3 | 23.21 | 8.58 | 16.62 |
| zero_shot | 20.85 | 7.21 | 14.19 |
| few_shot | **28.63** | **9.75** | **19.99** |
| length | 27.15 | 8.65 | 19.44 |

Sur cet échantillon, `few_shot` obtient les meilleures moyennes pour les trois mesures. `zero_shot` reste sous lead-3. `length` dépasse lead-3, de très peu pour ROUGE-2.
Ces scores mesurent le recouvrement avec la référence, pas l'exactitude des faits.

## Travail restant

- [ ] Comparaison à la température 0.8
- [ ] Vérification manuelle des 20 résumés
- [ ] Discussion des limites de ROUGE
