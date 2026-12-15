"""
Étape 6 : génère le rapport final report/rapport.md avec les vrais chiffres du projet
(statistiques des données, résultats des modèles, figures).

    python src/rapport.py

À lancer après preprocessing.py et train.py. Pour un Word/PDF : pandoc report/rapport.md -o report/rapport.docx
"""
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CLASSES, FICHIER_AVIS, FICHIER_LIEUX, FIGURES, MODELS, ROOT, SEUIL_NEGATIF,  # noqa: E402
                    SEUIL_POSITIF)

LIEN_APP = "https://VOTRE-APP.streamlit.app"      # <- à remplacer après le déploiement
LIEN_GITHUB = "https://github.com/VOTRE-COMPTE/capstone-avis-touristiques"   # <- à remplacer


def figures_eda(avis, lieux):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    avis.sentiment.value_counts().reindex(CLASSES).plot.bar(ax=ax[0], color=["#c0392b", "#f39c12", "#27ae60"])
    ax[0].set_title("Classes de sentiment"); ax[0].set_xlabel("")
    avis.note_10.plot.hist(bins=19, ax=ax[1], color="#2c7fb8"); ax[1].set_title("Distribution des notes (/10)")
    avis.langue.value_counts().head(8).plot.bar(ax=ax[2], color="#7f8c8d"); ax[2].set_title("Langues détectées")
    plt.tight_layout(); plt.savefig(FIGURES / "EDA_distributions.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    pd.crosstab(avis.ville, avis.sentiment, normalize="index")[CLASSES].plot.barh(
        stacked=True, ax=ax[0], color=["#c0392b", "#f39c12", "#27ae60"]); ax[0].set_title("Sentiment par ville")
    avis.groupby("type_voyageur").note_10.mean().sort_values().plot.barh(ax=ax[1], color="#2c7fb8")
    ax[1].set_title("Note moyenne par type de voyageur"); ax[1].set_xlim(left=6)
    plt.tight_layout(); plt.savefig(FIGURES / "EDA_ville_voyageur.png", dpi=150); plt.close()


def tableau(df):
    try:
        return df.to_markdown()
    except ImportError:          # tabulate absent
        return "```\n" + df.to_string() + "\n```"


def main():
    avis = pd.read_csv(FICHIER_AVIS, parse_dates=["date_avis"])
    lieux = pd.read_csv(FICHIER_LIEUX)
    met = json.loads((MODELS / "metriques.json").read_text())
    figures_eda(avis, lieux)

    rep = avis.sentiment.value_counts(normalize=True).reindex(CLASSES)
    par_ville = (avis.groupby("ville").agg(avis=("avis_id", "count"), lieux=("lieu_id", "nunique"),
                                           note_moyenne=("note_10", "mean")).round(2))
    types = lieux.type_lieu.value_counts()
    cv_a = pd.DataFrame({k: {"F1 macro": f"{v['f1_macro'][0]:.3f} ± {v['f1_macro'][1]:.3f}",
                             "Exactitude équilibrée": f"{v['balanced_accuracy'][0]:.3f}",
                             "Exactitude": f"{v['accuracy'][0]:.3f}", "Temps (s)": v["temps_s"]}
                         for k, v in met["A"]["cv"].items()}).T
    cv_b = pd.DataFrame(met["B"]["cv"]).T[["MAE", "RMSE", "R2"]]
    rap = met["A"]["test"]["rapport"]
    test_a = pd.DataFrame({c: {"Précision": round(rap[c]["precision"], 3), "Rappel": round(rap[c]["recall"], 3),
                               "F1": round(rap[c]["f1-score"], 3), "Effectif": int(rap[c]["support"])}
                           for c in CLASSES}).T
    manq = (avis[["pays_client", "type_voyageur", "nb_nuits", "mois_sejour", "prix_nuit_mad", "quartier"]]
            .replace({"Inconnu": None, "Non renseigné": None}).isna().mean() * 100).round(1)

    md = f"""# Avis touristiques et recommandation de lieux — Marrakech, Fès, Agadir

**Capstone Project Data Science — EHTP, 2e année GIS — Sujet n° 7**
Équipe : *[noms des membres]* · Date : {date.today():%d/%m/%Y}
Dépôt GitHub : {LIEN_GITHUB} · **Application déployée : {LIEN_APP}**

---

## 1. Note de cadrage (compréhension du métier)

**Contexte.** Le tourisme est l'un des premiers secteurs de l'économie marocaine. Marrakech, Fès et Agadir
concentrent une grande part des nuitées, et les voyageurs choisissent de plus en plus leur hébergement à partir des
avis en ligne. Ces avis, très nombreux, multilingues et non structurés, sont difficiles à exploiter à la main.

**Problématique.** Comment transformer des dizaines de milliers d'avis en ligne en information exploitable pour
(1) mesurer automatiquement la satisfaction des visiteurs, lieu par lieu et quartier par quartier, et
(2) recommander à un voyageur les établissements qui correspondent le mieux à son profil ?

**Objectifs.**
- Collecter automatiquement les avis et les caractéristiques des établissements (scraping Booking) et les enrichir
  avec des données géographiques (OpenStreetMap).
- Classer le sentiment de chaque avis (négatif / neutre / positif) à partir de son texte.
- Prédire la note qu'un profil de voyageur donnerait à un établissement, pour classer les lieux (recommandation).
- Restituer les résultats dans une application web avec une carte du sentiment.

**Utilisateurs visés.** Voyageurs (choix d'un lieu), gestionnaires d'établissements (points faibles récurrents),
offices du tourisme et collectivités (satisfaction par quartier).

**Cibles (variables à prédire).**

| Tâche | Cible | Définition |
|---|---|---|
| A – Sentiment | `sentiment` | déduit de la note Booking (/10) : négatif si note < {SEUIL_NEGATIF:g}, neutre entre {SEUIL_NEGATIF:g} et {SEUIL_POSITIF:g}, positif si ≥ {SEUIL_POSITIF:g} |
| B – Recommandation | `note_10` | note donnée par le voyageur, sur 10 |

Les seuils suivent l'échelle de Booking (« Bien » commence à 7, « Très bien » à 8, « Fabuleux » à 9) : une note de 6 ou 7
accompagne en général un avis mitigé, d'où la classe neutre.

**Variables retenues.**

| Groupe | Variables | Source |
|---|---|---|
| Texte | titre, texte positif, texte négatif, langue (détectée) | Booking |
| Profil du visiteur | pays, type de voyageur (couple, famille, groupe, seul, affaires), type de chambre, nombre de nuits, mois / saison du séjour | Booking |
| Lieu | nom, type (hôtel, riad, maison d'hôtes…), étoiles, prix par nuit (MAD), coordonnées, adresse | Booking |
| Contexte spatial | quartier, distance au centre touristique, distance à l'aéroport | OpenStreetMap (Nominatim) + calcul |
| Temps | date de publication de l'avis | Booking |

**Critères de succès.** F1 macro du classifieur de sentiment nettement supérieur au hasard (0,33) et à la règle
« toujours positif » ; erreur absolue moyenne (MAE) du modèle de note inférieure à celle de la référence
(prédire la moyenne) ; application déployée avec au moins une carte.

**Contraintes et éthique.** Données publiques, collecte lente (pauses entre les pages) ; **aucun nom de client
conservé** (remplacé par une empreinte anonyme) ; refus des cookies non essentiels.

**Méthode.** CRISP-DM en 6 phases : compréhension du métier, compréhension des données, préparation, modélisation,
évaluation, déploiement.

## 2. Compréhension des données

### 2.1 Collecte automatisée
| Étape | Script | Contenu |
|---|---|---|
| Liste des établissements | `src/scraping/booking_lieux.py` | pages de résultats Booking par ville (nom, étoiles, note globale, nombre d'avis, prix par nuit) |
| Avis + détails des établissements | `src/scraping/booking_avis.py` | jusqu'à 15 pages de 10 avis par établissement, coordonnées GPS, adresse, sous-notes |
| Enrichissement géographique | `src/enrich_geo.py` | quartier par géocodage inverse OpenStreetMap (Nominatim), distances |

Le scraping utilise **Playwright** (navigateur Chromium piloté), car les avis Booking sont chargés en JavaScript.
Les sélecteurs (`data-testid`) ont été vérifiés le 10/12/2026. La collecte reprend automatiquement après une
interruption. **TripAdvisor**, également cité dans le sujet, renvoie une erreur HTTP 403 (protection anti-robots) :
il n'a pas été retenu, et la diversité des sources est assurée par OpenStreetMap. Le code accepte néanmoins une
seconde source (`source`, `echelle` : une note sur 5 est ramenée sur 10).

### 2.2 Description du jeu de données
- **{len(avis):,} avis** sur **{lieux.lieu_id.nunique()} établissements**, publiés entre le
  {avis.date_avis.min():%d/%m/%Y} et le {avis.date_avis.max():%d/%m/%Y}.
- Types d'établissements : {", ".join(f"{k} ({v})" for k, v in types.items())}.

{tableau(par_ville)}

Répartition du sentiment : négatif **{rep['negatif']:.1%}**, neutre **{rep['neutre']:.1%}**, positif
**{rep['positif']:.1%}** → classes **déséquilibrées**, ce qui oriente le choix des métriques (§ 5).

![Distributions](figures/EDA_distributions.png)
![Sentiment par ville et par type de voyageur](figures/EDA_ville_voyageur.png)

Valeurs manquantes (%) : {", ".join(f"{k} {v}" for k, v in manq.items())}.

## 3. Préparation des données (`src/preprocessing.py`)
1. **Dédoublonnage** par identifiant d'avis (empreinte de l'établissement, du client, de la date et du texte).
2. **Suppression** des avis sans note ou sans aucun texte.
3. **Conversion** des dates françaises (« 1er décembre 2026 ») au format ISO ; extraction du mois et de la saison.
4. **Cible** : sentiment déduit de la note (seuils du § 1) ; note ramenée sur 10.
5. **Langue** détectée avec `langdetect` ; longueur (en mots) des parties positive et négative.
6. **Regroupement** des pays rares (au-delà des 15 plus fréquents → « Autre ») ; nombre de nuits plafonné à 30.
7. **Jointure** avec les établissements : type, étoiles, prix, coordonnées, quartier OSM, distances (Haversine).
8. **Agrégats par établissement** : note moyenne, score de sentiment moyen (−1 à +1), part d'avis négatifs.

Le jeu de données structuré est livré dans `data/processed/avis.csv` et `data/processed/lieux.csv`.

## 4. Modélisation (`src/train.py`)

### 4.1 Tâche A — sentiment de l'avis
- **Représentation du texte** : TF-IDF (unigrammes et bigrammes) calculé **séparément** sur la partie positive
  (+ titre) et sur la partie négative de l'avis, car Booking les sépare et un même mot n'y a pas le même sens ;
  plus type de voyageur, langue, ville, type de lieu (encodage one-hot) et longueurs des textes.
- **Modèles comparés** : régression logistique, SVM linéaire, Naive Bayes (complément), XGBoost.
- **Déséquilibre** : pondération des classes (`class_weight="balanced"` ou poids par observation).

### 4.2 Tâche B — note prédite pour la recommandation
- **Variables** : ville, type de lieu, étoiles, prix, distances, quartier et établissement (encodage par la cible
  avec validation croisée interne, pour éviter les fuites), profil du voyageur (type, pays, saison, nuits).
- Les sous-notes et la note globale de l'établissement sont **exclues** : elles sont calculées à partir des avis
  eux-mêmes (fuite de la cible).
- **Modèles comparés** : référence (moyenne), Ridge, forêt aléatoire, XGBoost.
- **Recommandation** : pour un profil donné, on prédit la note de chaque établissement de la ville et on les classe.

## 5. Évaluation

**Protocole.** Séparation 80 % entraînement / 20 % test (stratifiée pour la tâche A), **validation croisée à
5 plis** sur la partie entraînement pour comparer les modèles, puis évaluation unique du meilleur sur le test.

**Choix des métriques.** Les classes sont déséquilibrées : l'exactitude serait trompeuse (prédire toujours
« positif » donnerait déjà {rep['positif']:.0%}). On retient le **F1 macro** (moyenne non pondérée des F1 des trois
classes, qui donne autant de poids aux avis négatifs, les plus utiles) et l'**exactitude équilibrée**. Pour la note :
**MAE** (erreur moyenne en points, facile à interpréter), **RMSE** (pénalise les grosses erreurs) et **R²**.

### 5.1 Sentiment — validation croisée
{tableau(cv_a)}

Meilleur modèle : **{met['A']['meilleur']}** — sur le jeu de test : F1 macro **{met['A']['test']['f1_macro']:.3f}**,
exactitude équilibrée **{met['A']['test']['balanced_accuracy']:.3f}**.

{tableau(test_a)}

![Comparaison](figures/A_comparaison_modeles.png)
![Matrice de confusion](figures/A_matrice_confusion.png)

**Interprétation.** Les coefficients de la régression logistique et les valeurs SHAP de XGBoost montrent quels mots
et quelles variables pèsent dans la décision ([+] = mot de la partie positive, [-] = mot de la partie négative).
La classe neutre est la plus difficile : un avis à 7/10 contient souvent les mêmes éloges qu'un avis à 9/10.

![Coefficients](figures/A_coefficients_logreg.png)
![SHAP négatif](figures/A_shap_negatif.png)

### 5.2 Note prédite — validation croisée
{tableau(cv_b)}

Meilleur modèle : **{met['B']['meilleur']}** — test : MAE **{met['B']['test']['MAE']:.3f}**,
RMSE **{met['B']['test']['RMSE']:.3f}**, R² **{met['B']['test']['R2']:.3f}**.

![Comparaison](figures/B_comparaison_modeles.png)
![SHAP note](figures/B_shap_note.png)

**Interprétation.** Le R² reste modéré : une part importante de la note dépend de l'expérience personnelle du séjour,
que des variables de contexte ne peuvent pas capter. Le modèle reste utile pour **classer** les établissements pour
un profil donné, ce qui est le besoin de la recommandation.

## 6. Déploiement
Application **Streamlit** (`app/app.py`), déployée sur Streamlit Community Cloud : **{LIEN_APP}**
1. **Carte du sentiment** : établissements colorés selon leur score de sentiment moyen, couche de satisfaction
   moyenne par quartier, graphique des quartiers.
2. **Recommandation** : choix de la ville, du profil, de la saison et du budget → 10 meilleurs lieux et leur carte.
3. **Analyse d'un avis** : prédiction du sentiment d'un texte saisi.
4. **Données & modèles** : statistiques, comparaison des modèles, figures d'interprétation.

## 7. Limites et perspectives
- Une seule plateforme d'avis (Booking) : pas de restaurants ni de sites touristiques ; TripAdvisor bloque le scraping.
- Sentiment déduit de la note, pas annoté à la main : un avis noté 8 peut contenir des critiques fortes.
- Avis en darija et en arabe peu nombreux ; un modèle multilingue (type CamemBERT / XLM-R) améliorerait le texte.
- Quartiers issus d'OpenStreetMap, parfois imprécis ou manquants.
- Perspectives : analyse par thème (propreté, accueil, restauration), mise à jour automatique périodique des données.
"""
    (ROOT / "report" / "rapport.md").write_text(md, encoding="utf-8")
    print("Rapport généré :", ROOT / "report" / "rapport.md")


if __name__ == "__main__":
    main()
