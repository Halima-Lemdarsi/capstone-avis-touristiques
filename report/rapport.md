# Avis touristiques et recommandation de lieux — Marrakech, Fès, Agadir

**Capstone Project Data Science — EHTP, 2e année GIS — Sujet n° 7**
Équipe : *Halima Lemdarsi et Omar Bensalah* · Date : 15/12/2026
Dépôt GitHub : [https://github.com/VOTRE-COMPTE/capstone-avis-touristiques](https://github.com/Halima-Lemdarsi/capstone-avis-touristiques) · **Application déployée : [https://VOTRE-APP.streamlit.app](https://capstone-avis-touristiques.streamlit.app/)**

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
| A – Sentiment | `sentiment` | déduit de la note Booking (/10) : négatif si note < 6, neutre entre 6 et 8, positif si ≥ 8 |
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
- **32,770 avis** sur **409 établissements**, publiés entre le
  13/12/2023 et le 13/12/2026.
- Types d'établissements : riad (170), hôtel (145), maison d'hôtes (42), appartement (35), auberge (10), villa (7).

| ville     |   avis |   lieux |   note_moyenne |
|:----------|-------:|--------:|---------------:|
| Agadir    |   7116 |     119 |           8.46 |
| Fès       |  11857 |     145 |           9.08 |
| Marrakech |  13797 |     142 |           9.07 |

Répartition du sentiment : négatif **3.9%**, neutre **9.3%**, positif
**86.8%** → classes **déséquilibrées**, ce qui oriente le choix des métriques (§ 5).

![Distributions](figures/EDA_distributions.png)
![Sentiment par ville et par type de voyageur](figures/EDA_ville_voyageur.png)

Valeurs manquantes (%) : pays_client 0.0, type_voyageur 0.0, nb_nuits 0.0, mois_sejour 0.0, prix_nuit_mad 0.0, quartier 3.9.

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
« positif » donnerait déjà 87%). On retient le **F1 macro** (moyenne non pondérée des F1 des trois
classes, qui donne autant de poids aux avis négatifs, les plus utiles) et l'**exactitude équilibrée**. Pour la note :
**MAE** (erreur moyenne en points, facile à interpréter), **RMSE** (pénalise les grosses erreurs) et **R²**.

### 5.1 Sentiment — validation croisée
|                          | F1 macro      |   Exactitude équilibrée |   Exactitude |   Temps (s) |
|:-------------------------|:--------------|------------------------:|-------------:|------------:|
| Régression logistique    | 0.789 ± 0.003 |                   0.803 |        0.922 |        61.5 |
| SVM linéaire             | 0.791 ± 0.005 |                   0.769 |        0.929 |        40.4 |
| Naive Bayes (complément) | 0.680 ± 0.005 |                   0.777 |        0.842 |        25.5 |
| XGBoost                  | 0.786 ± 0.004 |                   0.834 |        0.917 |      2020.9 |

Meilleur modèle : **SVM linéaire** — sur le jeu de test : F1 macro **0.794**,
exactitude équilibrée **0.780**.

|         |   Précision |   Rappel |    F1 |   Effectif |
|:--------|------------:|---------:|------:|-----------:|
| negatif |       0.809 |    0.695 | 0.748 |        256 |
| neutre  |       0.657 |    0.675 | 0.666 |        610 |
| positif |       0.966 |    0.969 | 0.968 |       5688 |

![Comparaison](figures/A_comparaison_modeles.png)
![Matrice de confusion](figures/A_matrice_confusion.png)

**Interprétation.** Les coefficients de la régression logistique et les valeurs SHAP de XGBoost montrent quels mots
et quelles variables pèsent dans la décision ([+] = mot de la partie positive, [-] = mot de la partie négative).
La classe neutre est la plus difficile : un avis à 7/10 contient souvent les mêmes éloges qu'un avis à 9/10.

![Coefficients](figures/A_coefficients_logreg.png)
![SHAP négatif](figures/A_shap_negatif.png)

### 5.2 Note prédite — validation croisée
|                     |    MAE |   RMSE |      R2 |
|:--------------------|-------:|-------:|--------:|
| Référence (moyenne) | 1.1341 | 1.5903 | -0.0001 |
| Ridge               | 0.7937 | 1.2263 |  0.4053 |
| Forêt aléatoire     | 0.792  | 1.2286 |  0.4031 |
| XGBoost             | 0.7964 | 1.2366 |  0.3954 |

Meilleur modèle : **Ridge** — test : MAE **0.772**,
RMSE **1.178**, R² **0.424**.

![Comparaison](figures/B_comparaison_modeles.png)
![SHAP note](figures/B_shap_note.png)

**Interprétation.** Le R² reste modéré : une part importante de la note dépend de l'expérience personnelle du séjour,
que des variables de contexte ne peuvent pas capter. Le modèle reste utile pour **classer** les établissements pour
un profil donné, ce qui est le besoin de la recommandation.

## 6. Déploiement
Application **Streamlit** (`app/app.py`), déployée sur Streamlit Community Cloud : **https://VOTRE-APP.streamlit.app**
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
