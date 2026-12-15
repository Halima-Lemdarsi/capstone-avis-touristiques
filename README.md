# capstone-avis-touristiques

**Capstone Project Data Science — EHTP 2e année GIS — Sujet 7 : Avis touristiques et recommandation de lieux
(Marrakech, Fès, Agadir)**

🔗 **Application déployée :[https://capstone-avis-touristiques.streamlit.app/](https://capstone-avis-touristiques.streamlit.app/)**
📄 **Rapport : [report/rapport.md](report/rapport.md)** (note de cadrage + phases CRISP-DM)

Analyse du sentiment de dizaines de milliers d'avis Booking et recommandation d'établissements selon le profil du
voyageur, avec une carte du sentiment par lieu et par quartier.

| Phase CRISP-DM | Où |
|---|---|
| 1. Compréhension du métier | `report/rapport.md` § 1 (note de cadrage) |
| 2. Compréhension des données | `src/scraping/`, `src/enrich_geo.py`, `notebooks/exploration.ipynb` |
| 3. Préparation | `src/preprocessing.py` → `data/processed/` |
| 4. Modélisation | `src/train.py` (4 modèles de sentiment + 3 modèles de note, validation croisée 5 plis) |
| 5. Évaluation | `models/metriques.json`, `report/figures/` (matrice de confusion, SHAP, coefficients) |
| 6. Déploiement | `app/app.py` (Streamlit + Folium) |

## Structure
```
app/app.py                     application Streamlit (4 onglets, cartes Folium)
data/raw/                      données brutes du scraping
data/processed/avis.csv        jeu de données structuré (1 ligne = 1 avis)
data/processed/lieux.csv       1 ligne = 1 établissement (+ coordonnées, quartier, agrégats)
models/                        modèles entraînés (.joblib) et métriques
notebooks/exploration.ipynb    analyse exploratoire
report/rapport.md, figures/    rapport final généré automatiquement
src/config.py                  paramètres (villes, seuils, chemins)
src/scraping/booking_lieux.py  collecte 1 : établissements par ville
src/scraping/booking_avis.py   collecte 2 : avis + coordonnées de chaque établissement
src/enrich_geo.py              quartiers OpenStreetMap (Nominatim) + distances
src/preprocessing.py           nettoyage, langue, cible, variables dérivées
src/train.py                   modèles, validation croisée, SHAP
src/rapport.py                 génère report/rapport.md avec les vrais chiffres
```

## Exécution (dans l'ordre)
```bash
pip install -r requirements.txt
playwright install chromium

# 1. Établissements :
python src/scraping/booking_lieux.py --villes Marrakech Fès Agadir --max 150

# 2. Avis : 
python src/scraping/booking_avis.py --ville Marrakech --pages 15
python src/scraping/booking_avis.py --ville Fès --pages 15
python src/scraping/booking_avis.py --ville Agadir --pages 15

# 3. Quartiers OpenStreetMap :
python src/enrich_geo.py

# 4. Préparation, modèles, rapport :
python src/preprocessing.py
python src/train.py              # ou --rapide pour un test sur 8 000 avis
python src/rapport.py

# 5. Application :
streamlit run app/app.py
```
Objectif du sujet : 30 000 à 50 000 avis. 150 établissements × 3 villes × 15 pages de 10 avis donnent au maximum
67 500 avis (moins en pratique, car beaucoup d'établissements ont moins de 150 avis). Augmentez `--max` ou `--pages`
si besoin.

## Déploiement (Streamlit Community Cloud, gratuit)
1. Poussez le dépôt sur GitHub **avec** `data/processed/`, `models/` et `report/figures/`.
2. Sur https://share.streamlit.io → *New app* → choisissez le dépôt, branche `main`, fichier `app/app.py`.
3. Copiez l'URL obtenue dans ce README et dans `src/rapport.py` (`LIEN_APP`), puis relancez `python src/rapport.py`.

Si la version de scikit-learn du serveur diffère de la vôtre, l'application réentraîne automatiquement les modèles
au démarrage (régression logistique + Ridge, moins d'une minute).

## Sources et éthique
- **Booking.com** (avis publics, scraping Playwright, pauses entre les pages). Sélecteurs vérifiés le 10/12/2026.
- **OpenStreetMap / Nominatim** (quartiers ; 1 requête par seconde, conformément à sa politique d'usage).
- TripAdvisor bloque la collecte automatisée (page « Accès temporairement restreint ») : source non utilisée, donc le périmètre se limite aux hébergements de Booking (pas de restaurants ni de sites).
- Les noms des clients ne sont **jamais stockés** (remplacés par une empreinte anonyme).
