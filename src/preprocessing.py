"""
Étape 4 : préparation des données (CRISP-DM phase 3).

    python src/preprocessing.py

Entrées : data/raw/lieux_booking.csv, details_booking_*.csv, avis_booking_*.csv, lieux_osm.csv
Sorties : data/processed/avis.csv  (une ligne par avis, nettoyée + variables dérivées)
          data/processed/lieux.csv (une ligne par établissement + agrégats de sentiment)
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CLASSES, FICHIER_AVIS, FICHIER_LIEUX, FICHIER_LIEUX_BRUT, FICHIER_LIEUX_OSM,  # noqa: E402
                    RAW, SEUIL_NEGATIF, SEUIL_POSITIF, VILLES)
from enrich_geo import haversine_km  # noqa: E402

TOP_PAYS = 15


def detecter_langue(textes):
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
    except ImportError:
        return pd.Series("inconnue", index=textes.index)

    def f(t):
        try:
            return detect(t) if isinstance(t, str) and len(t) >= 15 else "inconnue"
        except Exception:
            return "inconnue"
    return textes.map(f)


def sentiment(note, echelle=10):
    n = note * 10 / echelle            # TripAdvisor (sur 5) ou autre source ramenée sur 10
    if n < SEUIL_NEGATIF:
        return "negatif"
    return "positif" if n >= SEUIL_POSITIF else "neutre"


def saison(mois):
    if pd.isna(mois):
        return "inconnue"
    return {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps",
            6: "été", 7: "été", 8: "été"}.get(int(mois), "automne")


def charger_lieux():
    lieux = pd.read_csv(FICHIER_LIEUX_BRUT)
    det = pd.concat(pd.read_csv(f) for f in glob.glob(str(RAW / "details_booking_*.csv")))
    lieux = lieux.merge(det.drop_duplicates("lieu_id"), on="lieu_id", how="inner")
    if FICHIER_LIEUX_OSM.exists():
        lieux = lieux.merge(pd.read_csv(FICHIER_LIEUX_OSM)[["lieu_id", "quartier"]], on="lieu_id", how="left")
    else:
        lieux["quartier"] = np.nan
    lieux["quartier"] = lieux["quartier"].fillna("Non renseigné")
    for col, cle in [("dist_centre_km", "centre"), ("dist_aeroport_km", "aeroport")]:
        ref = lieux.ville.map(lambda v: VILLES.get(v, {}).get(cle, (np.nan, np.nan)))
        lieux[col] = haversine_km(lieux.lat, lieux.lng, ref.str[0], ref.str[1]).round(2)
    lieux["etoiles"] = lieux["etoiles"].fillna(0)
    return lieux


def charger_avis(lieux):
    avis = pd.concat(pd.read_csv(f) for f in glob.glob(str(RAW / "avis_*.csv")))
    n0 = len(avis)
    avis = avis.drop_duplicates("avis_id")
    avis = avis[avis.lieu_id.isin(lieux.lieu_id)]
    avis = avis.dropna(subset=["note"])
    for c in ["titre", "texte_positif", "texte_negatif"]:
        avis[c] = avis[c].fillna("").astype(str).str.strip()
    avis = avis[(avis.texte_positif + avis.texte_negatif).str.len() > 0]   # avis sans texte : inutilisables
    print(f"Avis : {n0} bruts -> {len(avis)} après doublons / notes manquantes / sans texte")

    avis["sentiment"] = [sentiment(n, e) for n, e in zip(avis.note, avis.echelle.fillna(10))]
    avis["note_10"] = avis.note * 10 / avis.echelle.fillna(10)
    avis["texte"] = (avis.titre + ". " + avis.texte_positif + " " + avis.texte_negatif).str.strip()
    avis["langue"] = detecter_langue(avis.texte_positif.where(avis.texte_positif.str.len() > 0, avis.texte_negatif))
    avis["len_pos"] = avis.texte_positif.str.split().str.len()
    avis["len_neg"] = avis.texte_negatif.str.split().str.len()
    d = pd.to_datetime(avis.mois_sejour, format="%Y-%m", errors="coerce")
    avis["mois"] = d.dt.month
    avis["saison"] = avis.mois.map(saison)
    avis["date_avis"] = pd.to_datetime(avis.date_avis, errors="coerce")
    avis["type_voyageur"] = avis.type_voyageur.fillna("Inconnu")
    top = avis.pays_client.value_counts().index[:TOP_PAYS]
    avis["pays_groupe"] = avis.pays_client.where(avis.pays_client.isin(top), "Autre").fillna("Autre")
    avis["nb_nuits"] = avis.nb_nuits.clip(upper=30)
    cols_lieu = ["lieu_id", "nom", "type_lieu", "quartier", "etoiles", "prix_nuit_mad",
                 "dist_centre_km", "dist_aeroport_km", "lat", "lng"]
    return avis.merge(lieux[cols_lieu], on="lieu_id", how="left")


def agreger_lieux(lieux, avis):
    s = avis.sentiment.map({"negatif": -1, "neutre": 0, "positif": 1})
    agg = (avis.assign(s=s).groupby("lieu_id")
           .agg(nb_avis_collectes=("avis_id", "count"), note_moyenne=("note_10", "mean"),
                score_sentiment=("s", "mean"), part_negatif=("s", lambda x: (x == -1).mean()))
           .round(3).reset_index())
    return lieux.merge(agg, on="lieu_id", how="left")


if __name__ == "__main__":
    lieux = charger_lieux()
    avis = charger_avis(lieux)
    lieux = agreger_lieux(lieux, avis)
    avis.to_csv(FICHIER_AVIS, index=False, encoding="utf-8-sig")
    lieux.to_csv(FICHIER_LIEUX, index=False, encoding="utf-8-sig")
    print(f"\n{len(avis)} avis, {len(lieux)} établissements -> {FICHIER_AVIS.parent}")
    print("\nRépartition du sentiment :\n", avis.sentiment.value_counts(normalize=True).reindex(CLASSES).round(3))
    print("\nAvis par ville :\n", avis.ville.value_counts())
    print("\nLangues :\n", avis.langue.value_counts().head(8))
    print("\nValeurs manquantes (%) :\n", (avis.isna().mean() * 100).round(1)[lambda x: x > 0])
