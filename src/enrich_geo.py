"""
Étape 3 : enrichissement géographique avec OpenStreetMap (2e source de données).

    python src/enrich_geo.py

- Quartier de chaque établissement par géocodage inverse Nominatim (geopy, 1 requête/s,
  conformément à la politique d'usage de Nominatim). Résultats mis en cache dans
  data/raw/lieux_osm.csv : une relance ne refait que les établissements manquants.
- Distances (km) au centre touristique de la ville et à l'aéroport (formule de Haversine).
"""
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FICHIER_LIEUX_OSM, RAW  # noqa: E402

CLES_QUARTIER = ["neighbourhood", "quarter", "suburb", "city_district", "hamlet", "village", "town"]


def quartier_osm(adresse_osm):
    for k in CLES_QUARTIER:
        if adresse_osm.get(k):
            return adresse_osm[k]
    return None


def main():
    from geopy.geocoders import Nominatim

    fichiers = glob.glob(str(RAW / "details_booking_*.csv"))
    if not fichiers:
        sys.exit("Aucun fichier details_booking_*.csv : lancez d'abord booking_avis.py")
    det = pd.concat(pd.read_csv(f) for f in fichiers).drop_duplicates("lieu_id").dropna(subset=["lat", "lng"])
    cache = pd.read_csv(FICHIER_LIEUX_OSM) if FICHIER_LIEUX_OSM.exists() else pd.DataFrame(columns=["lieu_id"])
    a_faire = det[~det.lieu_id.isin(cache.lieu_id)]
    print(f"{len(a_faire)} établissements à géocoder (~{len(a_faire)} s)")

    geo = Nominatim(user_agent="ehtp-capstone-avis-touristiques")
    lignes = []
    for i, r in enumerate(a_faire.itertuples(), 1):
        try:
            loc = geo.reverse((r.lat, r.lng), language="fr", zoom=16, timeout=10)
            adr = loc.raw.get("address", {}) if loc else {}
            lignes.append({"lieu_id": r.lieu_id, "quartier": quartier_osm(adr),
                           "quartier_osm_brut": ";".join(f"{k}={adr[k]}" for k in CLES_QUARTIER if k in adr)})
        except Exception as e:
            print("  !", r.lieu_id, e.__class__.__name__)
        time.sleep(1.1)
        if i % 50 == 0:
            print(f"  {i}/{len(a_faire)}")
            pd.concat([cache, pd.DataFrame(lignes)]).to_csv(FICHIER_LIEUX_OSM, index=False, encoding="utf-8-sig")
    pd.concat([cache, pd.DataFrame(lignes)]).to_csv(FICHIER_LIEUX_OSM, index=False, encoding="utf-8-sig")
    print("Terminé ->", FICHIER_LIEUX_OSM)


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


if __name__ == "__main__":
    main()
