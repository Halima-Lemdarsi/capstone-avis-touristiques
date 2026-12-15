"""Paramètres communs du projet (chemins, villes, repères géographiques, seuils)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "report" / "figures"
for d in (RAW, PROCESSED, MODELS, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

# Villes du sujet : nom utilisé dans la recherche Booking + repères pour les distances
VILLES = {
    "Marrakech": {"recherche": "Marrakech", "centre": (31.6258, -7.9891), "aeroport": (31.6069, -8.0363),
                  "centre_nom": "Place Jemaa el-Fna"},
    "Fès": {"recherche": "Fes", "centre": (34.0617, -4.9836), "aeroport": (33.9273, -4.9780),
            "centre_nom": "Bab Boujloud (médina)"},
    "Agadir": {"recherche": "Agadir", "centre": (30.4170, -9.6050), "aeroport": (30.3250, -9.4131),
               "centre_nom": "Corniche / plage d'Agadir"},
}

# Sentiment déduit de la note Booking (sur 10)
SEUIL_NEGATIF = 6.0   # note < 6        -> négatif
SEUIL_POSITIF = 8.0   # note >= 8       -> positif ; entre les deux -> neutre
CLASSES = ["negatif", "neutre", "positif"]

FICHIER_LIEUX_BRUT = RAW / "lieux_booking.csv"
FICHIER_AVIS_BRUT = RAW / "avis_booking.csv"
FICHIER_LIEUX_OSM = RAW / "lieux_osm.csv"
FICHIER_AVIS = PROCESSED / "avis.csv"
FICHIER_LIEUX = PROCESSED / "lieux.csv"
