"""
Étape 1 de la collecte : liste des établissements Booking par ville.

    python src/scraping/booking_lieux.py --villes Marrakech Fès Agadir --max 150

Sortie : data/raw/lieux_booking.csv (une ligne par établissement, sans doublon).
Sélecteurs vérifiés le 10/12/2026 sur booking.com (data-testid="property-card", "title-link",
"title", "rating-stars", "review-score", "distance", "price-and-discounted-price").
"""
import argparse
import re
import datetime as dt
import sys
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FICHIER_LIEUX_BRUT, VILLES  # noqa: E402
from scraping.commun import fermer_popups, h, nombre_fr, pause, propre, type_de_lieu  # noqa: E402

JS_CARTES = """
() => [...document.querySelectorAll('[data-testid="property-card"]')].map(c => {
  const q = s => c.querySelector(s);
  const t = s => (q(s)?.textContent || '').trim();
  const etoiles = q('[data-testid="rating-stars"], [data-testid="rating-squares"], [data-testid="rating-circles"]');
  return {
    url: (q('a[data-testid="title-link"]')?.href || '').split('?')[0],
    nom: t('[data-testid="title"]'),
    etoiles: etoiles ? etoiles.children.length : null,
    score_txt: t('[data-testid="review-score"]'),
    distance_txt: t('[data-testid="distance"]'),
    prix_txt: t('[data-testid="price-and-discounted-price"]'),
  };
})
"""


# Booking ignore désormais le paramètre "offset" (vérifié le 10/12/2026) : on multiplie les
# recherches (ville + quartiers) et les ordres de tri, on fait défiler la page et on clique sur
# "Charger plus de résultats" ; les doublons sont supprimés grâce à l'URL.
REQUETES = {
    "Marrakech": ["Marrakech", "Médina, Marrakech", "Guéliz, Marrakech", "Hivernage, Marrakech",
                  "Palmeraie, Marrakech", "Agdal, Marrakech", "Kasbah, Marrakech"],
    "Fès": ["Fes", "Médina de Fès", "Fès el-Bali", "Ville Nouvelle, Fès", "Fès Jdid"],
    "Agadir": ["Agadir", "Secteur touristique, Agadir", "Founty, Agadir", "Talborjt, Agadir",
               "Marina d'Agadir", "Taghazout"],
}
ORDRES = ["popularity", "review_score_and_price", "bayesian_review_score", "price"]


def url_recherche(requete, checkin, ordre):
    checkout = checkin + dt.timedelta(days=1)
    return (f"https://www.booking.com/searchresults.fr.html?ss={quote(requete)}&lang=fr&selected_currency=MAD"
            f"&checkin={checkin}&checkout={checkout}&group_adults=2&no_rooms=1&group_children=0&order={ordre}")


def prix(txt):
    """Dernier montant affiché (le prix réduit s'il y a un prix barré) : 'MAD 1 200 MAD 980' -> 980."""
    montants = re.findall(r"\d[\d\s\u202f]*", txt or "")
    return float(re.sub(r"\D", "", montants[-1])) if montants else None


def parse_carte(c, ville):
    s = c["score_txt"]
    m = re.search(r"note de\s*(\d{1,2}(?:[.,]\d)?)", s)        # "9,09,0" -> 9.0 ; "1010" -> 10
    note = float(m.group(1).replace(",", ".")) if m else None
    m = re.search(r"([\d\s ]+)\s*(?:expériences|commentaires)", s)
    nb_avis = nombre_fr(m.group(1)) if m else None
    return {
        "lieu_id": h(c["url"], 10),
        "url": c["url"],
        "nom": propre(c["nom"]),
        "ville": ville,
        "type_lieu": type_de_lieu(c["nom"]),
        "etoiles": c["etoiles"],
        "note_globale": note,
        "nb_avis_total": nb_avis,
        "distance_centre_txt": propre(c["distance_txt"]),
        "prix_nuit_mad": prix(c["prix_txt"]),
    }


def charger_tout(page, max_clics=15):
    """Fait défiler la page et clique sur « Charger plus de résultats » tant que de nouvelles cartes arrivent."""
    n_avant = -1
    for _ in range(max_clics):
        for _ in range(5):
            page.mouse.wheel(0, 4000)
            pause(0.7)
        try:
            page.get_by_role("button", name=re.compile("Charger plus de résultats|Load more results", re.I)
                             ).first.click(timeout=2500)
            pause(2.5)
        except Exception:
            pass
        n = page.locator('[data-testid="property-card"]').count()
        if n == n_avant:
            break
        n_avant = n


def collecter_ville(page, ville, maximum):
    checkin = dt.date.today() + dt.timedelta(days=30)
    vus, lignes = set(), []
    for requete in REQUETES.get(ville, [VILLES[ville]["recherche"]]):
        for ordre in ORDRES:
            if len(lignes) >= maximum:
                return lignes[:maximum]
            try:
                page.goto(url_recherche(requete, checkin, ordre), timeout=60000)
                pause(3)
                fermer_popups(page)
                charger_tout(page)
                cartes = page.evaluate(JS_CARTES)
            except Exception as e:
                print(f"  ! {requete} / {ordre} : {e.__class__.__name__}")
                continue
            for c in cartes:
                if c["url"] and c["url"] not in vus:
                    vus.add(c["url"])
                    lignes.append(parse_carte(c, ville))
            print(f"  {ville} [{requete} / {ordre}] : {len(lignes)} établissements")
    return lignes[:maximum]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--villes", nargs="+", default=list(VILLES))
    ap.add_argument("--max", type=int, default=150, help="établissements par ville")
    ap.add_argument("--headless", action="store_true")
    a = ap.parse_args()

    tout = []
    with sync_playwright() as p:
        b = p.chromium.launch(headless=a.headless)
        page = b.new_context(locale="fr-FR", viewport={"width": 1366, "height": 900}).new_page()
        for v in a.villes:
            tout += collecter_ville(page, v, a.max)
        b.close()

    df = pd.DataFrame(tout)
    if FICHIER_LIEUX_BRUT.exists():  # on complète le fichier existant sans doublons
        df = pd.concat([pd.read_csv(FICHIER_LIEUX_BRUT), df]).drop_duplicates("lieu_id", keep="last")
    df.to_csv(FICHIER_LIEUX_BRUT, index=False, encoding="utf-8-sig")
    print(f"\n{len(df)} établissements -> {FICHIER_LIEUX_BRUT}")
    print(df.groupby("ville")[["nb_avis_total"]].agg(["count", "sum"]))
