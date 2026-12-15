"""
Étape 2 de la collecte : avis de chaque établissement listé dans data/raw/lieux_booking.csv.

    python src/scraping/booking_avis.py --ville Marrakech --pages 15
    (lancer les 3 villes dans 3 terminaux en parallèle pour aller plus vite)

Sorties (une paire de fichiers par ville, la reprise après interruption est automatique) :
    data/raw/avis_booking_<ville>.csv    une ligne par avis
    data/raw/details_booking_<ville>.csv coordonnées, adresse et sous-notes de chaque établissement

Sélecteurs vérifiés le 10/12/2026 : review-card, review-avatar, review-room-name,
review-num-nights, review-stay-date, review-traveler-type, review-date, review-title,
review-score, review-positive-text, review-negative-text, review-partner-reply,
bouton aria-label="Page suivante", attribut data-atlas-latlng, review-subscore.
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FICHIER_LIEUX_BRUT, RAW  # noqa: E402
from scraping.commun import date_fr_vers_iso, fermer_popups, h, nombre_fr, pause, propre  # noqa: E402

# Lecture d'une page d'avis en un seul appel JavaScript (rapide). textContent fonctionne
# même si la fenêtre est masquée ; les feuilles de l'avatar donnent [initiale?, prénom, pays].
JS_AVIS = """
() => [...document.querySelectorAll('[data-testid="review-card"]')].map(c => {
  const t = s => { const e = c.querySelector(`[data-testid="${s}"]`); return e ? e.textContent.trim() : null; };
  const av = c.querySelector('[data-testid="review-avatar"]');
  const feuilles = av ? [...av.querySelectorAll('*')].filter(x => !x.children.length && x.textContent.trim())
                          .map(x => x.textContent.trim()) : [];
  return {
    avatar: feuilles, chambre: t('review-room-name'), nuits: t('review-num-nights'),
    sejour: t('review-stay-date'), voyageur: t('review-traveler-type'), date: t('review-date'),
    titre: t('review-title'), score: t('review-score'), pos: t('review-positive-text'),
    neg: t('review-negative-text'), reponse: !!c.querySelector('[data-testid="review-partner-reply"]'),
  };
})
"""

JS_DETAILS = """
() => {
  const ll = document.querySelector('[data-atlas-latlng]')?.getAttribute('data-atlas-latlng');
  const adr = document.querySelector('[data-testid="PropertyHeaderAddressDesktop-wrapper"]')?.textContent || '';
  const subs = {};
  document.querySelectorAll('[data-testid="review-subscore"]').forEach(e => {
    const m = e.textContent.match(/^([^,]+),\\s*([\\d,]+)/); if (m) subs[m[1].trim()] = m[2];
  });
  return {latlng: ll, adresse: adr, sous_notes: subs,
          score: document.querySelector('[data-testid="review-score-component"]')?.textContent || ''};
}
"""

SOUS_NOTES = {"Personnel": "sn_personnel", "Équipements": "sn_equipements", "Propreté": "sn_proprete",
              "Confort": "sn_confort", "Rapport qualité/prix": "sn_qualite_prix",
              "Situation géographique": "sn_situation", "Connexion Wi-Fi gratuite": "sn_wifi"}


def slug(txt):
    return unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode().lower()


def parse_avis(r, lieu):
    av = r["avatar"]
    prenom = av[-2] if len(av) >= 2 else None
    pays = av[-1] if av else None
    date_txt = re.sub(r"^.*?envoyé le\s*", "", r["date"] or "")
    m = re.search(r"note de\s*(\d{1,2}(?:[.,]\d)?)", r["score"] or "")      # accepte aussi "10"
    m_n = re.search(r"(\d+)\s*nuit", r["nuits"] or "")
    cle = f"{lieu['lieu_id']}|{prenom}|{pays}|{date_txt}|{r['titre']}|{(r['pos'] or '')[:60]}|{(r['neg'] or '')[:60]}"
    return {
        "avis_id": h(cle, 16),
        "source": "booking",
        "lieu_id": lieu["lieu_id"],
        "ville": lieu["ville"],
        "client_hash": h(f"{prenom}|{pays}", 10) if prenom else None,   # pas de nom en clair
        "pays_client": pays,
        "type_voyageur": propre(r["voyageur"]) or None,
        "type_chambre": propre(r["chambre"]) or None,
        "nb_nuits": int(m_n.group(1)) if m_n else None,
        "mois_sejour": (date_fr_vers_iso(r["sejour"]) or "")[:7] or None,
        "date_avis": date_fr_vers_iso(date_txt),
        "note": float(m.group(1).replace(",", ".")) if m else None,
        "echelle": 10,
        "titre": propre(r["titre"]) or None,
        "texte_positif": propre(r["pos"]) or None,
        "texte_negatif": propre(r["neg"]) or None,
        "reponse_etablissement": r["reponse"],
    }


def parse_details(d, lieu):
    lat = lng = None
    if d["latlng"]:
        lat, lng = (float(x) for x in d["latlng"].split(","))
    ligne = {"lieu_id": lieu["lieu_id"], "lat": lat, "lng": lng,
             "adresse": propre(d["adresse"].split("Maroc")[0]) + " Maroc"}
    for k, col in SOUS_NOTES.items():
        ligne[col] = nombre_fr(d["sous_notes"].get(k))
    return ligne


def titre_premier(page):
    return page.evaluate("""() => document.querySelector('[data-testid="review-card"] [data-testid="review-title"]')
                            ?.textContent || ''""")


def page_suivante(page):
    avant = titre_premier(page)
    bouton = page.locator('button[aria-label="Page suivante"]').first
    try:
        if not bouton.count() or bouton.is_disabled():
            return False
        bouton.click(timeout=5000)
        page.wait_for_function(
            """(avant) => (document.querySelector('[data-testid="review-card"] [data-testid="review-title"]')
                          ?.textContent || '') !== avant""", arg=avant, timeout=15000)
        return True
    except Exception:
        return False


def ajouter_csv(lignes, fichier):
    if lignes:
        pd.DataFrame(lignes).to_csv(fichier, mode="a", header=not fichier.exists(), index=False, encoding="utf-8-sig")


def scraper_lieu(page, lieu, pages_max, delai):
    page.goto(lieu["url"] + "#tab-reviews", timeout=60000)
    pause(4)
    fermer_popups(page)
    details = parse_details(page.evaluate(JS_DETAILS), lieu)
    try:
        page.wait_for_selector('[data-testid="review-card"]', timeout=20000)
    except Exception:
        return details, []
    avis = []
    for _ in range(pages_max):
        avis += [parse_avis(r, lieu) for r in page.evaluate(JS_AVIS)]
        if not page_suivante(page):
            break
        pause(delai)
    return details, avis


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ville", required=True)
    ap.add_argument("--pages", type=int, default=15, help="pages de 10 avis par établissement")
    ap.add_argument("--min-avis", type=int, default=20, help="ignore les établissements avec moins d'avis")
    ap.add_argument("--delai", type=float, default=1.5, help="pause (s) entre deux pages")
    ap.add_argument("--headless", action="store_true")
    a = ap.parse_args()

    lieux = pd.read_csv(FICHIER_LIEUX_BRUT)
    lieux = lieux[(lieux.ville == a.ville) & (lieux.nb_avis_total.fillna(0) >= a.min_avis)]
    f_avis = RAW / f"avis_booking_{slug(a.ville)}.csv"
    f_det = RAW / f"details_booking_{slug(a.ville)}.csv"
    faits = set(pd.read_csv(f_det).lieu_id) if f_det.exists() else set()
    a_faire = lieux[~lieux.lieu_id.isin(faits)]
    print(f"{a.ville} : {len(a_faire)} établissements à traiter ({len(faits)} déjà faits)")

    with sync_playwright() as p:
        b = p.chromium.launch(headless=a.headless)
        ctx = b.new_context(locale="fr-FR", viewport={"width": 1366, "height": 900})
        page = ctx.new_page()
        total = 0
        for i, lieu in enumerate(a_faire.to_dict("records"), 1):
            try:
                details, avis = scraper_lieu(page, lieu, a.pages, a.delai)
            except Exception as e:  # une page qui plante ne doit pas arrêter toute la collecte
                print(f"  ! {lieu['nom']} : {e.__class__.__name__}")
                continue
            ajouter_csv(avis, f_avis)
            ajouter_csv([details], f_det)          # écrit après les avis : sert de point de reprise
            total += len(avis)
            print(f"  [{i}/{len(a_faire)}] {lieu['nom'][:45]:45s} {len(avis):4d} avis (total {total})")
        b.close()
