"""Fonctions partagées par les scrapers Booking (Playwright)."""
import hashlib
import re
import time

MOIS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
        "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
        "décembre": 12, "decembre": 12}


def propre(t):
    return re.sub(r"\s+", " ", (t or "").replace("\xa0", " ")).strip()


def h(txt, n=12):
    return hashlib.md5(str(txt).encode("utf-8")).hexdigest()[:n]


def nombre_fr(txt):
    """'7,9' -> 7.9 ; '1 234' -> 1234.0 ; None si rien."""
    if not txt:
        return None
    m = re.search(r"\d[\d\s ]*(?:[.,]\d+)?", txt)
    if not m:
        return None
    return float(re.sub(r"[\s ]", "", m.group(0)).replace(",", "."))


def date_fr_vers_iso(txt):
    """'1er décembre 2026' -> '2026-12-01' ; 'novembre 2026' -> '2026-11-01'."""
    if not txt:
        return None
    m = re.search(r"(?:(\d{1,2})(?:er)?\s+)?([a-zéèûô]+)\s+(\d{4})", txt.lower())
    if not m or m.group(2) not in MOIS:
        return None
    jour = int(m.group(1)) if m.group(1) else 1
    return f"{m.group(3)}-{MOIS[m.group(2)]:02d}-{jour:02d}"


def type_de_lieu(nom):
    n = (nom or "").lower()
    if "riad" in n:
        return "riad"
    if re.search(r"\bdar\b|maison d|guest ?house|kasbah", n):
        return "maison d'hôtes"
    if re.search(r"appart|apartment|résidence|residence|studio|flat", n):
        return "appartement"
    if re.search(r"villa", n):
        return "villa"
    if re.search(r"auberge|hostel", n):
        return "auberge"
    return "hôtel"


def fermer_popups(page):
    """Refuse les cookies non essentiels et ferme la pop-up de connexion si elles apparaissent."""
    for nom in ["Refuser", "Tout refuser", "Decline"]:
        try:
            page.get_by_role("button", name=re.compile(f"^{nom}", re.I)).first.click(timeout=2000)
            break
        except Exception:
            pass
    try:
        page.locator('button[aria-label*="Ignorer les infos"], button[aria-label*="Dismiss sign"]').first.click(timeout=1500)
    except Exception:
        pass


def pause(s):
    time.sleep(s)
