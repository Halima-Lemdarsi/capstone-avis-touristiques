"""
Application Streamlit — Avis touristiques et recommandation de lieux (Marrakech, Fès, Agadir)

    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import CLASSES, FICHIER_AVIS, FICHIER_LIEUX, FIGURES, MODELS, VILLES  # noqa: E402

st.set_page_config(page_title="Avis touristiques Maroc", page_icon="🗺️", layout="wide")
COULEURS = {"negatif": "#c0392b", "neutre": "#f39c12", "positif": "#27ae60"}


# ----------------------------------------------------------------------------- chargement
@st.cache_data
def charger():
    avis = pd.read_csv(FICHIER_AVIS, parse_dates=["date_avis"])
    lieux = pd.read_csv(FICHIER_LIEUX).dropna(subset=["lat", "lng"])
    return avis, lieux


@st.cache_resource
def modeles(_avis):
    """Charge les modèles ; s'ils ont été créés avec une autre version de scikit-learn
    (cas fréquent sur un serveur de déploiement), on les réentraîne rapidement."""
    try:
        return joblib.load(MODELS / "sentiment.joblib"), joblib.load(MODELS / "note.joblib")
    except Exception:
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import Pipeline
        from train import CAT_A, CAT_B, NUM_A, NUM_B, TE_B, preparer_texte, preprocesseur_a, preprocesseur_b
        d = preparer_texte(_avis)
        y = d.sentiment.map({c: i for i, c in enumerate(CLASSES)})
        m_a = Pipeline([("prep", preprocesseur_a()),
                        ("clf", LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))])
        m_a.fit(d[["texte_pos", "texte_neg"] + CAT_A + NUM_A], y)
        m_b = Pipeline([("prep", preprocesseur_b()), ("reg", Ridge())]).fit(_avis[CAT_B + TE_B + NUM_B], _avis.note_10)
        return m_a, m_b


def couleur_score(s):
    """score de sentiment moyen dans [-1, 1] -> couleur rouge / orange / vert."""
    if pd.isna(s):
        return "#7f8c8d"
    if s < 0.3:
        return "#c0392b"
    if s < 0.6:
        return "#f39c12"
    return "#27ae60"


def carte_lieux(lieux, avec_quartiers=True, centre=None, zoom=13):
    centre = centre or [lieux.lat.mean(), lieux.lng.mean()]
    m = folium.Map(location=centre, zoom_start=zoom, tiles="OpenStreetMap")
    g = folium.FeatureGroup(name="Établissements (couleur = sentiment)").add_to(m)
    for r in lieux.itertuples():
        popup = (f"<b>{r.nom}</b><br>{r.type_lieu} · {r.quartier}<br>"
                 f"Note moyenne : {r.note_moyenne:.1f}/10<br>Score de sentiment : {r.score_sentiment:+.2f}<br>"
                 f"Avis négatifs : {r.part_negatif:.0%} · {int(r.nb_avis_collectes)} avis")
        folium.CircleMarker([r.lat, r.lng], radius=4 + np.log1p(r.nb_avis_collectes), color=couleur_score(r.score_sentiment),
                            fill=True, fill_opacity=0.8, weight=1, popup=folium.Popup(popup, max_width=260),
                            tooltip=r.nom).add_to(g)
    if avec_quartiers:
        q = (lieux[lieux.quartier != "Non renseigné"].groupby(["ville", "quartier"])
             .agg(lat=("lat", "mean"), lng=("lng", "mean"), s=("score_sentiment", "mean"),
                  note=("note_moyenne", "mean"), n=("nb_avis_collectes", "sum"), k=("lieu_id", "count")).reset_index())
        gq = folium.FeatureGroup(name="Satisfaction moyenne par quartier", show=False).add_to(m)
        for r in q[q.k >= 2].itertuples():
            folium.Circle([r.lat, r.lng], radius=250 + 40 * np.sqrt(r.n), color=couleur_score(r.s), fill=True,
                          fill_opacity=0.35, tooltip=f"{r.quartier} : note {r.note:.1f}/10, sentiment {r.s:+.2f} "
                                                     f"({r.k} lieux, {r.n} avis)").add_to(gq)
    folium.LayerControl(collapsed=False).add_to(m)
    legende = """<div style="position: fixed; bottom: 25px; left: 25px; z-index: 9999; background: white;
      padding: 8px 10px; border-radius: 6px; font-size: 12px; box-shadow: 0 0 4px #999;">
      <b>Score de sentiment moyen</b><br>
      <span style="color:#27ae60">●</span> ≥ 0,6 &nbsp; <span style="color:#f39c12">●</span> 0,3 – 0,6 &nbsp;
      <span style="color:#c0392b">●</span> &lt; 0,3<br><small>(+1 = tous positifs, −1 = tous négatifs)</small></div>"""
    m.get_root().html.add_child(folium.Element(legende))
    return m


# ----------------------------------------------------------------------------- interface
if not FICHIER_AVIS.exists():
    st.error("Données absentes : lancez d'abord la collecte puis `python src/preprocessing.py` (voir README).")
    st.stop()

avis, lieux = charger()
m_sent, m_note = modeles(avis)

st.title("Avis touristiques & recommandation de lieux")
st.caption(f"Marrakech · Fès · Agadir — {len(avis):,} avis Booking sur {len(lieux)} établissements, "
           "enrichis avec OpenStreetMap".replace(",", " "))

onglet = st.tabs(["🗺️ Carte du sentiment", "⭐ Recommandation", "📝 Analyser un avis", "📊 Données & modèles"])

# --- 1. Carte
with onglet[0]:
    c1, c2, c3 = st.columns([1, 2, 1])
    ville = c1.selectbox("Ville", list(VILLES), key="v1")
    types = sorted(lieux.type_lieu.dropna().unique())
    choix_types = c2.multiselect("Type de lieu", types, default=types)
    min_avis = c3.slider("Avis minimum", 5, 100, 10)
    sel = lieux[(lieux.ville == ville) & lieux.type_lieu.isin(choix_types) & (lieux.nb_avis_collectes >= min_avis)]
    k1, k2, k3, k4 = st.columns(4)
    av_v = avis[avis.lieu_id.isin(sel.lieu_id)]
    k1.metric("Établissements", len(sel))
    k2.metric("Avis", f"{len(av_v):,}".replace(",", " "))
    k3.metric("Note moyenne", f"{av_v.note_10.mean():.2f} / 10" if len(av_v) else "–")
    k4.metric("Avis négatifs", f"{(av_v.sentiment == 'negatif').mean():.1%}" if len(av_v) else "–")
    if len(sel):
        st_folium(carte_lieux(sel, centre=list(VILLES[ville]["centre"])), height=560, use_container_width=True)
        st.caption("Cochez « Satisfaction moyenne par quartier » en haut à droite de la carte pour la couche des quartiers.")
        q = (av_v.groupby("quartier").agg(note=("note_10", "mean"), n=("avis_id", "count"),
                                          negatif=("sentiment", lambda s: (s == "negatif").mean()))
             .query("n >= 30").sort_values("note").reset_index())
        if len(q):
            fig = px.bar(q, x="note", y="quartier", orientation="h", color="negatif", text=q.note.round(2),
                         color_continuous_scale="RdYlGn_r", labels={"note": "Note moyenne /10",
                                                                    "negatif": "Part d'avis négatifs"},
                         title=f"Satisfaction moyenne par quartier – {ville} (quartiers avec ≥ 30 avis)")
            fig.update_layout(height=max(300, 28 * len(q)))
            st.plotly_chart(fig, width="stretch")
    else:
        st.info("Aucun établissement avec ces filtres.")

# --- 2. Recommandation
with onglet[1]:
    st.subheader("Quels lieux vous plairont le plus ?")
    st.write("Le modèle prédit la note que **votre profil** donnerait à chaque établissement, puis les classe.")
    c1, c2, c3 = st.columns(3)
    ville_r = c1.selectbox("Ville", list(VILLES), key="v2")
    voyageur = c2.selectbox("Vous voyagez en…", sorted(avis.type_voyageur.dropna().unique()))
    pays = c3.selectbox("Pays de résidence", sorted(avis.pays_groupe.dropna().unique()))
    c4, c5, c6 = st.columns(3)
    saison_r = c4.selectbox("Saison", ["printemps", "été", "automne", "hiver"])
    nuits = c5.slider("Nombre de nuits", 1, 14, 3)
    types_r = c6.multiselect("Type de lieu", sorted(lieux.type_lieu.dropna().unique()))
    budget = st.slider("Budget max par nuit (MAD, 0 = sans limite)", 0, 5000, 0, step=100)

    cand = lieux[lieux.ville == ville_r].copy()
    if types_r:
        cand = cand[cand.type_lieu.isin(types_r)]
    if budget:
        cand = cand[cand.prix_nuit_mad.isna() | (cand.prix_nuit_mad <= budget)]
    if len(cand):
        X = cand.assign(type_voyageur=voyageur, pays_groupe=pays, saison=saison_r, nb_nuits=nuits)
        cand["note_predite"] = np.clip(m_note.predict(X), 1, 10)
        top = cand.sort_values("note_predite", ascending=False).head(10)
        a, b = st.columns([1, 1])
        a.dataframe(top[["nom", "type_lieu", "quartier", "etoiles", "prix_nuit_mad", "note_moyenne", "note_predite"]]
                    .rename(columns={"nom": "Établissement", "type_lieu": "Type", "quartier": "Quartier",
                                     "etoiles": "Étoiles", "prix_nuit_mad": "Prix/nuit (MAD)",
                                     "note_moyenne": "Note moyenne", "note_predite": "Note prédite pour vous"})
                    .style.format({"Note moyenne": "{:.1f}", "Note prédite pour vous": "{:.2f}",
                                   "Prix/nuit (MAD)": "{:.0f}", "Étoiles": "{:.0f}"}),
                    hide_index=True, width="stretch")
        with b:
            mr = folium.Map(location=[top.lat.mean(), top.lng.mean()], zoom_start=13, tiles="OpenStreetMap")
            for rang, r in enumerate(top.itertuples(), 1):
                folium.Marker([r.lat, r.lng], tooltip=f"{rang}. {r.nom} ({r.note_predite:.2f})",
                              icon=folium.DivIcon(html=f'<div style="background:#2c7fb8;color:white;border-radius:50%;'
                                                       f'width:24px;height:24px;text-align:center;line-height:24px;'
                                                       f'font-weight:bold">{rang}</div>')).add_to(mr)
            st_folium(mr, height=420, use_container_width=True, key="carte_reco")
    else:
        st.info("Aucun établissement ne correspond à ces critères.")

# --- 3. Analyser un avis
with onglet[2]:
    st.subheader("Prédire le sentiment d'un nouvel avis")
    c1, c2 = st.columns(2)
    titre = c1.text_input("Titre", "Séjour agréable")
    pos = c1.text_area("Ce qui vous a plu", "Le personnel est très accueillant et la piscine magnifique.")
    neg = c2.text_area("Ce qui vous a déplu", "Le wifi ne marche pas dans la chambre et le buffet est répétitif.")
    voy = c2.selectbox("Type de voyageur", sorted(avis.type_voyageur.dropna().unique()), key="voy3")
    if st.button("Analyser", type="primary"):
        from train import preparer_texte
        try:
            from langdetect import detect
            langue = detect(pos or neg)
        except Exception:
            langue = "inconnue"
        x = preparer_texte(pd.DataFrame([{
            "titre": titre, "texte_positif": pos, "texte_negatif": neg, "type_voyageur": voy, "langue": langue,
            "ville": "Marrakech", "type_lieu": "hôtel", "len_pos": len(pos.split()), "len_neg": len(neg.split()),
            "nb_nuits": 3}]))
        classe = CLASSES[int(m_sent.predict(x)[0])]
        st.markdown(f"### Sentiment prédit : <span style='color:{COULEURS[classe]}'>{classe.upper()}</span>",
                    unsafe_allow_html=True)
        clf = m_sent.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            p = m_sent.predict_proba(x)[0]
            st.bar_chart(pd.DataFrame({"probabilité": p}, index=CLASSES))
        st.caption(f"Langue détectée : {langue}")

# --- 4. Données et modèles
with onglet[3]:
    c1, c2 = st.columns(2)
    r = avis.sentiment.value_counts().reindex(CLASSES).rename_axis("sentiment").reset_index(name="n")
    c1.plotly_chart(px.bar(r, x="sentiment", y="n", color="sentiment", color_discrete_map=COULEURS,
                           title="Répartition des classes de sentiment"), width="stretch")
    lg = avis.langue.value_counts().head(8).rename_axis("langue").reset_index(name="n")
    c2.plotly_chart(px.bar(lg, x="langue", y="n", title="Langues des avis"), width="stretch")
    mens = avis.dropna(subset=["date_avis"]).set_index("date_avis").resample("MS").note_10.agg(["mean", "count"])
    mens = mens[mens["count"] >= 30].reset_index()
    st.plotly_chart(px.line(mens, x="date_avis", y="mean", title="Note moyenne par mois de publication",
                            labels={"mean": "Note moyenne /10", "date_avis": ""}), width="stretch")

    if (MODELS / "metriques.json").exists():
                             met = json.loads((MODELS / "metriques.json").read_text(encoding="cp1252", errors="replace"))
        st.subheader("Comparaison des modèles (validation croisée à 5 plis)")
        a, b = st.columns(2)
        a.markdown("**Sentiment** – F1 macro et exactitude équilibrée")
        a.dataframe(pd.DataFrame({k: {"F1 macro": v["f1_macro"][0], "± écart-type": v["f1_macro"][1],
                                      "Exactitude équilibrée": v["balanced_accuracy"][0]}
                                  for k, v in met["A"]["cv"].items()}).T.round(3), width="stretch")
        b.markdown("**Note prédite** – erreurs en points sur 10")
        b.dataframe(pd.DataFrame(met["B"]["cv"]).T.round(3), width="stretch")
        st.caption(f"Meilleurs modèles : {met['A']['meilleur']} (sentiment, F1 macro test "
                   f"{met['A']['test']['f1_macro']:.3f}) et {met['B']['meilleur']} (note, MAE test "
                   f"{met['B']['test']['MAE']:.2f}).")
    figs = sorted(FIGURES.glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for c, f in zip(cols, figs[i:i + 2]):
            c.image(str(f), caption=f.stem.replace("_", " "))
