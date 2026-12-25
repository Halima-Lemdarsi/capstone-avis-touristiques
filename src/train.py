"""
Étape 5 : modélisation et évaluation (CRISP-DM phases 4 et 5).

    python src/train.py            # tout le jeu de données
    python src/train.py --rapide   # sous-échantillon de 8 000 avis pour tester vite
    python src/train.py --ablation # seulement le test avec / sans les titres (environ 1 minute)

Tâche A — sentiment de l'avis (négatif / neutre / positif), 4 modèles comparés :
    régression logistique, SVM linéaire, Naive Bayes complément, XGBoost
Tâche B — note prédite (sur 10) pour la recommandation, 3 modèles + référence :
    Ridge, forêt aléatoire, XGBoost (référence : moyenne)
Validation croisée à 5 plis sur 80 % des données + évaluation finale sur 20 % jamais vus.
Interprétation : coefficients (régression logistique) et SHAP (XGBoost).
Sorties : models/*.joblib, models/metriques.json, report/figures/*.png
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score, classification_report,  # noqa: E402
                             f1_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.naive_bayes import ComplementNB  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler, TargetEncoder  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASSES, FICHIER_AVIS, FIGURES, MODELS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42

# ----------------------------------------------------------------------------- Tâche A
CAT_A = ["type_voyageur", "langue", "ville", "type_lieu"]
NUM_A = ["len_pos", "len_neg", "nb_nuits"]


def preparer_texte(df):
    df = df.copy()
    df["texte_pos"] = df.titre.fillna("") + " " + df.texte_positif.fillna("")
    df["texte_neg"] = df.texte_negatif.fillna("")
    return df


def preprocesseur_a(max_features=20000):
    # Deux vocabulaires séparés : un mot dans la case "négatif" de Booking n'a pas le même sens
    # que dans la case "positif". sublinear_tf + bigrammes = bon compromis pour des textes courts.
    tf = dict(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, strip_accents="unicode")
    return ColumnTransformer([
        ("pos", TfidfVectorizer(max_features=max_features, **tf), "texte_pos"),
        ("neg", TfidfVectorizer(max_features=max_features // 2, **tf), "texte_neg"),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT_A),
        ("num", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), NUM_A),
    ])


def modeles_a():
    return {
        "Régression logistique": LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
        "SVM linéaire": LinearSVC(C=0.5, class_weight="balanced"),
        "Naive Bayes (complément)": ComplementNB(alpha=0.3),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.5, tree_method="hist", eval_metric="mlogloss",
                                 random_state=SEED, n_jobs=-1),
    }


def tache_a(df, res):
    print("\n=== Tâche A : classification du sentiment ===")
    df = preparer_texte(df)
    X, y = df[["texte_pos", "texte_neg"] + CAT_A + NUM_A], df.sentiment.map({c: i for i, c in enumerate(CLASSES)})
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    poids = compute_sample_weight("balanced", ytr)
    res["A"] = {"n_train": len(Xtr), "n_test": len(Xte),
                "repartition": df.sentiment.value_counts(normalize=True).round(3).to_dict(), "cv": {}}

    meilleur, meilleur_f1 = None, -1
    for nom, m in modeles_a().items():
        pipe = Pipeline([("prep", preprocesseur_a()), ("clf", m)])
        params = {"clf__sample_weight": poids} if nom in ("XGBoost", "Naive Bayes (complément)") else {}
        t = time.time()
        s = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["f1_macro", "balanced_accuracy", "accuracy"],
                           params=params, n_jobs=1)
        r = {k.replace("test_", ""): [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
             for k, v in s.items() if k.startswith("test_")}
        r["temps_s"] = round(time.time() - t, 1)
        res["A"]["cv"][nom] = r
        print(f"  {nom:26s} F1-macro {r['f1_macro'][0]:.3f} ± {r['f1_macro'][1]:.3f} | "
              f"bal. acc {r['balanced_accuracy'][0]:.3f} | {r['temps_s']} s")
        if r["f1_macro"][0] > meilleur_f1:
            meilleur, meilleur_f1 = nom, r["f1_macro"][0]

    # Évaluation finale du meilleur modèle sur le jeu de test
    print(f"  -> meilleur en validation croisée : {meilleur}")
    pipe = Pipeline([("prep", preprocesseur_a()), ("clf", modeles_a()[meilleur])])
    fit_p = {"clf__sample_weight": poids} if meilleur in ("XGBoost", "Naive Bayes (complément)") else {}
    pipe.fit(Xtr, ytr, **fit_p)
    pred = pipe.predict(Xte)
    res["A"]["meilleur"] = meilleur
    res["A"]["test"] = {"f1_macro": round(f1_score(yte, pred, average="macro"), 4),
                        "balanced_accuracy": round(balanced_accuracy_score(yte, pred), 4),
                        "rapport": classification_report(yte, pred, target_names=CLASSES, output_dict=True)}
    print(classification_report(yte, pred, target_names=CLASSES, digits=3))
    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=CLASSES, normalize="true",
                                            values_format=".2f", cmap="Blues")
    plt.title(f"Matrice de confusion (test) – {meilleur}")
    plt.tight_layout(); plt.savefig(FIGURES / "A_matrice_confusion.png", dpi=150); plt.close()
    # Le modèle déployé est réentraîné sur toutes les données
    poids_all = compute_sample_weight("balanced", y)
    fit_all = {"clf__sample_weight": poids_all} if meilleur in ("XGBoost", "Naive Bayes (complément)") else {}
    pipe.fit(X, y, **fit_all)
    joblib.dump(pipe, MODELS / "sentiment.joblib")

    interpreter_a(Xtr, ytr, Xte, poids)
    graphe_comparaison(res["A"]["cv"], "f1_macro", "F1 macro (validation croisée 5 plis)", "A_comparaison_modeles.png")


def ablation_titres(df, res):
    """Mesure l'effet des titres : même SVM linéaire, même découpage, avec puis sans les titres.
    Les titres Booking (« Exceptionnel », « Mauvais »...) reflètent souvent la note, donc la cible."""
    print("\n=== Ablation : SVM linéaire avec et sans les titres ===")
    y = df.sentiment.map({c: i for i, c in enumerate(CLASSES)})
    res["A"]["ablation_titres"] = {}
    for nom, d in {"avec_titres": df, "sans_titres": df.assign(titre="")}.items():
        X = preparer_texte(d)[["texte_pos", "texte_neg"] + CAT_A + NUM_A]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        pipe = Pipeline([("prep", preprocesseur_a()), ("clf", modeles_a()["SVM linéaire"])]).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        r = {"f1_macro": round(f1_score(yte, pred, average="macro"), 4),
             "balanced_accuracy": round(balanced_accuracy_score(yte, pred), 4),
             "rappel_negatif": round(float((pred[yte == 0] == 0).mean()), 4)}
        res["A"]["ablation_titres"][nom] = r
        print(f"  {nom:12s} F1 macro {r['f1_macro']:.3f} | bal. acc {r['balanced_accuracy']:.3f} | "
              f"rappel négatif {r['rappel_negatif']:.3f}")


def interpreter_a(Xtr, ytr, Xte, poids):
    # 1) Régression logistique : mots les plus associés à chaque classe
    pipe = Pipeline([("prep", preprocesseur_a()), ("clf", modeles_a()["Régression logistique"])]).fit(Xtr, ytr)
    noms = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for k, ax in enumerate(axes):
        idx = np.argsort(coef[k])[-15:]
        ax.barh([noms[i].replace("pos__", "[+] ").replace("neg__", "[-] ") for i in idx], coef[k][idx],
                color=["#c0392b", "#7f8c8d", "#27ae60"][k])
        ax.set_title(f"Classe « {CLASSES[k]} »")
    fig.suptitle("Variables les plus associées à chaque classe (coefficients de la régression logistique)\n"
                 "[+] = mot du champ « positif », [-] = mot du champ « négatif »")
    plt.tight_layout(); plt.savefig(FIGURES / "A_coefficients_logreg.png", dpi=150); plt.close()

    # 2) SHAP sur XGBoost (échantillon de 400 avis de test)
    try:
        import shap
        pipe = Pipeline([("prep", preprocesseur_a(5000)), ("clf", modeles_a()["XGBoost"])])
        pipe.fit(Xtr, ytr, clf__sample_weight=poids)
        Z = pipe.named_steps["prep"].transform(Xte.sample(min(400, len(Xte)), random_state=SEED))
        Z = Z.toarray() if hasattr(Z, "toarray") else Z
        noms = [n.replace("pos__", "[+] ").replace("neg__", "[-] ") for n in pipe.named_steps["prep"].get_feature_names_out()]
        sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Z)
        sv_neg = sv[:, :, 0] if np.ndim(sv) == 3 else sv[0]
        shap.summary_plot(sv_neg, Z, feature_names=noms, max_display=20, show=False)
        plt.title("SHAP – contribution à la classe « négatif » (XGBoost)")
        plt.tight_layout(); plt.savefig(FIGURES / "A_shap_negatif.png", dpi=150, bbox_inches="tight"); plt.close()
    except Exception as e:
        print("  SHAP (tâche A) ignoré :", e)


# ----------------------------------------------------------------------------- Tâche B
CAT_B = ["ville", "type_lieu", "type_voyageur", "pays_groupe", "saison"]
TE_B = ["lieu_id", "quartier"]          # beaucoup de modalités -> encodage par la cible (cross-fitting)
NUM_B = ["etoiles", "prix_nuit_mad", "dist_centre_km", "dist_aeroport_km", "nb_nuits"]


def preprocesseur_b():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CAT_B),
        ("te", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=SEED)), TE_B),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_B),
    ], verbose_feature_names_out=False)


def modeles_b():
    return {
        "Référence (moyenne)": DummyRegressor(),
        "Ridge": Ridge(alpha=1.0),
        "Forêt aléatoire": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
    }


def tache_b(df, res):
    print("\n=== Tâche B : note prédite pour la recommandation ===")
    X, y = df[CAT_B + TE_B + NUM_B], df.note_10
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)
    res["B"] = {"cv": {}}
    meilleur, best = None, 1e9
    for nom, m in modeles_b().items():
        pipe = Pipeline([("prep", preprocesseur_b()), ("reg", m)])
        s = cross_validate(pipe, Xtr, ytr, cv=cv, n_jobs=1,
                           scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"])
        r = {"MAE": round(-s["test_neg_mean_absolute_error"].mean(), 4),
             "RMSE": round(-s["test_neg_root_mean_squared_error"].mean(), 4),
             "R2": round(s["test_r2"].mean(), 4), "R2_std": round(s["test_r2"].std(), 4)}
        res["B"]["cv"][nom] = r
        print(f"  {nom:22s} MAE {r['MAE']:.3f} | RMSE {r['RMSE']:.3f} | R² {r['R2']:.3f} ± {r['R2_std']:.3f}")
        if nom != "Référence (moyenne)" and r["RMSE"] < best:
            meilleur, best = nom, r["RMSE"]
    print(f"  -> meilleur : {meilleur}")
    pipe = Pipeline([("prep", preprocesseur_b()), ("reg", modeles_b()[meilleur])]).fit(Xtr, ytr)
    p = pipe.predict(Xte)
    res["B"]["meilleur"] = meilleur
    res["B"]["test"] = {"MAE": round(mean_absolute_error(yte, p), 4),
                        "RMSE": round(float(np.sqrt(mean_squared_error(yte, p))), 4), "R2": round(r2_score(yte, p), 4)}
    print("  test :", res["B"]["test"])
    pipe.fit(X, y)
    joblib.dump(pipe, MODELS / "note.joblib")
    graphe_comparaison({k: {"RMSE": [v["RMSE"], 0]} for k, v in res["B"]["cv"].items()}, "RMSE",
                       "RMSE (validation croisée 5 plis, plus bas = mieux)", "B_comparaison_modeles.png")

    try:  # SHAP sur XGBoost : quelles variables font monter / baisser la note ?
        import shap
        px = Pipeline([("prep", preprocesseur_b()), ("reg", modeles_b()["XGBoost"])]).fit(Xtr, ytr)
        Z = px.named_steps["prep"].transform(Xte.sample(min(1000, len(Xte)), random_state=SEED))
        sv = shap.TreeExplainer(px.named_steps["reg"]).shap_values(Z)
        shap.summary_plot(sv, Z, feature_names=list(px.named_steps["prep"].get_feature_names_out()),
                          max_display=15, show=False)
        plt.title("SHAP – effet des variables sur la note prédite (XGBoost)")
        plt.tight_layout(); plt.savefig(FIGURES / "B_shap_note.png", dpi=150, bbox_inches="tight"); plt.close()
    except Exception as e:
        print("  SHAP (tâche B) ignoré :", e)


def graphe_comparaison(cv, metrique, titre, fichier):
    noms = list(cv)
    moy = [cv[n][metrique][0] for n in noms]
    ec = [cv[n][metrique][1] for n in noms]
    plt.figure(figsize=(8, 4))
    plt.barh(noms, moy, xerr=ec, color="#2c7fb8")
    for i, v in enumerate(moy):
        plt.text(v, i, f" {v:.3f}", va="center")
    plt.title(titre); plt.tight_layout(); plt.savefig(FIGURES / fichier, dpi=150); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--ablation", action="store_true", help="lance seulement le test avec / sans titres")
    a = ap.parse_args()
    df = pd.read_csv(FICHIER_AVIS)
    if a.rapide and len(df) > 8000:
        df = df.sample(8000, random_state=SEED)
    print(f"{len(df)} avis chargés")
    f_met = MODELS / "metriques.json"          # cp1252 : encodage attendu par app/app.py
    if a.ablation:                             # complète les métriques existantes sans tout réentraîner
        res = json.loads(f_met.read_text(encoding="cp1252"))
        ablation_titres(df, res)
    else:
        res = {"n_avis": len(df)}
        tache_a(df, res)
        ablation_titres(df, res)
        tache_b(df, res)
    f_met.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="cp1252")
    print("\nModèles et métriques enregistrés dans", MODELS)
