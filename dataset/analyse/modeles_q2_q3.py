"""Modèles des questions 2 (diffusion) et 3 (gravité), au grain de nos données.

Usage (depuis dataset/) :
    python -m analyse.modeles_q2_q3        # écrit data/resultats/modeles_q2_q3.json

Q3 gravité : au grain de la déclaration ANSM (data.ansm, 2021-2024, sans doublon), cible = `classification == rupture`
(rupture avérée) contre `risque`. Variables : cause déclarée, historique du médicament et de la substance, laboratoire,
forme, marché de la substance (panel au mois précédent). Validation par année (entraînement < année de test).

Q2 diffusion : au grain (médicament B, mois m) pour les médicaments d'un groupe générique à au moins 2 médicaments,
B sans déclaration de m-5 à m ; cible = B déclaré de m+1 à m+3. L'exposition = d'autres médicaments du groupe déclarés de
m-2 à m (nombre, rupture avérée, autre laboratoire, poids dans les ventes du groupe). Question posée au modèle : l'exposition
améliore-t-elle la prédiction au-delà des caractéristiques de B et de son groupe ? Ventes retardées de 7 mois (délai de
publication prudent). Trois fenêtres de test (01/2023, 07/2023, 01/2024), entraînement arrêté 4 mois avant.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeles import colonnes
from .modeles_riches import NOUVEAU, SORTIE, preparer

warnings.filterwarnings("ignore")
CLEAN = SORTIE.parent / "clean"


def logit(C=0.1):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def lgbm():
    return lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=60,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1,
                                      random_state=0, n_jobs=4)


def foret():
    return lambda: RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=40, n_jobs=4, random_state=0)


def ic_auc(y, s, groupes, ref=None, n=300, graine=0):
    """IC 95 % de l'AUC (et de l'écart avec `ref`), en rééchantillonnant des groupes entiers."""
    rng = np.random.default_rng(graine)
    idx = pd.Series(np.arange(len(y))).groupby(np.asarray(groupes)).apply(np.array).to_list()
    a, e = [], []
    for _ in range(n):
        l = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if y[l].min() == y[l].max():
            continue
        v = roc_auc_score(y[l], s[l]); a.append(v)
        if ref is not None:
            e.append(v - roc_auc_score(y[l], ref[l]))
    r = {"auc_ic95": [float(x) for x in np.percentile(a, [2.5, 97.5])]}
    if ref is not None:
        r["ecart_ic95"] = [float(x) for x in np.percentile(e, [2.5, 97.5])]
    return r


# ----------------------------------------------------------------------------------------------------------------------
def q3(panel):
    d = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    d = d[~d["doublon"] & d["atc5"].notna()].copy()
    d["y"] = (d["classification"] == "rupture").astype(int)
    d["m"] = d["date_declaration"].dt.to_period("M").dt.to_timestamp()
    d["mp"] = d["m"] - pd.DateOffset(months=1)
    spec = pd.read_parquet(CLEAN / "bdpm_specialites.parquet")[["cis", "forme", "titulaires"]].drop_duplicates("cis")
    d = d.merge(spec, on="cis", how="left")
    d = d.sort_values(["date_declaration", "cis"]).reset_index(drop=True)
    # historique causal (déclarations strictement antérieures)
    g = d.groupby("cis")
    d["cis_nb_prec"] = g.cumcount()
    d["cis_jours_depuis"] = g["date_declaration"].diff().dt.days.fillna(1000).clip(upper=1000)
    d["cis_part_rupture_prec"] = g["y"].transform(lambda s: s.shift().expanding().mean()).fillna(-1)
    gs = d.groupby("atc5")
    d["sub_nb_prec"] = gs.cumcount()
    d["sub_part_rupture_prec"] = gs["y"].transform(lambda s: s.shift().expanding().mean()).fillna(-1)
    dates = d["date_declaration"].to_numpy()
    cs = np.concatenate([[0], np.cumsum(d["y"].to_numpy())])
    deb = np.searchsorted(dates, dates - np.timedelta64(90, "D"), side="left")
    fin = np.searchsorted(dates, dates, side="left")  # strictement avant la date
    n90 = fin - deb
    d["global_part_rupture_90j"] = np.where(n90 > 20, (cs[fin] - cs[deb]) / np.maximum(n90, 1), np.nan)
    d["global_part_rupture_90j"] = d["global_part_rupture_90j"].fillna(d["y"].mean())
    d["global_nb_90j"] = np.log1p(n90)
    d["lot_jour"] = np.log1p(d.groupby("date_declaration")["cis"].transform("size"))
    d["lot_jour_labo"] = np.log1p(d.groupby(["date_declaration", "cause"])["cis"].transform("size"))
    f = d["forme"].fillna("").str.lower()
    d["f_injectable"] = f.str.contains("inject|perfusion").astype(float)
    d["f_oral"] = f.str.contains("comprimé|gélule|capsule").astype(float)
    d["f_autre"] = (1 - d["f_injectable"] - d["f_oral"]).clip(lower=0)
    d["mois_num"] = d["m"].dt.month.astype(float)
    labo = d["titulaires"].fillna("").str.split(";").str[0].str.strip().str.lower()
    top = labo.value_counts().head(20).index
    for i, l in enumerate(top):
        d[f"labo_{i}"] = (labo == l).astype(float)
    pan = panel[["atc5", "mois"] + colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"]) +
                NOUVEAU["dynamique"] + ["te_global12"]].rename(columns={"mois": "mp"})
    d = d.merge(pan, on=["atc5", "mp"], how="left", suffixes=("", "_pan"))
    d["dans_panel"] = d["m_specialites"].notna().astype(float)
    sets = {
        "cause": ["cause_production", "cause_demande", "cause_approvisionnement", "cause_qualite", "cause_reglementaire",
                  "cause_logistique", "cause_arret", "cause_autre", "nb_causes"],
        "historique": ["cis_nb_prec", "cis_jours_depuis", "cis_part_rupture_prec", "sub_nb_prec", "sub_part_rupture_prec",
                       "global_part_rupture_90j", "global_nb_90j", "lot_jour", "lot_jour_labo"],
        "forme et laboratoire": ["f_injectable", "f_oral", "f_autre", "mois_num"] + [c for c in d.columns if c.startswith("labo_")],
        "marché (substance)": ["dans_panel"] + colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"]) + ["te_global12"],
    }
    for c in sum(sets.values(), []):
        d[c] = d[c].astype(float)
    for c in sets["marché (substance)"]:
        d[c] = d[c].fillna(0.0)
    d["nb_causes"] = d["nb_causes"].astype(float)
    ens = {"cause seule": sets["cause"], "historique seul": sets["historique"], "marché seul": sets["marché (substance)"],
           "cause + historique": sets["cause"] + sets["historique"],
           "tout": sum(sets.values(), [])}
    ens["tout sauf cause"] = sum([v for k, v in sets.items() if k != "cause"], [])
    R = {"n": int(len(d)), "taux_rupture": {int(a): float(v) for a, v in d.groupby("annee")["y"].mean().items()}, "ensembles": {}}
    print(f"\nQ3 gravité : {len(d)} déclarations, rupture avérée {d['y'].mean():.1%} ; par année {R['taux_rupture']}")
    ys, sc = {}, {}
    test = d["annee"].isin([2023, 2024]).to_numpy()
    y = d.loc[test, "y"].to_numpy()
    for nom, X in ens.items():
        for nom_m, fab in {"logistique": logit(0.05), "LightGBM": lgbm(), "forêt": foret()}.items():
            s = np.full(len(d), np.nan)
            for an in (2023, 2024):
                a, b = (d["annee"] < an).to_numpy(), (d["annee"] == an).to_numpy()
                s[b] = fab().fit(d.loc[a, X], d.loc[a, "y"]).predict_proba(d.loc[b, X])[:, 1]
            sc[(nom, nom_m)] = s[test]
    ref = sc[("cause seule", "logistique")]
    cis = d.loc[test, "cis"].to_numpy()
    base_taux = np.where(d.loc[test, "annee"] == 2023, d.loc[d["annee"] < 2023, "y"].mean(), d.loc[d["annee"] < 2024, "y"].mean())
    R["taux_constant"] = {"auc": 0.5, "pr_auc": float(average_precision_score(y, base_taux))}
    for (nom, nom_m), s in sc.items():
        r = {"auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)), "taux_base": float(y.mean()),
             **ic_auc(y, s, cis, ref)}
        r["auc_par_an"] = {int(an): float(roc_auc_score(d.loc[d["annee"] == an, "y"], s[(d.loc[test, "annee"] == an).to_numpy()]))
                           for an in (2023, 2024)}
        R["ensembles"][f"{nom} · {nom_m}"] = r
        print(f"  {nom:20} {nom_m:11} AUC {r['auc']:.3f} [{r['auc_ic95'][0]:.3f}-{r['auc_ic95'][1]:.3f}]  PR-AUC {r['pr_auc']:.3f} "
              f"(base {r['taux_base']:.2f})  2023 {r['auc_par_an'][2023]:.3f}  2024 {r['auc_par_an'][2024]:.3f}  "
              f"écart à cause seule [{r['ecart_ic95'][0]:+.3f}; {r['ecart_ic95'][1]:+.3f}]")
    # Importance : LightGBM tout, entraîné < 2024, gain moyen
    a = (d["annee"] < 2024).to_numpy()
    m = lgbm()().fit(d.loc[a, ens["tout"]], d.loc[a, "y"])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=ens["tout"]).sort_values(ascending=False)
    R["importance_gain_top12"] = {k: float(v / imp.sum()) for k, v in imp.head(12).items()}
    print("  Importance (gain, part) :", {k: round(v, 3) for k, v in R["importance_gain_top12"].items()})
    return R


# ----------------------------------------------------------------------------------------------------------------------
def q2(panel):
    c = pd.read_parquet(CLEAN / "consommation_cip_mensuelle.parquet", columns=["cis", "atc5", "groupe_generique", "mois", "boites"])
    c = c.dropna(subset=["cis"])
    meta = c.dropna(subset=["groupe_generique"]).drop_duplicates("cis").set_index("cis")[["groupe_generique", "atc5"]]
    gsize = meta.groupby("groupe_generique").size()
    meta = meta[meta["groupe_generique"].map(gsize) >= 2]
    spec = pd.read_parquet(CLEAN / "bdpm_specialites.parquet")[["cis", "titulaires"]].drop_duplicates("cis").set_index("cis")
    labo = spec["titulaires"].reindex(meta.index).fillna("?").str.split(";").str[0].str.strip().str.lower()
    mois = pd.date_range("2020-06-01", "2024-12-01", freq="MS")  # axe commun ; indice 0 = 06/2020
    B = (c[c["cis"].isin(meta.index)].groupby(["cis", "mois"])["boites"].sum().clip(lower=0).unstack()
         .reindex(index=meta.index, columns=mois).fillna(0.0))
    d = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    d = d[~d["doublon"] & d["cis"].isin(meta.index)].copy()
    d["k"] = (d["date_declaration"].dt.year - 2020) * 12 + d["date_declaration"].dt.month - 6
    n, T = len(meta), len(mois)
    D = np.zeros((n, T)); Rp = np.zeros((n, T))
    pos = pd.Series(np.arange(n), index=meta.index)
    ok = (d["k"] >= 0) & (d["k"] < T)
    D[pos[d.loc[ok, "cis"]].to_numpy(), d.loc[ok, "k"].to_numpy()] = 1
    r = d[ok & (d["classification"] == "rupture")]
    Rp[pos[r["cis"]].to_numpy(), r["k"].to_numpy()] = 1
    cum = lambda M: np.concatenate([np.zeros((n, 1)), np.cumsum(M, axis=1)], axis=1)  # noqa: E731
    cD, cR, cV = cum(D), cum(Rp), cum(B.to_numpy())
    somme = lambda C, a, b: C[:, b + 1] - C[:, a]  # noqa: E731  somme des mois a..b inclus
    grp = meta["groupe_generique"].to_numpy()
    gid = pd.factorize(grp)[0]
    lab = pd.factorize(labo.to_numpy())[0]
    ligne = []
    ks = range(17, 17 + 36)  # m de 11/2021 à 10/2024 ; cible jusqu'à m+3 ≤ 12/2024 → m ≤ 09/2024
    ks = [k for k in range(17, T - 3)]
    for k in ks:
        calm = somme(cD, k - 5, k) == 0
        cible = somme(cD, k + 1, k + 3) > 0
        ref = somme(cV, k - 12, k - 7) / 6.0  # ventes moyennes retardées de 7 mois
        d3 = somme(cD, k - 2, k)
        r3 = somme(cR, k - 2, k)
        # exposition du groupe, hors B lui-même
        df = pd.DataFrame({"i": np.arange(n), "g": gid, "lab": lab, "d3": d3, "r3": r3, "ref": ref})
        gb = df.groupby("g")
        grp_n = gb["d3"].transform(lambda s: (s > 0).sum()).to_numpy()
        grp_r = gb["r3"].transform(lambda s: (s > 0).sum()).to_numpy()
        grp_w = gb["ref"].transform("sum").to_numpy()
        w_exp = (df["ref"] * (df["d3"] > 0)).groupby(df["g"]).transform("sum").to_numpy()
        gl = df.groupby(["g", "lab"])
        lab_n = gl["d3"].transform(lambda s: (s > 0).sum()).to_numpy()
        lab_w = (df["ref"] * (df["d3"] > 0)).groupby([df["g"], df["lab"]]).transform("sum").to_numpy()
        own = (d3 > 0).astype(float)  # nul sur les lignes calmes (B sans déclaration de k-5 à k)
        autres_n = grp_n - own
        autres_r = grp_r - (r3 > 0)
        poids = (w_exp - ref * own) / np.maximum(grp_w - ref, 1e-9)
        autres_labo_n = autres_n - (lab_n - own)
        poids_autre_labo = (w_exp - lab_w) / np.maximum(grp_w - ref, 1e-9)
        hist24 = somme(cD, max(k - 23, 0), k)
        depuis = np.where(cD[:, k + 1] > 0, k - (np.argmax(D[:, : k + 1][:, ::-1] > 0, axis=1)), 99)
        out = pd.DataFrame({
            "cis": meta.index, "g": gid, "k": k, "y": cible.astype(int),
            "log_ventes": np.log1p(ref), "part_groupe": ref / np.maximum(grp_w, 1e-9), "taille_groupe": np.log1p(gsize.reindex(meta["groupe_generique"]).to_numpy()),
            "hist24": hist24, "depuis_derniere": np.minimum(depuis, 99), "groupe_hist12": somme(cD, max(k - 14, 0), k - 3).astype(float) * 0 + pd.Series(somme(cD, max(k - 14, 0), k - 3)).groupby(gid).transform("sum").to_numpy(),
            "exp_autres_n": autres_n, "exp_autres_rupture": autres_r, "exp_poids": poids,
            "exp_autre_labo_n": np.maximum(autres_labo_n, 0), "exp_poids_autre_labo": np.maximum(poids_autre_labo, 0),
        })[calm]
        ligne.append(out)
    X = pd.concat(ligne, ignore_index=True)
    X["exposé"] = (X["exp_autres_n"] > 0).astype(int)
    X["mois_num"] = ((X["k"] + 5) % 12 + 1).astype(float)
    pan = panel[["atc5", "mi"] + colonnes(["historique", "demande", "marche", "prix", "cascade"])].copy()
    pan["k"] = pan["mi"] - (2020 * 12 + 6) + 2020 * 12 - 2020 * 12 + 0  # mi = (annee-2020)*12+mois ; k = mi - 6
    pan["k"] = pan["mi"] - 6 + 1  # panel au mois précédent : k correspond à m-1 → clé m = mi+1-6
    X = X.merge(meta[["atc5"]].reset_index(), on="cis", how="left").merge(pan.drop(columns="mi"), on=["atc5", "k"], how="left")
    pcols = colonnes(["historique", "demande", "marche", "prix", "cascade"])
    X[pcols] = X[pcols].astype(float).fillna(0.0)
    print(f"\nQ2 diffusion : {len(X)} lignes (médicament, mois), {X['y'].mean():.2%} déclarés dans les 3 mois ; "
          f"{X['exposé'].mean():.1%} exposés (taux {X.loc[X['exposé'] == 1, 'y'].mean():.2%} contre {X.loc[X['exposé'] == 0, 'y'].mean():.2%})")
    jeu_b = ["log_ventes", "part_groupe", "taille_groupe", "hist24", "depuis_derniere", "groupe_hist12", "mois_num"] + pcols
    jeu_e = ["exp_autres_n", "exp_autres_rupture", "exp_poids", "exp_autre_labo_n", "exp_poids_autre_labo"]
    ens = {"exposition seule": jeu_e, "B et groupe (sans exposition)": jeu_b, "B + groupe + exposition": jeu_b + jeu_e}
    starts = [(2023 - 2020) * 12 + 1 - 6, (2023 - 2020) * 12 + 7 - 6, (2024 - 2020) * 12 + 1 - 6]  # début des fenêtres (indice k)
    R = {"n": int(len(X)), "taux": float(X["y"].mean()), "taux_expose": float(X.loc[X["exposé"] == 1, "y"].mean()),
         "taux_non_expose": float(X.loc[X["exposé"] == 0, "y"].mean()), "ensembles": {}}
    sc = {}
    tst = np.zeros(len(X), bool)
    for s in starts:
        tst |= ((X["k"] >= s) & (X["k"] < s + (6 if s != starts[-1] else 9))).to_numpy()
    for nom, F in ens.items():
        for nom_m, fab in {"logistique": logit(0.05), "LightGBM": lgbm(), "forêt": foret()}.items():
            sv = np.full(len(X), np.nan)
            for i, s in enumerate(starts):
                a = (X["k"] <= s - 4).to_numpy()
                b = ((X["k"] >= s) & (X["k"] < s + (6 if i < 2 else 9))).to_numpy()
                sv[b] = fab().fit(X.loc[a, F], X.loc[a, "y"]).predict_proba(X.loc[b, F])[:, 1]
            sc[(nom, nom_m)] = sv[tst]
    y = X.loc[tst, "y"].to_numpy()
    grp_t = X.loc[tst, "g"].to_numpy()
    ref = sc[("B et groupe (sans exposition)", "logistique")]
    print(f"  test : {int(tst.sum())} lignes, {int(y.sum())} positives ({y.mean():.2%})")
    for (nom, nom_m), s in sc.items():
        r = {"auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)), **ic_auc(y, s, grp_t, ref)}
        R["ensembles"][f"{nom} · {nom_m}"] = r
        print(f"  {nom:32} {nom_m:11} AUC {r['auc']:.3f} [{r['auc_ic95'][0]:.3f}-{r['auc_ic95'][1]:.3f}]  PR-AUC {r['pr_auc']:.3f}  "
              f"écart à « sans exposition » logistique [{r['ecart_ic95'][0]:+.3f}; {r['ecart_ic95'][1]:+.3f}]")
    # Effet de l'exposition à caractéristiques égales : coefficients standardisés de la logistique complète (tout le jeu)
    F = jeu_b + jeu_e
    mod = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000)).fit(X[F], X["y"])
    coef = pd.Series(mod[-1].coef_[0], index=F).sort_values(key=np.abs, ascending=False)
    R["coefficients_logistique_standardises"] = {k: float(v) for k, v in coef.head(12).items()}
    print("  Coefficients (logistique, variables standardisées) :", {k: round(float(v), 3) for k, v in coef.head(10).items()})
    return R


def main():
    panel = preparer()
    R = {"q3": q3(panel), "q2": q2(panel)}
    (SORTIE / "modeles_q2_q3.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("\nÉcrit : data/resultats/modeles_q2_q3.json")


if __name__ == "__main__":
    main()
