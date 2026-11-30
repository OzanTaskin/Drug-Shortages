"""Q3 reformulée en prospectif : quels médicaments (CIS) seront en RUPTURE AVÉRÉE dans les 3 prochains mois ?

Usage (depuis dataset/) :
    python -m analyse.q3_prospective        # écrit data/resultats/q3_prospective.json

Grain (CIS, mois m), m de 11/2021 à 09/2024 (cible jusqu'à m+3 <= 12/2024). Déclarations ANSM sans doublon.
  - Population A « calmes » : aucune déclaration de m-5 à m. Cibles : y_rupture = déclaration `rupture` dans m+1..m+3 ;
    y_any = n'importe quelle déclaration dans m+1..m+3 (pour comparer la prédictibilité).
  - Population B « escalade » : au moins une déclaration `risque` de m-2 à m, aucune `rupture` de m-2 à m ;
    cible = `rupture` dans m+1..m+3.
Variables connues à m : ventes du CIS retardées de 7 mois, laboratoire (taille, historique), forme, groupe générique
(taille, part), historique du CIS / de la substance / du labo, pression du groupe, panel substance au mois m-1, mois,
taux global récent de ruptures. Validation : fenêtres de test 01/2023, 07/2023 (6 mois), 01/2024 (9 mois) ; entraînement
arrêté 4 mois avant le début du test. IC 95 % : rééchantillonnage des substances.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeles import colonnes
from .modeles_riches import NOUVEAU, SORTIE, preparer

warnings.filterwarnings("ignore")
CLEAN = SORTIE.parent / "clean"
CAUSES = ["cause_production", "cause_demande", "cause_approvisionnement", "cause_qualite", "cause_reglementaire",
          "cause_logistique", "cause_arret", "cause_autre"]


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def lgbm():
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=60,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1,
                              random_state=0, n_jobs=4)


def foret():
    return RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=40, max_samples=0.4, n_jobs=4, random_state=0)


def auc_vite(y, s):
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ----------------------------------------------------------------------------------------------------------------------
def construire():
    c = pd.read_parquet(CLEAN / "consommation_cip_mensuelle.parquet", columns=["cis", "atc5", "groupe_generique", "mois", "boites"])
    c = c.dropna(subset=["cis"])
    meta = c.groupby("cis").agg(atc5=("atc5", "first"), groupe=("groupe_generique", "first"))
    spec = pd.read_parquet(CLEAN / "bdpm_specialites.parquet")[["cis", "forme", "titulaires"]].drop_duplicates("cis").set_index("cis")
    meta["labo"] = spec["titulaires"].reindex(meta.index).fillna("?").str.split(";").str[0].str.strip().str.lower()
    meta["forme"] = spec["forme"].reindex(meta.index).fillna("").str.lower()
    n = len(meta)
    cis_pos = pd.Series(np.arange(n), index=meta.index)
    gid = pd.factorize(meta["groupe"].where(meta["groupe"].notna(), "g_" + meta.index.to_series()))[0]
    sid = pd.factorize(meta["atc5"].where(meta["atc5"].notna(), "s_" + meta.index.to_series()))[0]
    lid = pd.factorize(meta["labo"])[0]
    gsize = np.bincount(gid)[gid]
    lsize = np.bincount(lid)[lid]
    mois = pd.date_range("2020-06-01", "2024-12-01", freq="MS")
    T = len(mois)
    B = (c.groupby(["cis", "mois"])["boites"].sum().clip(lower=0).unstack().reindex(index=meta.index, columns=mois).fillna(0.0))
    d = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    d = d[~d["doublon"]].copy()
    couv = d["cis"].isin(meta.index).mean()
    d = d[d["cis"].isin(meta.index)].copy()
    d["k"] = (d["date_declaration"].dt.year - 2020) * 12 + d["date_declaration"].dt.month - 6
    d = d[(d["k"] >= 0) & (d["k"] < T)]
    p = cis_pos[d["cis"]].to_numpy(); k = d["k"].to_numpy()
    D = np.zeros((n, T)); Rp = np.zeros((n, T)); Ri = np.zeros((n, T))
    np.add.at(D, (p, k), 1)
    isr = (d["classification"] == "rupture").to_numpy()
    np.add.at(Rp, (p[isr], k[isr]), 1)
    np.add.at(Ri, (p[~isr], k[~isr]), 1)
    CC = {}
    for cz in CAUSES:
        M = np.zeros((n, T)); f = d[cz].to_numpy().astype(bool)
        np.add.at(M, (p[f], k[f]), 1); CC[cz] = M
    cum = lambda M: np.concatenate([np.zeros((M.shape[0], 1)), np.cumsum(M, axis=1)], axis=1)  # noqa: E731
    cD, cR, cRi, cV = cum(D), cum(Rp), cum(Ri), cum(B.to_numpy())
    cC = {a: cum(M) for a, M in CC.items()}
    S = lambda C, a, b: C[:, b + 1] - C[:, max(a, 0)] if b >= 0 else np.zeros(C.shape[0])  # noqa: E731
    forme = meta["forme"]
    inj = forme.str.contains("inject|perfusion").to_numpy().astype(float)
    ora = forme.str.contains("comprimé|gélule|capsule").to_numpy().astype(float)
    bc = lambda idx, w: np.bincount(idx, weights=w, minlength=idx.max() + 1)[idx]  # noqa: E731
    lignes = []
    for kk in range(17, T - 3):
        ref = S(cV, kk - 12, kk - 7) / 6.0
        old = S(cV, kk - 24, kk - 19) / 6.0 if kk >= 24 else ref
        d3 = S(cD, kk - 2, kk); r3 = S(cR, kk - 2, kk); ri3 = S(cRi, kk - 2, kk)
        d6 = S(cD, kk - 5, kk)
        own3 = (d3 > 0).astype(float); ownr3 = (r3 > 0).astype(float)
        gw = bc(gid, ref)
        own_cum_d, own_cum_r = cD[:, kk + 1], cR[:, kk + 1]
        s_cum_d, s_cum_r = bc(sid, own_cum_d), bc(sid, own_cum_r)
        l_cum_d, l_cum_r = bc(lid, own_cum_d), bc(lid, own_cum_r)
        l12 = bc(lid, S(cD, kk - 11, kk))
        dall = d3.sum(); rall = r3.sum()
        d24 = S(cD, kk - 23, kk); r24 = S(cR, kk - 23, kk)
        last = np.where(d3 > 0, 0, 99).astype(float)
        idxD = np.where(D[:, : kk + 1] > 0, np.arange(kk + 1)[None, :], -1).max(axis=1)
        depuis = np.where(idxD >= 0, kk - idxD, 99).astype(float)
        out = pd.DataFrame({
            "cis": meta.index, "atc5": meta["atc5"].to_numpy(), "k": kk,
            "y_rupture": (S(cR, kk + 1, kk + 3) > 0).astype(int), "y_any": (S(cD, kk + 1, kk + 3) > 0).astype(int),
            "calme": (d6 == 0), "esc": ((ri3 > 0) & (r3 == 0)),
            # ventes (retard 7 mois)
            "log_ventes": np.log1p(ref), "tend_ventes": np.log1p(ref) - np.log1p(old),
            # forme, labo
            "f_injectable": inj, "f_oral": ora, "labo_taille": np.log1p(lsize),
            "labo_decl12": np.log1p(l12), "labo_decl12_par_cis": l12 / lsize,
            "labo_part_rupt": np.where(l_cum_d > 0, l_cum_r / np.maximum(l_cum_d, 1), -1.0),
            # groupe
            "taille_groupe": np.log1p(gsize), "part_groupe": ref / np.maximum(gw, 1e-9),
            "grp_autres_decl3": bc(gid, own3) - own3, "grp_autres_rupt3": bc(gid, ownr3) - ownr3,
            "grp_poids_decl": (bc(gid, ref * own3) - ref * own3) / np.maximum(gw - ref, 1e-9),
            # historique CIS / substance
            "cis_decl24": d24, "cis_rupt24": r24, "cis_decl_cum": own_cum_d,
            "cis_part_rupt": np.where(own_cum_d > 0, own_cum_r / np.maximum(own_cum_d, 1), -1.0),
            "cis_depuis": depuis, "mois_obs": np.minimum(kk - 10, 24),
            "sub_decl12": np.log1p(bc(sid, S(cD, kk - 11, kk))), "sub_decl_cum": np.log1p(s_cum_d),
            "sub_part_rupt": np.where(s_cum_d > 0, s_cum_r / np.maximum(s_cum_d, 1), -1.0),
            "sub_nb_cis_decl3": bc(sid, own3), "sub_nb_cis_rupt3": bc(sid, ownr3),
            # contexte global (causal)
            "glob_part_rupt3": (rall / dall) if dall >= 20 else np.nan, "glob_nb3": np.log1p(dall),
            "mois_num": float((kk + 5) % 12 + 1),
            # escalade
            "n_risque3": ri3, "n_decl3": d3, "mois_depuis_decl": last,
            **{f"e_{cz}": (S(cC[cz], kk - 2, kk) > 0).astype(float) for cz in CAUSES},
            "mois_k": mois[kk], "mois_prec": mois[kk - 1],
        })
        out["glob_part_rupt3"] = out["glob_part_rupt3"].fillna(0.35)
        lignes.append(out[out["calme"] | out["esc"]])
    X = pd.concat(lignes, ignore_index=True)
    return X, d, meta, couv, n


def ajouter_panel(X, panel):
    cols = colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"]) + NOUVEAU["dynamique"] + ["te_global12"]
    pan = panel[["atc5", "mois"] + cols].rename(columns={"mois": "mois_prec"})
    X = X.merge(pan, on=["atc5", "mois_prec"], how="left")
    X["dans_panel"] = X[cols[0]].notna().astype(float)
    X[cols] = X[cols].astype(float).fillna(0.0)
    return X, cols


def evaluer(items, groupes, paires, n_boot=150, graine=0):
    """items: nom -> (y, s, top1, top5) ; IC 95 % par rééchantillonnage des groupes (substances)."""
    rng = np.random.default_rng(graine)
    codes = pd.factorize(groupes)[0]
    ordre = np.argsort(codes, kind="stable")
    bornes = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    G = len(bornes) - 1
    y0 = next(iter(items.values()))[0]
    res = {k: {"auc": [], "p1": [], "p5": [], "cap5": []} for k in items}
    diff = {p: [] for p in paires}
    for _ in range(n_boot):
        tir = rng.integers(0, G, G)
        l = np.concatenate([ordre[bornes[g]:bornes[g + 1]] for g in tir])
        if y0[l].sum() < 5:
            continue
        a = {}
        for k, (y, s, t1, t5) in items.items():
            yl = y[l]
            a[k] = auc_vite(yl, s[l])
            res[k]["auc"].append(a[k])
            res[k]["p1"].append(yl[t1[l]].mean() if t1[l].any() else np.nan)
            res[k]["p5"].append(yl[t5[l]].mean() if t5[l].any() else np.nan)
            res[k]["cap5"].append(yl[t5[l]].sum() / max(yl.sum(), 1))
        for (u, v) in paires:
            diff[(u, v)].append(a[u] - a[v])
    ic = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]  # noqa: E731
    out = {}
    for k, (y, s, t1, t5) in items.items():
        out[k] = {"auc": float(auc_vite(y, s)), "auc_ic95": ic(res[k]["auc"]),
                  "pr_auc": float(average_precision_score(y, s)), "taux_base": float(y.mean()),
                  "precision_top1pct": float(y[t1].mean()), "precision_top1pct_ic95": ic(res[k]["p1"]),
                  "precision_top5pct": float(y[t5].mean()), "precision_top5pct_ic95": ic(res[k]["p5"]),
                  "lift_top1pct": float(y[t1].mean() / max(y.mean(), 1e-12)),
                  "lift_top5pct": float(y[t5].mean() / max(y.mean(), 1e-12)),
                  "part_positifs_dans_top5pct": float(y[t5].sum() / max(y.sum(), 1))}
    dd = {f"{u} - {v}": {"ecart_auc": float(out[u]["auc"] - out[v]["auc"]), "ic95": ic(diff[(u, v)])} for (u, v) in paires}
    return out, dd


def top_par_fenetre(s, fen, q):
    flag = np.zeros(len(s), bool)
    for w in np.unique(fen):
        m = fen == w
        seuil = np.quantile(s[m], 1 - q)
        flag |= m & (s >= seuil)
    return flag


def glisser(P, cible, F, regle, starts, ends, forets=True):
    """Scores hors échantillon par fenêtre ; renvoie dict modèle -> scores (lignes de test, ordre de P) + masque test."""
    tst = np.zeros(len(P), bool)
    fen = np.full(len(P), -1)
    modeles = {"constante": None, "règle d'historique": None, "logistique": logit, "LightGBM": lgbm}
    if forets:
        modeles["forêt"] = foret
    sc = {m: np.zeros(len(P)) for m in modeles}
    for i, (s, e) in enumerate(zip(starts, ends)):
        a = (P["k"] <= s - 4).to_numpy(); b = ((P["k"] >= s) & (P["k"] <= e)).to_numpy()
        tst |= b; fen[b] = i
        y = P.loc[a, cible].to_numpy()
        for m, fab in modeles.items():
            if m == "constante":
                sc[m][b] = y.mean()
            elif m == "règle d'historique":
                sc[m][b] = regle(P.loc[b])
            else:
                sc[m][b] = fab().fit(P.loc[a, F], y).predict_proba(P.loc[b, F])[:, 1]
    return {m: v[tst] for m, v in sc.items()}, tst, fen[tst]


def analyse_population(P, F, cibles, regles, starts, ends, nom, paires_extra=()):
    R = {"n_lignes": int(len(P)), "n_cis": int(P["cis"].nunique()), "n_substances": int(P["atc5"].nunique()),
         "cibles": {}}
    items_all, scores_all, tst_ref = {}, {}, None
    for cible in cibles:
        sc, tst, fen = glisser(P, cible, F, regles[cible], starts, ends)
        y = P.loc[tst, cible].to_numpy()
        scores_all[cible] = (sc, y, fen)
        tst_ref = tst
        R["cibles"][cible] = {"n_train_total": int(P[cible].size), "taux_total": float(P[cible].mean()),
                              "taux_test": float(y.mean()), "n_test": int(tst.sum()), "positifs_test": int(y.sum()),
                              "taux_par_fenetre": {str(i): float(y[fen == i].mean()) for i in np.unique(fen)}}
        for m, s in sc.items():
            items_all[f"{cible} · {m}"] = (y, s, top_par_fenetre(s, fen, 0.01), top_par_fenetre(s, fen, 0.05))
        print(f"  [{nom}] {cible}: test n={int(tst.sum())}, positifs={int(y.sum())} ({y.mean():.2%})", flush=True)
    grp = P.loc[tst_ref, "atc5"].fillna("?").to_numpy()
    paires = []
    for cible in cibles:
        paires += [(f"{cible} · LightGBM", f"{cible} · logistique"), (f"{cible} · LightGBM", f"{cible} · règle d'historique"),
                   (f"{cible} · forêt", f"{cible} · logistique")]
    paires += list(paires_extra)
    ev, dd = evaluer(items_all, grp, paires)
    for cible in cibles:
        R["cibles"][cible]["modeles"] = {m: ev[f"{cible} · {m}"] for m in scores_all[cible][0]}
        for m in scores_all[cible][0]:
            r = ev[f"{cible} · {m}"]
            print(f"   {cible:10} {m:20} AUC {r['auc']:.3f} [{r['auc_ic95'][0]:.3f}-{r['auc_ic95'][1]:.3f}] PR {r['pr_auc']:.3f} "
                  f"(base {r['taux_base']:.3f}) p@1% {r['precision_top1pct']:.3f} p@5% {r['precision_top5pct']:.3f} "
                  f"lift5% {r['lift_top5pct']:.1f}", flush=True)
    R["ecarts_auc_apparies"] = dd
    for k, v in dd.items():
        print(f"   écart {k}: {v['ecart_auc']:+.3f} [{v['ic95'][0]:+.3f}; {v['ic95'][1]:+.3f}]")
    return R


def main():
    panel = preparer()
    X, d, meta, couv, n_univ = construire()
    X, pcols = ajouter_panel(X, panel)
    base = ["log_ventes", "tend_ventes", "f_injectable", "f_oral", "labo_taille", "labo_decl12", "labo_decl12_par_cis", "labo_part_rupt",
            "taille_groupe", "part_groupe", "grp_autres_decl3", "grp_autres_rupt3", "grp_poids_decl", "cis_decl24", "cis_rupt24",
            "cis_decl_cum", "cis_part_rupt", "cis_depuis", "mois_obs", "sub_decl12", "sub_decl_cum", "sub_part_rupt",
            "sub_nb_cis_decl3", "sub_nb_cis_rupt3", "glob_part_rupt3", "glob_nb3", "mois_num", "dans_panel"] + pcols
    F_esc = base + ["n_risque3", "n_decl3", "mois_depuis_decl"] + [f"e_{c}" for c in CAUSES]
    hist = ["cis_decl24", "cis_rupt24", "cis_decl_cum", "cis_part_rupt", "cis_depuis", "sub_decl12", "sub_decl_cum", "sub_part_rupt",
            "sub_nb_cis_decl3", "sub_nb_cis_rupt3", "labo_decl12", "labo_decl12_par_cis", "labo_part_rupt"]
    starts = [(2023 - 2020) * 12 + 1 - 6, (2023 - 2020) * 12 + 7 - 6, (2024 - 2020) * 12 + 1 - 6]
    ends = [starts[0] + 5, starts[1] + 5, 51]
    A = X[X["calme"]].reset_index(drop=True); E = X[X["esc"]].reset_index(drop=True)
    R = {"definitions": {
        "grain": "(CIS, mois m), m de 2021-11 à 2024-09 ; déclarations ANSM sans doublon (data.ansm)",
        "A_calmes": "aucune déclaration de m-5 à m ; y_rupture = déclaration classification=rupture dans m+1..m+3 ; y_any = toute déclaration dans m+1..m+3",
        "B_escalade": "au moins une déclaration risque dans m-2..m et aucune rupture dans m-2..m ; cible = rupture dans m+1..m+3",
        "univers": f"{n_univ} CIS présents dans les ventes ; {couv:.1%} des déclarations non doublons rattachées",
        "fenetres_test": ["2023-01..2023-06", "2023-07..2023-12", "2024-01..2024-09"], "entrainement": "k <= début du test - 4 mois",
        "ic": "95 %, 150 rééchantillonnages des substances (atc5)"}}
    print(f"Univers {n_univ} CIS ; couverture des déclarations {couv:.1%} ; calmes {len(A)} lignes, escalade {len(E)} lignes")
    # --- A : calmes
    regle_r = lambda P: (P["cis_rupt24"] + 0.1 * P["cis_decl24"] + 0.01 * np.maximum(P["sub_part_rupt"], 0)).to_numpy()  # noqa: E731
    regle_a = lambda P: (P["cis_decl24"] + 0.1 * P["sub_decl12"]).to_numpy()  # noqa: E731
    print("\nA. Calmes")
    R["A_calmes"] = analyse_population(A, base, ["y_rupture", "y_any"], {"y_rupture": regle_r, "y_any": regle_a}, starts, ends, "A")
    # Prévalence et prédictibilité de la rupture parmi les futurs déclarés (conditionnel)
    sub = A[A["y_any"] == 1]
    R["A_calmes"]["part_rupture_parmi_futurs_declares"] = float(sub["y_rupture"].mean())
    # Ablation : sans historique
    sans = [c for c in base if c not in hist]
    abl = {}
    for cible in ["y_rupture", "y_any"]:
        for nom, F in {"tout": base, "sans historique": sans}.items():
            sc, tst, fen = glisser(A, cible, F, regle_r, starts, ends, forets=False)
            y = A.loc[tst, cible].to_numpy()
            e = evaluer({"x": (y, sc["LightGBM"], top_par_fenetre(sc["LightGBM"], fen, 0.01), top_par_fenetre(sc["LightGBM"], fen, 0.05))},
                        A.loc[tst, "atc5"].fillna("?").to_numpy(), [], n_boot=100)[0]["x"]
            abl[f"{cible} · LightGBM · {nom}"] = {k: e[k] for k in ["auc", "auc_ic95", "precision_top1pct", "precision_top5pct", "lift_top5pct"]}
            print(f"   ablation {cible} {nom}: AUC {e['auc']:.3f} [{e['auc_ic95'][0]:.3f}-{e['auc_ic95'][1]:.3f}]", flush=True)
    R["A_calmes"]["ablation_historique_lightgbm"] = abl
    # Importance
    m = lgbm().fit(A.loc[A["k"] <= 47, base], A.loc[A["k"] <= 47, "y_rupture"])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=base).sort_values(ascending=False)
    R["A_calmes"]["importance_gain_top12_y_rupture"] = {k: float(v / imp.sum()) for k, v in imp.head(12).items()}
    print("   importance:", {k: round(v, 3) for k, v in R["A_calmes"]["importance_gain_top12_y_rupture"].items()})
    # --- B : escalade
    print("\nB. Escalade risque -> rupture")
    regle_e = lambda P: (P["cis_rupt24"] + 0.3 * P["n_risque3"] + 0.01 * np.maximum(P["sub_part_rupt"], 0)).to_numpy()  # noqa: E731
    R["B_escalade"] = analyse_population(E, F_esc, ["y_rupture"], {"y_rupture": regle_e}, starts, ends, "B")
    E_sans = [c for c in F_esc if c not in hist and not c.startswith("e_") and c not in ["n_risque3", "n_decl3", "mois_depuis_decl"]]
    for nom, F in {"sans historique": [c for c in F_esc if c not in hist], "causes seules": [f"e_{c}" for c in CAUSES]}.items():
        sc, tst, fen = glisser(E, "y_rupture", F, regle_e, starts, ends, forets=False)
        y = E.loc[tst, "y_rupture"].to_numpy()
        e = evaluer({"x": (y, sc["LightGBM"], top_par_fenetre(sc["LightGBM"], fen, 0.01), top_par_fenetre(sc["LightGBM"], fen, 0.05))},
                    E.loc[tst, "atc5"].fillna("?").to_numpy(), [], n_boot=100)[0]["x"]
        R["B_escalade"].setdefault("ablation_lightgbm", {})[nom] = {k: e[k] for k in ["auc", "auc_ic95", "precision_top5pct"]}
        print(f"   ablation escalade {nom}: AUC {e['auc']:.3f} [{e['auc_ic95'][0]:.3f}-{e['auc_ic95'][1]:.3f}]", flush=True)
    m = lgbm().fit(E.loc[E["k"] <= 47, F_esc], E.loc[E["k"] <= 47, "y_rupture"])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=F_esc).sort_values(ascending=False)
    R["B_escalade"]["importance_gain_top12"] = {k: float(v / imp.sum()) for k, v in imp.head(12).items()}
    print("   importance:", {k: round(v, 3) for k, v in R["B_escalade"]["importance_gain_top12"].items()})

    # --- Escalade au grain de la déclaration : délai et facteurs
    d = d.sort_values("date_declaration").reset_index(drop=True)
    fin = pd.Timestamp("2024-12-31")
    rup = d[d["classification"] == "rupture"][["cis", "date_declaration"]].rename(columns={"date_declaration": "date_rupt"}).sort_values("date_rupt")
    ris = d[d["classification"] == "risque"].copy().sort_values("date_declaration")
    ris = pd.merge_asof(ris, rup, left_on="date_declaration", right_on="date_rupt", by="cis", direction="forward", allow_exact_matches=False)
    ris["delai"] = (ris["date_rupt"] - ris["date_declaration"]).dt.days
    ris["esc90"] = (ris["delai"] <= 90).astype(int)
    ris["duree"] = ris["delai"].fillna((fin - ris["date_declaration"]).dt.days)
    ris["evt"] = ris["delai"].notna().astype(int)
    kmf = KaplanMeierFitter().fit(ris["duree"], ris["evt"])
    ok = ris[ris["date_declaration"] <= pd.Timestamp("2024-09-30")].copy()
    esc = {"n_declarations_risque": int(len(ris)), "part_escaladee_90j": float(ok["esc90"].mean()),
           "part_escaladee_jamais_observee": float(1 - ris["evt"].mean()),
           "delai_median_jours_parmi_escaladees_90j": float(ok.loc[ok["esc90"] == 1, "delai"].median()),
           "delai_median_jours_parmi_toutes_escaladees": float(ris["delai"].median()),
           "km_prob_rupture_a_30_90_180_365j": {str(t): float(1 - kmf.predict(t)) for t in (30, 90, 180, 365)},
           "km_mediane_jours": (None if not np.isfinite(kmf.median_survival_time_) else float(kmf.median_survival_time_))}
    ok["famille_cause"] = ok["famille_cause"].astype(str)
    ok["annee"] = ok["date_declaration"].dt.year
    ok = ok.merge(meta[["forme"]], left_on="cis", right_index=True, how="left")
    ok["type_forme"] = np.where(ok["forme"].str.contains("inject|perfusion", na=False), "injectable",
                                np.where(ok["forme"].str.contains("comprimé|gélule|capsule", na=False), "oral", "autre"))
    ok["cis_prec_rupt"] = ok.merge(
        d[d["classification"] == "rupture"].groupby("cis")["date_declaration"].min().rename("premiere_rupt"),
        left_on="cis", right_index=True, how="left")["premiere_rupt"].lt(ok["date_declaration"]).to_numpy()
    ok["nb_prec"] = ok.groupby("cis").cumcount()
    ok["labo_grand"] = ok["cis"].map(meta["labo"]).map(meta["labo"].value_counts()) >= 30
    fact = {}
    for col in ["annee", "famille_cause", "type_forme", "cis_prec_rupt", "labo_grand"]:
        t = ok.groupby(col)["esc90"].agg(["mean", "size"])
        fact[col] = {str(i): {"taux_escalade_90j": float(r["mean"]), "n": int(r["size"])} for i, r in t.iterrows() if r["size"] >= 30}
    ok["nb_prec_cl"] = pd.cut(ok["nb_prec"], [-1, 0, 2, 100], labels=["0", "1-2", "3+"])
    t = ok.groupby("nb_prec_cl", observed=True)["esc90"].agg(["mean", "size"])
    fact["nb_declarations_precedentes"] = {str(i): {"taux_escalade_90j": float(r["mean"]), "n": int(r["size"])} for i, r in t.iterrows()}
    esc["facteurs"] = fact
    R["escalade_delai_facteurs"] = esc
    print("\nEscalade (déclarations risque) :", {k: v for k, v in esc.items() if k != "facteurs"})
    for k, v in fact.items():
        print("  ", k, {a: (round(b["taux_escalade_90j"], 3), b["n"]) for a, b in v.items()})

    # --- Dérive : 44 % -> 26 %
    d["annee"] = d["date_declaration"].dt.year
    d["rupt"] = (d["classification"] == "rupture").astype(int)
    d["premiere"] = d.groupby("cis").cumcount() == 0
    dr = {"part_rupture_par_annee": d.groupby("annee")["rupt"].mean().round(4).to_dict(),
          "nb_declarations_par_annee": d.groupby("annee").size().to_dict(),
          "nb_ruptures_par_annee": d.groupby("annee")["rupt"].sum().to_dict(),
          "nb_risques_par_annee": d.groupby("annee")["rupt"].apply(lambda s: int((1 - s).sum())).to_dict(),
          "part_rupture_premieres_declarations_par_annee": d[d["premiere"]].groupby("annee")["rupt"].mean().round(4).to_dict(),
          "part_rupture_redeclarations_par_annee": d[~d["premiere"]].groupby("annee")["rupt"].mean().round(4).to_dict(),
          "part_rupture_par_famille_et_annee": {str(f): g.groupby("annee")["rupt"].mean().round(3).to_dict()
                                                for f, g in d.groupby(d["famille_cause"].astype(str)) if len(g) > 300},
          "escalade_90j_par_annee_declaration_risque": {int(k): float(v) for k, v in fact["annee"].items() and
                                                          {a: b["taux_escalade_90j"] for a, b in fact["annee"].items()}.items()}}
    R["derive"] = dr
    print("\nDérive:", json.dumps(dr, default=float, ensure_ascii=False)[:1800])
    (SORTIE / "q3_prospective.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("\nÉcrit : data/resultats/q3_prospective.json")


if __name__ == "__main__":
    main()
