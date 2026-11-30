"""Question principale reformulée au grain MÉDICAMENT (CIS) : lesquels seront déclarés en pénurie à l'ANSM sous 3 mois ?

Usage (depuis dataset/) :
    python -m analyse.q1_medicament        # écrit data/resultats/q1_medicament.json

Population : (CIS, mois m) pour tous les CIS vendus (Medic'AM) dans les 12 mois visibles à m (ventes retardées de LAG mois),
calmes : aucune déclaration data.ansm de m-5 à m (variante : m-11 à m). Cible : au moins une déclaration de m+1 à m+3.
Déclarations observées de 05/2021 à 12/2024 : m va de 10/2021 à 09/2024 (04/2022 pour la variante 12 mois).
Validation glissante : fenêtres de 6 mois à partir de 01/2023, entraînement arrêté 4 mois avant (cible m'+3 < début).
IC 95 % : rééchantillonnage des SUBSTANCES (les CIS d'une substance se ressemblent). Aucune variable postérieure à m :
ventes retardées de LAG mois (vérifié contre les dates de publication Medic'AM), déclarations jusqu'à m, panel à m-1.
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeles import CALME, CIBLE, FAMILLES, colonnes
from .modeles_riches import NOUVEAU, SORTIE, preparer

warnings.filterwarnings("ignore")
CLEAN = SORTIE.parent / "clean"
LAG = 8                 # mois de retard des ventes (7 demandé ; 8 est le minimum strictement causal, voir verifier_lag)
K0 = 28                 # indice de 05/2021 (début des déclarations) ; indice 0 = 01/2019
T = 72                  # 01/2019 → 12/2024
STARTS = [48, 54, 60, 66]  # 01/2023, 07/2023, 01/2024, 07/2024 ; dernier m = 68 (09/2024)
KMAX = T - 4


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def lgbm():
    return lgb.LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, max_depth=5, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1,
                              random_state=0, n_jobs=4)


def foret():
    return RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=60, max_samples=0.4, n_jobs=4,
                                  random_state=0)


# ---------------------------------------------------------------------------------------------------------------------
def verifier_lag(c, lag):
    """Pour chaque m de la période de test et d'entraînement, dernier mois de ventes publié à la fin de m ; retard requis."""
    pub = c.groupby("semestre").agg(pub=("publication", "first"), fin=("mois", "max"))
    req = {}
    for k in range(K0, T):
        fin_m = pd.Timestamp(2019 + k // 12, k % 12 + 1, 1) + pd.offsets.MonthEnd(0)
        dispo = pub[pub["pub"] <= fin_m]["fin"].max()
        mk = pd.Timestamp(2019 + k // 12, k % 12 + 1, 1)
        req[k] = (mk.year - dispo.year) * 12 + mk.month - dispo.month
    pire = max(req.values())
    viol = [k for k, v in req.items() if v > lag]
    return {"retard_requis_max": int(pire), "retard_utilise": lag, "mois_violant": len(viol)}


def construire(lag=LAG):
    c = pd.read_parquet(CLEAN / "consommation_cip_mensuelle.parquet",
                        columns=["cis", "atc5", "groupe_generique", "type_generique", "mois", "boites", "semestre", "publication"])
    check = verifier_lag(c, lag)
    c = c.dropna(subset=["cis"])
    c = c[(c["mois"] >= "2019-01-01") & (c["mois"] <= "2024-12-01")]
    c["k"] = (c["mois"].dt.year - 2019) * 12 + c["mois"].dt.month - 1
    c["boites"] = c["boites"].clip(lower=0)
    B = c.groupby(["cis", "k"])["boites"].sum().unstack().reindex(columns=range(T)).fillna(0.0)
    cis = B.index
    n = len(cis)
    mode = lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None  # noqa: E731
    vol_atc = c.groupby(["cis", "atc5"])["boites"].sum().reset_index().sort_values("boites").drop_duplicates("cis", keep="last")
    atc = vol_atc.set_index("cis")["atc5"].reindex(cis)
    grp = c.dropna(subset=["groupe_generique"]).groupby("cis")["groupe_generique"].agg(mode).reindex(cis)
    tg = c.dropna(subset=["type_generique"]).groupby("cis")["type_generique"].agg(lambda s: str(s.mode().iloc[0])).reindex(cis)
    spec = pd.read_parquet(CLEAN / "bdpm_specialites.parquet").drop_duplicates("cis").set_index("cis").reindex(cis)
    labo = spec["titulaires"].fillna("?").str.split(";").str[0].str.strip().str.lower()
    forme = spec["forme"].fillna("").str.lower()
    voies = spec["voies"].fillna("").str.lower()
    amm = spec["date_amm"]
    # déclarations
    d = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    d = d[~d["doublon"] & d["cis"].isin(cis)].copy()
    d["k"] = (d["date_declaration"].dt.year - 2019) * 12 + d["date_declaration"].dt.month - 1
    d = d[d["k"].between(0, T - 1)]
    pos = pd.Series(np.arange(n), index=cis)
    D = np.zeros((n, T))
    D[pos[d["cis"]].to_numpy(), d["k"].to_numpy()] = 1
    cum = lambda M: np.concatenate([np.zeros((M.shape[0], 1)), np.cumsum(M, axis=1)], axis=1)  # noqa: E731
    S = lambda C, a, b: C[:, b + 1] - C[:, a]  # noqa: E731
    Lg = np.log1p(B.to_numpy())
    cB, cD, cL, cL2, cN = cum(B.to_numpy()), cum(D), cum(Lg), cum(Lg ** 2), cum((B.to_numpy() > 0).astype(float))
    last = np.maximum.accumulate(np.where(D > 0, np.arange(T), -1), axis=1)
    lab_id = pd.factorize(labo)[0]
    aid = pd.factorize(atc)[0]  # -1 si inconnu
    gid = pd.factorize(grp)[0]
    f = {
        "f_injectable": forme.str.contains("inject|perfusion").to_numpy(float),
        "f_oral_solide": forme.str.contains("comprimé|gélule|capsule|lyophilisat oral").to_numpy(float),
        "f_oral_liquide": forme.str.contains("buvable|sirop").to_numpy(float),
        "f_ophtalmique": forme.str.contains("collyre|ophtalm").to_numpy(float),
        "f_cutanee": forme.str.contains("pommade|crème|gel|patch|emplâtre|cutan|lotion").to_numpy(float),
        "f_inhalee": forme.str.contains("inhal|aérosol|pression").to_numpy(float),
        "v_orale": voies.str.contains("orale").to_numpy(float),
        "v_iv": voies.str.contains("intraveineuse").to_numpy(float),
        "v_sc_im": voies.str.contains("sous-cutanée|intramusculaire").to_numpy(float),
        "v_cutanee": voies.str.contains("cutanée").to_numpy(float),
        "v_nb": voies.str.count(";").to_numpy(float) + 1,
        "g_princeps": (tg == "princeps").to_numpy(float),
        "g_generique": tg.isin(["generique", "generique_substituable", "complementarite_posologique"]).to_numpy(float),
        "a_groupe": (gid >= 0).astype(float),
    }
    nb = lambda ids, w, m: np.bincount(ids[m], weights=w[m], minlength=ids.max() + 2)  # noqa: E731
    lignes = []
    for k in range(K0 + 5, KMAX + 1):
        b0 = k - lag
        m6, m12 = S(cB, b0 - 5, b0) / 6, S(cB, b0 - 11, b0) / 12
        prev6 = S(cB, b0 - 11, b0 - 6) / 6
        active = m12 > 0
        calm5 = S(cD, k - 5, k) == 0
        calm12 = (S(cD, k - 11, k) == 0) & (k - 11 >= K0)
        mk = active & calm5
        mu = S(cL, b0 - 11, b0) / 12
        var = np.maximum(S(cL2, b0 - 11, b0) / 12 - mu ** 2, 0)
        everD = (S(cD, K0, k) > 0).astype(float)
        D12 = (S(cD, max(k - 11, K0), k) > 0).astype(float)
        out = {"cis": cis.to_numpy(), "k": k, "y": (S(cD, k + 1, k + 3) > 0).astype(int), "calm12": calm12.astype(int),
               "atc5": atc.to_numpy(), "aid": aid,
               # famille ventes
               "v_dernier": np.log1p(B.to_numpy()[:, b0]), "v6": np.log1p(m6), "v12": np.log1p(m12),
               "v_tendance": np.log1p(m6) - np.log1p(prev6), "v_volatilite": np.sqrt(var),
               "v_mois_zero": 12 - S(cN, b0 - 11, b0)}
        # laboratoire
        a_ = lab_id
        out["l_volume"] = np.log1p(nb(a_, m12, active)[a_])
        out["l_nb_cis"] = np.log1p(nb(a_, np.ones(n), active)[a_])
        out["l_nb_decl_passe"] = np.log1p(nb(a_, everD, np.ones(n, bool))[a_] - everD)
        out["l_nb_decl_12m"] = np.log1p(nb(a_, D12, np.ones(n, bool))[a_] - D12)
        out["l_part_decl"] = (nb(a_, everD, np.ones(n, bool))[a_] - everD) / np.maximum(nb(a_, np.ones(n), active)[a_], 1)
        # groupe générique et substance
        gm = gid >= 0
        gsum = nb(np.where(gm, gid, 0), m12, active & gm)
        gnum = nb(np.where(gm, gid, 0), np.ones(n), active & gm)
        out["g_taille"] = np.where(gm, np.log1p(gnum[np.where(gm, gid, 0)]), 0.0)
        out["g_part"] = np.where(gm, m12 / np.maximum(gsum[np.where(gm, gid, 0)], 1e-9), 0.0)
        am = aid >= 0
        ai = np.where(am, aid, 0)
        ssum = nb(ai, m12, active & am)
        out["s_nb_cis"] = np.where(am, np.log1p(nb(ai, np.ones(n), active & am)[ai]), 0.0)
        out["s_part"] = np.where(am, m12 / np.maximum(ssum[ai], 1e-9), 0.0)
        out["s_nd_12m"] = np.where(am, np.log1p(np.maximum(nb(ai, D12, am)[ai] - D12, 0)), 0.0)
        out["s_nd_passe"] = np.where(am, np.log1p(np.maximum(nb(ai, everD, am)[ai] - everD, 0)), 0.0)
        # historique du CIS
        out["h_cum"] = S(cD, K0, k)
        out["h_24"] = S(cD, max(k - 23, K0), k)
        out["h_depuis"] = np.where(last[:, k] >= 0, k - last[:, k], 99)
        out["anciennete_amm"] = np.clip(((pd.Timestamp(2019 + k // 12, k % 12 + 1, 1) - amm).dt.days / 365.25).fillna(10).to_numpy(), 0, 60)
        out["mois_num"] = float(k % 12 + 1)
        out.update(f)
        df = pd.DataFrame(out)[mk]
        lignes.append(df)
    X = pd.concat(lignes, ignore_index=True)
    X["labo"] = labo.reindex(X["cis"]).to_numpy()
    X["groupe"] = np.where(X["atc5"].notna(), X["atc5"], "cis:" + X["cis"])
    return X, check, {"n_cis": n, "decl_couvertes": float(d.shape[0] / 12275)}


FAMILLES_CIS = {
    "ventes du CIS": ["v_dernier", "v6", "v12", "v_tendance", "v_volatilite", "v_mois_zero"],
    "laboratoire": ["l_volume", "l_nb_cis", "l_nb_decl_passe", "l_nb_decl_12m", "l_part_decl"],
    "forme et voie": ["f_injectable", "f_oral_solide", "f_oral_liquide", "f_ophtalmique", "f_cutanee", "f_inhalee", "v_orale", "v_iv",
                      "v_sc_im", "v_cutanee", "v_nb"],
    "générique et groupe": ["g_princeps", "g_generique", "a_groupe", "g_taille", "g_part"],
    "ancienneté AMM": ["anciennete_amm"],
    "historique CIS et substance": ["h_cum", "h_24", "h_depuis", "s_nb_cis", "s_part", "s_nd_12m", "s_nd_passe"],
    "mois": ["mois_num"],
}
VOLUME = ["v_dernier", "v6", "v12", "v_tendance", "v_volatilite", "v_mois_zero", "l_volume", "l_nb_cis", "g_part", "s_part",
          "s_nb_cis", "g_taille"]


def ajouter_panel(X, panel):
    cols = colonnes(list(FAMILLES)) + NOUVEAU["dynamique"] + NOUVEAU["classe"]
    cols = list(dict.fromkeys(cols))
    p = panel[["atc5", "mois"] + cols].copy()
    p["k"] = (p["mois"].dt.year - 2019) * 12 + p["mois"].dt.month - 1 + 1  # panel à m-1 → clé m
    p = p.drop(columns="mois")
    X = X.merge(p, on=["atc5", "k"], how="left")
    X["dans_panel"] = X[cols[0]].notna().astype(float)
    X[cols] = X[cols].astype(float).fillna(0.0)
    return X, cols


# ---------------------------------------------------------------------------------------------------------------------
def fenetres(k):
    """(masque entraînement, masque test) par fenêtre glissante."""
    out = []
    for i, s in enumerate(STARTS):
        e = STARTS[i + 1] if i + 1 < len(STARTS) else KMAX + 1
        out.append(((k <= s - 4), (k >= s) & (k < e)))
    return out


def valider(X, feats, fab, ycol="y", sel=None):
    """Scores hors échantillon (NaN hors test) sur les lignes `sel`."""
    sel = np.ones(len(X), bool) if sel is None else sel
    s = np.full(len(X), np.nan)
    k = X["k"].to_numpy()
    for a, b in fenetres(k):
        a, b = a & sel, b & sel
        m = fab().fit(X.loc[a, feats].to_numpy(), X.loc[a, ycol].to_numpy())
        s[b] = m.predict_proba(X.loc[b, feats].to_numpy())[:, 1]
    return s


def auc_w(y, u, w):
    """AUC pondérée, u = indice de rang des scores (ex æquo regroupés)."""
    wp = np.bincount(u, weights=w * y)
    wn = np.bincount(u, weights=w * (1 - y))
    dessous = np.cumsum(wn) - wn
    return float((wp * (dessous + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def bootstrap(y, scores, groupes, ref=None, n=300, graine=0):
    """AUC et IC 95 % par rééchantillonnage des groupes ; écart apparié avec `ref`."""
    rng = np.random.default_rng(graine)
    g = pd.factorize(groupes)[0]
    G = g.max() + 1
    U = {k: np.unique(v, return_inverse=True)[1] for k, v in scores.items()}
    res = {k: [] for k in scores}
    ecart = {k: [] for k in scores}
    for _ in range(n):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[g].astype(float)
        if (w * y).sum() == 0:
            continue
        a = {k: auc_w(y, U[k], w) for k in scores}
        for k in scores:
            res[k].append(a[k])
            if ref is not None:
                ecart[k].append(a[k] - a[ref])
    out = {}
    for k, v in scores.items():
        out[k] = {"auc": auc_w(y, U[k], np.ones(len(y))), "ic95": [float(x) for x in np.percentile(res[k], [2.5, 97.5])]}
        if ref is not None and k != ref:
            out[k]["ecart_ref_ic95"] = [float(x) for x in np.percentile(ecart[k], [2.5, 97.5])]
    return out


def precision_topk(k, y, s, ks):
    """Précision moyenne du top-k de chaque mois (k = nombre de lignes), et lift moyen sur le taux du mois."""
    df = pd.DataFrame({"k": k, "y": y, "s": s})
    r = {}
    for kk in ks:
        p, l = [], []
        for _, g in df.groupby("k"):
            if len(g) < kk * 2:
                continue
            top = g.nlargest(kk, "s", keep="first")
            p.append(top["y"].mean())
            l.append(top["y"].mean() / max(g["y"].mean(), 1e-9))
        r[f"top{kk}"] = {"precision": float(np.mean(p)), "lift": float(np.mean(l)), "mois": len(p)}
    return r


def auc_dans_deciles(y, s, v):
    d = pd.qcut(pd.Series(v).rank(method="first"), 10, labels=False).to_numpy()
    a, w = [], []
    for i in range(10):
        m = d == i
        if y[m].min() != y[m].max():
            a.append(roc_auc_score(y[m], s[m])); w.append(m.sum())
    return float(np.average(a, weights=w)), float(np.mean(a))


# ---------------------------------------------------------------------------------------------------------------------
def q1_cis(X, pcols, variante="calm6"):
    sel = np.ones(len(X), bool) if variante == "calm6" else (X["calm12"] == 1).to_numpy()
    Xs = X[sel].reset_index(drop=True)
    tous = sum(FAMILLES_CIS.values(), []) + pcols + ["dans_panel"]
    k = Xs["k"].to_numpy()
    tst = k >= STARTS[0]
    y = Xs["y"].to_numpy()
    R = {"n_lignes": int(len(Xs)), "n_positifs": int(y.sum()), "taux": float(y.mean()),
         "test": {"n_lignes": int(tst.sum()), "n_positifs": int(y[tst].sum()), "taux": float(y[tst].mean()),
                  "n_cis": int(Xs.loc[tst, "cis"].nunique()), "n_substances": int(Xs.loc[tst, "groupe"].nunique())}}
    print(f"\n=== CIS ({variante}) : {R['n_lignes']} lignes, {R['n_positifs']} positifs ({R['taux']:.2%}) ; "
          f"test {R['test']['n_lignes']} lignes, {R['test']['n_positifs']} positifs ({R['test']['taux']:.2%}), "
          f"{R['test']['n_cis']} CIS, {R['test']['n_substances']} substances")
    sc = {}
    t0 = time.time()
    # constante : taux du passé d'entraînement (AUC 0,5 par construction)
    sc["constante"] = np.zeros(len(Xs))
    sc["règle : nb de déclarations passées (CIS)"] = Xs["h_cum"].to_numpy() + 1e-3 * Xs["h_24"].to_numpy()
    sc["log(ventes) seul (6 mois, retardé)"] = Xs["v6"].to_numpy()
    sc["log(ventes) seul (12 mois, retardé)"] = Xs["v12"].to_numpy()
    sc["règle : nb de déclarations de la substance"] = Xs["s_nd_passe"].to_numpy() + 0.01 * Xs["v6"].to_numpy()
    mods = {"logistique": logit, "LightGBM": lgbm, "forêt": foret}
    for nom, fab in mods.items():
        sc[nom] = valider(Xs, tous, fab)
        print(f"  {nom} fait ({time.time() - t0:.0f}s)")
    sc["LightGBM sans les ventes du CIS"] = valider(Xs, [c for c in tous if c not in FAMILLES_CIS["ventes du CIS"]], lgbm)
    sc["LightGBM sans aucun volume"] = valider(Xs, [c for c in tous if c not in VOLUME], lgbm)
    sc["LightGBM ventes du CIS seules"] = valider(Xs, FAMILLES_CIS["ventes du CIS"], lgbm)
    sc["LightGBM sans le panel substance"] = valider(Xs, [c for c in tous if c not in pcols and c != "dans_panel"], lgbm)
    sc["LightGBM sans le laboratoire"] = valider(Xs, [c for c in tous if c not in FAMILLES_CIS["laboratoire"]], lgbm)
    sc["LightGBM laboratoire seul"] = valider(Xs, FAMILLES_CIS["laboratoire"], lgbm)
    for nom in list(sc):
        if nom in ("constante",) or nom.startswith("règle") or nom.startswith("log("):
            sc[nom] = np.where(tst, sc[nom], np.nan)
    y_t = y[tst]
    S_t = {k_: v[tst] for k_, v in sc.items()}
    grp = Xs.loc[tst, "groupe"].to_numpy()
    ref = "log(ventes) seul (6 mois, retardé)"
    boot = bootstrap(y_t, S_t, grp, ref=ref)
    kt = k[tst]
    R["modeles"] = {}
    for nom, s in S_t.items():
        r = dict(boot[nom])
        r["topk"] = precision_topk(kt, y_t, s, [50, 200]) if nom != "constante" else {}
        r["auc_par_fenetre"] = {}
        for i, st in enumerate(STARTS):
            e = STARTS[i + 1] if i + 1 < len(STARTS) else KMAX + 1
            m = (kt >= st) & (kt < e)
            r["auc_par_fenetre"][f"{2023 + (st - 48) // 12}-{(st - 48) % 12 + 1:02d}"] = float(roc_auc_score(y_t[m], s[m]))
        R["modeles"][nom] = r
        tk = r["topk"]
        print(f"  {nom:46} AUC {r['auc']:.3f} [{r['ic95'][0]:.3f}-{r['ic95'][1]:.3f}]"
              + (f"  top50 {tk['top50']['precision']:.1%} (x{tk['top50']['lift']:.0f})  top200 {tk['top200']['precision']:.1%} (x{tk['top200']['lift']:.0f})" if tk else "")
              + (f"  écart/ventes seules [{r['ecart_ref_ic95'][0]:+.3f};{r['ecart_ref_ic95'][1]:+.3f}]" if "ecart_ref_ic95" in r else ""))
    # robustesse : mêmes IC en rééchantillonnant les LABORATOIRES (les CIS d'un labo se déclarent ensemble)
    lab = Xs.loc[tst, "labo"].to_numpy()
    bl = bootstrap(y_t, S_t, lab, ref=ref)
    R["ic_par_laboratoire"] = {k_: {"auc": v["auc"], "ic95": v["ic95"]} for k_, v in bl.items()}
    print("  IC95 en rééchantillonnant les laboratoires :", {k_: [round(x, 3) for x in v["ic95"]] for k_, v in bl.items()
                                                           if k_ in ("LightGBM", "logistique", "LightGBM sans le laboratoire", "LightGBM laboratoire seul")})
    # artefact volume : AUC du LightGBM complet à volume comparable (par déciles de ventes) et dans chaque substance
    v = Xs.loc[tst, "v6"].to_numpy()
    R["auc_dans_deciles_de_ventes"] = {}
    for nom in ("LightGBM", "logistique", "LightGBM sans les ventes du CIS", "LightGBM sans aucun volume"):
        a_w, a_m = auc_dans_deciles(y_t, S_t[nom], v)
        R["auc_dans_deciles_de_ventes"][nom] = {"auc_moyenne_ponderee": a_w, "auc_moyenne": a_m}
        print(f"  AUC DANS les déciles de ventes ({nom}) : {a_w:.3f}")
    # AUC intra-substance (classement des CIS d'une même substance), substances avec positifs et négatifs
    df = pd.DataFrame({"g": grp, "y": y_t, "s": S_t["LightGBM"], "v": v})
    ia, iv, w = [], [], []
    for _, g in df.groupby("g"):
        if g["y"].nunique() == 2 and len(g) >= 20:
            ia.append(roc_auc_score(g["y"], g["s"])); iv.append(roc_auc_score(g["y"], g["v"])); w.append(len(g))
    R["auc_intra_substance"] = {"modele": float(np.average(ia, weights=w)), "ventes_seules": float(np.average(iv, weights=w)),
                                "n_substances": len(ia)}
    print(f"  AUC intra-substance (classer les CIS d'une même substance) : modèle {R['auc_intra_substance']['modele']:.3f}, "
          f"ventes seules {R['auc_intra_substance']['ventes_seules']:.3f} ({len(ia)} substances)")
    return R, Xs, sc, tst


def ablation(Xs, pcols, tst):
    y = Xs["y"].to_numpy()[tst]
    grp = Xs.loc[tst, "groupe"].to_numpy()
    tous_f = dict(FAMILLES_CIS)
    tous_f["panel substance (m-1)"] = pcols + ["dans_panel"]
    base = sum(tous_f.values(), [])
    sc = {"tout": valider(Xs, base, lgbm)[tst]}
    for fam, cols in tous_f.items():
        sc[f"sans {fam}"] = valider(Xs, [c for c in base if c not in cols], lgbm)[tst]
        sc[f"seul : {fam}"] = valider(Xs, cols, lgbm)[tst]
    b = bootstrap(y, sc, grp, ref="tout", n=200)
    print("\n  Ablation par famille (LightGBM) :")
    R = {}
    for nom, r in b.items():
        R[nom] = r
        print(f"    {nom:50} AUC {r['auc']:.3f} [{r['ic95'][0]:.3f}-{r['ic95'][1]:.3f}]"
              + (f"  écart/tout [{r['ecart_ref_ic95'][0]:+.3f};{r['ecart_ref_ic95'][1]:+.3f}]" if "ecart_ref_ic95" in r else ""))
    return R


def importance(Xs, pcols):
    tous = sum(FAMILLES_CIS.values(), []) + pcols + ["dans_panel"]
    k = Xs["k"].to_numpy()
    a = k <= STARTS[-1] - 4
    m = lgbm().fit(Xs.loc[a, tous], Xs.loc[a, "y"])
    te = Xs[k >= STARTS[0]].sample(30000, random_state=0)
    contrib = m.predict(te[tous], pred_contrib=True)[:, :-1]  # SHAP exact (TreeSHAP) de LightGBM
    shap_abs = pd.Series(np.abs(contrib).mean(axis=0), index=tous).sort_values(ascending=False)
    gain = pd.Series(m.booster_.feature_importance("gain"), index=tous)
    fam_de = {c: f for f, cs in FAMILLES_CIS.items() for c in cs}
    fam_de.update({c: "panel substance (m-1)" for c in pcols + ["dans_panel"]})
    part = shap_abs.groupby(fam_de).sum()
    part = (part / part.sum()).sort_values(ascending=False)
    print("\n  SHAP |moyen| par famille :", {k_: round(v, 3) for k_, v in part.items()})
    print("  SHAP top 10 variables :", {k_: round(v, 3) for k_, v in shap_abs.head(10).items()})
    # sens de l'effet des ventes
    sens = {c: float(np.corrcoef(te[c], contrib[:, tous.index(c)])[0, 1]) for c in ["v6", "h_cum", "l_nb_decl_passe", "g_part"]}
    return {"shap_abs_top15": {k_: float(v) for k_, v in shap_abs.head(15).items()},
            "shap_par_famille": {k_: float(v) for k_, v in part.items()},
            "gain_top10": {k_: float(v / gain.sum()) for k_, v in gain.sort_values(ascending=False).head(10).items()},
            "correlation_valeur_shap": sens}


# ---------------------------------------------------------------------------------------------------------------------
def comparaison_substance(X, Xs, sc, tst, panel, pcols):
    """Agrège les scores CIS (calmes 6 mois) à la substance et compare au modèle substance, mêmes lignes, mêmes fenêtres."""
    R = {}
    t = panel.copy()
    t["k"] = (t["mois"].dt.year - 2019) * 12 + t["mois"].dt.month - 1
    feats = list(dict.fromkeys(colonnes(list(FAMILLES)) + NOUVEAU["dynamique"] + NOUVEAU["classe"]))
    # ---- A. cible du panel : cible_nouvelle_pub_12m sur les substances calmes (source : page ANSM + signalements)
    p = t[(t[CALME] == 1) & t["k"].between(K0 + 5, KMAX)].reset_index(drop=True)
    p["y"] = p[CIBLE].astype(int)
    out = {}
    for nom, fab in {"substance LightGBM": lgbm, "substance logistique": logit}.items():
        out[nom] = valider(p, feats, fab)
    out["substance : conso seule"] = p["conso"].to_numpy()
    # scores CIS agrégés
    cible = Xs[tst].copy()
    cible["s"] = sc["LightGBM"][tst]
    cible["sl"] = sc["logistique"][tst]
    cible["lq"] = np.log1p(-np.clip(cible["s"], 0, 0.999))
    cible["lql"] = np.log1p(-np.clip(cible["sl"], 0, 0.999))
    cible["m6"] = np.expm1(cible["v6"])
    ag = cible[cible["atc5"].notna()].groupby(["atc5", "k"]).agg(lq=("lq", "sum"), lql=("lql", "sum"), smax=("s", "max"),
                                                                    nb=("s", "size"), vol=("m6", "sum"), yc=("y", "max")).reset_index()
    ag["agg_any"] = 1 - np.exp(ag["lq"])
    ag["agg_any_logit"] = 1 - np.exp(ag["lql"])
    ag["agg_max"] = ag["smax"]
    ag["agg_vol"] = np.log1p(ag["vol"])
    ag["agg_nb"] = ag["nb"].astype(float)
    p = p.merge(ag.drop(columns=["lq", "lql", "smax", "vol"]), on=["atc5", "k"], how="left")
    comm = (p["k"] >= STARTS[0]).to_numpy() & p["agg_any"].notna().to_numpy()
    tout_t = (p["k"] >= STARTS[0]).to_numpy()
    y = p.loc[comm, "y"].to_numpy()
    scs = {"CIS agrégé : 1-prod(1-p) LightGBM": p.loc[comm, "agg_any"].to_numpy(),
           "CIS agrégé : max LightGBM": p.loc[comm, "agg_max"].to_numpy(),
           "CIS agrégé : 1-prod(1-p) logistique": p.loc[comm, "agg_any_logit"].to_numpy(),
           "CIS agrégé : volume total (log) seul": p.loc[comm, "agg_vol"].to_numpy(),
           "CIS agrégé : nb de CIS calmes seul": p.loc[comm, "agg_nb"].to_numpy()}
    for nom, s in out.items():
        scs[nom] = s[comm]
    rang = lambda v: pd.Series(v).rank(pct=True).to_numpy()  # noqa: E731
    scs["mélange (rangs) CIS agrégé + substance LightGBM"] = 0.5 * rang(scs["CIS agrégé : 1-prod(1-p) LightGBM"]) + 0.5 * rang(scs["substance LightGBM"])
    ref = "substance LightGBM"
    b = bootstrap(y, scs, p.loc[comm, "atc5"].to_numpy(), ref=ref)
    kk = p.loc[comm, "k"].to_numpy()
    R["A_cible_panel"] = {"n_lignes_communes": int(comm.sum()), "n_positifs": int(y.sum()), "taux": float(y.mean()),
                          "n_lignes_panel_test_calmes": int(tout_t.sum()),
                          "part_couverte_par_des_CIS_calmes": float(comm.sum() / tout_t.sum()),
                          "n_substances": int(p.loc[comm, "atc5"].nunique()), "modeles": {}}
    print(f"\n=== Comparaison au grain substance, cible panel `{CIBLE}` : {comm.sum()} lignes communes "
          f"({comm.sum() / tout_t.sum():.0%} des lignes calmes du panel en test), {int(y.sum())} positifs ({y.mean():.2%})")
    for nom, r in b.items():
        r = dict(r)
        r["topk"] = precision_topk(kk, y, scs[nom], [20, 50])
        R["A_cible_panel"]["modeles"][nom] = r
        print(f"  {nom:52} AUC {r['auc']:.3f} [{r['ic95'][0]:.3f}-{r['ic95'][1]:.3f}]  top20 {r['topk']['top20']['precision']:.1%}  "
              f"top50 {r['topk']['top50']['precision']:.1%}"
              + (f"  écart/substance LGBM [{r['ecart_ref_ic95'][0]:+.3f};{r['ecart_ref_ic95'][1]:+.3f}]" if "ecart_ref_ic95" in r else ""))
    # ---- B. cible dérivée des déclarations par substance (même source que le modèle CIS)
    #   substance calme = aucun CIS de la substance déclaré de m-5 à m ; cible = au moins un CIS déclaré de m+1 à m+3.
    #   Substances ayant des CIS « actifs » : toute substance présente dans X (hors calme exigé), reconstruction depuis X complet.
    return R, p, feats


def comparaison_substance_declarations(X, Xs, sc, tst, panel, pcols):
    """Cible B : substance calme (aucun CIS déclaré m-5..m) → un CIS déclaré m+1..m+3 ; même source que la question CIS."""
    t = panel.copy()
    t["k"] = (t["mois"].dt.year - 2019) * 12 + t["mois"].dt.month - 1
    feats = list(dict.fromkeys(colonnes(list(FAMILLES)) + NOUVEAU["dynamique"] + NOUVEAU["classe"]))
    # table (atc5, k) : toutes les lignes CIS actives de X (calmes ou non) → substance calme si TOUS ses CIS actifs sont calmes ;
    # X ne contient que les CIS calmes : on reconstruit le nombre de CIS actifs par substance avec les ventes (s_nb_cis) et
    # le nombre de CIS calmes présents ; calme = (nb calmes == nb actifs).
    g = X.groupby(["atc5", "k"]).agg(nb_calmes=("cis", "size"), nb_actifs=("s_nb_cis", "first"), yc=("y", "max")).reset_index()
    g["nb_actifs"] = np.rint(np.expm1(g["nb_actifs"]))
    g["calme_sub"] = (g["nb_calmes"] >= g["nb_actifs"]).astype(int)
    g = g[g["calme_sub"] == 1]
    # la cible : un des CIS (parmi les calmes = tous) déclaré dans m+1..m+3 (inclut seulement les CIS actifs)
    p = t.merge(g[["atc5", "k", "yc", "nb_calmes"]], on=["atc5", "k"], how="inner")
    p["y"] = p["yc"].astype(int)
    p = p[p["k"].between(K0 + 5, KMAX)].reset_index(drop=True)
    out = {"substance LightGBM": valider(p, feats, lgbm), "substance logistique": valider(p, feats, logit)}
    cible = Xs[tst].copy()
    cible["s"] = sc["LightGBM"][tst]
    cible["lq"] = np.log1p(-np.clip(cible["s"], 0, 0.999))
    cible["m6"] = np.expm1(cible["v6"])
    ag = cible.groupby(["atc5", "k"]).agg(lq=("lq", "sum"), smax=("s", "max"), vol=("m6", "sum")).reset_index()
    ag["agg_any"] = 1 - np.exp(ag["lq"])
    ag["agg_vol"] = np.log1p(ag["vol"])
    p = p.merge(ag[["atc5", "k", "agg_any", "smax", "agg_vol"]], on=["atc5", "k"], how="left")
    comm = (p["k"] >= STARTS[0]).to_numpy() & p["agg_any"].notna().to_numpy()
    y = p.loc[comm, "y"].to_numpy()
    scs = {"CIS agrégé : 1-prod(1-p) LightGBM": p.loc[comm, "agg_any"].to_numpy(),
           "CIS agrégé : max LightGBM": p.loc[comm, "smax"].to_numpy(),
           "volume total (log) seul": p.loc[comm, "agg_vol"].to_numpy(),
           "substance LightGBM": out["substance LightGBM"][comm], "substance logistique": out["substance logistique"][comm]}
    rang = lambda v: pd.Series(v).rank(pct=True).to_numpy()  # noqa: E731
    scs["mélange (rangs) CIS agrégé + substance LightGBM"] = 0.5 * rang(scs["CIS agrégé : 1-prod(1-p) LightGBM"]) + 0.5 * rang(scs["substance LightGBM"])
    b = bootstrap(y, scs, p.loc[comm, "atc5"].to_numpy(), ref="substance LightGBM")
    kk = p.loc[comm, "k"].to_numpy()
    R = {"n_lignes": int(comm.sum()), "n_positifs": int(y.sum()), "taux": float(y.mean()), "modeles": {}}
    print(f"\n=== Comparaison au grain substance, cible issue des déclarations (même source) : {comm.sum()} lignes, "
          f"{int(y.sum())} positifs ({y.mean():.2%})")
    for nom, r in b.items():
        r = dict(r)
        r["topk"] = precision_topk(kk, y, scs[nom], [20, 50])
        R["modeles"][nom] = r
        print(f"  {nom:52} AUC {r['auc']:.3f} [{r['ic95'][0]:.3f}-{r['ic95'][1]:.3f}]  top20 {r['topk']['top20']['precision']:.1%}  "
              f"top50 {r['topk']['top50']['precision']:.1%}"
              + (f"  écart/substance LGBM [{r['ecart_ref_ic95'][0]:+.3f};{r['ecart_ref_ic95'][1]:+.3f}]" if "ecart_ref_ic95" in r else ""))
    return R


def main():
    t0 = time.time()
    panel = preparer()
    X, check, couv = construire(LAG)
    print("Contrôle du retard des ventes :", check, couv)
    X, pcols = ajouter_panel(X, panel)
    R = {"parametres": {"retard_ventes_mois": LAG, "fenetres_test": "01/2023, 07/2023, 01/2024, 07/2024 (jusqu'à m = 09/2024)",
                        "entrainement_arret_avant": "4 mois", "controle_retard": check, "couverture": couv}}
    R["calm6"], Xs, sc, tst = q1_cis(X, pcols, "calm6")
    R["calm6"]["ablation"] = ablation(Xs, pcols, tst)
    R["calm6"]["importance"] = importance(Xs, pcols)
    R["comparaison_substance"], _, _ = comparaison_substance(X, Xs, sc, tst, panel, pcols)
    R["comparaison_substance_declarations"] = comparaison_substance_declarations(X, Xs, sc, tst, panel, pcols)
    R["calm12"], _, _, _ = q1_cis(X, pcols, "calm12")
    # sensibilité au retard : 7 mois (demandé) au lieu de 8
    X7, check7, _ = construire(7)
    X7, _ = ajouter_panel(X7, panel)
    Xs7 = X7.reset_index(drop=True)
    tous = sum(FAMILLES_CIS.values(), []) + pcols + ["dans_panel"]
    s7 = valider(Xs7, tous, lgbm)
    m7 = Xs7["k"].to_numpy() >= STARTS[0]
    R["sensibilite_retard_7"] = {"controle": check7, "auc_lightgbm": float(roc_auc_score(Xs7.loc[m7, "y"], s7[m7]))}
    print(f"\nRetard 7 mois (contrôle {check7}) : AUC LightGBM {R['sensibilite_retard_7']['auc_lightgbm']:.3f}")
    (SORTIE / "q1_medicament.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print(f"\nÉcrit : data/resultats/q1_medicament.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
