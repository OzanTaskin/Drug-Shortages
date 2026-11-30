"""Question « quelles pénuries à venir toucheront le plus de patients ? » : intensité et impact.

Usage (depuis dataset/) :
    ../.venv/bin/python -m analyse.impact_penuries     # écrit data/resultats/impact_penuries.json

Grain (substance atc5, mois t). Cibles construites depuis `ansm_declarations` (non doublons, 05/2021 → 12/2024) :
  n_cis      nombre de CIS distincts de la substance déclarés dans t+1..t+3 ;
  impact     somme, sur ces CIS déclarés, de leurs ventes mensuelles moyennes (boîtes) des 12 mois t-11..t (Medic'AM) ;
  impact_part  ventes mensuelles moyennes de la substance (12 mois) × (CIS déclarés / CIS vendus de la substance) ;
  grosse     impact > seuil FIXE (quantile 75 % des impacts non nuls de la première fenêtre d'entraînement, donc connu avant
             tous les tests) ; grosse90 : idem au quantile 90 %.
Observable seulement pour 2021-04 ≤ t ≤ 2024-09 (déclarations de 05/2021 à 12/2024). Les ventes de la cible peuvent
regarder jusqu'à t (la cible n'est jamais une variable) ; les variables, elles, viennent du panel (retard de publication).
Populations : « calmes » (calme_pub_12m == 1) et « toutes » les lignes.
Fenêtres de test 2023-01, 2023-07, 2024-01 (6 mois) ; entraînement arrêté 4 mois avant (t ≤ s-4).
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .modeles import CALME, CIBLE, FAMILLES, colonnes
from .modeles_riches import NOUVEAU, SORTIE, fenetres, preparer

warnings.filterwarnings("ignore")
CLEAN = SORTIE.parent / "clean"
TESTS = ["2023-01", "2023-07", "2024-01"]
MI_MIN, MI_MAX = 16, 57  # 2021-04 ; 2024-09 (indice (annee-2020)*12+mois)
KS = (0.05, 0.10, 0.20)
NB = 300


def mi_de(s):
    return (s.dt.year - 2020) * 12 + s.dt.month


# ---------------------------------------------------------------------------------------------------------------------
def construire_cibles(t):
    d = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    d = d[~d["doublon"] & d["atc5"].notna() & d["cis"].notna()].copy()
    d["mi"] = mi_de(d["date_declaration"])
    c = pd.read_parquet(CLEAN / "consommation_cip_mensuelle.parquet", columns=["cis", "atc5", "mois", "boites"])
    c = c[c["cis"].notna()].copy()
    c["mi"] = mi_de(c["mois"])
    c = c[c["mi"] >= -60]
    cis_list = np.array(sorted(set(c["cis"]) | set(d["cis"])))
    ix = {k: i for i, k in enumerate(cis_list)}
    M0, M1 = int(c["mi"].min()), 90
    A = np.zeros((len(cis_list), M1 - M0 + 1), dtype="float64")
    g = c.groupby(["cis", "mi"])["boites"].sum()
    A[[ix[k] for k in g.index.get_level_values(0)], g.index.get_level_values(1).to_numpy() - M0] = g.to_numpy()
    A = np.clip(A, 0, None)  # régularisations négatives écartées
    cs = np.cumsum(np.concatenate([np.zeros((A.shape[0], 1)), A], axis=1), axis=1)

    def ref12(i, m):  # moyenne mensuelle des 12 mois m-11..m
        return (cs[i, m - M0 + 1] - cs[i, m - 11 - M0]) / 12.0

    cis_atc = c.groupby("cis")["atc5"].agg(lambda s: s.mode().iat[0])
    lignes = {}
    for (a, m), _ in t[["atc5", "mi"]].drop_duplicates().groupby(["atc5", "mi"]):
        lignes[(a, m)] = None
    # CIS déclarés par (atc5, mois)
    dec = d.groupby(["atc5", "mi"])["cis"].apply(lambda s: list(set(s)))
    dec_d = dec.to_dict()
    # CIS vendus par substance (via la table de consommation)
    cis_par_atc = {a: np.array([ix[k] for k in v.index]) for a, v in cis_atc.groupby(cis_atc)}
    n_cis, imp, imp_part, ventes_ref, n_vendus = [], [], [], [], []
    for a, m in zip(t["atc5"], t["mi"]):
        decl = set()
        for k in (1, 2, 3):
            decl.update(dec_d.get((a, m + k), []))
        idx = [ix[k] for k in decl]
        tot, nv, ncis_a = 0.0, 0, cis_par_atc.get(a, np.array([], int))
        if m - 11 - M0 >= 0 and m - M0 + 1 < cs.shape[1]:
            if len(ncis_a):
                r = (cs[ncis_a, m - M0 + 1] - cs[ncis_a, m - 11 - M0]) / 12.0
                tot, nv = float(r.sum()), int((r > 0).sum())
            iv = float(sum(ref12(i, m) for i in idx)) if idx else 0.0
        else:
            iv = 0.0
        n_cis.append(len(idx)); imp.append(iv); ventes_ref.append(tot); n_vendus.append(nv)
        imp_part.append(tot * len(idx) / nv if nv > 0 else 0.0)
    t = t.copy()
    t["n_cis"], t["impact"], t["impact_part"] = n_cis, imp, imp_part
    t["ventes_ref"], t["cis_vendus"] = ventes_ref, n_vendus
    t["obs"] = ((t["mi"] >= MI_MIN) & (t["mi"] <= MI_MAX)).to_numpy()
    return t


# ---------------------------------------------------------------------------------------------------------------------
def deviance_poisson(y, mu):
    mu = np.clip(mu, 1e-3, None)
    r = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return 2 * (r - (y - mu))


def gain(score, impact, mois, k):
    """Part de l'impact total captée par les k % de substances les mieux classées chaque mois (rang sans ex æquo)."""
    top = np.zeros(len(score), bool)
    df = pd.DataFrame({"s": score, "m": mois})
    r = df.groupby("m")["s"].rank(ascending=False, method="first") / df.groupby("m")["s"].transform("size")
    top = (r <= k).to_numpy()
    return top


def stats(d, TOP, nom_score, score, w):
    """Métriques pondérées (poids bootstrap w) ; renvoie dict."""
    y, imp, g = d["n_cis"].to_numpy(), d["impact"].to_numpy(), d["grosse"].to_numpy()
    out = {}
    rk = rankdata(score)
    ri = rankdata(imp)
    ok = w > 0
    wr = w[ok]
    a, b = rk[ok], ri[ok]
    ma, mb = np.average(a, weights=wr), np.average(b, weights=wr)
    out["spearman"] = float(np.sum(wr * (a - ma) * (b - mb)) / np.sqrt(np.sum(wr * (a - ma) ** 2) * np.sum(wr * (b - mb) ** 2)))
    for k, top in TOP[nom_score].items():
        out[f"gain_top{int(k * 100)}"] = float(np.sum(w * imp * top) / np.sum(w * imp))
    if g.min() != g.max():
        out["auc_grosse"] = float(roc_auc_score(g, score, sample_weight=w))
    return out


def poids(d, n=NB, graine=0):
    """Poids de rééchantillonnage par substance (n tirages, multinomial) → matrice (n, lignes)."""
    rng = np.random.default_rng(graine)
    atc = d["atc5"].to_numpy()
    codes, u = pd.factorize(atc)
    for _ in range(n):
        c = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        yield c[codes].astype("float64")


def ic(v):
    v = np.array([x for x in v if x == x])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ---------------------------------------------------------------------------------------------------------------------
def lgb_reg(obj, **p):
    base = dict(objective=obj, n_estimators=250, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=60, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1, random_state=0, n_jobs=4)
    return lgb.LGBMRegressor(**{**base, **p})


def lgb_clf():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=5, verbose=-1, random_state=0, n_jobs=4)


def glm(famille, Xtr, ytr, Xte, alpha_nb=None):
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    A = sm.add_constant((Xtr - mu) / sd, has_constant="add")
    B = sm.add_constant((Xte - mu) / sd, has_constant="add")
    fam = sm.families.Poisson() if alpha_nb is None else sm.families.NegativeBinomial(alpha=alpha_nb)
    m = sm.GLM(ytr, A, family=fam).fit_regularized(alpha=1e-3, L1_wt=0.0, maxiter=300)
    eta = np.clip(B.to_numpy() @ m.params, -20, 12)
    return np.exp(eta), np.exp(np.clip(A.to_numpy() @ m.params, -20, 12))


def predire_fenetre(t, a, b, X_all, X_glm, ycol, risque_a, cible_risque):
    """Entraîne tous les modèles sur lignes `a`, prédit sur `b`. Renvoie dict nom -> score de b (espérance du comptage/impact)."""
    tr, te = t[a], t[b]
    S = {}
    y = tr[ycol].to_numpy()
    # modèles pour le comptage (n_cis) et l'impact : on prédit l'espérance de ycol
    S["constante"] = np.full(len(te), y.mean())
    reg = (tr["conso"] * 0 + np.expm1(tr["conso"])) * (1 + tr["sig_cumul"].pipe(np.expm1))
    reg_te = np.expm1(te["conso"]) * (1 + np.expm1(te["sig_cumul"]))
    S["règle ventes × historique"] = reg_te.to_numpy() * y.sum() / max(reg.sum(), 1e-9)
    S["ventes seules"] = np.expm1(te["conso"]).to_numpy() * y.sum() / max(np.expm1(tr["conso"]).sum(), 1e-9)
    scale = 1.0 if ycol == "n_cis" else 1000.0
    yg = y / scale
    S["Poisson (GLM)"] = glm("p", tr[X_glm], yg, te[X_glm])[0] * scale
    if ycol == "n_cis":
        mu_tr = glm("p", tr[X_glm], yg, te[X_glm])[1]
        alpha = max(float((((y - mu_tr) ** 2 - mu_tr)).sum() / (mu_tr ** 2).sum()), 0.05)
        S["binomiale négative"] = glm("nb", tr[X_glm], y, te[X_glm], alpha_nb=alpha)[0]
    # hurdle : P(y>0) logistique × E[y | y>0]
    pos = y > 0
    sc = StandardScaler().fit(tr[X_glm])
    lg = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(tr[X_glm]), pos)
    p0 = lg.predict_proba(sc.transform(te[X_glm]))[:, 1]
    if ycol == "n_cis":
        mp, _ = glm("p", tr.loc[pos, X_glm], y[pos] - 1, te[X_glm])
        S["hurdle (logit × Poisson tronqué)"] = p0 * (1 + mp)
    else:
        rp = lgb_reg("regression").fit(tr.loc[pos, X_all], np.log1p(y[pos]))
        S["hurdle (logit × LightGBM log)"] = p0 * np.expm1(rp.predict(te[X_all]))
    S["LightGBM Poisson"] = lgb_reg("poisson").fit(tr[X_all], yg).predict(te[X_all]) * scale
    S["LightGBM log1p"] = np.expm1(np.clip(lgb_reg("regression").fit(tr[X_all], np.log1p(y)).predict(te[X_all]), 0, 25))
    S["forêt (log1p)"] = np.expm1(RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=40, n_jobs=4, random_state=0)
                                  .fit(tr[X_all], np.log1p(y)).predict(te[X_all]))
    return S


def main():
    t = preparer()
    t = construire_cibles(t)
    W = [w for w in fenetres(t) if w["nom"][:7] in TESTS]
    base = colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"])
    dyn, cls = NOUVEAU["dynamique"], NOUVEAU["classe"]
    extra = ["fr_affichee_3m", "fr_affichee_6m", "fr_affichee_12m", "fr_nb_mois_affichee_12m", "fr_nb_mois_affichee_24m",
             "fr_nb_episodes_12m", "sig_annee_pub"]
    for c in extra:
        t[c] = t[c].astype("float64")
    X_calme = base + dyn + cls
    X_tous = X_calme + extra
    for c in X_tous:
        t[c] = t[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    glm_calme = ["conso", "m_specialites", "m_titulaires", "sig_cumul", "sig_depuis", "fr_nb_episodes", "tendance", "prix", "te_classe",
                 "classe_taille", "fr_part_classe_3m", "m_generiques"]
    glm_tous = glm_calme + ["fr_affichee_12m", "fr_nb_mois_affichee_12m"]
    # seuil fixe de « grosse pénurie » : quantiles des impacts non nuls de la première fenêtre d'entraînement
    s0 = W[0]["s"]
    a0 = (t["obs"] & (t["mi"] <= s0 - 4 - 3)).to_numpy()  # cible entièrement résolue avant s0-4 (t+3 ≤ s0-1)
    positifs = t.loc[a0 & (t["impact"] > 0), "impact"]
    seuil75, seuil90 = float(positifs.quantile(0.75)), float(positifs.quantile(0.90))
    t["grosse"] = (t["impact"] > seuil75).astype(int)
    t["grosse90"] = (t["impact"] > seuil90).astype(int)
    R = {"definitions": {
        "n_cis": "CIS distincts de la substance déclarés (ansm_declarations, hors doublons) dans t+1..t+3",
        "impact": "somme des ventes mensuelles moyennes (12 mois t-11..t, boîtes, Medic'AM par CIS) des CIS déclarés dans t+1..t+3",
        "impact_part": "ventes mensuelles moyennes de la substance sur 12 mois × (CIS déclarés / CIS vendus)",
        "grosse": f"impact > {seuil75:.0f} boîtes/mois (quantile 75 % des impacts non nuls, 1re fenêtre d'entraînement)",
        "grosse90": f"impact > {seuil90:.0f} boîtes/mois (quantile 90 %)",
        "observable": "2021-04 ≤ t ≤ 2024-09", "tests": TESTS, "entrainement": "t ≤ s-4 et cible résolue"}, "populations": {}}
    for pop in ("calmes", "toutes"):
        calme = (t[CALME] == 1).to_numpy() if pop == "calmes" else np.ones(len(t), bool)
        Xa, Xg = (X_calme, glm_calme) if pop == "calmes" else (X_tous, glm_tous)
        ycible = CIBLE if pop == "calmes" else "cible"
        te_all = np.zeros(len(t), bool)
        parts = {}
        # modèle de risque (question 1), réentraîné par fenêtre, cible Q1 sur son historique complet (t ≤ s-4)
        for w in W:
            b = w["test"] & calme & t["obs"].to_numpy()
            te_all |= b
            a_imp = calme & t["obs"].to_numpy() & (t["mi"] <= w["s"] - 4 - 3).to_numpy()
            # cibles d'entraînement : résolues avant le début du test (t+3 ≤ s-1 ⇒ t ≤ s-4) ; l'écart de 4 mois est respecté
            a_imp = calme & t["obs"].to_numpy() & (t["mi"] <= w["s"] - 4).to_numpy()
            a_risk = calme & (t["mi"] <= w["s"] - 4).to_numpy() & t[ycible].notna().to_numpy()
            for ycol in ("n_cis", "impact", "impact_part"):
                S = predire_fenetre(t, a_imp, b, Xa, Xg, ycol, None, ycible)
                for k, v in S.items():
                    parts.setdefault((ycol, k), []).append(pd.Series(v, index=t.index[b]))
            risk = lgb_clf().fit(t.loc[a_risk, Xa], t.loc[a_risk, ycible]).predict_proba(t.loc[b, Xa])[:, 1]
            parts.setdefault(("risque", "risque Q1 (LightGBM)"), []).append(pd.Series(risk, index=t.index[b]))
            # risque binaire « au moins un CIS déclaré » (même fenêtre d'observation que l'impact)
            yb = (t.loc[a_imp, "n_cis"] > 0).astype(int)
            risk2 = lgb_clf().fit(t.loc[a_imp, Xa], yb).predict_proba(t.loc[b, Xa])[:, 1]
            parts.setdefault(("risque", "risque déclaration (LightGBM)"), []).append(pd.Series(risk2, index=t.index[b]))
            # classifieur direct « grosse pénurie »
            for gname in ("grosse", "grosse90"):
                pg = lgb_clf().fit(t.loc[a_imp, Xa], t.loc[a_imp, gname]).predict_proba(t.loc[b, Xa])[:, 1]
                parts.setdefault((gname, "LightGBM classifieur"), []).append(pd.Series(pg, index=t.index[b]))
        d = t[te_all].copy()
        sc = {}
        for (ycol, k), L in parts.items():
            sc[(ycol, k)] = pd.concat(L).reindex(d.index).to_numpy()
        vent = np.expm1(d["conso"].to_numpy())
        # scores de classement pour l'impact
        classements = {}
        classements["aléatoire (constante)"] = np.random.default_rng(0).random(len(d))
        classements["ventes seules"] = vent
        classements["règle ventes × historique"] = sc[("impact", "règle ventes × historique")]
        classements["RISQUE seul (modèle Q1)"] = sc[("risque", "risque Q1 (LightGBM)")]
        classements["RISQUE seul (déclarations)"] = sc[("risque", "risque déclaration (LightGBM)")]
        classements["RISQUE × ventes de la substance"] = sc[("risque", "risque Q1 (LightGBM)")] * vent
        classements["RISQUE(décl.) × ventes de la substance"] = sc[("risque", "risque déclaration (LightGBM)")] * vent
        classements["RISQUE(décl.) × impact moyen conditionnel"] = (sc[("risque", "risque déclaration (LightGBM)")]
                                                                     * sc[("impact", "LightGBM Poisson")] / np.maximum(sc[("risque", "risque déclaration (LightGBM)")], 1e-3))
        for k in ("Poisson (GLM)", "LightGBM Poisson", "LightGBM log1p", "forêt (log1p)", "hurdle (logit × LightGBM log)"):
            classements[f"impact attendu · {k}"] = sc[("impact", k)]
        for k in ("Poisson (GLM)", "binomiale négative", "hurdle (logit × Poisson tronqué)", "LightGBM Poisson", "LightGBM log1p", "forêt (log1p)"):
            classements[f"nb de CIS attendu · {k}"] = sc[("n_cis", k)]
        classements["impact_part attendu · LightGBM Poisson"] = sc[("impact_part", "LightGBM Poisson")]
        classements["classifieur grosse pénurie (75 %)"] = sc[("grosse", "LightGBM classifieur")]
        classements["classifieur grosse pénurie (90 %)"] = sc[("grosse90", "LightGBM classifieur")]
        TOP = {nom: {k: gain(s, d["impact"].to_numpy(), d["mois"].to_numpy(), k) for k in KS} for nom, s in classements.items()}
        mois = d["mois"].to_numpy()
        # même chose pour la cible impact_part (gain mesuré sur impact_part)
        R["populations"][pop] = {
            "lignes": int(len(d)), "substances": int(d["atc5"].nunique()),
            "n_cis_moyen": float(d["n_cis"].mean()), "part_n_cis_positif": float((d["n_cis"] > 0).mean()),
            "impact_moyen": float(d["impact"].mean()), "impact_mediane_positifs": float(d.loc[d["impact"] > 0, "impact"].median()),
            "part_grosse75": float(d["grosse"].mean()), "part_grosse90": float(d["grosse90"].mean()),
            "concentration_impact": {f"part_impact_des_{int(q*100)}pct_lignes_plus_touchees": float(
                d["impact"].sort_values(ascending=False).head(int(len(d) * q)).sum() / d["impact"].sum()) for q in (0.05, 0.1, 0.2)}}
        # --- tableau 1 : déviance de Poisson sur n_cis -------------------------------------------------------------------
        yv = d["n_cis"].to_numpy()
        dev = {}
        for k in ("constante", "règle ventes × historique", "Poisson (GLM)", "binomiale négative", "hurdle (logit × Poisson tronqué)",
                  "LightGBM Poisson", "LightGBM log1p", "forêt (log1p)"):
            mu = sc[("n_cis", k)]
            dev[k] = deviance_poisson(yv, mu)
        # --- bootstrap ----------------------------------------------------------------------------------------------------
        res_cls = {k: [] for k in classements}
        res_dev = {k: [] for k in dev}
        res_ecart = {}
        ref = "RISQUE seul (modèle Q1)"
        for w in poids(d):
            for nom, s in classements.items():
                res_cls[nom].append(stats(d, TOP, nom, s, w))
            for k, v in dev.items():
                res_dev[k].append(float(np.average(v, weights=w)))
        one = np.ones(len(d))
        tab = {}
        for nom, s in classements.items():
            pt = stats(d, TOP, nom, s, one)
            tab[nom] = {}
            for m, v in pt.items():
                tab[nom][m] = {"valeur": v, "ic95": ic([r.get(m, np.nan) for r in res_cls[nom]])}
        for nom in classements:
            if nom != ref:
                for m in ("gain_top10",):
                    diff = [a[m] - b[m] for a, b in zip(res_cls[nom], res_cls[ref])]
                    tab[nom][f"ecart_{m}_vs_risque"] = {"valeur": tab[nom][m]["valeur"] - tab[ref][m]["valeur"], "ic95": ic(diff)}
        R["populations"][pop]["classements_impact"] = tab
        R["populations"][pop]["deviance_poisson_n_cis"] = {
            k: {"valeur": float(v.mean()), "ic95": ic(res_dev[k])} for k, v in dev.items()}
        # gain sur impact_part (seconde définition), ttableau court
        tab2 = {}
        for nom in ("RISQUE seul (modèle Q1)", "RISQUE × ventes de la substance", "impact_part attendu · LightGBM Poisson",
                    "impact attendu · LightGBM Poisson"):
            top = TOP[nom]
            tot = d["impact_part"].sum()
            tab2[nom] = {f"gain_top{int(k*100)}": float((d["impact_part"].to_numpy() * top[k]).sum() / tot) for k in KS}
        R["populations"][pop]["gain_sur_impact_part"] = tab2
        # AUC « grosse » avec IC pour les modèles de la table (grosse 90 %)
        aucs = {}
        for nom, s in classements.items():
            for gn in ("grosse90",):
                g = d[gn].to_numpy()
                bs = []
                for w in poids(d, n=150, graine=1):
                    bs.append(roc_auc_score(g, s, sample_weight=w))
                aucs[nom] = {"auc_grosse90": float(roc_auc_score(g, s)), "ic95": ic(bs)}
        R["populations"][pop]["auc_grosse90"] = aucs
        # par fenêtre : gain top10 de quelques classements (stabilité)
        stab = {}
        for nom in ("RISQUE seul (modèle Q1)", "RISQUE × ventes de la substance", "impact attendu · LightGBM Poisson", "ventes seules"):
            stab[nom] = {}
            for w in W:
                msk = ((d["mois"] >= t.loc[w["test"], "mois"].min()) & (d["mois"] <= t.loc[w["test"], "mois"].max())).to_numpy()
                top = TOP[nom][0.10]
                stab[nom][w["nom"]] = float((d["impact"].to_numpy() * top)[msk].sum() / d["impact"].to_numpy()[msk].sum())
        R["populations"][pop]["gain_top10_par_fenetre"] = stab
        print(f"\n=== Population {pop} : {len(d)} lignes, impact>0 sur {(d['impact']>0).mean():.1%}")
        for nom in classements:
            r = tab[nom]
            print(f"{nom:50} gain5/10/20 {r['gain_top5']['valeur']:.2f} {r['gain_top10']['valeur']:.2f} {r['gain_top20']['valeur']:.2f}  "
                  f"rho {r['spearman']['valeur']:.2f}  AUCg75 {r.get('auc_grosse', {}).get('valeur', float('nan')):.2f}", flush=True)
        print("Déviance Poisson n_cis :", {k: round(v['valeur'], 3) for k, v in R['populations'][pop]['deviance_poisson_n_cis'].items()})
    R["seuils"] = {"grosse75": seuil75, "grosse90": seuil90}
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "impact_penuries.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("\nÉcrit : data/resultats/impact_penuries.json")


if __name__ == "__main__":
    main()
