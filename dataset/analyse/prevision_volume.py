"""Question « volume » : combien de substances seront en nouvelle pénurie (signalées) dans 1 à 3 mois, en France ?

Usage (depuis dataset/) :
    ../.venv/bin/python -m analyse.prevision_volume     # écrit data/resultats/prevision_volume.json

Série retenue : nombre de SUBSTANCES (ATC5 du panel) distinctes avec au moins un signalement ANSM dans le mois,
janvier 2019 → décembre 2025 (84 points), reconstruit depuis `ansm_signalements` (fait transactionnel, jamais
modifié, même source que la cible de la question 1). C'est la plus longue série fiable : `penuries_fr_mensuel` et
`couverture_mensuelle` remontent à 2015 mais reposent sur des photos de page web (trous d'archive, dérive du
périmètre) ; `ansm_declarations` ne couvre que 05/2021 → 12/2024 (44 points). Série de contrôle : « nouvelles
substances affichées » (`couverture_mensuelle`, France, 141 mois, comptes faibles).

Protocole : origine glissante, origines 01/2022 → 09/2025 (45 origines), horizons 1, 2, 3 mois ; à l'origine t, tout
modèle ne voit que y[≤ t] ; les modèles à variables du panel sont réentraînés tous les 3 mois sur des lignes dont
l'étiquette est résolue avant l'origine (pas de fuite). Aucun hyperparamètre n'est réglé sur l'évaluation.

Limite à lire : les modèles de séries utilisent y_t comme s'il était connu à t, alors que les signalements ne sont
publiés qu'avec retard (cf. EXPLICATIONS.md) ; le modèle ascendant, lui, n'utilise que des variables « pub »
(connues à t). La comparaison est donc favorable aux séries (cadre rétrospectif).
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .modeles import CALME, CIBLE, RACINE
from .modeles_riches import NOUVEAU, lgbm, preparer
from .modeles import colonnes, FAMILLES

warnings.filterwarnings("ignore")
SORTIE = RACINE / "data" / "resultats" / "prevision_volume.json"
HS = (1, 2, 3)
DEBUT_SERIE = pd.Period("2019-01", "M")
ORIGINES = pd.period_range("2022-01", "2025-09", freq="M")
NMOIS = 84  # 2019-01 → 2025-12


# ------------------------------------------------------------------------------------------------ série
def construire_serie(atcs):
    s = pd.read_parquet(RACINE / "data" / "clean" / "ansm_signalements.parquet")
    s["m"] = s["date_signalement"].dt.to_period("M")
    idx = pd.period_range(DEBUT_SERIE, "2025-12", freq="M")
    sp = s[s["atc5"].isin(atcs)]
    M = pd.crosstab(sp["m"], sp["atc5"]).reindex(index=idx, columns=sorted(atcs), fill_value=0).clip(upper=1)
    brut = s[~s["ligne_repetee"]].groupby("m").size().reindex(idx, fill_value=0)
    labos = s.groupby("m")["laboratoire_norm"].nunique().reindex(idx, fill_value=0)
    return s, M, brut, labos


# ------------------------------------------------------------------------------------------------ prévisions univariées
def sc(alpha=3.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def sp_():
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000))


def lg_():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=80, learning_rate=0.05, num_leaves=4, min_child_samples=5, subsample=0.8,
                             subsample_freq=1, verbose=-1, random_state=0, n_jobs=2)


def ligne(hist, t, h, mois, exo=None):
    m = mois[t + h]
    f = [hist[t], hist[t - 1], hist[t - 2], hist[t - 2:t + 1].mean(), np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]
    if exo is not None:
        f += list(exo[t])
    return f


def directs(hist, mois, h, fabriques, exo=None, t_min=2):
    """Régressions directes : y_{t+h} sur retards, saisonnalité (et exogènes), apprises sur les t' avec t'+h ≤ t."""
    n = len(hist)
    ts = [k for k in range(max(2, t_min), n - h)]
    X = np.array([ligne(hist, k, h, mois, exo) for k in ts])
    y = hist[[k + h for k in ts]]
    x0 = np.array([ligne(hist, n - 1, h, mois_etendu(mois, n, h), exo)])
    return {nom: float(max(f().fit(X, y).predict(x0)[0], 0)) for nom, f in fabriques.items()}


def mois_etendu(mois, n, h):
    return np.concatenate([mois[:n], [((mois[n - 1] - 1 + k) % 12) + 1 for k in range(1, h + 1)]])


def prevs_univariees(hist, mois, exo=None, t_exo=15):
    """Toutes les prévisions à 1..3 mois depuis l'historique `hist` (le dernier point = l'origine)."""
    n = len(hist)
    out = {"naif": np.repeat(hist[-1], 3).astype(float), "moyenne_mobile_3": np.repeat(hist[-3:].mean(), 3),
           "moyenne_mobile_12": np.repeat(hist[-12:].mean(), 3),
           "naif_saisonnier": np.array([hist[n - 1 + h - 12] for h in HS], float)}
    ic = {}
    try:
        r = ETSModel(pd.Series(hist), error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=12).fit(disp=False, maxiter=200)
        sf = r.get_prediction(start=n, end=n + 2).summary_frame(alpha=0.2)
        out["ets_holt_winters"] = np.maximum(sf["mean"].to_numpy(), 0)
        ic["ets_holt_winters"] = sf[["pi_lower", "pi_upper"]].to_numpy()
    except Exception:
        out["ets_holt_winters"] = out["naif"]
    try:
        r = ETSModel(pd.Series(hist), error="add", trend="add", damped_trend=True).fit(disp=False, maxiter=200)
        sf = r.get_prediction(start=n, end=n + 2).summary_frame(alpha=0.2)
        out["holt_amorti"] = np.maximum(sf["mean"].to_numpy(), 0)
        ic["holt_amorti"] = sf[["pi_lower", "pi_upper"]].to_numpy()
    except Exception:
        out["holt_amorti"] = out["naif"]
    for nom, ordre, sais in (("sarima", (1, 1, 1), (0, 1, 0, 12)), ("arima_111", (1, 1, 1), (0, 0, 0, 0))):
        try:
            r = SARIMAX(hist, order=ordre, seasonal_order=sais).fit(disp=False, maxiter=100)
            fc = r.get_forecast(3)
            out[nom] = np.maximum(fc.predicted_mean, 0)
            ic[nom] = fc.conf_int(alpha=0.2)
        except Exception:
            out[nom] = out["naif"]
    fab = {"ridge_retards": lambda: sc(), "poisson_retards": sp_, "lightgbm_retards": lg_}
    for h in HS:
        d = directs(hist, mois, h, fab)
        for k, v in d.items():
            out.setdefault(k, np.zeros(3))[h - 1] = v
    return out, ic


def prevs_exo(hist, mois, exo, t_min=15):
    """Ridge avec et sans exogènes sur le même échantillon (à partir de 04/2020, début du panel)."""
    out = {"ridge_2020": np.zeros(3), "ridge_exo": np.zeros(3)}
    for h in HS:
        out["ridge_2020"][h - 1] = directs(hist, mois, h, {"r": lambda: sc()}, None, t_min)["r"]
        out["ridge_exo"][h - 1] = directs(hist, mois, h, {"r": lambda: sc()}, exo, t_min)["r"]
    return out


# ------------------------------------------------------------------------------------------------ modèle ascendant
def preparer_bottom_up():
    t = preparer()
    base = colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"])
    dyn, cls = NOUVEAU["dynamique"], NOUVEAU["classe"]
    etat = ["fr_affichee_3m", "fr_affichee_12m", "sig_annee_pub"]
    for c in etat:
        t[c] = t[c].astype("float64")
    t["calme"] = (t[CALME] == 1).astype("float64")
    X = base + dyn + cls + etat + ["calme"]
    for c in X:
        t[c] = t[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return t, X


def bottom_up(t, X, M, classes, origines):
    """Somme des probabilités du modèle substance-mois (LightGBM de la question 1, mêmes variables + état de
    pénurie + saison) : un modèle par horizon h (« signalement le mois t+h ») et un modèle de la fenêtre à 3 mois
    (cible exacte de la question 1). Réentraîné tous les 3 mois sur des lignes dont l'étiquette est résolue."""
    atcs = list(M.columns)
    pos_atc = pd.Series(range(len(atcs)), index=atcs)
    t = t.copy()
    t["pos"] = t["mi"] + 11  # position dans la série (2019-01 = 0) ; mi = 4 pour 2020-04
    t["ia"] = t["atc5"].map(pos_atc).to_numpy()
    Mn = M.to_numpy()
    lettre = t["atc5"].str[0].to_numpy()
    res = {h: {"total": [], "classes": []} for h in list(HS) + ["fenetre3"]}
    for b in range(0, len(origines), 3):
        bloc = origines[b:b + 3]
        mi0 = (bloc[0].year - 2020) * 12 + bloc[0].month
        for h in list(HS) + ["fenetre3"]:
            if h == "fenetre3":
                y = t["cible"].astype(float)
                hh = 3
            else:
                hh = h
                p = t["pos"] + hh
                y = pd.Series(np.where(p < Mn.shape[0], Mn[np.minimum(p, Mn.shape[0] - 1), t["ia"]], np.nan), index=t.index)
            a = ((t["mi"] <= mi0 - hh) & y.notna()).to_numpy()
            mois_cible = ((t["mois"].dt.month - 1 + hh) % 12 + 1)
            Xt = t[X].copy()
            Xt["s"], Xt["c"] = np.sin(2 * np.pi * mois_cible / 12), np.cos(2 * np.pi * mois_cible / 12)
            mod = lgbm(n_estimators=200)().fit(Xt[a], y[a])
            for o in bloc:
                mi = (o.year - 2020) * 12 + o.month
                r = (t["mi"] == mi).to_numpy()
                pr = mod.predict_proba(Xt[r])[:, 1]
                res[h]["total"].append(float(pr.sum()))
                res[h]["classes"].append(pd.Series(pr).groupby(lettre[r]).sum().reindex(classes, fill_value=0.0).to_numpy())
    return res


# ------------------------------------------------------------------------------------------------ évaluation
def dm(e_ref, e_mod, h, carre=False):
    """Diebold-Mariano (correction de Harvey-Leybourne-Newbold) : d = perte(réf) - perte(modèle) ; >0 : modèle meilleur."""
    d = (e_ref ** 2 - e_mod ** 2) if carre else (np.abs(e_ref) - np.abs(e_mod))
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return None
    dc = d - d.mean()
    v = sum((1 if k == 0 else 2) * np.sum(dc[k:] * dc[:n - k]) / n for k in range(h))
    if v <= 0:
        return None
    stat = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"stat": float(stat), "p": float(2 * (1 - stats.t.cdf(abs(stat), n - 1)))}


def intervalle_empirique(err, h, niveau=0.8, mini=10):
    """Couverture d'un intervalle ± quantile des erreurs absolues passées déjà observées (réalisées à l'origine)."""
    ok, n = [], len(err)
    for k in range(n):
        passees = np.abs(err[: max(k - h + 1, 0)])
        if len(passees) >= mini:
            q = np.quantile(passees, niveau, method="higher")
            ok.append(abs(err[k]) <= q)
    return (float(np.mean(ok)), len(ok)) if ok else (None, 0)


def resume(vrai, prev, h, echelle):
    """MAE, RMSE, MASE (échelle in-sample), MASE vs naïf et test DM contre le naïf."""
    e = vrai - prev["naif"][:, h - 1]
    out = {}
    for nom, p in prev.items():
        er = vrai - p[:, h - 1]
        out[nom] = {"mae": float(np.mean(np.abs(er))), "rmse": float(np.sqrt(np.mean(er ** 2))),
                    "mase": float(np.mean(np.abs(er)) / echelle), "mase_vs_naif": float(np.mean(np.abs(er)) / np.mean(np.abs(e))),
                    "dm_vs_naif_mae": dm(e, er, h) if nom != "naif" else None,
                    "dm_vs_naif_mse": dm(e, er, h, True) if nom != "naif" else None}
    return out


def analyse_structure(y, brut, labos, s):
    idx = y.index
    d = pd.DataFrame({"y": y.to_numpy(), "annee": idx.year, "mois": idx.month, "t": np.arange(len(y))})
    R = {"moyenne_par_annee": {int(a): float(v) for a, v in d.groupby("annee")["y"].mean().items()},
         "signalements_par_annee_mensuel": {int(a): float(v) for a, v in brut.groupby(brut.index.year).mean().items()},
         "laboratoires_par_mois": {int(a): float(v) for a, v in labos.groupby(labos.index.year).mean().items()},
         "signalements_par_substance": {int(a): float(v) for a, v in (brut.groupby(brut.index.year).sum() / y.groupby(y.index.year).sum()).items()}}
    # Saisonnalité : effet des mois, année en effet fixe (absorbe tendance et ruptures de niveau)
    m1 = smf.ols("y ~ C(annee)", d).fit()
    m2 = smf.ols("y ~ C(annee) + C(mois)", d).fit()
    f, p, _ = m2.compare_f_test(m1)
    d["rel"] = d["y"] / d.groupby("annee")["y"].transform("mean")
    indice = d.groupby("mois")["rel"].mean()
    R["saisonnalite"] = {"F_effet_mois_annee_fixe": float(f), "p": float(p), "indice_par_mois": {int(k): float(v) for k, v in indice.items()},
                         "annees_au_dessus_de_1_par_mois": {int(k): int(v) for k, v in d.assign(h=d["rel"] > 1).groupby("mois")["h"].sum().items()},
                         "hiver_dec_jan_fev_vs_reste": float(d[d["mois"].isin([12, 1, 2])]["rel"].mean() - d[~d["mois"].isin([12, 1, 2])]["rel"].mean()),
                         "autocorr_lag12_residus_annee": float(pd.Series(m1.resid.to_numpy()).autocorr(12))}
    # Rupture de niveau : sup-F sur un saut de moyenne (trimming 15 %, valeur critique 5 % d'Andrews ≈ 8,85)
    n = len(d)
    meilleur = (0, None)
    for k in range(int(0.15 * n), int(0.85 * n)):
        d["post"] = (d["t"] >= k).astype(float)
        fm = smf.ols("y ~ post", d).fit()
        if fm.fvalue > meilleur[0]:
            meilleur = (float(fm.fvalue), str(idx[k]))
    R["rupture_niveau"] = {"sup_F": meilleur[0], "date": meilleur[1], "seuil_andrews_5pct": 8.85,
                           "note": "test sur une moyenne constante : rejette aussi une simple tendance ; pas une preuve d'effet de déclaration"}
    # tendance seule puis tendance + saut
    m_t = smf.ols("y ~ t", d).fit()
    R["tendance_lineaire"] = {"pente_par_mois": float(m_t.params["t"]), "p": float(m_t.pvalues["t"]), "R2": float(m_t.rsquared)}
    R["cv_par_annee"] = {int(a): float(g.std() / g.mean()) for a, g in d.groupby("annee")["y"]}
    R["adf_p_niveau"] = float(sm.tsa.adfuller(y.to_numpy(), regression="c", autolag="AIC")[1])
    R["adf_p_diff1"] = float(sm.tsa.adfuller(np.diff(y.to_numpy()), regression="c", autolag="AIC")[1])
    return R


def main():
    t0 = time.time()
    t, X = preparer_bottom_up()
    atcs = sorted(t["atc5"].unique())
    s, M, brut, labos = construire_serie(set(atcs))
    y = M.sum(axis=1).astype(float)
    couverture = float(s["atc5"].isin(atcs).mean())
    lettres = sorted({a[0] for a in atcs})
    Y = M.T.groupby(lambda a: a[0]).sum().T.reindex(columns=lettres).astype(float)
    print(f"série : {len(y)} points ({y.index[0]} → {y.index[-1]}), moyenne {y.mean():.0f} ; signalements dans le panel : {couverture:.1%}")
    mois_num = y.index.month.to_numpy()
    pos0 = {o: int((o - DEBUT_SERIE).n) for o in ORIGINES}
    # exogènes agrégés du panel (connus à t)
    pan = pd.read_parquet(RACINE / "data" / "final" / "panel_fr.parquet")
    pan["mp"] = pan["mois"].dt.to_period("M")
    g = pan.groupby("mp")
    ex = pd.DataFrame({"conso": np.log(g["conso_6m_pub"].sum().astype(float)),
                       "ue_nouvelles": g[["se_nouvelle_3m", "cz_nouvelle_3m", "sk_nouvelle_3m", "no_nouvelle_3m"]].sum().sum(axis=1).astype(float),
                       "it_affichee": g["it_affichee_3m"].sum().astype(float)}).reindex(y.index)
    exo = ex.fillna(0).to_numpy()
    # K : fenêtre à 3 mois (cible exacte de la question 1), toutes substances
    K = pd.Series({p: float(M.loc[p + 1:p + 3].max().sum()) if p + 3 <= M.index[-1] else np.nan for p in y.index})
    cible_tot = pan.groupby("mp")["cible"].sum()
    ok = K.index.intersection(cible_tot.index)
    ecart_cible = float((K[ok] - cible_tot[ok]).abs().max())
    print("écart max reconstruction K vs somme de la cible du panel :", ecart_cible)

    # --------------- prévisions
    nO = len(ORIGINES)
    noms_u = None
    prev = {}
    ic_nat = {}
    prev_cls = {c: {} for c in lettres}
    for io, o in enumerate(ORIGINES):
        i = pos0[o]
        h_ = y.to_numpy()[: i + 1]
        out, ic = prevs_univariees(h_, mois_num, None)
        out.update(prevs_exo(h_, mois_num, exo))
        for k, v in out.items():
            prev.setdefault(k, np.zeros((nO, 3)))[io] = v
        for k, v in ic.items():
            ic_nat.setdefault(k, np.zeros((nO, 3, 2)))[io] = np.asarray(v)
        for j, c in enumerate(lettres):
            hc = Y[c].to_numpy()[: i + 1]
            o_c = {"naif": np.repeat(hc[-1], 3), "moyenne_mobile_3": np.repeat(hc[-3:].mean(), 3),
                   "naif_saisonnier": np.array([hc[i + h - 12] for h in HS], float)}
            try:
                r = ETSModel(pd.Series(hc), error="add", trend="add", damped_trend=True).fit(disp=False, maxiter=100)
                o_c["holt_amorti"] = np.maximum(np.asarray(r.forecast(3)), 0)
            except Exception:
                o_c["holt_amorti"] = o_c["naif"]
            for h in HS:
                o_c.setdefault("ridge_retards", np.zeros(3))[h - 1] = directs(hc, mois_num, h, {"r": lambda: sc()})["r"]
            for k, v in o_c.items():
                prev_cls[c].setdefault(k, np.zeros((nO, 3)))[io] = v
        if io % 10 == 0:
            print(f"  origine {o} ({time.time() - t0:.0f}s)", flush=True)
    # K : modèles simples sur la fenêtre à 3 mois
    kwin = np.array([M.iloc[pos0[o] - 2:pos0[o] + 1].max().sum() for o in ORIGINES], float)  # 3 derniers mois connus
    prevK = {"naif_trois_derniers_mois": kwin}
    kv = np.array([K[o] for o in ORIGINES])
    # régression ridge sur y_t, y_{t-1}, y_{t-2}, saison -> K_t (échantillon : origines dont K est résolu)
    prevK["ridge_retards"] = np.zeros(nO)
    for io, o in enumerate(ORIGINES):
        i = pos0[o]
        ts = [k for k in range(15, i - 2) if not np.isnan(K.iloc[k])]  # K_k résolu si k+3 ≤ i
        Xk = np.array([ligne(y.to_numpy(), k, 0, mois_num) for k in ts])
        Xk[:, -2], Xk[:, -1] = np.sin(2 * np.pi * (mois_num[ts] % 12 + 1) / 12), np.cos(2 * np.pi * (mois_num[ts] % 12 + 1) / 12)
        x0 = np.array([ligne(y.to_numpy(), i, 0, mois_num)])
        m_n = mois_num[i] % 12 + 1
        x0[0, -2], x0[0, -1] = np.sin(2 * np.pi * m_n / 12), np.cos(2 * np.pi * m_n / 12)
        prevK["ridge_retards"][io] = max(sc().fit(Xk, K.iloc[ts].to_numpy()).predict(x0)[0], 0)
    prevK["moyenne_mobile_K_resolu"] = np.array([K.iloc[pos0[o] - 5:pos0[o] - 2].mean() for o in ORIGINES])  # 3 dernières K résolues

    bu = bottom_up(t, X, M, lettres, list(ORIGINES))
    print(f"bottom-up fait ({time.time() - t0:.0f}s)")
    prev["bottom_up_q1"] = np.array([[bu[h]["total"][io] for h in HS] for io in range(nO)])
    for j, c in enumerate(lettres):
        prev_cls[c]["bottom_up_q1"] = np.array([[bu[h]["classes"][io][j] for h in HS] for io in range(nO)])
    prevK["bottom_up_q1"] = np.array(bu["fenetre3"]["total"])
    # mélange non réglé : moyenne simple ridge + ascendant
    prev["melange_ridge_bottom_up"] = (prev["ridge_retards"] + prev["bottom_up_q1"]) / 2
    for c in lettres:
        prev_cls[c]["melange_ridge_bottom_up"] = (prev_cls[c]["ridge_retards"] + prev_cls[c]["bottom_up_q1"]) / 2
    prevK["melange_ridge_bottom_up"] = (prevK["ridge_retards"] + prevK["bottom_up_q1"]) / 2

    # --------------- métriques
    R = {"serie": {"nom": "substances ATC5 (panel) avec au moins un signalement ANSM dans le mois", "debut": str(y.index[0]),
                   "fin": str(y.index[-1]), "n": int(len(y)), "moyenne": float(y.mean()), "ecart_type": float(y.std()),
                   "part_signalements_dans_le_panel": couverture,
                   "pourquoi": "la plus longue série transactionnelle fiable (84 mois) ; `ansm_declarations` 44 mois, "
                               "`penuries_fr_mensuel` 141 mois mais issue de photos de page web (trous d'archive)",
                   "ecart_max_reconstruction_vs_cible_panel": ecart_cible},
         "protocole": {"origines": [str(ORIGINES[0]), str(ORIGINES[-1]), nO], "horizons": list(HS),
                       "reentrainement_bottom_up": "tous les 3 mois, etiquettes resolues avant l'origine",
                       "note_temps_reel": "les modèles de séries utilisent y_t sans latence de publication : cadre rétrospectif favorable"}}
    cible_h = {h: np.array([y.to_numpy()[pos0[o] + h] for o in ORIGINES]) for h in HS}
    echelle = float(np.mean(np.abs(np.diff(y.to_numpy()[:pos0[ORIGINES[0]] + 1]))))
    R["echelle_mase_naif_1pas_insample"] = echelle
    R["total"] = {str(h): resume(cible_h[h], prev, h, echelle) for h in HS}
    # couverture d'intervalles à 80 %
    cov = {}
    for h in HS:
        cov[str(h)] = {}
        for nom, arr in ic_nat.items():
            lo, hi = arr[:, h - 1, 0], arr[:, h - 1, 1]
            cov[str(h)][nom + "_natif"] = {"couverture": float(np.mean((cible_h[h] >= lo) & (cible_h[h] <= hi))), "largeur_moy": float(np.mean(hi - lo)), "n": nO}
        for nom in ("naif", "ridge_retards", "bottom_up_q1", "melange_ridge_bottom_up", "ets_holt_winters"):
            c_, n_ = intervalle_empirique(cible_h[h] - prev[nom][:, h - 1], h)
            cov[str(h)][nom + "_empirique"] = {"couverture": c_, "n": n_}
    R["couverture_80pct"] = cov
    # variables exogènes
    R["exogenes"] = {str(h): {"ridge_2020_mae": R["total"][str(h)]["ridge_2020"]["mae"], "ridge_exo_mae": R["total"][str(h)]["ridge_exo"]["mae"],
                              "dm_exo_vs_sans": dm(cible_h[h] - prev["ridge_2020"][:, h - 1], cible_h[h] - prev["ridge_exo"][:, h - 1], h)}
                     for h in HS}
    # fenêtre à 3 mois
    echK = float(np.mean(np.abs(np.diff(K.dropna().to_numpy()[:20]))))
    eK = kv - prevK["naif_trois_derniers_mois"]
    R["fenetre_3_mois_cible_q1"] = {"moyenne": float(np.mean(kv)), "origines": nO,
                                    "modeles": {n: {"mae": float(np.mean(np.abs(kv - p))), "rmse": float(np.sqrt(np.mean((kv - p) ** 2))),
                                                    "mase_vs_naif": float(np.mean(np.abs(kv - p)) / np.mean(np.abs(eK))),
                                                    "dm_vs_naif_mae": dm(eK, kv - p, 3) if n != "naif_trois_derniers_mois" else None}
                                                for n, p in prevK.items()}}
    # classes ATC niveau 1
    cl = {}
    tot_abs = {}
    for c in lettres:
        yc = Y[c].to_numpy()
        cl[c] = {"moyenne": float(yc.mean()), "n_substances_panel": int(sum(a[0] == c for a in atcs)), "par_horizon": {}}
        for h in HS:
            vr = np.array([yc[pos0[o] + h] for o in ORIGINES])
            cl[c]["par_horizon"][str(h)] = {n: float(np.mean(np.abs(vr - p[:, h - 1]))) for n, p in prev_cls[c].items()}
            for n, p in prev_cls[c].items():
                tot_abs.setdefault((n, h), 0.0)
                tot_abs[(n, h)] += float(np.sum(np.abs(vr - p[:, h - 1])))
    R["classes_atc1"] = cl
    R["classes_agregat_mae_vs_naif"] = {str(h): {n: float(tot_abs[(n, h)] / tot_abs[("naif", h)]) for n in prev_cls[lettres[0]]} for h in HS}
    gagne = {str(h): {n: int(sum(cl[c]["par_horizon"][str(h)][n] < cl[c]["par_horizon"][str(h)]["naif"] for c in lettres)) for n in prev_cls[lettres[0]] if n != "naif"} for h in HS}
    R["classes_nb_classes_battant_le_naif"] = gagne
    # série de contrôle : nouvelles substances affichées (FR, photos)
    cv = pd.read_parquet(RACINE / "data" / "clean" / "couverture_mensuelle.parquet")
    cv = cv[cv["pays"] == "FR"].set_index(cv[cv["pays"] == "FR"]["mois"].dt.to_period("M"))
    yc2 = cv["nouvelles_substances"].astype(float)
    yc2 = yc2[yc2.index <= "2026-09"]
    ctl = {"n": int(len(yc2)), "moyenne": float(yc2.mean()), "part_mois_fiables": float(cv["fiable"].mean())}
    mn2 = yc2.index.month.to_numpy()
    orig2 = pd.period_range("2022-01", yc2.index[-1] - 3, freq="M")
    p2 = {}
    for o in orig2:
        i = int((o - yc2.index[0]).n)
        out, _ = prevs_univariees(yc2.to_numpy()[: i + 1], mn2, None)
        for k in ("naif", "moyenne_mobile_3", "moyenne_mobile_12", "naif_saisonnier", "ets_holt_winters", "sarima", "ridge_retards"):
            p2.setdefault(k, []).append(out[k])
    p2 = {k: np.array(v) for k, v in p2.items()}
    ctl["origines"] = len(orig2)
    ctl["mae_par_horizon"] = {}
    for h in HS:
        vr = np.array([yc2.to_numpy()[int((o - yc2.index[0]).n) + h] for o in orig2])
        e0 = vr - p2["naif"][:, h - 1]
        ctl["mae_par_horizon"][str(h)] = {k: {"mae": float(np.mean(np.abs(vr - v[:, h - 1]))),
                                              "mase_vs_naif": float(np.mean(np.abs(vr - v[:, h - 1])) / np.mean(np.abs(e0))),
                                              "dm_p": (dm(e0, vr - v[:, h - 1], h) or {}).get("p") if k != "naif" else None}
                                          for k, v in p2.items()}
    R["serie_controle_nouvelles_substances_affichees"] = ctl
    R["structure"] = analyse_structure(y, brut, labos, s)
    R["structure"]["taux_positifs_cible_par_annee"] = {int(a): float(v) for a, v in pan.groupby(pan["mois"].dt.year)["cible"].mean().items()}
    R["duree_s"] = time.time() - t0

    # --------------- affichage
    print("\nMASE vs naïf (MAE modèle / MAE naïf) ; entre parenthèses p de Diebold-Mariano (MAE) ; MAE du naïf en dernière ligne")
    ordre = list(prev)
    print(f"{'modèle':28}" + "".join(f"{'h=' + str(h):>16}" for h in HS))
    for n in ordre:
        l = f"{n:28}"
        for h in HS:
            r = R["total"][str(h)][n]
            p = (r["dm_vs_naif_mae"] or {}).get("p")
            l += f"{r['mase_vs_naif']:9.2f}" + (f" ({p:.2f})" if p is not None else "       ")
        print(l)
    print(f"{'MAE du naïf':28}" + "".join(f"{R['total'][str(h)]['naif']['mae']:16.1f}" for h in HS))
    print("\nMAE par modèle :")
    for n in ordre:
        print(f"{n:28}" + "".join(f"{R['total'][str(h)][n]['mae']:16.1f}" for h in HS))
    print("\nFenêtre 3 mois (cible exacte Q1) :", {n: round(v["mae"], 1) for n, v in R["fenetre_3_mois_cible_q1"]["modeles"].items()},
          {n: round(v["mase_vs_naif"], 2) for n, v in R["fenetre_3_mois_cible_q1"]["modeles"].items()}, "moyenne K", round(float(np.mean(kv)), 1))
    print("\nClasses (MAE agrégée / naïf) :", {h: {k: round(v, 2) for k, v in d.items()} for h, d in R["classes_agregat_mae_vs_naif"].items()})
    print("Classes battant le naïf :", R["classes_nb_classes_battant_le_naif"])
    print("Couverture 80 % h=1..3 :", {h: {k: (round(v["couverture"], 2) if v["couverture"] is not None else None) for k, v in d.items()} for h, d in cov.items()})
    print("Exo :", {h: (round(v["ridge_2020_mae"], 1), round(v["ridge_exo_mae"], 1), (v["dm_exo_vs_sans"] or {}).get("p")) for h, v in R["exogenes"].items()})
    st = R["structure"]
    print("Saison :", st["saisonnalite"]["F_effet_mois_annee_fixe"], st["saisonnalite"]["p"], st["saisonnalite"]["indice_par_mois"])
    print("Rupture :", st["rupture_niveau"], "ADF", st["adf_p_niveau"], st["adf_p_diff1"])
    print("Par an :", st["moyenne_par_annee"], st["signalements_par_substance"], st["taux_positifs_cible_par_annee"])
    print("Contrôle :", {h: {k: round(v["mase_vs_naif"], 2) for k, v in d.items()} for h, d in ctl["mae_par_horizon"].items()})
    bias = {str(h): float(np.mean(prev["bottom_up_q1"][:, h - 1] - cible_h[h])) for h in HS}
    R["biais_bottom_up_moyen"] = bias
    R["correlation_bottom_up_vs_realise"] = {str(h): float(np.corrcoef(prev["bottom_up_q1"][:, h - 1], cible_h[h])[0, 1]) for h in HS}
    print("Biais bottom-up:", bias, R["correlation_bottom_up_vs_realise"])
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: None if o is None else float(o)))
    print(f"\n{SORTIE} écrit en {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
