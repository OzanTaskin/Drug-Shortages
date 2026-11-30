"""Question de récurrence : une pénurie terminée pour une substance rechute-t-elle dans les 3, 6 ou 12 mois ?

Usage (depuis dataset/) :
    python -m analyse.recurrence_penuries     # écrit data/resultats/recurrence_penuries.json

Données : shortage_events, pays FR, type `penurie`, hors doublon, hors anomalie de date, hors début censuré à gauche,
avec `atc5`. Les épisodes (au grain du médicament) d'une substance sont fusionnés en « pénuries de substance » (les
épisodes qui se chevauchent n'en font qu'une). Une ligne = (substance, fin d'une pénurie de substance).
  - instant de prédiction T = dernière `fin_connue_le` des épisodes de la pénurie (la fin n'est connue qu'à T) ;
  - lignes écartées : une autre pénurie de la substance a déjà commencé avant T (la rechute est déjà connue) ;
  - cible_h = une nouvelle pénurie de la même substance commence dans (T, T+h], h = 3, 6, 12 mois ; lignes dont T+h
    dépasse la fin d'observation écartées (pas de censure à droite dans la cible) ;
  - variables : uniquement ce qui est publié à T (durée, nombre d'épisodes et de médicaments, historique des pénuries
    terminées avant T, intervalles précédents, saison, et variables du panel au mois précédent T : marché, ventes, prix,
    classe). La cause est « Non renseignée » pour 100 % des épisodes français : inutilisable.
Validation : fenêtres de test semestrielles 2021-S1 → 2025-S2 ; entraînement = lignes dont T+h précède le début de la
fenêtre. IC 95 % : rééchantillonnage des substances (300 tirages). Le modèle de survie (Cox, temps jusqu'à la prochaine
pénurie, censuré au début de la fenêtre de test) prédit P(rechute <= h) = 1 - S(h).
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RACINE = __import__("pathlib").Path(__file__).resolve().parents[1]
CLEAN, FINAL = RACINE / "data" / "clean", RACINE / "data" / "final"
SORTIE = RACINE / "data" / "resultats" / "recurrence_penuries.json"
FIN_OBS = pd.Timestamp("2026-11-05")
HORIZONS = [3, 6, 12]
PANEL_VARS = ["mkt_nb_specialites", "mkt_nb_titulaires", "mkt_nb_generiques", "mkt_hhi_titulaires", "conso_6m_pub",
              "taille_classe", "ue_critique", "age_substance_ans", "prix_boite_pub", "mkt_part_injectable",
              "mkt_part_orale_solide"]


# ----------------------------------------------------------------------------------------------------------------------
def episodes():
    d = pd.read_parquet(CLEAN / "shortage_events.parquet")
    d = d[(d.pays == "FR") & (d.type_episode == "penurie") & ~d.doublon & (d.anomalie_date == "aucune")
          & ~d.censure_gauche & d.atc5.notna()].copy()
    ouvert = d["fin"].isna() | d["ouvert_longue_duree"]  # fin inconnue ou en cours depuis > 2 ans : jamais terminé
    d["fin_eff"] = d["fin"].where(~ouvert, FIN_OBS + pd.Timedelta(days=3650))
    d["fin_pub"] = d["fin_connue_le"].where(~ouvert, FIN_OBS + pd.Timedelta(days=3650))
    return d.sort_values(["atc5", "debut"])[["atc5", "medicament", "debut", "fin_eff", "fin_pub"]]


def spells(ep):
    """Fusion des épisodes qui se chevauchent en pénuries de substance."""
    out = []
    for a, g in ep.groupby("atc5"):
        cur = None
        for r in g.itertuples():
            if cur is not None and r.debut <= cur["fin"]:
                cur["fin"] = max(cur["fin"], r.fin_eff); cur["pub"] = max(cur["pub"], r.fin_pub)
                cur["n_ep"] += 1; cur["meds"].add(r.medicament)
            else:
                if cur is not None:
                    out.append(cur)
                cur = {"atc5": a, "debut": r.debut, "fin": r.fin_eff, "pub": r.fin_pub, "n_ep": 1, "meds": {r.medicament}}
        out.append(cur)
    s = pd.DataFrame(out)
    s["n_med"] = s["meds"].map(len)
    s["ouvert"] = s["fin"] > FIN_OBS
    return s.drop(columns="meds").sort_values(["atc5", "debut"]).reset_index(drop=True)


def lignes(s, panel):
    """Une ligne par fin de pénurie de substance, avec les variables connues à T et les cibles."""
    L = []
    for a, g in s.groupby("atc5"):
        g = g.reset_index(drop=True)
        for i, r in g.iterrows():
            if r.ouvert:
                continue
            T = r.pub
            if T > FIN_OBS:
                continue
            suiv = g[g.debut > r.debut]
            if len(suiv) and suiv.debut.iloc[0] <= T:  # rechute déjà connue à T
                continue
            nxt = suiv.debut.iloc[0] if len(suiv) else pd.NaT
            # historique : pénuries de la substance terminées et connues avant T
            pas = g[(g.pub < T) & (g.index < i)]
            gaps = (g.debut.shift(-1) - g.fin).dt.days  # intervalle entre pénuries consécutives
            gaps_prec = gaps[: i].dropna()
            gaps_prec = gaps_prec[g.pub.iloc[: i].values < np.datetime64(T)] if len(gaps_prec) else gaps_prec
            f = {"atc5": a, "T": T, "debut": r.debut, "fin": r.fin, "t_prochain": (nxt - T).days if pd.notna(nxt) else np.nan,
                 "duree": (r.fin - r.debut).days, "n_ep": r.n_ep, "n_med": r.n_med, "n_passees": len(pas),
                 "passees_12m": int((pas.pub > T - pd.DateOffset(months=12)).sum()),
                 "passees_24m": int((pas.pub > T - pd.DateOffset(months=24)).sum()),
                 "dernier_gap": gaps_prec.iloc[-1] if len(gaps_prec) else 9999,
                 "gap_moyen": gaps_prec.mean() if len(gaps_prec) else 9999,
                 "gap_min": gaps_prec.min() if len(gaps_prec) else 9999,
                 "duree_moy_passee": (pas.fin - pas.debut).dt.days.mean() if len(pas) else 0,
                 "jours_depuis_1ere": (T - g.debut.iloc[0]).days, "mois_T": T.month,
                 "cos_saison": np.cos(2 * np.pi * T.month / 12), "sin_saison": np.sin(2 * np.pi * T.month / 12)}
            for h in HORIZONS:
                lim = T + pd.DateOffset(months=h)
                f[f"obs_{h}"] = lim <= FIN_OBS
                f[f"y_{h}"] = int(pd.notna(nxt) and nxt <= lim)
            L.append(f)
    d = pd.DataFrame(L)
    # variables de panel au mois précédent T (publié) ; manquantes hors couverture 04/2020 → 09/2025
    d["m_panel"] = (d["T"].dt.to_period("M") - 1).dt.to_timestamp()
    d = d.merge(panel[["atc5", "mois"] + PANEL_VARS].rename(columns={"mois": "m_panel"}), on=["atc5", "m_panel"], how="left")
    d["panel_connu"] = d["mkt_nb_specialites"].notna().astype(int)
    d["classe3"] = d["atc5"].str[:4]
    d["atc1"] = d["atc5"].str[0]
    return d.sort_values("T").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------------------
BASE = ["duree", "n_ep", "n_med", "n_passees", "passees_12m", "passees_24m", "dernier_gap", "gap_moyen", "gap_min",
        "duree_moy_passee", "jours_depuis_1ere", "cos_saison", "sin_saison"]
PANEL_V = PANEL_VARS + ["panel_connu"]


def prep(d):
    X = d[BASE + PANEL_V].astype("float64").copy()
    for c in ["duree", "n_ep", "n_med", "dernier_gap", "gap_moyen", "gap_min", "duree_moy_passee", "jours_depuis_1ere",
              "conso_6m_pub", "taille_classe", "mkt_nb_specialites", "prix_boite_pub"]:
        X[c] = np.log1p(X[c].clip(lower=0))
    for a in ["atc1_" + k for k in list("ABCDGHJLMNRSV")]:
        X[a] = (d["atc1"] == a[-1]).astype(int)
    return X


def lgbm():
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=5, max_depth=3, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1,
                              random_state=0, n_jobs=4)


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))


COX_VARS = ["duree", "n_passees", "passees_12m", "dernier_gap", "gap_moyen", "n_med"]


def cox_scores(d, X, tr_idx, te_idx, cut, horizon):
    """Cox sur le temps jusqu'à la prochaine pénurie, censuré au début de la fenêtre de test (aucune information future)."""
    tr = d.loc[tr_idx]
    t_c = (cut - tr["T"]).dt.days.values
    t = tr["t_prochain"].values
    obs = ~np.isnan(t) & (tr["T"] + pd.to_timedelta(np.nan_to_num(t), unit="D") <= cut).values
    dur = np.where(obs, t, t_c).clip(min=1)
    df = X.loc[tr_idx, COX_VARS].copy()
    df["T_"] = dur; df["E_"] = obs.astype(int)
    m = (df - df.mean()) / df.std().replace(0, 1); m["T_"] = df["T_"]; m["E_"] = df["E_"]
    mu, sd = df[COX_VARS].mean(), df[COX_VARS].std().replace(0, 1)
    cph = CoxPHFitter(penalizer=0.1).fit(m, "T_", "E_")
    Z = (X.loc[te_idx, COX_VARS] - mu) / sd
    return 1 - cph.predict_survival_function(Z, times=[horizon * 30.4375]).iloc[0].values, cph


def evaluer(d, X, h, fenetres):
    y_col, o_col = f"y_{h}", f"obs_{h}"
    res = {k: [] for k in ["idx", "constante", "regle", "logit", "lgbm", "cox"]}
    for (a, b) in fenetres:
        te = d.index[(d["T"] >= a) & (d["T"] < b) & d[o_col]]
        tr = d.index[(d["T"] + pd.DateOffset(months=h) < a) & d[o_col]]
        if len(te) == 0 or len(tr) < 100 or d.loc[tr, y_col].nunique() < 2:
            continue
        ytr = d.loc[tr, y_col].values
        res["idx"].append(te.values)
        res["constante"].append(np.full(len(te), ytr.mean()))
        res["regle"].append(d.loc[te, "n_passees"].values.astype(float))
        m = logit().fit(X.loc[tr].fillna(0), ytr); res["logit"].append(m.predict_proba(X.loc[te].fillna(0))[:, 1])
        m = lgbm().fit(X.loc[tr], ytr); res["lgbm"].append(m.predict_proba(X.loc[te])[:, 1])
        res["cox"].append(cox_scores(d, X, d.index[d["T"] < a], te, a, h)[0])
    return {k: np.concatenate(v) for k, v in res.items()}


def ic(y, s, g, ref=None, n=300, graine=0, f=roc_auc_score):
    rng = np.random.default_rng(graine)
    idx = pd.Series(np.arange(len(y))).groupby(np.asarray(g)).apply(np.array).to_list()
    a, e = [], []
    for _ in range(n):
        l = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if y[l].min() == y[l].max():
            continue
        v = f(y[l], s[l]); a.append(v)
        if ref is not None:
            e.append(v - f(y[l], ref[l]))
    r = [float(x) for x in np.percentile(a, [2.5, 97.5])]
    return (r, [float(x) for x in np.percentile(e, [2.5, 97.5])]) if ref is not None else (r, None)


def tableau(d, X, h, fenetres, masque_cond=None):
    r = evaluer(d, X, h, fenetres)
    idx = r["idx"]
    y = d.loc[idx, f"y_{h}"].values; g = d.loc[idx, "atc5"].values
    out = {"n_test": int(len(y)), "taux_base_test": float(y.mean()), "n_substances_test": int(len(set(g))), "modeles": {}}
    # lissage pour la référence : AUC de la règle simple est la référence de comparaison pour les modèles
    for k in ["constante", "regle", "logit", "lgbm", "cox"]:
        s = r[k]
        if k == "constante":
            out["modeles"][k] = {"auc": 0.5, "ap": float(y.mean()), "brier": float(brier_score_loss(y, s))}
            continue
        auc = float(roc_auc_score(y, s)); ap = float(average_precision_score(y, s))
        i1, e1 = ic(y, s, g, ref=r["regle"] if k != "regle" else None)
        o = {"auc": auc, "auc_ic95": i1, "ap": ap}
        if e1:
            o["ecart_auc_vs_regle_ic95"] = e1
        if k != "regle":
            o["brier"] = float(brier_score_loss(y, np.clip(s, 1e-4, 1 - 1e-4)))
        out["modeles"][k] = o
    out["brier_constante"] = out["modeles"]["constante"]["brier"]
    return out, r


# ----------------------------------------------------------------------------------------------------------------------
def chroniques(ep, panel):
    """Fraction du temps en pénurie (mois avec au moins un épisode actif) sur la fenêtre du panel 04/2020 → 09/2025."""
    mois = pd.period_range("2020-04", "2025-09", freq="M")
    atcs = panel["atc5"].unique()
    act = pd.DataFrame(0, index=atcs, columns=mois)
    e = ep[ep.atc5.isin(atcs)]
    for r in e.itertuples():
        a = max(r.debut.to_period("M"), mois[0]); b = min(r.fin_eff.to_period("M"), mois[-1])
        if a <= b:
            act.loc[r.atc5, a:b] = 1
    frac = act.mean(axis=1)
    p = panel[panel.mois == panel.mois.max()].set_index("atc5")
    ref = p[PANEL_VARS + ["mkt_connu"]].copy()
    ref["frac"] = frac.reindex(ref.index)
    ref["jamais"] = ref["frac"] == 0
    out = {"n_substances_panel": int(len(ref)), "n_jamais_en_penurie": int(ref["jamais"].sum()),
           "distribution_frac": {k: float(ref["frac"].quantile(q)) for k, q in
                                 [("p50", .5), ("p75", .75), ("p90", .9), ("p95", .95), ("p99", .99)]}}
    for x in [0.10, 0.20, 0.30, 0.50]:
        out[f"n_chroniques_>{int(x * 100)}%"] = int((ref["frac"] > x).sum())
    X_ = 0.20
    ch = ref[ref["frac"] > X_]; ne = ref[(ref["frac"] > 0) & (ref["frac"] <= X_)]
    prof = {}
    for c in PANEL_VARS:
        a, b = ch[c].dropna(), ne[c].dropna()
        if len(a) > 5 and len(b) > 5:
            prof[c] = {"med_chronique": float(a.median()), "med_autres_avec_penurie": float(b.median()),
                       "p_mannwhitney": float(mannwhitneyu(a, b).pvalue)}
    out["seuil"] = X_; out["n_chroniques"] = int(len(ch)); out["n_autres_avec_penurie"] = int(len(ne))
    out["profil_vs_autres_avec_penurie"] = prof
    # classes ATC1 des chroniques
    out["atc1_chroniques"] = ch.index.str[0].value_counts().to_dict()
    out["part_atc1_toutes_avec_penurie"] = (ref[ref.frac > 0].index.str[0].value_counts(normalize=True).round(3)).to_dict()
    out["taux_chronique_par_atc1"] = (ref[ref.frac > 0].assign(c=lambda z: z.frac > X_).groupby(lambda i: i[0])["c"]
                                      .agg(["mean", "size"]).round(3).to_dict("index"))
    # persistance : fraction 2020-22 vs 2023-25
    m1, m2 = act.loc[:, :pd.Period("2022-09")].mean(axis=1), act.loc[:, pd.Period("2022-10"):].mean(axis=1)
    k = (m1 > 0) | (m2 > 0)
    out["persistance_frac_1ere_vs_2e_moitie_spearman"] = float(spearmanr(m1[k], m2[k])[0])
    ch1 = m1 > X_
    out["parmi_chroniques_1ere_moitie_part_encore_>20%_ensuite"] = float((m2[ch1] > X_).mean()); out["n_chroniques_1ere_moitie"] = int(ch1.sum())
    return out


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ep = episodes()
    s = spells(ep)
    panel = pd.read_parquet(FINAL / "panel_fr.parquet", columns=["atc5", "mois"] + PANEL_VARS + ["mkt_connu"])
    d = lignes(s, panel)
    X = prep(d)
    res = {"definition": __doc__.split("Données :")[1].split("Validation")[0].strip(),
           "donnees": {"episodes_medicament": int(len(ep)), "substances": int(ep.atc5.nunique()), "penuries_substance": int(len(s)),
                       "penuries_ouvertes": int(s.ouvert.sum()), "lignes_(fin_connue)": int(len(d)),
                       "substances_avec_ligne": int(d.atc5.nunique()), "T_min": str(d["T"].min().date()), "T_max": str(d["T"].max().date())}}
    for h in HORIZONS:
        o = d[f"obs_{h}"]
        res["donnees"][f"n_h{h}"] = int(o.sum()); res["donnees"][f"taux_base_h{h}_toutes_lignes"] = float(d.loc[o, f"y_{h}"].mean())
    # parmi les rechutes à 12 mois : quelle part dans les 3 mois ?
    o = d["obs_12"] & (d["y_12"] == 1)
    res["donnees"]["parmi_rechutes_12m_part_dans_3m"] = float((d.loc[o, "t_prochain"] <= 91).mean())
    res["donnees"]["mediane_jours_avant_rechute"] = float(d.loc[d.y_12 == 1, "t_prochain"].median())
    res["donnees"]["taux_rechute_par_n_passees_h12"] = (d[d.obs_12].assign(n=lambda z: z.n_passees.clip(upper=5))
                                                       .groupby("n")["y_12"].agg(["mean", "size"]).round(3).to_dict("index"))
    fen = [(pd.Timestamp(f"{y}-{m}-01"), pd.Timestamp(f"{y + (m == 7)}-{1 if m == 7 else 7}-01")) for y in range(2021, 2026) for m in (1, 7)]
    res["fenetres"] = [f"{a.date()} -> {b.date()}" for a, b in fen]
    res["horizons"] = {}
    store = {}
    for h in HORIZONS:
        res["horizons"][f"{h}m"], store[h] = tableau(d, X, h, fen)
    # importance LightGBM (gain) sur la dernière fenêtre d'entraînement, h=12
    a = fen[-1][0]; tr = d.index[(d["T"] + pd.DateOffset(months=12) < a) & d["obs_12"]]
    m = lgbm().fit(X.loc[tr], d.loc[tr, "y_12"]); imp = pd.Series(m.booster_.feature_importance("gain"), X.columns)
    res["lgbm_h12_importance_gain_top"] = (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    _, cph = cox_scores(d, X, d.index[d["T"] < a], d.index[:2], a, 12)
    res["cox_coefficients_h12"] = {k: {"hr": float(np.exp(v)), "p": float(cph.summary.loc[k, "p"])} for k, v in cph.params_.items()}

    # --- rechutes rapides : (i) h=3 déjà ci-dessus ; (ii) parmi les rechutes à 12 mois, rapide (<= 3 mois) vs lente
    sub = d[d["obs_12"] & (d["y_12"] == 1)].copy()
    sub["rapide"] = (sub["t_prochain"] <= 91).astype(int)
    Xs = X.loc[sub.index]
    pr, pl, pg, ys, gs = [], [], [], [], []
    for (a, b) in [(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-07-01")), (pd.Timestamp("2023-07-01"), pd.Timestamp("2025-01-01"))]:
        te = sub.index[(sub["T"] >= a) & (sub["T"] < b)]; tr = sub.index[sub["T"] + pd.DateOffset(months=12) < a]
        if len(tr) < 80 or sub.loc[tr, "rapide"].nunique() < 2:
            continue
        ys.append(sub.loc[te, "rapide"].values); gs.append(sub.loc[te, "atc5"].values)
        pr.append(sub.loc[te, "n_passees"].values.astype(float))
        pl.append(logit().fit(X.loc[tr].fillna(0), sub.loc[tr, "rapide"]).predict_proba(X.loc[te].fillna(0))[:, 1])
        pg.append(lgbm().fit(X.loc[tr], sub.loc[tr, "rapide"]).predict_proba(X.loc[te])[:, 1])
    if ys:
        y, g = np.concatenate(ys), np.concatenate(gs)
        cond = {"n_test": int(len(y)), "taux_rapide_parmi_rechutes": float(y.mean())}
        for k, s_ in [("regle_n_passees", pr), ("logit", pl), ("lgbm", pg)]:
            s_ = np.concatenate(s_)
            cond[k] = {"auc": float(roc_auc_score(y, s_)), "auc_ic95": ic(y, s_, g)[0]}
        res["rechute_rapide_parmi_rechutes_12m"] = cond
    # --- chroniques
    res["chroniques"] = chroniques(ep, panel)
    # persistance simple : n_passees == 0 vs >0 et durée
    res["controle_persistance"] = {
        "auc_regle_dernier_gap_court_h12": float(roc_auc_score(d.loc[d.obs_12, "y_12"], -d.loc[d.obs_12, "dernier_gap"])),
        "auc_regle_taux_passe_h12": float(roc_auc_score(d.loc[d.obs_12, "y_12"], d.loc[d.obs_12, "passees_24m"])),
        "note": "AUC sur toutes les lignes (descriptif, non hors-échantillon)"}
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: res[k] for k in ["donnees", "horizons", "lgbm_h12_importance_gain_top", "cox_coefficients_h12"]},
                     indent=1, ensure_ascii=False, default=str))
    print(json.dumps(res.get("rechute_rapide_parmi_rechutes_12m"), indent=1))
    print(json.dumps(res["chroniques"], indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
