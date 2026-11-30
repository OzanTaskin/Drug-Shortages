"""Question « DURÉE » : une pénurie affichée en France va-t-elle durer longtemps ?

Usage (depuis dataset/) :  python -m analyse.duree_penuries   -> data/resultats/duree_penuries.json

Données : shortage_events, pays FR, type_episode == 'penurie', hors doublon, anomalie_date == 'aucune', hors censure à gauche,
atc5 connu. Date de début = `debut`. Date d'observation = 2026-11-05 (dernière publication).
Cible binaire : durée > h jours (h = 90 et 365). Un épisode est positif s'il a duré plus de h jours (terminé ou encore ouvert),
négatif s'il s'est terminé avant h jours, et EXCLU s'il est encore ouvert avec un âge < h (issue inconnue : censure à droite).
Modèle de survie : Cox / AFT Weibull sur toute la durée, censure à droite pour les épisodes ouverts.
Variables, toutes connues au début de l'épisode : mois, ATC niveau 1/3, historique FR de la même substance (épisodes déjà
commencés, durées des épisodes DÉJÀ TERMINÉS et connus avant le début), épisodes simultanés dans la sous-classe, déclarations
ANSM (cause, rupture avérée) de la substance dans les 60 jours précédant le début, marché et consommation (panel au mois
précédent, 2020-04 à 2025-09, sinon manquant), nombre de titulaires.
Validation temporelle : entraînement = débuts <= 2021-12-31 avec issue connue au 2022-12-31 (statuts tronqués à cette date, pas
d'information postérieure) ; test = débuts >= 2023-01-01. IC 95 % : rééchantillonnage des substances (atc5).
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
CLEAN = "data/clean/"
ASOF = pd.Timestamp("2026-11-05")
CUT = pd.Timestamp("2022-12-31")      # fin du passé pour l'entraînement
TEST0 = pd.Timestamp("2023-01-01")
TRAIN_END = pd.Timestamp("2021-12-31")


def charger():
    e = pd.read_parquet(CLEAN + "shortage_events.parquet")
    e = e[(e.pays == "FR") & (e.type_episode == "penurie") & (~e.doublon) & (e.anomalie_date == "aucune")
          & e.atc5.notna() & (~e.censure_gauche) & e.debut.notna()].copy().reset_index(drop=True)
    e["fin_obs"] = e.fin.where(~e.en_cours & e.fin.notna())
    e["fin_k"] = e.fin_connue_le.where(e.fin_obs.notna())
    e["event"] = e.fin_obs.notna()
    e["T"] = ((e.fin_obs.fillna(ASOF) - e.debut).dt.days).clip(lower=0).astype(float)
    e["a3"] = e.atc5.str[:3]; e["a1"] = e.atc5.str[0]
    e["mois"] = e.debut.dt.month
    e = e.sort_values("debut").reset_index(drop=True)
    return e


def variables(e):
    # historique causal de la même substance (atc5) : seulement les épisodes déjà commencés / terminés et connus avant le début
    nb_prec, nb_term, med_dur, last_dur, depuis, simult3, simult5 = [], [], [], [], [], [], []
    for i, r in e.iterrows():
        m = (e.atc5 == r.atc5) & (e.debut < r.debut)
        nb_prec.append(m.sum())
        t = e[m & e.event & (e.fin_k <= r.debut)]
        nb_term.append(len(t)); med_dur.append(np.log1p(t["T"].median()) if len(t) else np.nan)
        last_dur.append(np.log1p(t.sort_values("debut")["T"].iloc[-1]) if len(t) else np.nan)
        prev = e[m]
        depuis.append((r.debut - prev.debut.max()).days if len(prev) else 3000)
        a = (e.a3 == r.a3) & (e.debut <= r.debut) & (e.index != i) & (~(e.event & (e.fin_k <= r.debut)))
        simult3.append(a.sum()); simult5.append((a & (e.atc5 == r.atc5)).sum())
    e["h_nb_prec"] = nb_prec; e["h_nb_term"] = nb_term; e["h_med_dur"] = med_dur; e["h_last_dur"] = last_dur
    e["h_depuis"] = np.log1p(depuis); e["h_simult_classe"] = simult3; e["h_simult_subst"] = simult5
    # déclarations ANSM de la substance dans les 60 jours avant le début
    d = pd.read_parquet(CLEAN + "ansm_declarations.parquet")
    d = d[~d.doublon & d.atc5.notna()][["atc5", "date_declaration", "classification", "famille_cause"]]
    d["rupt"] = (d.classification == "rupture").astype(float)
    fam = sorted(d.famille_cause.dropna().astype(str).unique())
    g = {k: v for k, v in d.groupby("atc5")}
    rows = []
    for _, r in e.iterrows():
        x = g.get(r.atc5)
        o = {"d_nb60": 0, "d_rupt60": np.nan}
        for f in fam: o["d_" + f] = 0.0
        if x is not None:
            x = x[(x.date_declaration <= r.debut) & (x.date_declaration > r.debut - pd.Timedelta(days=60))]
            if len(x):
                o["d_nb60"] = len(x); o["d_rupt60"] = x.rupt.max()
                for f in x.famille_cause.dropna().astype(str).unique(): o["d_" + f] = 1.0
        rows.append(o)
    e = pd.concat([e, pd.DataFrame(rows)], axis=1)
    # marché / consommation : panel du mois précédent le début
    p = pd.read_parquet("data/final/panel_fr.parquet")
    pc = ["conso_6m_pub", "conso_tendance_6m", "mkt_nb_specialites", "mkt_nb_titulaires", "mkt_nb_generiques",
          "mkt_part_injectable", "mkt_part_orale_solide", "mkt_hhi_titulaires", "age_substance_ans", "prix_boite_pub",
          "prix_rel_classe", "taille_classe", "ue_critique"]
    p = p[["atc5", "mois"] + pc].copy()
    p["mois"] = p["mois"] + pd.offsets.MonthBegin(1)    # valeur du mois m-1 disponible au mois m
    e["mois_deb"] = e.debut.dt.to_period("M").dt.to_timestamp()
    e = e.merge(p.rename(columns={"mois": "mois_deb"}), on=["atc5", "mois_deb"], how="left")
    for c in ["conso_6m_pub", "mkt_nb_specialites", "mkt_nb_titulaires", "mkt_nb_generiques", "prix_boite_pub", "taille_classe"]:
        e[c] = np.log1p(e[c].astype(float))
    e["conso_tendance_6m"] = np.log(e["conso_tendance_6m"].astype(float))
    e["panel_ok"] = e.conso_6m_pub.notna().astype(float)
    return e


def cible(e, h, cens=None):
    """y = durée > h ; None si issue inconnue. `cens` = date de troncature des connaissances (None = observation complète)."""
    T = e["T"].copy(); ev = e.event.copy()
    if cens is not None:
        connu = e.event & (e.fin_k <= cens)
        T = np.where(connu, e["T"], (cens - e.debut).dt.days.clip(lower=0)); ev = connu
        T = pd.Series(T, index=e.index)
    y = pd.Series(np.nan, index=e.index)
    y[T > h] = 1; y[(T <= h) & ev] = 0
    return y


def ic(y, s, groupes, ref=None, n=500, graine=0):
    rng = np.random.default_rng(graine)
    idx = pd.Series(np.arange(len(y))).groupby(np.asarray(groupes)).apply(np.array).to_list()
    a, d = [], []
    for _ in range(n):
        l = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if y[l].min() == y[l].max(): continue
        v = roc_auc_score(y[l], s[l]); a.append(v)
        if ref is not None: d.append(v - roc_auc_score(y[l], ref[l]))
    r = {"auc_ic95": [round(float(x), 3) for x in np.percentile(a, [2.5, 97.5])]}
    if ref is not None: r["ecart_ic95"] = [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
    return r


def ic_cindex(T, ev, s, groupes, ref=None, n=300, graine=0):
    rng = np.random.default_rng(graine)
    idx = pd.Series(np.arange(len(T))).groupby(np.asarray(groupes)).apply(np.array).to_list()
    a, d = [], []
    for _ in range(n):
        l = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        v = concordance_index(T[l], s[l], ev[l]); a.append(v)
        if ref is not None: d.append(v - concordance_index(T[l], ref[l], ev[l]))
    r = {"cindex_ic95": [round(float(x), 3) for x in np.percentile(a, [2.5, 97.5])]}
    if ref is not None: r["ecart_ic95"] = [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
    return r


def main():
    e = variables(charger())
    num = ["mois", "h_nb_prec", "h_nb_term", "h_med_dur", "h_last_dur", "h_depuis", "h_simult_classe", "h_simult_subst",
           "d_nb60", "d_rupt60", "conso_6m_pub", "conso_tendance_6m", "mkt_nb_specialites", "mkt_nb_titulaires",
           "mkt_nb_generiques", "mkt_part_injectable", "mkt_part_orale_solide", "mkt_hhi_titulaires", "age_substance_ans",
           "prix_boite_pub", "prix_rel_classe", "taille_classe", "ue_critique", "panel_ok"] + \
          [c for c in e.columns if c.startswith("d_") and c not in ("d_nb60", "d_rupt60")]
    num = list(dict.fromkeys(num))
    for c in num: e[c] = e[c].astype(float)
    a1 = pd.get_dummies(e.a1, prefix="a1").astype(float)
    e = pd.concat([e, a1], axis=1)
    lin = num + list(a1.columns)
    e["a3c"] = e.a3.astype("category")

    tr = e[e.debut <= TRAIN_END].copy(); te = e[e.debut >= TEST0].copy()
    out = {"definition": __doc__.strip().split("\n")[2:12], "n_total": int(len(e)),
           "n_train_debuts<=2021": int(len(tr)), "n_test_debuts>=2023": int(len(te)),
           "duree_mediane_jours_termines": float(e[e.event]["T"].median()), "part_en_cours": float((~e.event).mean()),
           "resultats": {}}
    # médiane imputée sur l'entraînement
    med = tr[lin].median()
    def Xl(d): return d[lin].fillna(med).fillna(0).values
    def Xg(d): return d[lin + ["a3c"]].assign(a3c=pd.Categorical(d.a3, categories=tr.a3.astype("category").cat.categories))

    for h in (90, 365):
        ytr = cible(tr, h, CUT); yte = cible(te, h, None)
        mtr, mte = ytr.notna().values, yte.notna().values
        Atr, Ate = tr[mtr], te[mte]; ytr_, yte_ = ytr[mtr].values.astype(int), yte[mte].values.astype(int)
        grp = Ate.atc5.values; br = float(ytr_.mean())
        r = {"n_train": int(mtr.sum()), "taux_base_train": round(br, 3), "n_test": int(mte.sum()), "taux_base_test": round(float(yte_.mean()), 3),
             "n_test_exclus_issue_inconnue": int((~mte).sum()), "n_substances_test": int(len(set(grp)))}
        s_ref = np.full(len(yte_), br)
        r["reference_constante"] = {"auc": 0.5, "brier": round(brier_score_loss(yte_, s_ref), 4), "pr_auc": round(float(yte_.mean()), 3)}
        # médiane historique de la substance (signal brut de persistance)
        hist = Ate.h_med_dur.fillna(Ate.h_med_dur.median() if Ate.h_med_dur.notna().any() else 0).values
        mods = {}
        lg = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000)).fit(Xl(Atr), ytr_)
        mods["logistique"] = lg.predict_proba(Xl(Ate))[:, 1]
        gb = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=30, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1, random_state=0, n_jobs=4)
        gb.fit(Xg(Atr), ytr_); mods["lightgbm"] = gb.predict_proba(Xg(Ate))[:, 1]
        mods["historique_substance_seul"] = (hist - hist.min()) / (np.ptp(hist) + 1e-9)
        # modèles de survie : score = durée prévue (Weibull) ou risque négatif (Cox) -> P(durée > h) via AFT
        mods_surv = {}
        T_tr = np.where(tr.event & (tr.fin_k <= CUT), tr["T"], (CUT - tr.debut).dt.days.clip(lower=0)).astype(float)
        ev_tr = (tr.event & (tr.fin_k <= CUT)).values
        S = pd.DataFrame(StandardScaler().fit(Xl(tr)).transform(Xl(tr)), columns=lin, index=tr.index)
        keep = [c for c in lin if S[c].std() > 1e-6 and c != "panel_ok"]
        D = S[keep].assign(T=np.maximum(T_tr, 0.5), E=ev_tr.astype(int))
        sc = StandardScaler().fit(Xl(tr))
        Pte = pd.DataFrame(sc.transform(Xl(Ate)), columns=lin)[keep]
        aft = WeibullAFTFitter(penalizer=0.1).fit(D, "T", "E")
        pS = aft.predict_survival_function(Pte, times=[h]).T.iloc[:, 0].values
        mods["aft_weibull_P(>h)"] = pS
        r["_aft"] = pS
        res = {}
        for k, s in mods.items():
            d = {"auc": round(float(roc_auc_score(yte_, s)), 3), "pr_auc": round(float(average_precision_score(yte_, s)), 3)}
            d.update(ic(yte_, s, grp, ref=np.random.default_rng(1).random(len(yte_)) * 0 + 0.5 + 1e-9 * np.arange(len(yte_))))
            if k.startswith("logist") or k == "lightgbm":
                d["brier"] = round(brier_score_loss(yte_, s), 4)
            res[k] = d
        r.pop("_aft")
        # écarts vs logistique (modèle simple) pour LightGBM
        res["lightgbm"]["ecart_vs_logistique_ic95"] = ic(yte_, mods["lightgbm"], grp, ref=mods["logistique"])["ecart_ic95"]
        res["aft_weibull_P(>h)"]["ecart_vs_logistique_ic95"] = ic(yte_, mods["aft_weibull_P(>h)"], grp, ref=mods["logistique"])["ecart_ic95"]
        res["logistique"]["ecart_vs_historique_ic95"] = ic(yte_, mods["logistique"], grp, ref=mods["historique_substance_seul"])["ecart_ic95"]
        for k in res: res[k].pop("ecart_ic95", None) if k != "x" else None
        r["modeles"] = res
        out["resultats"][f"duree_sup_{h}j"] = r
        print(h, json.dumps(r, ensure_ascii=False))

    # ---- survie continue : concordance sur le test (durées observées complètes, censure à droite des épisodes ouverts)
    T_tr = np.where(tr.event & (tr.fin_k <= CUT), tr["T"], (CUT - tr.debut).dt.days.clip(lower=0)).astype(float)
    ev_tr = (tr.event & (tr.fin_k <= CUT)).values.astype(int)
    sc = StandardScaler().fit(Xl(tr))
    S = pd.DataFrame(sc.transform(Xl(tr)), columns=lin, index=tr.index)
    keep = [c for c in lin if S[c].std() > 1e-6 and c != "panel_ok"]
    D = S[keep].assign(T=np.maximum(T_tr, 0.5), E=ev_tr)
    Pte = pd.DataFrame(sc.transform(Xl(te)), columns=lin)[keep]
    Tte, Ete = te["T"].values, te.event.values.astype(int)
    cox = CoxPHFitter(penalizer=0.5).fit(D, "T", "E")
    aft = WeibullAFTFitter(penalizer=0.1).fit(D, "T", "E")
    s_cox = -cox.predict_partial_hazard(Pte).values
    s_aft = aft.predict_median(Pte).values
    s_hist = te.h_med_dur.fillna(tr.h_med_dur.median()).values
    rng0 = np.zeros(len(te))
    g = te.atc5.values
    cs = {}
    for k, s in {"cox": s_cox, "aft_weibull": s_aft, "historique_substance_seul": s_hist}.items():
        cs[k] = {"cindex": round(float(concordance_index(Tte, s, Ete)), 3), **ic_cindex(Tte, Ete, s, g)}
    cs["cox"]["ecart_vs_hasard_0.5"] = "reference c=0.5 (constante)"
    cs["aft_weibull"]["ecart_vs_cox_ic95"] = ic_cindex(Tte, Ete, s_aft, g, ref=s_cox)["ecart_ic95"]
    # LightGBM sur durée log (régression, info complète train tronquée -> épisodes terminés seulement, biais assumé)
    out["survie_test"] = {"n_test": int(len(te)), "part_censuree_test": round(float(1 - Ete.mean()), 3), **cs}
    print(json.dumps(out["survie_test"], ensure_ascii=False))
    # coefficients AFT les plus forts
    cf = aft.summary["coef"].xs("lambda_") if "lambda_" in aft.summary.index.get_level_values(0) else aft.summary["coef"]
    out["aft_top_coefs"] = {k: round(float(v), 3) for k, v in cf.drop("Intercept", errors="ignore").reindex(cf.abs().sort_values(ascending=False).index).head(8).items()}
    # taux de base par année de début (dérive temporelle)
    ee = e.copy(); ee["y90"] = cible(ee, 90); ee["y365"] = cible(ee, 365); ee["an"] = ee.debut.dt.year
    out["taux_base_par_annee"] = {int(a): {"n": int(len(g)), ">90j": round(float(g.y90.mean()), 2), ">365j": round(float(g.y365.mean()), 2)}
                                  for a, g in ee.groupby("an") if a >= 2016}
    json.dump(out, open("data/resultats/duree_penuries.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
