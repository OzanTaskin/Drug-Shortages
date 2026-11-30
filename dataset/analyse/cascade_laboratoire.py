"""Cascade au sein d'un laboratoire : un laboratoire qui déclare une pénurie en déclare-t-il d'autres dans les 3 mois ?

Usage (depuis dataset/) :
    python -m analyse.cascade_laboratoire     # écrit data/resultats/cascade_laboratoire.json

Niveau (a) laboratoire : ligne = (laboratoire, jour de déclaration). Cible = nombre de CIS « nouveaux » du laboratoire
déclarés dans (t, t+92 j] (nouveau = ni déclaré le jour t, ni déclaré dans les 180 jours précédents). Seuils >= 1 et >= 3.
Deux populations : « calme » (aucune déclaration du laboratoire depuis 180 j) et « tous jours ».
Niveau (b) médicament : ligne = (événement, CIS actif du même laboratoire non déclaré), cible = déclaré dans (t, t+92 j].
Comparaison : intra-laboratoire contre inter-laboratoire au grain de q2 (médicament, mois ; groupe générique >= 2).
Fenêtres de test glissantes (01/2023, 07/2023, 01/2024), entraînement arrêté 4 mois avant ; IC 95 % : laboratoires rééchantillonnés.
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom, poisson, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeles_q2_q3 import CLEAN, SORTIE, ic_auc, lgbm, logit

warnings.filterwarnings("ignore")
H = 92          # horizon en jours (3 mois)
CALME_J = 180   # jours de calme
DEBUT = pd.Timestamp("2021-11-01")        # 6 mois après le début des déclarations
FIN = pd.Timestamp("2024-12-31") - pd.Timedelta(days=H)  # cible observable en entier
TESTS = [(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01")), (pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01")),
         (pd.Timestamp("2024-01-01"), FIN + pd.Timedelta(days=1))]
CAUSES = ["cause_production", "cause_qualite", "cause_approvisionnement", "cause_demande", "cause_transfert", "cause_arret",
          "cause_reglementaire"]


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


# ----------------------------------------------------------------------------------------------------------------------
def charger():
    c = pd.read_parquet(CLEAN / "consommation_cip_mensuelle.parquet", columns=["cis", "atc5", "groupe_generique", "mois", "boites"])
    c = c.dropna(subset=["cis"])
    spec = pd.read_parquet(CLEAN / "bdpm_specialites.parquet")[["cis", "titulaires", "forme", "date_amm"]].drop_duplicates("cis")
    spec["labo"] = spec["titulaires"].fillna("").str.split(";").str[0].str.strip().str.lower()
    spec = spec[spec["labo"] != ""].set_index("cis")
    d = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    d = d[~d["doublon"]].copy()
    n0 = len(d)
    d = d[d["cis"].isin(spec.index)].copy()
    d["labo"] = spec["labo"].reindex(d["cis"]).to_numpy()
    d["cause_transfert"] = d["cause"].fillna("").str.contains("Transfert de site")
    d["rupt"] = (d["classification"] == "rupture").astype(float)
    d["j"] = (d["date_declaration"] - pd.Timestamp("2020-01-01")).dt.days
    d = d.sort_values(["labo", "j", "cis"]).reset_index(drop=True)
    info = {"declarations_non_doublon": int(n0), "declarations_avec_labo": int(len(d)), "nb_labos_declarants": int(d["labo"].nunique())}
    # ventes mensuelles par CIS, axe commun 06/2020 -> 12/2024 (indice k = (an-2020)*12 + mois - 6)
    mois = pd.date_range("2020-06-01", "2024-12-01", freq="MS")
    cis_u = spec.index.intersection(c["cis"].unique())
    V = (c[c["cis"].isin(cis_u)].groupby(["cis", "mois"])["boites"].sum().clip(lower=0).unstack().reindex(index=cis_u, columns=mois).fillna(0.0))
    meta = c.drop_duplicates("cis").set_index("cis")[["atc5", "groupe_generique"]].reindex(spec.index)
    atc = pd.concat([d.drop_duplicates("cis").set_index("cis")["atc5"], c.dropna(subset=["atc5"]).drop_duplicates("cis").set_index("cis")["atc5"]])
    atc = atc[~atc.index.duplicated()]
    spec["atc5"] = atc.reindex(spec.index)
    spec["groupe"] = meta["groupe_generique"]
    spec["forme_c"] = spec["forme"].fillna("").str.lower().str.split().str[0]
    return d, spec, V, mois, info


# ----------------------------------------------------------------------------------------------------------------------
def construire(d, spec, V):
    """Retourne (événements niveau a, lignes niveau b)."""
    cpos = pd.Series(np.arange(len(V)), index=V.index)
    Vn = V.to_numpy()
    cs = np.concatenate([np.zeros((len(Vn), 1)), np.cumsum(Vn, axis=1)], axis=1)
    ref = lambda k: (cs[:, k - 6] - cs[:, k - 12]) / 6.0  # mois k-12..k-7 (ventes retardées de 7 mois)  # noqa: E731
    labo_cis = spec.groupby("labo").groups
    amm = (pd.Timestamp("2024-12-31") - spec["date_amm"]).dt.days.clip(lower=0).fillna(3650) / 365.25
    # historique par CIS
    flags = ["cause_production", "cause_qualite", "cause_approvisionnement", "cause_transfert"]
    par_cis = {c: (g["j"].to_numpy(), g[flags].to_numpy().astype(float)) for c, g in d.groupby("cis")}
    ev, ligne_b = [], []
    jmin, jmax = (DEBUT - pd.Timestamp("2020-01-01")).days, (FIN - pd.Timestamp("2020-01-01")).days
    for lab, g in d.groupby("labo"):
        J, C = g["j"].to_numpy(), g["cis"].to_numpy()
        jours = np.unique(J)
        cand_all = [c for c in labo_cis[lab] if c in cpos.index]
        for t in jours:
            if t < jmin or t > jmax:
                continue
            kk = int((pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(t))).year - 2020) * 12 + (pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(t))).month - 6
            jour = J == t
            cd = set(C[jour])
            gj = g[jour]
            passe = (J >= t - CALME_J) & (J < t)
            P = set(C[passe])
            fut = (J > t) & (J <= t + H)
            nouv = (set(C[fut]) - cd) - P
            fut8 = (J >= t + 8) & (J <= t + H)
            nouv8 = (set(C[fut8]) - cd) - P
            tous = (J > t) & (J <= t + H)
            nb_fut_7j = len((set(C[(J > t) & (J <= t + 7)]) - cd) - P)
            an = J < t
            dernier = (t - J[an].max()) if an.any() else 1000
            n365 = len(set(C[(J >= t - 365) & (J < t)]))
            # ventes et taille du laboratoire
            rf = ref(kk)
            idx = np.array([cpos[c] for c in cand_all], dtype=int) if cand_all else np.array([], int)
            rv = rf[idx] if len(idx) else np.array([])
            actif = rv > 0
            n_act = int(actif.sum())
            ventes = float(rv.sum())
            cm = gj["cause"].value_counts()
            e = {"labo": lab, "t": int(t), "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(t)), "kk": kk,
                 "calme": int(len(P) == 0 and not (C[passe]).size), "y_n": len(nouv), "y_n8": len(nouv8), "y_7j": nb_fut_7j,
                 "lot": len(cd), "lot_meme_cause": int(cm.iloc[0]), "gravite": float(gj["rupt"].mean()), "nb_atc": gj["atc5"].nunique(),
                 "n_act": n_act, "ventes": ventes, "n365": n365, "n_decl180": int(passe.sum()),
                 "jours_depuis": min(dernier, 1000), "nb_evts_prec": int(len(np.unique(J[an]))),
                 "part_declares_12m": n365 / max(n_act, 1), "n_cis_prec_tot": len(set(C[an]))}
            for cc in CAUSES:
                e[cc] = float(gj[cc].mean()) if cc in gj else 0.0
            ev.append(e)
            # niveau b : candidats = CIS actifs du laboratoire, ni déclarés ce jour ni dans les 180 j précédents
            ok = actif & ~np.isin(np.array(cand_all, dtype=object), list(cd | P))
            if not ok.any():
                continue
            cands = np.array(cand_all, dtype=object)[ok]
            rvk = rv[ok]
            sp = spec.loc[cands]
            atcs = set(gj["atc5"].dropna())
            atc4 = {a[:5] for a in atcs}
            formes = set(spec.loc[list(cd), "forme_c"]) if all(c in spec.index for c in cd) else set()
            nprec = np.zeros(len(cands)); depuis = np.full(len(cands), 1000.0); rel_cause = np.zeros(len(cands))
            cshare = np.array([e[cc] for cc in flags])
            ycis = np.zeros(len(cands))
            futset = set(C[tous])
            for i, c in enumerate(cands):
                if c in par_cis:
                    Jc, Fc = par_cis[c]
                    m = Jc < t
                    if m.any():
                        nprec[i] = m.sum(); depuis[i] = min(t - Jc[m].max(), 1000)
                        rel_cause[i] = float((Fc[m].max(axis=0) * cshare).sum())
                ycis[i] = c in futset
            ligne_b.append(pd.DataFrame({
                "labo": lab, "t": int(t), "date": e["date"], "cis": cands, "y": ycis,
                "mm_atc": (sp["atc5"].isin(atcs)).astype(float).to_numpy(), "mm_atc4": sp["atc5"].fillna("").str[:5].isin(atc4).astype(float).to_numpy(),
                "mm_forme": sp["forme_c"].isin(formes).astype(float).to_numpy(),
                "mm_groupe_decl": 0.0,
                "log_ventes": np.log1p(rvk), "part_labo": rvk / max(ventes, 1e-9), "rang_pct": pd.Series(rvk).rank(pct=True).to_numpy(),
                "anciennete": amm.reindex(cands).to_numpy(), "nb_prec": np.log1p(nprec), "jours_depuis_cis": depuis,
                "rel_cause": rel_cause,
            }).assign(**{k: e[k] for k in ["lot", "gravite", "n_act", "n365", "part_declares_12m", "jours_depuis", "nb_evts_prec", "calme"] + CAUSES}))
    return pd.DataFrame(ev), pd.concat(ligne_b, ignore_index=True)


# ----------------------------------------------------------------------------------------------------------------------
def fenetres(dates):
    """Masques (entraînement, test) pour chaque fenêtre ; entraînement arrêté 4 mois avant le test."""
    out = []
    for a, b in TESTS:
        out.append(((dates <= a - pd.DateOffset(months=4)).to_numpy(), ((dates >= a) & (dates < b)).to_numpy()))
    return out


def scores(X, y, dates, F, fab, fen):
    s = np.full(len(X), np.nan)
    for tr, te in fen:
        if te.sum() == 0 or y[tr].min() == y[tr].max():
            continue
        s[te] = fab().fit(X.loc[tr, F], y[tr]).predict_proba(X.loc[te, F])[:, 1]
    return s


def taux_labo(lab, y, fen, k=2.0):
    s = np.full(len(lab), np.nan)
    for tr, te in fen:
        p0 = y[tr].mean()
        g = pd.DataFrame({"l": lab[tr], "y": y[tr]}).groupby("l")["y"].agg(["sum", "count"])
        v = (g["sum"] + k * p0) / (g["count"] + k)
        s[te] = pd.Series(lab[te]).map(v).fillna(p0).to_numpy()
    return s


def resume(y, s, groupes, ref=None, ref_nom=None):
    ok = ~np.isnan(s)
    yy, ss = y[ok], s[ok]
    gg = np.asarray(groupes)[ok]
    out = {"n_test": int(ok.sum()), "positifs": int(yy.sum()), "taux": r(yy.mean())}
    if yy.min() == yy.max():
        return out
    out["auc"] = r(roc_auc_score(yy, ss))
    ic = ic_auc(yy, ss, gg, ref[ok] if ref is not None else None)
    out["auc_ic95"] = [r(x) for x in ic["auc_ic95"]]
    if ref is not None:
        out["ecart_vs_" + ref_nom] = r(roc_auc_score(yy, ss) - roc_auc_score(yy, ref[ok]))
        out["ecart_ic95"] = [r(x) for x in ic["ecart_ic95"]]
    return out


def niveau_a(E, pop, nom):
    E = E.copy()
    E["lot_l"] = np.log1p(E["lot"]); E["lm_l"] = np.log1p(E["lot_meme_cause"]); E["n_act_l"] = np.log1p(E["n_act"])
    E["ventes_l"] = np.log1p(E["ventes"]); E["n365_l"] = np.log1p(E["n365"]); E["decl180_l"] = np.log1p(E["n_decl180"])
    E["evts_l"] = np.log1p(E["nb_evts_prec"]); E["depuis_l"] = np.log1p(E["jours_depuis"]); E["atc_l"] = np.log1p(E["nb_atc"])
    jeux = {
        "taille": ["n_act_l", "ventes_l"],
        "evenement (cause, gravité, lot)": CAUSES + ["gravite", "lot_l", "lm_l", "atc_l"],
        "historique": ["n365_l", "decl180_l", "evts_l", "depuis_l", "part_declares_12m"],
    }
    jeux["tout"] = sum(jeux.values(), [])
    E = E.reset_index(drop=True)
    fen = fenetres(E["date"])
    lab = E["labo"].to_numpy()
    R = {"n": int(len(E)), "n_labos": int(E["labo"].nunique()), "taux_ge1": r((E["y_n"] >= 1).mean()), "taux_ge3": r((E["y_n"] >= 3).mean()),
         "moyenne_nouveaux_cis": r(E["y_n"].mean()), "taux_ge1_apres_7j": r((E["y_n8"] >= 1).mean()),
         "part_des_nouveaux_cis_dans_les_7_premiers_jours": r(E["y_7j"].sum() / max(E["y_n"].sum(), 1)),
         "par_lot": {}, "par_cause": {}, "modeles": {}}
    for nm, m in {"lot=1 CIS": E["lot"] == 1, "lot 2-4": E["lot"].between(2, 4), "lot>=5": E["lot"] >= 5}.items():
        R["par_lot"][nm] = {"n": int(m.sum()), "taux_ge1": r((E.loc[m, "y_n"] >= 1).mean()), "taux_ge1_apres_7j": r((E.loc[m, "y_n8"] >= 1).mean()),
                            "taux_ge3": r((E.loc[m, "y_n"] >= 3).mean())}
    for cc in CAUSES:
        m = E[cc] > 0.5
        R["par_cause"][cc] = {"n": int(m.sum()), "taux_ge1": r((E.loc[m, "y_n"] >= 1).mean()), "taux_ge3": r((E.loc[m, "y_n"] >= 3).mean())}
    print(f"\n[a/{nom}] {len(E)} événements, {E['labo'].nunique()} labos, P(>=1)={R['taux_ge1']}, P(>=3)={R['taux_ge3']}, moy={R['moyenne_nouveaux_cis']}, "
          f"apres 7j P(>=1)={R['taux_ge1_apres_7j']}")
    print("   par lot :", R["par_lot"])
    te_all = np.zeros(len(E), bool)
    for _, te in fen:
        te_all |= te
    for seuil in (1, 3):
        y = (E["y_n"] >= seuil).to_numpy().astype(int)
        res = {}
        base = taux_labo(lab, y, fen)
        const = np.full(len(E), np.nan)
        for tr, te in fen:
            const[te] = y[tr].mean() if tr.sum() else np.nan
        t = ~np.isnan(base)
        res["taux de base par labo"] = resume(y, base, lab)
        for nm_j, F in jeux.items():
            res[f"logistique · {nm_j}"] = resume(y, scores(E, y, E["date"], F, logit(0.1), fen), lab, base, "taux_labo")
            res[f"LightGBM · {nm_j}"] = resume(y, scores(E, y, E["date"], F, lbm(), fen), lab, base, "taux_labo")
        # modèle de comptage (nb de nouveaux CIS) : une seule fois
        if seuil == 1:
            R["comptage"] = comptage(E, jeux["tout"], fen, lab)
        R["modeles"][f"cible >= {seuil}"] = res
        for k, v in res.items():
            print(f"   >= {seuil} {k:42} n={v['n_test']:5} pos={v['positifs']:4} AUC={v.get('auc')} {v.get('auc_ic95')} "
                  f"vs labo {v.get('ecart_ic95')}")
    return R


def lbm():
    return lgbm()


def comptage(E, F, fen, lab):
    y = E["y_n"].to_numpy().astype(float)
    mu_c, mu_p, mu_nb = np.full(len(E), np.nan), np.full(len(E), np.nan), np.full(len(E), np.nan)
    alphas = []
    for tr, te in fen:
        Xs = E[F].astype(float)
        mn, sd = Xs[tr].mean(), Xs[tr].std().replace(0, 1)
        Z = sm.add_constant(((Xs - mn) / sd).clip(-4, 4), has_constant="add")
        mu_c[te] = y[tr].mean()
        try:
            p = sm.GLM(y[tr], Z[tr], family=sm.families.Poisson()).fit_regularized(alpha=0.002, L1_wt=0.0, maxiter=300)
            m = np.exp(np.clip(Z[tr] @ p.params, -10, 6)); mu_p[te] = np.exp(np.clip(Z[te] @ p.params, -10, 6))
            a = max(float(((y[tr] - m) ** 2 - y[tr]).sum() / (m ** 2).sum()), 1e-3)
            alphas.append(a)
            pn = sm.GLM(y[tr], Z[tr], family=sm.families.NegativeBinomial(alpha=a)).fit_regularized(alpha=0.002, L1_wt=0.0, maxiter=300)
            mu_nb[te] = np.exp(np.clip(Z[te] @ pn.params, -10, 6))
        except Exception as ex:  # pragma: no cover
            print("   comptage : échec", ex)
    ok = ~np.isnan(mu_p)
    a = float(np.mean(alphas))
    yy = y[ok]
    ll = lambda lam, al=None: (poisson.logpmf(yy, lam[ok]).mean() if al is None else nbinom.logpmf(yy, 1 / al, 1 / (1 + al * lam[ok])).mean())  # noqa: E731
    out = {"alpha_nb": r(a), "n_test": int(ok.sum()), "logvraisemblance_moy": {"constante (Poisson)": r(ll(mu_c)), "Poisson": r(ll(mu_p)),
           "binomiale negative": r(ll(mu_nb, a)), "constante (BN)": r(ll(mu_c, a))},
           "spearman_poisson": r(spearmanr(yy, mu_p[ok])[0]), "spearman_bn": r(spearmanr(yy, mu_nb[ok])[0]),
           "auc_ge1_depuis_comptage": r(roc_auc_score(yy >= 1, mu_nb[ok])), "auc_ge3_depuis_comptage": r(roc_auc_score(yy >= 3, mu_nb[ok])) if (yy >= 3).any() else None}
    g = np.asarray(lab)[ok]
    out["auc_ge1_ic95"] = [r(x) for x in ic_auc((yy >= 1).astype(int), mu_nb[ok], g)["auc_ic95"]]
    if (yy >= 3).any():
        out["auc_ge3_ic95"] = [r(x) for x in ic_auc((yy >= 3).astype(int), mu_nb[ok], g)["auc_ic95"]]
    print("   comptage :", out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
def niveau_b(B, nom):
    B = B.reset_index(drop=True).copy()
    B["n_act_l"] = np.log1p(B["n_act"]); B["lot_l"] = np.log1p(B["lot"]); B["n365_l"] = np.log1p(B["n365"]); B["depuis_l"] = np.log1p(B["jours_depuis"])
    B["evts_l"] = np.log1p(B["nb_evts_prec"]); B["jc_l"] = np.log1p(B["jours_depuis_cis"])
    jeux = {"candidat seul": ["log_ventes", "part_labo", "rang_pct", "anciennete", "nb_prec", "jc_l"],
            "+ relation à l'événement": ["mm_atc", "mm_atc4", "mm_forme", "rel_cause"],
            "+ labo et événement": CAUSES + ["gravite", "lot_l", "n_act_l", "n365_l", "part_declares_12m", "depuis_l", "evts_l"]}
    ens = {"candidat seul": jeux["candidat seul"], "candidat + relation": jeux["candidat seul"] + jeux["+ relation à l'événement"],
           "tout": sum(jeux.values(), []), "relation seule": jeux["+ relation à l'événement"]}
    y = B["y"].to_numpy().astype(int)
    fen = fenetres(B["date"])
    lab = B["labo"].to_numpy()
    ev = (B["labo"] + "|" + B["t"].astype(str)).to_numpy()
    R = {"n": int(len(B)), "n_evenements": int(pd.Series(ev).nunique()), "taux": r(y.mean()),
         "taux_si_meme_atc": r(y[B["mm_atc"] == 1].mean()), "taux_sinon": r(y[B["mm_atc"] == 0].mean()),
         "taux_si_meme_atc4": r(y[B["mm_atc4"] == 1].mean()), "taux_si_meme_forme": r(y[B["mm_forme"] == 1].mean()),
         "taux_si_meme_cause_historique": r(y[B["rel_cause"] > 0].mean()), "part_meme_atc": r((B["mm_atc"] == 1).mean()), "modeles": {}}
    print(f"\n[b/{nom}] {len(B)} lignes, {R['n_evenements']} événements, taux {R['taux']} ; même substance {R['taux_si_meme_atc']} vs autre {R['taux_sinon']} ;"
          f" même sous-groupe {R['taux_si_meme_atc4']} ; même forme {R['taux_si_meme_forme']}")
    base = taux_labo(lab, y, fen, k=20.0)
    R["modeles"]["taux de base par labo"] = resume(y, base, lab)
    sc = {}
    for nm, F in ens.items():
        sc[("logistique", nm)] = scores(B, y, B["date"], F, logit(0.1), fen)
        sc[("LightGBM", nm)] = scores(B, y, B["date"], F, lbm(), fen)
    ref = sc[("LightGBM", "candidat seul")]
    for (m, nm), s in sc.items():
        v = resume(y, s, lab, ref, "candidat_seul_LGBM")
        # AUC intra-événement (quels CIS), moyenne sur les événements ayant les deux classes
        ok = ~np.isnan(s)
        df = pd.DataFrame({"e": ev[ok], "y": y[ok], "s": s[ok]})
        aucs = []
        for _, g in df.groupby("e"):
            if 0 < g["y"].sum() < len(g):
                aucs.append(roc_auc_score(g["y"], g["s"]))
        v["auc_intra_evenement_moy"] = r(np.mean(aucs)); v["n_evenements_intra"] = len(aucs)
        R["modeles"][f"{m} · {nm}"] = v
        print(f"   {m:11} {nm:22} n={v['n_test']} pos={v['positifs']} AUC={v.get('auc')} {v.get('auc_ic95')} intra-evt={v['auc_intra_evenement_moy']} "
              f"(n={len(aucs)}) vs candidat seul {v.get('ecart_ic95')}")
    # importance gain LGBM (entraînement < 2023-01)
    tr = (B["date"] < "2022-09-01").to_numpy()
    F = ens["tout"]
    mdl = lbm()().fit(B.loc[tr, F], y[tr])
    imp = pd.Series(mdl.booster_.feature_importance("gain"), index=F).sort_values(ascending=False)
    R["importance_gain_top10"] = {k: r(v / imp.sum()) for k, v in imp.head(10).items()}
    print("   importance :", R["importance_gain_top10"])
    return R


# ----------------------------------------------------------------------------------------------------------------------
def intra_inter(d, spec, V, mois):
    """Au grain q2 (médicament B, mois k), calme 6 mois : exposition intra-laboratoire (autres CIS du même labo, tous groupes) contre
    inter-laboratoires (autres labos du même groupe générique). Même cible que q2 : B déclaré de k+1 à k+3."""
    T = len(mois)
    cis_all = V.index
    pos = pd.Series(np.arange(len(cis_all)), index=cis_all)
    lab = pd.factorize(spec["labo"].reindex(cis_all))[0]
    grp = spec["groupe"].reindex(cis_all)
    gsize = grp.map(grp.value_counts())
    elig = (grp.notna() & (gsize >= 2)).to_numpy()
    gid = pd.factorize(grp)[0]
    dd = d[d["cis"].isin(cis_all)].copy()
    dd["k"] = (dd["date_declaration"].dt.year - 2020) * 12 + dd["date_declaration"].dt.month - 6
    ok = (dd["k"] >= 0) & (dd["k"] < T)
    D = np.zeros((len(cis_all), T)); D[pos[dd.loc[ok, "cis"]].to_numpy(), dd.loc[ok, "k"].to_numpy()] = 1
    cum = lambda M: np.concatenate([np.zeros((len(M), 1)), np.cumsum(M, axis=1)], axis=1)  # noqa: E731
    cD, cV = cum(D), cum(V.to_numpy())
    som = lambda C, a, b: C[:, b + 1] - C[:, a]  # noqa: E731
    lig = []
    labs = np.unique(lab)
    for k in range(17, T - 3):
        calm = som(cD, k - 5, k) == 0
        y = som(cD, k + 1, k + 3) > 0
        refv = som(cV, k - 12, k - 7) / 6.0
        row = {}
        for nom, (a, b) in {"": (k - 2, k), "_gap": (k - 3, k - 1)}.items():
            e = (som(cD, a, b) > 0).astype(float)
            df = pd.DataFrame({"e": e, "g": gid, "l": lab})
            ln = df.groupby("l")["e"].transform("sum").to_numpy() - e            # autres CIS du labo déclarés (tous groupes)
            gn = df.groupby("g")["e"].transform("sum").to_numpy() - e            # autres CIS du groupe
            gln = df.groupby(["g", "l"])["e"].transform("sum").to_numpy() - e   # autres CIS du même groupe ET du même labo
            row["intra" + nom] = ln
            row["inter" + nom] = np.maximum(gn - gln, 0)
        wg = pd.Series(refv).groupby(gid).transform("sum").to_numpy()
        nlab = pd.Series((refv > 0).astype(float)).groupby(lab).transform("sum").to_numpy()
        o = pd.DataFrame({"cis": cis_all, "k": k, "y": y.astype(int), "lab": lab, "g": gid, "log_ventes": np.log1p(refv),
                          "part_groupe": refv / np.maximum(wg, 1e-9), "taille_groupe": np.log1p(gsize.fillna(0).to_numpy()),
                          "hist24": som(cD, max(k - 23, 0), k), "labo_taille": np.log1p(nlab), **row})[calm & elig & (refv > 0)]
        lig.append(o)
    X = pd.concat(lig, ignore_index=True)
    X["date"] = pd.Timestamp("2020-06-01") + pd.to_timedelta(0, "D")
    X["date"] = [mois[k] for k in X["k"]]
    # labo_taux : taux de base du labo calculé causalement
    fen = fenetres(X["date"])
    y = X["y"].to_numpy()
    base_f = ["log_ventes", "part_groupe", "taille_groupe", "hist24", "labo_taille"]
    R = {"n": int(len(X)), "taux": r(y.mean()), "taux_intra_expose": r(y[X["intra"] > 0].mean()), "taux_intra_non": r(y[X["intra"] == 0].mean()),
         "part_intra_expose": r((X["intra"] > 0).mean()),
         "taux_inter_expose": r(y[X["inter"] > 0].mean()), "taux_inter_non": r(y[X["inter"] == 0].mean()), "part_inter_expose": r((X["inter"] > 0).mean()),
         "modeles": {}}
    print(f"\n[intra/inter au grain q2] {len(X)} lignes, taux {R['taux']} ; intra exposé {R['taux_intra_expose']} (part {R['part_intra_expose']}) contre {R['taux_intra_non']} ; "
          f"inter exposé {R['taux_inter_expose']} (part {R['part_inter_expose']}) contre {R['taux_inter_non']}")
    for suf in ("", "_gap"):
        ens = {"base (sans exposition)": base_f, "+ intra labo": base_f + ["intra" + suf], "+ inter labos": base_f + ["inter" + suf],
               "+ intra + inter": base_f + ["intra" + suf, "inter" + suf]}
        sc = {}
        for nm, F in ens.items():
            sc[("logistique", nm)] = scores(X, y, X["date"], F, logit(0.1), fen)
            sc[("LightGBM", nm)] = scores(X, y, X["date"], F, lbm(), fen)
        for m in ("logistique", "LightGBM"):
            ref = sc[(m, "base (sans exposition)")]
            for nm in ens:
                v = resume(y, sc[(m, nm)], X["lab"].to_numpy(), ref, "base")
                R["modeles"][f"{m} · {nm}{' (écart 1 mois)' if suf else ''}"] = v
                print(f"   {m:11} {nm:24}{' gap' if suf else '    '} AUC={v.get('auc')} {v.get('auc_ic95')}  gain vs base {v.get('ecart_vs_base')} {v.get('ecart_ic95')}")
    return R


# ----------------------------------------------------------------------------------------------------------------------
def main():
    d, spec, V, mois, info = charger()
    print(info)
    import time, pathlib
    cache = pathlib.Path("/private/tmp/claude-501/-Users-taskin--claude-spares-spare-7fWy6V/3420a3a9-15a0-46b8-a6a8-b4a47f7077a3/scratchpad")
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if (cache / "E.parquet").exists():
        E, B = pd.read_parquet(cache / "E.parquet"), pd.read_parquet(cache / "B.parquet")
    else:
        E, B = construire(d, spec, V)
        E.to_parquet(cache / "E.parquet"); B.to_parquet(cache / "B.parquet")
    print(f"construction {time.time() - t0:.0f}s", flush=True)
    print(f"événements {len(E)}, lignes b {len(B)}")
    R = {"info": info, "definitions": {
        "horizon": f"{H} jours", "calme": f"aucune déclaration du labo dans les {CALME_J} jours précédents",
        "nouveau_cis": "CIS du labo déclaré dans (t, t+92 j], ni déclaré le jour t ni dans les 180 j précédents",
        "tests": [str(a.date()) for a, _ in TESTS], "entrainement": "événements <= début du test - 4 mois (cible entièrement observée)",
        "ventes": "retardées de 7 mois (moyenne des mois k-12..k-7)"}}
    R["a_calme"] = niveau_a(E[E["calme"] == 1], "calme", "calme")
    R["a_tous_jours"] = niveau_a(E, "tous", "tous jours")
    R["b_tous_jours"] = niveau_b(B, "tous jours")
    R["b_calme"] = niveau_b(B[B["calme"] == 1], "calme")
    R["intra_vs_inter"] = intra_inter(d, spec, V, mois)
    ref = json.loads((SORTIE / "modeles_q2_q3.json").read_text()).get("q2", {})
    R["reference_q2_existant"] = {"taux_expose": ref.get("taux_expose"), "taux_non_expose": ref.get("taux_non_expose"),
                                  "ensembles": {k: {kk: vv for kk, vv in v.items() if kk in ("auc", "ecart_ic95")} for k, v in ref.get("ensembles", {}).items()
                                                if "LightGBM" in k}}
    (SORTIE / "cascade_laboratoire.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("\nÉcrit : data/resultats/cascade_laboratoire.json")


if __name__ == "__main__":
    main()
