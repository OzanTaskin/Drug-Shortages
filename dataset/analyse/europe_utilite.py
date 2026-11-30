"""Les registres étrangers servent-ils la question principale ? Et quelle question propre leur poser ?

Usage : python -m analyse.europe_utilite            (depuis dataset/, avec ../.venv)

Partie 1 : variables « étrangères » plus riches que le simple 0/1 sur 3 mois, ajoutées à la base de la question 1
(`ensemble + marché et prix` de analyse/modeles.py), évaluées en validation glissante, mêmes cibles, mêmes fenêtres.
  - chronique : volume et étendue (nombre de pays) des déclarations étrangères sur 24 mois, cumul, arrêts définitifs
  - classe    : déclarations étrangères sur les AUTRES substances de la même classe ATC4 (3 mois)
  - delais    : fenêtres 3/6/12 mois par pays (laisse le modèle choisir le pays « en avance »)
  - causes    : part de causes « production / qualité » et durée des épisodes terminés vus à l'étranger
Règle temporelle : un épisode compte à partir du mois de sa `publication` (même règle que le panel).
Registres complets utilisés : SE, CZ, SK (couvrent toute la période). IT et NO sont partiels : testés à part.

Partie 2 : une question qui n'utilise QUE les autres pays (propagation entre pays).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import modeles as M
from .decoupage import decoupage_glissant

warnings.filterwarnings("ignore")
RACINE = M.RACINE
MOIS = pd.period_range("2018-01", "2025-12", freq="M")
COMPLETS = ["SE", "CZ", "SK"]


def evenements():
    e = pd.read_parquet(RACINE / "data/clean/shortage_events.parquet")
    e = e[(~e.doublon) & e.atc5.notna() & e.publication.notna() & (e.anomalie_date == "aucune") & (~e.censure_gauche)].copy()
    e["m"] = e.publication.dt.to_period("M")
    e["fin_m"] = e.fin_connue_le.dt.to_period("M")
    return e[e.pays != "FR"]


def matrice(e, pays):
    """substance × mois : nombre de nouvelles déclarations publiées ce mois."""
    x = e[(e.pays.isin(pays)) & (e.type_episode == "penurie")]
    return pd.crosstab(x.atc5, x.m).reindex(columns=MOIS, fill_value=0)


def fenetre(mat, k):
    """somme glissante sur les k mois finissant en t (inclus)."""
    return mat.T.rolling(k, min_periods=1).sum().T


def construire(t):
    e = evenements()
    subs = pd.Index(sorted(t.atc5.unique()))
    cols = {}
    tot = matrice(e, COMPLETS).reindex(subs, fill_value=0)
    cols["ex_n24"] = np.log1p(fenetre(tot, 24))
    cols["ex_cumul"] = np.log1p(tot.cumsum(axis=1))
    pays24 = sum((fenetre(matrice(e, [c]).reindex(subs, fill_value=0), 24) > 0).astype(int) for c in COMPLETS)
    cols["ex_pays24"] = pays24
    arret = e[(e.pays.isin(COMPLETS)) & (e.type_episode == "arret_definitif")]
    arret = pd.crosstab(arret.atc5, arret.m).reindex(index=subs, columns=MOIS, fill_value=0)
    cols["ex_arret24"] = np.log1p(fenetre(arret, 24))
    # délais par pays (fenêtres 3, 6, 12)
    for c in COMPLETS:
        mc = matrice(e, [c]).reindex(subs, fill_value=0)
        for k in (1, 3, 6, 12):
            cols[f"ex_{c.lower()}_{k}"] = np.log1p(fenetre(mc, k))
    # classe ATC4 : déclarations sur les autres substances de la classe (3 mois)
    atc4 = pd.Series(subs.str[:5], index=subs)
    recent = (fenetre(tot, 3) > 0).astype(int)
    classe = recent.groupby(atc4).transform("sum") - recent
    taille = atc4.map(atc4.value_counts()) - 1
    cols["ex_classe_3m"] = np.log1p(classe)
    cols["ex_classe_part"] = classe.div(taille.replace(0, np.nan), axis=0).fillna(0)
    # causes et durées : par mois, sur les épisodes publiés jusque-là (durée : fin connue à la fin de t)
    x = e[e.pays.isin(COMPLETS + ["IT", "NO", "DE"]) & (e.type_episode == "penurie")]
    prod = pd.DataFrame(0.0, index=subs, columns=MOIS)
    connu = pd.DataFrame(0.0, index=subs, columns=MOIS)
    k = x[x.cause_connue & x.atc5.isin(subs)]
    for nom, df in [("prod", k[k.cause == "Production / qualité"]), ("connu", k)]:
        c = pd.crosstab(df.atc5, df.m).reindex(index=subs, columns=MOIS, fill_value=0).cumsum(axis=1)
        (prod if nom == "prod" else connu).update(c)
    cols["ex_part_prod"] = (prod / connu.replace(0, np.nan)).fillna(0)
    cols["ex_cause_connue"] = np.log1p(connu)
    fin = x[x.fin_m.notna() & x.duree_j.notna() & (x.duree_j >= 0) & (x.duree_j < 3000) & x.atc5.isin(subs)]
    ld = np.log1p(fin.duree_j.astype(float))
    d = pd.DataFrame({"atc5": fin.atc5, "m": fin.fin_m.where(fin.fin_m > fin.m, fin.m), "ld": ld})
    somme = d.pivot_table(index="atc5", columns="m", values="ld", aggfunc="sum").reindex(index=subs, columns=MOIS).fillna(0).cumsum(axis=1)
    nb = d.pivot_table(index="atc5", columns="m", values="ld", aggfunc="count").reindex(index=subs, columns=MOIS).fillna(0).cumsum(axis=1)
    cols["ex_duree"] = (somme / nb.replace(0, np.nan)).fillna(np.log1p(60.0))
    cols["ex_duree_connue"] = np.log1p(nb)
    # mise à plat sur (atc5, mois)
    long = []
    for nom, mat in cols.items():
        mat = mat.copy()
        mat.columns = mat.columns.to_timestamp()
        s = mat.stack()
        s.name = nom
        long.append(s)
    f = pd.concat(long, axis=1).reset_index()
    f.columns = ["atc5", "mois"] + list(cols)
    return t.merge(f, on=["atc5", "mois"], how="left"), list(cols)


FAMILLES_NOUVELLES = {
    "chronique": ["ex_n24", "ex_cumul", "ex_pays24", "ex_arret24"],
    "classe": ["ex_classe_3m", "ex_classe_part"],
    "delais": [f"ex_{c.lower()}_{k}" for c in COMPLETS for k in (3, 6, 12)],
    "causes": ["ex_part_prod", "ex_cause_connue", "ex_duree", "ex_duree_connue"],
}


def evaluer(t, nom, variables, modeles):
    sortie = {}
    for mn, fab in modeles.items():
        score, par = M.glissant(t, fab, variables)
        ok = ~np.isnan(score)
        d = t[ok]
        met = M.metriques(d, score[ok])
        sortie[mn] = (score, par, met)
        aucs = [p["auc"] for p in par]
        print(f"  {nom:34} {mn:22} AUC poolée {met['auc']:.3f} | médiane fenêtres {np.median(aucs):.3f} "
              f"| PR-AUC {met['pr_auc']:.3f} (base {met['taux_base']:.3f}) | top20 {met['precision_top20']:.3f} "
              f"| top50 {met['precision_top50']:.3f}", flush=True)
    return sortie


def partie1():
    t = M.preparer()
    t, _ = construire(t)
    base = M.colonnes(["historique", "demande", "marche", "prix"])
    europe_actuelle = M.colonnes(["europe"])
    modeles = M.MODELES
    jeux = {
        "base (historique+demande+marché+prix)": base,
        "base + Europe actuelle (0/1 3 mois)": base + europe_actuelle,
        "base + chronique": base + FAMILLES_NOUVELLES["chronique"],
        "base + classe ATC4": base + FAMILLES_NOUVELLES["classe"],
        "base + délais par pays": base + FAMILLES_NOUVELLES["delais"],
        "base + causes/durées": base + FAMILLES_NOUVELLES["causes"],
        "base + toutes les nouvelles": base + [c for v in FAMILLES_NOUVELLES.values() for c in v],
    }
    print(f"lignes calmes : {len(t)}, positives : {int(t[M.CIBLE].sum())}")
    res = {}
    for nom, v in jeux.items():
        res[nom] = evaluer(t, nom, v, modeles)
    # écarts avec la base, IC par rééchantillonnage des substances
    print("\nÉcart d'AUC poolée avec la base (IC 95 %, substances rééchantillonnées)")
    ref_nom = "base (historique+demande+marché+prix)"
    for mn in modeles:
        ref = res[ref_nom][mn][0]
        for nom in list(jeux)[1:]:
            sc = res[nom][mn][0]
            ok = ~np.isnan(sc)
            ic = M.intervalle(t[ok], sc[ok], reference=ref[ok], n=300)
            e = res[nom][mn][2]["auc"] - res[ref_nom][mn][2]["auc"]
            print(f"  {mn:22} {nom:34} {e:+.4f}  IC [{ic['ecart_ic95'][0]:+.4f}, {ic['ecart_ic95'][1]:+.4f}]")
    # importance : signal étranger seul contre historique seul
    print("\nSignal étranger SEUL (sans aucune donnée française de marché)")
    seul = {"historique seul": M.colonnes(["historique"]),
            "étranger seul (chronique+classe+délais+causes)": [c for v in FAMILLES_NOUVELLES.values() for c in v],
            "étranger actuel seul (0/1)": europe_actuelle}
    for nom, v in seul.items():
        evaluer(t, nom, v, modeles)
    return t


def partie2():
    """Question propre aux autres pays : quand une substance calme entre en pénurie dans un pays, un AUTRE pays
    la déclare-t-il dans les 3 mois ? (SE, CZ, SK : registres complets, publication connue.)"""
    e = evenements()
    x = e[e.pays.isin(COMPLETS) & (e.type_episode == "penurie")].sort_values("publication")
    x = x[(x.m >= pd.Period("2019-06", "M")) & (x.m <= pd.Period("2025-06", "M"))]
    # premier pays à déclarer la substance après 12 mois sans déclaration dans les 3 registres
    lignes = []
    for atc5, g in x.groupby("atc5"):
        g = g.sort_values("publication")
        dernier = pd.Timestamp('1900-01-01')
        for _, r in g.iterrows():
            calme = (r.publication - dernier).days > 365
            dernier = max(dernier, r.publication)
            if not calme:
                continue
            suite = g[(g.publication > r.publication) & (g.publication <= r.publication + pd.Timedelta(days=92)) & (g.pays != r.pays)]
            lignes.append({"atc5": atc5, "atc4": atc5[:5], "atc1": atc5[0], "pays": r.pays, "m": r.m,
                           "annee": r.m.year, "cause": r.cause if r.cause_connue else "Non renseignée",
                           "mois_num": r.m.month, "autre_pays": int(len(suite) > 0)})
    d = pd.DataFrame(lignes)
    print(f"\nPARTIE 2 : {len(d)} entrées en pénurie (substance calme 12 mois dans SE/CZ/SK), "
          f"taux de propagation à un autre pays en 3 mois : {d.autre_pays.mean():.3f}")
    print("par pays d'origine :", d.groupby("pays").autre_pays.agg(["size", "mean"]).round(3).to_dict("index"))
    print("par classe ATC1 :", d.groupby("atc1").autre_pays.agg(["size", "mean"]).query("size>=60").round(2)["mean"].to_dict())
    print("par cause :", d.groupby("cause").autre_pays.agg(["size", "mean"]).query("size>=60").round(3).to_dict("index"))
    # historique de la substance dans les registres avant l'entrée, activité de la classe, taille de la classe
    hist = x.groupby("atc5").publication.apply(lambda s: np.sort(s.values))
    d["nb_avant"] = [np.searchsorted(hist[a], np.datetime64(m.to_timestamp()), side="left") for a, m in zip(d.atc5, d.m)]
    d["log_avant"] = np.log1p(d.nb_avant)
    d["nb_classe"] = d.atc4.map(x.groupby("atc4" if "atc4" in x else x.atc5.str[:5]).atc5.nunique()).fillna(1)
    X = pd.get_dummies(d[["pays", "atc1", "cause"]], dtype=float)
    X["log_avant"], X["log_classe"], X["mois_sin"], X["mois_cos"] = d.log_avant, np.log1p(d.nb_classe), np.sin(2*np.pi*d.mois_num/12), np.cos(2*np.pi*d.mois_num/12)
    tr, te = (d.annee <= 2022).to_numpy(), (d.annee >= 2023).to_numpy()
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = d.autre_pays.to_numpy()
    print(f"découpage temporel : entraînement {tr.sum()} (≤2022), test {te.sum()} (≥2023), taux test {y[te].mean():.3f}")
    for nom, m in [("logistique", make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))),
                   ("boosting", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=40, max_iter=200, random_state=0))]:
        sc = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        print(f"  {nom:12} AUC {roc_auc_score(y[te], sc):.3f}  PR-AUC {average_precision_score(y[te], sc):.3f}")
    base = d.groupby("pays").autre_pays.mean()
    print("  référence « pays d'origine seul » AUC", round(roc_auc_score(y[te], d.pays[te].map(d[tr].groupby("pays").autre_pays.mean())), 3))
    return d


def partie4():
    """Propagation vers la France : parmi les substances calmes qui ont une alerte étrangère récente (déclaration
    dans SE/CZ/SK sur les 3 derniers mois), lesquelles toucheront la France ? Cible = celle de la question 1."""
    t = M.preparer()
    t, _ = construire(t)
    n3 = sum(np.expm1(t[f"ex_{c}_3"]) for c in ("se", "cz", "sk"))
    t["ex_pays3"] = sum((np.expm1(t[f"ex_{c}_3"]) > 0.5).astype(int) for c in ("se", "cz", "sk"))
    t["ex_n3"] = np.log1p(n3)
    t["ex_acc"] = sum(np.expm1(t[f"ex_{c}_1"]) for c in ("se", "cz", "sk")) / (n3 + 1e-9)
    t["ex_acc"] = t["ex_acc"].where(n3 > 0, 0)
    t["ex_sk3"] = (np.expm1(t["ex_sk_3"]) > 0.5).astype(int)
    t["ex_cz3"] = (np.expm1(t["ex_cz_3"]) > 0.5).astype(int)
    t["ex_se3"] = (np.expm1(t["ex_se_3"]) > 0.5).astype(int)
    alerte = (t.ex_pays3 >= 1).to_numpy()
    print(f"\nPARTIE 4 : alerte étrangère 3 mois : {alerte.sum()} lignes, taux France {t.loc[alerte, M.CIBLE].mean():.3f} "
          f"(hors alerte {t.loc[~alerte, M.CIBLE].mean():.3f})")
    print("  taux France selon le nombre de pays en alerte :", t.groupby("ex_pays3")[M.CIBLE].agg(["size", "mean"]).round(3).to_dict("index"))
    print("  selon le pays déclencheur (seul) :", {c: (int(((t[f'ex_{c}3'] == 1) & (t.ex_pays3 == 1)).sum()),
          round(float(t.loc[(t[f'ex_{c}3'] == 1) & (t.ex_pays3 == 1), M.CIBLE].mean()), 3)) for c in ("se", "cz", "sk")})
    base = M.colonnes(["historique", "demande", "marche", "prix"])
    prop = ["ex_pays3", "ex_n3", "ex_acc", "ex_sk3", "ex_cz3", "ex_se3"]
    jeux = {"base": base,
            "base + propagation (pays, volume, accélération, déclencheur)": base + prop,
            "base + propagation + chronique + causes": base + prop + FAMILLES_NOUVELLES["chronique"] + FAMILLES_NOUVELLES["causes"],
            "règle simple : nombre de pays en alerte": None}
    for mn, fab in M.MODELES.items():
        for nom, v in jeux.items():
            if v is None:
                sc = t["ex_pays3"].astype(float).to_numpy()
                par = []
                for f in decoupage_glissant(t):
                    b = f["test"].to_numpy() & alerte
                    if t.loc[b, M.CIBLE].nunique() > 1:
                        par.append(roc_auc_score(t.loc[b, M.CIBLE], sc[b]))
                ok = alerte
                print(f"  {mn:22} {nom:60} AUC alerte {roc_auc_score(t.loc[ok, M.CIBLE], sc[ok]):.3f} | médiane fenêtres {np.median(par):.3f}")
                continue
            score, _ = M.glissant(t, fab, v)
            ok = alerte & ~np.isnan(score)
            par = []
            for f in decoupage_glissant(t):
                b = f["test"].to_numpy() & ok
                if t.loc[b, M.CIBLE].nunique() > 1:
                    par.append(roc_auc_score(t.loc[b, M.CIBLE], score[b]))
            d = t[ok]
            m = M.metriques(d, score[ok])
            ic = M.intervalle(d, score[ok], n=200)["auc_ic95"]
            print(f"  {mn:22} {nom:60} AUC alerte {m['auc']:.3f} [{ic[0]:.3f},{ic[1]:.3f}] | médiane fenêtres {np.median(par):.3f} "
                  f"| PR-AUC {m['pr_auc']:.3f} (base {m['taux_base']:.3f}) | top20 {m['precision_top20']:.3f}", flush=True)


def _ajouter_pays(t, codes, ks=(1, 3, 6, 12, 24)):
    e = evenements()
    subs = pd.Index(sorted(t.atc5.unique()))
    longs = []
    for c in codes:
        mc = matrice(e, [c]).reindex(subs, fill_value=0)
        for k in ks:
            m = np.log1p(fenetre(mc, k))
            m.columns = m.columns.to_timestamp()
            z = m.stack()
            z.name = f"ex_{c.lower()}_{k}"
            longs.append(z)
    f = pd.concat(longs, axis=1).reset_index()
    f.columns = ["atc5", "mois"] + [z.name for z in longs]
    return t.merge(f, on=["atc5", "mois"], how="left"), [z.name for z in longs]


def _glissant(t, fab, variables, premier_test):
    score = np.full(len(t), np.nan)
    par = []
    for f in decoupage_glissant(t, premier_test=premier_test):
        a, b = f["entrainement"].to_numpy(), f["test"].to_numpy()
        if b.sum() == 0 or t.loc[b, M.CIBLE].nunique() < 2:
            continue
        score[b] = fab().fit(t.loc[a, variables], t.loc[a, M.CIBLE]).predict_proba(t.loc[b, variables])[:, 1]
        par.append(roc_auc_score(t.loc[b, M.CIBLE], score[b]))
    return score, par


def partie5():
    """Italie et Norvège : registres partiels. On compare sur les MÊMES lignes la base, la base + SE/CZ/SK, et la base
    + SE/CZ/SK + le pays partiel. Norvège : lignes jusqu'à 06/2024 (fin du registre). Italie : lignes depuis 12/2021
    (début de la couverture), fenêtres de test depuis 2023."""
    t = M.preparer()
    t, _ = construire(t)
    t, no = _ajouter_pays(t, ["NO"])
    t, it = _ajouter_pays(t, ["IT"])
    base = M.colonnes(["historique", "demande", "marche", "prix"])
    sec = FAMILLES_NOUVELLES["delais"] + FAMILLES_NOUVELLES["chronique"]
    cas = {"NORVÈGE (lignes ≤ 06/2024, test depuis 2022)": (t[t.mois <= "2024-06-01"].reset_index(drop=True), no, "2022-01"),
           "ITALIE (lignes ≥ 12/2021, test depuis 2023)": (t[t.mois >= "2021-12-01"].reset_index(drop=True), it, "2023-01")}
    for titre, (d, extra, debut) in cas.items():
        print(f"\n{titre} : {len(d)} lignes, {int(d[M.CIBLE].sum())} positives")
        jeux = {"base": base, "base + SE/CZ/SK": base + sec, "base + SE/CZ/SK + pays partiel": base + sec + extra,
                "base + pays partiel seul": base + extra}
        res = {}
        for mn, fab in M.MODELES.items():
            for nom, v in jeux.items():
                sc, par = _glissant(d, fab, v, debut)
                ok = ~np.isnan(sc)
                res[(mn, nom)] = sc
                m = M.metriques(d[ok], sc[ok])
                print(f"  {mn:22} {nom:34} AUC {m['auc']:.3f} | médiane fenêtres {np.median(par):.3f} | PR-AUC {m['pr_auc']:.3f} "
                      f"(base {m['taux_base']:.3f}) | top20 {m['precision_top20']:.3f}", flush=True)
            ref = res[(mn, "base")]
            for nom in list(jeux)[1:]:
                sc = res[(mn, nom)]
                ok = ~np.isnan(sc) & ~np.isnan(ref)
                ic = M.intervalle(d[ok], sc[ok], reference=ref[ok], n=300)["ecart_ic95"]
                ecart = roc_auc_score(d.loc[ok, M.CIBLE], sc[ok]) - roc_auc_score(d.loc[ok, M.CIBLE], ref[ok])
                print(f"    écart AUC {mn:22} {nom:34} {ecart:+.4f}  IC [{ic[0]:+.4f}, {ic[1]:+.4f}]")


def partie6():
    """Pourquoi un signal fort n'améliore pas le classement : l'alerte étrangère est déjà « vue » par la base."""
    t = M.preparer()
    t, _ = construire(t)
    t["alerte"] = ((np.expm1(t.ex_se_3) + np.expm1(t.ex_cz_3) + np.expm1(t.ex_sk_3)) > 0.5).astype(int)
    base = M.colonnes(["historique", "demande", "marche", "prix"])
    sc, _ = M.glissant(t, M.logistique, base)
    t["score"] = sc
    d = t[~np.isnan(sc)].copy()
    y = M.CIBLE
    print(f"\nPARTIE 6 : {len(d)} lignes de test (fenêtres glissantes)")
    print(f"  AUC de l'alerte seule : {roc_auc_score(d[y], d.alerte):.3f} | AUC de la base : {roc_auc_score(d[y], d.score):.3f}")
    print(f"  corrélation score de la base / alerte : {np.corrcoef(d.score, d.alerte)[0,1]:.3f}")
    d["rang"] = d.groupby("mois").score.rank(pct=True, ascending=False)
    d["tranche"] = pd.cut(d.rang, [0, 0.05, 0.2, 0.5, 1.0], labels=["top 5 %", "5-20 %", "20-50 %", "50-100 %"])
    g = d.groupby("tranche", observed=True).apply(lambda x: pd.Series({
        "lignes": len(x), "part_alerte": x.alerte.mean(), "taux_France": x[y].mean(),
        "taux_avec_alerte": x.loc[x.alerte == 1, y].mean(), "taux_sans_alerte": x.loc[x.alerte == 0, y].mean()}), include_groups=False)
    print(g.round(3).to_string())
    top = d[d.rang <= 0.05]
    print(f"  dans le top 5 % de la base : {top.alerte.mean():.1%} ont une alerte (contre {d.alerte.mean():.1%} sur l'ensemble)")
    print("  ajout de l'alerte au score (logistique sur [score, alerte]) : AUC",
          round(roc_auc_score(d[y], d.score + 0.0), 3), "->",
          round(roc_auc_score(d[y], (lambda m: m.predict_proba(d[["score", "alerte"]])[:, 1])(
              __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression().fit(d[["score", "alerte"]], d[y]))), 3), "(en échantillon)")


def partie3():
    """Un voisin qui entre en pénurie annonce-t-il la France ? Taux de nouvelle pénurie française à 3 mois selon
    qu'une déclaration étrangère récente existe (substances calmes, mêmes lignes que la question 1)."""
    t = M.preparer()
    t, _ = construire(t)
    t["etr3"] = (np.expm1(t["ex_se_3"]) + np.expm1(t["ex_cz_3"]) + np.expm1(t["ex_sk_3"]) > 0.5)
    t["etr12"] = (np.expm1(t["ex_n24"]) > 0.5)
    print("\nPARTIE 3 : taux de nouvelle pénurie française à 3 mois (substances calmes)")
    for c in ["etr3", "etr12"]:
        g = t.groupby(c)[M.CIBLE].agg(["size", "mean"])
        print(f"  {c} :", {bool(k): (int(v['size']), round(float(v['mean']), 3)) for k, v in g.iterrows()})
    print("  par nombre de pays touchés sur 24 mois :", t.groupby("ex_pays24")[M.CIBLE].agg(["size", "mean"]).round(3).to_dict("index"))
    print("  par année :")
    print(t.groupby(["annee", "etr12"])[M.CIBLE].mean().unstack().round(3).to_string())
    print("  classe :", t.groupby(t.ex_classe_3m > 0)[M.CIBLE].agg(["size", "mean"]).round(3).to_dict("index"))


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:] or ["partie1", "partie2", "partie3"]:
        globals()[f]()
