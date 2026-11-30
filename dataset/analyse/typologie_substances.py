"""Typologie des substances (non supervisé) : profils structurels, validation hors échantillon, apport au modèle.

Usage (depuis dataset/) :  python -m analyse.typologie_substances   # écrit data/resultats/typologie_substances.json

1. Table au grain substance (variables structurelles de marché, prix, âge, consommation, classe ATC), calculée sur
   les mois <= 2023-12 SANS la cible. ACP, k-means, mélange gaussien, hiérarchique ; k par silhouette, BIC, stabilité.
2. Validation hors échantillon : taux de nouvelles pénuries (cible sur lignes calmes) en 2024-2025 par cluster.
3. Apport au modèle : logistique en validation glissante ; à chaque fenêtre la typologie est réapprise sur le passé
   seul (mois <= début du test - 4), puis cluster/distances/score d'anomalie ajoutés aux variables.
4. Isolation Forest : les substances atypiques sont-elles plus à risque ?
"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .modeles import CALME, CIBLE, FAMILLES, SORTIE, colonnes
from .modeles_riches import NOUVEAU, fenetres, glisser, logit, masque_entrainement, preparer

warnings.filterwarnings("ignore")
MI_APPRENTISSAGE = (2023 - 2020) * 12 + 12  # décembre 2023
K_MAX, N_BOOT = 8, 30
STRUCT = ["m_specialites", "m_presentations", "m_titulaires", "m_generiques", "mkt_part_injectable",
          "mkt_part_orale_solide", "mkt_part_ophtalmique", "mkt_part_cutanee", "mkt_part_inhalee",
          "mkt_hhi_titulaires", "prix", "prix_rel_classe", "age", "conso_moy", "conso_vol", "classe_taille"]


def table_substances(t, mi_max):
    """Une ligne par substance : moyennes sur mi <= mi_max de variables structurelles (jamais la cible) + ATC1."""
    d = t[t["mi"] <= mi_max].copy()
    d["conso_moy"] = d["conso"]
    g = d.groupby("atc5")
    S = g[[c for c in STRUCT if c not in ("conso_moy", "conso_vol")]].mean()
    S["conso_moy"] = g["conso"].mean()
    S["conso_vol"] = g["conso"].std()
    S["prix"] = g["prix"].mean()
    for c in S.columns:
        S[c] = S[c].fillna(S[c].median())
    lettre = S.index.str[0]
    for a in sorted(t["atc5"].str[0].unique()):
        S[f"atc_{a}"] = (lettre == a).astype(float)
    return S


class Typologie:
    """Standardisation + ACP + k-means appris sur un tableau de substances ; sert à affecter de nouvelles lignes."""

    def __init__(self, S, k, graine=0):
        self.cols = list(S.columns)
        self.sc = StandardScaler().fit(S)
        Z = self.sc.transform(S)
        self.pca = PCA(n_components=0.9, random_state=graine).fit(Z)
        P = self.pca.transform(Z)
        self.km = KMeans(k, n_init=20, random_state=graine).fit(P)
        self.iso = IsolationForest(n_estimators=300, random_state=graine, contamination="auto").fit(P)

    def appliquer(self, S):
        P = self.pca.transform(self.sc.transform(S[self.cols]))
        dist = self.km.transform(P)
        return pd.DataFrame({"cluster": self.km.predict(P), "anomalie": -self.iso.score_samples(P),
                             **{f"dist_c{j}": dist[:, j] for j in range(dist.shape[1])}}, index=S.index)


def choisir_k(S):
    Z = StandardScaler().fit_transform(S)
    P = PCA(n_components=0.9, random_state=0).fit_transform(Z)
    rng = np.random.default_rng(0)
    out = {}
    for k in range(2, K_MAX + 1):
        lab = KMeans(k, n_init=20, random_state=0).fit_predict(P)
        gm = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=0).fit(P)
        hier = AgglomerativeClustering(k, linkage="ward").fit_predict(P)
        aris = []
        for _ in range(N_BOOT):  # stabilité : k-means sur un échantillon bootstrap, comparé sur toutes les substances
            ix = rng.integers(0, len(P), len(P))
            lb = KMeans(k, n_init=5, random_state=int(rng.integers(1e6))).fit(P[ix]).predict(P)
            aris.append(adjusted_rand_score(lab, lb))
        out[k] = {"silhouette": float(silhouette_score(P, lab)), "bic_gmm": float(gm.bic(P)), "stabilite_ari": float(np.mean(aris)),
                  "accord_kmeans_gmm_ari": float(adjusted_rand_score(lab, gm.predict(P))),
                  "accord_kmeans_hier_ari": float(adjusted_rand_score(lab, hier)),
                  "tailles": sorted(np.bincount(lab).tolist(), reverse=True), "inertie": float(KMeans(k, n_init=5, random_state=0).fit(P).inertia_)}
    return out, P.shape[1]


def decrire(S, lab):
    """Profil en chiffres : moyenne par cluster des variables brutes, écart (en sd) à la moyenne générale."""
    Z = (S - S.mean()) / S.std().replace(0, 1)
    prof = {}
    for c in sorted(set(lab)):
        m = lab == c
        z = Z[m].mean().sort_values(key=abs, ascending=False)
        prof[int(c)] = {"n": int(m.sum()), "traits_ecart_sd": {k: round(float(v), 2) for k, v in z.head(7).items()},
                        "moyennes": {k: round(float(S.loc[m, k].mean()), 3) for k in STRUCT}}
    return prof


def taux_ic(d, col, n=500, graine=0):
    """Taux de la cible par groupe, IC 95 % par rééchantillonnage des substances."""
    rng = np.random.default_rng(graine)
    idx = d.groupby("atc5").indices
    noms = list(idx)
    grp, y = d[col].to_numpy(), d[CIBLE].to_numpy()
    cats = sorted(set(grp))
    res = {c: [] for c in cats}
    for _ in range(n):
        ix = np.concatenate([idx[noms[i]] for i in rng.integers(0, len(noms), len(noms))])
        for c in cats:
            m = grp[ix] == c
            if m.sum():
                res[c].append(y[ix][m].mean())
    return {int(c): {"n_lignes": int((grp == c).sum()), "n_substances": int(d.loc[grp == c, "atc5"].nunique()),
                     "taux": float(y[grp == c].mean()), "ic95": [float(x) for x in np.percentile(res[c], [2.5, 97.5])]} for c in cats}


def main():
    t = preparer()
    R = {}
    S = table_substances(t, MI_APPRENTISSAGE)
    print(f"Table substances (mois <= 2023-12) : {S.shape}")
    sel, npc = choisir_k(S)
    R["selection_k"] = {"composantes_acp_90pct": int(npc), "par_k": sel}
    for k, v in sel.items():
        print(f"k={k} silh {v['silhouette']:.3f}  BIC {v['bic_gmm']:.0f}  stab ARI {v['stabilite_ari']:.2f}  accord gmm {v['accord_kmeans_gmm_ari']:.2f}  tailles {v['tailles']}")
    k = max(range(3, K_MAX + 1), key=lambda j: sel[j]["silhouette"] + sel[j]["stabilite_ari"])
    R["k_retenu"] = k
    print(f"k retenu (silhouette + stabilité, k >= 3) : {k}")

    ty = Typologie(S, k)
    A = ty.appliquer(S)
    R["profils"] = decrire(S[STRUCT + [c for c in S.columns if c.startswith("atc_")]], A["cluster"].to_numpy())
    for c, p in R["profils"].items():
        print(f"  cluster {c} (n={p['n']}) :", p["traits_ecart_sd"])
    pca_var = ty.pca.explained_variance_ratio_
    R["acp"] = {"variance_expliquee": [float(x) for x in pca_var[:5]]}

    # ---- 2. validation hors échantillon (2024-2025, lignes calmes) ---------------------------------------------------
    d = t[(t["mi"] > MI_APPRENTISSAGE) & (t[CALME] == 1) & t[CIBLE].notna()].copy()
    d["cluster"] = d["atc5"].map(A["cluster"])
    d["anomalie"] = d["atc5"].map(A["anomalie"])
    d = d.dropna(subset=["cluster"]).reset_index(drop=True)
    d["cluster"] = d["cluster"].astype(int)
    d["q_anom"] = pd.qcut(d["anomalie"].rank(method="first"), 4, labels=False)
    tab = pd.crosstab(d["cluster"], d[CIBLE])
    chi_lignes = chi2_contingency(tab)
    # Niveau substance (indépendance réelle) : une substance est « touchée » si elle a au moins une cible = 1.
    sub = d.groupby("atc5").agg(cluster=("cluster", "first"), touchee=(CIBLE, "max"), taux=(CIBLE, "mean"), anom=("anomalie", "first"))
    chi_sub = chi2_contingency(pd.crosstab(sub["cluster"], sub["touchee"]))
    R["validation_2024_2025"] = {
        "lignes": len(d), "substances": int(d["atc5"].nunique()), "taux_global": float(d[CIBLE].mean()),
        "taux_par_cluster": taux_ic(d, "cluster"),
        "chi2_lignes": {"stat": float(chi_lignes[0]), "p": float(chi_lignes[1]), "ddl": int(chi_lignes[2]), "note": "lignes corrélées : p optimiste"},
        "chi2_substances_touchees": {"stat": float(chi_sub[0]), "p": float(chi_sub[1]), "ddl": int(chi_sub[2])},
        "auc_cluster_taux_apprentissage": None}
    # Taux du cluster appris sur le passé (cible 2020-2023) comme score : AUC sur 2024-2025
    ap = t[(t["mi"] <= MI_APPRENTISSAGE - 3) & (t[CALME] == 1) & t[CIBLE].notna()].copy()
    ap["cluster"] = ap["atc5"].map(A["cluster"])
    taux_ap = ap.groupby("cluster")[CIBLE].mean()
    d["score_cluster"] = d["cluster"].map(taux_ap)
    R["validation_2024_2025"]["taux_apprentissage_par_cluster"] = {int(c): float(v) for c, v in taux_ap.items()}
    R["validation_2024_2025"]["auc_cluster_taux_apprentissage"] = float(roc_auc_score(d[CIBLE], d["score_cluster"]))
    print("\nValidation 2024-2025 :", {c: (v["n_substances"], round(v["taux"], 4), [round(x, 4) for x in v["ic95"]]) for c, v in R["validation_2024_2025"]["taux_par_cluster"].items()})
    print(f"chi2 lignes p={chi_lignes[1]:.2g} ; chi2 substances touchées p={chi_sub[1]:.2g} ; AUC (taux de cluster appris) {R['validation_2024_2025']['auc_cluster_taux_apprentissage']:.3f}")

    # ---- 4. anomalies ---------------------------------------------------------------------------------------------
    R["anomalies"] = {"auc_score_anomalie": float(roc_auc_score(d[CIBLE], d["anomalie"])),
                      "taux_par_quartile": taux_ic(d, "q_anom"),
                      "spearman_substance_anomalie_taux": float(sub[["anom", "taux"]].corr(method="spearman").iloc[0, 1])}
    print("Anomalies : AUC", round(R["anomalies"]["auc_score_anomalie"], 3), "; taux par quartile",
          {c: (round(v["taux"], 4), [round(x, 4) for x in v["ic95"]]) for c, v in R["anomalies"]["taux_par_quartile"].items()})

    # ---- 3. apport au modèle en validation glissante (typologie réapprise à chaque fenêtre sur le passé seul) -----------
    W = fenetres(t)
    ws = list(range(2, len(W)))
    base = colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"])
    tout = base + NOUVEAU["dynamique"] + NOUVEAU["classe"]
    for c in tout:
        t[c] = t[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    calme = (t[CALME] == 1).to_numpy()
    ajouts = {c: np.nan for c in ["cluster", "anomalie"] + [f"dist_c{j}" for j in range(k)]}
    for k_ in ajouts:
        t[k_] = np.nan
    # Pour chaque fenêtre on crée des colonnes propres (cluster one-hot, distances, anomalie) calculées sur le passé seul.
    scores = {n: np.full(len(t), np.nan) for n in ["base", "base+cluster", "base+distances", "base+anomalie", "base+tout_typo",
                                                  "complet", "complet+cluster", "complet+tout_typo"]}
    cols_typo = [f"cl_{j}" for j in range(k)] + [f"dist_c{j}" for j in range(k)] + ["anomalie"]
    for kw in ws:
        w = W[kw]
        St = table_substances(t, w["s"] - 1 - 3)
        tyw = Typologie(St, k)
        Aw = tyw.appliquer(St)
        for j in range(k):
            t[f"cl_{j}"] = (t["atc5"].map(Aw["cluster"]) == j).astype(float)
            t[f"dist_c{j}"] = t["atc5"].map(Aw[f"dist_c{j}"]).fillna(Aw[f"dist_c{j}"].median())
        t["anomalie"] = t["atc5"].map(Aw["anomalie"]).fillna(Aw["anomalie"].median())
        jeux = {"base": base, "base+cluster": base + cols_typo[:k], "base+distances": base + cols_typo[k:2 * k],
                "base+anomalie": base + ["anomalie"], "base+tout_typo": base + cols_typo,
                "complet": tout, "complet+cluster": tout + cols_typo[:k], "complet+tout_typo": tout + cols_typo}
        for n, X in jeux.items():
            s = glisser(t, W, logit(0.1), X, ws=[kw])
            m = w["test"] & calme
            scores[n][m] = s[m]
        print(f"fenêtre {w['nom']} faite", flush=True)
    evalue = np.zeros(len(t), bool)
    for kw in ws:
        evalue |= W[kw]["test"] & calme
    de = t[evalue].reset_index(drop=True)
    y = de[CIBLE].to_numpy()
    ref_noms = {"base": "base", "base+cluster": "base", "base+distances": "base", "base+anomalie": "base", "base+tout_typo": "base",
                "complet": "base", "complet+cluster": "complet", "complet+tout_typo": "complet"}
    idx = de.groupby("atc5").indices
    noms = list(idx)
    rng = np.random.default_rng(1)
    boots = [np.concatenate([idx[noms[i]] for i in rng.integers(0, len(noms), len(noms))]) for _ in range(400)]
    R["modele"] = {"evaluation": {"lignes": len(de), "positives": int(y.sum()), "fenetres": [W[kw]["nom"] for kw in ws]}, "jeux": {}}
    ev2 = (de["annee"] >= 2024).to_numpy()
    for n, s in scores.items():
        sd = s[evalue]
        r = {"auc": float(roc_auc_score(y, sd)), "auc_2024_2025": float(roc_auc_score(y[ev2], sd[ev2]))}
        sr = scores[ref_noms[n]][evalue]
        if n != ref_noms[n]:
            e = [roc_auc_score(y[b], sd[b]) - roc_auc_score(y[b], sr[b]) for b in boots if y[b].min() != y[b].max()]
            r["ecart_vs_" + ref_noms[n]] = float(roc_auc_score(y, sd) - roc_auc_score(y, sr))
            r["ecart_ic95"] = [float(x) for x in np.percentile(e, [2.5, 97.5])]
        R["modele"]["jeux"][n] = r
        print(f"{n:22} AUC {r['auc']:.3f} (2024-25 : {r['auc_2024_2025']:.3f})", "" if "ecart_ic95" not in r else
              f" écart vs {ref_noms[n]} {r['ecart_vs_' + ref_noms[n]]:+.4f} [{r['ecart_ic95'][0]:+.4f} ; {r['ecart_ic95'][1]:+.4f}]")
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "typologie_substances.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("Écrit : data/resultats/typologie_substances.json")


if __name__ == "__main__":
    main()
