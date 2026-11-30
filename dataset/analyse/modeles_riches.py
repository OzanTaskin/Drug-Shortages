"""Banc d'essai élargi : qu'est-ce qui enrichit réellement la partie modèle ?

Usage (depuis dataset/) :
    python -m analyse.modeles_riches        # écrit data/resultats/modeles_riches.json

Cinq pistes comparées au même protocole que analyse/modeles.py (cible `cible_nouvelle_pub_12m` sur les substances
calmes, validation glissante, 3 mois d'écart) :
  A. variables dynamiques et de classe (retards, volatilité, interactions, taux de classe causal) ;
  B. familles de modèles : régression logistique, LightGBM réglé (Optuna), forêts, MLP, mélange de rangs ;
  C. analyse de survie (Cox) et horizons multiples (3, 6, 12 mois) ;
  D. interprétation : SHAP (importance et stabilité), erreurs par classe et par historique, courbe de décision.

Honnêteté du réglage : les hyperparamètres (C, Optuna) sont choisis sur les 2 premières fenêtres (2022) ; toutes les
métriques sont rapportées sur les 5 suivantes (01/2023 → 06/2025), jamais vues par le réglage.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from lifelines import CoxPHFitter
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .decoupage import decoupage_glissant
from .modeles import CALME, CIBLE, FAMILLES, PANEL, SORTIE, boosting, colonnes, intervalle, metriques

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TUNE, DEBUT_EVAL = 2, 2  # fenêtres de réglage ; première fenêtre évaluée
NOUVEAU = {
    "dynamique": ["conso_d12", "conso_sd12", "conso_creux12", "sig_d12", "ep_anciens", "mois_anciens", "prix_d12",
                  "hhi_injectable", "conso_par_titulaire", "prix_rel_classe", "prix_rang", "age", "part_orale",
                  "part_oph", "part_cut", "part_inh"],
    "classe": ["te_classe", "te_global12"],
}


def preparer():
    """Panel complet avec variables de base, dynamiques (causales : retards seulement) et de classe."""
    t = pd.read_parquet(PANEL).sort_values(["atc5", "mois"]).reset_index(drop=True)
    t["mi"] = (t["mois"].dt.year - 2020) * 12 + t["mois"].dt.month
    log = {"conso_6m_pub": "conso", "sig_cumul_pub": "sig_cumul", "mkt_nb_specialites": "m_specialites",
           "mkt_nb_presentations": "m_presentations", "mkt_nb_titulaires": "m_titulaires",
           "mkt_nb_generiques": "m_generiques", "taille_classe": "classe_taille", "prix_boite_pub": "prix",
           "fr_nb_episodes_publies": "fr_nb_episodes"}
    for a, b in log.items():
        t[b] = np.log1p(t[a].astype("float64"))
    for a, b in {"conso_tendance_6m": "tendance", "conso_saison_cible": "saison", "prix_tendance_pub": "prix_tendance"}.items():
        t[b] = np.log(t[a].astype("float64"))
    t["sig_depuis"] = t["sig_mois_depuis_pub"].astype("float64")
    t["fr_depuis"] = t["fr_mois_depuis_affichage"].astype("float64")
    g = t.groupby("atc5")
    t["conso_d12"] = t["conso"] - g["conso"].shift(12)
    t["conso_sd12"] = g["conso"].transform(lambda s: s.rolling(12).std())
    t["conso_creux12"] = t["conso"] - g["conso"].transform(lambda s: s.rolling(12).min())
    t["sig_d12"] = t["sig_cumul"] - g["sig_cumul"].shift(12)
    t["ep_anciens"] = t["fr_nb_episodes_24m"] - t["fr_nb_episodes_12m"]
    t["mois_anciens"] = t["fr_nb_mois_affichee_24m"] - t["fr_nb_mois_affichee_12m"]
    t["prix_d12"] = t["prix"] - g["prix"].shift(12)
    t["hhi_injectable"] = t["mkt_hhi_titulaires"] * t["mkt_part_injectable"]
    t["conso_par_titulaire"] = t["conso"] - t["m_titulaires"]
    t["age"] = np.log1p(t["age_substance_ans"].astype("float64"))
    for a, b in {"prix_rel_classe": "prix_rel_classe", "prix_rang": "prix_rang", "mkt_part_orale_solide": "part_orale",
                 "mkt_part_ophtalmique": "part_oph", "mkt_part_cutanee": "part_cut", "mkt_part_inhalee": "part_inh"}.items():
        t[b] = t[a].astype("float64")
    # Taux de classe causal : nouvelles pénuries observées dans la sous-classe ATC (3 caractères) jusqu'à t-3, lissé.
    t["a3"] = t["atc5"].str[:3]
    t["z"] = (t[CIBLE] * t[CALME]).astype("float64")
    t["c"] = t[CALME].astype("float64")
    num = t.pivot_table(index="mi", columns="a3", values="z", aggfunc="sum", fill_value=0)
    den = t.pivot_table(index="mi", columns="a3", values="c", aggfunc="sum", fill_value=0)
    glob = num.sum(axis=1).cumsum().shift(3) / den.sum(axis=1).cumsum().shift(3)
    te = ((num.cumsum().shift(3) + 20 * glob.values[:, None]) / (den.cumsum().shift(3) + 20))
    t["te_classe"] = te.to_numpy()[t["mi"] - te.index.min(), te.columns.get_indexer(t["a3"])]
    trail = num.sum(axis=1).rolling(12).sum().shift(3) / den.sum(axis=1).rolling(12).sum().shift(3)
    t["te_global12"] = t["mi"].map(trail)
    for c in NOUVEAU["classe"]:
        t[c] = t[c].fillna(0.03)
    for lettre in sorted(t["atc5"].str[0].unique()):
        t[f"a1_{lettre}"] = (t["atc5"].str[0] == lettre).astype("float64")
    NOUVEAU["classe"] = [c for c in NOUVEAU["classe"] if not c.startswith("a1_")] + \
                        [c for c in t.columns if c.startswith("a1_")]
    # Temps jusqu'à la prochaine entrée en pénurie, reconstruit depuis `cible` (voir docstring de survie()).
    t["duree"], t["observe_jusqu"] = survie_labels(t)
    for c in colonnes(FAMILLES) + sum(NOUVEAU.values(), []):
        t[c] = t[c].astype("float64")
    return t


def survie_labels(t):
    """T = mois avant la prochaine entrée en pénurie (cluster), approximé depuis `cible` (signalement dans t+1..t+3).
    Si cible vaut 1 en t' pour la première fois depuis t, aucun signalement dans t'..t'+2 : l'entrée est en t'+3 exactement.
    Si cible vaut 1 en t et aussi en t-1, l'entrée est en t+1 ou t+2 (on prend t+2). Sans événement : censuré en fin de panel."""
    T = np.full(len(t), np.nan)
    for _, ix in t.groupby("atc5").indices.items():
        c = t["cible"].to_numpy()[ix].astype(int)
        n = len(c)
        suivant = np.full(n, n)  # prochain index >= i où cible vaut 1
        for i in range(n - 1, -1, -1):
            suivant[i] = i if c[i] == 1 else (suivant[i + 1] if i + 1 < n else n)
        for i in range(n):
            tp = suivant[i]
            if tp == n:
                T[ix[i]] = np.nan
            elif tp == i and i > 0 and c[i - 1] == 1:
                T[ix[i]] = 2
            else:
                T[ix[i]] = tp - i + 3
    return T, t["mi"].max() - t["mi"]


def fenetres(t):
    """Fenêtres glissantes ; chacune donne le début s du test (indice de mois) et le masque de test."""
    sortie = []
    for f in decoupage_glissant(t):
        b = f["test"].to_numpy()
        sortie.append({"nom": f["nom"], "test": b, "s": int(t.loc[b, "mi"].min())})
    return sortie


def masque_entrainement(t, w, horizon=3):
    """Lignes calmes dont la cible à `horizon` mois est entièrement résolue avant le début du test."""
    return ((t["mi"] <= w["s"] - 1 - horizon) & (t[CALME] == 1)).to_numpy()


def cible_h(t, h, borne=None):
    """Cible 'entrée en pénurie dans h mois' (NaN si non observable) ; `borne` = dernier mois connu (indice)."""
    T, vu = t["duree"], t["observe_jusqu"] if borne is None else (borne - t["mi"])
    y = pd.Series(np.where(T <= h, 1.0, np.where(vu >= h, 0.0, np.nan)), index=t.index)
    return y


def regle_binaire(fabrique, X, y, Xt):
    return fabrique().fit(X, y).predict_proba(Xt)[:, 1]


def logit(C=0.1):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def lgbm(**p):
    base = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0, n_jobs=4)
    return lambda: lgb.LGBMClassifier(**{**base, **p})


def glisser(t, W, fabrique, X, horizon=3, y=None, ws=None):
    """Score hors échantillon sur les lignes calmes des fenêtres `ws` ; modèle réentraîné par fenêtre."""
    y = t[CIBLE] if y is None else y
    score = np.full(len(t), np.nan)
    for k in (range(len(W)) if ws is None else ws):
        w = W[k]
        a = masque_entrainement(t, w, horizon) & y.notna().to_numpy()
        b = w["test"] & (t[CALME] == 1).to_numpy()
        score[b] = regle_binaire(fabrique, t.loc[a, X], y[a], t.loc[b, X])
    return score


def auc_fenetres(t, W, score, ws, y=None):
    y = t[CIBLE] if y is None else y
    sortie = []
    for k in ws:
        b = W[k]["test"] & (t[CALME] == 1).to_numpy() & y.notna().to_numpy()
        sortie.append(float(roc_auc_score(y[b], score[b])))
    return sortie


def main():
    t = preparer()
    W = fenetres(t)
    calme = (t[CALME] == 1).to_numpy()
    ws_ev = list(range(DEBUT_EVAL, len(W)))
    ws_tune = list(range(N_TUNE))
    base = colonnes(["historique", "demande", "marche", "prix", "europe", "cascade"])
    dyn, cls = NOUVEAU["dynamique"], NOUVEAU["classe"]
    for c in base + dyn + cls:  # les retards manquent en début de panel ; l'évaluation commence en 2022
        t[c] = t[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    jeux = {"base": base, "+ dynamique": base + dyn, "+ classe": base + cls, "base + dynamique + classe": base + dyn + cls}
    TOUT = jeux["base + dynamique + classe"]
    evalue = np.zeros(len(t), bool)
    for k in ws_ev:
        evalue |= W[k]["test"] & calme
    d = t[evalue].reset_index(drop=True)
    print(f"Évaluation : fenêtres {W[ws_ev[0]]['nom']} … {W[ws_ev[-1]]['nom']} : {len(d)} lignes, "
          f"{int(d[CIBLE].sum())} positives ({d[CIBLE].mean():.1%})\n")
    R = {"evaluation": {"lignes": len(d), "positives": int(d[CIBLE].sum()), "taux_base": float(d[CIBLE].mean())}}
    scores = {}

    def enregistrer(nom, s, groupe):
        sd = s[evalue]
        scores[nom] = sd
        m = metriques(d, sd)
        m["auc_fenetres"] = auc_fenetres(t, W, s, ws_ev)
        R.setdefault(groupe, {})[nom] = m
        return m

    def afficher(nom, m):
        print(f"{nom:46} AUC {m['auc']:.3f}  PR-AUC {m['pr_auc']:.3f} (lift {m['lift']:.1f})  top20 {m['precision_top20']:.1%}  "
              f"top50 {m['precision_top50']:.1%}  fenêtres {' '.join(f'{a:.2f}' for a in m['auc_fenetres'])}", flush=True)

    # ---- Réglage (fenêtres 2022 uniquement) -----------------------------------------------------------------------
    def auc_reglage(fabrique, X):
        s = glisser(t, W, fabrique, X, ws=ws_tune)
        return np.mean(auc_fenetres(t, W, s, ws_tune))

    meilleur_C = max([0.003, 0.01, 0.03, 0.1, 0.3], key=lambda C: auc_reglage(logit(C), TOUT))

    def objectif(trial):
        p = dict(num_leaves=trial.suggest_int("num_leaves", 3, 31), min_child_samples=trial.suggest_int("min_child_samples", 20, 300),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                 n_estimators=trial.suggest_int("n_estimators", 50, 400), reg_lambda=trial.suggest_float("reg_lambda", 0.1, 50, log=True),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0), max_depth=trial.suggest_int("max_depth", 2, 6))
        return auc_reglage(lgbm(**p), TOUT)

    etude = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    etude.optimize(objectif, n_trials=30)
    p_opt = etude.best_params
    R["reglage"] = {"C_logistique": meilleur_C, "lightgbm": p_opt, "auc_reglage_lightgbm": etude.best_value}
    print(f"Réglage : C = {meilleur_C}, LightGBM {p_opt}\n")

    # ---- A. variables ---------------------------------------------------------------------------------------------
    print("=== A. Variables : même modèle, jeux de variables croissants")
    for nom, X in jeux.items():
        for nom_m, fab in {"logistique": logit(meilleur_C), "LightGBM": lgbm(**p_opt)}.items():
            n = f"{nom_m} · {nom}"
            afficher(n, enregistrer(n, glisser(t, W, fab, X, ws=ws_ev), "variables"))
    # ---- B. modèles -------------------------------------------------------------------------------------------------
    print("\n=== B. Modèles sur toutes les variables")
    autres = {"forêt aléatoire": lambda: RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=50, n_jobs=4, random_state=0),
              "extra-trees": lambda: ExtraTreesClassifier(n_estimators=400, max_depth=10, min_samples_leaf=50, n_jobs=4, random_state=0),
              "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((32,), alpha=1.0, early_stopping=True, max_iter=300, random_state=0)),
              "HGB (réglage d'origine)": boosting}
    for n, fab in autres.items():
        afficher(n, enregistrer(n, glisser(t, W, fab, TOUT, ws=ws_ev), "modeles"))
    for n in ("logistique · base + dynamique + classe", "LightGBM · base + dynamique + classe"):
        R["modeles"][n] = R["variables"][n]
    rang = lambda s: pd.Series(s).rank(pct=True).to_numpy()  # noqa: E731
    pour_melange = {k: scores[k] for k in ("logistique · base + dynamique + classe", "LightGBM · base + dynamique + classe", "forêt aléatoire")}
    # le mélange de rangs se fait par mois, pour que chaque mois pèse pareil
    mois = d["mois"].to_numpy()
    def rang_par_mois(s):
        return pd.Series(s).groupby(mois).rank(pct=True).to_numpy()
    s_melange = np.mean([rang_par_mois(v) for v in pour_melange.values()], axis=0)
    scores["mélange logistique+LightGBM+forêt"] = s_melange
    m = metriques(d, s_melange); m["auc_fenetres"] = []
    R["modeles"]["mélange logistique+LightGBM+forêt"] = m
    afficher("mélange logistique+LightGBM+forêt", {**m, "auc_fenetres": [0.0]})

    # ---- C. survie et horizons ---------------------------------------------------------------------------------------
    print("\n=== C. Survie (Cox) et horizons multiples")
    horizons = [3, 6, 12]
    Rs = {}
    ys = {h: cible_h(t, h) for h in horizons}
    for h in horizons:
        Rs[h] = {}
        for nom, fab in {"logistique directe": logit(meilleur_C), "LightGBM direct": lgbm(**p_opt)}.items():
            s = glisser(t, W, fab, TOUT, horizon=h, y=ys[h], ws=ws_ev)
            Rs[h][nom] = s
    for k in ws_ev:  # Cox : une seule estimation par fenêtre, lue à 3, 6 et 12 mois
        w = W[k]
        a = ((t["mi"] <= w["s"] - 2) & (t[CALME] == 1)).to_numpy()
        coupe = w["s"] - 1 - t.loc[a, "mi"]  # information connue jusqu'à s-1
        tt = t.loc[a].copy()
        tt["D"] = np.minimum(np.minimum(tt["duree"].fillna(1e9), coupe), 12)
        tt["E"] = (tt["duree"].fillna(1e9) <= np.minimum(coupe, 12)).astype(int)
        mu, sd = tt[TOUT].mean(), tt[TOUT].std().replace(0, 1)
        cols = [c for c in TOUT if tt[c].std() > 1e-9]
        Xtr = ((tt[cols] - mu[cols]) / sd[cols]).assign(D=tt["D"].to_numpy(), E=tt["E"].to_numpy())
        cph = CoxPHFitter(penalizer=0.1).fit(Xtr, "D", "E", fit_options={"step_size": 0.5})
        b = w["test"] & (t[CALME] == 1).to_numpy()
        Xte = (t.loc[b, cols] - mu[cols]) / sd[cols]
        surv = cph.predict_survival_function(Xte, times=horizons)
        for h in horizons:
            Rs[h].setdefault("Cox", np.full(len(t), np.nan))[b] = 1 - surv.loc[h].to_numpy()
    R["horizons"] = {}
    for h in horizons:
        R["horizons"][h] = {}
        for nom, s in Rs[h].items():
            ok = evalue & ys[h].notna().to_numpy()
            ya = ys[h][ok]
            auc, pr = roc_auc_score(ya, s[ok]), average_precision_score(ya, s[ok])
            R["horizons"][h][nom] = {"auc": float(auc), "pr_auc": float(pr), "taux_base": float(ya.mean()), "n": int(ok.sum())}
            print(f"horizon {h:2d} mois · {nom:20} AUC {auc:.3f}  PR-AUC {pr:.3f} (taux de base {ya.mean():.1%}, n={int(ok.sum())})", flush=True)

    # ---- D. interprétation ---------------------------------------------------------------------------------------------
    print("\n=== D. Interprétation")
    imp, par_fenetre = [], []
    for k in ws_ev:
        w = W[k]
        a = masque_entrainement(t, w)
        b = w["test"] & calme
        mod = lgbm(**p_opt)().fit(t.loc[a, TOUT], t.loc[a, CIBLE])
        sv = shap.TreeExplainer(mod).shap_values(t.loc[b, TOUT])
        sv = sv[1] if isinstance(sv, list) else sv
        par_fenetre.append(np.abs(sv).mean(axis=0))
    M = pd.DataFrame(par_fenetre, columns=TOUT, index=[W[k]["nom"] for k in ws_ev])
    moy = M.mean().sort_values(ascending=False)
    stab = [float(spearmanr(M.iloc[i], M.iloc[i + 1])[0]) for i in range(len(M) - 1)]
    R["shap"] = {"top15": {k: float(v) for k, v in moy.head(15).items()}, "spearman_fenetres_consecutives": stab,
                 "familles_nouvelles_dans_top10": [c for c in moy.head(10).index if c in dyn + cls]}
    print("Top 10 |SHAP| moyen :", {k: round(float(v), 3) for k, v in moy.head(10).items()})
    print("Stabilité du classement entre fenêtres (Spearman) :", [round(x, 2) for x in stab])

    best = scores["mélange logistique+LightGBM+forêt"]
    d["s"] = best
    d["rang"] = d.groupby("mois")["s"].rank(ascending=False, method="first")
    d["top50"] = d["rang"] <= 50
    pos = d[d[CIBLE] == 1]
    def rap(g):
        return {"positives": int(len(g)), "rappel_top50": float(g["top50"].mean())}
    R["erreurs"] = {"par_classe_atc1": {k: rap(g) for k, g in pos.groupby(pos["atc5"].str[0]) if len(g) >= 15},
                    "historique_vide": rap(pos[pos["sig_cumul"] == 0]), "historique_non_vide": rap(pos[pos["sig_cumul"] > 0]),
                    "rappel_top50_global": rap(pos)}
    print("Rappel dans le top 50 mensuel :", {k: (v if not isinstance(v, dict) else v) for k, v in R["erreurs"].items() if k != "par_classe_atc1"})
    print("Par classe ATC1 :", {k: (v["positives"], round(v["rappel_top50"], 2)) for k, v in R["erreurs"]["par_classe_atc1"].items()})

    prev = d[CIBLE].mean()
    # Courbe de décision : « alerter les k substances les mieux classées chaque mois » contre « alerter toutes » et « aucune ».
    n_m = d["mois"].nunique()
    dec = {}
    for pt in (0.05, 0.1, 0.15, 0.2):
        nb_tous = prev - (1 - prev) * pt / (1 - pt)
        s = d.groupby("mois")["s"].transform(lambda x: x.rank(pct=True))
        al = s >= 1 - 0.1  # on alerte les 10 % de substances calmes les mieux classées
        tp, fp = ((d[CIBLE] == 1) & al).sum(), ((d[CIBLE] == 0) & al).sum()
        dec[str(pt)] = {"net_benefit_modele_top10pct": float(tp / len(d) - fp / len(d) * pt / (1 - pt)), "net_benefit_alerter_tous": float(nb_tous)}
    R["decision"] = dec
    print("Courbe de décision (alerter le top 10 %) :", {k: (round(v['net_benefit_modele_top10pct'], 4), round(v['net_benefit_alerter_tous'], 4)) for k, v in dec.items()})

    # Intervalles de l'écart au point de départ (logistique, base) pour les modèles clés
    ref = scores["logistique · base"]
    d0 = t[evalue].reset_index(drop=True)
    print("\nÉcart d'AUC avec logistique · base (IC 95 %, substances rééchantillonnées) :")
    R["ecarts"] = {}
    for nom in ("logistique · + dynamique", "logistique · + classe", "logistique · base + dynamique + classe",
                "LightGBM · base + dynamique + classe", "forêt aléatoire", "mélange logistique+LightGBM+forêt"):
        ic = intervalle(d0, scores[nom], ref, n=300)
        R["ecarts"][nom] = {"auc": float(roc_auc_score(d0[CIBLE], scores[nom])), **ic}
        print(f"  {nom:46} AUC {R['ecarts'][nom]['auc']:.3f}  écart [{ic['ecart_ic95'][0]:+.3f} ; {ic['ecart_ic95'][1]:+.3f}]")
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "modeles_riches.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print("\nÉcrit : data/resultats/modeles_riches.json")


if __name__ == "__main__":
    main()
