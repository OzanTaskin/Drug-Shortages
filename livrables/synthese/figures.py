"""Figures et chiffres de la synthèse, recalculés sur dataset/data/final/panel_fr.parquet.

Lancement depuis la racine du projet : .venv/bin/python livrables/synthese/figures.py
Écrit figures/performance.pdf, figures/variables.pdf et chiffres.json (repris dans le texte).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ICI = Path(__file__).resolve().parent
PANEL = ICI.parent.parent / "dataset" / "data" / "final" / "panel_fr.parquet"
SCHEMA = ICI.parent.parent / "dataset" / "data" / "final" / "schema_panel.json"
BLEU, ORANGE, GRIS = "#2A78D6", "#E8743B", "#B8BCC4"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E5E7EB", "axes.axisbelow": True})

Y, POP = "cible_nouvelle_pub_12m", "calme_pub_12m"
schema = json.loads(SCHEMA.read_text())
# Variables de la question principale, hors Europe et diffusion, hors liste critique (nulle à l'entraînement).
VARIABLES = [c["colonne"] for c in schema if c["role"] in ("variable", "couverture") and "P" in c["questions"]
             and c["famille"] not in ("Europe", "diffusion", "calendrier", "qualité de l'archive")] + ["mois_num"]
LIBELLES = {c["colonne"]: c["description"] for c in schema}
LIBELLES.update({
    "mkt_nb_specialites": "médicaments commercialisés", "mkt_nb_presentations": "présentations commercialisées",
    "mkt_nb_titulaires": "laboratoires titulaires", "mkt_nb_generiques": "génériques",
    "conso_6m_pub": "consommation (dernier semestre publié)", "age_substance_ans": "âge de la substance",
    "sig_cumul_pub": "signalements passés (cumul publié)", "sig_mois_depuis_pub": "mois depuis le dernier signalement",
    "mkt_hhi_titulaires": "concentration entre laboratoires", "prix_tendance_pub": "évolution du prix sur un an",
    "prix_rang": "rang du prix", "prix_rel_classe": "prix relatif à la classe ATC3", "prix_boite_pub": "prix par boîte",
    "fr_mois_depuis_affichage": "mois depuis le dernier affichage ANSM", "fr_nb_episodes_publies": "épisodes passés (page ANSM)",
    "conso_tendance_6m": "tendance de la consommation", "conso_saison_cible": "saisonnalité de la consommation",
    "mkt_part_orale_solide": "part de comprimés et gélules", "mkt_part_injectable": "part d'injectables",
    "fr_nb_mois_affichee_24m": "mois affichée sur la page ANSM (24 mois)", "fr_nb_episodes_24m": "épisodes publiés (24 mois)",
    "sig_annee_pub": "signalements de la dernière année publiée"})

d = pd.read_parquet(PANEL)
d["mois"] = pd.to_datetime(d["mois"])
pop = d[(d[POP] == 1) & (d["jeu"] != "ecart")]


def gain30(te, score):
    """Taux de réussite parmi les 30 substances les mieux classées chaque mois, divisé par le taux de base."""
    t = te.assign(s=score)
    return np.mean([g.nlargest(30, "s")[Y].mean() for _, g in t.groupby("mois")]) / te[Y].mean()


lignes = []
for annee in (2022, 2023, 2024, 2025):
    te = pop[pop["mois"].dt.year == annee]
    tr = pop[pop["mois"] < pd.Timestamp(annee, 1, 1) - pd.DateOffset(months=3)]
    modele = RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=50, n_jobs=-1, random_state=0)
    p = modele.fit(tr[VARIABLES], tr[Y]).predict_proba(te[VARIABLES])[:, 1]
    historique = te["sig_cumul_pub"] + 1e-3 * te["fr_nb_episodes_publies"]
    lignes.append({"annee": annee, "positifs": int(te[Y].sum()), "taux": te[Y].mean(), "auc": roc_auc_score(te[Y], p),
                   "pr_auc": average_precision_score(te[Y], p), "gain_modele": gain30(te, p),
                   "gain_historique": gain30(te, historique)})
r = pd.DataFrame(lignes)

fig, ax = plt.subplots(figsize=(6.2, 2.3))
x = np.arange(len(r))
ax.bar(x - 0.27, 1, 0.27, color=GRIS, label="hasard")
ax.bar(x, r["gain_historique"], 0.27, color=ORANGE, label="historique seul")
ax.bar(x + 0.27, r["gain_modele"], 0.27, color=BLEU, label="modèle")
for i, v in enumerate(r["gain_modele"]):
    ax.text(i + 0.27, v + 0.05, f"{v:.1f}×", ha="center", fontsize=8, color=BLEU)
ax.set_xticks(x, [f"test {a}" for a in r["annee"]])
ax.set_ylabel("gain sur les 30 premières")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.savefig(ICI / "figures" / "performance.pdf", bbox_inches="tight")

app = pop[pop["jeu"].isin(["entrainement", "validation"])]


def auc_univariee(col):
    a = roc_auc_score(app[Y], app[col])
    return max(a, 1 - a), a >= 0.5


auc = pd.DataFrame([(c, *auc_univariee(c)) for c in VARIABLES
                    if app[c].nunique() > 1 and c != "mois_num" and not c.endswith("_connu")],
                   columns=["col", "auc", "hausse"]).sort_values("auc").tail(12)
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.barh([LIBELLES[c][:58] for c in auc["col"]], auc["auc"] - 0.5, left=0.5,
        color=[BLEU if h else ORANGE for h in auc["hausse"]])
ax.axvline(0.5, color="#6B7280", lw=0.8)
ax.set_xlabel("AUC univariée (bleu : le risque monte avec la variable ; orange : il baisse)")
ax.tick_params(axis="y", labelsize=7.5)
fig.savefig(ICI / "figures" / "variables.pdf", bbox_inches="tight")

chiffres = {"auc_moyenne": round(r["auc"].mean(), 3), "gain_modele": round(r["gain_modele"].mean(), 2),
            "gain_historique": round(r["gain_historique"].mean(), 2), "taux_2025": round(r["taux"].iloc[-1], 3),
            "positifs": r["positifs"].tolist(), "par_annee": r.round(3).to_dict("records"),
            "variables": len(VARIABLES), "top": auc.sort_values("auc", ascending=False)[["col", "auc", "hausse"]].round(3).to_dict("records")}
(ICI / "chiffres.json").write_text(json.dumps(chiffres, indent=1, ensure_ascii=False))
print(json.dumps(chiffres, indent=1, ensure_ascii=False))
