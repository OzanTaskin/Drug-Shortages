"""Faisabilité du projet, chiffrée sur la table d'entraînement `panel_fr` (niveau 3).

Usage :
    python -m nettoyage panel      # construit data/final/panel_fr.parquet
    python -m analyse.faisabilite

Trois questions avant toute modélisation :
- la cible est-elle observable, avec assez de cas positifs, et comment évolue-t-elle ? ;
- Q1 (cascade) : combien de lignes sont exposées à une pénurie affichée dans la même classe ATC4 ? ;
- Q2 (importation) : combien de lignes sont exposées à une pénurie affichée en Italie, ou à une nouvelle déclaration
  en Norvège ? Chaque signal n'est compté que sur les mois couverts par sa source (`it_couvert`, `no_couvert`).
  (L'Allemagne n'a que 13 mois d'archives : hors du panel complet.)
Les taux avec et sans exposition sont des repères bruts, pas des résultats : ils ne tiennent pas compte
de la taille des classes, de la consommation ni de la hausse générale des signalements.
"""
from pathlib import Path

import pandas as pd

PANEL = Path(__file__).resolve().parent.parent / "data" / "final" / "panel_fr.parquet"

EXPOSITIONS = {  # nom : (colonne, exposée si, colonne de couverture ou None)
    "Q1 cascade : autres substances de la classe affichées": ("fr_autres_classe_3m", lambda x: x > 0, None),
    "Q2 Italie : même substance affichée": ("it_affichee_3m", lambda x: x > 0, "it_couvert"),
    "Q2 Norvège : même substance déclarée": ("no_nouvelle_3m", lambda x: x > 0, "no_couvert"),
    "Q2 Suède : même substance déclarée": ("se_nouvelle_3m", lambda x: x > 0, None),
    "Q2 Tchéquie : même substance déclarée": ("cz_nouvelle_3m", lambda x: x > 0, None),
    "Q2 Slovaquie : même substance déclarée": ("sk_nouvelle_3m", lambda x: x > 0, None),
    "Contrôle : même substance affichée en France": ("fr_affichee_3m", lambda x: x > 0, None),
}


MARCHE = ["m_specialites", "m_presentations", "m_titulaires", "m_generiques", "mkt_part_injectable", "mkt_connu"]


def transformer(t):
    """Variables du panel en échelle utilisable par un modèle linéaire (logarithmes des comptes et des rapports).
    `ue_critique` est écartée de la base : elle vaut 0 pendant tout l'entraînement (liste de l'UE publiée en 12/2023)."""
    import numpy as np
    for entree, sortie in [("conso_6m_pub", "conso"), ("sig_annee_pub", "sig"), ("sig_cumul_pub", "sig_cumul"),
                           ("mkt_nb_specialites", "m_specialites"), ("mkt_nb_presentations", "m_presentations"),
                           ("mkt_nb_titulaires", "m_titulaires"), ("mkt_nb_generiques", "m_generiques"),
                           ("taille_classe", "classe_taille")]:
        t[sortie] = np.log1p(t[entree].astype("float64"))
    t["tendance"], t["saison"] = np.log(t["conso_tendance_6m"].astype("float64")), np.log(t["conso_saison_cible"].astype("float64"))
    for c in ["fr_affichee_3m", "fr_autres_classe_3m", "fr_part_classe_3m", "it_affichee_3m", "it_couvert", "no_nouvelle_3m",
              "no_couvert", "se_nouvelle_3m", "cz_nouvelle_3m", "sk_nouvelle_3m", "mkt_part_injectable", "mkt_connu"]:
        t[c] = t[c].astype("float64")
    return t


BASE = ["conso", "tendance", "saison", "sig", "sig_cumul", "fr_affichee_3m"]


def calculer():
    panel = pd.read_parquet(PANEL)
    resultat = {"lignes": len(panel), "substances": int(panel["atc5"].nunique()), "mois": int(panel["mois"].nunique()),
                "positives": int(panel["cible"].sum()), "taux": float(panel["cible"].mean())}
    resultat["jeux"] = {jeu: {"lignes": len(g), "positives": int(g["cible"].sum()), "taux": float(g["cible"].mean())}
                        for jeu, g in panel.groupby("jeu", observed=True)}
    resultat["expositions"] = {}
    for nom, (colonne, regle, couverture) in EXPOSITIONS.items():
        observe = panel if couverture is None else panel[panel[couverture] == 1]
        exposee = regle(observe[colonne])
        resultat["expositions"][nom] = {
            "mois_couverts": int(observe["mois"].nunique()), "lignes": len(observe), "part_exposee": float(exposee.mean()),
            "positives_si_exposee": float(observe.loc[exposee, "cible"].mean()),
            "positives_sinon": float(observe.loc[~exposee, "cible"].mean())}
    return resultat


def facteurs():
    """Q1 et Q2 contrôlées : régression logistique entraînée sur la période d'entraînement, évaluée sur le test (2025),
    avec les variables de base (consommation, tendance et saison de la demande, signalements des années publiées,
    liste critique, substance déjà affichée) puis avec la variable de Q1 ou de Q2. Un écart d'AUC dit ce que le signal apporte de plus."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t = transformer(pd.read_parquet(PANEL))
    t = t[t["jeu"] != "ecart"].copy()
    base = BASE

    def auc(donnees, colonnes, evaluation="test"):
        entrainement, test = donnees[donnees["jeu"] == "entrainement"], donnees[donnees["jeu"] == evaluation]
        modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(entrainement[colonnes], entrainement["cible"])
        p = modele.predict_proba(test[colonnes])[:, 1]
        return {"auc": float(roc_auc_score(test["cible"], p)), "pr_auc": float(average_precision_score(test["cible"], p)),
                "coef": dict(zip(colonnes, modele[-1].coef_[0]))}

    # Norvège : couverte jusqu'en 06/2024, donc évaluée sur la validation couverte (01 à 06/2024), pas sur le test.
    norvege = t[(t["jeu"] == "entrainement") | ((t["jeu"] == "validation") & (t["no_couvert"] == 1))]
    return {"Q1 sans": auc(t, base), "Q1 avec (compte brut)": auc(t, base + ["fr_autres_classe_3m"]),
            "Q1 avec (part de la classe, taille contrôlée)": auc(t, base + ["fr_part_classe_3m", "classe_taille"]),
            "Marché (base + structure du marché)": auc(t, base + MARCHE),
            "Q2 Italie sans": auc(t, base), "Q2 Italie avec": auc(t, base + ["it_affichee_3m", "it_couvert"]),
            "Q2 Suède avec": auc(t, base + ["se_nouvelle_3m"]), "Q2 Tchéquie avec": auc(t, base + ["cz_nouvelle_3m"]),
            "Q2 Slovaquie avec": auc(t, base + ["sk_nouvelle_3m"]),
            "Q2 tous pays avec": auc(t, base + ["it_affichee_3m", "it_couvert", "se_nouvelle_3m", "cz_nouvelle_3m", "sk_nouvelle_3m"]),
            "Q2 Norvège sans (validation 01-06/2024)": auc(norvege, base, "validation"),
            "Q2 Norvège avec (validation 01-06/2024)": auc(norvege, base + ["no_nouvelle_3m", "no_couvert"], "validation")}


def nouvelles_penuries(k=12, publie=True):
    """La question difficile : sur les seules substances calmes, quels signaux annoncent une rupture ? Taux de base,
    puis apport de chaque signal (régression logistique, entraînement → test 2025 ; PR-AUC à comparer au taux de
    base, AUC à 0,5). `publie=True` : « calme » défini avec ce qui est publié à t (`calme_pub_*`), utilisable en
    production ; `publie=False` : avec les vraies dates des signalements (protocole d'origine)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t = transformer(pd.read_parquet(PANEL))
    marque = "_pub" if publie else ""
    t = t[(t[f"calme{marque}_{k}m"] == 1) & (t["jeu"].isin(["entrainement", "test"]))].copy()
    cible = f"cible_nouvelle{marque}_{k}m"
    europe = ["it_affichee_3m", "it_couvert", "se_nouvelle_3m", "cz_nouvelle_3m", "sk_nouvelle_3m"]
    base = BASE
    entrainement, test = t[t["jeu"] == "entrainement"], t[t["jeu"] == "test"]

    def evaluer(colonnes):
        modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(entrainement[colonnes], entrainement[cible])
        prob = modele.predict_proba(test[colonnes])[:, 1]
        return float(roc_auc_score(test[cible], prob)), float(average_precision_score(test[cible], prob))

    resultat = {"lignes_test": len(test), "positives_test": int(test[cible].sum()), "taux_test": float(test[cible].mean()),
                "modeles": {"base": evaluer(base), "base + marché": evaluer(base + MARCHE),
                            "base + Q1 (part de la classe)": evaluer(base + ["fr_part_classe_3m", "classe_taille"]),
                            "base + Italie": evaluer(base + ["it_affichee_3m", "it_couvert"]),
                            "base + Suède": evaluer(base + ["se_nouvelle_3m"]),
                            "base + Tchéquie": evaluer(base + ["cz_nouvelle_3m"]),
                            "base + Slovaquie": evaluer(base + ["sk_nouvelle_3m"]),
                            "base + tous les pays": evaluer(base + europe),
                            "base + tous les pays + marché + Q1": evaluer(base + europe + MARCHE + ["fr_part_classe_3m", "classe_taille"])},
                "seuls": {}}
    for c in ["sig_cumul", "conso", "fr_affichee_3m", "fr_autres_classe_3m"] + europe[:1] + europe[2:]:
        if test[c].nunique() > 1:
            resultat["seuls"][c] = float(roc_auc_score(test[cible], test[c]))
    return resultat


def pct(x):
    return f"{100 * x:.1f} %"


def main():
    r = calculer()
    print(f"panel_fr : {r['substances']} substances × {r['mois']} mois = {r['lignes']:,} lignes, "
          f"{r['positives']:,} positives ({pct(r['taux'])})".replace(",", " "))
    for jeu, d in r["jeux"].items():
        print(f"  {jeu:13} {d['lignes']:>7,} lignes, {d['positives']:>6,} positives ({pct(d['taux'])})".replace(",", " "))
    for nom, d in r["expositions"].items():
        print(f"{nom} : {d['mois_couverts']} mois, {d['lignes']:,} lignes ; exposées {pct(d['part_exposee'])} ; "
              f"positives {pct(d['positives_si_exposee'])} si oui, {pct(d['positives_sinon'])} sinon".replace(",", " "))
    print("\nSignaux contrôlés (régression logistique, test 2025 sauf mention) :")
    for nom, d in facteurs().items():
        print(f"  {nom:40} AUC {d['auc']:.3f}  PR-AUC {d['pr_auc']:.3f}")
    for publie in (True, False):
        n = nouvelles_penuries(12, publie)
        definition = "calme défini avec ce qui est publié à t" if publie else "calme défini avec les vraies dates (non publiées)"
        print(f"\nNouvelles pénuries ({definition}), test 2025 : {n['lignes_test']} lignes, "
              f"{n['positives_test']} positives, taux de base {pct(n['taux_test'])} (= PR-AUC du hasard)")
        for nom, (a, pr) in n["modeles"].items():
            print(f"  {nom:36} AUC {a:.3f}  PR-AUC {pr:.3f}")
        print("  variables seules (AUC) : " + ", ".join(f"{c} {v:.3f}" for c, v in n["seuls"].items()))


if __name__ == "__main__":
    main()
