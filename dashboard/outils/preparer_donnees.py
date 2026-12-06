"""Prépare les tables du dashboard à partir du dataset (toutes les sources, une par pays).

Sources :
- France : les signalements des laboratoires à l'ANSM (dataset/data/clean/ansm_signalements.parquet), 2019-2025.
  C'est l'historique officiel complet ; la page publique de l'ANSM, bien plus partielle, n'est pas utilisée.
- Suède, Tchéquie, Slovaquie, Norvège, Italie, Allemagne : épisodes de pénurie (donnees/episodes.parquet).

On compte des SUBSTANCES (code ATC5), pas des présentations : un même médicament déclaré en plusieurs dosages
compterait plusieurs fois et gonflerait les pays qui déclarent chaque dosage (Suède : 2,3 épisodes par substance en
2021, 3,9 en 2023).

Sorties (donnees/) :
- debuts.parquet : (pays, mois, atc5) = une pénurie commence ce mois-là pour cette substance (épisodes déjà en cours
  à la première observation exclus ; épisodes sans ATC5, 3 à 11 % selon le pays, ignorés).
- stock_pays_mois.parquet : (pays, mois, substances) = substances en pénurie ce mois-là (France : fin estimée à 4 mois
  après le signalement, la durée médiane observée étant de 110 jours).
- libelles_atc.parquet, signalements_fr.parquet : noms des classes, signalements français pour la vue laboratoires.
"""
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parents[1]   # dossier dashboard/
DONNEES = ICI / "donnees"
CLEAN = ICI.parent / "dataset" / "data" / "clean"
MOIS = pd.date_range("2019-01-01", "2025-12-01", freq="MS")

e = pd.read_parquet(DONNEES / "episodes.parquet")
e = e[(e["type_episode"] == "penurie") & e["atc5"].notna()]
e = e[e["pays"].astype(str) != "FR"]

# --- débuts de pénurie ---
d = e[~e["censure_gauche"]].copy()
d["mois"] = d["debut"].dt.to_period("M").dt.to_timestamp()
debuts = d[["pays", "mois", "atc5"]].astype({"pays": str}).drop_duplicates()
sg = pd.read_parquet(CLEAN / "ansm_signalements.parquet")
sg = sg[sg["atc5"].notna()].copy()
sg["mois"] = sg["date_signalement"].dt.to_period("M").dt.to_timestamp()
fr = sg[["mois", "atc5"]].drop_duplicates().assign(pays="FR")
debuts = pd.concat([debuts, fr[["pays", "mois", "atc5"]]])
debuts = debuts[debuts["mois"].between(MOIS[0], MOIS[-1])]
debuts.to_parquet(DONNEES / "debuts.parquet", index=False)

# --- stock : substances en pénurie à chaque mois ---
lignes = []
for pays, g in e.groupby(e["pays"].astype(str)):
    for m in MOIS:
        actifs = g[(g["debut"] <= m + pd.offsets.MonthEnd(0)) & (g["fin"].isna() | (g["fin"] >= m))]
        lignes.append((pays, m, actifs["atc5"].nunique()))
# France : les signalements n'ont pas de date de fin. Quand une fiche ANSM de la même substance couvre le
# signalement (début − 30 j ≤ signalement ≤ fin), on prend ses VRAIES dates de début et de fin ; sinon, la
# substance est supposée en pénurie 4 mois après le signalement (durée médiane observée : 110 jours).
page = pd.read_parquet(DONNEES / "episodes.parquet")
page = page[(page["pays"].astype(str) == "FR") & (page["type_episode"] == "penurie") & page["atc5"].notna()]
page = page.assign(fin=page["fin"].fillna(MOIS[-1] + pd.offsets.MonthEnd(0)))
appariés = sg[["atc5", "date_signalement"]].merge(page[["atc5", "debut", "fin"]], on="atc5")
couvert = appariés[(appariés["date_signalement"] >= appariés["debut"] - pd.Timedelta(days=30))
                   & (appariés["date_signalement"] <= appariés["fin"])]
sans_fiche = sg[~sg.set_index(["atc5", "date_signalement"]).index.isin(
    pd.MultiIndex.from_frame(couvert[["atc5", "date_signalement"]]))]
intervalles = pd.concat([
    page[["atc5", "debut", "fin"]],
    sans_fiche.assign(debut=sans_fiche["date_signalement"],
                      fin=sans_fiche["mois"] + pd.DateOffset(months=4) - pd.Timedelta(days=1))[["atc5", "debut", "fin"]],
])
print(f"France : {1 - len(sans_fiche) / len(sg):.0%} des signalements ont une fiche ANSM (vraie fin), le reste : 4 mois estimés")
for m in MOIS:
    actifs = intervalles[(intervalles["debut"] <= m + pd.offsets.MonthEnd(0)) & (intervalles["fin"] >= m)]
    lignes.append(("FR", m, actifs["atc5"].nunique()))
pd.DataFrame(lignes, columns=["pays", "mois", "substances"]).to_parquet(DONNEES / "stock_pays_mois.parquet", index=False)

# --- libellés et signalements français ---
sub = pd.read_parquet(DONNEES / "substances.parquet")[["atc5", "atc2", "libelle_atc2", "libelle_atc5"]]
sub.drop_duplicates("atc5").to_parquet(DONNEES / "libelles_atc.parquet", index=False)
sg[["date_signalement", "laboratoire_norm", "laboratoire", "atc5", "medicament"]].to_parquet(
    DONNEES / "signalements_fr.parquet", index=False)
print(debuts.groupby("pays").size().to_dict())
print(debuts.groupby(["pays", debuts["mois"].dt.year]).atc5.size().unstack().to_string())

# --- durées des pénuries terminées (toutes sources à épisodes, France : page ANSM) ---
ep = pd.read_parquet(DONNEES / "episodes.parquet")
ep = ep[(ep["type_episode"] == "penurie") & ep["fin"].notna() & ~ep["censure_droite"] & ~ep["censure_gauche"]
        & ep["duree_j"].notna()]
ep[["pays", "debut", "fin", "duree_j", "atc5", "cause"]].astype({"pays": str, "cause": str}).to_parquet(DONNEES / "durees.parquet", index=False)

# --- clôtures groupées : jours où au moins 40 épisodes d'un même pays se terminent (photo d'archive ou nettoyage de liste) ---
tous = pd.read_parquet(DONNEES / "episodes.parquet")
tous = tous[(tous["type_episode"] == "penurie") & tous["fin"].notna()]
jours = tous.assign(jour=tous["fin"].dt.normalize()).groupby([tous["pays"].astype(str), "jour"]).size()
jours[jours >= 40].rename("n").reset_index().to_parquet(DONNEES / "clotures_groupees.parquet", index=False)

# --- tableau par substance (volume vendu, signalements, pays touchés) pour l'analyse à deux variables ---
colonnes = ["atc5", "libelle_atc5", "libelle_atc3", "boites_2024", "nb_presentations", "nb_signalements",
            "nb_pays_touches", "duree_mediane_j", "ue_critique"]
sv = pd.read_parquet(DONNEES / "substances.parquet")[colonnes].drop_duplicates("atc5")
# nombre de mois (tous pays confondus) où une nouvelle pénurie démarre pour la substance
sv["nb_mois_penurie"] = sv["atc5"].map(debuts.groupby("atc5").size()).fillna(0)
# détection d'anomalies à plusieurs variables (forêt d'isolement, cours EDA diapos 80-84), sur les substances vendues
import numpy as np
from sklearn.ensemble import IsolationForest
ok = (sv["boites_2024"] > 0) & sv["nb_signalements"].notna() & sv["nb_presentations"].notna()
X = pd.DataFrame({"boites": np.log10(sv.loc[ok, "boites_2024"]), "presentations": np.log1p(sv.loc[ok, "nb_presentations"]),
                  "signalements": np.log1p(sv.loc[ok, "nb_signalements"]), "pays": sv.loc[ok, "nb_pays_touches"],
                  "duree": np.log1p(sv.loc[ok, "duree_mediane_j"].fillna(sv["duree_mediane_j"].median()))})
foret = IsolationForest(n_estimators=300, random_state=0, contamination=0.02).fit(X)
sv.loc[ok, "score_anomalie"] = -foret.score_samples(X)
sv["atypique"] = False
sv.loc[ok, "atypique"] = foret.predict(X) == -1
sv.to_parquet(DONNEES / "substances_vue.parquet", index=False)

# --- structure du jeu de données (cours EDA : dataframes, jointures, taille, types de variables) ---
import json
TABLES = [
    ("clean/shortage_events", "Épisodes de pénurie (7 pays)", "un épisode de pénurie d'une présentation dans un pays", "pays, id_episode ; atc5"),
    ("clean/ansm_signalements", "Signalements ANSM (France)", "un signalement de rupture ou de risque par un laboratoire", "cis, cip13, atc5"),
    ("clean/ansm_declarations", "Déclarations ANSM (gravité, cause)", "une déclaration avec sa gravité et sa cause", "cis, atc5"),
    ("clean/bdpm_specialites", "Médicaments commercialisés (BDPM)", "un médicament (code CIS)", "cis"),
    ("clean/bdpm_presentations", "Présentations (BDPM)", "une boîte vendue (code CIP13)", "cip13 ; cis"),
    ("clean/consommation", "Ventes remboursées (Assurance maladie)", "une substance une année", "atc5, annee"),
    ("clean/atc", "Classification ATC (OMS)", "un code de substance et ses classes", "atc5"),
    ("final/panel_fr", "Panel d'apprentissage (France)", "une substance un mois", "atc5, mois"),
]
infos = []
for chemin, nom, ligne, cles in TABLES:
    t = pd.read_parquet(ICI.parent / "dataset" / "data" / f"{chemin}.parquet")
    types = {"nombres": 0, "catégories / texte": 0, "dates": 0, "oui / non": 0}
    for c in t.columns:
        k = t[c].dtype
        types["dates" if pd.api.types.is_datetime64_any_dtype(k) else "oui / non" if pd.api.types.is_bool_dtype(k)
              else "nombres" if pd.api.types.is_numeric_dtype(k) else "catégories / texte"] += 1
    infos.append({"table": chemin.split("/")[1], "nom": nom, "ligne": ligne, "cles": cles, "lignes": len(t),
                  "colonnes": t.shape[1], "manquants": round(float(t.isna().mean().mean()) * 100, 1), "types": types})
json.dump(infos, open(DONNEES / "structure.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# --- profil des tables (onglet Vue d'ensemble) : vides réels et vides structurels, voir profil_tables.py ---
from profil_tables import ecrire_profils

ecrire_profils()
