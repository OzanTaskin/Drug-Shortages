"""France — Medic'AM (Assurance Maladie) → `consommation_mensuelle`, `medicam_non_classe`,
`medicam_reconciliation`.

Chaque fichier semestriel donne, pour chaque présentation (CIP13) et chaque mois, la base de
remboursement, le nombre de boîtes et le montant remboursés (« tous prescripteurs », ville : les
médicaments délivrés à l'hôpital ne sont pas inclus). On agrège au grain du panel, la substance
(ATC5) et le mois, comme `consommation` (Open Medic) l'est par année.

Tables produites :
- consommation_mensuelle  une ligne par ATC5 × mois : boîtes, montant, base, nb de présentations vendues
- consommation_cip_mensuelle  une ligne par présentation (CIP13) × mois, avec son médicament (CIS), son groupe
                          générique (BDPM) et la date de mise en ligne du semestre : sert à la question de la diffusion
                          entre produits substituables (le panel reste au grain de la substance)
- medicam_non_classe      par mois : boîtes dont le code ATC n'a pas 7 caractères (non rattachables)
- medicam_reconciliation  par année : boîtes du fichier annuel et somme des 12 mois (contrôle)

Les fichiers « annuel » ne servent qu'au contrôle : les ajouter aux semestres compterait deux fois.
Medic'AM est exprimé en date de remboursement, pas de délivrance.
"""
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .commun import CLEAN, RAW, enregistrer

ATC5 = r"[A-Z]\d{2}[A-Z]{2}\d{2}"
# Dates officielles de mise en ligne de chaque semestre (page Medic'AM de l'Assurance Maladie, date de création ou de
# dernière mise à jour, relevées le 24/11/2026), indexées par le dernier mois du semestre. Pour les autres semestres,
# la règle documentée s'applique : premier semestre en ligne fin août, second fin février de l'année suivante.
PUBLICATION_MEDICAM = {"2019-06": "2019-08-01", "2019-12": "2020-02-01", "2020-06": "2020-08-01", "2020-12": "2021-02-01",
                       "2021-06": "2021-08-05", "2021-12": "2022-02-04", "2022-06": "2022-09-29", "2022-12": "2023-02-23",
                       "2023-06": "2023-08-17", "2023-12": "2024-03-04", "2024-06": "2024-08-29", "2024-12": "2025-02-28"}


def publication_semestre(fin):
    """(date de mise en ligne, officielle ?) du semestre qui finit au mois `fin` (Period mensuelle)."""
    if str(fin) in PUBLICATION_MEDICAM:
        return pd.Timestamp(PUBLICATION_MEDICAM[str(fin)]), True
    regle = pd.Timestamp(f"{fin.year}-08-31") if fin.month == 6 else pd.Timestamp(f"{fin.year + 1}-02-28")
    return regle, False


def references_produits():
    """CIP13 → CIS (BDPM du jour, puis historisée) et CIS → groupe générique et type (BDPM du jour, puis historisée)."""
    actuelles = pd.read_parquet(CLEAN / "bdpm_presentations.parquet")[["cip13", "cis"]].dropna().drop_duplicates("cip13")
    historique = (pd.read_parquet(CLEAN / "bdpm_presentations_historique.parquet").sort_values("valid_from")
                  .drop_duplicates("cip13", keep="last")[["cip13", "cis"]])
    cis = actuelles.set_index("cip13")["cis"].combine_first(historique.set_index("cip13")["cis"])
    groupes = pd.read_parquet(CLEAN / "bdpm_generiques.parquet").sort_values(["cis", "numero_tri"]).drop_duplicates("cis")
    anciens = (pd.read_parquet(CLEAN / "bdpm_generiques_historique.parquet").sort_values("valid_from")
               .drop_duplicates("cis", keep="last"))
    groupe = groupes.set_index("cis")[["groupe_generique", "type_generique"]].combine_first(
        anciens.set_index("cis")[["groupe_generique", "type_generique"]])
    return cis, groupe


def table_par_presentation(classees):
    """Une ligne par CIP13 × mois vendue (boîtes non nulles), avec CIS, groupe générique et date de mise en ligne."""
    lignes = (classees[classees["boites"].fillna(0) != 0]
              .groupby(["cip13", "mois"], as_index=False)
              .agg(atc5=("atc5", "first"), boites=("boites", "sum"), montant_rembourse=("montant", "sum"),
                   base_remboursement=("base", "sum")))
    cis, groupe = references_produits()
    lignes["cis"] = lignes["cip13"].map(cis)
    lignes = lignes.join(groupe, on="cis")
    periode = lignes["mois"].dt.to_period("M")
    fin = periode.map(lambda p: pd.Period(f"{p.year}-{6 if p.month <= 6 else 12:02d}", "M"))
    publications = {f: publication_semestre(f) for f in fin.unique()}
    lignes["semestre"] = fin.map(lambda f: f"{f.year}S{1 if f.month == 6 else 2}")
    lignes["publication"] = fin.map(lambda f: publications[f][0])
    lignes["publication_officielle"] = fin.map(lambda f: publications[f][1])
    lignes["boites"] = lignes["boites"].round().astype("int64")
    lignes["montant_rembourse"] = lignes["montant_rembourse"].round(2)
    lignes["base_remboursement"] = lignes["base_remboursement"].round(2)
    lignes["type_generique"] = lignes["type_generique"].astype("category")
    colonnes = ["cip13", "cis", "atc5", "groupe_generique", "type_generique", "mois", "semestre", "boites",
                "montant_rembourse", "base_remboursement", "publication", "publication_officielle"]
    return lignes[colonnes].sort_values(["cip13", "mois"], ignore_index=True)


def controler_presentations(table, agregee):
    def verifier(nom, reussi, detail):
        if not reussi:
            raise SystemExit(f"Contrôle en échec : {nom} — {detail}")
        print(f"  ✓ {nom}")

    verifier("grain consommation_cip_mensuelle (cip13, mois)", not table.duplicated(["cip13", "mois"]).any(), "doublons")
    total_cip = table.groupby(["atc5", "mois"])["boites"].sum()
    total_atc = agregee.set_index(["atc5", "mois"])["boites"]
    ecart = (total_cip.reindex(total_atc.index).fillna(0) - total_atc).abs().max()
    verifier("somme des présentations = consommation_mensuelle (boîtes, à l'arrondi près)", ecart <= 1, f"écart max {ecart}")
    fin = table.groupby("semestre")["mois"].transform("max") + pd.offsets.MonthEnd(0)
    verifier("publication après la fin de son semestre", (table["publication"] > fin).all(), "publication trop tôt")
    for nom, colonne, seuil in (("CIS", "cis", 0.97), ("groupe générique", "groupe_generique", 0.0)):
        part = table.loc[table["mois"] >= "2019-01-01", colonne].notna().mean()
        poids = table.loc[table["mois"] >= "2019-01-01"].assign(ok=lambda t: t[colonne].notna())
        part_boites = poids.loc[poids["ok"], "boites"].sum() / poids["boites"].sum()
        verifier(f"part des lignes 2019+ avec {nom} : {part:.1%} ({part_boites:.1%} des boîtes, seuil {seuil:.0%})",
                 part >= seuil, f"{part:.1%}")


def lire_fichier(chemin):
    """Une feuille « tous prescripteurs » → (une ligne par CIP13 × mois, nom de la période)."""
    if zipfile.is_zipfile(chemin):
        with zipfile.ZipFile(chemin) as archive:
            classeur = next(i for i in archive.infolist() if i.filename.lower().endswith((".xls", ".xlsx")))
            contenu = archive.read(classeur)
    else:  # classeur Excel livré sans archive (2019 annuel)
        contenu = chemin.read_bytes()
    excel = pd.ExcelFile(io.BytesIO(contenu))
    feuille = next(s for s in excel.sheet_names if "tous" in s.lower())
    table = excel.parse(feuille, dtype=object)
    table.columns = [re.sub(r"\s+", " ", str(c)).strip().lower() for c in table.columns]
    # Les en-têtes mensuels : « nombre de boites remboursées 2026-01 » ; annuels : « ... 2024 ».
    # Le fichier 2017 S2 nomme ses colonnes « Code » au lieu de « Code ATC » : l'ATC est toujours la 6e.
    colonne_atc = "code atc" if "code atc" in table.columns else table.columns[5]
    mesures = {"nombre de boites remboursées": "boites", "montant remboursé": "montant",
               "base de remboursement": "base"}
    morceaux = []
    for colonne in table.columns:
        for debut, nom in mesures.items():
            if colonne.startswith(debut):
                periode = colonne[len(debut):].strip()
                morceaux.append(pd.DataFrame({"cip13": table["cip13"], "atc5": table[colonne_atc],
                                              "periode": periode, "mesure": nom,
                                              "valeur": pd.to_numeric(table[colonne], errors="coerce")}))
    longue = pd.concat(morceaux, ignore_index=True)
    longue["cip13"] = longue["cip13"].astype(str).str.strip()
    longue["atc5"] = longue["atc5"].astype(str).str.strip().str.upper()
    larges = longue.pivot_table(index=["cip13", "atc5", "periode"], columns="mesure", values="valeur",
                                aggfunc="sum").reset_index()
    return chemin.stem.replace("MEDICAM_", ""), larges


def construire():
    fichiers = sorted((RAW / "medicam").glob("MEDICAM_*.*"))
    mensuels = [f for f in fichiers if "annuel" not in f.name]
    annuels = [f for f in fichiers if "annuel" in f.name]
    with ProcessPoolExecutor() as executeur:
        lus_mensuels = list(executeur.map(lire_fichier, mensuels))
        lus_annuels = list(executeur.map(lire_fichier, annuels))

    mois = pd.concat([t for _, t in lus_mensuels], ignore_index=True)
    mois["mois"] = pd.to_datetime(mois.pop("periode"), format="%Y-%m")
    mois["classe"] = mois["atc5"].str.fullmatch(ATC5)

    # Boîtes qu'on ne peut rattacher à aucune substance : mesurées, pas cachées.
    totaux = mois.groupby("mois").agg(boites_total=("boites", "sum"))
    non_classees = mois[~mois["classe"]].groupby("mois")["boites"].sum().rename("boites_non_classees")
    non_classe = totaux.join(non_classees).fillna(0).reset_index()
    enregistrer(non_classe, "medicam_non_classe")

    classees = mois[mois["classe"]]
    table = (classees.groupby(["atc5", "mois"], as_index=False)
             .agg(boites=("boites", "sum"), montant_rembourse=("montant", "sum"),
                  base_remboursement=("base", "sum"),
                  nb_presentations_vendues=("boites", lambda s: int((s > 0).sum()))))
    table["boites"] = table["boites"].round().astype("int64")
    table["montant_rembourse"] = table["montant_rembourse"].round(2)
    table["base_remboursement"] = table["base_remboursement"].round(2)
    enregistrer(table.sort_values(["atc5", "mois"]), "consommation_mensuelle")

    # Même source au grain de la présentation : la diffusion entre produits se lit à ce niveau.
    presentations = table_par_presentation(classees)
    # 1,7 million de lignes : compression forte ; table locale, non versionnée (voir .gitignore), régénérée en 35 s.
    enregistrer(presentations, "consommation_cip_mensuelle", compression="zstd")
    controler_presentations(presentations, table)

    # Réconciliation avec les fichiers annuels (même champ, autre découpage dans le temps).
    annee_mensuel = mois.assign(annee=mois["mois"].dt.year).groupby("annee")["boites"].sum()
    lignes = []
    for nom, table_annuelle in lus_annuels:
        annee = int(nom[:4])
        annuel = table_annuelle["boites"].sum()
        lignes.append({"annee": annee, "boites_annuel": round(float(annuel)),
                       "boites_mensuel": round(float(annee_mensuel.get(annee, 0))),
                       "mois_presents": int(mois.loc[mois["mois"].dt.year == annee, "mois"].nunique())})
    enregistrer(pd.DataFrame(lignes).sort_values("annee"), "medicam_reconciliation")
