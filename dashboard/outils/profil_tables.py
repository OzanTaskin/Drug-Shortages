"""Profil des tables (onglet Vue d'ensemble, carte « Ce qui manque ») → donnees/profil.json.

Une case vide n'a pas toujours le même sens. Souvent, le champ n'existe pas pour cette ligne : le pays ne le publie
pas (la gravité n'existe qu'en France), ou il n'a de sens que pour une partie des lignes (pas de date de fin pour une
pénurie en cours). Ces vides-là sont structurels : on les sépare des vrais manques, mesurés seulement sur les lignes
où le champ existe.

Lancer seul : `python outils/profil_tables.py` (relit les tables du dataset, n'écrit que profil.json).
"""
import json
from pathlib import Path

import pandas as pd

ICI = Path(__file__).resolve().parents[1]   # dossier dashboard/
DONNEES = ICI / "donnees"
DATA = ICI.parent / "dataset" / "data"
NOMS = {"FR": "France", "IT": "Italie", "DE": "Allemagne", "NO": "Norvège", "SE": "Suède", "CZ": "Tchéquie",
        "SK": "Slovaquie"}
SEUIL_PUBLIE = 0.01  # un pays « publie » un champ s'il le remplit pour au moins 1 % de ses lignes

PROFILS = [("clean/shortage_events", "Épisodes de pénurie (7 pays)"),
           ("clean/ansm_signalements", "Signalements ANSM (France)"),
           ("clean/ansm_declarations", "Déclarations ANSM (gravité, cause)"),
           ("clean/consommation", "Ventes remboursées (France)"),
           ("clean/bdpm_presentations", "Présentations commercialisées (BDPM)"),
           ("final/panel_fr", "Panel d'apprentissage (substance × mois)")]

# Champs qui n'ont de sens que pour une partie des lignes : (libellé, masque des lignes concernées)
CONDITIONS = {
    "shortage_events": {
        "age_j": ("pénuries en cours seulement", lambda t: t["en_cours"].fillna(False).astype(bool)),
        "fin": ("pénuries terminées seulement", lambda t: ~t["en_cours"].fillna(False).astype(bool)),
        "fin_connue_le": ("pénuries terminées seulement", lambda t: ~t["en_cours"].fillna(False).astype(bool)),
        "duree_j": ("pénuries terminées seulement", lambda t: ~t["en_cours"].fillna(False).astype(bool)),
    },
    "bdpm_presentations": {
        "prix_hors_honoraires": ("boîtes remboursées seulement", lambda t: t["taux_remboursement"].notna()),
        "prix_avec_honoraires": ("boîtes remboursées seulement", lambda t: t["taux_remboursement"].notna()),
        "honoraires": ("boîtes remboursées seulement", lambda t: t["taux_remboursement"].notna()),
        "taux_remboursement": ("boîtes non remboursées : vide normal", lambda t: pd.Series(False, t.index)),
        "indications_remboursement": ("remboursement sous conditions seulement", lambda t: pd.Series(False, t.index)),
    },
}


def resume_colonne(c):
    k = c.dtype
    if pd.api.types.is_bool_dtype(k):
        return "oui / non", f"{100 * c.mean():.0f} % oui" if c.notna().any() else "—"
    if pd.api.types.is_datetime64_any_dtype(k):
        return "date", f"{c.min():%m/%Y} → {c.max():%m/%Y}" if c.notna().any() else "—"
    if pd.api.types.is_numeric_dtype(k):
        if not c.notna().any():
            return "numérique", "—"
        f = lambda x: f"{x:,.0f}".replace(",", " ") if abs(x) >= 100 else f"{x:.2g}"
        return "numérique", f"{f(c.min())} / {f(c.mean())} / {f(c.max())}"
    return "texte", f"{c.nunique():,} catégories".replace(",", " ")


def pays_publiant(t, col):
    """Pays qui remplissent le champ (None si la table n'a pas de colonne pays)."""
    if "pays" not in t.columns:
        return None
    rempli = t[col].notna().groupby(t["pays"].astype(str)).mean()
    return sorted(rempli[rempli >= SEUIL_PUBLIE].index)


def portee(t, table, col):
    """(masque des lignes où le champ existe, explication des vides structurels ou "")."""
    tous = sorted(t["pays"].astype(str).unique()) if "pays" in t.columns else []
    publiant = pays_publiant(t, col)
    masque, textes = pd.Series(True, t.index), []
    if publiant is not None and len(publiant) < len(tous):
        masque &= t["pays"].astype(str).isin(publiant)
        textes.append(" et ".join(NOMS[p] for p in publiant) + " seulement" if len(publiant) <= 2
                      else f"publié par {len(publiant)} pays sur {len(tous)}")
    if col in CONDITIONS.get(table, {}):
        texte, condition = CONDITIONS[table][col]
        masque &= condition(t)
        textes.append(texte)
    return masque, " · ".join(textes)


def profil(chemin, nom):
    t = pd.read_parquet(DATA / f"{chemin}.parquet")
    table = chemin.split("/")[1]
    colonnes, vides_reels, cases_reelles = [], 0, 0
    for col in t.columns:
        type_, resume = resume_colonne(t[col])
        masque, sens = portee(t, table, col)
        vides = int(t.loc[masque, col].isna().sum())
        vides_reels, cases_reelles = vides_reels + vides, cases_reelles + int(masque.sum())
        colonnes.append({"colonne": col, "type": type_, "resume": resume,
                         "manquant": round(float(t[col].isna().mean()) * 100, 1),
                         "manquant_reel": round(100 * vides / masque.sum(), 1) if masque.any() else 0.0,
                         "structurel": sens})
    # Dates incohérentes repérées au nettoyage (colonne anomalie_date) : comptées, jamais corrigées en silence
    anomalies = (t["anomalie_date"].value_counts().drop("aucune", errors="ignore").astype(int).to_dict()
                 if "anomalie_date" in t.columns else {})
    # Lignes écartées avant le dashboard (doublons repérés, historique allemand partiel) : du brut aux épisodes
    ecartes = ({"doublons": int(t["doublon"].sum()),
                "historique_partiel": int((~t["doublon"] & t["historique_partiel"]).sum())}
               if {"doublon", "historique_partiel"} <= set(t.columns) else {})
    return {"table": table, "nom": nom, "lignes": len(t), "colonnes": t.shape[1], "anomalies_dates": anomalies,
            "ecartes": ecartes,
            "manquants": int(t.isna().sum().sum()), "part_manquants": round(float(t.isna().mean().mean()) * 100, 1),
            "part_manquants_reels": round(100 * vides_reels / max(cases_reelles, 1), 1),
            "part_vrais_manques_total": round(100 * vides_reels / max(t.size, 1), 2),
            "doublons": int(t.astype(str).duplicated().sum()), "profil": colonnes}


def ecrire_profils():
    profils = [profil(chemin, nom) for chemin, nom in PROFILS]
    json.dump(profils, open(DONNEES / "profil.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({p["table"]: (p["lignes"], p["part_manquants"], p["part_manquants_reels"]) for p in profils})


if __name__ == "__main__":
    ecrire_profils()
