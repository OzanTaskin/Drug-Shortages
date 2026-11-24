"""Table `ansm_declarations` : les déclarations de rupture et de risque de rupture de data.ansm (05/2021 → 12/2024).

Source : `data/raw/data_ansm/2026-03-02_historique-ruptures-2026.xlsx` (collecte : `collecte/data_ansm.py`).
Une ligne par déclaration d'un médicament (code CIS), avec sa date, sa classification (« rupture » avérée ou
« risque » de rupture) et la ou les causes déclarées par le laboratoire.

Ce que la table ajoute aux signalements annuels (`ansm_signalements`) :
- la **gravité** : rupture avérée ou simple risque ;
- la **cause** déclarée, regroupée en 8 familles (colonnes booléennes `cause_*`, une déclaration peut en citer
  plusieurs) ;
- le code CIS pour toutes les déclarations, y compris avant 2022.

Date de connaissance : `publication` = 03/03/2026, mise en ligne de la page (le classeur est daté du 02/03, jour de
sa transmission par l'ANSM). La table ne doit jamais servir de
variable d'entrée à une date antérieure (règle de temps du panel) ; elle sert de cible de gravité et à décrire
les causes. Les 190 déclarations répétées à l'identique (même CIS, date, cause, classification) sont repérées
par `doublon`, pas supprimées.
"""
import pandas as pd

from .commun import CLEAN, RAW, enregistrer

FICHIER = RAW / "data_ansm" / "2026-03-02_historique-ruptures-2026.xlsx"
PUBLICATION = pd.Timestamp("2026-03-03")  # mise en ligne de la page (le 02/03 est la date de transmission)

# Familles de causes : motif (texte exact de data.ansm, sans accent ni casse) → famille.
FAMILLES = {
    "production": ["capacité de production insuffisante", "transfert de site"],
    "demande": ["augmentation du volume de vente"],
    "approvisionnement": ["défaut d'approvisionnement en matière première",
                          "défaut d'approvisionnement en article de conditionnement"],
    "qualite": ["problème qualité"],
    "reglementaire": ["difficulté réglementaire", "stock inférieur au stock défini"],
    "logistique": ["problème de transport/logistique"],
    "arret": ["arrêt de commercialisation"],
    "autre": ["autre"],
}
COLONNES = ["cis", "atc5", "medicament", "date_declaration", "annee", "classification", "cause",
            *[f"cause_{f}" for f in FAMILLES], "famille_cause", "nb_causes", "publication", "doublon"]


def correspondance_cis_atc5():
    """CIS → ATC5 : BDPM du jour (`produits`), puis présentations historisées rapprochées par CIP13 (Open Medic),
    pour les médicaments retirés depuis. Même règle que le panel (`panel.correspondance_cis_atc5`)."""
    produits = pd.read_parquet(CLEAN / "produits.parquet").dropna(subset=["atc5"]).set_index("cis")["atc5"]
    cip_atc = pd.read_parquet(CLEAN / "cip_atc.parquet")
    presentations = pd.read_parquet(CLEAN / "bdpm_presentations_historique.parquet")
    par_cip = (presentations.merge(cip_atc[cip_atc["atc5"].str.len() == 7][["cip13", "atc5"]], on="cip13")
               .groupby(["cis", "atc5"]).size().rename("n").reset_index().sort_values(["cis", "n"], ascending=[True, False])
               .drop_duplicates("cis").set_index("cis")["atc5"])
    return produits.combine_first(par_cip)


def construire():
    brut = pd.read_excel(FICHIER)
    table = pd.DataFrame({
        "cis": brut["cis"].astype("Int64").astype(str),
        "medicament": brut["name"].astype(str).str.strip(),
        "date_declaration": pd.to_datetime(brut["date"]).dt.normalize(),
        "classification": brut["classification"].str.strip().str.lower(),
        "cause": brut["cause"].fillna("Autre").str.strip(),
    })
    table["annee"] = table["date_declaration"].dt.year.astype("int16")
    table["atc5"] = table["cis"].map(correspondance_cis_atc5())
    causes = table["cause"].str.lower().str.split(", ")
    for famille, motifs in FAMILLES.items():
        table[f"cause_{famille}"] = causes.apply(lambda liste: any(m.startswith(tuple(motifs)) for m in liste))
    drapeaux = table[[f"cause_{f}" for f in FAMILLES]]
    table["nb_causes"] = drapeaux.sum(axis=1).astype("int8")
    # Famille principale : la première citée qui n'est pas « autre » (l'ordre de FAMILLES fait foi).
    table["famille_cause"] = drapeaux.idxmax(axis=1).str.removeprefix("cause_").where(table["nb_causes"] > 0)
    table["classification"] = pd.Categorical(table["classification"], categories=["rupture", "risque"])
    table["famille_cause"] = pd.Categorical(table["famille_cause"], categories=list(FAMILLES))
    table["publication"] = PUBLICATION
    table["doublon"] = table.duplicated(["cis", "date_declaration", "cause", "classification"])
    table = table[COLONNES].sort_values(["date_declaration", "cis"], ignore_index=True)
    enregistrer(table, "ansm_declarations")
    controler(table)


def controler(table):
    def verifier(nom, reussi, detail):
        if not reussi:
            raise SystemExit(f"Contrôle en échec : {nom} — {detail}")
        print(f"  ✓ {nom}")

    verifier("une classification connue (rupture / risque) par déclaration", table["classification"].notna().all(),
             f"{table['classification'].isna().sum()} vides")
    verifier("dates de déclaration dans 05/2021 → 12/2024",
             table["date_declaration"].between("2021-05-01", "2024-12-31").all(), "date hors période")
    verifier("publication postérieure à toutes les déclarations", (table["publication"] > table["date_declaration"]).all(), "écart")
    verifier("chaque déclaration a au moins une famille de cause", (table["nb_causes"] >= 1).all(),
             f"{(table['nb_causes'] == 0).sum()} sans famille")
    part = table["atc5"].isna().mean()
    verifier(f"part sans ATC5 : {part:.1%} (seuil 5 %)", part <= 0.05, f"{part:.1%}")
    mauvais = table["atc5"].dropna()[lambda s: ~s.str.fullmatch(r"[A-Z]\d{2}[A-Z]{2}\d{2}")]
    verifier("ATC5 valides", mauvais.empty, f"{sorted(set(mauvais))[:5]}")
    # Recoupement avec les signalements annuels (information, pas un contrôle bloquant : les deux sources n'ont
    # pas les mêmes dates ; l'écart est documenté dans EXPLICATIONS.md).
    sig = pd.read_parquet(CLEAN / "ansm_signalements.parquet").dropna(subset=["cis"])
    sig = sig.assign(cis=sig["cis"].str.split("|")).explode("cis")
    sig = sig[sig["date_signalement"].between("2021-05-01", "2024-12-31")]
    cles = lambda t, col: set(zip(t["cis"], t[col].dt.to_period("M")))
    a, b = cles(table, "date_declaration"), cles(sig, "date_signalement")
    print(f"  · recoupement (CIS, mois) avec ansm_signalements : {len(a & b)} couples communs, "
          f"{len(a & b) / len(a):.0%} des déclarations data.ansm, {len(a & b) / len(b):.0%} des signalements")
