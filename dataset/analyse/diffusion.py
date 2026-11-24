"""Question de la diffusion : une pénurie se reporte-t-elle sur les substituts d'un même groupe générique ?

Usage (depuis dataset/) :
    python -m nettoyage medicam ansm_declarations   # tables consommation_cip_mensuelle et ansm_declarations
    python -m analyse.diffusion

Étude d'événements au grain du médicament (CIS) :
- événement : un médicament A entre en pénurie au mois m (déclaration à l'ANSM après au moins 6 mois sans déclaration
  pour ce médicament). Deux sources : data.ansm (`ansm_declarations`, 2021-2024, avec la gravité) et les signalements
  annuels (`ansm_signalements`, code CIS depuis 2022) ;
- substituts : les autres médicaments B du groupe générique de A (BDPM) ;
- ventes : boîtes remboursées par médicament et par mois (`consommation_cip_mensuelle`). Variation des 3 mois m à m+2
  par rapport aux 6 mois m-6 à m-1, en log, moins la variation habituelle du même médicament au même mois de l'année
  (saisonnalité). On ne garde que les médicaments vendus à au moins 100 boîtes par mois avant l'événement ;
- risque : un substitut B sans déclaration de m-5 à m est-il déclaré entre m+1 et m+3 ? Variante : seulement les
  substituts d'un autre laboratoire que A (une déclaration groupée d'un même laboratoire n'est pas une diffusion).
Chaque effet est comparé à des mois témoins tirés pour les mêmes médicaments dans la même période (±12 mois, à plus
de 3 mois de l'événement). Intervalles de confiance à 95 % par rééchantillonnage des événements.
"""
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
CLEAN = RACINE / "data" / "clean"
SORTIE = RACINE / "data" / "resultats" / "diffusion.json"
CALME, FENETRE, MIN_BOITES, TIRAGES = 6, 3, 100, 2000
rng = np.random.default_rng(0)


def ventes():
    """Boîtes par médicament (CIS) et par mois, et groupe générique de chaque médicament."""
    t = pd.read_parquet(CLEAN / "consommation_cip_mensuelle.parquet",
                        columns=["cis", "groupe_generique", "mois", "boites"]).dropna(subset=["cis"])
    groupe = t.dropna(subset=["groupe_generique"]).drop_duplicates("cis").set_index("cis")["groupe_generique"]
    boites = t.groupby(["mois", "cis"])["boites"].sum().clip(lower=0).unstack().sort_index()
    mois = pd.date_range(boites.index.min(), boites.index.max(), freq="MS")
    return boites.reindex(mois).fillna(0), groupe


def exces_de_ventes(boites):
    """Variation log des ventes (m à m+2 contre m-6 à m-1), moins sa médiane au même mois de l'année."""
    apres = boites.rolling(3).mean().shift(-2)
    avant = boites.rolling(6).mean().shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        variation = np.log(apres.where(apres > 0)) - np.log(avant.where(avant >= MIN_BOITES))
    habituelle = variation.groupby(variation.index.month).transform("median")
    return variation - habituelle, avant


def evenements(declarations, debut, fin):
    """Entrées en pénurie : (cis, mois) d'une déclaration sans déclaration du même CIS dans les CALME mois précédents."""
    d = declarations.assign(mois=declarations["date"].dt.to_period("M").dt.to_timestamp())
    par_cis = d.groupby("cis")["mois"].apply(lambda s: sorted(set(s)))
    lignes = []
    for cis, mois in par_cis.items():
        for i, m in enumerate(mois):
            if (i == 0 and m - pd.DateOffset(months=CALME) >= debut) or (i > 0 and (m - mois[i - 1]).days > 31 * CALME):
                if m <= fin:
                    lignes.append((cis, m))
    return pd.DataFrame(lignes, columns=["cis", "mois"])


def intervalle(valeurs):
    v = np.asarray(valeurs, float)
    v = v[~np.isnan(v)]
    if len(v) < 10:
        return {"moyenne": None, "bas": None, "haut": None, "n": int(len(v))}
    tirages = [rng.choice(v, len(v)).mean() for _ in range(TIRAGES)]
    return {"moyenne": round(float(v.mean()), 4), "bas": round(float(np.percentile(tirages, 2.5)), 4),
            "haut": round(float(np.percentile(tirages, 97.5)), 4), "n": int(len(v))}


def mois_temoin(cis, m, debut, fin):
    graine = np.random.default_rng(zlib.crc32(f"{cis}|{m:%Y-%m}".encode()))  # reproductible d'une exécution à l'autre
    decalages = [k for k in range(-12, 13) if abs(k) > 3]
    for _ in range(10):
        t = m + pd.DateOffset(months=int(graine.choice(decalages)))
        if debut <= t <= fin:
            return t
    return None


def etude(nom, declarations, debut, fin, boites, groupe, exces, avant, titulaire):
    membres = groupe.reset_index().groupby("groupe_generique")["cis"].apply(list)
    ev = evenements(declarations, debut, fin)
    ev = ev[ev["cis"].isin(groupe.index)]
    decl_mois = declarations.assign(mois=declarations["date"].dt.to_period("M").dt.to_timestamp()) \
        .groupby("cis")["mois"].apply(set)

    def substituts(a):
        return [b for b in membres.get(groupe[a], []) if b != a and b in exces.columns]

    def ventes_substituts(a, m):
        vals = [exces.at[m, b] for b in substituts(a) if m in exces.index]
        vals = [v for v in vals if np.isfinite(v)]
        return np.mean(vals) if vals else np.nan

    def risque_substituts(a, m, autre_labo=False):
        sortie = []
        for b in substituts(a):
            if autre_labo and titulaire.get(b) is not None and titulaire.get(b) == titulaire.get(a):
                continue  # même laboratoire : une déclaration commune n'est pas une diffusion
            passe = decl_mois.get(b, set())
            if any(m - pd.DateOffset(months=k) in passe for k in range(CALME)):
                continue  # substitut déjà en pénurie : pas une nouvelle entrée
            sortie.append(any(m + pd.DateOffset(months=k) in passe for k in range(1, FENETRE + 1)))
        return sortie

    # Comparaison appariée : pour chaque événement, même médicament et mêmes substituts à un mois témoin de la même
    # période. La différence retire la dérive commune (médicaments en déclin, effet des mois de l'année résiduel).
    lignes = []
    for a, m in zip(ev["cis"], ev["mois"]):
        t = mois_temoin(a, m, debut, fin)
        if t is None or a not in exces.columns or m not in exces.index or t not in exces.index:
            continue
        groupe_a = [a] + substituts(a)
        poids = avant.loc[m, [c for c in groupe_a if c in avant.columns]].fillna(0)
        r_m, r_t = risque_substituts(a, m), risque_substituts(a, t)
        l_m, l_t = risque_substituts(a, m, True), risque_substituts(a, t, True)
        lignes.append({
            "propre": exces.at[m, a] - exces.at[t, a],
            "substituts": ventes_substituts(a, m) - ventes_substituts(a, t),
            "gros": poids.sum() > 0 and poids.get(a, 0) / poids.sum() >= 0.3,
            "risque_m": np.mean(r_m) if r_m else np.nan, "risque_t": np.mean(r_t) if r_t else np.nan,
            "risque": (np.mean(r_m) - np.mean(r_t)) if r_m and r_t else np.nan,
            "risque_autre_labo": (np.mean(l_m) - np.mean(l_t)) if l_m and l_t else np.nan})
    x = pd.DataFrame(lignes)
    res = {"source": nom, "evenements": int(len(ev)), "evenements_apparies": int(len(x)),
           "ventes_du_medicament_en_penurie": intervalle(x["propre"]),
           "ventes_des_substituts": intervalle(x["substituts"]),
           "ventes_des_substituts_si_A_pese_30pct": intervalle(x.loc[x["gros"], "substituts"]),
           "risque_substituts_evenement": round(float(x["risque_m"].mean()), 4),
           "risque_substituts_temoin": round(float(x["risque_t"].mean()), 4),
           "risque_ecart": intervalle(x["risque"]),
           "risque_ecart_autre_laboratoire": intervalle(x["risque_autre_labo"])}
    pct = lambda r: "n/a" if r["moyenne"] is None else \
        f"{(np.exp(r['moyenne']) - 1) * 100:+.1f} % [{(np.exp(r['bas']) - 1) * 100:+.1f} ; {(np.exp(r['haut']) - 1) * 100:+.1f}] (n = {r['n']})"
    pts = lambda r: f"{r['moyenne'] * 100:+.2f} points [{r['bas'] * 100:+.2f} ; {r['haut'] * 100:+.2f}] (n = {r['n']})"
    print(f"\n== {nom} : {len(ev)} entrées en pénurie de médicaments d'un groupe générique ({len(x)} appariées)")
    print(f"  ventes du médicament en pénurie, contre son mois témoin : {pct(res['ventes_du_medicament_en_penurie'])}")
    print(f"  ventes de ses substituts, contre leur mois témoin       : {pct(res['ventes_des_substituts'])}")
    print(f"     si le médicament pèse ≥ 30 % des ventes du groupe     : {pct(res['ventes_des_substituts_si_A_pese_30pct'])}")
    print(f"  risque d'un substitut calme d'entrer en pénurie (3 mois) : {res['risque_substituts_evenement']:.1%} "
          f"contre {res['risque_substituts_temoin']:.1%} ; écart {pts(res['risque_ecart'])}")
    print(f"     substituts d'un autre laboratoire seulement            : écart {pts(res['risque_ecart_autre_laboratoire'])}")
    return res


def main():
    boites, groupe = ventes()
    exces, avant = exces_de_ventes(boites)
    produits = pd.read_parquet(CLEAN / "produits.parquet")
    titulaire = produits.assign(t=produits["titulaires"].str.lower().str.strip()).set_index("cis")["t"].to_dict()
    print(f"{boites.shape[1]} médicaments vendus, {groupe.nunique()} groupes génériques")
    resultats = []

    decl = pd.read_parquet(CLEAN / "ansm_declarations.parquet")
    decl = decl[~decl["doublon"]].rename(columns={"date_declaration": "date"})
    for nom, d in (("data.ansm, toutes déclarations", decl),
                   ("data.ansm, ruptures avérées", decl[decl["classification"] == "rupture"])):
        resultats.append(etude(nom, d, pd.Timestamp("2021-05-01"), pd.Timestamp("2024-09-01"), boites, groupe, exces, avant, titulaire))

    sig = pd.read_parquet(CLEAN / "ansm_signalements.parquet").dropna(subset=["cis"])
    sig = sig.assign(cis=sig["cis"].str.split("|")).explode("cis").rename(columns={"date_signalement": "date"})
    sig = sig[sig["date"] >= "2022-01-01"]
    resultats.append(etude("signalements annuels (CIS depuis 2022)", sig, pd.Timestamp("2022-01-01"),
                           pd.Timestamp("2025-09-01"), boites, groupe, exces, avant, titulaire))

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(resultats, indent=1, ensure_ascii=False))
    print(f"\nRésultats écrits dans {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
