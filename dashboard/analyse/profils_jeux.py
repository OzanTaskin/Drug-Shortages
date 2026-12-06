"""Le jeu étudié par l'ACP de l'onglet Substance : une ligne par substance vendue en France."""
from dataclasses import dataclass

import pandas as pd

from analyse.multivarie import Profils, calculer


LIBELLES = {"boites_2024": "boîtes remboursées", "nb_presentations": "présentations", "nb_signalements": "signalements",
            "nb_pays_touches": "pays touchés", "nb_mois_penurie": "mois de pénurie", "duree_mediane_j": "durée médiane",
            "nb_substances": "substances", "nb_medicaments": "médicaments", "nb_mois_actifs": "mois actifs",
            "signal_par_mois": "signalements / mois", "part_en_penurie": "part en pénurie",
            "nb_penuries": "pénuries", "recidive": "récidives", "hausse": "hausse"}
SANS_DECALAGE = ("boites_2024",)


@dataclass(frozen=True)
class Jeu:
    cle: str
    titre: str                   # « substances »
    singulier: str               # « substance »
    groupes: tuple               # noms des deux groupes (du moins au plus touché par les pénuries)
    axe1: str                    # ce que mesure l'axe 1 de l'ACP
    axe2: str                    # ce que mesure l'axe 2
    lecture_axes: str            # ce que dit l'ACP
    lecture_corr: str            # ce que dit la clustermap
    variable_groupes: str        # variable comparée dans la phrase du portrait (grand groupe contre petit)
    suite_groupes: str           # fin de cette phrase
    profils: Profils


def jeu_substances(substances: pd.DataFrame) -> Jeu:
    """Substances vendues en France (mêmes que l'Isolation Forest du jeu de données)."""
    v = ["boites_2024", "nb_presentations", "nb_signalements", "nb_pays_touches", "nb_mois_penurie", "duree_mediane_j"]
    base = substances[substances["boites_2024"] > 0].dropna(subset=["nb_signalements", "nb_presentations"])
    base = base.assign(nom=base["libelle_atc5"].fillna(base["atc5"]))
    return Jeu("substances", "substances", "substance", ("peu touchées", "très touchées"),
               "taille et fréquence", "durée",
               "Plus le marché est grand, plus il manque · la durée est à part",
               "tout varie ensemble, sauf la durée", "nb_mois_penurie", ", durée comparable",
               calculer(base, v, SANS_DECALAGE))
