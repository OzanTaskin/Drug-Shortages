"""France — fichiers de la plateforme data.ansm transmis par l'ANSM le 02/03/2026.

L'ANSM a mis en ligne, sur la page « Documents transmis le 02/03/2026 - Data.ansm », les tables qui
alimentent data.ansm.sante.fr :
- historique-ruptures : une ligne par déclaration de rupture ou de risque de rupture, du 04/05/2021 au
  31/12/2024, avec le code CIS du médicament, la cause déclarée et la classification (rupture / risque) ;
- ruptures : statistiques annuelles agrégées depuis 2014 (déclarations, causes, mesures de gestion) ;
- produits, substances : estimations du nombre de patients traités et données de pharmacovigilance.

Date de connaissance : ces fichiers ne sont observables qu'à la mise en ligne de la page (03/03/2026 ; le 02/03 est
la date de leur transmission, reprise dans le nom des fichiers). Aucune
variable du panel ne les lit donc à une date antérieure ; ils servent à définir une cible de gravité
(rupture avérée ou risque) et à décrire les causes déclarées.

Page source : https://ansm.sante.fr/page/documents-transmis-le-02-03-2026-data-ansm
"""
from .commun import creer_session, telecharger

PAGE = "https://ansm.sante.fr/page/documents-transmis-le-02-03-2026-data-ansm"
BASE = "https://ansm.sante.fr/uploads/2026/03/03/260302-cada26v21-data-ansm-"
MISE_EN_LIGNE = "2026-03-02"
FICHIERS = ["historique-ruptures-2026", "ruptures-2026", "produits-2026", "substances-2026"]


def est_un_classeur(contenu):
    return contenu[:4] == b"PK\x03\x04"


def collecter(session):
    echecs = []
    for nom in FICHIERS:
        destination = f"data_ansm/{MISE_EN_LIGNE}_{nom}.xlsx"
        chemin = telecharger(session, f"{BASE}{nom}.xlsx", destination, "data_ansm", valider=est_un_classeur)
        print(f"  data_ansm {nom:28} {'ok' if chemin else 'ÉCHEC'}")
        if not chemin:
            echecs.append(destination)
    return echecs


if __name__ == "__main__":
    erreurs = collecter(creer_session())
    if erreurs:
        raise SystemExit(f"Collecte data.ansm incomplète : {erreurs}")
