"""Textes des deux pages de lecture (Accueil et Sources). Données pures : aucune dépendance à l'application.

Les sources sont écrites ici, et non lues dans le dataset, pour que le dashboard reste autonome une fois zippé.
Chaque adresse est celle utilisée par le code de collecte (dataset/collecte).
"""

# (numéro, question, précision courte, onglet qui y répond)
QUESTIONS_PROJET = [
    ("1", "Les pénuries augmentent-elles ?", "Par année et par pays", "evolution"),
    ("2", "Quels médicaments manquent ?", "Familles et substances", "substance"),
    ("3", "Combien de temps dure une pénurie ?", "Médiane et durées longues", "distributions"),
    ("4", "Peut-on les voir venir ?", "Alerte puis rupture, en France", "gravite"),
]

# (titre de l'étape, texte très court)
MODE_EMPLOI = [
    ("Choisir", "un onglet à gauche"),
    ("Filtrer", "période et pays, en haut"),
    ("Cliquer", "les cartes « Cliquez »"),
    ("Survoler", "le « i » pour comprendre"),
]

# Registres de pénuries, un par pays : (pays, agence, ce qu'elle publie, période suivie, adresse, comment on l'a obtenue)
REGISTRES = [
    ("France", "ANSM — Agence nationale de sécurité du médicament",
     "Signalements de rupture et de risque de rupture envoyés par les laboratoires (classeurs Excel annuels, plus de "
     "22 000 lignes), et fiches publiques de la liste « Disponibilité des produits de santé ».",
     "2015 → 2025",
     "ansm.sante.fr/page/medicaments-ayant-fait-lobjet-dun-signalement-de-rupture-ou-de-risque-de-rupture-de-stock",
     "Téléchargement des classeurs ; fiches publiques relues dans les archives de la Wayback Machine."),
    ("Italie", "AIFA — Agenzia Italiana del Farmaco",
     "Liste des médicaments « carenti » (manquants), publiée environ chaque semaine, avec code ATC, dates et raison.",
     "08/2019 → 2025",
     "aifa.gov.it/documents/20142/847339/elenco_medicinali_carenti.csv",
     "Listes archivées par l'AIFA (une par année) et captures mensuelles de la Wayback Machine."),
    ("Allemagne", "BfArM — Bundesinstitut für Arzneimittel und Medizinprodukte",
     "Déclarations de pénurie en cours (« Lieferengpassmeldungen »), avec code ATC, dates et cause. Aucun historique "
     "téléchargeable : l'Allemagne n'est suivie que depuis 07/2024.",
     "07/2024 → 2025",
     "anwendungen.pharmnet-bund.de/lieferengpassmeldungen/public/csv",
     "Export CSV du jour, répété à chaque collecte."),
    ("Norvège", "DMP — Direktoratet for medisinske produkter",
     "Registre des pénuries : un classeur Excel par année jusqu'au 12/07/2024, puis la liste en pages web. Date de "
     "déclaration, période, cause, statut, code ATC.",
     "2019 → 2025",
     "dmp.no/globalassets/documents/legemiddelmangel/",
     "Classeurs et pages relus dans les archives de la Wayback Machine (les originaux ne sont plus en ligne)."),
    ("Suède", "Läkemedelsverket — Agence suédoise des médicaments",
     "Interruptions de vente en données ouvertes (deux fichiers XML, mis à jour chaque nuit) : début et fin réels, "
     "cause, code ATC.",
     "2018 → 2025",
     "lakemedelsverket.se/sv/om-webbplatsen/oppna-data/anmalda-forsaljningsuppehall-av-lakemedel-som-oppna-data",
     "Téléchargement direct des deux fichiers XML (en cours et terminées)."),
    ("Tchéquie", "SÚKL — Státní ústav pro kontrolu léčiv",
     "« Market report » : toutes les déclarations d'interruption, de reprise et d'arrêt de livraison, avec date de "
     "déclaration, date d'effet et cause.",
     "2018 → 2025",
     "prehledy.sukl.cz/prehledy/v1/marketreport",
     "Lecture de l'interface JSON du site, par type de déclaration et par année."),
    ("Slovaquie", "ŠÚKL — Štátny ústav pre kontrolu liečiv",
     "Portail public des déclarations d'interruption, de reprise et d'arrêt, exporté en CSV. L'export n'a pas de "
     "code ATC : il est repris de la liste des médicaments du ŠÚKL.",
     "04/2019 → 2025",
     "portal.sukl.sk/PreruseniePublic/",
     "Export CSV du portail, associé à la liste officielle des médicaments (version actuelle et archives 2019 et 2022)."),
]

# Données françaises et références qui complètent les registres :
# (nom, organisme, contenu, période, adresse, où le dashboard s'en sert)
COMPLEMENTS = [
    ("data.ansm", "ANSM, tables transmises le 02/03/2026",
     "12 465 déclarations de rupture ou de risque, avec cause déclarée et classification (rupture ou risque).",
     "05/2021 → 12/2024",
     "ansm.sante.fr/page/documents-transmis-le-02-03-2026-data-ansm",
     "Onglet Gravité"),
    ("BDPM", "Base de données publique des médicaments",
     "Tous les médicaments commercialisés en France (15 883), leurs substances, leurs groupes génériques, la liste "
     "des médicaments d'intérêt thérapeutique majeur.",
     "Photo de 2026, historique par archives",
     "base-donnees-publique.medicaments.gouv.fr/download/file/",
     "Substances, groupes génériques"),
    ("Medic'AM", "Assurance Maladie, via data.gouv.fr",
     "Boîtes de médicaments remboursées en ville, mois par mois et boîte par boîte.",
     "2015 → 2025",
     "data.gouv.fr/api/1/datasets/medicaments-rembourses-par-lassurance-maladie/",
     "Ventes (onglets Substance, Relations)"),
    ("Open Medic", "Assurance Maladie",
     "Boîtes remboursées par année, avec la classification ATC complète : c'est d'elle que viennent les codes ATC "
     "et leurs libellés.",
     "2019 → 2025",
     "open-data-assurance-maladie.ameli.fr/medicaments/",
     "Codes ATC et familles"),
    ("Liste critique de l'UE", "EMA — Agence européenne des médicaments",
     "299 substances jugées critiques, avec leur code ATC et leur date d'inscription.",
     "12/2023 → 2025",
     "ema.europa.eu/en/documents/other/union-list-critical-medicines-en.xlsx",
     "Distributions (médicaments essentiels)"),
]

# Pistes examinées puis écartées (par honnêteté : elles n'apparaissent pas dans le dashboard).
ECARTEES = ("Écartées après essai : certificats EDQM, pénuries américaines (openFDA), importations Eurostat, épidémies "
            "(réseau Sentinelles), Espagne (API CIMA) et pénuries suivies par l'EMA. Elles n'apportaient rien aux "
            "questions du projet.")

COMMENT = [
    ("Que des sources publiques", "Agences officielles, sans identifiant ni accès payant. Rien n'a été saisi à la main."),
    ("Des archives pour le passé", "La plupart des agences ne publient que les pénuries en cours. Le passé vient des "
                                   "captures de la Wayback Machine (Internet Archive), prises sans modification."),
    ("Chaque agence compte à sa façon", "On compare des évolutions, pas des niveaux. Les mois sans source fiable "
                                        "restent vides, jamais comptés comme zéro."),
]
