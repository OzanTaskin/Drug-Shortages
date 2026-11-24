"""Schéma de `panel_fr` : la liste ordonnée des colonnes, leur rôle, leur famille et les questions qu'elles servent.

C'est la source unique de l'ordre des colonnes (`panel.ORDRE_COLONNES`) ; la construction vérifie que le panel
écrit lui correspond exactement et l'exporte dans `data/final/schema_panel.json`.

Rôles :
- `cle`        identifie la ligne (substance, mois) ;
- `decoupage`  découpage temporel (jamais une variable) ;
- `cible`      ce qu'on prédit : lit l'avenir, JAMAIS une variable d'entrée ;
- `population` définit la sous-population évaluée ; `calme_6m` / `calme_12m` lisent des dates inconnues à t ;
- `variable`   variable d'entrée, n'utilise que ce qui était publié à la fin du mois t ;
- `couverture` dit si un signal était observé ce mois-là (à lire avec ce signal).

Questions (voir README.md) :
- P : question 1, principale : prédire les nouvelles pénuries (la vulnérabilité se lit dans ce modèle) ;
- D : question 2, diffusion entre substituts (au grain du médicament : `data/clean/consommation_cip_mensuelle`) ;
- E : résultat complémentaire sur l'ordre d'arrivée des pénuries entre pays.
La question 3 (gravité) s'appuie sur `data/clean/ansm_declarations` : sa cible n'est pas encore dans le panel.

Pour ajouter une famille de variables (par exemple après une nouvelle source) : l'ajouter ici, la calculer dans
`panel.py`, ajouter ses contrôles dans `panel.controler`, la décrire dans DICTIONNAIRE.md.
"""

# colonne : (rôle, famille, questions, description courte)
SCHEMA = {
    "atc5": ("cle", "clé", "", "substance active (code ATC niveau 5)"),
    "mois": ("cle", "clé", "", "mois t (premier jour du mois)"),
    "annee": ("variable", "calendrier", "P", "année de t"),
    "mois_num": ("variable", "calendrier", "P", "mois de l'année de t (1 à 12)"),
    "semestre": ("decoupage", "découpage", "", "bloc de 6 mois, pour la validation glissante"),
    "jeu": ("decoupage", "découpage", "", "entraînement, validation, test ou écart"),
    "cible": ("cible", "cible", "P", "au moins un signalement ANSM entre t+1 et t+3 (version facile)"),
    "calme_6m": ("population", "cible", "P", "aucun signalement de t-5 à t (dates réelles, inconnues à t)"),
    "cible_nouvelle_6m": ("cible", "cible", "P", "cible sur les lignes calme_6m"),
    "calme_12m": ("population", "cible", "P", "aucun signalement de t-11 à t (dates réelles, inconnues à t)"),
    "cible_nouvelle_12m": ("cible", "cible", "P", "cible sur les lignes calme_12m"),
    "calme_pub_6m": ("population", "cible", "P", "ni affichée 6 mois, ni signalée l'année publiée (connu à t)"),
    "cible_nouvelle_pub_6m": ("cible", "cible", "P", "cible sur les lignes calme_pub_6m"),
    "calme_pub_12m": ("population", "cible", "P", "ni affichée 12 mois, ni signalée l'année publiée (connu à t)"),
    "cible_nouvelle_pub_12m": ("cible", "cible", "P", "CIBLE PRINCIPALE : cible sur les lignes calme_pub_12m"),
    "fr_affichee_3m": ("variable", "page ANSM", "P", "affichée sur la page ANSM de t-2 à t"),
    "fr_affichee_6m": ("variable", "page ANSM", "P", "affichée sur la page ANSM de t-5 à t"),
    "fr_affichee_12m": ("variable", "page ANSM", "P", "affichée sur la page ANSM de t-11 à t"),
    "fr_nb_mois_affichee_12m": ("variable", "page ANSM", "P", "nombre de mois affichée sur la page ANSM, de t-11 à t"),
    "fr_nb_mois_affichee_24m": ("variable", "page ANSM", "P", "nombre de mois affichée sur la page ANSM, de t-23 à t"),
    "fr_nb_episodes_12m": ("variable", "page ANSM", "P", "épisodes publiés sur la page ANSM de t-11 à t"),
    "fr_nb_episodes_24m": ("variable", "page ANSM", "P", "épisodes publiés sur la page ANSM de t-23 à t"),
    "fr_autres_classe_3m": ("variable", "diffusion", "D", "autres substances de la classe ATC4 affichées (t-2 à t)"),
    "fr_part_classe_3m": ("variable", "diffusion", "D", "part des autres substances de la classe ATC4 affichées"),
    "taille_classe": ("variable", "diffusion", "D P", "nombre de substances de la classe ATC4"),
    "fr_age_photo_j": ("variable", "qualité de l'archive", "P", "jours depuis la dernière photo de la page ANSM"),
    "it_couvert": ("couverture", "Europe", "E", "1 si la liste italienne est observée à t"),
    "it_affichee_3m": ("variable", "Europe", "E", "en pénurie en Italie de t-2 à t (0 hors couverture)"),
    "it_age_photo_j": ("variable", "Europe", "E", "jours depuis la dernière photo de la liste italienne"),
    "no_couvert": ("couverture", "Europe", "E", "1 si le registre norvégien est observé à t"),
    "no_nouvelle_3m": ("variable", "Europe", "E", "nouvelle déclaration en Norvège de t-2 à t (0 hors couverture)"),
    "se_nouvelle_3m": ("variable", "Europe", "E", "nouvelle déclaration en Suède de t-2 à t"),
    "cz_nouvelle_3m": ("variable", "Europe", "E", "nouvelle déclaration en Tchéquie de t-2 à t"),
    "sk_nouvelle_3m": ("variable", "Europe", "E", "nouvelle déclaration en Slovaquie de t-2 à t"),
    "sig_annee_pub": ("variable", "historique ANSM", "P", "signalements de la dernière année publiée"),
    "sig_cumul_pub": ("variable", "historique ANSM", "P", "signalements cumulés jusqu'à la dernière année publiée"),
    "sig_mois_depuis_pub": ("variable", "historique ANSM", "P", "mois depuis le dernier signalement publié (99 = aucun)"),
    "fr_mois_depuis_affichage": ("variable", "historique ANSM", "P", "mois depuis le dernier affichage (99 = jamais)"),
    "fr_nb_episodes_publies": ("variable", "historique ANSM", "P", "épisodes publiés sur la page ANSM depuis 2015"),
    "conso_6m_pub": ("variable", "demande", "P", "boîtes remboursées sur le dernier semestre publié"),
    "conso_tendance_6m": ("variable", "demande", "P", "ce semestre / le même un an avant (lissé)"),
    "conso_saison_cible": ("variable", "demande", "P", "poids saisonnier de la fenêtre de la cible (lissé)"),
    "mkt_nb_specialites": ("variable", "marché", "P", "médicaments commercialisés de la substance"),
    "mkt_nb_presentations": ("variable", "marché", "P", "présentations commercialisées"),
    "mkt_nb_titulaires": ("variable", "marché", "P", "laboratoires titulaires"),
    "mkt_nb_generiques": ("variable", "marché", "P D", "génériques"),
    "mkt_part_injectable": ("variable", "marché", "P", "part des médicaments injectables"),
    "mkt_part_orale_solide": ("variable", "marché", "P", "part des comprimés, gélules et capsules par voie orale"),
    "mkt_part_ophtalmique": ("variable", "marché", "P", "part des médicaments par voie ophtalmique"),
    "mkt_part_cutanee": ("variable", "marché", "P", "part des médicaments par voie cutanée ou transdermique"),
    "mkt_part_inhalee": ("variable", "marché", "P", "part des médicaments par voie inhalée ou nasale"),
    "mkt_hhi_titulaires": ("variable", "marché", "P", "concentration entre titulaires (1 = un seul)"),
    "mkt_connu": ("variable", "marché", "P", "1 si un médicament de la substance est rattaché à son ATC5"),
    "age_substance_ans": ("variable", "âge", "P", "années depuis la première AMM connue de la substance"),
    "prix_boite_pub": ("variable", "prix", "P", "prix de base moyen d'une boîte, dernier semestre publié (0 si inconnu)"),
    "prix_tendance_pub": ("variable", "prix", "P", "évolution du prix sur un an"),
    "prix_connu": ("couverture", "prix", "P", "1 si des boîtes sont vendues sur le semestre publié (sinon prix inconnu)"),
    "prix_rang": ("variable", "prix", "P", "rang du prix parmi les prix connus au mois t (0 si inconnu)"),
    "prix_rel_classe": ("variable", "prix", "P", "log du prix moins la médiane de sa classe ATC3 (0 si inconnu)"),
    "ue_critique": ("variable", "criticité", "P", "inscrite à la liste critique de l'UE à t (0 pendant l'entraînement)"),
}
