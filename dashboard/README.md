# Pénuries de médicaments en Europe — dashboard (livrable 2)

Application Dash d'analyse exploratoire du projet DALAS : pénuries de médicaments dans 7 pays européens (France, Italie,
Allemagne, Norvège, Suède, Tchéquie, Slovaquie), 2019-2025. Groupe : Ozan Taskin, Rahim Belkacemi.

## Lancer (une seule commande)

Il faut seulement **Python 3.11 ou plus récent** (https://www.python.org/downloads/) et une connexion Internet à la
première exécution.

1. Décompresser le zip, puis ouvrir un terminal dans le dossier `dashboard_DALAS` (celui qui contient `lancer.py`).
2. Lancer :

```bash
python3 lancer.py
```

Sous Windows : `python lancer.py` (ou `py lancer.py` si la commande `python` n'est pas reconnue).

Le lanceur fait tout seul : création d'un environnement isolé (`.venv`, rien n'est installé sur le système), installation
des dépendances (1 à 2 minutes, la première fois seulement), démarrage et ouverture du navigateur sur
http://127.0.0.1:8050. Si ce port est occupé, il en choisit un autre et l'affiche. `Ctrl+C` arrête le dashboard ; les
lancements suivants démarrent en quelques secondes.

Si le navigateur ne s'ouvre pas, copier l'adresse affichée dans le terminal. Le fond de la carte demande Internet ;
tout le reste fonctionne hors ligne. Affichage conseillé : fenêtre d'au moins 1366 × 768, navigateur récent.

## Contenu : neuf onglets

| Onglet | Question |
|---|---|
| Accueil | Enjeux, problématique et guide de lecture (barre latérale, « i », « Cliquez », filtres, lexique) |
| Vue d'ensemble | Que contient le jeu de données ? Les quatre résultats principaux, la carte des 7 sources, les données manquantes |
| Distributions | Combien de temps dure une pénurie ? Qui est le plus touché ? (une variable à la fois) |
| Évolution | Le marché est-il saisonnier ? Les pénuries augmentent-elles ? Se propagent-elles d'un pays à l'autre ? |
| Relations | Quelles variables varient ensemble ? Quels pays manquent des mêmes substances ? |
| Gravité (France) | Une alerte annonce-t-elle une rupture ? Une rupture dure-t-elle plus qu'une tension ? |
| Substance | Fiche d'une substance, ACP, matrice de corrélation et substances atypiques |
| Conclusions | Huit constats en un visuel chacun |
| Sources | Les sept registres et les références : organisme, contenu, période, adresse, mode de collecte |

Les filtres du haut (période, pays, « en avant ») s'appliquent aux cartes marquées d'une pastille de filtre ; les autres
sont indiquées « non filtrée ». Le point « i » de chaque carte explique comment la lire.

## Tests

```bash
python3 lancer.py --tests
```

50 tests (analyse multivariée, formats, figures avec filtres limites, construction de chaque onglet).

## Arborescence

```
dashboard/
├── lancer.py              lanceur en une commande (crée .venv, installe, ouvre le navigateur)
├── app.py                 l'application Dash : mise en page, graphiques, interactions
├── textes_pages.py        textes de la page Sources (organismes, périodes, adresses)
├── requirements.txt       dépendances ; requirements-dev.txt : plus pytest
├── assets/
│   └── style.css          thème sombre
├── donnees/               tables résumées lues par l'application (parquet, json)
├── analyse/               ACP, groupes k-means, substances atypiques (Isolation Forest)
│   ├── multivarie.py
│   └── profils_jeux.py
├── outils/                reconstruction de donnees/ depuis le dataset complet (inutile pour lancer)
│   ├── construire_donnees.py
│   ├── preparer_donnees.py
│   └── profil_tables.py
└── tests/                 tests pytest (50)
```

## À garder en tête

- Chaque agence définit la pénurie à sa façon : on compare des évolutions, pas des niveaux. La France vient des
  signalements des laboratoires à l'ANSM, plus larges que les registres des autres pays.
- L'Allemagne n'est suivie que depuis 07/2024 : elle est exclue des tendances et saisonnalités.
- Les mois sans source fiable restent vides, jamais comptés comme zéro.
- Une pénurie = une substance (code ATC5), pour ne pas gonfler les pays qui déclarent chaque dosage.
