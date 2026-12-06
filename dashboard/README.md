# Pénuries de médicaments en Europe — dashboard (livrable 2)

Application Dash d'analyse exploratoire du projet DALAS : pénuries de médicaments dans 7 pays européens (France, Italie,
Allemagne, Norvège, Suède, Tchéquie, Slovaquie), 2019-2025. Groupe : Ozan Taskin, Rahim Belkacemi.

## Lancer (une seule commande)

Il faut seulement **Python 3.11 ou plus récent** et une connexion Internet à la première exécution. Depuis ce dossier :

```bash
python3 lancer.py
```

Sous Windows : `python lancer.py`.

Le lanceur fait tout seul : création d'un environnement isolé (`.venv`, rien n'est installé sur le système), installation
des dépendances (1 à 2 minutes, la première fois seulement), démarrage et ouverture du navigateur sur
http://127.0.0.1:8050. Si ce port est occupé, il en choisit un autre et l'affiche. `Ctrl+C` arrête le dashboard.

Si le navigateur ne s'ouvre pas, copier l'adresse affichée dans le terminal. Le fond de la carte demande Internet ;
tout le reste fonctionne hors ligne.

## Contenu : sept onglets

| Onglet | Question |
|---|---|
| Vue d'ensemble | Que contient le jeu de données ? Les quatre résultats principaux, la carte des 7 sources, ce qui manque |
| Distributions | Combien de temps dure une pénurie ? Qui est le plus touché ? (une variable à la fois) |
| Évolution | Le marché est-il saisonnier ? Les pénuries augmentent-elles ? Se propagent-elles d'un pays à l'autre ? |
| Relations | Quelles variables varient ensemble ? Quels pays manquent des mêmes substances ? |
| Gravité (France) | Une alerte annonce-t-elle une rupture ? Une rupture dure-t-elle plus qu'une tension ? |
| Substance | Fiche d'une substance, ACP et substances atypiques |
| Conclusions | Huit constats en un visuel chacun |

Les filtres du haut (période, pays, « en avant ») s'appliquent aux cartes marquées d'une pastille de filtre ; les autres
sont indiquées « non filtrée ». Le point « i » de chaque carte explique comment la lire.

## Tests

```bash
python3 lancer.py --tests
```

49 tests (analyse multivariée, formats, figures avec filtres limites, construction de chaque onglet).

## Fichiers

- `lancer.py` : lanceur (Windows, macOS, Linux).
- `app.py` : l'application (mise en page, graphiques, interactions) ; `assets/style.css` : thème sombre.
- `multivarie.py`, `profils_jeux.py` : ACP, groupes k-means et substances atypiques (Isolation Forest).
- `donnees/` : tables résumées (environ 7 Mo). Le dashboard n'a pas besoin du dataset complet.
- `construire_donnees.py`, `preparer_donnees.py`, `profil_tables.py` : reconstruisent `donnees/` depuis le dataset du
  projet (dépôt complet, dossier `dataset/`). Inutiles pour lancer le dashboard.
- `tests/` : tests pytest. `requirements.txt` : dépendances du dashboard ; `requirements-dev.txt` : plus pytest.

## À garder en tête

- Chaque agence définit la pénurie à sa façon : on compare des évolutions, pas des niveaux. La France vient des
  signalements des laboratoires à l'ANSM, plus larges que les registres des autres pays.
- L'Allemagne n'est suivie que depuis 07/2024 : elle est exclue des tendances et saisonnalités.
- Les mois sans source fiable restent vides, jamais comptés comme zéro.
- Une pénurie = une substance (code ATC5), pour ne pas gonfler les pays qui déclarent chaque dosage.
