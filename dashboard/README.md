# Dashboard d'exploration (livrable 2)

Application Dash pour explorer le dataset du projet DALAS : pénuries de médicaments dans 7 pays européens
(France, Italie, Allemagne, Norvège, Suède, Tchéquie, Slovaquie), 2019-2025. Groupe : Ozan Taskin, Rahim Belkacemi.

## Lancer

Python 3.11 ou plus récent, une seule ligne depuis la racine du projet :

```bash
python3 dashboard/lancer.py
```

Sous Windows : `python dashboard/lancer.py`. Puis ouvrir http://127.0.0.1:8050. La première fois, le lanceur crée un
environnement isolé (`dashboard/.venv`) et installe `requirements.txt` (environ une minute). Seul le fond de la carte
demande Internet. Le zip à rendre (`livrables/livrable2/dashboard_DALAS.zip`) contient ce même dossier.

## Les cinq onglets (le squelette du cours d'analyse exploratoire)

| Onglet | Étape du cours | Contenu |
|---|---|---|
| Vue d'ensemble | qualité, description globale, géographie | profil du jeu de données (lignes, colonnes, valeurs manquantes, doublons, profil de chaque colonne), carte liée à une fiche pays, frise de fiabilité des sources |
| Distributions | une variable | forme (médiane, moyenne, quartiles), quelle loi (normale, log-normale, loi de puissance), comparaison, valeurs extrêmes |
| Évolution | séries temporelles | pénuries en cours, anomalies, chocs par classe de médicaments |
| Relations | deux variables, puis plusieurs | matrice de corrélation et nuages croisés, Pearson / Spearman / corrélation ajustée, durée selon la cause, classes × pays, mêmes médicaments partout, substances atypiques (forêt d'isolement) |
| Substance | zoom | quand et où, position parmi les autres (rang, score z), ventes et laboratoires |

## Fichiers

- `lancer.py` : lancement en une ligne (Windows, macOS, Linux).
- `app.py` : l'application (mise en page, graphiques, interactions).
- `assets/style.css` : thème sombre épuré, inspiré des règles d'Apple (contrastes vérifiés).
- `donnees/` : tables résumées (environ 4 Mo, versionnées). Le dashboard n'a pas besoin du dataset complet.
- `construire_donnees.py` puis `preparer_donnees.py` : reconstruisent `donnees/` depuis `dataset/data/` après une mise
  à jour du dataset. Le second calcule aussi les substances atypiques (nécessite scikit-learn, déjà dans le
  `requirements.txt` racine). Certaines tables de `donnees/` servent aussi aux figures de la présentation.

## Limites à garder en tête

- Chaque agence a sa définition de la pénurie : comparer les évolutions plutôt que les niveaux. La France est mesurée par
  les signalements des laboratoires à l'ANSM, plus larges que les registres des autres pays.
- Les mois sans source fiable restent vides, jamais comptés comme zéro.
- Une pénurie = une substance (code ATC5), pour ne pas gonfler les pays qui déclarent chaque dosage.
