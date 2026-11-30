# Les pénuries de médicaments en France : peut-on les anticiper ?

Projet de data science du cours **DALAS** (Sorbonne Université, 2026-2027) — Ozan Taskin, Rahim Belkacemi.
Choisir une question sur le monde réel, construire nous-mêmes un dataset pour y répondre, puis appliquer
les méthodes vues en cours.

| Document | Contenu |
|---|---|
| **README.md** (ce fichier) | le projet en bref, les questions, comment lancer le code |
| [livrables/synthese/build/Synthese-DALAS.pdf](livrables/synthese/build/Synthese-DALAS.pdf) | **la synthèse de l'avancement** : questions, dataset, résultats, prochaines étapes |
| [livrables/livrable1/build/Rapport-DALAS-Deliverable1.pdf](livrables/livrable1/build/Rapport-DALAS-Deliverable1.pdf) | le rapport du livrable 1 (2 pages) |
| [dashboard/README.md](dashboard/README.md) | **le dashboard du livrable 2** (Dash) : lancement en une ligne, cinq onglets qui suivent le cours d'analyse exploratoire |
| [livrables/livrable2/dashboard_DALAS.zip](livrables/livrable2/dashboard_DALAS.zip) | **le livrable 2 à rendre** : le dashboard et ses données dans un zip autonome (`python3 lancer.py`) |
| [livrables/livrable2/presentation/](livrables/livrable2/presentation/LISEZMOI.md) | la présentation du dashboard (HTML, ouvrir `index.html`) |
| [dataset/DICTIONNAIRE.md](dataset/DICTIONNAIRE.md) | **le dictionnaire des données** : chaque table, chaque colonne |
| [dataset/EXPLICATIONS.md](dataset/EXPLICATIONS.md) | chaque source, chaque table, chaque choix, et pourquoi |
| [dataset/CHANGELOG_DATA.md](dataset/CHANGELOG_DATA.md) | une ligne par changement des données : date, auteur, quoi, pourquoi |
| `dataset/manifestes/` | l'état exact des tables à chaque construction de référence (lignes, sommes, empreintes) |

## Les questions (figées le 24/11/2026)

| | Question |
|---|---|
| **1. Principale : prédire** | Parmi les substances commercialisées en France sans pénurie récente, **lesquelles entreront en pénurie dans les 3 mois** ? |
| **2. Diffusion** | Quand un médicament entre en pénurie, ses substituts (même groupe générique) deviennent-ils plus fragiles ? |
| **3. Gravité** | Parmi les pénuries déclarées, lesquelles deviennent des ruptures avérées plutôt qu'un simple risque ? |

Résultats complémentaires : les caractéristiques qui rendent une substance vulnérable (interprétation du modèle de la
question 1), l'ordre d'arrivée des pénuries entre pays européens, et les signaux extérieurs testés sans effet.

La France est au centre : c'est le seul pays dont on a l'univers complet des médicaments (BDPM), y compris ceux
qui ne sont jamais en pénurie. Mesures, protocole et colonnes de chaque question :
[dataset/EXPLICATIONS.md](dataset/EXPLICATIONS.md), section 1, et `dataset/data/final/schema_panel.json`.

## Le dataset en trois niveaux

| Niveau | Dossier | Contenu | Versionné |
|---|---|---|---|
| 1. Brut | `dataset/data/raw/` | 903 fichiers officiels (environ 1,1 Go), octets tels que reçus, empreinte SHA-256 dans `manifeste.csv` | non (régénéré par `python -m collecte`) |
| 2. Nettoyé | `dataset/data/clean/` | 28 tables Parquet, dont `shortage_events` (72 565 épisodes dont 66 929 distincts, 7 pays), `ansm_signalements` (22 501 signalements 2019-2025), `ansm_declarations` (12 465 déclarations avec gravité et cause), `consommation_mensuelle` et `consommation_cip_mensuelle` (ventes par présentation et par mois, 1,7 million de lignes, locale) ; 76 contrôles | oui, sauf `consommation_cip_mensuelle` (régénérée en 35 s) |
| 3. Final | `dataset/data/final/` | `panel_fr` : 885 substances × 66 mois (04/2020 à 09/2025) = 58 410 lignes, 60 colonnes, aucune valeur vide ; `schema_panel.json` (rôle de chaque colonne) ; 70 contrôles dont des tests de non-fuite | oui |

Une variable d'une ligne (substance, mois *t*) n'utilise que ce qui était **publié à la fin du mois *t***. Les nouvelles
sources en attente passent par `dataset/data/candidates/` (procédure dans son [README](dataset/data/candidates/README.md)).

## Lancer le code

Il faut Python 3.11 ou plus récent (pandas 3 l'exige). L'environnement Python est à la racine ; **le code du dataset
se lance depuis le dossier `dataset/`**. Les tables nettoyées et le panel sont déjà dans le dépôt : on peut les lire
sans rien régénérer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd dataset
../.venv/bin/python -m collecte              # niveau 1 : télécharge tout dans data/raw/ (environ 15 min)
../.venv/bin/python -m nettoyage             # niveaux 2 et 3 : data/clean/, puis data/final/panel_fr.parquet (environ 1 min)
../.venv/bin/python -m analyse.faisabilite   # études chiffrées sur panel_fr
```

- **Dashboard (livrable 2)** : `python3 dashboard/lancer.py` (Windows : `python dashboard/lancer.py`), puis
  http://127.0.0.1:8050. Le lanceur crée son environnement et installe les dépendances la première fois. Le dashboard ne
  lit que `dashboard/donnees/` (voir [dashboard/README.md](dashboard/README.md)) ; après une mise à jour du dataset,
  `.venv/bin/python dashboard/construire_donnees.py` puis `.venv/bin/python dashboard/preparer_donnees.py`
  reconstruisent ces tables.
- Étapes isolées : `python -m collecte data_ansm`, `python -m nettoyage ansm_declarations controles panel`.
- La collecte peut être relancée : les fichiers déjà présents ne sont pas retéléchargés. Fin de la collecte et début du
  nettoyage : chaque fichier brut est comparé à son empreinte. Un fichier modifié, abîmé ou manquant arrête tout.
- Fin du nettoyage : contrôles des tables et du panel, puis copie datée des manifestes dans `dataset/manifestes/`.

## Organisation

```
README.md, requirements.txt, .venv/   à la racine
dataset/
├── DICTIONNAIRE.md, EXPLICATIONS.md, CHANGELOG_DATA.md
├── manifestes/           état des tables à chaque construction de référence
├── data/
│   ├── raw/              niveau 1 (non versionné)
│   ├── clean/            niveau 2 : 28 tables + manifeste.json
│   ├── final/            niveau 3 : panel_fr.parquet, schema_panel.json, manifeste.json
│   └── candidates/       zone d'attente des futures sources (vide ; procédure dans son README)
├── collecte/             niveau 1 : un script par source, empreintes, vérification
├── nettoyage/            niveaux 2 et 3 : une étape par fichier, contrôles, panel.py et schema_panel.py
└── analyse/              description, diagnostics, faisabilité, comparaison de modèles
dashboard/                livrable 2 : app.py (Dash), lancer.py, construire_donnees.py puis preparer_donnees.py, donnees/
livrables/
├── synthese/             synthèse de l'avancement (LaTeX ; PDF dans build/)
├── livrable1/            rapport du livrable 1 (LaTeX ; PDF dans build/)
└── livrable2/            zip du dashboard à rendre, plan, présentation HTML, briefs Codex
```
