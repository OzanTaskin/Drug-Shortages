# Zone d'attente des nouvelles sources

Ce dossier reçoit ce qui n'est **pas encore** dans le dataset : fichiers en cours d'examen et tables candidates.
Rien ici n'est lu par `python -m nettoyage`, et son contenu n'est pas versionné (seul ce README l'est).

Il est **vide** depuis la version fixe du 24/11/2026 : les pistes examinées ce jour-là sont décrites, avec leurs
résultats, dans `EXPLICATIONS.md` (section 2, « Pistes examinées et écartées »).

## Brancher une source qui revient validée

1. **Collecte** : un script `collecte/<source>.py` sur le modèle de `collecte/data_ansm.py` (fonction `collecter(session)`,
   téléchargement par `commun.telecharger`, donc empreinte SHA-256 dans `data/raw/manifeste.csv`), ajouté à
   `collecte/__main__.py`. Lancer `python -m collecte <source>` : la vérification des empreintes doit passer.
2. **Nettoyage** : un module `nettoyage/<table>.py` avec une fonction `construire()` qui écrit la table par
   `commun.enregistrer` (manifeste) et ses contrôles ; l'ajouter à `ETAPES` dans `nettoyage/__main__.py`, et à
   `GRAINS` / `TABLES_ATC5` dans `nettoyage/controles.py` si la table a une clé et des ATC5.
3. **Panel** (seulement si la source a une **date de publication** par ligne) : déclarer les nouvelles colonnes dans
   `nettoyage/schema_panel.py` (rôle, famille, questions), les calculer dans `nettoyage/panel.py` avec la règle
   « publié à la fin du mois t », et ajouter un recalcul indépendant et un test de non-fuite dans `panel.controler`.
4. **Documentation** : DICTIONNAIRE.md (colonnes), EXPLICATIONS.md (source et choix), une ligne dans CHANGELOG_DATA.md.
5. **Reconstruire** : `python -m nettoyage <table> controles panel`, puis `python dashboard/construire_donnees.py`.
