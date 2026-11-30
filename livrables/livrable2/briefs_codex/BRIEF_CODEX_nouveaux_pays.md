# Brief pour Codex : sources de pénuries de médicaments pour 6 nouveaux pays

## Contexte
Projet de data science (cours DALAS) sur les pénuries de médicaments. Le dataset couvre déjà 7 pays (FR, IT, DE, NO,
SE, CZ, SK) sous forme d'**épisodes de pénurie** (une ligne = un médicament en pénurie, avec début et fin).
On veut ajouter : **Royaume-Uni (GB), Espagne (ES), Suisse (CH), Belgique (BE), Pays-Bas (NL), Luxembourg (LU)**.

## Ta mission : recherche et téléchargement uniquement
Ne modifie rien en dehors de `dataset/data/candidates/`. Ne touche pas aux dossiers `collecte/`, `nettoyage/`,
`dashboard/` ni `dash_app/`. Pas de pipeline de nettoyage : je m'en charge ensuite.

Pour chaque pays :
1. Identifier la **source officielle** qui publie les pénuries (agence du médicament ou registre national).
   Pistes à vérifier, sans les croire d'avance : GB (MHRA, NHS Business Services Authority), ES (AEMPS, CIMA,
   « listado de problemas de suministro »), CH (BWL / OFAE, drugshortage.ch), BE (AFMPS/FAMHP, « indisponibilités »),
   NL (Farmanco / KNMP, Meldpunt Geneesmiddelentekorten), LU (Ministère de la Santé, Direction de la santé).
2. Dire si les données sont **historisées** (épisodes passés avec dates de début et fin) ou seulement une **photo
   du jour**. C'est le point le plus important : une photo du jour est bien moins utile.
3. Télécharger les fichiers **tels que reçus** (CSV, XLSX, JSON, API) dans
   `dataset/data/candidates/<code_pays>/` (`gb`, `es`, `ch`, `be`, `nl`, `lu`). Ne pas les modifier.
   Nommer chaque fichier `AAAA-MM-JJ_<nom>` avec la date du jour de téléchargement.
4. Si une archive historique existe (Wayback Machine, anciens exports), le signaler et télécharger quelques
   exemples, sans moissonner massivement.

## Règles
- Sources publiques uniquement. Respecter robots.txt et les conditions d'usage ; pas de contournement de
  CAPTCHA ni de connexion. Si une source demande un compte, la noter et passer.
- Limiter le débit (au moins 1 seconde entre deux requêtes).
- Pas de scraping de masse : vérifier d'abord s'il existe un export ou une API.
- Ne rien inventer : si une source est introuvable, l'écrire.

## Livrable : `dataset/data/candidates/RAPPORT_sources.md`
Un tableau avec, par pays : nom de l'agence, URL de la page et du fichier, format, historisé (oui/non, depuis quelle
date), colonnes disponibles (nom du médicament, substance ou ATC, date de début, date de fin, cause, gravité),
fréquence de mise à jour, licence, fichiers téléchargés (chemin, taille, SHA-256) et difficultés rencontrées.
Terminer par un classement des pays du plus au moins exploitable.

## Ce dont j'ai besoin dans les colonnes (pour pouvoir les aligner plus tard)
`medicament`, `substance` ou `atc5`, `debut`, `fin` (ou statut en cours), `publication` si elle existe, `cause`.
