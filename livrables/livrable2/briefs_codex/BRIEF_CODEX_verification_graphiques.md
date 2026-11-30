# Brief pour Codex : vérifier par la recherche les comportements observés sur nos graphiques

## Contexte
Dashboard Dash d'un projet de data science (cours DALAS) sur les pénuries de médicaments dans 7 pays européens
(France, Italie, Allemagne, Norvège, Suède, Tchéquie, Slovaquie). Les données viennent de registres officiels ou de
photos archivées (Wayback Machine) de pages d'agences. Une ligne = un épisode de pénurie d'une présentation de
médicament (dosage, conditionnement). Le dashboard compte des **substances (code ATC5) en pénurie par mois**.
Fenêtre étudiée : 05/2021 à 09/2025. Code : `dash_app/app.py`, calcul : `dash_app/preparer_donnees.py`, données :
`dash_app/donnees/` (épisodes : `episodes.parquet`, colonnes `pays, debut, fin, atc5, cause, type_episode`).

## Ta mission : vérifier si ce que montrent nos graphiques correspond à la réalité
Pour chaque observation ci-dessous, cherche des sources externes (agence du médicament du pays, presse spécialisée,
rapports EMA / Commission européenne / OCDE, publications scientifiques) et dis si elle est **confirmée, infirmée ou
non vérifiable**. Distingue bien un **vrai phénomène** (vraies pénuries) d'un **artefact de mesure** (changement de
règle de déclaration, de format de page, nettoyage de liste, etc.). Cite chaque source (URL, date, ce qu'elle dit).
Ne rien inventer : si tu ne trouves rien, écris « non trouvé ».

Tu peux lire les fichiers du dépôt et calculer à partir de `dash_app/donnees/` pour appuyer tes réponses, mais **ne
modifie ni le code ni les données**. Écris seulement ton rapport.

## Observations à vérifier

1. **Hausse commune en 2022-2023.** Dans tous les pays, le nombre de substances en pénurie monte de 2021 à 2023.
   Cela correspond-il à la crise d'approvisionnement européenne documentée (énergie, matières premières, Ukraine,
   demande post-covid, infections pédiatriques hiver 2022-2023) ?
2. **Suède.** Le nombre d'épisodes de pénurie déclarés passe d'environ 830 (2021) à 2 590 (2023) ; les substances
   distinctes de 359 à 661. La date de publication passe de « le jour du début » à 3-10 jours **avant** le début en
   2023-2025. Une loi suédoise du 1er juillet 2023 prévoit des sanctions pour déclaration tardive. Vérifier :
   changement de règle de déclaration (Läkemedelsverket, « restanmälan »), évolution du comptage, et si la hausse
   est un vrai phénomène ou un effet de déclaration.
3. **France, chute fin 2023.** Le nombre de substances en pénurie passe de 213 (08/2023) à environ 140 (début 2024).
   48 épisodes sont clôturés le même jour, le 03/11/2023. Vérifier : l'ANSM a-t-elle nettoyé sa liste ou changé sa
   méthode à cette date ? Y a-t-il eu une vraie amélioration ?
4. **France, rupture de format en 04/2021.** La page ANSM change de format entre le 03/03/2021 et le 05/04/2021
   (ancien site, nouveau site) et le nombre d'épisodes en cours chute de 202 à 108. Vérifier : le périmètre a-t-il
   changé (médicaments d'intérêt thérapeutique majeur, ruptures vs tensions) ?
5. **Définitions nationales.** Vérifier la définition de « pénurie » dans chaque pays (ANSM, AIFA, BfArM, DMP
   Norvège, Läkemedelsverket, SÚKL Tchéquie, ŠÚKL Slovaquie) et si l'unité déclarée est le produit, la présentation
   ou la substance. La France est basse (environ 140 substances) et l'Italie haute (environ 490) : est-ce la
   définition ou la réalité ?
6. **Italie.** Pas de photos archivées entre 06 et 10/2023 ni avant 11/2021, et une clôture groupée de 1 362 épisodes
   le 12/04/2021. Vérifier : l'AIFA a-t-elle purgé ou republié sa liste (« elenco medicinali carenti ») à ces dates ?
7. **Tchéquie et Slovaquie plates après 2023** alors que la Suède et l'Italie restent hautes. Réel ou effet de
   déclaration ?
8. **Norvège** : registre annuel, série s'arrête en 06/2024. Que s'est-il passé (changement de système DMP) ?
9. **Allemagne** : données seulement depuis 07/2024. Le BfArM a-t-il changé de système ? Pourquoi pas d'archives
   plus anciennes ?
10. **Covid (2020-2021)** : que disent les sources sur les pénuries pendant le covid en Europe ? Sont-elles cohérentes
    avec ce que nos séries Suède, Tchéquie, Slovaquie montrent avant 2021 (disponibles dans `episodes.parquet`) ?

## Règles
- Sources publiques uniquement, pas de contournement de CAPTCHA, débit limité (1 seconde entre deux requêtes).
- Priorité aux sources officielles et revues par les pairs ; marquer clairement ce qui est presse ou blog.

## Livrable : `dash_app/RAPPORT_verification_graphiques.md`
Un tableau : numéro de l'observation, verdict (confirmée / infirmée / non vérifiable, réel ou artefact), explication
en 2-3 phrases, sources (liens). Terminer par la liste des **corrections ou annotations** à ajouter au dashboard,
classées par importance.
