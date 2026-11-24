# Explications détaillées

Ce document accompagne le code et le rapport TME4
([Rapport-DALAS-Deliverable1.pdf](../livrables/livrable1/build/Rapport-DALAS-Deliverable1.pdf)). Il explique **ce que contient le
dataset, comment il est construit et pourquoi**, en s'appuyant sur les cours *Building a Dataset from a
Warehouse* (28/09) et *Data Families, Storage Formats and Databases* (05/10). Pour lancer le code, voir le
[README](../README.md) ; pour l'historique des changements de données, [CHANGELOG_DATA.md](CHANGELOG_DATA.md).

Les chiffres viennent de l'exécution du 22/10/2026 (`manifestes/niveau2_2026-10-22.json`).

**Sommaire**
1. [Le projet et les questions](#1-le-projet-et-les-questions)
2. [Les sources](#2-les-sources)
3. [Du brut aux tables : trois niveaux](#3-du-brut-aux-tables--trois-niveaux)
4. [Les choix de construction](#4-les-choix-de-construction)
5. [Pourquoi ainsi : ce que les cours disent de notre cas](#5-pourquoi-ainsi--ce-que-les-cours-disent-de-notre-cas)
6. [La suite : la table d'entraînement](#6-la-suite--la-table-dentraînement)
7. [Limites](#7-limites)

---

## 1. Le projet et les questions

Depuis 2021, les pénuries de médicaments se multiplient en Europe. Les agences publient la liste des
pénuries **en cours**, mais personne ne publie de prévision.

**Questions figées le 24/11/2026**, après les études de faisabilité (section 6) :

| | Question | Données | Colonnes du panel |
|---|---|---|---|
| **P, 1. principale** | Parmi les substances commercialisées en France sans pénurie récente, lesquelles entreront en pénurie dans les 3 mois ? Formellement : pour une substance (ATC5) calme au mois *t* (ni affichée sur la page ANSM depuis 12 mois, ni signalée l'année publiée), y aura-t-il au moins un signalement de rupture à l'ANSM entre *t*+1 et *t*+3 ? Les caractéristiques qui rendent une substance vulnérable se lisent dans ce modèle. | sources françaises | cible `cible_nouvelle_pub_12m` sur `calme_pub_12m == 1` ; variables de rôle `variable` et question `P` dans `schema_panel.json` |
| **D, 2. diffusion** | Quand un médicament d'un groupe générique (ses vrais substituts) est en pénurie, le risque monte-t-il pour les autres médicaments du groupe, et leurs ventes augmentent-elles ? | signalements (CIS depuis 2022), `ansm_declarations` (CIS 2021-2024), ventes par présentation et par mois `consommation_cip_mensuelle` (Medic'AM), groupes génériques de la BDPM | `consommation_cip_mensuelle` ; au niveau substance : famille diffusion |
| **G, 3. gravité** | Parmi les pénuries déclarées, lesquelles deviennent des ruptures avérées plutôt qu'un simple risque ? | `ansm_declarations` (classification et cause, 2021-2024), à relier aux signalements par médicament (tolérance de 90 jours) | cible à construire |
| **E, complémentaire** | Pour une pénurie qui touche plusieurs pays, qui la déclare en premier, et avec quel délai la France suit-elle ? | registres européens (`shortage_events`) | famille Europe |

Mesures de la question principale : AUC, PR-AUC, et **gain sur les 30 substances les mieux classées chaque mois**
(taux de réussite parmi elles divisé par le taux de base), en validation glissante (test 2022, 2023, 2024, 2025 ;
entraînement strictement antérieur, écart de 3 mois), comparées au hasard et à l'historique seul. La version
facile (`cible`, toutes les substances) sert de repère avec la littérature.

**Pourquoi la France est au centre.** C'est le seul pays dont nous avons l'univers complet des
médicaments commercialisés (la BDPM), donc aussi ceux qui ne sont **jamais** en pénurie. Sans eux, un
modèle ne verrait que des cas positifs. L'Italie et l'Allemagne ne publient que leurs listes de pénuries :
elles servent de **signaux**, en colonnes du panel français.

**Résultat de D (24/11/2026, `python -m analyse.diffusion`).** Étude d'événements appariée au grain du médicament :
quand un médicament d'un groupe générique entre en pénurie, un substitut calme du groupe entre en pénurie dans les
3 mois avec une probabilité plus haute que le même substitut à un mois témoin de la même période (±12 mois) :
+1,1 point (7,8 % contre 6,7 %, data.ansm), +0,8 point pour les ruptures avérées (3,9 % contre 3,0 %), +1,1 point avec
les signalements annuels (9,0 % contre 7,9 %) ; intervalles à 95 % tous au-dessus de 0, et même effet en ne gardant que
les substituts d'un autre laboratoire. Les ventes mensuelles des substituts ne bougent pas (−0,3 %, ±1 %) : Medic'AM,
en date de remboursement, ne voit pas la rupture elle-même (les ventes du médicament en pénurie ne baissent pas non plus).

**Comment on teste D et E.** D par une étude d'événements au niveau des groupes génériques (risque des autres
médicaments du groupe après une pénurie, comparé à des mois témoins de la même période). E par l'ordre
d'arrivée des pénuries d'une même substance entre pays, sur les seuls mois où chaque source est fiable.

**Ce qu'on ne prétend pas faire** : prédire la date exacte d'une pénurie, prédire les pénuries des autres
pays (leur univers de médicaments n'est pas disponible), expliquer les causes industrielles précises.

---

## 2. Les sources

Toutes sont publiques et officielles, collectées par `python -m collecte` (05/10/2026, signalements le
22/10/2026) : 289 fichiers, environ 500 Mo.

### France : ce qu'on prédit

| Source | Contenu | Rôle |
|---|---|---|
| **Signalements ANSM** (`ansm_signalements/`, classeurs Excel) | Les déclarations de rupture ou de risque de rupture envoyées par les laboratoires : 22 501 lignes de 2019 à 2025 (1 504, 2 446, 2 167, 3 761, 4 925, 3 809, 3 889 par an), avec date, laboratoire, médicament, substance, et le code CIP13 depuis 2022 | **La cible.** C'est l'historique officiel, immuable. Limites : médicaments d'intérêt thérapeutique majeur (MITM) seulement ; ni date de fin ni statut ; publié une fois par an |
| **Page ANSM** « Disponibilité des produits de santé » (`ansm/actuel/`, HTML) | Les pénuries publiées aujourd'hui (environ 300 fiches) : statut (rupture, tension, remise à disposition), date, médicament, substance | Historique récent (via les archives), gravité, durée |
| **BDPM** (`bdpm/actuel/`, fichiers texte) | L'univers complet : 15 883 médicaments (CIS), 20 923 boîtes (CIP13), 32 439 lignes de composition, 10 737 lignes de groupes génériques, 7 710 médicaments MITM avec leur ATC, les pénuries en cours | Univers de prédiction, structure du marché, criticité |
| **Open Medic** (`open_medic/`, CSV zippés) | Boîtes remboursées par an, 2019-2025 (environ 1,9 million de lignes par an), avec la classification ATC complète | La demande, et les codes ATC (l'export de l'OMS est payant) |

### France : gravité et causes des déclarations (data.ansm, ajouté le 24/11/2026)

| Source | Contenu | Rôle |
|---|---|---|
| **data.ansm** (`data_ansm/`, 4 classeurs transmis le 02/03/2026, page en ligne le 03/03/2026) | `historique-ruptures` : 12 465 déclarations du 04/05/2021 au 31/12/2024, avec code CIS, cause déclarée (12 libellés, 8 familles) et classification rupture / risque ; statistiques annuelles depuis 2014 ; patients traités par médicament | Cible de gravité (rupture avérée), causes, diffusion entre médicaments (CIS sur toute la période). Observable seulement depuis sa mise en ligne : jamais une variable avant 03/2026 |

### Pistes examinées et écartées (24/11/2026)

Chaque piste a été mesurée sur la question principale avec le même protocole (même forêt aléatoire avec et sans la
source, validation glissante 2022-2025, intervalle à 95 % par rééchantillonnage des substances). Aucune n'améliore la
prédiction ; les fichiers et scripts d'essai ont été retirés du dépôt (leurs lignes restent dans le manifeste brut,
`collecte/verification.py`, `SOURCES_RETIREES`).

| Piste | Source | Apport (ΔAUC) |
|---|---|---|
| Lieux de production des principes actifs (56 % des certificats en Inde ou en Chine) | EDQM, certificats CEP, et Wikidata pour les ATC | +0,000 [−0,003 ; +0,004] |
| Retraits et suspensions de certificats | EDQM | −0,002 |
| Laboratoires qui quittent le marché | BDPM historisée (sans photo de 06/2020 à 05/2024) | −0,003 |
| Pénuries aux États-Unis | openFDA (pénuries en cours seulement) | −0,001 |
| Importations de principes actifs | Eurostat Comext | −0,001 [−0,018 ; +0,021] |
| Épidémies (grippe, infections respiratoires, diarrhées) | réseau Sentinelles | −0,004 [−0,012 ; +0,004] |
| Informations de la BDPM, arrêts ANSM, ventes par présentation au grain substance | audit ChatGPT | ≤ +0,003 |
| Archives AIFA et DMP, Tchéquie avant 2018, tarifs UCD | collectés le 24/11 | non branchés (question E secondaire, dates de publication non prouvées) |

Essai complémentaire : la question principale au grain du médicament (CIS, 2022-2025). Les informations propres au
médicament aident (AUC 0,63-0,65 contre 0,54-0,60 pour le modèle par substance appliqué aux médicaments), mais deviner
le produit précis reste plus difficile que la substance (environ 1,9 fois le hasard contre 2,8). Gardé pour plus tard.

### Europe : les signaux (question E)

| Source | Contenu |
|---|---|
| **AIFA** (Italie, CSV) | environ 2 500 pénuries, avec code ATC, dates, raison et équivalents |
| **BfArM** (Allemagne, CSV) | 963 déclarations, avec ATC, dates et **raison** de la pénurie |
| **Läkemedelsverket** (Suède, XML ouverts, en cours + historique) | interruptions de vente depuis 2018, avec **date de publication**, début, fin réelle, cause, ATC (91 %) |
| **SÚKL** (Tchéquie, « Market report », interface JSON) | déclarations d'interruption, de reprise et d'arrêt depuis 2018 (2009 dans la source), avec **date de déclaration**, date d'effet, reprise prévue, ATC |
| **ŠÚKL** (Slovaquie, export CSV du portail public) | déclarations d'interruption, de reprise et d'arrêt depuis 04/2019, avec **date de dépôt** et date d'effet ; ATC repris de la liste des médicaments du ŠÚKL (96 %) |
| **DMP** (Norvège, XLSX annuels, via la Wayback Machine) | registre des pénuries 2019 → 12/07/2024 : 6 499 épisodes, avec **date de déclaration**, période, cause, statut, ATC (97 %) |
| **Liste critique de l'UE** (EMA, XLSX) | 299 substances critiques, avec code ATC5 et **date d'inscription** (12/2023 → 2025) |

**Sources écartées.** L'Espagne (API CIMA) ne donne ni historique ni code ATC ; les 85 pénuries suivies par
l'EMA n'apportaient rien. Collectées au début, elles ont été retirées le 15/10/2026. Seule la liste
critique de l'UE a été gardée, parce que sa date d'inscription la rend utilisable sans fuite.

**Pays examinés le 09/11/2026.** Retenus : Norvège, Suède, Tchéquie et Slovaquie (ci-dessus), les seuls registres trouvés
avec un historique complet, une date de publication et l'ATC. Écartés :
- Finlande (Fimea) : fichier ouvert, mais pénuries en cours seulement, sans ATC, 4 archives depuis 11/2024 ;
- Espagne (CIMA) : l'interface ne donne que les problèmes en cours (921), la page publique archivée est vide
  (données chargées par JavaScript) ;
- Autriche (BASG) : registre en cours seulement (561 fiches, presque toutes de 2025-2026) ; l'interface de
  données exige un jeton interne au site ;
- Belgique (PharmaStatus), Pays-Bas (Farmanco), Suisse, Portugal, Grèce : pas d'export historique trouvé ;
- Irlande (HPRA) : liste archivée de 2019 à 01/2023 (environ 90 pénuries par photo, sans ATC) : possible plus
  tard, apport faible ;
- Allemagne : la page web du BfArM est archivée depuis 2021, mais ses données sont chargées par JavaScript ;
- Pologne : liste « anti-exportation » des médicaments menacés d'indisponibilité, en PDF tous les deux mois :
  un risque, pas une pénurie constatée ; non intégrée ;
- Slovénie, Lettonie, Estonie, Hongrie, Islande : pénuries visibles dans le registre des médicaments à l'état du
  jour, sans historique téléchargeable trouvé ; Croatie : fichier du jour ; Lituanie : tableau depuis 04/2026
  seulement ; Roumanie : notifications en PDF ; Bosnie-Herzégovine : registre injoignable ; Danemark : signalé
  dans les listes de prix (Medicinpriser), historique non vérifié ;
- agrégateurs : ShortageWatch (CSV du jour seulement, historique payant), Mobidoctor (accès refusé), EDJNet
  (22 107 pénuries 2018-2023, pas de téléchargement) : non utilisables comme source historique.

### L'historique : les archives de la Wayback Machine (`wayback/`)

Le problème central du projet : une pénurie terminée **disparaît** des listes. Nous avons récupéré une
archive par mois des listes, ce qui permet de reconstruire ce qui était publié à chaque date passée.

| Archives | Nombre | Période | Usage |
|---|---:|---|---|
| Page ANSM, ancien site | 52 | 02/2015 → 03/2021 | épisodes de pénurie en France avant le site actuel |
| Page ANSM | 62 | 04/2021 → 09/2026 | épisodes de pénurie en France (dont 2 mois pris sur la même liste triée autrement) |
| Liste italienne | 54 | 08/2019 → 10/2026 | épisodes en Italie (7 photos de 2019-2021 sous les adresses versionnées du fichier ; mensuelle depuis 10/2021) |
| Registre norvégien | 6 | 2019 → 07/2024 | épisodes en Norvège (un classeur par an, archivé) |
| Liste allemande | 12 | 07/2024 → 09/2026 | épisodes en Allemagne (historique court) |
| Disponibilité BDPM | 11 | 12/2023 → 03/2026 | date de début exacte des pénuries françaises |
| BDPM : médicaments, boîtes, génériques | 41 + 39 + 41 | 02/2015 → 03/2026 | le marché **tel qu'il était** à chaque date |

**Archives tronquées.** La Wayback Machine a coupé à exactement 1 Mio (1 048 576 octets) 51 des 121
archives de la BDPM, surtout entre 2019 et 2025 : le fichier s'arrête au milieu d'une ligne, avec environ
5 300 médicaments au lieu de 14 000. Elles restent dans le brut (on n'y touche jamais) mais sont écartées
au nettoyage. Photos complètes des médicaments : 2015 → 06/2020, puis 05/2024 → 2026 (celle du 28/09/2022 fait 1 Mio pile et se termine par hasard sur une fin de ligne : elle est aussi écartée, d'où un test sur la taille exacte et pas seulement sur le dernier caractère). Les
archives ANSM, AIFA et BfArM ne sont pas touchées.

---

## 3. Du brut aux tables : trois niveaux

```
NIVEAU 1 : BRUT            NIVEAU 2 : NETTOYÉ              NIVEAU 3 : FINAL (à faire)
data/raw/                  data/clean/                     data/final/
fichiers tels que     →    tables reliées entre elles  →   table d'entraînement
téléchargés                (une ligne = un objet)          (une ligne = une substance × un mois)
```

| Niveau | Règle | Pourquoi |
|---|---|---|
| **Brut** | Les octets reçus sont écrits tels quels, chaque fichier est tracé dans `data/raw/manifeste.csv` (URL, date, taille, SHA-256), et les empreintes sont revérifiées avant chaque nettoyage | Preuve et reproductibilité : les sites changent, notre copie non. Une correction se fait dans le code, jamais dans le fichier |
| **Nettoyé** | Une table Parquet par objet, colonnes au même format pour toutes les sources, contrôles à chaque construction, chaque table tracée dans `data/clean/manifeste.json` | Chaque source a son format (HTML, CSV en latin-1, Excel…) : on règle ces différences une fois, ici |
| **Final** | Une table construite pour **une** question, sans fuite d'information | Voir la section 6 |

### Les 22 tables nettoyées (`python -m nettoyage`, environ 30 s)

**La table centrale**

| Table | Une ligne = | Lignes |
|---|---|---:|
| **`shortage_events`** | un épisode de pénurie dans un pays (FR, IT, DE) : substance, ATC5, ATC4, début, **publication**, fin, **fin connue le**, en cours, type, gravité, criticité, raison, `debut_connu`, `censure_gauche` | 16 769 |
| **`ansm_signalements`** | un signalement d'un laboratoire à l'ANSM, avec son ATC5 et la méthode de rapprochement | 22 501 |
| **`penuries_fr_mensuel`** | une substance × un mois : signalements, laboratoires signalants, pénuries affichées, nouvelles pénuries, gravité maximale | 146 475 |

**Les dimensions**

| Table | Une ligne = | Lignes |
|---|---|---:|
| `produits` | un médicament français (CIS) avec son ATC5 | 15 883 |
| `atc` | un code ATC5 avec ses niveaux 1 à 4 et leurs libellés | 1 333 |
| `consommation` | un ATC5 × une année : boîtes et montants remboursés | 8 045 |
| `cip_atc` | une boîte (CIP13) avec son ATC5 | 15 963 |
| `ue_liste_critique` | une substance critique pour l'UE, avec sa date d'inscription | 299 |
| `bdpm_specialites`, `bdpm_presentations`, `bdpm_compositions`, `bdpm_generiques`, `bdpm_mitm` | la BDPM du jour | 7 711 à 32 439 |
| `bdpm_specialites_historique` | une **version** d'un médicament, valable sur `[valid_from, valid_to)` | 36 200 |
| `bdpm_presentations_historique` | une version d'une boîte | 38 776 |
| `bdpm_generiques_historique` | une version de l'appartenance d'un médicament à un groupe générique | 15 810 |

**Les tables intermédiaires**, gardées pour vérifier chaque étape : `ansm_observations` (17 700 : une
fiche vue sur une photo), `ansm_fiches` (1 470), `ansm_episodes` (1 599), `bdpm_dispo_observations`
(10 807), `europe_observations` (171 552), `europe_episodes` (15 170).

### Les contrôles (`nettoyage/controles.py`, dernière étape)

34 contrôles, dont le premier en échec arrête la construction :

- **clé unique** dans 13 tables (sinon doublons, et jointures qui multiplient les lignes) ;
- **codes ATC5 valides** (7 caractères) dans 6 tables ;
- **intervalles** des tables historisées sans chevauchement, et une seule version en cours par objet ;
- **totaux conservés** : signalements avec ATC = total du panel mensuel ; épisodes français et européens
  tous présents dans `shortage_events` ;
- **part des lignes sans ATC5** mesurée et plafonnée : 1,4 % des signalements, 7,1 % des fiches ANSM,
  6,3 % des épisodes ;
- **dates de connaissance** : chaque épisode a une date de publication, chaque épisode terminé une date
  de fin connue, jamais avant sa publication.

---

## 4. Les choix de construction

| Problème | Choix | Conséquence |
|---|---|---|
| L'ANSM et la BDPM ne donnent pas l'ATC | ATC par Open Medic (8 220 médicaments commercialisés), puis la liste MITM (1 519), puis un médicament aux **mêmes substances** (1 272) | 81 % des 13 650 médicaments commercialisés ont un ATC (le reste : surtout de l'homéopathie), soit 1 514 substances |
| La liste MITM donne parfois un code de classe (« B05XC ») au lieu d'une substance | Seuls les codes à 7 caractères sont gardés | pas de fausse substance |
| Les fiches ANSM n'ont pas de code médicament | Rapprochement en 4 voies, de la plus sûre à la moins sûre : lien exact donné par la BDPM (800), nom identique (245), substance (126), marque (195) | 93 % des fiches ont un ATC5 ; la voie utilisée est gardée |
| Les signalements n'ont pas d'ATC, et pas de code avant 2022 | CIP13 → BDPM (16 162), nom (4 100), substance (1 651), marque (254), Open Medic (10) | 98,6 % des signalements ont un ATC5 |
| La date affichée par l'ANSM est une date de **mise à jour** | Début = date de mise à jour à la première apparition (elle tombe entre deux photos dans 98,5 % des cas), remplacée par la date exacte de la BDPM quand elle existe (556 épisodes) | début fiable au mois près |
| Une fiche peut repasser en pénurie | Chaque retour après une remise à disposition est un **nouvel épisode** | 1 599 épisodes pour 1 432 fiches |
| Pénurie apparue et résolue entre deux photos | Gardée, avec un début seulement borné (`debut_connu` = faux) | 189 épisodes |
| Épisode déjà en cours à la première archive | `censure_gauche` = vrai, dans les trois pays | exclu des durées et des nouvelles pénuries (FR 191, IT 1 224, DE 434) |
| Italie : l'AIFA révise la date de début d'une pénurie déjà listée | Un épisode = une présence continue sur la liste, pas « médicament + date de début » | 10 035 pénuries au lieu de 11 046 faux épisodes |
| Allemagne : déclaration initiale « N/A » pour un quart des lignes | « N/A » traité comme vide : la ligne est sa propre déclaration initiale | 2 000 pénuries au lieu de 1 323 (toutes ces lignes formaient un seul faux épisode) |
| Italie : « arrêt définitif de commercialisation » | Ce n'est pas une pénurie : `type_episode` = `arret_definitif` | 3 135 épisodes exclus de la cible |
| Italie : pas de colonne ATC avant fin 2024 | ATC repris du même code AIC, puis de la même substance | 94 % des épisodes italiens ont un ATC |
| Fin connue seulement entre deux photos | `fin` = dernière photo où l'épisode est publié, `fin_au_plus_tard` = photo suivante | 716 épisodes italiens commencent après leur `fin` : annonce retirée, ou pénurie plus courte que l'intervalle entre deux photos |
| La BDPM du jour ne décrit pas le passé | Dimensions historisées à partir des archives complètes | voir section 5 |
| Montants en euros | arrondis au centime | deux exécutions identiques donnent des tables identiques |

---

## 5. Pourquoi ainsi : ce que les cours disent de notre cas

### 5.1 Notre situation est l'inverse de celle du cours

Le cours 1 part d'un data scientist qui lit un entrepôt **déjà construit** par d'autres. Nous n'en avons
pas. Les « systèmes opérationnels » sont les sites des agences, qui écrasent l'état passé à chaque mise à
jour : une pénurie terminée disparaît. C'est le problème de l'`UPDATE` qui efface l'historique (diapo 10),
sauf qu'ici personne n'a prévu d'historiser.

Nous jouons donc les deux rôles : l'équipe qui construit l'entrepôt (collecte, nettoyage, historisation)
et le data scientist qui en extrait la table d'entraînement. Les archives Wayback jouent le rôle des
chargements successifs ; nos photos datées, jamais réécrites, donnent l'équivalent du *time travel* (diapo
66). Ce n'est pas vrai des sites : l'AIFA a retiré environ 1 500 entrées anciennes en 2026, un exemple
réel de données modifiées après chargement (diapo 64).

### 5.2 Ce que représente une ligne

Un nom de table ne dit pas ce qu'est une ligne (diapo 25), et le choix du grain est irréversible (diapo 24).
Nos tables de faits ne sont pas de même nature :

| Table | Nature | Conséquence |
|---|---|---|
| `ansm_signalements` | fait **transactionnel** : écrit une fois, jamais modifié | la source la plus sûre pour le label |
| `ansm_observations`, `europe_observations` | photos périodiques en **format long** (cours 2, diapo 31) | les épisodes se reconstituent par la présence sur les photos successives |
| `shortage_events` | fait **complété après coup** (*accumulating snapshot*, diapo 51) | la fin n'est pas connue quand l'épisode commence : voir 5.3 |
| `penuries_fr_mensuel` | photo mensuelle agrégée | mélange un **stock** et des **flux** |

- **Un signalement n'est pas une pénurie.** 250 lignes du classeur sont identiques, et 1 492 signalements
  portent sur un médicament déjà signalé le même mois. Compter des signalements mesure l'activité de
  déclaration, comme compter des lignes d'articles n'est pas compter des paniers. D'où une **cible
  binaire** : au moins un signalement dans la fenêtre.
- **Le grain du panel : une substance × un mois.** L'ATC5 est la seule clé commune aux trois pays, et
  c'est le niveau auquel la question est posée. On perd la distinction injectable / orale pour une même
  substance, sauf à en faire une variable agrégée.
- **Stock et flux.** Le nombre de pénuries affichées un mois donné est un stock : l'additionner sur douze
  mois compterait douze fois une pénurie longue (diapo 40). On le lit à une date ou on en prend la
  moyenne. Les signalements et les nouvelles pénuries sont des flux, qu'on additionne.

### 5.3 La règle de la date d'observation *d* : le cœur du projet

Un modèle de prédiction s'utilise à une date donnée pour parler d'un futur inconnu. Pour qu'il apprenne,
chaque exemple doit recréer **exactement la situation de quelqu'un placé à cette date** (diapos 1 à 3 et 11) :

```
                          d (date d'observation)
                          │
  ── ce qu'on voyait ─────┼──── ce qui s'est passé ensuite ──→ temps
     avant d              │     après d
     = variables (X)      │     = label (y)
```

Une ligne de la table d'entraînement sera **(une substance, un mois *d*)**. Pour l'amoxicilline au
1er novembre 2022, le **label** demande s'il y a eu au moins un signalement entre le 1er novembre 2022
et le 31 janvier 2023 ; les **variables** ne contiennent que ce qu'on pouvait savoir le 31 octobre au
soir.

Si une variable contient une information postérieure à *d*, le modèle s'entraîne avec la réponse sous
les yeux : excellent à l'entraînement, inutilisable en réalité. Dans le TP MegaStore, une seule variable
de ce type fait passer l'AUC de 0,86 à 1,00. Et **aucune erreur n'apparaît** : seul un raisonnement sur la
date à laquelle chaque colonne devient connue la détecte (diapo 48).

Notre réponse est structurelle : **chaque information porte deux dates, celle de l'événement et celle
où il devient connu**, et les variables ne lisent que la seconde.

| Date d'un épisode | Sens | Utilisable pour une variable à *d* ? |
|---|---|---|
| `debut` | début déclaré | **non** : en France, la date exacte vient parfois de la BDPM après coup (22 jours avant la publication en médiane) ; en Italie, 49 % des pénuries sont annoncées **avant** leur début |
| `publication` | première photo où l'épisode apparaît | **oui** |
| `fin` | fin de la pénurie | seulement si `fin_connue_le < d` |
| `fin_connue_le` | photo où l'on voit que l'épisode est terminé | autorise la lecture de `fin` et de la durée |

Deux exemples au 1er novembre 2022 : une pénurie française qui commence le 15 octobre selon la BDPM mais
n'apparaît sur la page ANSM que le 3 novembre était invisible au 31 octobre (lire `debut` serait une
**fuite**) ; une pénurie italienne prévue au 1er décembre et annoncée en octobre était déjà visible (lire
`debut` ferait **perdre** un signal réellement disponible, celui que Q2 cherche à mesurer).

**Les dimensions changent aussi : la BDPM historisée.** Décrire le marché de 2022 avec la BDPM de 2026
serait une fuite : un générique retiré *à cause* d'une pénurie aurait disparu du passé (diapo 48). Les
tables `bdpm_*_historique` donnent une ligne par version, valable sur `[valid_from, valid_to)` (dimension
de type 2, diapo 46), que la table d'entraînement joindra par une **jointure as-of** sur le médicament et
la date d'observation (diapo 49). Deux écarts avec le cours :

- **les versions sont déduites de photos**, pas d'un journal des modifications : `valid_from` est la
  photo où l'on voit le changement pour la première fois. La date est approchée par excès : on perd en
  précision, jamais dans le sens de la fuite ;
- **les archives tronquées sont écartées** : elles feraient disparaître puis réapparaître des milliers
  de médicaments. Entre 06/2020 et 05/2024, l'état du marché est celui de la dernière photo complète.

Pas de clé de substitution : dans le cours, elle relie un fait à l'état de la dimension au moment du
fait. Nos faits ne sont pas reliés à la BDPM ; c'est la cohorte qui le sera, par la date d'observation.

**La latence de publication (diapos 8 et 52).** Les signalements sont publiés en classeurs annuels, au
plus tôt au printemps suivant : ceux de 2024 et 2025 ont été mis en ligne le 1er avril 2026, ceux de 2021
à 2023 sont regroupés dans un classeur mis en ligne en octobre 2025. **Un signalement devient public au
moins trois mois après sa date, souvent plus d'un an.** Le cours distingue deux usages de la même donnée :

- **pour entraîner**, hors ligne, la latence ne gêne pas : les signalements font un très bon **label** ;
- **pour prédire** au mois courant, un signalement récent n'est pas encore publié. Une variable
  « signalements des trois derniers mois » serait remplie à l'entraînement et vide en production.

Conséquence : l'historique **récent** d'une substance viendra de la page ANSM (publiée en continu, datée
par `publication`) ; les variables tirées des signalements ne porteront que sur des années déjà publiées
à *d*. Même logique pour Open Medic (une année n'est complète qu'après sa fin : on utilise l'année
précédente) et pour la liste critique de l'UE (comptée à partir de sa date d'inscription). Reste la liste
MITM et les compositions, connues seulement à leur état de 2026 : risque faible (une substance devient
rarement MITM) mais réel, que nous signalons comme limite.

### 5.4 Jointures, valeurs manquantes et totaux

- **Agréger avant de joindre.** Le tableau mensuel agrège chaque source au grain substance × mois, puis
  les joint : joindre ligne à ligne aurait multiplié les lignes (diapos 41-42).
- **Jointures à gauche.** Toutes les jointures partent de la liste complète des substances avec
  `how="left"` : `pd.merge` fait par défaut une jointure interne (cours 2, diapo 14), qui aurait supprimé
  sans message les substances jamais en pénurie, c'est-à-dire la classe négative (cours 1, diapo 36).
- **Vide n'est pas zéro.** Un mois couvert sans signalement vaut 0 ; un mois que la source ne couvre pas
  reste vide (diapo 37). Remplacer ces vides par 0 dirait « pas de pénurie » là où l'on ne sait pas.
- **Lignes sans substance.** Le cours remplace une clé introuvable par une ligne « Unknown » (diapo 27).
  Nous ne le faisons pas : notre table est indexée par substance, et une ligne sans substance ne peut être
  rattachée à aucune ligne du panel. Nous appliquons l'autre moitié de la règle : **mesurer** la part
  perdue et la plafonner (section 3).
- **Totaux réconciliés.** Comparer un total avant et après une étape ne voit pas deux erreurs de sens
  opposé (diapo 44) : les contrôles vérifient à la fois des totaux et des nombres de lignes.

### 5.5 Des séries qui ne sont pas homogènes dans le temps

Un volume qui saute vient souvent d'un changement de source ou de périmètre (diapo 30). Les signalements
doublent entre 2021 (2 167) et 2023 (4 925) : crise réelle des antibiotiques, mais aussi obligations de
déclaration renforcées. L'Allemagne n'a d'archives qu'à partir de 07/2024. L'Italie a purgé ses anciennes
entrées en 2026. D'où : l'**année** comme variable, un indicateur « pays observé à *d* » avec chaque
variable européenne, et l'apport de Q2 mesuré sur la période où les signaux existent.

### 5.6 Stockage et formats (cours 2)

| Critère | Notre réponse | Conséquence |
|---|---|---|
| Volume | 500 Mo de brut, mais la plus grosse table nettoyée tient en 33 Mo de mémoire ; le panel final fera environ 10 Mo | pandas + Parquet ; seule Open Medic (1,9 million de lignes par an) est lue **par morceaux** de 500 000 lignes, car l'opération (une somme) se calcule par morceaux |
| Relations | les jointures sont faites une fois, à la construction | pas de base de données ; SQLite avec un index seulement si le dashboard refait les mêmes jointures à chaque interaction |
| Collaboration | deux personnes, jamais deux écrivains sur la même table : chacun régénère les données à partir du même code | git pour le code ; pas de PostgreSQL |
| Structure | schémas fixes, une fois la page HTML de l'ANSM aplatie en tableau | tables Parquet ; pas de base de documents |

- **Types déclarés, jamais devinés.** Les fichiers BDPM sont lus en texte : CIS et CIP sont des
  identifiants, pas des nombres. Dates lues avec leur format, encodage détecté fichier par fichier,
  comptages en entiers nullables (`Int64`) pour distinguer vide et zéro. Les colonnes à peu de valeurs
  sont en type `category` (mémoire divisée par 10) et la gravité est une catégorie **ordonnée** (risque <
  tension < rupture), ce qui rend son maximum significatif.
- **Brut en lecture seule et lignage** : empreintes revérifiées, corrections dans le code, changements
  journalisés dans `CHANGELOG_DATA.md` (diapo 33).

### 5.7 Pouvoir dire si un écart vient du code ou des données

C'est l'objet du manifeste (cours 1, diapo 65). Chaque table nettoyée y est décrite par son nombre de
lignes, ses valeurs vides, la somme de chaque colonne numérique et une empreinte de son contenu, et sa
provenance par deux empreintes : celle du **code** de nettoyage et celle du **manifeste brut**. Une copie
datée est gardée dans `manifestes/`, suivie par git (diapo 66).

Deux cas se sont produits. D'abord, le même code a donné 16 842 épisodes chez l'un et 16 769 chez
l'autre : les deux collectes n'avaient pas la même photo du jour (15/10 et 05/10), mais sans manifeste
on ne pouvait que le supposer. C'est ce qui nous a fait l'ajouter. Ensuite, deux exécutions sur les mêmes
données brutes et le même code ont donné deux tables différentes au dernier chiffre près : le manifeste
l'a révélé (mêmes empreintes de code et de brut, empreinte de contenu différente), et la cause (sommes en
virgule flottante, précision des dates selon la version de pandas) a été corrigée.

---

## 6. La table d'entraînement (niveau 3, construite) et la suite

> **Mise à jour du 23/11/2026 : audit et corrections du dataset.** Un audit a trouvé des défauts qui ne changeaient pas
> les chiffres du panel mais fausseraient des courbes de dashboard ou une évaluation de modèle. Corrigés (détail dans
> [DICTIONNAIRE.md](DICTIONNAIRE.md) et [CHANGELOG_DATA.md](CHANGELOG_DATA.md)) : (1) la vérification de la couche brute
> ne voyait pas un fichier effacé ; (2) `shortage_events` marque les dates impossibles (2 419 fins avant début, 928
> débuts futurs), les doublons (5 636) et les épisodes ouverts depuis plus de 2 ans (1 369) au lieu de les laisser
> passer ; (3) `couverture_mensuelle` dit, pays par pays, quels mois sont observés : l'Italie a des trous d'archive de
> 4 à 11 mois (09/2019-08/2020, 04-10/2021, 06-10/2023, 11/2025-09/2026, vérifiés à l'index de la Wayback Machine :
> aucune capture n'existe pour ces mois), la Slovaquie, la Tchéquie et la Suède démarrent à zéro pendant 12 mois ;
> (4) `panel_fr` gagne 23 colonnes (48 au total), dont la structure du marché (BDPM historisée : titulaires,
> génériques, concentration), le prix par boîte, la récence de la dernière pénurie publiée, la cible des nouvelles
> pénuries définie **avec ce qui est publié à t** (`calme_pub_*`) et Q1 normalisée par la taille de la classe. Des tests
> de modèles (non versionnés) ont seulement vérifié que ces colonnes sont exploitables : sur cette cible, la structure
> du marché est la seule famille qui améliore nettement le classement ; l'Europe (Q2) et la cascade (Q1) n'apportent
> rien de mesurable. `ue_critique` reste dans le panel mais vaut 0 sur tout
> l'entraînement : à ne pas utiliser. Les chiffres « 587 ruptures distinctes à l'entraînement et 84 au test » plus bas sont
> périmés : le panel actuel compte 120 substances à nouvelle rupture dans le test (définition « vraies dates »).
>
> **Mise à jour du 09/11/2026 (3) : la cible des nouvelles pénuries.** La cible `cible` est trop facile : 97 % de ses
> cas positifs de 2025 concernent une substance déjà signalée, et le cumul des signalements passés, seul, donne une AUC
> de 0,852 (0,856 pour tout le modèle). Le panel ajoute donc `calme_12m` (aucun signalement de t-11 à t) et
> `cible_nouvelle_12m` (rupture dans les 3 mois sur une substance calme), et leurs versions à 6 mois. Ces colonnes lisent
> les vraies dates des signalements : ce sont des définitions de cible et de sous-population, jamais des variables.
> Sur les lignes calmes (27 718, dont 9,1 % positives), test 2025 : AUC 0,683 sans signal européen, 0,702 avec
> (Italie surtout ; gain +0,019, IC 95 % [0,002 ; 0,037] par rééchantillonnage des substances). Limite : une rupture
> donne jusqu'à 3 lignes positives ; il n'y a que 587 nouvelles ruptures distinctes à l'entraînement et 84 au test.
>
> **Mise à jour du 09/11/2026 (2) : panel étendu.** Avec l'ancien site de l'ANSM, la France est couverte depuis 2015 :
> le panel commence en **04/2020** (premier mois où la dernière année de signalements publiée, 2019, existe) et compte
> **58 410 lignes** (885 substances × 66 mois), toujours sans valeur vide. L'Italie (t ≥ 12/2021) et la Norvège
> (`no_nouvelle_3m`, nouvelles déclarations sur 3 mois, t ≤ 06/2024) ne couvrent qu'une partie de la période : leur
> signal vaut 0 hors couverture et `it_couvert` / `no_couvert` disent quand. Entraînement 04/2020 → 09/2023
> (37 170 lignes, 28,9 % de positifs). Régression logistique : AUC test 0,856 sans Q2, 0,860 avec l'Italie ;
> Norvège évaluée sur la validation couverte (01-06/2024) : 0,839 sans, 0,840 avec.
> Suède (`se_nouvelle_3m`) et Tchéquie (`cz_nouvelle_3m`), couvertes sur toute la période, ajoutées ensuite :
> 20 colonnes ; AUC test 0,857 avec la Suède, 0,857 avec la Tchéquie, 0,861 avec tous les pays (0,856 sans). Une
> nouvelle déclaration en Suède ou en Tchéquie double presque le taux de positifs bruts (58 et 60 % contre 26 et
> 25 %), mais l'historique de la substance en France l'explique déjà presque entièrement. Slovaquie
> (`sk_nouvelle_3m`, 21 colonnes) : 61 % de positifs si exposée contre 27 %, AUC test 0,856 seule, 0,861 avec
> tous les pays.
>
> **Mise à jour du 09/11/2026 : panel complet.** Le panel décrit ci-dessous (99 063 lignes) a été refait. Il compte
> désormais **40 710 lignes sans aucune valeur vide** : 885 substances délivrées en ville × 46 mois (12/2021 à 09/2025).
> Trois choix l'ont permis : la période commence quand la France et l'Italie sont couvertes ; l'Allemagne (13 mois
> d'archives) et les 338 substances réservées à l'hôpital (consommation inconnue) sortent du panel. La consommation
> annuelle d'Open Medic et les signalements de l'année précédente lisaient des années pas encore publiées (29 % et 26 %
> des lignes) : ils sont remplacés par des variables qui ne lisent que ce qui était publié à la fin du mois t
> (consommation mensuelle Medic'AM, dernière année de signalements publiée). Voir `nettoyage/panel.py` pour les règles
> et les contrôles. Le détail ci-dessous décrit la première version.

**État** : les étapes 1 à 5 ci-dessous sont faites dans `nettoyage/panel.py` (`python -m nettoyage panel`, résultat dans
`data/final/panel_fr.parquet`, manifeste dans `manifestes/niveau3_<date>.json`). Écarts avec le plan : le mois *t* est
le mois de prédiction, avec les informations connues à sa fin, et la cible regarde *t*+1 à *t*+3 (81 mois, 01/2019 à
09/2025, 99 063 lignes). Les signalements ne servent qu'en cumul des années civiles précédentes (publication tardive).
Un épisode est « affiché » de sa `publication` jusqu'à `fin_connue_le`, jamais jusqu'à sa `fin` réelle. Les variables
vides signalent un mois non couvert par la source, pas un zéro. Contrôles : grain, nombre de lignes, taux de positifs,
écart de trois mois entre jeux, et recalcul des variables avec les seules données publiées à 06/2024. Premier résultat contrôlé (`analyse/faisabilite.py`, régression logistique, test 2025) : AUC 0,862 sans Q1, 0,863 avec ;
0,863 sans l'Italie, 0,866 avec : l'historique de la substance et son nombre de présentations dominent, Q1 n'apporte rien,
l'Italie peu. L'Allemagne (13 mois) n'existe qu'en validation et test : non apprenable. Restent : la
référence à battre, les modèles avec et sans Q1/Q2, la table de prédiction et le rangement des modèles.

Le plan suit l'ordre imposé par le cours 1 (diapos 53 à 63).

1. **Cohorte (fixe le grain).** Une ligne par substance et par mois *d*, pour les substances qui ont au
   moins un médicament commercialisé à *d* d'après la BDPM historisée. **Décision prise** : les
   signalements ne concernent que les MITM ; sur la cible à 3 mois, 24 % de cas positifs pour les substances
   qui en ont, 3 % pour les autres (12,1 % et 1,2 % de mois avec un signalement). La cohorte est donc
   restreinte aux substances MITM (1 223 sur 1 514), sinon le modèle apprendrait surtout « MITM ou pas ».
   La faisabilité chiffrée (positifs, repère naïf, exposition pour Q1 et Q2) est dans
   `analyse/faisabilite.py` et résumée dans le rapport.
2. **Variables**, chacune avec sa date de disponibilité :

   | Famille | Exemples | Source | Règle temporelle |
   |---|---|---|---|
   | Marché | nb de médicaments, titulaires, génériques ; part injectable | `bdpm_*_historique` | version valable à *d* |
   | Criticité | MITM ; liste critique UE | `bdpm_mitm`, `ue_liste_critique` | UE : `date_inscription < d` ; MITM : limite |
   | Demande | boîtes remboursées, évolution sur un an | `consommation` | année précédente |
   | Historique récent | pénurie affichée sur 3 et 12 mois, gravité, durée des pénuries passées | `shortage_events` (FR) | `publication < d` ; durée si `fin_connue_le < d` |
   | Historique long | signalements par an, laboratoires signalants | `ansm_signalements` | années déjà publiées à *d* |
   | Cascade (Q1) | nb d'**autres** substances de la même ATC4 en pénurie sur 3 mois | `shortage_events` (FR) | `publication < d` |
   | Europe (Q2) | pénurie en Italie ou en Allemagne sur 3 mois ; pays observé ou non | `shortage_events` | `publication < d` |
   | Période | mois, hiver, année | *d* | — |

3. **Label** : au moins un signalement dans `[d, d + 3 mois)`. Les dates dont la fenêtre dépasse 12/2025
   sont exclues (diapos 59-60) : pour *d* = novembre 2025, la fenêtre irait jusqu'à fin janvier 2026, et
   la substance paraîtrait « sans pénurie » alors qu'on ne sait pas. Dernier *d* : octobre 2025.
4. **Assemblage** par jointures à gauche sur la cohorte, chaque étape agrégée à une ligne par (substance,
   *d*), puis contrôles : nombre de lignes = cohorte, pas de valeur vide sans raison, taux de positifs
   plausible, aucune variable n'ayant lu un événement daté de *d* ou après.
5. **Découpage temporel avec un écart de trois mois** (diapo 62) : entraînement 04/2019 → 09/2023,
   validation 01/2024 → 09/2024, test 01/2025 → 10/2025. Temporel parce que le modèle prédira l'avenir à
   partir du passé ; un écart parce que le label regarde trois mois en avant : sans lui, les mêmes
   signalements de fin 2023 serviraient de réponse à l'entraînement et au test.
6. **Référence à battre** (« signalée récemment → signalée bientôt »), puis modèles **avec et sans** les
   variables cascade et Europe : c'est ainsi que Q1 et Q2 sont testées. Métriques adaptées à des classes
   déséquilibrées (PR-AUC, rappel sur les k substances les plus à risque).
7. **Table de prédiction** : le même code, une seule date (le mois courant), sans l'étape du label (diapo
   63). Seules les variables disponibles au mois courant peuvent entrer dans le modèle (section 5.3).
8. **Rangement** (cours 2, diapos 32-34) : `data/final/panel_fr_v1_<date>.parquet` avec son manifeste,
   modèles sérialisés avec joblib dans `models/`, prédictions et métriques dans `outputs/`.

---

## 7. Limites

- La cible ne couvre que les MITM, seuls soumis à déclaration.
- L'état du marché entre 06/2020 et 05/2024 est approché par la dernière photo complète de la BDPM.
- La liste MITM et les compositions ne sont connues qu'à leur état de 2026.
- Les pénuries trop courtes pour apparaître entre deux archives sont invisibles côté page ANSM (pas côté
  signalements).
- Les archives sont irrégulières : de 01/2019 à 09/2025, 13 mois sans photo sur 81 pour la page ANSM ; l'Italie
  n'a que 7 photos avant 10/2021 et aucune de 12/2025 à 08/2026 ; l'Allemagne 13 photos ; les dates de fin y sont
  approximatives.
- L'ancien et le nouveau site de l'ANSM ne partagent pas d'identifiant de fiche : une pénurie en cours en 04/2021
  devient deux épisodes (le premier `censure_droite`, le second `censure_gauche`). 20 % des fiches de l'ancien site
  restent sans ATC (médicaments retirés depuis).
- Suède et Tchéquie : registres lus à leur état du jour de collecte (une correction faite après coup sur une
  fiche ancienne y est déjà) ; les reprises tchèques ne sont pas toujours déclarées (épisodes sans fin) ;
  environ 1 000 fiches suédoises ont une fin réelle avant leur début prévu (pénurie évitée ou annulée).
- Norvège : on suppose la pénurie publiée le jour de sa déclaration ; sa fin n'est connue qu'au classeur annuel
  suivant, d'où un signal limité aux nouvelles déclarations ; rien après 07/2024 (pas de signal pour le test 2025).
- Les définitions de « pénurie » diffèrent entre pays : les signaux européens sont des indicateurs, pas des
  mesures comparables.
- Une partie de la hausse des signalements est un effet de déclaration, pas de pénurie.
- Les libellés ATC manquent pour environ un quart des codes des épisodes : la table `atc` vient d'Open
  Medic, qui ne couvre que les médicaments remboursés en ville. Les codes eux-mêmes sont bons.
