"""Analyse multivariée (onglet Profils) : ACP, k-means, atypiques et ordre de clustering des corrélations.

Fonctionne sur n'importe quel tableau « une ligne par entité » (substances, laboratoires, classes…) : variables passées
au log puis centrées-réduites. Calculé une fois au lancement : moins d'une seconde par jeu.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

K_CANDIDATS = range(2, 7)   # nombre de groupes testés ; on garde le meilleur score de silhouette
GRAINE = 0
PART_ATYPIQUES = 0.02       # part d'entités isolées par l'Isolation Forest quand le jeu n'a pas déjà la colonne


@dataclass(frozen=True)
class Profils:
    base: pd.DataFrame          # entités retenues (nom, variables brutes, atypique, score_anomalie)
    variables: list             # variables utilisées, la première = la taille, la dernière = la durée ou l'intensité
    z: pd.DataFrame             # variables centrées-réduites (écarts à la moyenne, en écarts-types)
    coords: np.ndarray          # (n, 2) : position sur les deux premiers axes
    groupe: np.ndarray          # groupe k-means, 0 = le plus à gauche sur l'axe 1
    k: int
    silhouette: float
    variance: np.ndarray        # part de variance des deux axes
    charges: pd.DataFrame       # poids de chaque variable sur les deux axes
    correlations: pd.DataFrame  # Spearman, lignes et colonnes dans l'ordre du clustering hiérarchique


def en_log(v, sans_decalage):
    """log10 ; « sans_decalage » : variable jamais nulle (log10 v) au lieu de log10(v + 1)."""
    return np.log10(v.clip(lower=1)) if sans_decalage else np.log10(v.clip(lower=0) + 1)


def orienter(acp):
    """Signe des axes fixé pour la lecture : axe 1 croît avec la première variable, axe 2 avec la dernière."""
    signes = np.sign([acp.components_[0, 0], acp.components_[1, -1]])
    return np.where(signes == 0, 1, signes)


def calculer(base: pd.DataFrame, variables: list, sans_decalage=()) -> Profils:
    base = base.reset_index(drop=True)
    x = pd.DataFrame({c: en_log(base[c], c in sans_decalage) for c in variables})
    x = x.fillna(x.median())   # valeur inconnue (ex. durée avec moins de 3 pénuries terminées) : médiane
    z = StandardScaler().fit_transform(x)

    acp = PCA(2, random_state=GRAINE).fit(z)
    signes = orienter(acp)
    coords = acp.transform(z) * signes
    charges = pd.DataFrame(acp.components_.T * signes, index=variables, columns=["axe1", "axe2"])

    scores = {k: silhouette_score(z, KMeans(k, n_init=10, random_state=GRAINE).fit_predict(z)) for k in K_CANDIDATS}
    k = max(scores, key=scores.get)
    brut = KMeans(k, n_init=10, random_state=GRAINE).fit_predict(z)
    rang = pd.Series(coords[:, 0]).groupby(brut).mean().rank().astype(int) - 1
    groupe = rang.reindex(brut).to_numpy()

    if "atypique" not in base:
        foret = IsolationForest(contamination=PART_ATYPIQUES, random_state=GRAINE).fit(z)
        base = base.assign(atypique=foret.predict(z) == -1, score_anomalie=-foret.score_samples(z))

    corr = x.corr("spearman")
    ordre = corr.index[leaves_list(linkage(1 - corr.abs().to_numpy()[np.triu_indices(len(corr), 1)], "average"))]
    return Profils(base=base, variables=list(variables), z=pd.DataFrame(z, columns=variables), coords=coords,
                   groupe=groupe, k=k, silhouette=float(scores[k]), variance=acp.explained_variance_ratio_,
                   charges=charges, correlations=corr.loc[ordre, ordre])
