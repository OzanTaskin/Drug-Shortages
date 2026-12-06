import numpy as np
import pandas as pd
import pytest

from analyse.multivarie import calculer, en_log


@pytest.fixture
def base():
    rng = np.random.default_rng(0)
    n = 80
    taille = rng.lognormal(3, 1, n)
    return pd.DataFrame({"nom": [f"s{i}" for i in range(n)], "a": taille, "b": taille * rng.uniform(.5, 2, n),
                         "c": rng.integers(0, 30, n).astype(float), "d": rng.uniform(1, 400, n)})


def test_en_log_sans_decalage_clip_a_un():
    assert en_log(pd.Series([0.0, 10.0]), True).tolist() == [0.0, 1.0]


def test_en_log_avec_decalage_garde_zero():
    assert en_log(pd.Series([0.0, 9.0]), False).tolist() == [0.0, 1.0]


def test_calculer_formes_et_groupes(base):
    p = calculer(base, ["a", "b", "c", "d"])
    assert p.coords.shape == (len(base), 2)
    assert 2 <= p.k <= 6
    assert set(p.groupe) == set(range(p.k))
    assert p.variance.sum() <= 1.0 + 1e-9
    assert p.correlations.shape == (4, 4)


def test_calculer_remplit_valeurs_manquantes(base):
    base.loc[:5, "d"] = np.nan
    p = calculer(base, ["a", "b", "c", "d"])
    assert not np.isnan(p.coords).any()


def test_calculer_signale_des_atypiques(base):
    p = calculer(base, ["a", "b", "c", "d"])
    assert p.base["atypique"].sum() >= 1
    assert len(p.base) == len(base)


def test_calculer_est_reproductible(base):
    p1, p2 = calculer(base, ["a", "b", "c"]), calculer(base, ["a", "b", "c"])
    assert np.allclose(p1.coords, p2.coords)
    assert (p1.groupe == p2.groupe).all()
