"""Tests du tableau de bord : helpers de format, figures (cas limites) et rendu des onglets."""
import numpy as np
import pytest

import app

TOUS = list(app.NOMS)
DEBUT, FIN = "2019-01", "2025-12"


@pytest.mark.parametrize("n,attendu", [(0, "0"), (999, "999"), (12345, "12 345"), (1_234_567, "1 234 567")])
def test_fmt(n, attendu):
    assert app.fmt(n).replace(" ", " ").replace("\xa0", " ") == attendu


def test_dec_virgule_et_vrai_moins():
    assert app.dec(14.64) == "14,6"
    assert app.dec(-0.03, 2) == "−0,03"
    assert app.dec(1.2, signe=True) == "+1,2"


@pytest.mark.parametrize("n,attendu", [(500, "500"), (45_000, "45 k"), (4_400_000, "4,4 M"), (437_000_000, "437 M"),
                                       (1_200_000_000, "1,2 Md")])
def test_abrege(n, attendu):
    assert app.abrege(n).replace(" ", " ").replace("\xa0", " ") == attendu


def test_court_ne_coupe_pas_un_mot():
    assert app.court("court") == "court"
    r = app.court("Un libellé vraiment beaucoup trop long pour tenir", 20)
    assert r.endswith("…") and len(r) <= 20


def test_saisons_pénuries_somme_100_et_4_saisons():
    s = app.part_saisons_penuries()
    assert set(s.index) == set(app.ORDRE_SAISONS)
    assert s.sum() == pytest.approx(100)


def test_heatmap_saisons_sans_effet_a_100():
    fig, phrase = app.fig_saisons_classes()
    z = np.array(fig.data[0].z, dtype=float)
    assert z.shape[1] == 4
    assert np.nanmin(z) >= 40 and np.nanmax(z) <= 200
    assert phrase


def test_amoxicilline_deux_panneaux():
    fig, phrase = app.fig_amoxicilline_lien()
    assert len(fig.data) >= 2 and phrase


def test_allemagne_exclue_des_pays_complets():
    assert "DE" not in app.PAYS_COMPLETS
    assert "FR" in app.PAYS_COMPLETS


@pytest.mark.parametrize("pays", [TOUS, ["FR"], ["DE"], []])
def test_indice_filtres_limites(pays):
    assert app.fig_indice(DEBUT, FIN, pays, None) is not None


@pytest.mark.parametrize("pays", [TOUS, ["FR"], ["DE", "SK"], []])
@pytest.mark.parametrize("debut,fin", [(DEBUT, FIN), ("2024-01", "2024-03"), ("2025-12", "2025-12")])
def test_figures_filtrees_ne_plantent_pas(pays, debut, fin):
    for f in (lambda: app.fig_survie(debut, fin, pays, "FR"), lambda: app.fig_causes(debut, fin, pays),
              lambda: app.fig_causes_pays(debut, fin, pays), lambda: app.fig_concentration(debut, fin, pays),
              lambda: app.fig_revient(pays), lambda: app.fig_vague(pays), lambda: app.fig_copenurie(pays)):
        assert f() is not None


def test_acp_substances_a_des_points_et_atypiques():
    fig = app.fig_acp_points(app.JEU)
    assert len(fig.data) >= 1
    assert app.JEU.profils.base["atypique"].any()


@pytest.mark.parametrize("onglet", ["vue_apercu", "vue_distributions", "vue_evolution", "vue_relations",
                                    "vue_gravite", "vue_substance", "vue_constats", "vue_accueil", "vue_sources"])
def test_chaque_onglet_se_construit(onglet):
    fonction = getattr(app, onglet, None)
    if fonction is None:
        pytest.skip(f"{onglet} absent")
    assert fonction() is not None


def test_toute_substance_du_nuage_acp_est_cliquable():
    """Un clic sur n'importe quel point de l'ACP doit pouvoir choisir la substance (liste déroulante complète)."""
    cliquables = set(app.CAND)
    assert set(app.JEU.profils.base["atc5"]) <= cliquables


def test_fiche_substance_sans_pénurie_ne_plante_pas():
    touchees = set(app.DEB["atc5"])
    jamais_touchee = next(a for a in app.CAND if a not in touchees)
    fig_pays, fig_ventes, phrase, histoire = app.fiche_substance(jamais_touchee, DEBUT, FIN, TOUS)
    assert fig_pays is not None and phrase


def test_duree_rupture_tension_affiche_deux_barres():
    verdict, lecture, fig = app.carte_duree(DEBUT, FIN)
    assert len(fig.data[0].x) == 2 and verdict in ("Non, pas vraiment", "Oui")
