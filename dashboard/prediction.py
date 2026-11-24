"""Vues du dashboard centrées sur la question principale : peut-on prévoir les pénuries en France ?

Quatre onglets, construits à partir de ``donnees/panel_pred.parquet`` (le panel substance × mois) :

* « Prévisibilité » : combien de positifs, quand, et à quel point la persistance suffit ;
* « Facteurs de risque » : le taux de positifs selon chaque variable, et le classement des variables ;
* « Signaux européens » : un pays en pénurie précède-t-il la France ? (Q1 et Q2) ;
* « Trajectoire d'une substance » : tout ce que le panel sait d'une substance, mois par mois.

Ces vues explorent : elles ne contiennent aucun modèle.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

# Cibles : (libellé, colonne cible, colonne qui définit la population évaluée ou None)
CIBLES = {
    "pub12": ("Nouvelle pénurie, sans fuite : substances calmes depuis 12 mois (recommandée)",
              "cible_nouvelle_pub_12m", "calme_pub_12m"),
    "nouv12": ("Nouvelle pénurie : substances calmes depuis 12 mois (lit des dates inconnues à t)",
               "cible_nouvelle_12m", "calme_12m"),
    "nouv6": ("Nouvelle pénurie : substances calmes depuis 6 mois", "cible_nouvelle_6m", "calme_6m"),
    "cible": ("Signalement ANSM dans les 3 mois, toutes les substances (facile : la persistance suffit)", "cible", None),
}
JEUX_OPTIONS = [{"label": "entraînement", "value": "entrainement"}, {"label": "validation", "value": "validation"},
                {"label": "test", "value": "test"}]

# variable : (libellé, famille)
VARIABLES = {
    "sig_cumul_pub": ("Signalements passés (cumul publié)", "Historique ANSM"),
    "sig_mois_depuis_pub": ("Mois depuis le dernier signalement publié", "Historique ANSM"),
    "fr_nb_episodes_publies": ("Épisodes passés sur la page ANSM", "Historique ANSM"),
    "fr_mois_depuis_affichage": ("Mois depuis le dernier affichage sur la page ANSM", "Historique ANSM"),
    "fr_affichee_3m": ("Affichée sur la page ANSM (3 mois)", "Page ANSM"),
    "fr_affichee_6m": ("Affichée sur la page ANSM (6 mois)", "Page ANSM"),
    "fr_affichee_12m": ("Affichée sur la page ANSM (12 mois)", "Page ANSM"),
    "fr_nb_mois_affichee_24m": ("Mois affichée sur la page ANSM (24 mois)", "Page ANSM"),
    "fr_nb_episodes_24m": ("Épisodes publiés sur la page ANSM (24 mois)", "Page ANSM"),
    "fr_autres_classe_3m": ("Autres substances de la classe en pénurie (nombre)", "Cascade (Q1)"),
    "fr_part_classe_3m": ("Part de la classe ATC4 en pénurie", "Cascade (Q1)"),
    "taille_classe": ("Taille de la classe ATC4", "Cascade (Q1)"),
    "it_affichee_3m": ("Italie : en pénurie", "Europe (Q2)"),
    "no_nouvelle_3m": ("Norvège : nouvelle pénurie", "Europe (Q2)"),
    "se_nouvelle_3m": ("Suède : nouvelle pénurie", "Europe (Q2)"),
    "cz_nouvelle_3m": ("Tchéquie : nouvelle pénurie", "Europe (Q2)"),
    "sk_nouvelle_3m": ("Slovaquie : nouvelle pénurie", "Europe (Q2)"),
    "conso_6m_pub": ("Consommation sur 6 mois (boîtes)", "Demande"),
    "conso_tendance_6m": ("Tendance de la consommation", "Demande"),
    "conso_saison_cible": ("Saisonnalité de la consommation", "Demande"),
    "mkt_nb_specialites": ("Nombre de spécialités", "Marché"),
    "mkt_nb_presentations": ("Nombre de présentations", "Marché"),
    "mkt_nb_titulaires": ("Nombre de laboratoires titulaires", "Marché"),
    "mkt_nb_generiques": ("Nombre de génériques", "Marché"),
    "mkt_part_injectable": ("Part de formes injectables", "Marché"),
    "mkt_part_orale_solide": ("Part de comprimés et gélules", "Marché"),
    "mkt_part_ophtalmique": ("Part de formes ophtalmiques", "Marché"),
    "mkt_part_inhalee": ("Part de formes inhalées ou nasales", "Marché"),
    "age_substance_ans": ("Âge de la substance (années depuis la 1re AMM)", "Âge"),
    "mkt_hhi_titulaires": ("Concentration des laboratoires (1 = un seul)", "Marché"),
    "prix_boite_pub": ("Prix de base par boîte", "Prix"),
    "prix_tendance_pub": ("Évolution du prix sur un an", "Prix"),
    "prix_rang": ("Rang du prix parmi les substances", "Prix"),
    "prix_rel_classe": ("Prix relatif à la classe ATC3", "Prix"),
    "mois_num": ("Mois de l'année", "Calendrier"),
}
FAMILLES = {"Historique ANSM": "#2a78d6", "Page ANSM": "#0d366b", "Cascade (Q1)": "#1baf7a", "Europe (Q2)": "#eb6834",
            "Demande": "#eda100", "Marché": "#e87ba4", "Prix": "#898781", "Âge": "#0f8a8a", "Calendrier": "#6b4fbb"}
# variables avec 99 = « jamais » : classes à la main
CLASSES_PERSO = {"sig_mois_depuis_pub": ([0, 6, 12, 24, 99, 100], ["0–5", "6–11", "12–23", "24–98", "jamais"]),
                 "fr_mois_depuis_affichage": ([0, 6, 12, 24, 99, 100], ["0–5", "6–11", "12–23", "24–98", "jamais"])}
NOMS_MOIS = ["jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sept", "oct", "nov", "déc"]


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    k, n = np.asarray(k, float), np.asarray(n, float)
    n = np.where(n == 0, np.nan, n)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def auc(x: pd.Series, y: pd.Series) -> float:
    """AUC univariée (rang) : probabilité qu'une ligne positive ait une valeur plus grande qu'une négative."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0 or x.nunique() < 2:
        return np.nan
    r = x.rank()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def construire(app, o) -> dict:
    """Crée les 4 vues et enregistre leurs callbacks. ``o`` donne les outils et constantes de app.py."""
    P = pd.read_parquet(o.DONNEES / "panel_pred.parquet")
    P["mois"] = pd.to_datetime(P["mois"])
    NOM = o.SUB.set_index("atc5")["nom"].to_dict()
    JEU_LIB = {k: v[0] for k, v in o.JEUX.items()}

    def population(cible: str, jeux: list[str]) -> tuple[pd.DataFrame, pd.Series]:
        _, y, calme = CIBLES[cible]
        d = P[P["jeu"].isin(jeux or [])]
        if calme:
            d = d[d[calme] == 1]
        return d, d[y]

    def entete(cible: str, jeux: list[str]) -> str:
        d, y = population(cible, jeux)
        if len(d) == 0:
            return "Aucune ligne pour cette sélection."
        return (f"{o.fmt(len(d))} lignes (substance × mois), {o.fmt(int(y.sum()))} positives, "
                f"soit {y.mean() * 100:.1f} %.")

    def selecteurs(prefixe: str, avec_jeux: bool = True) -> html.Div:
        enfants = [o.filtre("Ce qu'on cherche à prévoir", dcc.Dropdown(
            id=f"{prefixe}-cible", options=[{"label": v[0], "value": k} for k, v in CIBLES.items()],
            value="pub12", clearable=False), large=True)]
        if avec_jeux:
            enfants.append(o.filtre("Jeux inclus", dcc.Checklist(
                id=f"{prefixe}-jeux", options=JEUX_OPTIONS, value=["entrainement", "validation", "test"], inline=True)))
        return html.Div(enfants, className="filtres")

    # ── Vue 1 : prévisibilité ────────────────────────────────────────────────────────────────
    def vue_previsibilite() -> html.Div:
        return html.Div([
            html.P(["Question principale : pour une substance au mois ", html.I("t"),
                    ", y aura-t-il un signalement de rupture à l'ANSM entre ", html.I("t"), "+1 et ", html.I("t"),
                    "+3 ? Avant de modéliser, ces graphiques montrent ", html.B("ce qu'il y a à prévoir"),
                    " : combien de positifs, quand, et à quel point la simple persistance suffit déjà."],
                   className="intro"),
            html.Div(id="pr-tuiles", className="tuiles"),
            o.carte("La persistance explique presque tout", "Part de substances avec un signalement dans les 3 mois suivants, "
                    "selon qu'elles ont déjà été signalées ou non (cible « 3 mois », toutes substances)",
                    o.graphe("pr-persistance"),
                    "Une substance déjà signalée (cumul publié > 0) a un taux bien plus haut qu'une substance jamais signalée. "
                    "Un modèle qui ne fait que lire l'historique prédit donc déjà bien : c'est pourquoi nous évaluons aussi "
                    "la cible « nouvelle pénurie »."),
            o.carte("Combien de positifs sont de vraies nouvelles pénuries ?", "Positifs de la cible « 3 mois », par mois : "
                    "substance déjà active (signalée dans les 12 derniers mois) ou calme depuis 12 mois",
                    o.graphe("pr-nouvelles"),
                    "La part « calme » est la seule où il y a quelque chose à anticiper. Elle est petite : l'évaluation sur "
                    "cette cible repose sur peu de positifs, donc des intervalles de confiance larges."),
            selecteurs("pr"),
            html.Div(id="pr-entete", className="intro"),
            html.Div([
                o.carte("Déséquilibre des classes, jeu par jeu", "Lignes, positifs et taux de positifs de la cible choisie",
                        html.Div(id="pr-table")),
                o.carte("Saisonnalité : année × mois", "Taux de positifs de la cible choisie (cases grises : trop peu de lignes)",
                        o.graphe("pr-saison")),
            ], className="grille-2"),
        ], className="vue")

    @app.callback(Output("pr-tuiles", "children"), Input("pr-cible", "value"))
    def pr_tuiles(_):
        test = P[P["jeu"] == "test"]
        nouvelles = test[test["cible"] == 1]["calme_12m"].mean() * 100
        deja = (test[test["cible"] == 1]["sig_cumul_pub"] > 0).mean() * 100
        cal = P[(P["calme_pub_12m"] == 1) & (P["jeu"] != "ecart")]
        tuiles = [(f"{P['cible'].mean() * 100:.0f} %", "des lignes sont positives (cible « 3 mois »)"),
                  (f"{deja:.0f} %", "des positifs du test : substance déjà signalée"),
                  (f"{nouvelles:.0f} %", "des positifs du test : substance calme depuis 12 mois"),
                  (f"{cal['cible_nouvelle_pub_12m'].mean() * 100:.1f} %", "de nouvelles pénuries parmi les substances calmes"),
                  (o.fmt(int(P[P['jeu'] == 'test']['cible_nouvelle_pub_12m'].sum())), "nouvelles pénuries dans le test (2025)")]
        return [html.Div([html.Div(v, className="valeur"), html.Div(lib, className="libelle")], className="tuile")
                for v, lib in tuiles]

    @app.callback(Output("pr-persistance", "figure"), Input("pr-cible", "value"))
    def pr_persistance(_):
        g = P.assign(groupe=np.where(P["sig_cumul_pub"] > 0, "Déjà signalée (cumul publié > 0)", "Jamais signalée")
                     ).groupby(["mois", "groupe"])["cible"].mean().unstack() * 100
        fig = go.Figure()
        for nom, coul in (("Déjà signalée (cumul publié > 0)", o.COULEUR["FR"]), ("Jamais signalée", o.COULEUR["IT"])):
            if nom in g:
                fig.add_trace(go.Scatter(x=g.index, y=g[nom], name=nom, line=dict(color=coul, width=2),
                                         hovertemplate="%{x|%m/%Y} : %{y:.1f} %<extra>" + nom + "</extra>"))
        o.bandes_jeux(fig)
        return o.mise_en_page(fig, 340, yaxis=dict(title="part de positifs (%)", rangemode="tozero"), hovermode="x unified")

    @app.callback(Output("pr-nouvelles", "figure"), Input("pr-cible", "value"))
    def pr_nouvelles(_):
        pos = P[P["cible"] == 1]
        g = pos.groupby(["mois", "calme_12m"]).size().unstack(fill_value=0)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=g.index, y=g.get(0, 0), name="Substance déjà active", marker_color=o.COULEUR["FR"]))
        fig.add_trace(go.Bar(x=g.index, y=g.get(1, 0), name="Substance calme depuis 12 mois (nouvelle)",
                             marker_color=o.COULEUR["IT"]))
        o.bandes_jeux(fig)
        return o.mise_en_page(fig, 330, barmode="stack", yaxis=dict(title="substances positives"), hovermode="x unified")

    @app.callback(Output("pr-entete", "children"), Output("pr-table", "children"), Output("pr-saison", "figure"),
                  Input("pr-cible", "value"), Input("pr-jeux", "value"))
    def pr_detail(cible, jeux):
        _, y, calme = CIBLES[cible]
        lignes = []
        for j in ("entrainement", "validation", "test", "ecart"):
            d = P[P["jeu"] == j]
            d = d[d[calme] == 1] if calme else d
            if len(d):
                lignes.append(html.Tr([html.Td(JEU_LIB[j]), html.Td(o.fmt(len(d))), html.Td(o.fmt(int(d[y].sum()))),
                                       html.Td(f"{d[y].mean() * 100:.1f} %")]))
        table = html.Table([html.Thead(html.Tr([html.Th(t) for t in ("Jeu", "Lignes", "Positifs", "Taux")])),
                            html.Tbody(lignes)], className="tableau")
        d, yy = population(cible, ["entrainement", "validation", "test", "ecart"])
        t = d.assign(annee_=d["mois"].dt.year, m=d["mois"].dt.month, y=yy).groupby(["annee_", "m"])["y"].agg(["mean", "size"])
        taux = (t["mean"].where(t["size"] >= 30) * 100).unstack()
        fig = go.Figure(go.Heatmap(
            z=taux.values, x=[NOMS_MOIS[m - 1] for m in taux.columns], y=taux.index.astype(str), colorscale=o.BLEUS,
            xgap=2, ygap=2, colorbar=dict(thickness=10, title=dict(text="%", side="right")),
            hovertemplate="%{y} %{x} : %{z:.1f} %<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        return entete(cible, jeux), table, o.mise_en_page(fig, 300, plot_bgcolor="#d9d8d2")

    # ── Vue 2 : facteurs de risque ───────────────────────────────────────────────────────────
    options_var = [{"label": f"{fam} · {lib}", "value": c} for c, (lib, fam) in VARIABLES.items()]

    def vue_facteurs() -> html.Div:
        return html.Div([
            html.P(["Quelles variables du panel s'associent à une pénurie à venir ? Chaque variable est découpée en classes "
                    "d'effectifs comparables ; on lit le taux de positifs de chaque classe, avec son intervalle de confiance. ",
                    html.B("Ce n'est pas un modèle"), " : une association isolée peut venir d'une autre variable."], className="intro"),
            selecteurs("fa"),
            html.Div([o.filtre("Variable", dcc.Dropdown(id="fa-var", options=options_var, value="mkt_nb_titulaires",
                                                        clearable=False), large=True)], className="filtres"),
            html.Div(id="fa-entete", className="intro"),
            o.carte("Taux de positifs selon la variable", "Points : taux par classe, barres d'erreur : intervalle de confiance à 95 % ; "
                    "barres pâles : nombre de lignes", o.graphe("fa-courbe"),
                    "Si les points montent ou descendent nettement et que les intervalles ne se chevauchent pas, la variable porte "
                    "de l'information. La ligne pointillée est le taux moyen. Les classes rares ont des intervalles larges."),
            o.carte("Classement des variables, une à une", "AUC univariée sur la cible choisie : 0,5 = aucune information ; "
                    "points pleins : entraînement + validation, losanges : test", o.graphe("fa-classement"),
                    "Une AUC à 0,6 ou 0,4 est aussi informative l'une que l'autre (sens inverse). Une variable dont l'AUC change de côté "
                    "entre entraînement et test est instable : à ne pas retenir sans y regarder de près. Les variables de taille du marché "
                    "(spécialités, présentations, laboratoires) viennent en tête : hypothèse, plus il y a de produits, plus il y a de chances qu'un "
                    "seul soit en rupture."),
        ], className="vue")

    def classes(x: pd.Series, col: str) -> pd.Series:
        if col in CLASSES_PERSO:
            bornes, noms = CLASSES_PERSO[col]
            return pd.cut(x, bornes, labels=noms, right=False)
        if x.nunique() <= 8:
            return pd.Categorical(x.map(lambda v: f"{v:g}"), categories=[f"{v:g}" for v in sorted(x.unique())], ordered=True)
        q = pd.qcut(x, 10, duplicates="drop")
        etiq = x.groupby(q, observed=True).agg(["min", "max"]).apply(
            lambda r: f"{r['min']:.3g}" if r["min"] == r["max"] else f"{r['min']:.3g}–{r['max']:.3g}", axis=1)
        return pd.Categorical(q.map(etiq), categories=list(etiq), ordered=True)

    @app.callback(Output("fa-entete", "children"), Output("fa-courbe", "figure"),
                  Input("fa-cible", "value"), Input("fa-jeux", "value"), Input("fa-var", "value"))
    def fa_courbe(cible, jeux, col):
        d, y = population(cible, jeux)
        fig = go.Figure()
        if len(d) < 50:
            return entete(cible, jeux), o.mise_en_page(fig, 340)
        cl = classes(d[col].reset_index(drop=True), col)
        g = pd.DataFrame({"c": cl, "y": y.reset_index(drop=True)}).groupby("c", observed=True)["y"].agg(["sum", "size"])
        bas, haut = wilson(g["sum"], g["size"])
        taux = g["sum"] / g["size"] * 100
        fig.add_trace(go.Bar(x=g.index.astype(str), y=g["size"], yaxis="y2", marker_color="rgba(42,120,214,0.15)",
                             name="lignes", hovertemplate="%{x} : %{y} lignes<extra></extra>"))
        fig.add_trace(go.Scatter(x=g.index.astype(str), y=taux, mode="lines+markers", name="taux de positifs",
                                 line=dict(color=o.COULEUR["IT"], width=2.5), marker=dict(size=8),
                                 error_y=dict(type="data", symmetric=False, array=(haut * 100 - taux), arrayminus=(taux - bas * 100),
                                              color=o.COULEUR["IT"], thickness=1.3),
                                 customdata=np.stack([g["sum"], g["size"]], axis=1),
                                 hovertemplate="%{x}<br>%{y:.1f} % (%{customdata[0]} sur %{customdata[1]})<extra></extra>"))
        fig.add_hline(y=y.mean() * 100, line=dict(color=o.MUET, dash="dot"), annotation_text="taux moyen",
                      annotation_position="top left")
        o.mise_en_page(fig, 360, yaxis=dict(title="taux de positifs (%)", rangemode="tozero"),
                       yaxis2=dict(overlaying="y", side="right", showgrid=False, title="lignes", rangemode="tozero"),
                       xaxis=dict(title=VARIABLES[col][0], type="category"), showlegend=False)
        return entete(cible, jeux), fig

    @lru_cache(maxsize=8)
    def classement(cible: str) -> pd.DataFrame:
        _, y, calme = CIBLES[cible]
        d = P[P["jeu"] != "ecart"]
        d = d[d[calme] == 1] if calme else d
        app_ = d[d["jeu"].isin(["entrainement", "validation"])]
        tst = d[d["jeu"] == "test"]
        lignes = [{"col": c, "app": auc(app_[c], app_[y]), "test": auc(tst[c], tst[y])} for c in VARIABLES]
        r = pd.DataFrame(lignes).dropna(subset=["app"])
        r["force"] = (r["app"] - 0.5).abs()
        return r.sort_values("force")

    @app.callback(Output("fa-classement", "figure"), Input("fa-cible", "value"))
    def fa_classement(cible):
        r = classement(cible)
        libs = [VARIABLES[c][0] for c in r["col"]]
        coul = [FAMILLES[VARIABLES[c][1]] for c in r["col"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["app"], y=libs, mode="markers", name="entraînement + validation",
                                 marker=dict(size=11, color=coul), hovertemplate="%{y}<br>AUC %{x:.3f}<extra>entraînement + validation</extra>"))
        fig.add_trace(go.Scatter(x=r["test"], y=libs, mode="markers", name="test", marker=dict(size=10, symbol="diamond-open",
                                 color=coul, line=dict(width=2)), hovertemplate="%{y}<br>AUC %{x:.3f}<extra>test</extra>"))
        for c, fam in FAMILLES.items():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=9, color=fam), name=c))
        fig.add_vline(x=0.5, line=dict(color=o.MUET, dash="dot"))
        return o.mise_en_page(fig, 120 + 22 * len(r), xaxis=dict(title="AUC univariée"), yaxis=dict(automargin=True),
                              legend=dict(orientation="h", y=1.04, yanchor="bottom"))

    # ── Vue 3 : signaux européens ────────────────────────────────────────────────────────────
    SIGNAUX = [("it_affichee_3m", "Italie : en pénurie", "it_couvert"), ("no_nouvelle_3m", "Norvège : nouvelle pénurie", "no_couvert"),
               ("se_nouvelle_3m", "Suède : nouvelle pénurie", None), ("cz_nouvelle_3m", "Tchéquie : nouvelle pénurie", None),
               ("sk_nouvelle_3m", "Slovaquie : nouvelle pénurie", None),
               ("fr_part_classe_3m", "France : voisine ATC4 en pénurie (Q1)", None)]

    def vue_signaux() -> html.Div:
        return html.Div([
            html.P(["Q2 : une pénurie à l'étranger annonce-t-elle une pénurie en France ? Q1 : une pénurie se propage-t-elle "
                    "aux substituts ? Deux regards : le taux de positifs ", html.B("selon l'état du signal"),
                    ", puis le ", html.B("décalage dans le temps"), " entre les séries de chaque pays et celle de la France."],
                   className="intro"),
            selecteurs("si"),
            html.Div(id="si-entete", className="intro"),
            o.carte("Taux de positifs quand le signal est allumé, ou non", "Italie et Norvège : seulement les mois où l'agence "
                    "observait réellement ; barres d'erreur : intervalle de confiance à 95 %", o.graphe("si-bars"),
                    "Une barre orange plus haute que la grise suggère un lien, mais l'historique français peut tout expliquer : un "
                    "signal européen utile doit rester utile une fois l'historique pris en compte (ce que fera le modèle)."),
            o.carte("Qui précède la France ?", "Corrélation entre les nouvelles pénuries d'un pays et celles de la France décalées de k "
                    "mois (séries sans tendance, log)", o.graphe("si-decalage"),
                    "À droite de 0, le pays est en avance sur la France (sa série précède la nôtre de k mois). La bande grise "
                    "est le seuil d'environ deux écarts-types : en dessous, une corrélation peut être du hasard. "
                    "Les séries françaises viennent de la page ANSM (toutes pénuries affichées), pas des signalements."),
        ], className="vue")

    @app.callback(Output("si-entete", "children"), Output("si-bars", "figure"),
                  Input("si-cible", "value"), Input("si-jeux", "value"))
    def si_bars(cible, jeux):
        d, y = population(cible, jeux)
        fig = go.Figure()
        noms, rows = [], []
        for col, lib, couv in SIGNAUX:
            dd, yy = d, y
            if couv:
                m = dd[couv] == 1
                dd, yy = dd[m], yy[m]
            s = (dd[col] > 0).astype(int)
            for v in (0, 1):
                k, n = int(yy[s == v].sum()), int((s == v).sum())
                rows.append((lib, v, k, n))
        t = pd.DataFrame(rows, columns=["lib", "signal", "k", "n"])
        t["taux"] = t["k"] / t["n"].replace(0, np.nan) * 100
        t["bas"], t["haut"] = wilson(t["k"], t["n"])
        for v, nom, coul in ((0, "Signal éteint", "#c3c2b7"), (1, "Signal allumé", o.COULEUR["IT"])):
            x = t[t["signal"] == v]
            fig.add_trace(go.Bar(x=x["lib"], y=x["taux"], name=nom, marker_color=coul,
                                 error_y=dict(type="data", symmetric=False, array=x["haut"] * 100 - x["taux"],
                                              arrayminus=x["taux"] - x["bas"] * 100, thickness=1.2, color=o.ENCRE2),
                                 customdata=np.stack([x["k"], x["n"]], axis=1),
                                 hovertemplate="%{x}<br>%{y:.1f} % (%{customdata[0]} sur %{customdata[1]})<extra>" + nom + "</extra>"))
        o.mise_en_page(fig, 380, barmode="group", yaxis=dict(title="taux de positifs (%)", rangemode="tozero"),
                       xaxis=dict(tickangle=0, automargin=True))
        return entete(cible, jeux), fig

    @app.callback(Output("si-decalage", "figure"), Input("si-cible", "value"))
    def si_decalage(_):
        s = o.SERIE.pivot(index="mois", columns="pays", values="nouvelles").sort_index()
        s.index = pd.to_datetime(s.index)
        det = np.log1p(s) - np.log1p(s).rolling(12, min_periods=6, center=True).mean()
        fig = go.Figure()
        tailles = []
        for p in o.PAYS:
            if p == "FR":
                continue
            ks, cs = [], []
            for k in range(-6, 13):
                ok = pd.concat([det["FR"], det[p].shift(k)], axis=1).dropna()
                if len(ok) >= 24:
                    ks.append(k)
                    cs.append(ok.iloc[:, 0].corr(ok.iloc[:, 1]))
                    tailles.append(len(ok))
            if ks:
                fig.add_trace(go.Scatter(x=ks, y=cs, mode="lines+markers", name=o.NOMS[p], line=dict(color=o.COULEUR[p], width=2),
                                         hovertemplate="décalage %{x} mois : r = %{y:.2f}<extra>" + o.NOMS[p] + "</extra>"))
        if tailles:
            seuil = 2 / np.sqrt(np.median(tailles))
            fig.add_hrect(y0=-seuil, y1=seuil, fillcolor="rgba(137,135,129,0.15)", line_width=0, layer="below")
        fig.add_vline(x=0, line=dict(color=o.MUET, dash="dot"))
        return o.mise_en_page(fig, 360, xaxis=dict(title="décalage k (mois) : positif = le pays précède la France", dtick=2),
                              yaxis=dict(title="corrélation avec la France"))

    # ── Vue 4 : trajectoire d'une substance ──────────────────────────────────────────────────
    nb_pos = P.groupby("atc5")["cible"].sum()
    defaut = "J01CA04" if "J01CA04" in nb_pos.index else nb_pos.idxmax()
    options_sub = [{"label": f"{NOM.get(a, a)} ({a})", "value": a} for a in sorted(nb_pos.index, key=lambda a: NOM.get(a, a))]

    def vue_trajectoire() -> html.Div:
        return html.Div([
            html.P(["Tout ce que le panel sait d'une substance, mois par mois : ce qu'on cherche à prévoir, les signaux qui "
                    "s'allument avant, et les variables de marché. C'est ce qu'un modèle verrait pour chaque ligne."],
                   className="intro"),
            html.Div([o.filtre("Substance (nom ou code ATC)", dcc.Dropdown(id="tr-sub", options=options_sub, value=defaut,
                                                                              clearable=False), large=True)], className="filtres"),
            html.Div(id="tr-badges", style={"marginBottom": "10px"}),
            o.carte("Signaux et cible, mois par mois", "Foncé = vrai, clair = faux, gris = pays non couvert ce mois-là ; "
                    "traits verticaux : fin de l'entraînement, début de la validation, début du test", o.graphe("tr-etats"),
                    "Si un signal européen s'allume quelques mois avant la cible, la lecture d'une seule substance le "
                    "montre. Un signal qui s'allume souvent sans être suivi d'une pénurie est du bruit."),
            o.carte("Variables continues", "Historique, demande, marché et prix de la substance", o.graphe("tr-continues")),
        ], className="vue")

    @app.callback(Output("tr-badges", "children"), Output("tr-etats", "figure"), Output("tr-continues", "figure"),
                  Input("tr-sub", "value"))
    def tr(atc5):
        d = P[P["atc5"] == atc5].sort_values("mois")
        badges = [html.Span(f"{NOM.get(atc5, atc5)} · {atc5}", className="badge", style={"fontWeight": 650}),
                  html.Span(f"{int(d['cible'].sum())} mois positifs sur {len(d)}", className="badge"),
                  html.Span(f"{int(d['sig_cumul_pub'].max())} signalements publiés", className="badge")]
        etats = [("Cible : signalement dans les 3 mois", d["cible"]),
                 ("Calme depuis 12 mois", d["calme_12m"]),
                 ("Affichée sur la page ANSM", (d["fr_affichee_3m"] > 0).astype(float)),
                 ("Substance voisine en pénurie (ATC4)", (d["fr_autres_classe_3m"] > 0).astype(float)),
                 ("Italie : en pénurie", d["it_affichee_3m"].where(d["it_couvert"] == 1)),
                 ("Norvège : nouvelle pénurie", d["no_nouvelle_3m"].where(d["no_couvert"] == 1)),
                 ("Suède : nouvelle pénurie", d["se_nouvelle_3m"].astype(float)),
                 ("Tchéquie : nouvelle pénurie", d["cz_nouvelle_3m"].astype(float)),
                 ("Slovaquie : nouvelle pénurie", d["sk_nouvelle_3m"].astype(float))]
        z = np.array([s.astype(float).values for _, s in etats])
        fig = go.Figure(go.Heatmap(z=z, x=d["mois"], y=[n for n, _ in etats], xgap=1, ygap=3, showscale=False,
                                   colorscale=[[0, "#eef3fb"], [1, "#0d366b"]], zmin=0, zmax=1,
                                   hovertemplate="%{y}<br>%{x|%m/%Y} : %{z}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        for x in ("2023-10-01", "2024-01-01", "2025-01-01"):
            fig.add_vline(x=pd.Timestamp(x).timestamp() * 1000, line=dict(color=o.ENCRE2, dash="dot", width=1))
        o.mise_en_page(fig, 330, plot_bgcolor="#d9d8d2")

        sous = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                             subplot_titles=("Signalements publiés (cumul)", "Consommation sur 6 mois (boîtes)",
                                             "Laboratoires titulaires / génériques", "Prix de base par boîte (€)"))
        sous.add_trace(go.Scatter(x=d["mois"], y=d["sig_cumul_pub"], line=dict(shape="hv", color=o.COULEUR["FR"]), showlegend=False), 1, 1)
        sous.add_trace(go.Scatter(x=d["mois"], y=d["conso_6m_pub"], line=dict(shape="hv", color=o.COULEUR["DE"]), showlegend=False), 2, 1)
        sous.add_trace(go.Scatter(x=d["mois"], y=d["mkt_nb_titulaires"], name="titulaires", line=dict(shape="hv", color=o.COULEUR["IT"])), 3, 1)
        sous.add_trace(go.Scatter(x=d["mois"], y=d["mkt_nb_generiques"], name="génériques", line=dict(shape="hv", color=o.COULEUR["NO"])), 3, 1)
        sous.add_trace(go.Scatter(x=d["mois"], y=d["prix_boite_pub"], line=dict(shape="hv", color=o.COULEUR["SE"]), showlegend=False), 4, 1)
        o.mise_en_page(sous, 560, showlegend=True, legend=dict(orientation="h", y=0.36, x=0))
        sous.update_annotations(font=dict(size=12, color=o.ENCRE2), xanchor="left", x=0)
        return badges, fig, sous

    return {"previsibilite": vue_previsibilite, "facteurs": vue_facteurs, "signaux": vue_signaux, "trajectoire": vue_trajectoire}
