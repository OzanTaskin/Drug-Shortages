"""Dashboard DALAS — pénuries de médicaments en Europe et en France.

Lancement : python app.py  (puis http://127.0.0.1:8050). Données : dossier donnees/ (tables résumées).
Organisation, comme une analyse exploratoire : vue d'ensemble (qualité, description, géographie), distributions
(une variable), évolution (séries temporelles, anomalies, classes), relations (deux variables), fiche d'une substance.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import pearsonr, skew, spearmanr

DONNEES = Path(__file__).resolve().parent / "donnees"

NOMS = {"FR": "France", "IT": "Italie", "DE": "Allemagne", "NO": "Norvège", "SE": "Suède",
        "CZ": "Tchéquie", "SK": "Slovaquie"}
ISO3 = {"FR": "FRA", "IT": "ITA", "DE": "DEU", "NO": "NOR", "SE": "SWE", "CZ": "CZE", "SK": "SVK"}
POPULATION = {"FR": 68.4, "IT": 59.0, "DE": 83.5, "NO": 5.55, "SE": 10.55, "CZ": 10.9, "SK": 5.42}  # millions, 2024
# Un pays = une couleur, la même partout (palette lisible aussi en cas de daltonisme)
COULEURS = {"FR": "#3987e5", "IT": "#d95926", "DE": "#199e70", "NO": "#c98500", "SE": "#d55181",
            "CZ": "#0ca30c", "SK": "#9085e9"}   # palette sombre du skill dataviz, validée sur le fond #232325
SOURCES = {
    "FR": "Signalements des laboratoires à l'ANSM (2019-2025). Les durées viennent de la page publique de l'ANSM, "
          "connue par photos archivées.",
    "IT": "Liste des médicaments manquants de l'AIFA, connue par photos archivées (mensuelles de 11/2021 à 05/2023 "
          "et de 11/2023 à 10/2025).",
    "DE": "Pénuries du BfArM, connues par photos archivées, depuis 07/2024 seulement.",
    "NO": "Registre des pénuries du DMP en fichiers annuels, jusqu'en 06/2024 : la courbe avance par marches.",
    "SE": "Registre complet de l'agence Läkemedelsverket, 2019-2025.",
    "CZ": "Registre complet de l'agence SÚKL, 2019-2025.",
    "SK": "Registre complet de l'agence ŠÚKL, depuis 04/2019.",
}
# Thème sombre (skills apple-design et dataviz, contrastes calculés sur la carte #232325) :
# texte 14,4:1, secondaire 6,1:1, accent 5,5:1, signal 5,7:1
GRIS, ENCRE = "#a1a1a6", "#f5f5f7"
ACCENT = "#5b9bf0"
POLICE = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
GRILLE_C = "#38383a"
SEQ = [[0, "#26364d"], [0.5, "#3d6fb3"], [1, "#86b6ef"]]      # intensité : une seule teinte, du fond vers le bleu clair
DIV = [[0, "#e66767"], [0.5, "#38383a"], [1, "#3987e5"]]      # corrélations : rouge ↔ gris neutre ↔ bleu


def pastille(p):
    """Petit carré à la couleur du pays : l'identité est portée par la marque, jamais par la couleur du texte."""
    return html.Span("■", style={"color": COULEURS[p], "fontSize": "14px"})

NOTE = {"fontSize": "13px", "color": "#a1a1a6"}

DEBUT, FIN = pd.Timestamp("2019-01-01"), pd.Timestamp("2025-12-01")
TOUS_MOIS = pd.date_range(DEBUT, FIN, freq="MS")

# Mois où la source de chaque pays est fiable (les autres restent vides, jamais comptés comme zéro).
FIABLE = {
    "FR": [("2019-01", "2025-12")], "SE": [("2019-01", "2025-12")], "CZ": [("2019-01", "2025-12")],
    "SK": [("2019-05", "2025-12")], "NO": [("2019-01", "2024-06")],
    "IT": [("2021-11", "2023-05"), ("2023-11", "2025-10")], "DE": [("2024-07", "2025-12")],
}


def fiable(pays, mois):
    return any(pd.Timestamp(a + "-01") <= mois <= pd.Timestamp(b + "-01") for a, b in FIABLE[pays])


def fiable_flux(pays, mois):
    """Un début de pénurie n'est mesurable que si le mois précédent est aussi observé."""
    return fiable(pays, mois) and (pays == "FR" or fiable(pays, mois - pd.offsets.MonthBegin(1)))


PAYS = list(NOMS)
GRILLE = pd.MultiIndex.from_product([PAYS, TOUS_MOIS], names=["pays", "mois"])

# ------------------------------------------------------------------ données
DEB = pd.read_parquet(DONNEES / "debuts.parquet")
DEB["mois"] = pd.to_datetime(DEB["mois"])
DEB["atc3"] = DEB["atc5"].str[:3]   # classe à 3 caractères (ATC niveau 2 de l'OMS)
LIB = pd.read_parquet(DONNEES / "libelles_atc.parquet").set_index("atc5")
LIB3 = LIB.drop_duplicates("atc2").set_index("atc2")["libelle_atc2"]   # classe à 3 caractères (ex. J01)

FLUX = DEB.groupby(["pays", "mois"])["atc5"].nunique().reindex(GRILLE, fill_value=0).rename("nouvelles").reset_index()
FLUX["ok"] = [fiable_flux(p, m) for p, m in zip(FLUX["pays"], FLUX["mois"])]
FLUX.loc[~FLUX["ok"], "nouvelles"] = np.nan
OK_FLUX = FLUX[FLUX["ok"]][["pays", "mois"]]

STOCK = pd.read_parquet(DONNEES / "stock_pays_mois.parquet")
STOCK["mois"] = pd.to_datetime(STOCK["mois"])
STOCK = STOCK.set_index(["pays", "mois"]).reindex(GRILLE).reset_index()
# Le nombre de pénuries en cours démarre trop bas au lancement d'un registre (pénuries antérieures absentes) :
# on ne l'affiche qu'après un temps de montée en charge (Slovaquie, Norvège) ou une fenêtre complète (France : 4 mois).
DEBUT_STOCK = {"FR": "2019-04-01", "SK": "2020-01-01", "NO": "2020-01-01"}
STOCK.loc[[not fiable(p, m) or m < pd.Timestamp(DEBUT_STOCK.get(p, "2019-01-01")) for p, m in zip(STOCK["pays"], STOCK["mois"])],
          "substances"] = np.nan
STOCK["interp"] = STOCK.groupby("pays")["substances"].transform(lambda x: x.interpolate(limit_area="inside"))
STOCK["estime"] = STOCK["substances"].isna() & STOCK["interp"].notna()

DUR = pd.read_parquet(DONNEES / "durees.parquet")
DUR["debut"] = pd.to_datetime(DUR["debut"])
CLOT = pd.read_parquet(DONNEES / "clotures_groupees.parquet")
CLOT["jour"] = pd.to_datetime(CLOT["jour"])
# Clôtures groupées exceptionnelles : au-delà de la moustache (Q3 + 1,5 écart interquartile) des clôtures groupées du
# pays. La France est exclue : sa série vient des signalements des laboratoires, pas de la page d'archives.
def _extremes(g):
    q1, q3 = g["n"].quantile([0.25, 0.75])
    return g[g["n"] > q3 + 1.5 * (q3 - q1)]


CLOT_EXC = pd.concat([_extremes(g) for _, g in CLOT[CLOT["pays"] != "FR"].groupby("pays")])
SGF = pd.read_parquet(DONNEES / "signalements_fr.parquet")
SGF["date_signalement"] = pd.to_datetime(SGF["date_signalement"])
SUBV = pd.read_parquet(DONNEES / "substances_vue.parquet")
CONSO = pd.read_parquet(DONNEES / "consommation.parquet")
STRUCTURE = json.load(open(DONNEES / "structure.json", encoding="utf-8"))
NOM_SUBST = {k: v for k, v in LIB["libelle_atc5"].to_dict().items() if isinstance(v, str)}

# Variables mesurées par substance (une ligne = une substance), pour les distributions et les relations
VARS_SUBST = {
    "boites_2024": "Boîtes remboursées en 2024 (France)",
    "nb_presentations": "Présentations commercialisées (dosages, boîtes)",
    "nb_signalements": "Signalements ANSM 2019-2025",
    "nb_mois_penurie": "Mois avec une nouvelle pénurie (tous pays)",
    "nb_pays_touches": "Pays touchés (sur 7)",
    "duree_mediane_j": "Durée médiane d'une pénurie (jours)",
}

OPTIONS_MOIS = [{"label": m.strftime("%m/%Y"), "value": m.strftime("%Y-%m")} for m in TOUS_MOIS]
VUES = [("apercu", "Vue d'ensemble"), ("distributions", "Distributions"), ("evolution", "Évolution"),
        ("relations", "Relations"), ("substance", "Substance")]

app = Dash(__name__, title="Pénuries de médicaments — DALAS", suppress_callback_exceptions=True)
app.layout = html.Div([
    html.Header([
        html.Div([html.H1("Pénuries de médicaments"),
                  html.P(["Europe et France, 2019-2025 · Projet DALAS — Ozan Taskin, Rahim Belkacemi"],
                         className="sous-titre")]),
        html.P([html.B("Pénurie"), " : une substance (ex. paracétamol) dont au moins un médicament est indisponible. "
                "Un mois sans donnée fiable reste vide."], className="definition"),
    ], className="entete"),
    html.Div([
        html.Div([html.Label("De"), dcc.Dropdown(OPTIONS_MOIS, "2019-01", id="debut", clearable=False)],
                 style={"width": "120px"}),
        html.Div([html.Label("à"), dcc.Dropdown(OPTIONS_MOIS, "2025-12", id="fin", clearable=False)],
                 style={"width": "120px"}),
        html.Div([html.Label("Pays"), dcc.Checklist(
            [{"label": html.Span([pastille(p), " " + NOMS[p]], style={"marginRight": "12px"}), "value": p}
             for p in PAYS], PAYS, id="pays", inline=True)]),
    ], className="filtres"),
    dcc.Tabs([dcc.Tab(label=t, value=k, className="onglet", selected_className="onglet--actif") for k, t in VUES],
             value="apercu", id="onglet", className="onglets"),
    dcc.Store(id="pays-actif", data="FR"),
    html.Div(id="vue", className="contenu"),
], className="page")


# ------------------------------------------------------------------ outils
def bornes(debut, fin):
    return pd.Timestamp(debut + "-01"), pd.Timestamp(fin + "-01")


def dans(df, debut, fin, pays, col="mois"):
    d0, d1 = bornes(debut, fin)
    return df[df[col].between(d0, d1 + pd.offsets.MonthEnd(0)) & df["pays"].isin(pays or [])]


def mise_en_page(fig, hauteur, **kw):
    """Style commun (skill dataviz) : grille et axes en filet gris, barres fines à bout arrondi, texte en encre."""
    options = dict(margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(color=ENCRE, size=13, family=POLICE), barcornerradius=4, bargap=0.35,
                   hoverlabel=dict(bgcolor="#232325", bordercolor=GRILLE_C, font=dict(color=ENCRE, family=POLICE)),
                   legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12)))
    options.update(kw)
    fig.update_layout(height=hauteur, **options)
    if not any(tr.type == "choropleth" for tr in fig.data):   # ces graphiques n'ont pas d'axes cartésiens
        fig.update_xaxes(gridcolor=GRILLE_C, linecolor=GRILLE_C, zeroline=False)
        fig.update_yaxes(gridcolor=GRILLE_C, linecolor=GRILLE_C, zeroline=False)
    return fig


def etiquettes_fin(fig, fins, actif=None):
    """Étiquette directe sur la seule courbe mise en avant : texte en encre, pastille à la couleur du pays."""
    for p, x, y in fins:
        if p == actif:
            fig.add_annotation(x=x, y=y, text=f"<span style='color:{COULEURS[p]}'>●</span> <b>{NOMS[p]}</b>",
                               showarrow=False, xanchor="left", xshift=6, font=dict(color=ENCRE, size=13))


def lissage(serie):
    return serie.rolling(3, center=True, min_periods=2).mean().where(serie.notna())


def courbes(df, valeur, actif, hauteur=420, titre_y="", lisser=True):
    fig = go.Figure()
    fins = []
    for p in [x for x in PAYS if x != actif] + [actif]:
        g = df[df["pays"] == p].sort_values("mois")
        if g.empty or g[valeur].notna().sum() == 0:
            continue
        y = lissage(g[valeur]) if lisser else g[valeur]
        mis = p == actif
        style = dict(color=COULEURS[p], width=3 if mis else 2)
        opac = 1 if mis else 0.55
        if "estime" in g and g["estime"].any():
            marge = g["estime"] | g["estime"].shift(1, fill_value=False) | g["estime"].shift(-1, fill_value=False)
            fig.add_scatter(x=g["mois"], y=g["interp"].where(marge), mode="lines", showlegend=False, hoverinfo="skip",
                            opacity=opac, line=dict(**style, dash="dot"))
        fig.add_scatter(x=g["mois"], y=y, mode="lines", name=NOMS[p], opacity=opac, line=style, legendrank=PAYS.index(p),
                        hovertemplate=f"{NOMS[p]} : %{{y:.0f}}<extra></extra>")
        reste = g.assign(y=y).dropna(subset=["y"])
        fins.append((p, reste["mois"].iloc[-1], reste["y"].iloc[-1]))
    etiquettes_fin(fig, fins, actif)
    return mise_en_page(fig, hauteur, hovermode="x unified", margin=dict(l=10, r=90, t=10, b=10),
                        yaxis=dict(title=titre_y, rangemode="tozero"),
                        legend=dict(orientation="h", y=-0.12, x=0, yanchor="top", font=dict(size=12)))


def sous_onglets(ident, items):
    """Sous-onglets : raccourcissent les pages, une question par écran."""
    return dcc.Tabs(id=ident, value=items[0][0], className="sous-onglets", children=[
        dcc.Tab(label=lib, value=val, children=html.Div(contenu, className="panneau"), className="sous-onglet",
                selected_className="sous-onglet--actif") for val, lib, contenu in items])


def kpi(valeur, libelle):
    """Tuile : libellé en petit au-dessus, valeur en grand."""
    return html.Div([html.Div(libelle, className="l"), html.Div(valeur, className="v")], className="kpi")


def court(texte, n=38):
    return texte if len(texte) <= n else texte[: n - 1] + "…"


def fmt(n):
    return f"{n:,.0f}".replace(",", " ")


TICK_J = [1, 7, 30, 90, 365, 1095, 3650]
TICK_T = ["1 jour", "1 sem.", "1 mois", "3 mois", "1 an", "3 ans", "10 ans"]


# ================================================================== 1. Vue d'ensemble
def tableau_structure():
    lignes = [html.Tr([html.Td(t["nom"], style={"fontWeight": 600}), html.Td(t["ligne"]), html.Td(fmt(t["lignes"])),
                       html.Td(str(t["colonnes"])), html.Td(t["cles"]), html.Td(f"{t['manquants']} %")])
              for t in STRUCTURE]
    return html.Table([html.Thead(html.Tr([html.Th("Table"), html.Th("Une ligne ="), html.Th("Lignes"),
                                           html.Th("Colonnes"), html.Th("Clés de jointure"), html.Th("Cases vides")])),
                       html.Tbody(lignes)], className="tableau")


def fig_types():
    couleurs = {"nombres": "#5b9bf0", "catégories / texte": "#E69F00", "dates": "#009E73", "oui / non": "#CC79A7"}
    fig = go.Figure()
    for k, c in couleurs.items():
        fig.add_bar(y=[t["nom"] for t in STRUCTURE][::-1], x=[t["types"][k] for t in STRUCTURE][::-1], name=k,
                    orientation="h", marker_color=c, hovertemplate="%{y} : %{x} colonnes " + k + "<extra></extra>")
    return mise_en_page(fig, 330, barmode="stack", xaxis=dict(title="nombre de colonnes par type", gridcolor="#38383a"),
                        legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=10, b=10))


PROFILS = json.load(open(DONNEES / "profil.json", encoding="utf-8"))
OPTIONS_TABLES = [{"label": t["nom"], "value": t["table"]} for t in PROFILS]


def vue_apercu():
    return html.Div([
        html.Section([
            html.Div([html.H4("Le jeu de données", className="titre-section"),
                      html.Div(dcc.Dropdown(OPTIONS_TABLES, "shortage_events", id="table-profil", clearable=False),
                               className="selecteur")], className="entete-section"),
            html.Div(id="tuiles-profil", className="kpis kpis-4"),
            html.Div(id="profil-colonnes", className="defilant"),
        ], className="bloc"),
        html.Section([
            html.Div([
                html.Div([
                    html.H4("Où démarrent les pénuries ?", className="titre-section"),
                    html.P(id="lecture-carte", className="lecture"),
                    dcc.Graph(id="carte", config={"displayModeBar": False}),
                    html.P("Moyenne mensuelle. Gris : non observé. Cliquez un pays.", style=NOTE),
                ]),
                html.Div([html.Div(id="fiche-pays")]),
            ], className="colonnes"),
        ], className="bloc"),
        html.Section([
            html.H4("Quels mois sont observés de façon fiable ?", className="titre-section"),
            dcc.Graph(id="fiabilite", config={"displayModeBar": False}),
            html.P([html.Span("■ ", style={"color": "#5b9bf0"}), "fiable   ", html.Span("■ ", style={"color": "#48484a"}),
                    "pas de données : laissé vide, jamais compté comme zéro"], style=NOTE),
        ], className="bloc"),
    ])


@app.callback(Output("tuiles-profil", "children"), Output("profil-colonnes", "children"), Input("table-profil", "value"))
def profil_table(table):
    t = next(x for x in PROFILS if x["table"] == table)
    tuiles = [kpi(fmt(t["lignes"]), "Lignes"), kpi(str(t["colonnes"]), "Colonnes"),
              kpi(f"{t['part_manquants']:.1f} %", "Valeurs manquantes"),
              kpi(fmt(t["doublons"]), "Doublons")]
    haut = max([c["manquant"] for c in t["profil"]] + [1])
    lignes = [html.Tr([
        html.Td(c["colonne"], className="nom-colonne"), html.Td(c["type"], className="secondaire"),
        html.Td(c["resume"]),
        html.Td(html.Div(html.Div(style={"width": f"{min(100, 100 * c['manquant'] / haut):.0f}%"},
                                  className="barre-pleine" if c["manquant"] > 0 else ""), className="barre")),
        html.Td(f"{c['manquant']:.1f} %", className="nombre")]) for c in t["profil"]]
    tableau = html.Table([html.Thead(html.Tr([html.Th("Colonne"), html.Th("Type"), html.Th("Min / moy / max"),
                                              html.Th("% manquant"), html.Th("")])),
                          html.Tbody(lignes)], className="tableau profil")
    return tuiles, tableau


@app.callback(Output("carte", "figure"), Output("lecture-carte", "children"),
              Input("debut", "value"), Input("fin", "value"), Input("pays", "value"))
def fig_carte(debut, fin, pays):
    d = dans(FLUX, debut, fin, pays)
    moy = d.groupby("pays")["nouvelles"].mean().dropna()
    val = moy
    absents = [p for p in PAYS if p not in val.index]
    fig = go.Figure()
    fig.add_choropleth(locations=[ISO3[p] for p in absents], z=[0] * len(absents),
                       colorscale=[[0, "#3a3a3c"], [1, "#3a3a3c"]], showscale=False, marker_line_color="#232325",
                       text=[f"{NOMS[p]} : non observé sur la période" for p in absents], hoverinfo="text")
    unite = "nouvelles pénuries par mois"
    fig.add_choropleth(locations=[ISO3[p] for p in val.index], z=val.values, customdata=list(val.index),
                       colorscale=SEQ, zmin=0, marker_line_color="#232325", marker_line_width=1,
                       colorbar=dict(title=dict(text=unite, side="right"), thickness=10, len=0.7),
                       text=[f"<b>{NOMS[p]}</b><br>{moy[p]:.0f} nouvelles pénuries par mois en moyenne" for p in val.index],
                       hoverinfo="text")
    fig.update_geos(scope="europe", projection_type="natural earth", showcountries=True, countrycolor="#232325",
                    showland=True, landcolor="#2c2c2e", showframe=False, showcoastlines=False,
                    lataxis_range=[36, 71], lonaxis_range=[-12, 32], bgcolor="rgba(0,0,0,0)",
                    showocean=False, showlakes=False)
    mise_en_page(fig, 440, margin=dict(l=0, r=0, t=0, b=0))
    if len(val):
        haut, bas = val.idxmax(), val.idxmin()
        lecture = [html.B(NOMS[haut]), f" : {val[haut]:.0f} nouvelles pénuries par mois", " ; ", html.B(NOMS[bas]),
                   f" : {val[bas]:.0f}." + (" France : signalements des laboratoires, base plus large." if "FR" in (haut, bas)
                                            else "")]
    else:
        lecture = "Aucun pays sélectionné."
    return fig, lecture


@app.callback(Output("pays-actif", "data"), Input("carte", "clickData"), prevent_initial_call=True)
def choisir_pays(click):
    pt = (click or {}).get("points", [{}])[0]
    return pt.get("customdata") or "FR"


@app.callback(Output("fiche-pays", "children"), Input("pays-actif", "data"), Input("debut", "value"),
              Input("fin", "value"))
def fiche_pays(actif, debut, fin):
    d0, d1 = bornes(debut, fin)
    dur = DUR[(DUR["pays"] == actif) & DUR["debut"].between(d0, d1)]["duree_j"]
    fl = FLUX[(FLUX["pays"] == actif) & FLUX["mois"].between(d0, d1) & FLUX["ok"]]
    top = DEB[(DEB["pays"] == actif) & DEB["mois"].between(d0, d1)].merge(OK_FLUX, on=["pays", "mois"])
    top = top.groupby("atc3")["atc5"].size().sort_values(ascending=False).head(5)
    fig_top = go.Figure(go.Bar(x=top.values[::-1], y=[court(LIB3.get(c, c) or c, 30) for c in top.index[::-1]],
                               orientation="h", marker_color=COULEURS[actif], width=0.5,
                               hovertemplate="%{y} : %{x} nouvelles pénuries<extra></extra>"))
    mise_en_page(fig_top, 210, margin=dict(l=10, r=10, t=4, b=10))
    return html.Div([
        html.H4([pastille(actif), f" {NOMS[actif]}"], style={"marginTop": 0}),
        html.Div([kpi(f"{fl['nouvelles'].mean():.0f}" if len(fl) else "—", "nouvelles pénuries / mois"),
                  kpi(f"{dur.median():.0f} j" if len(dur) else "—", "durée médiane")], className="kpis"),
        html.P(SOURCES[actif], style=NOTE),
        html.Div("Classes les plus touchées", className="titre-petit"),
        dcc.Graph(figure=fig_top, config={"displayModeBar": False}),
    ], className="sous")


# ================================================================== 2. Distributions (une variable à la fois)
VARS_DISTRIB = {"duree": "Durée d'une pénurie terminée (jours, une ligne = un épisode)",
                **{k: v + " (une ligne = une substance)" for k, v in VARS_SUBST.items()},
                "labos": "Signalements par laboratoire (France, une ligne = un laboratoire)"}


TITRES_UNI = {"duree": "durée d'une pénurie", "boites_2024": "boîtes remboursées en 2024",
              "nb_presentations": "présentations", "nb_signalements": "signalements ANSM",
              "nb_mois_penurie": "mois avec une nouvelle pénurie", "nb_pays_touches": "pays touchés",
              "duree_mediane_j": "durée médiane (jours)", "labos": "signalements par laboratoire"}


TITRES_UNI = {"duree": "durée d'une pénurie (jours)", "boites_2024": "boîtes remboursées en 2024",
              "nb_presentations": "présentations", "nb_signalements": "signalements ANSM",
              "nb_mois_penurie": "mois avec une nouvelle pénurie", "nb_pays_touches": "pays touchés",
              "duree_mediane_j": "durée médiane (jours)", "labos": "signalements par laboratoire"}


def vue_distributions():
    return html.Div([
        html.Div([
            html.Div([html.Label("Variable"), dcc.Dropdown([{"label": v, "value": k} for k, v in VARS_DISTRIB.items()],
                                                           "duree", id="var-uni", clearable=False)],
                     style={"flex": "3 1 420px"}),
            html.Div([html.Label("Échelle"), dcc.RadioItems(
                [{"label": " logarithmique", "value": "log"}, {"label": " linéaire", "value": "lin"}],
                "log", id="echelle-uni", inline=True)], style={"flex": "1 1 220px"}),
        ], style={"display": "flex", "gap": "18px", "flexWrap": "wrap", "marginBottom": "6px"}),
        html.Div(id="tuiles-uni", className="kpis kpis-6"),
        sous_onglets("onglets-uni", [
            ("forme", "Forme", [html.P(id="lecture-uni", className="lecture"),
                                dcc.Graph(id="forme-uni", config={"displayModeBar": False}),
                                html.P("Boîte au-dessus : quartiles. Traits : médiane (noir), moyenne (rouge).",
                                       style=NOTE)]),
            ("lois", "Quelle loi ?", [html.Div(id="verdict-uni", className="kpis"),
                                      dcc.Graph(id="lois-uni", config={"displayModeBar": False}),
                                      html.P("Courbe : la cloche (loi normale) de même moyenne et même écart-type. "
                                             "Loi de puissance : la queue forme une droite en échelles log-log.",
                                             style=NOTE)]),
            ("groupes", "Comparer", [html.P(id="lecture-groupes", className="lecture"),
                                     dcc.Graph(id="groupes-uni", config={"displayModeBar": False})]),
            ("extremes", "Valeurs extrêmes", [html.Div(id="tuiles-extremes", className="kpis"),
                                              html.Div([
                                                  html.Div([dcc.Graph(id="boite-uni", config={"displayModeBar": False})],
                                                           className="gauche"),
                                                  html.Div([html.Div("Les 5 plus grandes valeurs", className="titre-petit"),
                                                            html.Div(id="top-uni")], className="droite"),
                                              ], className="colonnes"),
                                              html.P("Une valeur extrême peut être exacte : signalée, jamais supprimée.",
                                                     style=NOTE)]),
        ]),
    ], className="bloc")


def valeurs_uni(var, debut, fin, pays):
    """Tableau (valeur, nom, groupe) de la variable choisie."""
    d0, d1 = bornes(debut, fin)
    if var == "duree":
        d = DUR[DUR["debut"].between(d0, d1) & DUR["pays"].isin(pays or [])]
        return pd.DataFrame({"valeur": d["duree_j"].values,
                             "nom": [f"{NOM_SUBST.get(a) or a} ({NOMS[p]})" for a, p in zip(d["atc5"], d["pays"])],
                             "groupe": d["pays"].values})
    if var == "labos":
        c = SGF[SGF["date_signalement"].between(d0, d1 + pd.offsets.MonthEnd(0))]["laboratoire_norm"].fillna("inconnu")
        c = c.value_counts()
        return pd.DataFrame({"valeur": c.values, "nom": [x.capitalize() for x in c.index], "groupe": "tous"})
    d = SUBV[SUBV[var].notna()]
    return pd.DataFrame({"valeur": d[var].values, "nom": d["libelle_atc5"].fillna(d["atc5"]).values, "groupe": "tous"})


def en_log(v):
    """Passage au log10 ; décalage de 1 si la variable contient des zéros."""
    decal = 1 if (v <= 0).any() else 0
    return np.log10(np.clip(v + decal, 1e-9, None)), decal


def graduations_log(lv, decal, var):
    if var == "duree":
        return [np.log10(t) for t in TICK_J], TICK_T
    reels = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000,
             10_000_000, 30_000_000, 100_000_000, 300_000_000]
    reels = [r for r in reels if r + decal > 0 and np.log10(r + decal) <= lv.max() + 0.3]
    return [np.log10(r + decal) for r in reels], [fmt(r) for r in reels]


def nombre(x):
    return f"{x:,.1f}".replace(",", " ").replace(".0", "") if abs(x) < 1000 else fmt(x)


def stats_uni(v):
    q1, q3 = v.quantile([0.25, 0.75])
    return dict(n=len(v), moy=v.mean(), med=v.median(), mode=v.round(0).mode().iloc[0], ecart=v.std(),
                mad=(v - v.median()).abs().median(), q1=q1, q3=q3, asym=skew(v))


def normale(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def groupes_de(var, t):
    """Découpage pour comparer : pays pour les durées, liste critique de l'UE pour les substances."""
    if var == "duree":
        return [(NOMS[g], COULEURS[g], t["groupe"] == g) for g in PAYS if (t["groupe"] == g).sum() >= 20]
    if var == "labos":
        return []
    crit = t["nom"].isin(set(SUBV.loc[SUBV["ue_critique"] == True, "libelle_atc5"].dropna()))  # noqa: E712
    return [("liste critique de l'UE", COULEURS["SE"], crit), ("autres substances", COULEURS["FR"], ~crit)]


@app.callback(Output("tuiles-uni", "children"), Output("lecture-uni", "children"), Output("forme-uni", "figure"),
              Output("verdict-uni", "children"), Output("lois-uni", "figure"), Output("lecture-groupes", "children"),
              Output("groupes-uni", "figure"), Output("tuiles-extremes", "children"), Output("boite-uni", "figure"),
              Output("top-uni", "children"),
              Input("var-uni", "value"), Input("echelle-uni", "value"), Input("debut", "value"), Input("fin", "value"),
              Input("pays", "value"), Input("pays-actif", "data"))
def fig_uni(var, ech, debut, fin, pays, actif):
    t = valeurs_uni(var, debut, fin, pays)
    vide = go.Figure()
    if len(t) < 10:
        return [], "Pas assez de données avec ces filtres.", vide, [], vide, "", vide, [], vide, ""
    v = t["valeur"].astype(float)
    st = stats_uni(v)
    unite = " j" if var in ("duree", "duree_mediane_j") else ""
    log = ech == "log"
    lv, decal = en_log(v)
    x = lv if log else v
    t = t.assign(x=np.asarray(x))
    titre = TITRES_UNI[var] + (" — échelle log" if log else "")
    axe = dict(title=titre)
    if log:
        vals, txt = graduations_log(pd.Series(lv), decal, var)
        axe.update(tickvals=vals, ticktext=txt)
    ax = lambda val: (np.log10(val + decal) if val + decal > 0 else 0) if log else val

    tuiles = [kpi(nombre(st["med"]) + unite, "médiane"), kpi(nombre(st["moy"]) + unite, "moyenne"),
              kpi(nombre(st["mode"]) + unite, "mode"), kpi(nombre(st["ecart"]) + unite, "écart-type"),
              kpi(f"{nombre(st['q1'])} – {nombre(st['q3'])}{unite}", "Q1 – Q3"),
              kpi(f"{st['asym']:.1f}", "asymétrie")]

    # Forme : histogramme + boîte au-dessus, médiane et moyenne marquées
    forme = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.16, 0.84], vertical_spacing=0.03)
    forme.add_box(x=t["x"], marker_color="#5b9bf0", boxpoints=False, showlegend=False, row=1, col=1,
                  hoverinfo="skip", line=dict(width=1.5))
    forme.add_histogram(x=t["x"], nbinsx=45, marker_color="#5b9bf0", opacity=0.85, showlegend=False, row=2, col=1,
                        hovertemplate="%{y} observations<extra></extra>")
    for val, c, nom in [(st["med"], ENCRE, "médiane"), (st["moy"], CRIT, "moyenne")]:
        forme.add_vline(x=ax(val), line=dict(color=c, width=2), row=2, col=1)
        forme.add_annotation(x=ax(val), y=1, yref="y2 domain", text=f"{nom} {nombre(val)}{unite}", showarrow=False,
                             xanchor="left" if nom == "moyenne" else "right", xshift=4 if nom == "moyenne" else -4,
                             font=dict(color=ENCRE, size=12), bgcolor="rgba(35,35,37,0.85)")
    mise_en_page(forme, 400, margin=dict(l=10, r=10, t=10, b=10))
    forme.update_xaxes(axe, row=2, col=1)
    forme.update_yaxes(title="observations", row=2, col=1)
    forme.update_yaxes(showticklabels=False, row=1, col=1)
    if st["asym"] > 2:
        lecture = (f"{fmt(st['n'])} observations. Très asymétrique : la moyenne ({nombre(st['moy'])}{unite}) dépasse nettement la médiane "
                   f"({nombre(st['med'])}{unite}), tirée par quelques très grandes valeurs.")
    else:
        lecture = f"{fmt(st['n'])} observations. Plutôt symétrique : moyenne ({nombre(st['moy'])}) et médiane ({nombre(st['med'])}) proches."

    # Quelle loi ? normale, log-normale, loi de puissance
    a_log = skew(lv)
    pos = np.sort(v[v > 0].values)
    ccdf = 1 - np.arange(len(pos)) / len(pos)
    queue = pos >= np.quantile(pos, 0.8)
    lx, ly = np.log10(pos[queue]), np.log10(ccdf[queue])
    pente, b = np.polyfit(lx, ly, 1) if queue.sum() > 5 and lx.std() > 0 else (np.nan, np.nan)
    r2 = np.corrcoef(lx, ly)[0, 1] ** 2 if queue.sum() > 5 and lx.std() > 0 else np.nan
    lois = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                         subplot_titles=["Normale ? (valeurs)", "Log-normale ? (log des valeurs)",
                                         "Loi de puissance ? (queue, log-log)"])
    coupe = v[v <= v.quantile(0.99)]
    lois.add_histogram(x=coupe, histnorm="probability density", nbinsx=40, marker_color="#4a6a94", showlegend=False,
                       row=1, col=1, hoverinfo="skip")
    gx = np.linspace(coupe.min(), coupe.max(), 200)
    lois.add_scatter(x=gx, y=normale(gx, st["moy"], st["ecart"]), mode="lines", line=dict(color=ENCRE, width=2),
                     showlegend=False, row=1, col=1, hoverinfo="skip")
    lois.add_histogram(x=lv, histnorm="probability density", nbinsx=30, marker_color="#4a6a94", showlegend=False,
                       row=1, col=2, hoverinfo="skip")
    gl = np.linspace(lv.min(), lv.max(), 200)
    lois.add_scatter(x=gl, y=normale(gl, lv.mean(), lv.std()), mode="lines", line=dict(color=ENCRE, width=2),
                     showlegend=False, row=1, col=2, hoverinfo="skip")
    pas = max(len(pos) // 600, 1)
    lois.add_scatter(x=pos[::pas], y=ccdf[::pas], mode="markers", marker=dict(color="#4a6a94", size=6),
                     showlegend=False, row=1, col=3, hovertemplate="%{y:.1%} des valeurs ≥ %{x:,.0f}<extra></extra>")
    if not np.isnan(pente):
        xs = np.array([lx.min(), lx.max()])
        lois.add_scatter(x=10 ** xs, y=10 ** (pente * xs + b), mode="lines", line=dict(color=CRIT, width=2),
                         showlegend=False, row=1, col=3, hoverinfo="skip")
    mise_en_page(lois, 330, margin=dict(l=10, r=10, t=40, b=10))
    lois.update_yaxes(showticklabels=False, row=1, col=1)
    lois.update_yaxes(showticklabels=False, row=1, col=2)
    lois.update_xaxes(type="log", row=1, col=3, tickvals=[1, 10, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000,
                                                           100_000_000], ticktext=["1", "10", "100", "1 000", "10 k",
                                                                                   "100 k", "1 M", "10 M", "100 M"])
    lois.update_yaxes(type="log", row=1, col=3, tickvals=[1, 0.1, 0.01, 0.001, 0.0001],
                      ticktext=["100 %", "10 %", "1 %", "0,1 %", "0,01 %"])
    if log:
        vals, txt = graduations_log(pd.Series(lv), decal, var)
        lois.update_xaxes(tickvals=vals, ticktext=txt, row=1, col=2)
    lois.update_annotations(font=dict(size=13, color=ENCRE))
    if abs(st["asym"]) < 1:
        verdict = "proche d'une normale"
    elif abs(a_log) < 0.8:
        verdict = "proche d'une log-normale"
    elif r2 > 0.95:
        verdict = "queue en loi de puissance"
    else:
        verdict = "aucune des trois exactement"
    tuiles_lois = [kpi(verdict, "verdict"), kpi(f"{st['asym']:.1f} → {a_log:.1f}", "asymétrie, avant → après log"),
                   kpi("—" if np.isnan(r2) else f"{r2:.2f}", "alignement de la queue (R², 1 = droite)")]

    # Comparer des groupes : courbes cumulées
    gr = groupes_de(var, t)
    comp = go.Figure()
    for nom, c, m in gr:
        xs = np.sort(t.loc[m, "x"].values)
        p_ = max(len(xs) // 500, 1)
        mis = var != "duree" or nom == NOMS.get(actif)
        comp.add_scatter(x=xs[::p_], y=(np.arange(1, len(xs) + 1) / len(xs))[::p_], mode="lines", name=nom,
                         line=dict(color=c, width=3 if mis else 2), opacity=1 if mis else 0.5,
                         hovertemplate=nom + " : %{y:.0%} des valeurs ≤ %{x:.2f}<extra></extra>")
    comp.add_hline(y=0.5, line=dict(color=GRILLE_C, width=1))
    mise_en_page(comp, 400, xaxis=axe, yaxis=dict(tickformat=".0%", title="part des observations"),
                 margin=dict(l=10, r=10, t=40, b=10))
    if not gr:
        lecture_g = "Pas de groupe à comparer pour cette variable."
    else:
        meds = {nom: t.loc[m, "valeur"].median() for nom, _, m in gr}
        h, b_ = max(meds, key=meds.get), min(meds, key=meds.get)
        lecture_g = (f"Médiane : de {nombre(meds[b_])}{unite} ({b_}) à {nombre(meds[h])}{unite} ({h}). "
                     "Courbe à droite = valeurs plus grandes.")

    # Valeurs extrêmes : trois règles du cours
    sig = int((np.abs(v - st["moy"]) > 3 * st["ecart"]).sum())
    sig_log = int((np.abs(lv - lv.mean()) > 3 * lv.std()).sum())
    iq = st["q3"] - st["q1"]
    n_iqr = int(((v > st["q3"] + 1.5 * iq) | (v < st["q1"] - 1.5 * iq)).sum())
    pc = lambda n: f"{n} ({100 * n / len(v):.1f} %)"
    tuiles_ext = [kpi(pc(sig), "au-delà de 3 écarts-types"), kpi(pc(sig_log), "au-delà de 3 écarts-types, en log"),
                  kpi(pc(n_iqr), "au-delà de 1,5 écart interquartile")]
    boite = go.Figure()
    for nom, c, m in (gr if var == "duree" else [(" ", "#5b9bf0", t["x"].notna())]):
        u = t[m]
        q1, q3 = np.percentile(u["x"], [25, 75])
        ext = u[u["x"] > q3 + 1.5 * (q3 - q1)]
        ext = pd.concat([ext.nlargest(5, "x"), ext.sample(min(len(ext), 100), random_state=0)])
        boite.add_box(y=u["x"], x=[nom] * len(u), name=nom, marker_color=c, boxpoints=False, line=dict(width=1.5),
                      showlegend=False)
        boite.add_scatter(x=[nom] * len(ext), y=ext["x"], mode="markers", showlegend=False, text=ext["nom"],
                          marker=dict(color=c, size=8, opacity=0.5, line=dict(color="#232325", width=1)),
                          hovertemplate="%{text}<extra>valeur extrême</extra>")
    mise_en_page(boite, 380, yaxis=axe)
    top = t.nlargest(5, "valeur")
    top_tab = html.Table([html.Tbody([html.Tr([html.Td(n), html.Td(nombre(x_) + unite, className="nombre")])
                                      for n, x_ in zip(top["nom"], top["valeur"])])], className="tableau grand")
    return (tuiles, lecture, forme, tuiles_lois, lois, lecture_g, comp, tuiles_ext, boite, top_tab)


# ================================================================== 3. Évolution (avec anomalies et classes)
HIVER = (pd.Timestamp("2022-10-01"), pd.Timestamp("2023-03-01"))
REF = (pd.Timestamp("2021-10-01"), pd.Timestamp("2022-03-01"))
TOP_CLASSES = DEB.groupby("atc3").size().sort_values(ascending=False).head(40).index
OPTIONS_CLASSES = [{"label": f"{c} — {LIB3.get(c, c)}", "value": c} for c in TOP_CLASSES]


def anomalies(debut, fin, pays, seuil=3.0):
    """Moments atypiques à vérifier (jamais supprimés) : variations mensuelles très éloignées de la normale du pays
    (écart robuste : médiane et MAD) et clôtures groupées (au moins 40 pénuries closes le même jour)."""
    d0, d1 = bornes(debut, fin)
    lignes = []
    for p in pays or []:
        s_ = STOCK[(STOCK["pays"] == p)].set_index("mois")["substances"]
        dif = s_.diff().dropna()
        if len(dif) < 12:
            continue
        mad = np.median(np.abs(dif - np.median(dif))) * 1.4826
        if mad == 0:
            continue
        z = (dif - np.median(dif)) / mad
        for m in z[(z.abs() > seuil) & z.index.to_series().between(d0, d1)].index:
            lignes.append((p, m, s_[m], f"variation de {dif[m]:+.0f} pénuries en un mois", abs(z[m]) * 10,
                           explication(p, m)))
    for r in CLOT_EXC[CLOT_EXC["pays"].isin(pays or []) & CLOT_EXC["jour"].between(d0, d1 + pd.offsets.MonthEnd(0))].itertuples():
        m = r.jour.to_period("M").to_timestamp()
        if not fiable(r.pays, m):
            continue
        v = STOCK[(STOCK["pays"] == r.pays) & (STOCK["mois"] == m)]["substances"]
        lignes.append((r.pays, m, v.iloc[0] if len(v) else np.nan, f"{r.n:.0f} pénuries closes le {r.jour:%d/%m/%Y}",
                       r.n / 10, "Date d'une photo d'archive ou d'un nettoyage de la liste : ces clôtures ne sont pas "
                                 "forcément de vraies résolutions."))
    out = pd.DataFrame(lignes, columns=["pays", "mois", "valeur", "ampleur", "poids", "raison"])
    return out.sort_values("poids", ascending=False).drop_duplicates(["pays", "mois"]) if len(out) else out


def explication(pays, mois):
    c = CLOT_EXC[(CLOT_EXC["pays"] == pays) & CLOT_EXC["jour"].between(mois - pd.offsets.MonthBegin(1), mois + pd.offsets.MonthEnd(0))]
    if len(c):
        r = c.sort_values("n", ascending=False).iloc[0]
        return (f"Clôture groupée de {r['n']:.0f} pénuries le {r['jour']:%d/%m/%Y} : date d'une photo d'archive ou d'un "
                "nettoyage de la liste, pas forcément de vraies résolutions.")
    if pays == "FR":
        return "Variation du nombre de signalements des laboratoires ; cause non établie."
    if pays == "NO":
        return "Fichiers annuels : les clôtures se concentrent aux changements d'année (29/12 au 03/01), d'où ces marches."
    return "Cause non établie."


def vue_evolution():
    return html.Div([
        sous_onglets("onglets-evo", [
            ("cours", "Pénuries en cours", [
                html.P(id="lecture-temps", className="lecture"),
                dcc.Graph(id="stock", config={"displayModeBar": False}),
                html.P("Losanges rouges : anomalies. Pointillés : estimation (Italie, 2023). France : durée supposée de "
                       "4 mois après chaque signalement.", style=NOTE)]),
            ("anomalies", "Anomalies", [
                html.P("Saut mensuel à plus de 3 écarts robustes de la normale du pays, ou clôture groupée hors norme "
                       "(règle des 1,5 écarts interquartiles).", className="lecture"),
                html.Div(id="anomalies")]),
            ("classes", "Par classe de médicaments", [
                html.Div([html.Label("Classe"), dcc.Dropdown(OPTIONS_CLASSES, "J01", id="classe", clearable=False)],
                         style={"maxWidth": "460px"}),
                html.P(id="lecture-choc", className="lecture"),
                html.Div([
                    html.Div([dcc.Graph(id="choc", config={"displayModeBar": False})], className="gauche"),
                    html.Div([dcc.Graph(id="choc-barres", config={"displayModeBar": False})], className="droite"),
                ], className="colonnes"),
                html.P("Bande orangée : hiver 2022-23. Moyenne glissante sur 3 mois.", style=NOTE)]),
        ]),
    ], className="bloc")


@app.callback(Output("stock", "figure"), Output("lecture-temps", "children"), Input("debut", "value"),
              Input("fin", "value"), Input("pays", "value"), Input("pays-actif", "data"))
def fig_stock(debut, fin, pays, actif):
    d = dans(STOCK, debut, fin, pays)
    fig = courbes(d, "substances", actif, titre_y="pénuries en cours", lisser=False)
    an = anomalies(debut, fin, pays)
    an = an[an["valeur"].notna()] if len(an) else an
    if len(an):
        fig.add_scatter(x=an["mois"], y=an["valeur"], mode="markers", showlegend=False,
                        marker=dict(color="#ff6b6b", size=11, symbol="diamond", line=dict(color="#232325", width=1)),
                        customdata=np.stack([an["pays"].map(NOMS), an["ampleur"]], axis=-1),
                        hovertemplate="<b>%{customdata[0]}</b> %{x|%m/%Y}<br>%{customdata[1]}<extra>anomalie</extra>")
    g = d[(d["pays"] == actif) & d["substances"].notna()]
    if g.empty:
        return fig, f"{NOMS[actif]} n'a pas de données fiables sur cette période. Cliquez un autre pays sur la carte."
    haut = g.loc[g["substances"].idxmax()]
    return fig, f"{NOMS[actif]} : jusqu'à {haut['substances']:.0f} pénuries en cours ({haut['mois']:%m/%Y})."


@app.callback(Output("anomalies", "children"), Input("debut", "value"), Input("fin", "value"), Input("pays", "value"))
def tab_anomalies(debut, fin, pays):
    an = anomalies(debut, fin, pays).sort_values("mois").head(12)
    if an.empty:
        return html.P("Aucune variation atypique sur la période et les pays choisis.", style=NOTE)
    corps = [html.Tr([html.Td(f"{r.mois:%m/%Y}"), html.Td([pastille(r.pays), " " + NOMS[r.pays]]),
                      html.Td(r.ampleur), html.Td(r.raison)]) for r in an.itertuples()]
    return html.Table([html.Thead(html.Tr([html.Th("Mois"), html.Th("Pays"), html.Th("Ce qui s'est passé"), html.Th("Ce que nous savons")])),
                       html.Tbody(corps)], className="tableau")


@app.callback(Output("fiabilite", "figure"), Input("debut", "value"), Input("fin", "value"), Input("pays", "value"))
def fig_fiabilite(debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    mois = pd.date_range(d0, d1, freq="MS")
    pays = [p for p in PAYS if p in (pays or [])]
    z = [[1 if fiable(p, m) else 0 for m in mois] for p in pays]
    texte = [[f"{NOMS[p]} {m:%m/%Y} : {'données fiables' if fiable(p, m) else 'pas de données fiables'}"
              for m in mois] for p in pays]
    fig = go.Figure(go.Heatmap(z=z, x=mois, y=[NOMS[p] for p in pays], text=texte, hoverinfo="text", showscale=False,
                               colorscale=[[0, "#3a3a3c"], [0.5, "#3a3a3c"], [0.5, "#5b9bf0"], [1, "#5b9bf0"]],
                               zmin=0, zmax=1, xgap=1, ygap=3))
    fig.update_yaxes(autorange="reversed")
    return mise_en_page(fig, 40 + 34 * len(pays), margin=dict(l=10, r=10, t=4, b=30))


def serie_classe(classe, pays):
    d = DEB[DEB["atc3"] == classe]
    s = d.groupby(["pays", "mois"])["atc5"].nunique().reindex(GRILLE, fill_value=0).rename("nouvelles").reset_index()
    s["ok"] = FLUX["ok"].values
    s.loc[~s["ok"], "nouvelles"] = np.nan
    return s[s["pays"].isin(pays or [])]


@app.callback(Output("choc", "figure"), Output("choc-barres", "figure"), Output("lecture-choc", "children"),
              Input("classe", "value"), Input("pays", "value"), Input("pays-actif", "data"))
def fig_choc(classe, pays, actif):
    s = serie_classe(classe, pays)
    s = s[s["mois"].between(pd.Timestamp("2021-01-01"), pd.Timestamp("2024-12-01"))]
    fig = courbes(s, "nouvelles", actif, hauteur=360, titre_y="nouvelles pénuries par mois")
    fig.add_vrect(x0=HIVER[0], x1=HIVER[1] + pd.offsets.MonthEnd(0), fillcolor="#f2a65a", opacity=0.18, line_width=0)
    lignes = []
    for p in [x for x in PAYS if x in (pays or [])]:
        g = s[s["pays"] == p].set_index("mois")["nouvelles"]
        a, b = g.loc[REF[0]:REF[1]], g.loc[HIVER[0]:HIVER[1]]
        if a.notna().sum() == 6 and b.notna().sum() == 6:
            lignes.append((p, a.mean(), b.mean()))
    bar = go.Figure()
    bar.add_bar(x=[NOMS[p] for p, _, _ in lignes], y=[a for _, a, _ in lignes], name="hiver 2021-22",
                marker_color="#636366", hovertemplate="%{x} : %{y:.1f} par mois<extra>hiver 2021-22</extra>")
    bar.add_bar(x=[NOMS[p] for p, _, _ in lignes], y=[b for _, _, b in lignes], name="hiver 2022-23",
                marker_color=[COULEURS[p] for p, _, _ in lignes],
                hovertemplate="%{x} : %{y:.1f} par mois<extra>hiver 2022-23</extra>")
    mise_en_page(bar, 360, barmode="group", yaxis=dict(title="nouvelles pénuries par mois", gridcolor="#38383a"),
                 legend=dict(orientation="h", y=1.1))
    libelle = LIB3.get(classe, classe)
    facts = [(NOMS[p], b / a) for p, a, b in lignes if a]
    if facts:
        txt = ", ".join(f"{n} ×{r:.1f}" for n, r in sorted(facts, key=lambda t: -t[1]))
        lecture = f"{libelle} : de l'hiver 2021-22 à l'hiver 2022-23, le rythme de nouvelles pénuries est multiplié par : {txt}."
    else:
        lecture = f"{libelle} : aucun pays observé pendant les deux hivers avec les filtres actuels."
    return fig, bar, lecture


# ================================================================== 4. Relations (deux variables, puis plusieurs)
OPTIONS_VARS = [{"label": v, "value": k} for k, v in VARS_SUBST.items()]
CAUSES = ["Production / qualité", "Distribution / capacité", "Demande en hausse", "Arrêt / raison commerciale",
          "Réglementaire / sécurité", "Autre", "Non renseignée"]
CRIT = "#ff6b6b"


def vue_relations():
    return html.Div([
        sous_onglets("onglets-rel", [
            ("corr", "Corrélations", [
                dcc.RadioItems([{"label": " Spearman (rangs)", "value": "spearman"},
                                {"label": " Pearson (après passage au log)", "value": "pearson"}],
                               "spearman", id="methode-corr", inline=True),
                html.Div([
                    html.Div([dcc.Graph(id="matrice-corr", config={"displayModeBar": False})], className="droite"),
                    html.Div([dcc.Graph(id="pairplot", config={"displayModeBar": False})], className="gauche"),
                ], className="colonnes"),
                html.P("Une substance par point, échelles logarithmiques (log10). Rouge : substances atypiques.", style=NOTE)]),
            ("xy", "Deux variables", [
                html.Div([
                    html.Div([html.Label("Horizontal"), dcc.Dropdown(OPTIONS_VARS, "boites_2024", id="var-x",
                                                                     clearable=False)], style={"flex": "1 1 240px"}),
                    html.Div([html.Label("Vertical"), dcc.Dropdown(OPTIONS_VARS, "nb_signalements", id="var-y",
                                                                   clearable=False)], style={"flex": "1 1 240px"}),
                    html.Div([html.Label("À variable égale de"), dcc.Dropdown(OPTIONS_VARS, "nb_presentations",
                                                                              id="var-z", clearable=False)],
                             style={"flex": "1 1 240px"}),
                    html.Div([html.Label("Affichage"), dcc.RadioItems(
                        [{"label": " points", "value": "points"}, {"label": " densité", "value": "densite"}],
                        "points", id="mode-xy", inline=True)], style={"flex": "1 1 160px"}),
                ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginBottom": "8px"}),
                html.Div(id="badges-xy", className="kpis"),
                html.P(id="lecture-xy", className="lecture"),
                dcc.Graph(id="nuage-xy", config={"displayModeBar": False}),
                html.P("Rouge : substances atypiques. Une corrélation n'est pas une cause.", style=NOTE)]),
            ("cause", "Durée × cause", [
                html.P(id="lecture-cause", className="lecture"),
                dcc.Graph(id="violons-cause", config={"displayModeBar": False}),
                html.P("Tchéquie, Italie, Norvège, Suède : seuls pays qui publient une cause.", style=NOTE)]),
            ("classes", "Classes × pays", [
                html.Div([
                    html.Div([html.Label("Couleur"), dcc.RadioItems(
                        [{"label": " part dans le pays", "value": "colonne"},
                         {"label": " part de la classe", "value": "ligne"}, {"label": " nombre", "value": "brut"}],
                        "colonne", id="norme-classes", inline=True)], style={"flex": "2 1 420px"}),
                    html.Div([html.Label("Ordre"), dcc.RadioItems(
                        [{"label": " profils proches", "value": "cluster"}, {"label": " fréquence", "value": "freq"}],
                        "cluster", id="ordre-classes", inline=True)], style={"flex": "1 1 280px"}),
                ], style={"display": "flex", "gap": "18px", "flexWrap": "wrap"}),
                html.P(id="lecture-classes", className="lecture"),
                dcc.Graph(id="classes-pays", config={"displayModeBar": False}),
                html.P("« Part dans le pays » : % des nouvelles pénuries du pays (toutes classes = 100 %), ce qui "
                       "neutralise les définitions nationales. Les 15 classes les plus touchées.",
                       style=NOTE)]),
            ("memes", "Mêmes médicaments", [
                html.Div([html.Label("Touchée dans au moins"),
                          dcc.Dropdown([{"label": f"{n} pays", "value": n} for n in range(2, 7)], 5, id="seuil",
                                       clearable=False)], style={"maxWidth": "200px"}),
                html.P(id="lecture-memes", className="lecture"),
                html.Div([
                    html.Div([dcc.Graph(id="repartition", config={"displayModeBar": False})], className="droite"),
                    html.Div([dcc.Graph(id="matrice", config={"displayModeBar": False})], className="gauche"),
                ], className="colonnes")]),
            ("atyp", "Atypiques", [
                html.P("Forêt d'isolement sur cinq variables à la fois : boîtes, présentations, signalements, pays, "
                       "durée. Une anomalie n'est pas une erreur.", className="lecture"),
                html.Div(id="table-atypiques")]),
        ]),
    ], className="bloc")


def transforme(col, v):
    return np.log10(v + 1) if col != "boites_2024" else np.log10(v.clip(lower=1))


def graduations(col, lv):
    """Graduations lisibles (valeurs réelles) pour un axe passé au log, avec ou sans décalage de 1."""
    decal = 0 if col == "boites_2024" else 1
    reels = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000,
             10_000_000, 30_000_000, 100_000_000, 300_000_000]
    reels = [r for r in reels if r + decal > 0 and np.log10(r + decal) <= lv.max() + 0.3]
    return [np.log10(r + decal) for r in reels], [fmt(r) for r in reels]


def residus_rangs(y, z):
    ry, rz = y.rank(), z.rank()
    b = np.polyfit(rz, ry, 1)
    return ry - np.polyval(b, rz)


@app.callback(Output("nuage-xy", "figure"), Output("badges-xy", "children"), Output("lecture-xy", "children"),
              Input("var-x", "value"), Input("var-y", "value"), Input("var-z", "value"), Input("mode-xy", "value"))
def fig_xy(vx, vy, vz, mode):
    t = SUBV.dropna(subset=list({vx, vy, vz})).copy()
    if vx == "boites_2024" or vy == "boites_2024" or vz == "boites_2024":
        t = t[t["boites_2024"] > 0]
    lx, ly = transforme(vx, t[vx]), transforme(vy, t[vy])
    fig = go.Figure()
    if mode == "densite":
        fig.add_histogram2dcontour(x=lx, y=ly, colorscale=SEQ, showscale=False, ncontours=14,
                                   contours=dict(coloring="fill"), hoverinfo="skip")
        fig.add_scatter(x=lx, y=ly, mode="markers", marker=dict(color="#a1a1a6", size=3, opacity=0.25), hoverinfo="skip")
    else:
        for at, c, op in [(False, COULEURS["FR"], 0.35), (True, CRIT, 0.95)]:
            u = t["atypique"] == at
            fig.add_scattergl(x=lx[u], y=ly[u], mode="markers", marker=dict(color=c, size=7 if at else 6, opacity=op),
                              text=t.loc[u, "libelle_atc5"].fillna(t.loc[u, "atc5"]),
                              customdata=np.stack([t.loc[u, vx], t.loc[u, vy]], axis=-1),
                              hovertemplate="<b>%{text}</b><br>" + VARS_SUBST[vx] + " : %{customdata[0]:,.0f}<br>"
                                            + VARS_SUBST[vy] + " : %{customdata[1]:,.0f}<extra></extra>",
                              showlegend=False)
    gx, gy = graduations(vx, lx), graduations(vy, ly)
    mise_en_page(fig, 460, xaxis=dict(title=VARS_SUBST[vx] + " (log)", gridcolor="#38383a", tickvals=gx[0], ticktext=gx[1]),
                 yaxis=dict(title=VARS_SUBST[vy] + " (log)", gridcolor="#38383a", tickvals=gy[0], ticktext=gy[1]))
    p_brut = pearsonr(t[vx], t[vy])[0]
    p_log = pearsonr(lx, ly)[0]
    s_ = spearmanr(t[vx], t[vy])[0]
    s_adj = np.corrcoef(residus_rangs(t[vx], t[vz]), residus_rangs(t[vy], t[vz]))[0, 1] if vz not in (vx, vy) else np.nan
    badges = [kpi(f"{p_brut:.2f}", "Pearson, valeurs brutes"), kpi(f"{p_log:.2f}", "Pearson, après passage au log"),
              kpi(f"{s_:.2f}", "Spearman (rangs)"),
              kpi("—" if np.isnan(s_adj) else f"{s_adj:.2f}", f"Spearman ajusté sur « {VARS_SUBST[vz].split(' (')[0].lower()} »")]
    lecture = (f"Sur {fmt(len(t))} substances, Spearman vaut {s_:.2f}, Pearson {p_brut:.2f} sur les valeurs brutes et "
               f"{p_log:.2f} après passage au log : les valeurs extrêmes faussent Pearson, pas Spearman. ")
    if not np.isnan(s_adj):
        if abs(s_adj) < abs(s_) / 2:
            lecture += (f"À « {VARS_SUBST[vz].split(' (')[0].lower()} » égal, la corrélation tombe à {s_adj:.2f} : le lien "
                        "apparent passe en grande partie par cette troisième variable.")
        else:
            lecture += f"À « {VARS_SUBST[vz].split(' (')[0].lower()} » égal, elle reste de {s_adj:.2f}."
    return fig, badges, lecture


@app.callback(Output("violons-cause", "figure"), Output("lecture-cause", "children"), Input("debut", "value"),
              Input("fin", "value"), Input("pays", "value"))
def fig_causes(debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    d = DUR[DUR["debut"].between(d0, d1) & DUR["pays"].isin([p for p in pays or [] if p in ("CZ", "IT", "NO", "SE")])]
    fig = go.Figure()
    meds = {}
    for c in CAUSES:
        u = d[d["cause"] == c]["duree_j"].clip(lower=1)
        if len(u) < 30:
            continue
        meds[c] = u.median()
        w = u.sample(min(len(u), 3000), random_state=0)
        fig.add_violin(x=[c] * len(w), y=np.log10(w), name=c, box_visible=True, meanline_visible=True, points=False,
                       line_color="#636366" if c == "Non renseignée" else "#5b9bf0", spanmode="hard",
                       hoverinfo="skip", showlegend=False)
    mise_en_page(fig, 400, yaxis=dict(title="durée d'une pénurie (échelle log)", gridcolor="#38383a",
                                      tickvals=[np.log10(x) for x in TICK_J], ticktext=TICK_T))
    if not meds:
        return fig, "Aucun des pays qui publient une cause n'est sélectionné."
    lo, hi = min(meds, key=meds.get), max(meds, key=meds.get)
    return fig, (f"Durée médiane selon la cause : de {meds[lo]:.0f} jours ({lo.lower()}) à {meds[hi]:.0f} jours "
                 f"({hi.lower()}).")


CORR_VARS = ["boites_2024", "nb_presentations", "nb_signalements", "nb_pays_touches", "nb_mois_penurie", "duree_mediane_j"]
COURTS = {"boites_2024": "boîtes vendues", "nb_presentations": "présentations", "nb_signalements": "signalements",
          "nb_pays_touches": "pays touchés", "nb_mois_penurie": "mois de pénurie", "duree_mediane_j": "durée médiane"}


@app.callback(Output("matrice-corr", "figure"), Output("pairplot", "figure"), Input("methode-corr", "value"))
def fig_corr(methode):
    t = SUBV[SUBV["boites_2024"] > 0].dropna(subset=CORR_VARS)
    logs = pd.DataFrame({c: transforme(c, t[c]) for c in CORR_VARS})
    corr = (t[CORR_VARS].corr(method="spearman") if methode == "spearman" else logs.corr()).values
    masque = np.triu(np.ones_like(corr, dtype=bool), k=1)
    z = np.where(masque, np.nan, corr)
    noms = [COURTS[c] for c in CORR_VARS]
    heat = go.Figure(go.Heatmap(z=z, x=noms, y=noms, zmin=-1, zmax=1, colorscale=DIV,
                                text=np.where(masque, "", np.round(corr, 2).astype(str)), texttemplate="%{text}",
                                colorbar=dict(thickness=10), hovertemplate="%{y} / %{x} : %{z:.2f}<extra></extra>"))
    heat.update_yaxes(autorange="reversed")
    mise_en_page(heat, 420, margin=dict(l=10, r=10, t=10, b=80))
    couleurs = np.where(t["atypique"], CRIT, COULEURS["FR"])
    splom = go.Figure(go.Splom(
        dimensions=[dict(label=COURTS[c], values=logs[c]) for c in ["boites_2024", "nb_presentations", "nb_signalements",
                                                                    "nb_mois_penurie"]],
        marker=dict(color=couleurs, size=3, opacity=0.4), text=t["libelle_atc5"].fillna(t["atc5"]),
        diagonal_visible=False, showupperhalf=False, hovertemplate="%{text}<extra></extra>"))
    mise_en_page(splom, 440, margin=dict(l=50, r=10, t=10, b=50), font=dict(color=ENCRE, size=11, family=POLICE))
    axes = dict(gridcolor=GRILLE_C, linecolor=GRILLE_C, zeroline=False)
    splom.update_layout(**{f"{k}axis{i if i > 1 else ''}": axes for k in "xy" for i in range(1, 5)})
    return heat, splom


@app.callback(Output("classes-pays", "figure"), Output("lecture-classes", "children"), Input("norme-classes", "value"),
              Input("ordre-classes", "value"), Input("debut", "value"), Input("fin", "value"), Input("pays", "value"))
def fig_classes(norme, ordre, debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    pays = [p for p in PAYS if p in (pays or [])]
    d = DEB[DEB["mois"].between(d0, d1) & DEB["pays"].isin(pays)].merge(OK_FLUX, on=["pays", "mois"])
    if d.empty:
        return go.Figure(), "Aucune donnée avec ces filtres."
    m = d.groupby(["atc3", "pays"]).size().unstack(fill_value=0).reindex(columns=pays, fill_value=0)
    m = m.loc[m.sum(axis=1).sort_values(ascending=False).index[:15]]
    if norme == "colonne":
        z, unite = 100 * m / m.sum(axis=0).replace(0, np.nan), "% des pénuries du pays"
    elif norme == "ligne":
        z, unite = 100 * m.div(m.sum(axis=1), axis=0), "% de la classe"
    else:
        z, unite = m.astype(float), "nouvelles pénuries"
    if ordre == "cluster" and len(z) > 2:
        z = z.iloc[leaves_list(linkage(z.fillna(0).values, "average"))]
    noms = [court((LIB3.get(c, c) or c).capitalize(), 32) for c in z.index]
    texte = z.round(0).astype("Int64").astype(str).replace("<NA>", "")
    fig = go.Figure(go.Heatmap(z=z.values, x=[NOMS[p] for p in z.columns], y=noms, colorscale=SEQ,
                               text=texte.values, texttemplate="%{text}", textfont=dict(size=12),
                               colorbar=dict(title=dict(text=unite, side="right"), thickness=10), xgap=3, ygap=3,
                               hovertemplate="%{y}<br>%{x} : %{z:.1f} " + unite + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=13))
    fig.update_xaxes(side="top", tickfont=dict(size=13))
    mise_en_page(fig, 34 * len(z) + 90, margin=dict(l=10, r=10, t=40, b=10))
    part = 100 * m / m.sum(axis=0).replace(0, np.nan)
    tete = {p: part[p].idxmax() for p in part.columns if part[p].notna().any()}
    communes = pd.Series(list(tete.values())).value_counts()
    c0 = communes.index[0]
    lecture = (f"Classe la plus touchée dans {communes.iloc[0]} pays sur {len(tete)} : "
               f"{(LIB3.get(c0, c0) or c0).lower()}.")
    return fig, lecture


def ecarts_robustes(t):
    logs = pd.DataFrame({c: transforme(c, t[c].fillna(t[c].median())) for c in
                         ["boites_2024", "nb_presentations", "nb_signalements", "nb_pays_touches", "duree_mediane_j"]})
    med = logs.median()
    mad = (logs - med).abs().median().replace(0, np.nan) * 1.4826
    return (logs - med) / mad


@app.callback(Output("table-atypiques", "children"), Input("onglet", "value"))
def tab_atypiques(_):
    base = SUBV[SUBV["boites_2024"] > 0].dropna(subset=["nb_signalements", "nb_presentations"])
    z = ecarts_robustes(base)
    t = base[base["atypique"]].sort_values("score_anomalie", ascending=False)
    lignes = []
    for i, r in t.iterrows():
        c = z.loc[i].abs().idxmax()
        sens = "très élevé" if z.loc[i, c] > 0 else "très faible"
        lignes.append(html.Tr([html.Td(NOM_SUBST.get(r["atc5"], r["atc5"]), style={"fontWeight": 600}),
                               html.Td(fmt(r["boites_2024"])), html.Td(fmt(r["nb_presentations"])),
                               html.Td(fmt(r["nb_signalements"])), html.Td(f"{r['nb_pays_touches']:.0f}"),
                               html.Td("—" if pd.isna(r["duree_mediane_j"]) else f"{r['duree_mediane_j']:.0f} j"),
                               html.Td(f"{COURTS[c]} {sens}")]))
    return html.Table([html.Thead(html.Tr([html.Th(x) for x in ["Substance", "Boîtes 2024", "Présentations",
                                                                "Signalements", "Pays", "Durée médiane",
                                                                "Ce qui ressort"]])),
                       html.Tbody(lignes)], className="tableau")


def tableau_substances(debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    d = DEB[DEB["mois"].between(d0, d1) & DEB["pays"].isin(pays or [])].merge(OK_FLUX, on=["pays", "mois"])
    t = d.groupby(["atc5", "pays"])["mois"].nunique().unstack(fill_value=0)
    t["nb_pays"] = (t > 0).sum(axis=1)
    t["total"] = t.drop(columns="nb_pays").sum(axis=1)
    return t


@app.callback(Output("repartition", "figure"), Output("matrice", "figure"), Output("lecture-memes", "children"),
              Input("debut", "value"), Input("fin", "value"), Input("pays", "value"), Input("seuil", "value"))
def fig_memes(debut, fin, pays, seuil):
    pays = [p for p in PAYS if p in (pays or [])]
    t = tableau_substances(debut, fin, pays)
    if t.empty or not pays:
        return go.Figure(), go.Figure(), "Aucun pays sélectionné."
    seuil = min(seuil, len(pays))
    comptes = t["nb_pays"].value_counts().reindex(range(1, len(pays) + 1), fill_value=0)
    rep = go.Figure(go.Bar(x=[f"{n} pays" if n > 1 else "1 pays" for n in comptes.index], y=comptes.values,
                           marker_color=["#5b9bf0" if n >= seuil else "#636366" for n in comptes.index],
                           hovertemplate="%{y} substances touchées dans %{x}<extra></extra>"))
    mise_en_page(rep, 250, yaxis=dict(title="substances", gridcolor="#38383a"), xaxis=dict(title="touchée dans…"))
    top = t[t["nb_pays"] >= seuil].sort_values(["nb_pays", "total"], ascending=False).head(25)
    noms = [f"{NOM_SUBST.get(a, a)} ({a})" for a in top.index]
    z = top[pays].replace(0, np.nan).values
    mat = go.Figure(go.Heatmap(z=z, x=[NOMS[p] for p in pays], y=noms, colorscale=SEQ, zmin=0,
                               colorbar=dict(title=dict(text="mois", side="right"), thickness=10),
                               hovertemplate="%{y}<br>%{x} : %{z} mois avec une nouvelle pénurie<extra></extra>",
                               xgap=2, ygap=2))
    mat.update_yaxes(autorange="reversed")
    mise_en_page(mat, 70 + 22 * max(len(top), 1), xaxis=dict(side="top"))
    n = int((t["nb_pays"] >= seuil).sum())
    lecture = (f"Sur la période, {fmt(n)} substances sur {fmt(len(t))} sont touchées dans au moins {seuil} des {len(pays)} pays "
               f"sélectionnés ({100 * n / len(t):.0f} %).")
    return rep, mat, lecture


# ================================================================== 5. Fiche substance
FREQ = DEB.groupby("atc5").size().sort_values(ascending=False)
CAND = [a for a in FREQ.index if a in NOM_SUBST][:500]
OPTIONS_SUBS = [{"label": f"{NOM_SUBST.get(a, a)} ({a})", "value": a} for a in CAND]


def vue_substance():
    return html.Div([
        html.Div(dcc.Dropdown(OPTIONS_SUBS, CAND[0], id="subst", clearable=False), style={"maxWidth": "520px"}),
        html.Div(id="kpis-subst", className="kpis", style={"marginTop": "12px"}),
        sous_onglets("onglets-subst", [
            ("quand", "Quand et où ?", [
                dcc.Graph(id="subst-frise", config={"displayModeBar": False}),
                html.P([html.Span("■ ", style={"color": "#5b9bf0"}), "nouvelle pénurie   ",
                        html.Span("■ ", style={"color": "#46464a"}), "aucune   ",
                        html.Span("■ ", style={"color": "#19191b"}), "non observé"], style=NOTE)]),
            ("position", "Parmi les autres", [
                html.Div(id="subst-position"),
                html.P("Rang 1 = la plus haute valeur. Score z calculé en log ; au-delà de ±3 : valeur extrême.",
                       style=NOTE)]),
            ("france", "Ventes et laboratoires", [
                html.Div([
                    html.Div([dcc.Graph(id="subst-conso", config={"displayModeBar": False})], className="gauche"),
                    html.Div([html.Div("Laboratoires qui l'ont signalée", className="titre-petit"),
                              html.Div(id="subst-labos")], className="droite"),
                ], className="colonnes")]),
        ]),
    ], className="bloc")


@app.callback(Output("kpis-subst", "children"), Output("subst-frise", "figure"), Output("subst-conso", "figure"),
              Output("subst-labos", "children"), Input("subst", "value"), Input("debut", "value"),
              Input("fin", "value"), Input("pays", "value"))
def fiche_substance(atc, debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    pays = [p for p in PAYS if p in (pays or [])]
    mois = pd.date_range(d0, d1, freq="MS")
    d = DEB[(DEB["atc5"] == atc) & DEB["pays"].isin(pays)]
    pres = set(zip(d["pays"], d["mois"]))
    z = [[(1 if (p, m) in pres else 0) if fiable_flux(p, m) else 2 for m in mois] for p in pays]
    txt = [[f"{NOMS[p]} {m:%m/%Y} : " + ("nouvelle pénurie" if v == 1 else "aucune nouvelle pénurie" if v == 0
                                          else "non observé") for m, v in zip(mois, row)] for p, row in zip(pays, z)]
    frise = go.Figure(go.Heatmap(z=z, x=mois, y=[NOMS[p] for p in pays], text=txt, hoverinfo="text", showscale=False,
                                 colorscale=[[0, "#46464a"], [0.33, "#46464a"], [0.34, "#5b9bf0"], [0.66, "#5b9bf0"],
                                             [0.67, "#19191b"], [1, "#19191b"]], zmin=0, zmax=2, xgap=1, ygap=3))
    frise.update_yaxes(autorange="reversed")
    mise_en_page(frise, 60 + 34 * max(len(pays), 1), margin=dict(l=10, r=10, t=4, b=30))
    conso = CONSO[CONSO["atc5"] == atc]
    cf = go.Figure(go.Bar(x=conso["annee"], y=conso["boites"], marker_color=COULEURS["FR"],
                          hovertemplate="%{x} : %{y:,.0f} boîtes<extra></extra>"))
    mise_en_page(cf, 260, yaxis=dict(title="boîtes remboursées", gridcolor="#38383a"), xaxis=dict(dtick=1))
    sg = SGF[(SGF["atc5"] == atc) & SGF["date_signalement"].between(d0, d1 + pd.offsets.MonthEnd(0))]
    labs = sg["laboratoire_norm"].fillna("inconnu").value_counts().head(6)
    liste = (html.Table([html.Tbody([html.Tr([html.Td(n.capitalize()), html.Td(f"{v} signalements")])
                                     for n, v in labs.items()])], className="tableau") if len(labs)
             else html.P("Aucun signalement sur la période.", style=NOTE))
    nb_pays = d[d["mois"].between(d0, d1)]["pays"].nunique()
    kp = [kpi(str(nb_pays), "pays avec une nouvelle pénurie"), kpi(str(len(sg)), "signalements en France"),
          kpi(str(sg["laboratoire_norm"].nunique()), "laboratoires concernés"),
          kpi(fmt(conso["boites"].iloc[-1]) if len(conso) else "—", "boîtes vendues (dernière année)")]
    return kp, frise, cf, liste


@app.callback(Output("subst-position", "children"), Input("subst", "value"))
def position_substance(atc):
    lignes = []
    for c in ["boites_2024", "nb_presentations", "nb_signalements", "nb_mois_penurie", "nb_pays_touches",
              "duree_mediane_j"]:
        t = SUBV[SUBV[c].notna()]
        if c == "boites_2024":
            t = t[t[c] > 0]
        if atc not in set(t["atc5"]):
            lignes.append(html.Tr([html.Td(VARS_SUBST[c]), html.Td("—"), html.Td("—"), html.Td("—"), html.Td("—")]))
            continue
        v = t.set_index("atc5")[c]
        lv = transforme(c, v)
        rang = int(v.rank(ascending=False, method="min")[atc])
        z = (lv[atc] - lv.mean()) / lv.std()
        lignes.append(html.Tr([html.Td(VARS_SUBST[c]), html.Td(nombre(v[atc]), style={"fontWeight": 600}),
                               html.Td(f"{rang} sur {fmt(len(v))}"), html.Td(f"plus haute que {100 * (v < v[atc]).mean():.0f} %"),
                               html.Td(f"{z:+.1f}", style={"color": CRIT if abs(z) > 3 else ENCRE, "fontWeight": 600})]))
    return html.Table([html.Thead(html.Tr([html.Th(x) for x in ["Variable", "Valeur", "Rang", "Position", "Score z"]])),
                       html.Tbody(lignes)], className="tableau")


# ================================================================== routage
@app.callback(Output("vue", "children"), Input("onglet", "value"))
def afficher(onglet):
    return {"apercu": vue_apercu, "distributions": vue_distributions, "evolution": vue_evolution,
            "relations": vue_relations, "substance": vue_substance}[onglet]()


if __name__ == "__main__":
    app.run(debug=False, port=8050)
