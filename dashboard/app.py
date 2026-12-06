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
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import pearsonr, skew, spearmanr

from analyse.profils_jeux import LIBELLES, jeu_substances
from textes_pages import COMMENT, COMPLEMENTS, ECARTEES, REGISTRES

DONNEES = Path(__file__).resolve().parent / "donnees"

NOMS = {"FR": "France", "IT": "Italie", "DE": "Allemagne", "NO": "Norvège", "SE": "Suède",
        "CZ": "Tchéquie", "SK": "Slovaquie"}
ISO3 = {"FR": "FRA", "IT": "ITA", "DE": "DEU", "NO": "NOR", "SE": "SWE", "CZ": "CZE", "SK": "SVK"}
POPULATION = {"FR": 68.4, "IT": 59.0, "DE": 83.5, "NO": 5.55, "SE": 10.55, "CZ": 10.9, "SK": 5.42}  # millions, 2024
# Un pays = une couleur, la même partout. Teintes sourdes (OKLCH L 0,60-0,70, C 0,10-0,13), validées avec le script
# du skill dataviz sur la carte #14161c : bande de luminosité, saturation minimale, daltonisme (ΔE ≥ 9,1), contraste.
COULEURS = {"FR": "#588cda", "IT": "#c97c54", "DE": "#33a795", "NO": "#9073ca", "SE": "#4caccb",
            "CZ": "#b5984d", "SK": "#b16389"}   # azur, cuivre, sarcelle, violet, glacier, laiton, rose sourd
SOURCES = {
    "FR": "Signalements des laboratoires à l'ANSM (2019-2025). Les dates de début et de fin viennent des pages des "
          "fiches de l'ANSM (statut daté) quand elles existent, sinon des photos archivées de la liste.",
    "IT": "Liste des médicaments manquants de l'AIFA : publications hebdomadaires de ses archives (2019-2025), "
          "complétées par des photos archivées.",
    "DE": "Pénuries du BfArM depuis 07/2024 (export complet). L'historique 2017-2024, partiel, n'est pas affiché.",
    "NO": "Registre des pénuries du DMP : fichiers annuels jusqu'en 06/2024, puis pages archivées du registre.",
    "SE": "Registre complet de l'agence Läkemedelsverket, 2019-2025.",
    "CZ": "Registre complet de l'agence SÚKL, 2019-2025.",
    "SK": "Registre complet de l'agence ŠÚKL, depuis 04/2019.",
}
# Thème sombre (skills apple-design et dataviz), mêmes valeurs que style.css. Contrastes sur la carte #14161c :
# encre #e6e8ec 14,9:1 (moins éblouissante que le blanc pur), gris #b4bbc8 6,0:1.
GRIS, ENCRE = "#d0d5de", "#e6e8ec"
CARTE, TERRE, NEUTRE = "#14161c", "#1f232b", "#2f343d"   # fond des cartes, terres de la carte, barres non choisies
GRADUATION = "#cfd4dd"                                    # étiquettes des axes
ACCENT = "#5a8ee6"
POLICE = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
GRILLE_C = "#242830"
SEQ = [[0, "#1d2638"], [0.5, "#2f5597"], [1, "#5b8bec"]]      # intensité : une seule teinte, du fond vers le bleu clair
DIV = [[0, "#d9776a"], [0.5, GRILLE_C], [1, "#5a8ee6"]]      # corrélations : rouge ↔ gris neutre ↔ bleu


def pastille(p):
    """Petit carré à la couleur du pays : l'identité est portée par la marque, jamais par la couleur du texte."""
    return html.Span(className="pastille", style={"background": COULEURS[p]})

NOTE = {"fontSize": "12px", "color": GRIS}

DEBUT, FIN = pd.Timestamp("2019-01-01"), pd.Timestamp("2025-12-01")
TOUS_MOIS = pd.date_range(DEBUT, FIN, freq="MS")

# Mois où la source de chaque pays est fiable (les autres restent vides, jamais comptés comme zéro).
# Lus dans couverture_mensuelle (dataset) via meta.json, bornés à la période affichée.
def _borner(intervalles):
    bornes = [(max(a, DEBUT.strftime("%Y-%m")), min(b, FIN.strftime("%Y-%m"))) for a, b in intervalles]
    return [(a, b) for a, b in bornes if a <= b]


FIABLE = {p: _borner(v) for p, v in json.loads((DONNEES / "meta.json").read_text(encoding="utf-8"))["fiable"].items()}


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
# La source écrit les classes sans accents : on les rétablit mot à mot (liste fermée, vérifiée à la main)
ACCENTS = {"a": "à", "acidite": "acidité", "aeriennes": "aériennes", "allergenes": "allergènes",
           "analgesiques": "analgésiques", "anesthesiques": "anesthésiques", "antianemiques": "antianémiques",
           "antibacteriens": "antibactériens", "antidiarrheiques": "antidiarrhéiques", "antiemetiques": "antiémétiques",
           "antiepileptiques": "antiépileptiques", "antihemmorragiques": "antihémorragiques",
           "antiinfectieux": "anti-infectieux", "antiinflammatoires": "anti-inflammatoires",
           "antimycobacteriens": "antimycobactériens", "antinauseeux": "antinauséeux",
           "antineoplasiques": "antinéoplasiques", "betabloquants": "bêtabloquants", "chimiotherapie": "chimiothérapie",
           "corticoides": "corticoïdes", "desinfectants": "désinfectants", "desordres": "désordres",
           "diabete": "diabète", "diuretiques": "diurétiques", "equilibre": "équilibre",
           "gastrointestinaux": "gastro-intestinaux", "genitale": "génitale", "gynecologique": "gynécologique",
           "gynecologiques": "gynécologiques", "hematologie": "hématologie", "hepatique": "hépatique",
           "immunserums": "immunsérums", "medicaments": "médicaments", "metabolisme": "métabolisme",
           "mineraux": "minéraux", "musculosquelettiques": "musculo-squelettiques", "pancreatiques": "pancréatiques",
           "peripheriques": "périphériques", "preparations": "préparations", "pyrethrines": "pyréthrines",
           "renine": "rénine", "supplements": "suppléments", "systeme": "système", "systemique": "systémique",
           "therapeutique": "thérapeutique", "thyroide": "thyroïde", "utilises": "utilisés"}


def accentue(texte):
    if not isinstance(texte, str):
        return texte
    mots = texte.split(" ")
    out = [ACCENTS.get(m.lower(), m) for m in mots]
    out = [o[0].upper() + o[1:] if i == 0 and m[:1].isupper() else o for i, (m, o) in enumerate(zip(mots, out))]
    return " ".join(out)


LIB3 = LIB3.map(accentue)
# Noms de substances les plus affichés (même méthode : liste fermée, vérifiée à la main)
ACCENTS.update({"bleomycine": "bléomycine", "cefuroxime": "céfuroxime", "diuretiques": "diurétiques",
                "donepezil": "donépézil", "duloxetine": "duloxétine", "electrolytes": "électrolytes",
                "eplerenone": "éplérénone", "esomeprazole": "ésoméprazole", "ezetimibe": "ézétimibe",
                "glimepiride": "glimépiride", "furosemide": "furosémide", "ibuprofene": "ibuprofène",
                "levetiracetam": "lévétiracétam", "levothyroxine": "lévothyroxine", "memantine": "mémantine",
                "mesalazine": "mésalazine", "methylphenidate": "méthylphénidate", "omeprazole": "oméprazole",
                "paracetamol": "paracétamol", "perindopril": "périndopril", "pregabaline": "prégabaline",
                "quetiapine": "quétiapine", "risperidone": "rispéridone", "theophylline": "théophylline",
                "valproique": "valproïque", "varenicline": "varénicline", "fluoxetine": "fluoxétine",
                "bacterie": "bactérie", "attenuee": "atténuée", "verteporfin": "vertéporfine"})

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
CONSO_M = pd.read_parquet(DONNEES / "conso_mensuelle.parquet")
DECL = pd.read_parquet(DONNEES / "declarations.parquet")
STRUCTURE = json.load(open(DONNEES / "structure.json", encoding="utf-8"))
NOM_SUBST = {k: accentue(v) for k, v in LIB["libelle_atc5"].to_dict().items() if isinstance(v, str)}

# Variables mesurées par substance (une ligne = une substance), pour les distributions et les relations
# Année des ventes affichées dans la fiche substance, la même que la variable « boites_2024 »
ANNEE_VENTES = 2024
VARS_SUBST = {
    "boites_2024": "Boîtes remboursées en 2024 (France)",
    "nb_presentations": "Présentations commercialisées (dosages, boîtes)",
    "nb_signalements": "Signalements ANSM 2019-2025",
    "nb_mois_penurie": "Mois avec une nouvelle pénurie (tous pays)",
    "nb_pays_touches": "Pays touchés (sur 7)",
    "duree_mediane_j": "Durée médiane d'une pénurie (jours)",
}

OPTIONS_MOIS = [{"label": m.strftime("%m/%Y"), "value": m.strftime("%Y-%m")} for m in TOUS_MOIS]
VUES = [("accueil", "Accueil"), ("apercu", "Vue d'ensemble"), ("distributions", "Distributions"), ("evolution", "Évolution"),
        ("relations", "Relations"), ("gravite", "Gravité (France)"),
        ("substance", "Substance"), ("constats", "Conclusions"), ("sources", "Sources")]

# Vocabulaire expliqué en mots simples (lexique de la barre latérale et bulles des termes)
LEXIQUE = [
    ("Pénurie (épisode)", "Un médicament indisponible dans un pays, de la date de début à la date de fin."),
    ("Substance (code ATC)", "Le principe actif, par exemple l'amoxicilline. Le code ATC est son identifiant "
                             "international (J01CA04) ; les 3 premiers caractères donnent sa classe (J01 : antibiotiques)."),
    ("Médiane", "La valeur du milieu : la moitié des cas est en dessous, l'autre moitié au-dessus. Moins sensible "
                "que la moyenne aux cas extrêmes."),
    ("Indice 2021 = 100", "Chaque valeur est divisée par le niveau de 2021 du même pays. 150 = 50 % de plus qu'en 2021. "
                          "Cela compare des pays dont les sources n'ont pas la même taille."),
    ("Échelle log", "Chaque graduation multiplie par 10 (ou par un même facteur) au lieu d'ajouter. Utile quand les "
                    "valeurs vont de quelques jours à plusieurs années."),
    ("Marge d'incertitude", "Intervalle de confiance à 95 % : la plage où se trouve très probablement la vraie valeur. "
                            "Si elle ne touche pas zéro, l'effet n'est pas dû au hasard."),
    ("Corrélation", "Mesure entre −1 et 1 de la tendance de deux variables à monter ensemble. Pearson suit une ligne "
                    "droite ; Spearman compare seulement les rangs, il résiste aux valeurs extrêmes."),
    ("×2 entre deux pays", "Les deux pays manquent de la même substance la même année deux fois plus souvent que si "
                           "leurs pénuries étaient indépendantes. ×1 = aucun lien."),
    ("Valeur atypique", "Une valeur très éloignée des autres. Elle peut être exacte : on la signale sans la supprimer."),
]

def barre_filtres():
    """Barre fine en haut du contenu : période, pays, pays mis en avant. Toujours visible, sans encadré."""
    return html.Header([
        html.Div([html.Span("Période", className="etiq-filtre"),
                  dcc.Dropdown(OPTIONS_MOIS, "2019-01", id="debut", clearable=False, className="menu-mois"),
                  html.Span("→", className="fleche-filtre"),
                  dcc.Dropdown(OPTIONS_MOIS, "2025-12", id="fin", clearable=False, className="menu-mois")],
                 className="groupe-filtre"),
        html.Div(dcc.Checklist([{"label": html.Span([pastille(p), NOMS[p]], className="puce-pays"), "value": p}
                                for p in PAYS], PAYS, id="pays", className="puces-pays", inline=True),
                 className="groupe-filtre groupe-pays", title="Cliquez un pays pour l'afficher ou le masquer"),
        html.Div([html.Span("En avant", className="etiq-filtre"),
                  dcc.Dropdown([{"label": "Aucun", "value": "aucun"}] + [{"label": NOMS[p], "value": p} for p in PAYS],
                               "aucun", id="focus", clearable=False, className="menu-focus")],
                 className="groupe-filtre", title="Met un pays en avant dans tous les graphiques (aussi par un clic "
                                                   "sur la carte ou le tableau par année)"),
        html.Button("↺", id="reinit", className="bouton-reinit", title="Réinitialiser les filtres",
                    **{"aria-label": "Réinitialiser les filtres"}),
        html.Span("Toutes les données, 7 pays, 2019-2025 : les filtres ne s'appliquent pas ici", className="note-fixe"),
    ], id="barre-filtres", className="barre-filtres")


app = Dash(__name__, title="Pénuries de médicaments — DALAS", suppress_callback_exceptions=True)
# Disposition : barre latérale noire (marque, vues avec icône, lexique en bas), barre de filtres fine en haut du contenu
app.layout = html.Div([
    html.Aside([
        html.Div([
                  html.Div([html.Div("Pénuries", className="nom-marque"),
                            html.Div("Médicaments · Europe", className="sous-marque")])], className="marque"),
        html.Nav(dcc.Tabs([dcc.Tab(label=t, value=k, className="onglet", selected_className="onglet--actif")
                           for k, t in VUES],
                          value="accueil", id="onglet", vertical=True, className="onglets", parent_className="onglets-parent"),
                 **{"aria-label": "Vues"}),
        html.Details([
            html.Summary([html.Span(className="symbole symbole-lexique", **{"aria-hidden": "true"}), "Lexique"],
                         className="lien-lateral"),
            html.Dl([x for m, d in LEXIQUE for x in (html.Dt(m), html.Dd(d))], className="panneau-lexique"),
        ], className="lexique-lateral"),
        html.Footer("Projet DALAS · O. Taskin, R. Belkacemi", className="pied-lateral"),
    ], className="laterale"),
    html.Main([barre_filtres(), html.Div(id="vue", className="contenu")], className="principal"),
    dcc.Store(id="pays-actif", data=None),
], className="app")


# ------------------------------------------------------------------ outils
def bornes(debut, fin):
    return pd.Timestamp(debut + "-01"), pd.Timestamp(fin + "-01")


def dans(df, debut, fin, pays, col="mois"):
    d0, d1 = bornes(debut, fin)
    return df[df[col].between(d0, d1 + pd.offsets.MonthEnd(0)) & df["pays"].isin(pays or [])]


def mise_en_page(fig, hauteur, **kw):
    """Style commun (skill dataviz) : grille et axes en filet gris, barres fines à bout arrondi, texte en encre."""
    options = dict(margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   separators=", ",   # virgule décimale, espace des milliers (à la française)
                   font=dict(color=ENCRE, size=12, family=POLICE), barcornerradius=4, bargap=0.35,
                   hoverlabel=dict(bgcolor="#1b1e25", bordercolor="#1b1e25", font=dict(color=ENCRE, family=POLICE)),
                   legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12)))
    options.update(kw)
    fig.update_layout(height=hauteur, **options)
    fig.update_traces(marker_line_width=0, selector=dict(type="bar"))       # pas de contour blanc autour des barres
    fig.update_traces(marker_line_width=0, selector=dict(type="histogram"))
    if not any(tr.type == "choropleth" for tr in fig.data):   # ces graphiques n'ont pas d'axes cartésiens
        # Axes en retrait : graduations et titres gris, plus petits que les données
        axes = dict(gridcolor=GRILLE_C, linecolor=GRILLE_C, zeroline=False, tickfont_color=GRADUATION,
                    title_font=dict(size=12, color=GRIS))
        fig.update_xaxes(**axes)
        fig.update_yaxes(**axes)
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


def info(texte):
    """Pastille « i » : au survol, comment lire la carte (texte court, mots simples)."""
    return html.Span(["i", html.Span(texte, className="bulle")], className="info", tabIndex="0")


def terme(mot, definition):
    """Mot technique souligné en pointillés : sa définition s'affiche au survol."""
    return html.Span([mot, html.Span(definition, className="bulle")], className="terme", tabIndex="0")


def puce(filtres, cle):
    """Étiquette de la carte : quels filtres elle suit (mise à jour par rappel), ou « non filtrée »."""
    if filtres == "fixe":
        return html.Span("non filtrée", className="puce puce-fixe", title="Cette carte ne dépend pas des filtres")
    return html.Span(id={"type": "puce", "k": cle, "f": filtres}, className="puce",
                     title="Cette carte suit les filtres de la barre latérale")


def action(texte):
    """Étiquette visible « Cliquez … » : signale qu'un graphique réagit au clic."""
    return html.Span([html.Span(className="icone-clic"), texte], className="puce puce-action")


def case(titre, contenu, large=False, droite=None, classe="", aide=None, filtres=None, clic=None):
    """Une carte de la grille : titre, aide au survol, filtres suivis (et éventuellement un contrôle à droite)."""
    gauche = [html.H4(titre, className="titre-case")] + ([info(aide)] if aide else []) \
        + ([puce(filtres, f"{classe}|{titre}")] if filtres else []) + ([action(clic)] if clic else [])
    entete = html.Div([html.Div(gauche, className="titre-groupe")] + ([droite] if droite is not None else []),
                      className="entete-case")
    return html.Section([entete, html.Div(contenu, className="corps-case")],
                        className="case" + (" large" if large else "") + (f" {classe}" if classe else ""))


def kpi(valeur, libelle):
    """Tuile : libellé en petit au-dessus, valeur en grand."""
    return html.Div([html.Div(libelle, className="l"), html.Div(valeur, className="v")], className="kpi")


def court(texte, n=38):
    """Raccourcit sans couper un mot en deux."""
    if len(texte) <= n:
        return texte
    coupe = texte[: n - 1].rsplit(" ", 1)[0].rstrip(" ,;:-(")
    return (coupe if len(coupe) >= n // 2 else texte[: n - 1]) + "…"


def fmt(n):
    return f"{n:,.0f}".replace(",", " ")


def dec(x, chiffres=1, signe=False):
    """Nombre décimal à la française : virgule, vrai signe moins (« 14,6 », « −0,03 », « +1,2 »)."""
    return f"{x:{'+' if signe else ''}.{chiffres}f}".replace(".", ",").replace("-", "−")


UNITES_ABREGE = ((1e9, 1e9, "Md"), (1e6, 1e6, "M"), (1e4, 1e3, "k"))   # (à partir de, diviseur, unité)


def abrege(n):
    """Grand nombre raccourci à la française (437 M, 4,4 M, 1,2 Md, 45 k) ; écrit en entier sous 10 000."""
    for seuil, diviseur, unite in UNITES_ABREGE:
        if abs(n) >= seuil:
            v = n / diviseur
            return f"{dec(v, 1 if abs(v) < 10 else 0)} {unite}"
    return fmt(n)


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
    couleurs = {"nombres": "#5a8ee6", "catégories / texte": "#b5984d", "dates": "#33a795", "oui / non": "#b16389"}
    fig = go.Figure()
    for k, c in couleurs.items():
        fig.add_bar(y=[t["nom"] for t in STRUCTURE][::-1], x=[t["types"][k] for t in STRUCTURE][::-1], name=k,
                    orientation="h", marker_color=c, hovertemplate="%{y} : %{x} colonnes " + k + "<extra></extra>")
    return mise_en_page(fig, 330, barmode="stack", xaxis=dict(title="nombre de colonnes par type", gridcolor=GRILLE_C),
                        legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=10, b=10))


PROFILS = json.load(open(DONNEES / "profil.json", encoding="utf-8"))
OPTIONS_TABLES = [{"label": t["nom"], "value": t["table"]} for t in PROFILS]


EPI = pd.read_parquet(DONNEES / "episodes.parquet")
# Ce que publie chaque source : la carte dit d'où viennent les données et pourquoi on ne compare pas les niveaux.
FICHE_SOURCE = {
    "FR": dict(agence="ANSM", type="Signalements des laboratoires",
               publie="Déclarations de rupture et de risque des laboratoires (comptées ici), et fiches publiques de "
                      "l'ANSM, avec début et fin réels (onglet Gravité).",
               cause=False),
    "IT": dict(agence="AIFA", type="Liste officielle, archives hebdomadaires",
               publie="Liste des médicaments manquants, publiée environ chaque semaine et archivée par l'AIFA.",
               cause=True),
    "DE": dict(agence="BfArM", type="Liste officielle, photos archivées",
               publie="Pénuries déclarées, connues seulement depuis 07/2024 : non comparée avant.", cause=False),
    "NO": dict(agence="DMP", type="Registre complet",
               publie="Registre des pénuries : fichiers annuels jusqu'en 06/2024, puis pages archivées.", cause=True),
    "SE": dict(agence="Läkemedelsverket", type="Registre complet",
               publie="Interruptions de vente, en cours et terminées, avec début et fin réels.", cause=True),
    "CZ": dict(agence="SÚKL", type="Registre complet",
               publie="Déclarations d'interruption et de reprise de vente.", cause=True),
    "SK": dict(agence="ŠÚKL", type="Registre complet",
               publie="Déclarations d'interruption et de reprise de vente, depuis 04/2019.", cause=False),
}
NB_EPI = EPI.groupby("pays").size()
NB_ARRETS = int((EPI["type_episode"] == "arret_definitif").sum())
# Substances avec au moins une nouvelle pénurie sur un mois observé : le même univers que les onglets Distributions
# et Substance, pour qu'un même objet ait un seul chiffre dans tout le dashboard.
SUBST_PENURIE = set(DEB.merge(OK_FLUX, on=["pays", "mois"])["atc5"])
N_SUBST_PENURIE = len(SUBST_PENURIE)
# Lignes de la table brute écartées des graphiques (doublons repérés au nettoyage, historique allemand partiel)
NB_ECARTES = next(t["lignes"] for t in PROFILS if t["table"] == "shortage_events") - len(EPI)
NB_SIGNALEMENTS = len(SGF)
CENTRES = {"FR": (2.4, 46.6), "IT": (12.6, 42.9), "DE": (10.3, 51.1), "NO": (9.2, 61.3), "SE": (15.8, 62.8),
           "CZ": (15.3, 49.85), "SK": (19.5, 48.75)}
# Colonnes de la table principale à expliquer quand elles sont vides (le reste du profil est dans le menu)
# Raison des vrais manques (les vides structurels sont expliqués dans profil.json, voir profil_tables.py)
SENS_MANQUANT = {"raison": "texte libre, parfois non rempli", "duree_j": "date de début inconnue",
                 "substance": "nom non publié (l'ATC suffit)",
                 "atc5": "médicament non rattaché à une substance", "atc4": "médicament non rattaché à une substance",
                 "debut": "date de début absente de la source"}


def transparence(hexa, a):
    r, g, b = (int(hexa[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{a})"


def mois_observes(p):
    return sum(fiable(p, m) for m in TOUS_MOIS)


def periode_texte(p):
    return " et ".join(f"{a[5:]}/{a[:4]} – {b[5:]}/{b[:4]}" for a, b in FIABLE[p])


_CONSTATS = []


def constats():
    """Quatre résultats clés, un par partie de la question du projet (augmentent-elles, lesquelles, combien de temps,
    qu'est-ce qui les annonce), calculés sur toutes les données (une fois), chacun relié à l'onglet qui le montre."""
    if _CONSTATS:
        return _CONSTATS
    an = indices_annuels(PAYS)
    der = an[an["annee"] == an["annee"].max()]
    hausse = der["i"].median() - 100
    d = durees_censurees("2019-01", "2025-12", PAYS)
    ut, s_ = kaplan_meier(d["duree_j"].clip(lower=1), d["e"])
    med, plus3 = mediane_km(ut, s_), 100 * survie_a(ut, s_, 90)
    d_, _, _ = totaux_pays(*PERIODE_CARTE, PAYS)
    part = d_["atc5"].str[0].value_counts(normalize=True).loc[lambda s: s.index.isin(GROUPES_ATC)] * 100
    tete = part.index[:3]
    courts = {"N": "nerveux", "C": "cardio", "J": "anti-infectieux", "A": "digestif", "L": "cancer", "R": "respiratoire"}
    noms_tete = " · ".join(courts.get(g, GROUPES_ATC[g].lower()) for g in tete)
    _CONSTATS.extend([
        (f"+{hausse:.0f} %", f"de nouvelles pénuries en {int(der['annee'].iloc[0])} vs 2021", "evolution",
         "En hausse ?"),
        (f"{part[tete].sum():.0f} %", noms_tete, "substance", "Lesquelles ?"),
        (f"{med:.0f} jours", f"durée médiane · {plus3:.0f} % dépassent 3 mois", "distributions", "Combien de temps ?"),
        (f"{chiffres_constats()['sans_alerte']:.0f} %", "des ruptures sans alerte préalable (France)",
         "constats", "Prévisibles ?"),
    ])
    return _CONSTATS


def bloc_constats():
    return html.Div([html.Button([html.Div([html.Span(v, className="constat-v"),
                                            html.Span(f"{o} →", className="constat-lien")], className="constat-haut"),
                                  html.Div(t, className="constat-t")],
                                 id={"type": "aller", "v": k, "i": f"r{n}"}, className="constat",
                                 title=f"Ouvrir l'onglet {dict(VUES)[k]}")
                     for n, (v, t, k, o) in enumerate(constats())], className="constats")


# Chaque variable en clair : (libellé, définition). Affichée par un petit « i » dans « Une ligne = un épisode » et « Données manquantes ».
VARIABLES = {
    "pays": ("Pays", "Pays dont l'agence du médicament a publié la pénurie."),
    "atc5": ("Substance", "Principe actif, repéré par son code ATC international (J01CA04 = amoxicilline)."),
    "atc4": ("Sous-classe", "Sous-classe thérapeutique de la substance (début du code ATC)."),
    "substance": ("Nom publié", "Nom du médicament tel que l'agence le publie, avant rattachement au code ATC."),
    "debut": ("Début", "Premier jour où le médicament est signalé indisponible."),
    "fin": ("Fin", "Jour du retour à la disponibilité. Vide tant que la pénurie est en cours."),
    "duree_j": ("Durée", "Nombre de jours entre le début et la fin. Connue seulement pour les pénuries terminées."),
    "cause": ("Cause", "Raison déclarée de la pénurie. Seuls 4 pays la publient."),
    "raison": ("Raison", "Raison indiquée par l'agence, en texte libre."),
    "gravite": ("Gravité", "Rupture (plus aucune boîte) ou tension (approvisionnement réduit). Publiée par la France seulement."),
    "criticite": ("Criticité", "Niveau d'importance du médicament, publié par l'Allemagne seulement."),
    "fin_connue_le": ("Date de fin connue", "Date à laquelle l'agence a enregistré la fin de la pénurie."),
    "age_j": ("Ancienneté", "Jours écoulés depuis le début, pour les pénuries encore en cours."),
    "cip13": ("Code boîte", "Code CIP à 13 chiffres de la boîte de médicament concernée."),
    "dci": ("Substance (DCI)", "Dénomination commune internationale : le nom officiel du principe actif."),
    "cis": ("Code médicament", "Code CIS : identifiant français d'un médicament (toutes ses boîtes)."),
    "methode_rapprochement": ("Méthode de rattachement", "Façon dont la déclaration a été reliée à une substance."),
    "taux_remboursement": ("Taux de remboursement", "Part du prix remboursée par l'Assurance maladie."),
    "prix_hors_honoraires": ("Prix hors honoraires", "Prix public de la boîte, sans les honoraires du pharmacien."),
    "prix_avec_honoraires": ("Prix avec honoraires", "Prix public de la boîte, honoraires du pharmacien compris."),
    "honoraires": ("Honoraires", "Honoraires du pharmacien ajoutés au prix de la boîte."),
    "indications_remboursement": ("Conditions de remboursement", "Cas où le remboursement est accordé (sous conditions)."),
}


def variable(col, info_seul=False):
    """Libellé en clair d'une colonne, suivi d'un petit « i » qui la définit (le nom technique en dernier recours)."""
    libelle, definition = VARIABLES.get(col, (col, "Colonne du fichier source."))
    return [libelle, " ", info(definition)]



def vue_apercu():
    """Vue d'ensemble : ce qu'on mesure | d'où viennent les données et ce qui se passe | quels médicaments, ce qui manque.
    Tout tient dans un écran ; les graphiques remplissent leur carte (hauteur en CSS)."""
    ex = EPI[(EPI["pays"] == "NO") & (EPI["atc5"] == "J01CA04") & (EPI["debut"] == "2022-10-12")
             & (EPI["cause"] == "Demande en hausse")]
    ex = ex.iloc[0] if len(ex) else EPI.dropna(subset=["fin", "atc5"]).iloc[0]
    valeurs = {"pays": NOMS[ex["pays"]],
               "atc5": NOM_SUBST.get(ex["atc5"], ex["atc5"]).capitalize(),
               "debut": f"{ex['debut']:%d/%m/%Y}",
               "fin": f"{ex['fin']:%d/%m/%Y}" if pd.notna(ex["fin"]) else "en cours",
               "duree_j": f"{ex['duree_j']:.0f} jours" if pd.notna(ex["duree_j"]) else "—",
               "cause": ex["cause"]}
    # Libellé en clair + « i » qui définit la variable ; le nom technique de la colonne s'affiche au survol
    exemple = html.Div([html.Div([html.Span(variable(col), className="champ"), html.Span(v, className="valeur")],
                                 className="cellule", title=f"colonne « {col} »")
                        for col, v in valeurs.items()], className="ligne-exemple")
    menu_table = html.Div(dcc.Dropdown(OPTIONS_TABLES, "shortage_events", id="table-profil", clearable=False),
                          className="selecteur")
    return html.Div([
        case("Le jeu de données", [html.Div(stats_ligne([
            (fmt(len(EPI)), "épisodes"), ("7", "pays (Allemagne : 2024-25)"),
            (fmt(N_SUBST_PENURIE), "substances"),
            ("2019–25", "période")]),
            className="stats grands-chiffres")],
             classe="c-chiffres", filtres="fixe",
             aide=f"Épisode = un médicament manquant dans un pays. Dont {fmt(NB_ARRETS)} arrêts définitifs. Une substance compte une seule fois, même avec plusieurs dosages."),
        case("Une ligne = un épisode de pénurie", [exemple], classe="c-exemple",
             aide="Un épisode : un médicament manquant dans un pays, du début à la fin. Le « i » de chaque colonne l'explique."),
        case("À retenir", [bloc_constats()], classe="c-retenir",
             droite=html.Span("Quatre questions, quatre réponses · 2019-2025", className="question-projet"),
             aide="Les 4 résultats principaux. Cliquez-en un pour ouvrir l'onglet qui le montre."),
        case("Sept pays, sept sources", [
            html.Div([html.Div(graphe("carte"), className="carte-zone"),
                      html.Div(id="fiche-source", className="fiche-source")], className="carte-et-fiche"),
            ], classe="c-sources", clic="Cliquez un pays", aide="Cliquez un pays : sa source s'affiche et il est mis en avant partout. On compare les évolutions, pas les niveaux."),
        case("Données manquantes", [
            html.P(id="lecture-manque", className="lecture"),
            html.Div(id="profil-colonnes", className="defilant")], droite=menu_table, classe="c-manque", filtres="fixe", aide="Part de cases vides, calculée là où la colonne existe. La plupart des vides dépendent du pays qui publie (manque lié à une variable observée, MAR) : on ne les remplace pas, on compare là où la colonne existe. Le « i » explique chaque colonne ; à droite, pourquoi elle est vide."),
        case("Nouvelles pénuries par année", [
            html.Div([html.P(id="lecture-annees", className="lecture"),
                      html.Div([html.Span([html.Span(className="carre pic"), "pire année"]),
                                html.Span([html.Span(className="carre vide"), "non observé"])],
                               className="legende-annees")], className="ligne-lecture"),
            html.Div(id="tableau-annees", className="tableau-annees"),
            ], classe="c-rythmes", filtres="p", clic="Cliquez un pays", aide="Une case = les substances entrées en pénurie dans l'année. Plus elle est claire, plus l'année compte par rapport aux autres années du même pays. Cliquez une ligne pour mettre le pays en avant."),
        case("Médicaments touchés", [
            html.P(id="lecture-medicaments", className="lecture"),
            html.Div([
                html.Div([html.Div(f"Top {NB_BARRES} des grands groupes", className="titre-petit"),
                          graphe("barres-groupes")],
                         className="demi"),
                html.Div([html.Div(id="titre-top", className="titre-petit"), graphe("barres-top")], className="demi"),
            ], className="deux-graphes"),
            dcc.Store(id="groupe-choisi", data=None), dcc.Store(id="apercu-charge", data=1)], classe="c-medic", filtres="p", clic="Cliquez un groupe", aide="À gauche, les grands groupes de médicaments ; à droite, les substances les plus touchées. Cliquez un groupe."),
    ], className="ecran apercu")


@app.callback(Output("profil-colonnes", "children"), Output("lecture-manque", "children"), Input("table-profil", "value"))
def profil_table(table):
    """Vrais manques par colonne : part de vides sur les seules lignes où le champ existe (un champ que le pays ne
    publie pas, ou sans objet pour la ligne, n'est pas un manque). La raison des vides structurels est en gris."""
    t = next(x for x in PROFILS if x["table"] == table)
    reel = lambda c: c.get("manquant_reel", c["manquant"])
    tri = sorted(t["profil"], key=lambda c: (-reel(c), -c["manquant"]))
    cols = [c for c in tri if c["manquant"] > 0]
    completes = [c["colonne"] for c in tri if c["manquant"] == 0]
    haut = max([reel(c) for c in cols] + [1])
    sens = lambda c: c.get("structurel") or (SENS_MANQUANT.get(c["colonne"], "") if table == "shortage_events"
                                             else c["resume"])
    lignes = [html.Tr([
        html.Td(variable(c["colonne"]), className="nom-colonne"),
        html.Td(html.Div(html.Div(style={"width": f"{min(100, 100 * reel(c) / haut):.0f}%"},
                                  className="barre-pleine" if reel(c) > 0 else ""), className="barre")),
        html.Td(f"{dec(reel(c))} %", className="nombre"),
        html.Td(sens(c), className="secondaire")]) for c in cols]
    if completes:
        lignes.append(html.Tr([html.Td(f"{len(completes)} autres colonnes", className="nom-colonne"),
                               html.Td(), html.Td("0\u00a0%", className="nombre"),
                               html.Td("complètes", className="secondaire")], title=", ".join(completes)))
    tableau = html.Table(html.Tbody(lignes), className="tableau profil")
    ec = t.get("ecartes") or {}
    vides = f"{dec(t['part_manquants'])} % de cases vides"
    # Du brut aux épisodes affichés : le détail au survol, pour garder une seule ligne
    tete = (html.Span([html.B(fmt(len(EPI))), f" épisodes sur {fmt(t['lignes'])} lignes"], className="souligne-aide",
                      title=f"{fmt(ec['doublons'])} doublons et {fmt(ec['historique_partiel'])} lignes d'historique "
                            f"allemand partiel écartés · {vides}")
            if ec else html.Span([html.B(fmt(t["lignes"])), " lignes"], title=vides))
    return tableau, [tete, " · ", html.B(f"{dec(t.get('part_manquants_reels', t['part_manquants']))} %"),
                     " de vrais manques"]


PERIODE_CARTE = ("2020-01", "2025-12")
NB_BARRES = 8   # barres par graphique de la carte « Médicaments touchés »
# Les 14 groupes anatomiques de la classification ATC (première lettre du code)
GROUPES_ATC = {"A": "Digestif, diabète", "B": "Sang", "C": "Cardiovasculaire", "D": "Dermatologie",
               "G": "Génito-urinaire", "H": "Hormones",
               "J": "Anti-infectieux", "L": "Cancer, immunité", "M": "Muscles et squelette",
               "N": "Système nerveux", "P": "Antiparasitaires", "R": "Respiratoire", "S": "Organes des sens",
               "V": "Divers"}
def totaux_pays(debut, fin, pays):
    """Nouvelles pénuries déclarées (substance × mois), sur les mois observés de façon fiable."""
    d0, d1 = bornes(debut, fin)
    d = DEB[DEB["mois"].between(d0, d1) & DEB["pays"].isin(pays or [])].merge(OK_FLUX, on=["pays", "mois"])
    mois_obs = FLUX[FLUX["mois"].between(d0, d1) & FLUX["ok"] & FLUX["pays"].isin(pays or [])].groupby("pays").size()
    return d, d.groupby("pays").size(), mois_obs


@app.callback(Output("carte", "figure"), Input("pays-actif", "data"), Input("apercu-charge", "data"))
def fig_carte(actif, _=None):
    """Carte des sources : chaque pays dans sa couleur, sa période observée écrite dessus."""
    fig = go.Figure()
    for p in PAYS:
        f = FICHE_SOURCE[p]
        fig.add_choropleth(locations=[ISO3[p]], z=[1], customdata=[p], showscale=False,
                           colorscale=[[0, COULEURS[p]], [1, COULEURS[p]]],
                           marker_line_color=ENCRE if p == actif else CARTE,
                           marker_line_width=3 if p == actif else 1,
                           text=[f"<b>{NOMS[p]}</b> · {f['agence']}<br>{f['type']}<br>observé : {periode_texte(p)}"],
                           hoverinfo="text")
    fig.add_scattergeo(lon=[CENTRES[p][0] for p in PAYS], lat=[CENTRES[p][1] for p in PAYS], mode="text",
                       text=PAYS, customdata=PAYS, hoverinfo="skip", showlegend=False,
                       textfont=dict(color="#ffffff", size=12, family=POLICE))
    fig.update_geos(scope="europe", projection_type="natural earth", showcountries=True, countrycolor=CARTE,
                    showland=True, landcolor=TERRE, showframe=False, showcoastlines=False,
                    lataxis_range=[37, 70], lonaxis_range=[-6, 30], bgcolor="rgba(0,0,0,0)",
                    showocean=False, showlakes=False)
    return mise_en_page(fig, None, margin=dict(l=0, r=0, t=0, b=0))


@app.callback(Output("fiche-source", "children"), Input("pays-actif", "data"), Input("apercu-charge", "data"))
def fiche_source(p, _=None):
    p = p if p in NOMS else "FR"
    f = FICHE_SOURCE[p]
    obs = mois_observes(p)
    episodes = (f"{fmt(NB_SIGNALEMENTS)} signalements" if p == "FR"
                else f"{fmt(NB_EPI.get(p, 0))} épisodes")
    return [html.Div([pastille(p), " ", html.B(NOMS[p]), html.Span(f" · {f['agence']}", className="secondaire")],
                     className="titre-fiche"),
            html.Div(f["type"], className="type-source"),
            html.Div([html.Span("Période", className="l"), html.Span(periode_texte(p), className="v")], className="ligne-fiche"),
            html.Div(html.Div(style={"width": f"{100 * obs / len(TOUS_MOIS):.0f}%", "background": COULEURS[p]},
                              className="barre-pleine"), className="barre", title=f"{obs} mois observés sur {len(TOUS_MOIS)}"),
            html.Div([html.Span("Volume", className="l"), html.Span(episodes, className="v")], className="ligne-fiche"),
            html.Div([html.Span("Cause", className="l"), html.Span("publiée" if f["cause"] else "non publiée", className="v")],
                     className="ligne-fiche")]


@app.callback(Output("focus", "value", allow_duplicate=True), Input("carte", "clickData"), prevent_initial_call=True)
def pays_clique(click):
    """Un clic sur la carte choisit le pays mis en avant dans tout le dashboard (même effet que le menu)."""
    code = ((click or {}).get("points", [{}])[0]).get("customdata")
    return code if code in NOMS else no_update


@app.callback(Output("focus", "value", allow_duplicate=True),
              Input({"type": "choisir-pays", "p": ALL, "a": ALL}, "n_clicks"), State("focus", "value"),
              prevent_initial_call=True)
def ligne_cliquee(clics, actuel):
    """Un clic sur une ligne du tableau par année met ce pays en avant ; un second clic l'enlève."""
    if not any(clics or []) or not isinstance(ctx.triggered_id, dict):
        return no_update
    p = ctx.triggered_id["p"]
    return "aucun" if p == actuel else p


@app.callback(Output("pays-actif", "data"), Input("focus", "value"))
def pays_en_avant(p):
    return p if p in NOMS else None


@app.callback(Output("pays", "value"), Output("debut", "value"), Output("fin", "value"),
              Output("focus", "value", allow_duplicate=True),
              Input("reinit", "n_clicks"), prevent_initial_call=True)
def boutons_filtres(_):
    """Réinitialiser remet tous les filtres par défaut (tous les pays, toute la période, aucun pays en avant)."""
    return PAYS, "2019-01", "2025-12", "aucun"


@app.callback(Output({"type": "puce", "k": ALL, "f": ALL}, "children"), Input("pays", "value"),
              Input("debut", "value"), Input("fin", "value"), State({"type": "puce", "k": ALL, "f": ALL}, "id"))
def puces_filtres(pays, debut, fin, ids):
    """Chaque carte filtrée affiche ce qu'elle montre : quels pays, et quelle période si elle en dépend."""
    pays = [p for p in PAYS if p in (pays or [])]
    txt_p = ("7 pays" if len(pays) == 7 else "aucun pays" if not pays
             else ", ".join(NOMS[p] for p in pays) if len(pays) <= 2 else f"{len(pays)} pays")
    if debut.endswith("-01") and fin.endswith("-12"):
        txt_d = debut[:4] if debut[:4] == fin[:4] else f"{debut[:4]}–{fin[:4]}"
    else:
        txt_d = f"{debut[5:]}/{debut[2:4]} – {fin[5:]}/{fin[2:4]}"
    # Déclarations data.ansm : publiées de 05/2021 à 12/2024 seulement, le badge montre la période vraiment couverte
    d0 = max(pd.Timestamp(debut + "-01"), DECL["date_declaration"].min().to_period("M").to_timestamp())
    d1 = min(pd.Timestamp(fin + "-01"), DECL["date_declaration"].max().to_period("M").to_timestamp())
    txt_decl = f"{d0:%m/%Y} – {d1:%m/%Y}" if d0 <= d1 else "hors période"

    def texte(f):
        if f == "fr":
            return f"France · {txt_d}"
        if f == "fr-decl":
            return f"France · {txt_decl}"
        return txt_p + (f" · {txt_d}" if f == "pp" else "")
    return [[html.Span(className="point-filtre"), texte(i["f"])] for i in ids]


@app.callback(Output("onglet", "value"), Input({"type": "aller", "v": ALL, "i": ALL}, "n_clicks"),
              prevent_initial_call=True)
def aller_vers(clics):
    """Un constat de « À retenir » ouvre l'onglet qui le démontre."""
    if not any(clics or []) or not isinstance(ctx.triggered_id, dict):
        return no_update
    return ctx.triggered_id["v"]


ANNEES = list(range(2019, 2026))


@app.callback(Output("tableau-annees", "children"), Output("lecture-annees", "children"),
              Input("pays", "value"), Input("apercu-charge", "data"), Input("pays-actif", "data"))
def tableau_annees(pays, _=None, actif=None):
    """Pays × année : nombre de pénuries déclarées sur les mois observés ; couleur du pays, intensité relative
    à sa pire année complète (on compare les années d'un pays, jamais les pays entre eux)."""
    pays = [p for p in PAYS if p in (pays or [])]
    if not pays:
        return [], "Aucun pays sélectionné."
    d = DEB.merge(OK_FLUX, on=["pays", "mois"])
    n = d.groupby(["pays", d["mois"].dt.year]).size()
    obs = FLUX[FLUX["ok"]].groupby(["pays", FLUX["mois"].dt.year]).size()
    cases = [html.Div()] + [html.Div(str(a), className="entete-annee") for a in ANNEES]
    pics = {}
    for p in pays:
        val = {a: int(n.get((p, a), 0)) for a in ANNEES}
        mois = {a: int(obs.get((p, a), 0)) for a in ANNEES}
        complets = {a: v for a, v in val.items() if mois[a] >= 11}
        haut = max(complets.values()) if complets else 1
        pic = max(complets, key=complets.get) if len(complets) >= 2 else None
        if pic:
            pics[p] = pic
        # Toute la ligne est cliquable : elle met le pays en avant (comme la carte des sources)
        cl = " estompe" if actif in NOMS and p != actif else (" choisi" if p == actif else "")
        cases.append(html.Div([pastille(p), " ", NOMS[p]], className="nom-pays cliquable" + cl,
                              id={"type": "choisir-pays", "p": p, "a": 0}, n_clicks=0,
                              title=f"Cliquez pour mettre {NOMS[p]} en avant"))
        for a in ANNEES:
            if not mois[a]:
                cases.append(html.Div("—", className="case-annee vide" + cl))
                continue
            partiel = mois[a] < 11
            alpha = 0.16 if partiel else 0.18 + 0.72 * val[a] / haut
            cases.append(html.Div([fmt(val[a])] + ([html.Small(f"{mois[a]} mois")] if partiel else []),
                                  className="case-annee cliquable" + (" pic" if a == pic else "") + cl,
                                  id={"type": "choisir-pays", "p": p, "a": a}, n_clicks=0,
                                  style={"background": transparence(COULEURS[p], round(alpha, 2))},
                                  title=f"{NOMS[p]} {a} : {fmt(val[a])} nouvelles pénuries (substance × mois), "
                                        f"{mois[a]} mois observés"))
    if pics:
        freq = pd.Series(list(pics.values())).value_counts()
        a0 = int(freq.index[0])
        qui = [NOMS[p] for p, a in pics.items() if a == a0]
        lecture = ["Pire année : ", html.B(str(a0)), f" pour {len(qui)} pays sur {len(pics)}"]
    else:
        lecture = "Pas assez d'années complètes pour désigner une pire année."
    return cases, lecture


@app.callback(Output("groupe-choisi", "data"), Input("barres-groupes", "clickData"), Input("groupe-choisi", "data"),
              prevent_initial_call=True)
def choisir_groupe(click, actuel):
    """Un clic sur un groupe filtre les substances ; un second clic sur le même groupe revient à l'ensemble."""
    code = ((click or {}).get("points", [{}])[0]).get("customdata")
    return None if code == actuel else code


@app.callback(Output("barres-groupes", "figure"), Output("barres-top", "figure"), Output("titre-top", "children"),
              Output("lecture-medicaments", "children"), Input("pays", "value"), Input("groupe-choisi", "data"))
def fig_medicaments(pays, groupe):
    d, _, _ = totaux_pays(*PERIODE_CARTE, pays)
    if d.empty:
        return go.Figure(), go.Figure(), "", "Aucun pays sélectionné."
    d = d.assign(g=d["atc5"].str[0])
    part = (d.groupby("g").size() / len(d) * 100).sort_values()
    part = part[part.index.isin(GROUPES_ATC)]
    tete = part.index[::-1][:3]
    lecture = ["3 groupes = ", html.B(f"{part[tete].sum():.0f} %"), " des pénuries"]
    part = part.tail(NB_BARRES)   # les plus touchés seulement : des barres lisibles dans une rangée basse
    couleurs = [ACCENT if (groupe is None or g == groupe) else NEUTRE for g in part.index]
    gfig = go.Figure(go.Bar(
        x=part.values, y=[court(GROUPES_ATC[g], 18) for g in part.index], orientation="h", customdata=list(part.index),
        marker_color=couleurs, width=0.62, text=[f"{v:.0f} %" for v in part.values], textposition="outside",
        textfont=dict(color=ENCRE, size=12), cliponaxis=False,
        hovertemplate="%{y} : %{x:.1f} % des pénuries<extra></extra>"))
    noms_g = [court(GROUPES_ATC[g], 18) for g in part.index]   # toutes les étiquettes, même quand la rangée est basse
    mise_en_page(gfig, None, xaxis=dict(showticklabels=False, showgrid=False),
                 yaxis=dict(tickfont=dict(size=12), tickmode="array", tickvals=noms_g, ticktext=noms_g, automargin=True),
                 margin=dict(l=10, r=40, t=4, b=4))
    sel = d if groupe is None else d[d["g"] == groupe]
    top = sel.groupby("atc5").agg(n=("mois", "size"), pays=("pays", "nunique")).sort_values("n").tail(NB_BARRES)
    tfig = go.Figure(go.Bar(
        x=top["n"], y=[court(NOM_SUBST.get(a, a), 16) for a in top.index], orientation="h", width=0.62,
        marker_color=ACCENT, text=[f"{n}  ·  {k} pays" for n, k in zip(top["n"], top["pays"])], textposition="outside",
        textfont=dict(color=GRIS, size=12), cliponaxis=False,
        hovertemplate="%{y} : %{x} mois avec une nouvelle pénurie<extra></extra>"))
    mise_en_page(tfig, None, xaxis=dict(showticklabels=False, showgrid=False), yaxis=dict(tickfont=dict(size=12), automargin=True),
                 margin=dict(l=24, r=90, t=4, b=4))   # marge : la police chargée après le calcul rognait la 1re lettre
    titre = (f"Top {NB_BARRES} des substances" if groupe is None
             else f"Top {NB_BARRES} · {GROUPES_ATC[groupe].lower()}")
    return gfig, tfig, titre, lecture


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


def stats_ligne(paires):
    """Rangée compacte de statistiques (libellé au-dessus, valeur dessous), à la place de grosses tuiles."""
    return [html.Div([html.Span(l, className="l"), html.Span(v, className="v")], className="stat") for v, l in paires]


DEFINITIONS = {
    "duree": "Combien de jours un médicament reste indisponible, pour chaque pénurie terminée. Quelques pénuries "
             "durent des années : l'échelle log empêche qu'elles écrasent le reste.",
    "boites_2024": "Nombre de boîtes de la substance remboursées en France en 2024 : la taille de son marché. De "
                   "quelques boîtes à des centaines de millions, d'où l'échelle log.",
    "nb_presentations": "Nombre de présentations vendues en France (un dosage dans une boîte donnée). Beaucoup de "
                        "présentations = beaucoup de génériques et de laboratoires.",
    "nb_signalements": "Nombre de fois où un laboratoire a signalé à l'ANSM un risque de rupture pour cette substance, "
                       "de 2019 à 2025.",
    "nb_mois_penurie": "Nombre de mois où la substance a connu une nouvelle pénurie, tous pays confondus : mesure à "
                       "quel point elle revient souvent.",
    "nb_pays_touches": "Dans combien des 7 pays la substance a été en pénurie au moins une fois.",
    "duree_mediane_j": "Durée médiane des pénuries de la substance, tous pays confondus.",
    "labos": "Nombre de signalements envoyés à l'ANSM par chaque laboratoire : quelques gros laboratoires en "
             "envoient beaucoup.",
}

def vue_distributions():
    """Rangée 1 : trois formes qui disent plus qu'un histogramme (survie, composition, concentration).
    Rangée 2 : un explorateur allégé, un seul graphique et une colonne de lecture."""
    return html.Div([
        case("Combien de temps dure une pénurie", [html.P(id="lecture-survie", className="lecture"), graphe("survie")],
             classe="c-survie", filtres="pp",
             aide="Part des pénuries encore en cours après 1 semaine, 1 mois, 1 an… Plus la courbe descend vite, plus les pénuries sont courtes. Mettez un pays en avant pour le comparer."),
        case("Pourquoi : la cause selon le pays", [html.P(id="lecture-causes-pays", className="lecture"),
                                                    graphe("causes-pays")],
             classe="c-causes", filtres="pp",
             aide="Chaque barre = 100 % des pénuries d'un pays, par cause déclarée. Seuls 4 pays donnent une cause."),
        case("Peu de substances concentrent tout", [html.P(id="lecture-concentration", className="lecture"),
                                                    graphe("concentration")],
             classe="c-conc", filtres="pp",
             aide="Substances classées de la plus à la moins touchée. Plus la courbe monte vite, plus quelques substances concentrent les pénuries. La diagonale = toutes touchées pareil."),
        case("Sept questions : cliquez-en une pour changer de vue", [
            dcc.Store(id="question-uni", data=ORDRE_Q[0]),
            html.Div([
                html.Div(sum([[html.Div(theme, className="theme-q")]
                                + [html.Button([html.Span(f"{ORDRE_Q.index(k) + 1}", className="num-q"),
                                                html.Span(QUESTIONS[k]["question"], className="txt-q"),
                                                html.Span("›", className="chevron-q")],
                                               id={"type": "q", "k": k}, className="q-bouton")
                                   for k in ORDRE_Q if QUESTIONS[k]["theme"] == theme]
                                for theme in THEMES_Q], []), className="liste-q"),
                html.Div(graphe("graphe-uni"), className="graphe-q"),
                html.Div([html.Div(id="progression-q", className="progression-q"),
                          html.Div(id="texte-uni", className="texte-uni"),
                          html.Button("Question suivante →", id="q-suivante", className="q-suivante")],
                         className="colonne-reponse"),
            ], className="parcours"),
        ], classe="c-explorer", filtres="pp",
            aide="Cliquez une question à gauche. Chaque réponse donne un verdict, le chiffre clé et la méthode utilisée."),
    ], className="ecran distrib")


# Fin d'observation de chaque pays : une pénurie encore en cours y est « censurée » (elle dure au moins jusque-là)
FIN_OBS = {p: pd.Timestamp(FIABLE[p][-1][1] + "-01") + pd.offsets.MonthEnd(0) for p in PAYS}


def durees_censurees(debut, fin, pays):
    """Pénuries terminées (durée connue) + pénuries en cours (durée minimale, jusqu'à la fin d'observation)."""
    d0, d1 = bornes(debut, fin)
    fini = DUR[DUR["debut"].between(d0, d1) & DUR["pays"].isin(pays)][["pays", "duree_j", "debut"]].assign(e=1)
    enc = EPI[EPI["en_cours"] & EPI["pays"].isin(pays) & EPI["debut"].between(d0, d1 + pd.offsets.MonthEnd(0))]
    cens = pd.DataFrame({"pays": enc["pays"].values, "debut": enc["debut"].values,
                         "duree_j": (enc["pays"].map(FIN_OBS) - enc["debut"]).dt.days.values, "e": 0})
    return pd.concat([fini, cens[cens["duree_j"] > 0]], ignore_index=True)


def kaplan_meier(t, e):
    """Estimateur de Kaplan-Meier : (instants, part encore en cours juste après chaque instant)."""
    t, e = np.asarray(t, float), np.asarray(e, int)
    o = np.argsort(t, kind="stable")
    t, e = t[o], e[o]
    ut, idx = np.unique(t, return_index=True)
    risque = len(t) - idx
    morts = np.add.reduceat(e, idx)
    return ut, np.cumprod(1 - morts / risque)


def survie_a(ut, s, jours):
    i = np.searchsorted(ut, jours, side="right") - 1
    return 1.0 if i < 0 else float(s[i])


def mediane_km(ut, s):
    i = np.argmax(s <= 0.5)
    return float(ut[i]) if (s <= 0.5).any() else np.nan


@app.callback(Output("survie", "figure"), Output("lecture-survie", "children"),
              Input("debut", "value"), Input("fin", "value"), Input("pays", "value"), Input("pays-actif", "data"))
def fig_survie(debut, fin, pays, actif):
    pays = [p for p in PAYS if p in (pays or [])]
    d = durees_censurees(debut, fin, pays)
    fig = go.Figure()
    if d.empty:
        return fig, "Aucun pays sélectionné."
    actif = actif if actif in pays else None
    # Une courbe par pays s'emmêle : on montre l'écart entre pays en bande (du plus court au plus long), la courbe
    # de l'ensemble en trait épais, et le pays mis en avant en couleur.
    grille = np.logspace(0, np.log10(3650), 90)
    courbes = {}
    for p in pays:
        g = d[d["pays"] == p]
        if len(g) >= 30:
            ut_p, s_p = kaplan_meier(g["duree_j"].clip(lower=1), g["e"])
            courbes[p] = (ut_p, s_p, np.array([100 * survie_a(ut_p, s_p, t) for t in grille]))
    if len(courbes) > 1:
        valeurs = np.vstack([c[2] for c in courbes.values()])
        fig.add_scatter(x=grille, y=valeurs.max(axis=0), mode="lines", line=dict(width=0), showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=grille, y=valeurs.min(axis=0), mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor=transparence(ACCENT, 0.22), showlegend=False, hoverinfo="skip")
    if actif in courbes:
        ut_a, s_a, _ = courbes[actif]
        fig.add_scatter(x=ut_a, y=100 * s_a, mode="lines", line=dict(color=COULEURS[actif], width=3, shape="hv"),
                        name=NOMS[actif], showlegend=False,
                        hovertemplate=f"{NOMS[actif]} : %{{y:.0f}} % encore en cours après %{{x:.0f}} j<extra></extra>")
    ut, s = kaplan_meier(d["duree_j"].clip(lower=1), d["e"])
    fig.add_scatter(x=ut, y=100 * s, mode="lines", line=dict(color=ENCRE, width=3, shape="hv"), name="ensemble",
                    showlegend=False, hovertemplate="Ensemble : %{y:.0f} % encore en cours après %{x:.0f} j<extra></extra>")
    med = mediane_km(ut, s)
    s3, s12 = survie_a(ut, s, 90), survie_a(ut, s, 365)
    fig.add_hline(y=50, line=dict(color=GRIS, width=1, dash="dot"))
    if not np.isnan(med):
        fig.add_scatter(x=[med], y=[50], mode="markers", marker=dict(color=ENCRE, size=9), showlegend=False,
                        hoverinfo="skip")
        fig.add_annotation(x=np.log10(med), y=50, text=f"moitié terminée : {med:.0f} j", showarrow=False,
                           xanchor="left", yanchor="bottom", xshift=6, yshift=2, font=dict(color=ENCRE, size=12))
    legende = "<span style='color:#5a8ee6'>▮</span> écart entre pays   ━ ensemble"
    if actif in courbes:
        legende = f"<span style='color:{COULEURS[actif]}'>━</span> {NOMS[actif]}   " + legende
    fig.add_annotation(xref="paper", x=1, y=100, yanchor="top", xanchor="right", showarrow=False, text=legende,
                       font=dict(color=ENCRE, size=12))
    mise_en_page(fig, None, hovermode="closest",
                 xaxis=dict(type="log", tickvals=TICK_J, ticktext=TICK_T, range=[0, np.log10(3650)],
                            title="durée"),
                 yaxis=dict(title="encore en cours", ticksuffix=" %", range=[0, 102]),
                 margin=dict(l=10, r=10, t=6, b=10))
    lecture = [terme("Médiane de survie", "Estimée par Kaplan-Meier : la durée au bout de laquelle la moitié des "
                                          "pénuries est terminée, pénuries en cours comprises (censurées)."), " : ",
               html.B(f"{med:.0f} jours"), f" · {100 * s3:.0f} % > 3 mois · {100 * s12:.0f} % > 1 an"]
    return fig, lecture


COULEURS_CAUSES = {"Production / qualité": "#5a8ee6", "Distribution / capacité": "#33a795",
                   "Demande en hausse": "#cfa15a", "Arrêt / raison commerciale": "#d9776a",
                   "Réglementaire / sécurité": "#9073ca", "Autre": "#b4bbc8", "Non renseignée": NEUTRE}


@app.callback(Output("causes-pays", "figure"), Output("lecture-causes-pays", "children"),
              Input("debut", "value"), Input("fin", "value"), Input("pays", "value"))
def fig_causes_pays(debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    avec = [p for p in PAYS if p in (pays or []) and FICHE_SOURCE[p]["cause"]]
    e = EPI[EPI["debut"].between(d0, d1 + pd.offsets.MonthEnd(0)) & EPI["pays"].isin(avec)]
    fig = go.Figure()
    if e.empty:
        return fig, "Aucun des pays qui publient une cause n'est sélectionné."
    part = pd.crosstab(e["pays"], e["cause"], normalize="index").reindex(columns=CAUSES, fill_value=0) * 100
    ordre = [p for p in avec if p in part.index][::-1]
    for c in CAUSES:
        v = part.loc[ordre, c]
        if v.max() == 0:
            continue
        fig.add_bar(y=[NOMS[p] for p in ordre], x=v, orientation="h", name=CAUSES_COURTES[c].replace("<br>", " ")
                    .replace("- ", ""), marker_color=COULEURS_CAUSES[c],
                    text=[f"{x:.0f} %" if x >= 9 else "" for x in v], textposition="inside", insidetextanchor="middle",
                    textfont=dict(color="#ffffff", size=12),
                    hovertemplate="%{y} · " + c + " : %{x:.0f} %<extra></extra>")
    mise_en_page(fig, None, barmode="stack", bargap=0.35, barcornerradius=0,
                 xaxis=dict(showticklabels=False, showgrid=False, range=[0, 100]),
                 yaxis=dict(showgrid=False, automargin=True),
                 # Deux causes par ligne : la légende tient sans barre de défilement dans une carte étroite
                 legend=dict(orientation="h", y=-0.04, x=0, yanchor="top", font=dict(size=12), traceorder="normal",
                             entrywidth=0.5, entrywidthmode="fraction"),
                 margin=dict(l=6, r=6, t=4, b=6))
    connues = part.drop(columns="Non renseignée", errors="ignore")
    tetes = connues.idxmax(axis=1)
    c0 = tetes.value_counts().index[0]
    autres = [NOMS[p] for p, c in tetes.items() if c != c0]
    nom0 = CAUSES_COURTES[c0].replace("<br>", " ").replace("- ", "")
    lecture = [html.B(nom0), " en tête dans " + (f"{len(tetes) - len(autres)} pays sur {len(tetes)}"
                                                if autres else f"les {len(tetes)} pays")
]
    return fig, lecture


def lorenz(d):
    """Courbe de concentration des mois de pénurie (substances rangées de la plus touchée à la moins touchée) :
    (x, y en %, part des mois pour les 10 % premiers, indice de Gini), ou None s'il n'y a aucune pénurie."""
    univers = SUBV["atc5"].dropna().unique()
    n = d.groupby("atc5")["mois"].nunique().reindex(univers, fill_value=0).sort_values(ascending=False)
    if n.sum() == 0:
        return None
    x = np.r_[0, np.arange(1, len(n) + 1) / len(n) * 100]
    y = np.r_[0, n.cumsum().values / n.sum() * 100]
    aire = np.trapezoid(y / 100, x / 100) if hasattr(np, "trapezoid") else np.trapz(y / 100, x / 100)
    return x, y, float(np.interp(10, x, y)), 2 * aire - 1   # au-dessus de la diagonale : Gini = 2 × aire − 1


@app.callback(Output("concentration", "figure"), Output("lecture-concentration", "children"),
              Input("debut", "value"), Input("fin", "value"), Input("pays", "value"))
def fig_concentration(debut, fin, pays):
    d = dans(DEB.merge(OK_FLUX, on=["pays", "mois"]), debut, fin, pays)
    fig = go.Figure()
    courbe = lorenz(d)
    if courbe is None:
        return fig, "Aucune pénurie avec ces filtres."
    x, y, y10, gini = courbe
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color=GRIS, width=1, dash="dot"),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=ACCENT, width=3), fill="tonexty",
                    fillcolor=transparence(ACCENT, 0.15), showlegend=False,
                    hovertemplate="%{x:.0f} % des substances → %{y:.0f} % des mois de pénurie<extra></extra>")
    fig.add_scatter(x=[10], y=[y10], mode="markers", marker=dict(color=ENCRE, size=9), showlegend=False,
                    hoverinfo="skip")
    fig.add_annotation(x=10, y=y10, text=f"10 % → {y10:.0f} %", showarrow=False, xanchor="left", yanchor="top",
                       xshift=8, font=dict(color=ENCRE, size=12))
    fig.add_annotation(x=98, y=6, text="diagonale = égalité", showarrow=False,
                       xanchor="right", yanchor="bottom", align="right",
                       font=dict(color=GRIS, size=12), textangle=0)
    mise_en_page(fig, None, xaxis=dict(title="part des substances", ticksuffix=" %", range=[0, 100], dtick=25),
                 yaxis=dict(title="mois de pénurie", ticksuffix=" %", range=[0, 101], dtick=25),
                 margin=dict(l=10, r=10, t=6, b=10))
    lecture = ["10 % des substances : ", html.B(f"{y10:.0f} %"), " des mois · ",
               terme("Gini", "Indice de concentration : 0 si toutes les substances manquaient autant, 1 si une seule "
                             "concentrait tout. Il vaut deux fois l'aire entre la courbe et la diagonale."),
               f" {gini:.2f}".replace(".", ",", 1)]
    return fig, lecture


def valeurs_uni(var, debut, fin, pays):
    """Tableau (valeur, nom, groupe) de la variable choisie."""
    d0, d1 = bornes(debut, fin)
    if var == "duree":
        d = DUR[DUR["debut"].between(d0, d1) & DUR["pays"].isin(pays or [])]
        return pd.DataFrame({"valeur": d["duree_j"].values,
                             "nom": [f"{NOM_SUBST.get(a) or (a if isinstance(a, str) else 'substance inconnue')} ({NOMS[p]})"
                                     for a, p in zip(d["atc5"], d["pays"])],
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
    return f"{x:,.1f}".replace(",", " ").replace(".0", "") if abs(x) < 1000 else abrege(x)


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


THEMES_Q = ["Quels médicaments manquent, et où", "Combien de temps", "Qui les déclare"]
QUESTIONS = {
    "europe": dict(theme=THEMES_Q[0], question="Une pénurie touche-t-elle un seul pays ou plusieurs ?"),
    "recidive": dict(theme=THEMES_Q[0], question="Un médicament qui a manqué une fois manque-t-il à nouveau ?"),
    "critique": dict(theme=THEMES_Q[0], question="Les médicaments essentiels pour l'UE manquent-ils plus ?"),
    "boites_2024": dict(theme=THEMES_Q[0], question="Tous les médicaments se vendent-ils autant ?"),
    "depuis2022": dict(theme=THEMES_Q[1], question="Les pénuries durent-elles plus longtemps depuis 2022 ?"),
    "aberrantes": dict(theme=THEMES_Q[1], question="Certaines pénuries durent-elles anormalement longtemps ?"),
    "labos": dict(theme=THEMES_Q[2], question="Qui déclare les pénuries : beaucoup de laboratoires ou quelques-uns ?"),
}
ORDRE_Q = list(QUESTIONS)
T_IQR = ("Q1 – Q3", "Premier et troisième quartiles : la moitié centrale des valeurs est entre les deux. Leur "
                    "différence est l'écart interquartile (IQR).")
T_ASYM = ("asymétrie", "Coefficient d'asymétrie (skewness) : 0 pour une cloche symétrique, positif quand une longue "
                       "queue part vers les grandes valeurs.")
OUI_C, NON_C, GRIS_Q, CLAIR_Q = "#5a8ee6", "#d9776a", "#3a3f4a", "#8fb0ef"


def axe_log(var, v):
    lv, decal = en_log(v)
    vals, txt = graduations_log(pd.Series(lv), decal, var)
    return lv, dict(title=TITRES_UNI[var] + " (échelle log)", tickvals=vals, ticktext=txt)


def titre_vue(fig, fort, reste="", couleur=OUI_C):
    """La réponse écrite en tête du graphique : la partie qui répond en couleur, le reste en gris clair."""
    # Deux lignes : la réponse en grand et en couleur (ce que l'œil lit d'abord), la précision en dessous. Une
    # annotation Plotly ne passe pas à la ligne d'elle-même : sur une seule ligne, le titre était coupé.
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1, xanchor="left", yanchor="bottom", yshift=12,
                       showarrow=False, align="left", font=dict(size=14, color="#b4bbc8"),
                       text=f"<b><span style='color:{couleur};font-size:22px'>{fort}</span></b>"
                            + (f"<br>{reste}" if reste else ""))
    fig.update_layout(margin=dict(t=70 if reste else 48))
    return fig


def reponse(verdict, chiffre, phrase, methode, limite, question, couleur=OUI_C):
    """Réponse au même format : verdict et chiffre clé en grand, une phrase, la méthode et la limite repliées."""
    bloc = lambda titre, contenu: html.Div([html.Div(titre, className="etiq-q"), html.P(contenu)], className="bloc-q")
    details = [bloc("Comment on le sait", methode)] + ([bloc("Limite", limite)] if limite else [])
    return [
        html.Div([html.Span(verdict, className="badge-verdict", style={"background": couleur}),
                  html.Span(chiffre, className="chiffre-cle")], className="verdict-ligne"),
        html.P(phrase, className="phrase-cle"),
        html.Details([html.Summary("Méthode et limite", className="resume-methode")] + details, className="methode-q"),
    ]


@app.callback(Output("question-uni", "data"), Input({"type": "q", "k": ALL}, "n_clicks"),
              Input("q-suivante", "n_clicks"), State("question-uni", "data"), prevent_initial_call=True)
def choisir_question(clics, suivante, actuelle):
    """Un clic sur une question l'ouvre ; « Question suivante » avance dans l'ordre (et recommence à la fin)."""
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        return no_update
    if ctx.triggered_id == "q-suivante":
        return ORDRE_Q[(ORDRE_Q.index(actuelle) + 1) % len(ORDRE_Q)]
    return ctx.triggered_id["k"]


@app.callback(Output({"type": "q", "k": ALL}, "className"), Output("q-suivante", "children"),
              Output("progression-q", "children"),
              Input("question-uni", "data"), State({"type": "q", "k": ALL}, "id"))
def question_active(actuelle, ids):
    rang = ORDRE_Q.index(actuelle) + 1
    fin = rang == len(ORDRE_Q)
    progression = [html.Span(f"Question {rang} / {len(ORDRE_Q)}", className="rang-q"),
                   html.Span([html.I(className="pas-q fait" if i < rang else "pas-q") for i in range(len(ORDRE_Q))],
                             className="pas-ligne")]
    return ([("q-bouton actif" if i["k"] == actuelle else "q-bouton") for i in ids],
            "↺ Recommencer le parcours" if fin else "Question suivante →", progression)


def cent_cases(effectifs):
    """Arrondit des effectifs en 100 cases qui tombent juste (plus forts restes)."""
    p = np.asarray(effectifs, float) / max(sum(effectifs), 1) * 100
    k = np.floor(p).astype(int)
    k[np.argsort(-(p - k))[:100 - k.sum()]] += 1
    return k


def pc(x):
    return f"{x:.0f} %"


@app.callback(Output("graphe-uni", "figure"), Output("texte-uni", "children"),
              Input("question-uni", "data"), Input("debut", "value"), Input("fin", "value"), Input("pays", "value"),
              Input("pays-actif", "data"))
def fig_uni(question, debut, fin, pays, actif):
    """Une vue par question, qui affiche elle-même la réponse en tête."""
    pays = [p for p in PAYS if p in (pays or [])]
    vide = go.Figure()
    f2 = lambda x: f"{x:.1f}".replace(".", ",").replace("-", "−")
    ptxt = lambda p: "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")
    if not pays:
        return vide, [html.P("Choisissez au moins un pays.", className="phrase-cle")]
    sans_axes = dict(showgrid=False, showticklabels=False, showline=False, zeroline=False)

    if question in ("europe", "recidive"):
        d = dans(DEB.merge(OK_FLUX, on=["pays", "mois"]), debut, fin, pays)
        if d.empty:
            return vide, [html.P("Aucune pénurie avec ces filtres.", className="phrase-cle")]
        if question == "europe":
            if len(pays) < 2:
                return vide, [html.P("Choisissez au moins deux pays pour cette question.", className="phrase-cle")]
            n = d.groupby("atc5")["pays"].nunique()
            cats = [("4 pays ou plus", int((n >= 4).sum()), OUI_C), ("2 ou 3 pays", int(n.between(2, 3).sum()), CLAIR_Q),
                    ("un seul pays", int((n == 1).sum()), GRIS_Q)]
            k = cent_cases([c[1] for c in cats])
            z = np.repeat(np.arange(3), k).reshape(10, 10)
            nom_case = np.array([c[0] for c in cats])[z]
            echelle = [[0, cats[0][2]], [0.33, cats[0][2]], [0.34, cats[1][2]], [0.66, cats[1][2]],
                       [0.67, cats[2][2]], [1, cats[2][2]]]
            fig = go.Figure(go.Heatmap(z=z, zmin=0, zmax=2, colorscale=echelle, showscale=False, xgap=5, ygap=5,
                                       text=nom_case, hovertemplate="%{text}<extra></extra>"))
            for i, (nom, eff, c) in enumerate(cats):
                fig.add_annotation(xref="paper", yref="paper", x=0.66, y=0.86 - 0.32 * i, xanchor="left",
                                   showarrow=False, align="left",
                                   text=f"<span style='font-size:30px;color:{c if i < 2 else '#b4bbc8'}'><b>"
                                        f"{k[i]} %</b></span><br><b>{nom}</b>",
                                   font=dict(size=14, color=ENCRE))
            mise_en_page(fig, None, xaxis=dict(**sans_axes, domain=[0, 0.6], constrain="domain"),
                         yaxis=dict(**sans_axes, autorange="reversed", scaleanchor="x", constrain="domain"),
                         margin=dict(l=10, r=10, t=10, b=28))
            plus = 100 - k[2]
            titre_vue(fig, f"{round(plus / 10)} médicaments sur 10", "en pénurie ont manqué dans plusieurs pays (2 ou plus)")
            fig.add_annotation(xref="paper", yref="paper", x=0, y=0, yanchor="top", yshift=-2, showarrow=False,
                               text="1 carré = 1 % des médicaments en pénurie", font=dict(size=12, color=GRIS))
            return fig, reponse("PLUSIEURS PAYS" if plus >= 50 else "UN SEUL PAYS", pc(plus),
                                f"des {fmt(len(n))} médicaments en pénurie ont manqué dans au moins 2 pays.",
                                ["Pour chaque médicament (substance active), on compte les pays où il a manqué : "
                                 "une ", terme("distribution discrète", "Une variable qui ne prend que quelques "
                                               "valeurs entières (ici 1 à 7 pays) : on compte chaque valeur."),
                                 ", regroupée en trois classes."],
                                "Tous les pays ne sont pas observés sur toute la période (Allemagne depuis 07/2024) : "
                                "la diffusion est sous-estimée.", question,
                                OUI_C if plus >= 50 else NON_C)
        m = d.groupby("atc5")["mois"].nunique()
        segs = [("une seule fois", (m == 1).mean() * 100, GRIS_Q), ("2 à 11 mois différents", m.between(2, 11).mean() * 100,
                 CLAIR_Q), ("12 mois ou plus", (m >= 12).mean() * 100, OUI_C)]
        fig, x0 = go.Figure(), 0
        for nom, p, c in segs:
            fig.add_bar(x=[p], y=[0], orientation="h", marker_color=c, width=0.5, text=[pc(p)],
                        textposition="inside", insidetextanchor="middle", textfont=dict(size=24, color="#ffffff"),
                        hovertemplate=f"{nom} : {pc(p)}<extra></extra>", showlegend=False)
            fig.add_annotation(x=x0 + p / 2, y=-0.42, text=f"a manqué<br><b>{nom}</b>", showarrow=False,
                               font=dict(size=13, color=ENCRE), yanchor="top")
            x0 += p
        rev = 100 - segs[0][1]
        fig.add_shape(type="path", path=f"M {segs[0][1]},0.34 L {segs[0][1]},0.42 L 100,0.42 L 100,0.34",
                      line=dict(color=OUI_C, width=2))
        fig.add_annotation(x=(segs[0][1] + 100) / 2, y=0.44, yanchor="bottom", showarrow=False,
                           text=f"<b>{pc(rev)} ont manqué à nouveau</b>", font=dict(size=15, color=OUI_C))
        mise_en_page(fig, None, barmode="stack", bargap=0, xaxis=dict(range=[0, 100], **sans_axes),
                     yaxis=dict(range=[-1, 0.8], **sans_axes), margin=dict(l=10, r=10, t=10, b=10))
        titre_vue(fig, f"{pc(rev)} des médicaments", "en pénurie ont manqué à nouveau, un autre mois")
        return fig, reponse("OUI, SOUVENT" if rev >= 50 else "NON", pc(rev),
                            f"des médicaments en pénurie ont connu une nouvelle pénurie un autre mois ; "
                            f"{pc(segs[2][1])} au moins 12 mois différents.",
                            ["Nombre de mois différents où le médicament a eu une nouvelle pénurie, découpé en trois "
                             "classes. C'est une ", terme("distribution à queue lourde", "Beaucoup de petites "
                             "valeurs et quelques très grandes : ici quelques médicaments manquent presque tous les "
                             "mois."), "."],
                            None, question, OUI_C if rev >= 50 else NON_C)

    if question == "depuis2022":
        d = durees_censurees(debut, fin, pays)
        av, ap = d[d["debut"] < "2022-01-01"], d[d["debut"] >= "2022-01-01"]
        if min(len(av), len(ap)) < 30:
            return vide, [html.P("Il faut des pénuries avant et depuis 2022 : élargissez la période.",
                                 className="phrase-cle")]
        fig, meds = go.Figure(), {}
        for g, nom, c, pos in [(av, "avant 2022", "#b4bbc8", "bottom left"), (ap, "depuis 2022", OUI_C, "top right")]:
            ut, s_ = kaplan_meier(g["duree_j"].clip(lower=1), g["e"])
            meds[nom] = mediane_km(ut, s_)
            fig.add_scatter(x=ut, y=100 * s_, mode="lines", line=dict(color=c, width=3, shape="hv"), name=nom,
                            hovertemplate=nom + " : %{y:.0f} % encore en cours après %{x:.0f} j<extra></extra>")
            fig.add_scatter(x=[meds[nom]], y=[50], mode="markers+text", marker=dict(color=c, size=12,
                            line=dict(color=CARTE, width=2)), text=[f"<b>{nom} : {meds[nom]:.0f} j</b>"],
                            textposition=pos, textfont=dict(color=c, size=14), showlegend=False, hoverinfo="skip")
        from scipy.stats import CensoredData, logrank
        cd = lambda g: CensoredData(uncensored=g.loc[g["e"] == 1, "duree_j"].clip(lower=1).values,
                                    right=g.loc[g["e"] == 0, "duree_j"].clip(lower=1).values)
        pv = logrank(cd(av), cd(ap)).pvalue
        fig.add_hline(y=50, line=dict(color=GRIS, width=1, dash="dot"))
        fig.add_annotation(x=np.log10(3000), y=50, text="la moitié est finie", showarrow=False, yanchor="bottom",
                           xanchor="right", font=dict(size=12, color=GRIS))
        mise_en_page(fig, None, hovermode="closest",
                     xaxis=dict(type="log", tickvals=TICK_J, ticktext=TICK_T, range=[0, np.log10(3650)],
                                title="temps écoulé depuis le début de la pénurie"),
                     yaxis=dict(title="pénuries encore en cours", ticksuffix=" %", range=[0, 102]),
                     legend=dict(orientation="h", x=1, xanchor="right", y=0.98, yanchor="top"),
                     margin=dict(l=10, r=10, t=10, b=10))
        a_, b_ = meds["avant 2022"], meds["depuis 2022"]
        oui = b_ > a_ * 1.05 and pv < 0.05
        if oui:
            titre_vue(fig, "Oui :", f"la moitié dure {a_:.0f} j avant 2022, {b_:.0f} j depuis")
        else:
            titre_vue(fig, "Non :", f"{a_:.0f} jours avant 2022, {b_:.0f} jours depuis, les courbes se superposent",
                      NON_C)
        return fig, reponse("OUI" if oui else "NON", f"{a_:.0f} → {b_:.0f} j",
                            "durée médiane d'une pénurie, avant puis depuis 2022 : il y a plus de pénuries, pas des "
                            "pénuries plus longues." if not oui else "durée médiane d'une pénurie, avant puis depuis 2022.",
                            ["Deux courbes de ", terme("Kaplan-Meier", "Estimation de la part des pénuries encore en "
                             "cours au fil du temps, pénuries non terminées comprises (censurées)."),
                             " comparées par le ", terme("test du log-rank", "Compare deux courbes de survie entières. "
                             "p < 0,05 : la différence n'est pas due au hasard."), f" : {ptxt(pv)}, écart non "
                             "significatif." if not oui else f" : {ptxt(pv)}."],
                            "Les pénuries récentes ont moins de recul : celles de 2025 n'ont pas encore pu durer 2 ans.",
                            question, OUI_C if oui else NON_C)

    var = "nb_mois_penurie" if question == "critique" else "duree" if question == "aberrantes" else question
    t = valeurs_uni(var, debut, fin, pays)
    if len(t) < 10:
        return vide, [html.P("Pas assez de données avec ces filtres.", className="phrase-cle")]
    v = t["valeur"].astype(float)
    st = stats_uni(v)

    lv, axe = axe_log(var, v)
    t = t.assign(x=np.asarray(lv))

    if question == "aberrantes":
        q1, q3 = np.percentile(lv, [25, 75])
        seuil_l = q3 + 1.5 * (q3 - q1)
        seuil = 10 ** seuil_l
        hors = t[t["x"] > seuil_l]
        rng = np.random.default_rng(0)
        dedans = t[t["x"] <= seuil_l].sample(min(1500, (t["x"] <= seuil_l).sum()), random_state=0)
        fig = go.Figure()
        fig.add_vrect(x0=seuil_l, x1=t["x"].max() + 0.1, fillcolor=CRIT, opacity=0.08, line_width=0)
        fig.add_box(x=t["x"], y0=0, orientation="h", boxpoints=False, marker_color=ACCENT, line=dict(width=1.5),
                    width=0.5, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=dedans["x"], y=-0.7 + rng.uniform(-0.25, 0.25, len(dedans)), mode="markers",
                        marker=dict(color=ACCENT, size=4, opacity=0.3), text=dedans["nom"], showlegend=False,
                        hovertemplate="%{text}<extra></extra>")
        yh = -0.7 + rng.uniform(-0.25, 0.25, len(hors))
        fig.add_scatter(x=hors["x"], y=yh, mode="markers", marker=dict(color=CRIT, size=7, opacity=0.9),
                        text=hors["nom"], showlegend=False, customdata=hors["valeur"],
                        hovertemplate="%{text} : %{customdata:.0f} j<extra>anormalement longue</extra>")
        fig.add_vline(x=seuil_l, line=dict(color=ENCRE, width=1.5, dash="dot"))
        fig.add_annotation(x=seuil_l, y=0.6, text=f"seuil : {fmt(seuil)} j", showarrow=False, xanchor="left",
                           xshift=6, font=dict(color=ENCRE, size=13))
        fig.add_annotation(x=(seuil_l + t["x"].max()) / 2, y=-0.15, text=f"<b>{fmt(len(hors))} cas</b>",
                           showarrow=False, font=dict(color=CRIT, size=18))
        fig.add_annotation(x=(t["x"].min() + seuil_l) / 2, y=0.6, text="durées habituelles", showarrow=False,
                           font=dict(color=GRIS, size=13))
        if len(hors):
            j = int(np.argmax(hors["valeur"].values))
            fig.add_annotation(x=hors["x"].iloc[j], y=yh[j], ax=-40, ay=60, arrowcolor=CRIT, arrowwidth=1.5,
                               text=f"{court(hors['nom'].iloc[j], 36)} : {hors['valeur'].iloc[j] / 365:.0f} ans",
                               xanchor="right", font=dict(size=12, color=ENCRE), bgcolor="rgba(35,35,37,0.85)")
        mise_en_page(fig, None, hovermode="closest", xaxis=axe,
                     yaxis=dict(showticklabels=False, showgrid=False, range=[-1.3, 0.8]),
                     margin=dict(l=10, r=10, t=10, b=10))
        titre_vue(fig, f"Oui, {fmt(len(hors))} pénuries", f"dépassent {fmt(seuil)} jours, soit plus de "
                  f"{seuil / 365:.0f} ans" if len(hors) else "", CRIT)
        return fig, reponse(f"OUI, {fmt(len(hors))} CAS", f"{100 * len(hors) / len(t):.1f} %".replace(".", ","),
                            f"des pénuries sont anormalement longues : plus de {fmt(seuil)} jours.",
                            [terme("Règle de Tukey", "Une valeur est aberrante au-delà de Q3 + 1,5 × IQR (le bout de "
                             "la moustache de la boîte)."), " appliquée au log des durées, car elles suivent une loi "
                             "log-normale : sur les jours bruts, un tiers des pénuries serait « aberrant »."],
                            "Une valeur aberrante peut être exacte (retrait durable du marché) : signalée, jamais "
                            "supprimée.", question, CRIT)

    if question == "boites_2024":
        cpt, bords = np.histogram(t["x"], bins=40)
        centres = (bords[:-1] + bords[1:]) / 2
        lq1, lmed, lq3 = np.percentile(lv, [25, 50, 75])
        coul = [OUI_C if lq1 <= c <= lq3 else transparence(OUI_C, 0.35) for c in centres]
        fig = go.Figure(go.Bar(x=centres, y=cpt, width=(bords[1] - bords[0]) * 0.9, marker_color=coul,
                               hovertemplate="%{y} médicaments<extra></extra>", showlegend=False))
        gx = np.linspace(t["x"].min(), t["x"].max(), 200)
        fig.add_scatter(x=gx, y=len(t) * (bords[1] - bords[0]) * normale(gx, t["x"].mean(), t["x"].std()),
                        mode="lines", line=dict(color=ENCRE, width=1.5, dash="dot"), showlegend=False, hoverinfo="skip")
        for x_, txt, cote in [(lq1, f"1 sur 4 :<br>moins de <b>{fmt(st['q1'])}</b>", "right"),
                              (lq3, f"1 sur 4 :<br>plus de <b>{fmt(st['q3'])}</b>", "left")]:
            fig.add_vline(x=x_, line=dict(color=ENCRE, width=1, dash="dot"))
            fig.add_annotation(x=x_, y=0.97, yref="paper", text=txt, showarrow=False, xanchor=cote, yanchor="top",
                               xshift=-6 if cote == "right" else 6, align=cote, font=dict(size=13, color=ENCRE))
        fig.add_annotation(x=lmed, y=0.6, yref="paper", text="moitié centrale", showarrow=False,
                           font=dict(size=12, color="#ffffff"))
        garde = [i for i, tx in enumerate(axe["ticktext"]) if tx.replace(" ", "").lstrip("0").startswith("1")]
        axe = dict(axe, tickvals=[axe["tickvals"][i] for i in garde], ticktext=[axe["ticktext"][i] for i in garde])
        mise_en_page(fig, None, xaxis=dict(axe, tickangle=0, title="boîtes remboursées en 2024, par médicament (échelle log)"),
                     yaxis=dict(title="nombre de médicaments"), margin=dict(l=10, r=10, t=10, b=10))
        titre_vue(fig, "Très inégal :", f"de moins de {abrege(st['q1'])} à plus de {abrege(st['q3'])} boîtes par an",
                  NON_C)
        a_log = skew(lv)
        return fig, reponse("NON, TRÈS INÉGAL", f"×{fmt(st['q3'] / max(st['q1'], 1))}",
                            "d'écart entre un médicament peu vendu (1er quartile) et un très vendu "
                            "(3e quartile).",
                            [terme("Asymétrie", T_ASYM[1]), f" {f2(st['asym'])} sur les boîtes, {f2(a_log)} après log : "
                             "en échelle log, l'histogramme devient une cloche (pointillés), signe d'une ",
                             terme("loi log-normale", "Une variable dont le logarithme suit une loi normale : fréquente "
                                   "pour les tailles de marché."), "."],
                            "France seulement, ventes remboursées en 2024.", question, NON_C)

    if question == "critique":
        from scipy.stats import mannwhitneyu
        gr = groupes_de(var, t)
        crit, autres = t.loc[gr[0][2], "valeur"], t.loc[gr[1][2], "valeur"]
        pv = mannwhitneyu(crit, autres, alternative="two-sided").pvalue
        fig = go.Figure()
        for y0, (nom, serie, c) in enumerate([("autres médicaments", autres, GRIS_Q),
                                             ("essentiels (liste de l'UE)", crit, OUI_C)]):
            q1_, q2_, q3_ = np.percentile(serie, [25, 50, 75])
            fig.add_scatter(x=[q1_, q3_], y=[y0, y0], mode="lines", line=dict(color=transparence(c, 0.45), width=22),
                            hovertemplate=f"{nom} : la moitié entre {q1_:.0f} et {q3_:.0f} mois<extra></extra>",
                            showlegend=False)
            fig.add_scatter(x=[q2_], y=[y0], mode="markers+text", text=[f"<b>{q2_:.0f} mois</b>"],
                            textposition="top center", textfont=dict(size=20, color=c if y0 else "#b4bbc8"),
                            marker=dict(color=c if y0 else "#b4bbc8", size=20, line=dict(color=CARTE, width=3)),
                            hovertemplate=f"{nom} : médiane {q2_:.0f} mois<extra></extra>", showlegend=False)
        fig.add_annotation(xref="paper", yref="paper", x=1, y=1, yanchor="top", xanchor="right",
                           showarrow=False, text="point = médiane · barre = moitié centrale (Q1 – Q3)",
                           font=dict(size=12, color=GRIS))
        mise_en_page(fig, None, hovermode="closest",
                     xaxis=dict(title="mois où le médicament a eu une nouvelle pénurie (2019–2025)", rangemode="tozero"),
                     yaxis=dict(tickvals=[0, 1], ticktext=[f"autres<br>{len(autres)} médicaments",
                                f"<b>essentiels</b><br>{len(crit)} médicaments"], range=[-0.6, 1.6], showgrid=False,
                                tickfont=dict(size=14)),
                     margin=dict(l=10, r=10, t=10, b=10))
        ratio = crit.median() / max(autres.median(), 1)
        oui = crit.median() > autres.median() and pv < 0.05
        titre_vue(fig, f"Oui, {f2(ratio)} fois plus :" if oui else "Non :",
                  f"{crit.median():.0f} mois de pénurie contre {autres.median():.0f}", OUI_C if oui else NON_C)
        return fig, reponse(f"OUI, ×{f2(ratio)}" if oui else "NON", f"{crit.median():.0f} contre {autres.median():.0f}",
                            "mois avec une nouvelle pénurie (médiane) : médicaments essentiels pour l'UE contre les "
                            "autres.",
                            ["Comparaison des médianes de deux groupes par le ", terme("test de Mann-Whitney",
                             "Compare deux groupes sur les rangs, sans supposer de loi normale. p < 0,05 : la "
                             "différence n'est pas due au hasard."), f" : {ptxt(pv)}."],
                            "La liste vise justement les médicaments très utilisés, donc plus exposés.", question,
                            OUI_C if oui else NON_C)

    # laboratoires
    c = t.sort_values("valeur", ascending=False).reset_index(drop=True)
    tot = c["valeur"].sum()
    tete = c.head(10)
    noms = [court(n_, 30) for n_ in tete["nom"]] + [f"les {len(c) - 10} autres réunis"]
    parts = list(100 * tete["valeur"] / tot) + [100 * c["valeur"].iloc[10:].sum() / tot]
    couleurs = [OUI_C] * 10 + [GRIS_Q]
    fig = go.Figure(go.Bar(x=parts, y=noms, orientation="h", marker_color=couleurs, text=[pc(p_) for p_ in parts],
                           textposition="outside", textfont=dict(size=13, color=ENCRE), cliponaxis=False,
                           hovertemplate="%{y} : %{x:.1f} % des signalements<extra></extra>"))
    top10 = sum(parts[:10])
    fig.add_annotation(x=max(parts) * 0.55, y=4.5, text=f"<b>ensemble : {pc(top10)}</b>", showarrow=False,
                       font=dict(size=18, color=OUI_C))
    mise_en_page(fig, None, xaxis=dict(ticksuffix=" %", showgrid=False, title="part des signalements",
                                       range=[0, max(parts) * 1.15]),
                 yaxis=dict(autorange="reversed", tickfont=dict(size=12), showgrid=False), bargap=0.25,
                 margin=dict(l=10, r=10, t=10, b=10))
    titre_vue(fig, f"10 laboratoires sur {len(c)}", f"font {pc(top10)} des signalements")
    haut = c[c["valeur"] >= 3]
    lx = np.log10(np.arange(1, len(haut) + 1))
    pente, _ = np.polyfit(lx, np.log10(haut["valeur"]), 1)
    r2 = np.corrcoef(lx, np.log10(haut["valeur"]))[0, 1] ** 2
    return fig, reponse("QUELQUES-UNS", pc(top10), f"des signalements viennent de 10 laboratoires, sur {len(c)}.",
                        ["Classés du plus gros au plus petit, les laboratoires suivent une ", terme("loi de puissance",
                         "Quand le rang double, les signalements sont divisés par un facteur fixe : une droite en "
                         "échelle log-log (loi de Zipf)."), f" de pente {f2(pente)}, ",
                         terme("R²", "Qualité de l'ajustement de la droite (1 = parfait)."),
                         f" {r2:.2f}.".replace(".", ",", 1)],
                        "France seulement : signalements des laboratoires à l'ANSM.", question)


# ================================================================== 3. Évolution : avant, le choc, le nouveau niveau
# Chaque pays est rapporté à son propre rythme de 2021 (base 100) : on compare des évolutions, jamais des niveaux.
HIVER = (pd.Timestamp("2022-10-01"), pd.Timestamp("2023-03-01"))
APRES = [2023, 2024, 2025]
OBS_AN = FLUX[FLUX["ok"]].groupby(["pays", FLUX["mois"].dt.year]).size()          # mois observés par pays et année
BASE21 = FLUX[FLUX["ok"] & (FLUX["mois"].dt.year == 2021)].groupby("pays")["nouvelles"].mean()
BASE21 = BASE21[OBS_AN.reindex([(p, 2021) for p in BASE21.index]).fillna(0).values >= 11]
INDICE = FLUX[FLUX["pays"].isin(BASE21.index)].copy()
INDICE["i"] = INDICE["nouvelles"] / INDICE["pays"].map(BASE21) * 100
_CL = DEB.merge(OK_FLUX, on=["pays", "mois"])
CL_AN = _CL.groupby(["pays", "atc3", _CL["mois"].dt.year])["atc5"].nunique().rename("n").reset_index()
CL_AN = CL_AN.rename(columns={"mois": "annee"})
SANS_BASE = [p for p in PAYS if p not in BASE21.index]


def rythme(n, pays, annees):
    """Nouvelles pénuries par mois observé : somme sur les années choisies / mois observés ces années-là."""
    mois = sum(OBS_AN.get((pays, a), 0) for a in annees)
    return n / mois if mois else np.nan


def indices_annuels(pays, classe=None):
    """Indice annuel (2021 = 100) par pays, pour une classe ou pour tous les médicaments."""
    lignes = []
    for p in [x for x in BASE21.index if x in (pays or [])]:
        if classe is None:
            g = FLUX[(FLUX["pays"] == p) & FLUX["ok"]].groupby(FLUX["mois"].dt.year)["nouvelles"].sum()
        else:
            g = CL_AN[(CL_AN["pays"] == p) & (CL_AN["atc3"] == classe)].set_index("annee")["n"]
        if g.get(2021, 0) < (1 if classe is None else 6):   # trop peu de cas en 2021 : base trop fragile
            continue
        base = rythme(g.get(2021, 0), p, [2021])
        for a in ANNEES:
            if OBS_AN.get((p, a), 0):
                lignes.append((p, a, rythme(g.get(a, 0), p, [a]) / base * 100, OBS_AN.get((p, a), 0)))
    return pd.DataFrame(lignes, columns=["pays", "annee", "i", "mois"])


def classement_classes(pays):
    """Rythme 2023-2025 / rythme 2021, en cumulant les pays qui ont une base 2021."""
    pp = [p for p in BASE21.index if p in (pays or [])]
    d = CL_AN[CL_AN["pays"].isin(pp)]
    lignes = []
    for c, g in d.groupby("atc3"):
        n21 = g[g["annee"] == 2021].set_index("pays")["n"]
        if n21.sum() < 20:
            continue
        apres = g[g["annee"].isin(APRES)].groupby("pays")["n"].sum()
        avant = sum(rythme(n21.get(p, 0), p, [2021]) for p in pp)
        ensuite = sum(rythme(apres.get(p, 0), p, APRES) for p in pp if not np.isnan(rythme(0, p, APRES)))
        lignes.append((c, ensuite / avant, int(n21.sum())))
    t = pd.DataFrame(lignes, columns=["atc3", "r", "n21"])
    tous = (sum(rythme(FLUX[(FLUX["pays"] == p) & FLUX["ok"] & FLUX["mois"].dt.year.isin(APRES)]["nouvelles"].sum(), p, APRES)
                for p in pp if not np.isnan(rythme(0, p, APRES)))
            / sum(BASE21[p] for p in pp)) if pp else np.nan
    return t.sort_values("r", ascending=False), tous


SOUPLE = {"displayModeBar": False, "responsive": True}


# Figure de départ, en attendant le rappel : sans axes ni grille (sinon Plotly dessine un repère gris vide qui
# « flashe » au changement d'onglet). Son fond a une couleur témoin transparente, rgba(1,2,3,0), que le CSS
# repère pour garder le graphique invisible jusqu'à la vraie figure, qui apparaît alors en fondu.
FIGURE_ATTENTE = {"data": [], "layout": {"paper_bgcolor": "rgba(1,2,3,0)", "plot_bgcolor": "rgba(0,0,0,0)",
                                         "xaxis": {"visible": False}, "yaxis": {"visible": False},
                                         "margin": {"l": 0, "r": 0, "t": 0, "b": 0}}}


def graphe(i):
    """Graphique qui remplit sa carte (hauteur fixée par la grille CSS)."""
    return dcc.Graph(id=i, config=SOUPLE, className="graphe-souple", figure=FIGURE_ATTENTE)


# Mêmes médicaments : par pays et année complète, nouvelles pénuries (substance × mois de début) et substances touchées
_DA = DEB.merge(OK_FLUX, on=["pays", "mois"])
REVIENT = pd.DataFrame({"n": _DA.groupby(["pays", _DA["mois"].dt.year]).size(),
                        "s": _DA.groupby(["pays", _DA["mois"].dt.year])["atc5"].nunique()}).rename_axis(["pays", "annee"])
REVIENT = REVIENT.join(OBS_AN.rename("obs").rename_axis(["pays", "annee"])).reset_index()
REVIENT = REVIENT[(REVIENT["obs"] >= 11) & REVIENT["pays"].isin(BASE21.index)]
_b = REVIENT[REVIENT["annee"] == 2021].set_index("pays")
REVIENT["i_n"] = REVIENT["n"] / REVIENT["pays"].map(_b["n"]) * 100
REVIENT["i_s"] = REVIENT["s"] / REVIENT["pays"].map(_b["s"]) * 100
REVIENT["par_sub"] = REVIENT["n"] / REVIENT["s"]

# Vague de l'amoxicilline (J01CA04) : produits en pénurie chaque mois, mois fiables seulement
AMOX = "J01CA04"
MOIS_VAGUE = pd.date_range("2021-01-01", "2024-12-01", freq="MS")
# Formes orales seulement : la crise de 2022 touche les sirops et comprimés de ville ; les injectables d'hôpital
# (Clamoxyl IV en France) manquent régulièrement pour d'autres raisons. L'ANSM publie toutes les formes orales en une ligne.
INJECTABLE = r"inj|perf|infus|\biv\b|i\.v\."
_AM = EPI[(EPI["atc5"] == AMOX) & ~EPI["medicament"].str.contains(INJECTABLE, case=False, na=False)].assign(debut=lambda x: pd.to_datetime(x["debut"]), fin=lambda x: pd.to_datetime(x["fin"]))
VAGUE = {}
for _p in PAYS:
    _g = _AM[_AM["pays"] == _p]
    _v = pd.Series([((_g["debut"] <= m + pd.offsets.MonthEnd(0)) & ((_g["fin"] >= m) | _g["fin"].isna())).sum()
                    if fiable(_p, m) else np.nan for m in MOIS_VAGUE], MOIS_VAGUE, dtype=float)
    _w = _v["2022-01-01":"2023-12-01"]
    if _w.notna().sum() >= 12 and _w.max() > 0:
        _base = _v["2021-01-01":"2021-12-01"].mean()   # pas de vague si le pic ne dépasse pas 1,5 fois 2021
        _arr = None if _base == _base and _w.max() < 1.5 * _base else _w[_w >= 0.5 * _w.max()].index.min()
        VAGUE[_p] = (_v, _arr, _v.max())   # arrivée : premier mois à la moitié du pic
# La crise documentée est celle de l'hiver 2022-23 (HIVER). Un pays dont la hausse commence plus de 6 mois avant
# n'est pas « atteint par la vague » : en Slovaquie, 1 à 6 présentations manquent dès 2021, une hausse lente.
DEBUT_VAGUE = pd.Timestamp("2022-04-01")
PRECOCES = {p for p, (_, a, _h) in VAGUE.items() if a is not None and a < DEBUT_VAGUE}

SAISONS = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps",
           6: "été", 7: "été", 8: "été", 9: "automne", 10: "automne", 11: "automne"}
ORDRE_SAISONS = ["hiver", "printemps", "été", "automne"]
NB_CLASSES_VENTES_SAISON = 10     # classes les plus saisonnières parmi les 40 plus vendues


def part_saisons_penuries():
    """Part des débuts de pénurie par saison (6 pays aux séries complètes)."""
    d = DEB[DEB["pays"].isin(PAYS_COMPLETS)]
    return 100 * d["mois"].dt.month.map(SAISONS).value_counts(normalize=True)


def fig_saisons_classes():
    """Ventes par saison et par classe : chaque mois est comparé à la moyenne glissante de 12 mois de sa classe (la
    tendance est retirée), puis moyenné par saison. 100 = pas d'effet de saison."""
    c = CONSO_M[CONSO_M["mois"].between("2019-01-01", "2025-12-01")].assign(atc3=lambda x: x["atc5"].str[:3])
    m = c.groupby(["atc3", "mois"])["boites"].sum().unstack(0)
    m = m[m.sum().sort_values(ascending=False).head(40).index]
    rapport = (m / m.rolling(12, center=True, min_periods=12).mean()).dropna(how="all")
    indice = 100 * rapport.groupby(rapport.index.month.map(SAISONS)).mean().reindex(ORDRE_SAISONS).T
    indice = indice.loc[(indice.max(axis=1) - indice.min(axis=1)).sort_values(ascending=False).head(NB_CLASSES_VENTES_SAISON).index]
    indice = indice.loc[indice["hiver"].sort_values(ascending=False).index]
    noms = [f"{k} {LIB3.get(k, k)}" for k in indice.index]
    fig = go.Figure(go.Heatmap(z=indice.to_numpy(), x=ORDRE_SAISONS, y=noms, zmin=70, zmax=130, xgap=2, ygap=2, showscale=False,
                               text=indice.round(0).astype(int).to_numpy(), texttemplate="%{text}", textfont=dict(size=12, color=ENCRE),
                               colorscale=[[0, "#4a7be0"], [0.5, "#262b36"], [1, "#ff7a5c"]],
                               hovertemplate="%{y}<br>%{x} : indice %{z:.0f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickmode="array", tickvals=noms, ticktext=noms, tickfont=dict(size=11))
    fig.update_xaxes(showgrid=False, side="top")
    mise_en_page(fig, None, margin=dict(l=10, r=10, t=4, b=4))
    top = indice.index[0]
    pen = part_saisons_penuries()
    phrase = [html.B(f"{LIB3.get(top, top)} : " + f"{indice.loc[top, 'hiver'] - 100:+.0f}".replace("-", "−") + " % en hiver"),
              f" · les débuts de pénurie, eux, restent à {dec(pen.min(), 1)}-{dec(pen.max(), 1)} % par saison"]
    return fig, phrase


AMOXICILLINE = "J01CA04"


def fig_amoxicilline_lien():
    """Amoxicilline : ventes françaises (haut) et nombre de pays en nouvelle pénurie chaque mois (bas), même échelle de temps."""
    mois = pd.date_range("2021-07-01", "2024-06-01", freq="MS")
    ventes = CONSO_M[CONSO_M["atc5"] == AMOXICILLINE].set_index("mois")["boites"].reindex(mois)
    d = DEB[(DEB["atc5"] == AMOXICILLINE) & DEB["pays"].isin(PAYS_COMPLETS)]
    pays = d.groupby("mois")["pays"].nunique().reindex(mois, fill_value=0)
    saut = pd.Timestamp("2022-10-01")   # le mois où les ventes bondissent
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.22)
    fig.add_scatter(x=mois, y=ventes.rolling(3, center=True, min_periods=2).mean(), mode="lines", row=1, col=1,
                    line=dict(color=ACCENT, width=3, shape="spline", smoothing=1.0), fill="tozeroy",
                    fillcolor="rgba(91,139,236,.12)", hovertemplate="%{x|%m/%Y} : %{y:,.0f} boîtes<extra></extra>")
    fig.add_bar(x=mois, y=pays, row=2, col=1, marker_color="#e0705f",
                hovertemplate="%{x|%m/%Y} : %{y} pays en nouvelle pénurie<extra></extra>")
    for ligne, ref in ((1, "y domain"), (2, "y2 domain")):
        fig.add_vrect(x0=HIVER[0] - pd.Timedelta(days=15), x1=HIVER[1] + pd.Timedelta(days=15), fillcolor="#c98a5e",
                      opacity=0.12, line_width=0, row=ligne, col=1)
        fig.add_shape(type="line", x0=saut, x1=saut, y0=0, y1=1, xref="x", yref=ref, line=dict(color=ENCRE, width=1.2, dash="dot"))
    # Le titre de chaque panneau est écrit dans le graphique : on sait tout de suite ce qu'on regarde
    for xref, yref, texte in (("x", "y domain", "<b>Ventes en France</b> (boîtes par mois)"),
                              ("x2", "y2 domain", "<b>Pays avec une nouvelle pénurie</b> (sur 6)")):
        fig.add_annotation(x=mois[0], y=1.04, xref=xref, yref=yref, text=texte, showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(color=ENCRE, size=12.5))
    fig.add_annotation(x=saut, y=0.02, xref="x", yref="y domain", text="oct. 2022", showarrow=False, xanchor="right",
                       xshift=-5, yanchor="bottom", font=dict(color=ENCRE, size=12))
    fig.update_yaxes(rangemode="tozero", tickformat="~s", row=1, col=1)
    fig.update_yaxes(rangemode="tozero", dtick=2, row=2, col=1)
    mise_en_page(fig, None, margin=dict(l=10, r=10, t=22, b=10), showlegend=False, bargap=0.25, hovermode="x")
    avant = ventes["2022-01-01":"2022-09-01"].mean()
    apres = ventes["2022-10-01":"2022-12-01"].mean()
    p_avant = pays["2022-01-01":"2022-09-01"].mean()
    p_apres = pays["2022-12-01":"2023-06-01"].mean()
    phrase = [html.B(f"Ventes +{100 * (apres / avant - 1):.0f} %"), f" dès oct. 2022 · pays touchés par mois : "
              f"{dec(p_avant, 0)} avant, {dec(p_apres, 0)} après"]
    return fig, phrase


def vue_evolution():
    """Rangée 1 : le marché (ventes par saison). Rangée 2 : le récit des pénuries (base 100) et les mêmes médicaments qui reviennent. Rangée 3 : la demande d'amoxicilline et la vague qui traverse l'Europe."""
    return html.Div([
        case("Le marché est-il saisonnier ? (ventes)", [
            graphe_fixe("saisons-classes", fig_saisons_classes()[0])],
             classe="c-chaleur", filtres="fixe",
             aide="Ventes de boîtes en France. 100 = pas d'effet de saison ; rouge = plus de ventes, bleu = moins. Hiver = déc.-fév."),
        case("Les pénuries ont décollé en 2022", [
            html.P(id="lecture-indice", className="lecture"), graphe("indice"),
            ],
             classe="c-indice", filtres="pp",
             aide="Indice 2021 = 100 : 150 = 50 % de nouvelles pénuries en plus qu'en 2021. Trait blanc : pays médian ; bande bleue : la moitié des pays ; bande orange : hiver 2022-23."
                  + (f" Sans base 2021 : {', '.join(NOMS[p] for p in SANS_BASE)}." if SANS_BASE else "")),
        case("Ce sont surtout les mêmes médicaments qui reviennent", [
            html.P(id="lecture-revient", className="lecture"), graphe("revient"),
            ],
             classe="c-revient", filtres="p", aide="Indice 2021 = 100. L'écart entre les deux courbes = des substances qui manquent plusieurs fois."),
        case("Amoxicilline : les ventes bondissent, les pénuries suivent", [
            html.P(fig_amoxicilline_lien()[1], className="histoire"), graphe_fixe("amox-lien", fig_amoxicilline_lien()[0])],
             classe="c-lien", filtres="fixe",
             aide="Haut : boîtes d'amoxicilline vendues en France chaque mois. Bas : nombre de pays (sur 6) où une nouvelle pénurie d'amoxicilline commence ce mois-là. Les ventes bondissent en octobre 2022 (ligne pointillée), puis plus de pays manquent. Bande orange : hiver 2022-23. C'est une exception : sur l'ensemble des médicaments, le lien ventes-pénuries est faible."),
        case("Les pénuries voyagent : l'amoxicilline a traversé l'Europe en un an", [
            html.P(id="lecture-vague", className="lecture"), graphe("vague"),
            ],
             classe="c-vague", filtres="p", aide="Une ligne par pays, du premier au dernier touché. Case colorée : mois où la moitié des présentations manque. Point blanc : arrivée de la vague. L'ordre n'est pas une preuve de contagion : la demande a monté partout le même hiver."),
    ], className="ecran evolution")


@app.callback(Output("revient", "figure"), Output("lecture-revient", "children"), Input("pays", "value"))
def fig_revient(pays):
    d = REVIENT[REVIENT["pays"].isin(pays or [])]
    fig = go.Figure()
    if d.empty:
        return fig, "Aucun pays avec une base 2021 dans la sélection."
    m = d.groupby("annee").agg(i_n=("i_n", "median"), i_s=("i_s", "median"), r=("par_sub", "median"),
                               k=("pays", "size")).reset_index()
    fig.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"))
    fig.add_scatter(x=m["annee"], y=m["i_s"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=m["annee"], y=m["i_n"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor=transparence(ACCENT, 0.14), name="écart = récidives", legendrank=3, hoverinfo="skip")
    for col, nom, coul, larg in [("i_s", "Substances touchées", "#b4bbc8", 2), ("i_n", "Nouvelles pénuries", ACCENT, 3)]:
        fig.add_scatter(x=m["annee"], y=m[col], mode="lines+markers+text", name=nom, line=dict(color=coul, width=larg),
                        marker=dict(size=7), text=[f"{v:.0f}" for v in m[col]],
                        textposition="top center" if col == "i_n" else "bottom center",
                        textfont=dict(color=coul if col == "i_s" else ENCRE, size=12), customdata=m["k"],
                        cliponaxis=False,
                        hovertemplate=f"{nom}<br>%{{x}} : indice %{{y:.0f}} (médiane de %{{customdata}} pays)<extra></extra>")
    mise_en_page(fig, None, xaxis=dict(tickmode="array", tickvals=list(m["annee"]), tickformat="d"),
                 yaxis=dict(title="indice (2021 = 100)", rangemode="tozero"),
                 legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"), margin=dict(l=10, r=10, t=24, b=10))
    r = m.set_index("annee")
    if 2021 not in r.index or 2023 not in r.index:
        return fig, "Il faut 2021 et 2023 complets pour comparer."
    lecture = ["2021 → 2023 : pénuries ", html.B(f"+{r.loc[2023, 'i_n'] - 100:.0f} %"),
               f" · substances +{r.loc[2023, 'i_s'] - 100:.0f} %"]
    return fig, lecture


@app.callback(Output("vague", "figure"), Output("lecture-vague", "children"), Input("pays", "value"))
def fig_vague(pays):
    choisis = [p for p in VAGUE if p in (pays or [])]
    rangs = sorted([p for p in choisis if VAGUE[p][1] is not None], key=lambda p: VAGUE[p][1])
    calmes = [p for p in choisis if VAGUE[p][1] is None]
    rangs_arr = rangs   # tous les pays ont leur point d'arrivée, la Slovaquie (hausse plus lente, dès début 2022) comprise
    fig = go.Figure()
    fig.add_vrect(x0=HIVER[0] - pd.Timedelta(days=15), x1=HIVER[1] + pd.Timedelta(days=15), fillcolor="#c98a5e",
                  opacity=0.12, line_width=0)
    rang_y = {p: len(rangs) - 1 - k for k, p in enumerate(rangs)}   # premier pays touché en haut
    for p in rangs:
        v, _, haut = VAGUE[p]
        fort = [None if np.isnan(x) else int(x >= 0.5 * haut) for x in v.values]
        fig.add_heatmap(x=list(v.index), y=[rang_y[p]], z=[fort], zmin=0, zmax=1, showscale=False, xgap=2, ygap=8,
                        colorscale=[[0, "#3a3f4a"], [0.5, "#3a3f4a"], [0.5, COULEURS[p]], [1, COULEURS[p]]],
                        customdata=[[None if np.isnan(x) else int(x) for x in v.values]],
                        hovertemplate=f"{NOMS[p]} %{{x|%m/%Y}} : %{{customdata}} présentations d'amoxicilline en pénurie<extra></extra>")
    arr = [(VAGUE[p][1], NOMS[p]) for p in rangs_arr]
    if arr:
        fig.add_scatter(x=[a for a, _ in arr], y=[rang_y[p] for p in rangs_arr], mode="lines+markers+text", showlegend=False,
                        line=dict(color=ENCRE, width=1.5, dash="dot"),
                        marker=dict(color="#ffffff", size=11, line=dict(color=CARTE, width=2)),
                        text=[f"<b>{i + 1}. {a:%m/%y}</b>" for i, (a, _) in enumerate(arr)], textposition="middle right",
                        textfont=dict(color="#ffffff", size=12, shadow=f"0 0 3px {CARTE}, 0 0 5px {CARTE}"),
                        hoverinfo="skip")
    mise_en_page(fig, None, xaxis=dict(showgrid=False, dtick="M6", tickformat="%m/%Y"),
                 yaxis=dict(tickmode="array", tickvals=list(rang_y.values()), ticktext=[NOMS[p] for p in rang_y],
                            showgrid=False, zeroline=False, automargin=True),
                 margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    if len(arr) < 2:
        return fig, "Pas assez de pays observés pour suivre la vague."
    mois = (arr[-1][0].year - arr[0][0].year) * 12 + arr[-1][0].month - arr[0][0].month
    lecture = [html.B(f"{len(arr)} pays en {mois} mois"), f" · {arr[0][1]} {arr[0][0]:%m/%y} → {arr[-1][1]} "
               f"{arr[-1][0]:%m/%y}"]
    if calmes:
        lecture.append(f" · {' et '.join(NOMS[p] for p in calmes)} : pas de vague")
    return fig, lecture


MOIS_NOMS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


FENETRE_MEDIANE = 5   # mois de la moyenne glissante centrée sur la médiane des pays (déjà lissés sur 3 mois)


@app.callback(Output("indice", "figure"), Output("lecture-indice", "children"), Input("debut", "value"),
              Input("fin", "value"), Input("pays", "value"), Input("pays-actif", "data"))
def fig_indice(debut, fin, pays, actif):
    """Indice 2021 = 100 : médiane des pays lissée, ses valeurs brutes en points, la moitié centrale des pays en bande."""
    d = dans(INDICE, debut, fin, pays)
    fig = go.Figure()
    actif = actif if actif in BASE21.index else None
    d = d.assign(l=d.groupby("pays")["i"].transform(lissage))
    lisse = d.dropna(subset=["l"])
    if actif is None and len(lisse):
        # Sans pays en avant : la moitié centrale des pays en bande, la médiane lissée en trait,
        # la médiane brute de chaque mois en points (rien n'est perdu au lissage)
        q = lisse.groupby("mois")["l"].quantile([0.25, 0.75]).unstack().rolling(FENETRE_MEDIANE, center=True,
                                                                                    min_periods=2).mean()
        fig.add_scatter(x=q.index, y=q[0.75], mode="lines", line=dict(width=0, shape="spline"), showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=q.index, y=q[0.25], mode="lines", line=dict(width=0, shape="spline"), fill="tonexty",
                        fillcolor=transparence(ACCENT, 0.26), name="moitié des pays", hoverinfo="skip")
        brut = d.dropna(subset=["i"]).groupby("mois")["i"].median()
        fig.add_scatter(x=brut.index, y=brut.values, mode="markers", name="valeur du mois",
                        marker=dict(size=4, color=GRADUATION, opacity=0.55),
                        hovertemplate="Mois (brut) : %{y:.0f}<extra></extra>")
    fins = []
    # Sans pays en avant, la bande et la médiane remplacent les sept courbes (illisibles superposées)
    suivis = [x for x in BASE21.index if x in (pays or []) and x != actif] + ([actif] if actif in (pays or []) else [])
    for p in suivis if actif else []:
        g = d[d["pays"] == p].sort_values("mois")
        if g["l"].notna().sum() == 0:
            continue
        mis = p == actif
        fig.add_scatter(x=g["mois"], y=g["l"], mode="lines", name=NOMS[p], opacity=1 if mis else 0.22,
                        line=dict(color=COULEURS[p], width=3 if mis else 1.5, shape="spline"),
                        legendrank=PAYS.index(p), hovertemplate=f"{NOMS[p]} : %{{y:.0f}}<extra></extra>")
        reste = g.dropna(subset=["l"])
        fins.append((p, reste["mois"].iloc[-1], reste["l"].iloc[-1]))
    if actif is None and len(lisse):
        med = lisse.groupby("mois")["l"].median().rolling(FENETRE_MEDIANE, center=True, min_periods=2).mean()
        fig.add_scatter(x=med.index, y=med.values, mode="lines", name="pays médian, lissé", legendrank=-1,
                        line=dict(color=ENCRE, width=3.5, shape="spline"),
                        hovertemplate="Pays médian, lissé : %{y:.0f}<extra></extra>")
        fig.add_annotation(x=med.index[-1], y=med.iloc[-1], text="<b>pays médian</b>", showarrow=False,
                           xanchor="left", xshift=6, font=dict(color=ENCRE, size=12))
    etiquettes_fin(fig, fins, actif)
    fig.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"))
    fig.add_annotation(xref="paper", x=1, y=100, text="niveau 2021", showarrow=False, xanchor="left", yanchor="top",
                       xshift=4, font=dict(color=GRIS, size=12))
    fig.add_vrect(x0=HIVER[0], x1=HIVER[1] + pd.offsets.MonthEnd(0), fillcolor="#c98a5e", opacity=0.16, line_width=0)
    for x, texte in [(pd.Timestamp("2020-06-01"), "Avant : autour de 100"), (pd.Timestamp("2023-01-01"), "Le choc"),
                     (pd.Timestamp("2025-01-01"), "Un nouveau niveau")]:
        if d["mois"].min() <= x <= d["mois"].max():
            fig.add_annotation(x=x, yref="paper", y=1, text=texte, showarrow=False, yanchor="top",
                               font=dict(color=GRIS, size=12))
    mise_en_page(fig, None, hovermode="x unified", margin=dict(l=10, r=90, t=10, b=52),
                 yaxis=dict(title="indice (2021 = 100)", rangemode="tozero"),
                 legend=dict(orientation="h", yref="container", y=0, x=0, yanchor="bottom", font=dict(size=12)))
    an = indices_annuels(pays)
    der = an[an["annee"] == an["annee"].max()] if len(an) else an
    if der.empty:
        return fig, "Aucun pays avec une base 2021 dans la sélection."
    pics = lisse.loc[lisse.groupby("pays")["l"].idxmax()]
    lecture = [f"Pic {pics['mois'].min():%m/%y} – {pics['mois'].max():%m/%y} · {int(der['annee'].iloc[0])} : ",
               html.B(f"+{der['i'].median() - 100:.0f} %"), " vs 2021 (pays médian)"]
    return fig, lecture


@app.callback(Output("tableau-indices", "children"), Output("lecture-indices-an", "children"), Input("pays", "value"))
def tableau_indices(pays):
    an = indices_annuels(pays)
    if an.empty:
        return [], "Aucun pays avec une base 2021 dans la sélection."
    haut = an["i"].max()
    cases = [html.Div()] + [html.Div(str(a), className="entete-annee") for a in ANNEES]
    for p in [x for x in PAYS if x in set(an["pays"])]:
        g = an[an["pays"] == p].set_index("annee")
        cases.append(html.Div([pastille(p), " ", NOMS[p]], className="nom-pays"))
        for a in ANNEES:
            if a not in g.index:
                cases.append(html.Div("—", className="case-annee vide"))
                continue
            i, mois = g.loc[a, "i"], int(g.loc[a, "mois"])
            partiel = mois < 11
            alpha = 0.16 if partiel else 0.14 + 0.76 * max(i - 60, 0) / max(haut - 60, 1)
            cases.append(html.Div([f"{i:.0f}"] + ([html.Small(f"{mois} mois")] if partiel else []),
                                  className="case-annee" + (" base" if a == 2021 else ""),
                                  style={"background": transparence(COULEURS[p], round(min(alpha, 0.9), 2))},
                                  title=f"{NOMS[p]} {a} : indice {i:.0f} (2021 = 100), {mois} mois observés"))
    der = an[an["annee"] == 2024]
    sous = der[der["i"] <= 100]
    lecture = (["En 2024, ", html.B("aucun pays"), " n'est revenu à son niveau de 2021."] if len(der) and sous.empty
               else "Lecture : 150 = 50 % de nouvelles pénuries de plus par mois qu'en 2021.")
    return cases, lecture


# ================================================================== 4. Relations (deux variables, puis plusieurs)
OPTIONS_VARS = [{"label": v, "value": k} for k, v in VARS_SUBST.items()]
CAUSES = ["Production / qualité", "Distribution / capacité", "Demande en hausse", "Arrêt / raison commerciale",
          "Réglementaire / sécurité", "Autre", "Non renseignée"]
CRIT = "#d9776a"
CAUSES_COURTES = {"Production / qualité": "Production", "Distribution / capacité": "Distribution",
                  "Demande en hausse": "Demande", "Arrêt / raison commerciale": "Arrêt<br>commercial",
                  "Réglementaire / sécurité": "Régle-<br>mentaire", "Autre": "Autre", "Non renseignée": "Non<br>renseignée"}


RECHERCHE = json.loads((DONNEES / "recherche.json").read_text(encoding="utf-8"))


def pct(x, d=1):
    return f"{100 * x:.{d}f} %".replace(".", ",")


def vue_relations():
    """Rangée 1 : entre pays, et cause → durée. Rangée 2 : deux résultats de recherche (substituts, laboratoire).
    Rangée 3 : explorer deux variables au choix."""
    return html.Div([
        case("Les pays manquent ensemble des mêmes médicaments", html.Div([
            graphe("copenurie"),
            html.Div(id="lecture-copen", className="texte-carte")],
            className="carte-liens"), classe="c-copen", filtres="p", aide="Plus l'arc est épais, plus deux pays manquent des mêmes substances la même année. ×2 = deux fois plus souvent que le hasard ; ×1 = aucun lien."),
        case("Durée selon la cause", [html.P(id="lecture-cause", className="lecture"), graphe("violons-cause")], classe="c-cause", filtres="pp", aide="4 pays publient une cause. Point : durée médiane. Trait épais : la moitié centrale des pénuries. Trait fin : 8 pénuries sur 10."),
        case("Un médicament qui manque fait-il manquer ses remplaçants ?", [
            html.P(id="lecture-substituts", className="lecture"), graphe("substituts"),
            ], classe="c-subst", filtres="fixe", aide="Pour 100 mois, combien de fois un médicament de remplacement manque-t-il ? Gris : un mois normal ; bleu : le mois où le médicament d'origine manque. L'écart est petit mais réel (il ne peut pas venir du hasard)."),
        case("Un laboratoire qui signale une pénurie en signale d'autres", [
            html.P(id="lecture-labo", className="lecture"), graphe("cascade-labo"),
            ], classe="c-labo", filtres="fixe", aide="France, 2021-2024. Après un signalement, probabilité que le même laboratoire en fasse un autre dans les 3 mois. Souvent une cause commune (usine, principe actif)."),
        case("Explorer deux variables", [
            html.Div([html.Div(graphe("nuage-xy"), className="demi"),
                      html.Div([html.Div(id="badges-xy", className="stats"), html.P(id="lecture-xy", className="lecture")], className="demi texte-cote")],
                     className="deux-graphes deux-8-4"),
        ], droite=html.Div([
            html.Div([html.Span("x", className="etiq"), dcc.Dropdown(OPTIONS_VARS, "boites_2024", id="var-x",
                                                                     clearable=False)], className="menu-court"),
            html.Div([html.Span("y", className="etiq"), dcc.Dropdown(OPTIONS_VARS, "nb_signalements", id="var-y",
                                                                     clearable=False)], className="menu-court"),
            html.Div([html.Span("à égalité de", className="etiq"), dcc.Dropdown(OPTIONS_VARS, "nb_presentations",
                                                                                id="var-z", clearable=False)],
                     className="menu-court"),
            dcc.RadioItems([{"label": " points", "value": "points"}, {"label": " densité", "value": "densite"}],
                           "points", id="mode-xy", inline=True, className="radio-echelle"),
        ], className="controles-explorer"), classe="c-plein", filtres="fixe", aide="Un point = une substance ; rouge = atypique. « x ↑ y ↑ » : quand x monte, y monte aussi. Un lien n'est pas une cause. « À égalité de » retire l'effet d'une troisième variable."),
    ], className="ecran relations")


def copenurie(pays):
    """Lift annuel pays × pays : P(B a une pénurie de s l'année a | A en a une) / P(B en a une), années complètes."""
    d = DEB.merge(OK_FLUX, on=["pays", "mois"])
    d = d[d["pays"].isin(pays)]
    univers = d["atc5"].nunique()
    sets = d.groupby(["pays", d["mois"].dt.year])["atc5"].apply(set).to_dict()
    complets = {p: {a for (q, a), n in OBS_AN.items() if q == p and n >= 11} for p in pays}
    lift = pd.DataFrame(np.nan, index=pays, columns=pays)
    for A in pays:
        for B in pays:
            ans = sorted(complets[A] & complets[B]) if A != B else []
            na = nb = nab = 0
            for an in ans:
                sa, sb = sets.get((A, an), set()), sets.get((B, an), set())
                na, nb, nab = na + len(sa), nb + len(sb), nab + len(sa & sb)
            if na and nb:
                lift.loc[A, B] = (nab / na) / (nb / (univers * len(ans)))
    return lift


@app.callback(Output("copenurie", "figure"), Output("lecture-copen", "children"), Input("pays", "value"))
def fig_copenurie(pays):
    """Carte des liens : un arc par paire de pays, d'autant plus épais et clair que la co-pénurie est forte."""
    pays = [p for p in PAYS if p in (pays or [])]
    if len(pays) < 2:
        return go.Figure(), "Choisissez au moins deux pays."
    L = copenurie(pays)
    paires = {}
    for A in pays:
        for B in pays:
            if A < B and not (np.isnan(L.loc[A, B]) or np.isnan(L.loc[B, A])):
                paires[(A, B)] = (L.loc[A, B] + L.loc[B, A]) / 2   # lien symétrique : moyenne des deux sens
    fig = go.Figure()
    for p in pays:
        fig.add_choropleth(locations=[ISO3[p]], z=[1], showscale=False, colorscale=[[0, "#3a3f4a"], [1, "#3a3f4a"]],
                           marker_line_color=CARTE, marker_line_width=1, hoverinfo="skip")
    if paires:
        lo, hi = min(paires.values()), max(paires.values())
        for (A, B), v in sorted(paires.items(), key=lambda t: t[1]):
            f = (v - lo) / (hi - lo) if hi > lo else 1
            fig.add_scattergeo(lon=[CENTRES[A][0], CENTRES[B][0]], lat=[CENTRES[A][1], CENTRES[B][1]], mode="lines",
                               line=dict(width=1 + 9 * f ** 1.5, color=transparence(ACCENT, round(0.15 + 0.85 * f, 2))),
                               hoverinfo="skip", showlegend=False)
            fig.add_scattergeo(lon=[(CENTRES[A][0] + CENTRES[B][0]) / 2], lat=[(CENTRES[A][1] + CENTRES[B][1]) / 2],
                               mode="markers+text" if f > 0.8 else "markers", marker=dict(size=10, opacity=0),
                               text=[f"×{v:.1f}".replace(".", ",")], textfont=dict(color=ENCRE, size=13),
                               hovertemplate=f"{NOMS[A]} – {NOMS[B]} : ×{v:.2f}<extra></extra>", showlegend=False)
    fig.add_scattergeo(lon=[CENTRES[p][0] for p in pays], lat=[CENTRES[p][1] for p in pays], mode="markers+text",
                       marker=dict(size=13, color=[COULEURS[p] for p in pays], line=dict(color=CARTE, width=2)),
                       text=pays, textposition="top center", textfont=dict(color=ENCRE, size=12),
                       hovertext=[NOMS[p] for p in pays], hoverinfo="text", showlegend=False)
    fig.update_geos(scope="europe", projection_type="natural earth", showcountries=True, countrycolor=CARTE,
                    showland=True, landcolor=TERRE, showframe=False, showcoastlines=False,
                    lataxis_range=[41.5, 65.5], lonaxis_range=[-1, 23], bgcolor="rgba(0,0,0,0)", showocean=False,
                    showlakes=False)
    mise_en_page(fig, None, margin=dict(l=0, r=0, t=0, b=0))
    if not paires:
        return fig, "Pas d'années complètes communes."
    tri = sorted(paires.items(), key=lambda t: -t[1])
    return fig, tableau_lifts(tri)


NB_PAIRES_TABLEAU = 6


def tableau_lifts(tri):
    """Les paires les plus liées : coefficient (lift) et barre proportionnelle, ×1 = hasard."""
    haut = tri[0][1]
    lignes = [html.Tr([html.Td(f"{NOMS[A]} – {NOMS[B]}", className="nom-colonne"),
                       html.Td(html.Div(html.Div(style={"width": f"{100 * v / haut:.0f}%"}, className="barre-pleine"),
                                        className="barre")),
                       html.Td(f"×{dec(v)}", className="nombre")]) for (A, B), v in tri[:NB_PAIRES_TABLEAU]]
    return html.Div([html.Table(html.Tbody(lignes), className="tableau profil tableau-lifts"),
                     html.Div("Lift : ×1 = autant que le hasard, ×2 = deux fois plus souvent", className="note-lifts")])


@app.callback(Output("substituts", "figure"), Output("lecture-substituts", "children"), Input("onglet", "value"))
def fig_substituts(_):
    """Pour 100 mois : combien de fois un remplaçant manque-t-il, un mois normal puis le mois où le médicament manque ?"""
    sources = RECHERCHE["diffusion"][:2]   # alertes et ruptures, puis ruptures confirmées seulement
    noms = {"data.ansm, toutes déclarations": "Alertes et ruptures", "data.ansm, ruptures avérées": "Ruptures confirmées"}
    lignes = [noms.get(s["source"], s["source"]) for s in sources][::-1]
    normal = [100 * s["risque_temoin"] for s in sources][::-1]
    manque = [100 * s["risque_evenement"] for s in sources][::-1]
    fig = go.Figure()
    fig.add_bar(y=lignes, x=normal, orientation="h", name="un mois normal", marker_color="#b4bbc8", width=0.34,
                text=[f"{v:.0f} sur 100" for v in normal], textposition="outside", textfont=dict(color=ENCRE, size=12.5),
                cliponaxis=False, hovertemplate="%{y} · mois normal : %{x:.1f} sur 100<extra></extra>")
    fig.add_bar(y=lignes, x=manque, orientation="h", name="le mois où le médicament manque", marker_color=ACCENT,
                width=0.34, text=[f"<b>{v:.0f} sur 100</b>" for v in manque], textposition="outside",
                textfont=dict(color=ENCRE, size=12.5), cliponaxis=False,
                hovertemplate="%{y} · mois de la pénurie : %{x:.1f} sur 100<extra></extra>")
    mise_en_page(fig, None, hovermode="closest", barmode="group", bargap=0.35, bargroupgap=0.08,
                 xaxis=dict(showticklabels=False, showgrid=False, range=[0, max(manque) * 1.5]),
                 yaxis=dict(showgrid=False, automargin=True),
                 legend=dict(orientation="h", yref="paper", y=1.0, yanchor="bottom", x=0, font=dict(size=12.5), traceorder="normal"),
                 margin=dict(l=10, r=10, t=30, b=6))
    s = sources[0]
    lecture = [html.B("Oui, mais à peine : "),
               f"un remplaçant manque {100 * s['risque_evenement']:.0f} mois sur 100 quand le médicament manque, "
               f"contre {100 * s['risque_temoin']:.0f} sur 100 en temps normal."]
    return fig, lecture


@app.callback(Output("cascade-labo", "figure"), Output("lecture-labo", "children"), Input("onglet", "value"))
def fig_cascade(_):
    c = RECHERCHE["cascade"]
    lignes = [("Même substance", c["taux_si_meme_atc"]), ("Même sous-classe (ATC4)", c["taux_si_meme_atc4"]),
              ("Même forme", c["taux_si_meme_forme"]), ("Tous ses autres médicaments", c["taux"]),
              ("Autre substance", c["taux_sinon"])][::-1]
    fig = go.Figure(go.Bar(
        x=[100 * v for _, v in lignes], y=[n for n, _ in lignes], orientation="h", width=0.6,
        marker_color=[ACCENT if n == "Même substance" else ("#b4bbc8" if n == "Tous ses autres médicaments" else NEUTRE)
                      for n, _ in lignes],
        text=[pct(v) for _, v in lignes], textposition="outside", textfont=dict(color=ENCRE, size=12), cliponaxis=False,
        hovertemplate="%{y} : %{x:.1f} %<extra></extra>"))
    mise_en_page(fig, None, xaxis=dict(showticklabels=False, showgrid=False, rangemode="tozero"),
                 yaxis=dict(automargin=True, tickmode="array", tickvals=[n for n, _ in lignes]),
                 margin=dict(l=10, r=50, t=4, b=4), showlegend=False)
    r = c["taux_si_meme_atc"] / c["taux_sinon"]
    lecture = ["Même substance : ", html.B(f"×{r:.0f}"), " de risque"]
    return fig, lecture


def transforme(col, v):
    return np.log10(v + 1) if col != "boites_2024" else np.log10(v.clip(lower=1))


MAX_GRADUATIONS = 8


def compact(n):
    """1 000 000 → « 1 M », 30 000 → « 30 k » : des graduations courtes."""
    for seuil, suffixe in ((1_000_000, " M"), (1_000, " k")):
        if n >= seuil:
            return f"{n // seuil:.0f}{suffixe}"
    return fmt(n)


def graduations(col, lv):
    """Graduations lisibles (valeurs réelles) pour un axe passé au log, avec ou sans décalage de 1."""
    decal = 0 if col == "boites_2024" else 1
    reels = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000,
             10_000_000, 30_000_000, 100_000_000, 300_000_000]
    reels = [r for r in reels if r + decal > 0 and np.log10(r + decal) <= lv.max() + 0.3]
    if len(reels) > MAX_GRADUATIONS:   # axe très étendu : une graduation par puissance de 10, sinon elles se chevauchent
        reels = [r for r in reels if str(r).startswith(("0", "1"))]
    return [np.log10(r + decal) for r in reels], [compact(r) for r in reels]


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
        fig.add_scatter(x=lx, y=ly, mode="markers", marker=dict(color="#b4bbc8", size=3, opacity=0.25), hoverinfo="skip")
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
    mise_en_page(fig, None, xaxis=dict(title=VARS_SUBST[vx] + " (log)", gridcolor=GRILLE_C, tickvals=gx[0], ticktext=gx[1]),
                 yaxis=dict(title=COURTS[vy].capitalize() + " (log)", gridcolor=GRILLE_C, tickvals=gy[0],
                            ticktext=gy[1]))
    p_brut = pearsonr(t[vx], t[vy])[0]
    p_log = pearsonr(lx, ly)[0]
    s_ = spearmanr(t[vx], t[vy])[0]
    s_adj = np.corrcoef(residus_rangs(t[vx], t[vz]), residus_rangs(t[vy], t[vz]))[0, 1] if vz not in (vx, vy) else np.nan
    force = lambda r: ("nul" if abs(r) < 0.1 else "faible" if abs(r) < 0.3 else "moyen" if abs(r) < 0.5 else "fort")
    tiers = VARS_SUBST[vz].split(" (")[0].lower()
    badges = stats_ligne([
        (fmt(len(t)), "substances"),
        (dec(s_, 2), terme("Spearman", "Corrélation de rangs : compare seulement l'ordre des valeurs. Résiste aux "
                                        "valeurs extrêmes et aux liens courbes. Entre −1 et 1.")),
        (f"{dec(p_brut, 2)} → {dec(p_log, 2)}", terme("Pearson brut → log", "Corrélation linéaire, sur les valeurs brutes puis "
                                                                  "après passage au log. Très sensible aux valeurs extrêmes.")),
        ("—" if np.isnan(s_adj) else dec(s_adj, 2),
         terme("Spearman partiel", f"La même corrélation de rangs, une fois retiré l'effet de « {tiers} » : "
                                   "le lien qui reste à cette troisième variable égale."))])
    lecture = [html.B(f"Lien {force(s_)}"), " · " + ("x ↑ y ↑" if s_ > 0.1 else "x ↑ y ↓" if s_ < -0.1
                                                     else "pas de tendance")]
    # Les coefficients sont dans les statistiques au-dessus ; le partiel dit si le lien passe par la 3e variable.
    if not np.isnan(s_adj) and abs(s_adj) < abs(s_) / 2:
        lecture.append(f" · passe surtout par « {tiers} »")
    return fig, badges, lecture


def spearman_paire(a, b):
    """Même calcul que les statistiques du nuage : lignes complètes, substances vendues si les boîtes interviennent."""
    t = SUBV.dropna(subset=[a, b])
    if "boites_2024" in (a, b):
        t = t[t["boites_2024"] > 0]
    return spearmanr(t[a], t[b])[0]


def matrice_correlations():
    """Corrélations de Spearman entre les six variables, ordonnées par clustering hiérarchique (comme une clustermap)."""
    v = list(VARS_SUBST)
    m = pd.DataFrame([[1.0 if a == b else spearman_paire(a, b) for b in v] for a in v], index=v, columns=v)
    ordre = [v[i] for i in leaves_list(linkage(1 - m.abs().to_numpy()[np.triu_indices(len(v), 1)], "average"))]
    return m.loc[ordre, ordre]


MATRICE_CORR = matrice_correlations()
DIVERGENT = [[0, "#d9776a"], [0.5, "#262a33"], [1, "#5b8bec"]]   # négatif rouge, zéro neutre, positif bleu


def fig_matrice_corr():
    """Carte de chaleur des corrélations, cases dans l'ordre du clustering : les variables liées sont voisines."""
    m = MATRICE_CORR
    cles = list(m.index)
    noms = [COURTS[c] for c in cles]
    texte = [["" if a == b else dec(m.loc[a, b], 2) for b in cles] for a in cles]
    fig = go.Figure(go.Heatmap(z=m.to_numpy(), x=noms, y=noms, zmin=-1, zmax=1, colorscale=DIVERGENT, showscale=False,
                               xgap=2, ygap=2, text=texte, texttemplate="%{text}", textfont=dict(size=10, color="#fff"),
                               hovertemplate="%{y} × %{x} : %{z:.2f}<extra></extra>"))
    return mise_en_page(fig, None, margin=dict(l=4, r=4, t=4, b=4),
                        xaxis=dict(showticklabels=False, showgrid=False),
                        yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(size=11)))


@app.callback(Output("violons-cause", "figure"), Output("lecture-cause", "children"), Input("debut", "value"),
              Input("fin", "value"), Input("pays", "value"))
def fig_causes(debut, fin, pays):
    """Une ligne par cause : trait fin = 8 pénuries sur 10, trait épais = la moitié centrale, point = médiane."""
    d0, d1 = bornes(debut, fin)
    d = DUR[DUR["debut"].between(d0, d1) & DUR["pays"].isin([p for p in pays or [] if p in ("CZ", "IT", "NO", "SE")])]
    fig = go.Figure()
    meds = {}
    for c in CAUSES:
        u = d[d["cause"] == c]["duree_j"].clip(lower=1)
        if len(u) >= 30:
            meds[c] = u.median()
    ordre = sorted(meds, key=meds.get)
    for c in ordre:
        u = d[d["cause"] == c]["duree_j"].clip(lower=1)
        p10, q1, q2, q3, p90 = np.percentile(u, [10, 25, 50, 75, 90])
        nom = CAUSES_COURTES[c].replace("<br>", " ").replace("- ", "")
        coul = "#3a3f4a" if c == "Non renseignée" else ACCENT
        fig.add_scatter(x=[p10, p90], y=[nom, nom], mode="lines", line=dict(color=coul, width=2), opacity=0.6,
                        hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=[q1, q3], y=[nom, nom], mode="lines", line=dict(color=coul, width=9), hoverinfo="skip",
                        showlegend=False)
        fig.add_scatter(x=[q2], y=[nom], mode="markers+text", text=[f"{q2:.0f} j"], textposition="top center",
                        textfont=dict(color=ENCRE, size=12), marker=dict(color=ENCRE, size=10, line=dict(color=CARTE, width=2)),
                        showlegend=False,
                        hovertemplate=f"{nom} : médiane {q2:.0f} j, moitié centrale {q1:.0f}–{q3:.0f} j, "
                                      f"8 sur 10 entre {p10:.0f} et {p90:.0f} j ({len(u)} pénuries)<extra></extra>")
    mise_en_page(fig, None, hovermode="closest",
                 xaxis=dict(type="log", tickvals=TICK_J, ticktext=TICK_T, title="durée"),
                 yaxis=dict(showgrid=False, automargin=True), margin=dict(l=10, r=10, t=4, b=10))
    if not meds:
        return fig, "Aucun des pays qui publient une cause n'est sélectionné."
    lo, hi = ordre[0], ordre[-1]
    return fig, [f"Médiane {meds[lo]:.0f} j ({lo.lower()}) → ", html.B(f"{meds[hi]:.0f} j"), f" ({hi.lower()})"]


COURTS = {"boites_2024": "boîtes remboursées", "nb_presentations": "présentations", "nb_signalements": "signalements",
          "nb_pays_touches": "pays touchés", "nb_mois_penurie": "mois de pénurie", "duree_mediane_j": "durée médiane"}


def tableau_substances(debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    d = DEB[DEB["mois"].between(d0, d1) & DEB["pays"].isin(pays or [])].merge(OK_FLUX, on=["pays", "mois"])
    t = d.groupby(["atc5", "pays"])["mois"].nunique().unstack(fill_value=0)
    t["nb_pays"] = (t > 0).sum(axis=1)
    t["total"] = t.drop(columns="nb_pays").sum(axis=1)
    return t


LIGNES_BARRES = 5      # substances montrées ; les autres sont dans la liste déroulante
BARRE_NEUTRE = "#4a5160"


@app.callback(Output("matrice", "figure"), Input("debut", "value"), Input("fin", "value"), Input("pays", "value"),
              Input("subst", "value"))
def fig_memes(debut, fin, pays, choix):
    """Les substances touchées dans le plus de pays : une barre chacune, la substance choisie en bleu."""
    pays = [p for p in PAYS if p in (pays or [])]
    t = tableau_substances(debut, fin, pays)
    if t.empty or not pays:
        return go.Figure()
    top = t.sort_values(["nb_pays", "total"], ascending=False).head(LIGNES_BARRES)
    fig = go.Figure(go.Bar(
        x=top["total"], y=[court(NOM_SUBST.get(a, a), 26) for a in top.index], orientation="h",
        marker_color=[ACCENT if a == choix else BARRE_NEUTRE for a in top.index],
        customdata=np.c_[top.index, top["nb_pays"]], text=[f"{fmt(m)} mois" for m in top["total"]],
        textposition="outside", cliponaxis=False, textfont=dict(size=12, color=ENCRE),
        hovertemplate="%{y}<br>%{x} mois de nouvelle pénurie · %{customdata[1]} pays<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=12))
    fig.update_xaxes(visible=False, range=[0, top["total"].max() * 1.3])
    return mise_en_page(fig, None, margin=dict(l=10, r=10, t=4, b=4), bargap=0.4)


def atc_clique(click):
    a = ((click or {}).get("points", [{}])[0]).get("customdata")
    return a[0] if isinstance(a, list) else a


@app.callback(Output("subst", "value"), Input("matrice", "clickData"), Input("acp", "clickData"),
              prevent_initial_call=True)
def subst_cliquee(click, click_acp):
    """Un clic sur une barre ou sur un point de l'ACP choisit cette substance."""
    a = atc_clique(click_acp if ctx.triggered_id == "acp" else click)
    return a if a in set(CAND) else no_update


# ================================================================== multivarié : ACP, k-means, clustermap
JEU = jeu_substances(SUBV)   # ACP, k-means et atypiques des substances vendues en France
PAYS_COMPLETS = [p for p, n in DEB.groupby("pays")["mois"].nunique().items() if n == DEB["mois"].nunique()]
COUL_ACP = ["#c4cad5", ACCENT]
PART_FLECHES = 0.85   # les flèches des variables occupent 85 % du nuage
NB_ATYPIQUES = 5      # atypiques listés (les plus isolés)


def noms_groupes(jeu):
    return list(jeu.groupes) if jeu.profils.k == 2 else [f"Groupe {i + 1}" for i in range(jeu.profils.k)]


def couleurs_groupes(jeu):
    return COUL_ACP if jeu.profils.k == 2 else list(COULEURS.values())[:jeu.profils.k]


def valeur_courte(var, v):
    if pd.isna(v):
        return "—"
    if var == "boites_2024":
        return abrege(v)
    if var == "duree_mediane_j":
        return f"{v:.0f} j"
    if var == "part_en_penurie":
        return f"{100 * v:.0f} %"
    return dec(v, 1) if var == "signal_par_mois" else fmt(v)


def identifiant(jeu):
    """Colonne qui sert de clé au clic : le code ATC pour les substances, sinon le nom."""
    return "atc5" if "atc5" in jeu.profils.base else "nom"


def fig_acp_points(jeu):
    p = jeu.profils
    b, (x, y) = p.base, p.coords.T
    trois = p.variables[:3]
    survol = [f"<b>{n}</b><br>" + " · ".join(f"{valeur_courte(c, r[c])} {LIBELLES[c]}" for c in trois)
              + ("<br>atypique (Isolation Forest)" if r["atypique"] else "")
              for n, (_, r) in zip(b["nom"], b.iterrows())]
    cle = identifiant(jeu)
    fig = go.Figure()
    for g, (nom, coul) in enumerate(zip(noms_groupes(jeu), couleurs_groupes(jeu))):
        m = p.groupe == g
        fig.add_scatter(x=x[m], y=y[m], mode="markers", name=f"{nom} ({m.sum()})",
                        marker=dict(size=6, color=coul, opacity=0.7), customdata=b.loc[m, [cle]].to_numpy(),
                        hovertext=[t for t, k in zip(survol, m) if k], hoverinfo="text")
    at = b["atypique"].to_numpy()
    fig.add_scatter(x=x[at], y=y[at], mode="markers", name=f"atypiques ({at.sum()})",
                    marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color=CRIT, width=1.6)),
                    customdata=b.loc[at, [cle]].to_numpy(), hovertext=[t for t, k in zip(survol, at) if k],
                    hoverinfo="text")
    echelle = PART_FLECHES * np.abs(p.coords).max() / np.abs(p.charges.to_numpy()).max()
    # Biplot : une flèche par variable, son poids au survol (plusieurs flèches se superposent sur l'axe 1)
    for var, (cx, cy) in p.charges.iterrows():
        fig.add_annotation(x=cx * echelle, y=cy * echelle, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowwidth=1.4, arrowcolor=ENCRE, text="",
                           hovertext=f"{LIBELLES[var]} : {dec(cx, 2)} sur l'axe 1, {dec(cy, 2)} sur l'axe 2")
    v1, v2 = 100 * p.variance
    return mise_en_page(fig, None, hovermode="closest", margin=dict(l=10, r=10, t=4, b=10),
                        xaxis=dict(title=f"axe 1 ({v1:.0f} %) : {jeu.axe1} →", zeroline=False),
                        yaxis=dict(title=f"axe 2 ({v2:.0f} %) : {jeu.axe2} →", zeroline=False),
                        legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom", font=dict(size=12)))


def graphe_fixe(i, fig):
    """Graphique calculé une fois (toutes les données, sans filtre)."""
    return dcc.Graph(id=i, config=SOUPLE, className="graphe-souple", figure=fig)


def liste_atypiques(jeu):
    """Les entités isolées par l'Isolation Forest : un nom coloré par groupe et la variable qui ressort (valeur au survol)."""
    p = jeu.profils
    b = p.base.assign(groupe=p.groupe)
    lignes = []
    for i in b[b["atypique"]].sort_values("score_anomalie", ascending=False).head(NB_ATYPIQUES).index:
        z = p.z.loc[i]
        var = z.abs().idxmax()
        g = b.at[i, "groupe"]
        lignes.append(html.Li([html.Span(court(b.at[i, "nom"], 24), style={"color": couleurs_groupes(jeu)[g]},
                                         className="nom-liste"),
                               html.Span(f"{LIBELLES[var]} {'↑' if z[var] > 0 else '↓'}", className="discret")],
                              title=f"{b.at[i, 'nom']} : {valeur_courte(var, b.at[i, var])}"))
    return html.Ul(lignes, className="liste-legere")


# ================================================================== 5. Fiche substance
FREQ = DEB.groupby("atc5").size().sort_values(ascending=False)
# Toutes les substances cliquables (barres, nuage ACP) : les plus souvent en pénurie d'abord, puis celles du nuage jamais touchées
CAND = [a for a in FREQ.index if a in NOM_SUBST]
CAND += [a for a in JEU.profils.base["atc5"] if a in NOM_SUBST and a not in set(CAND)]
OPTIONS_SUBS = [{"label": f"{NOM_SUBST.get(a, a)} ({a})", "value": a} for a in CAND]


def vue_substance():
    """Une ligne de trois vues (la substance), puis trois vues plus bas : sa place, les profils (ACP), les atypiques."""
    return html.Div([
        case("Quelles substances reviennent le plus ?", [
            html.P("Les plus touchées, tous pays confondus", className="histoire"), graphe("matrice")],
             classe="c-memes", filtres="pp", clic="Cliquez une substance",
             aide="Substances touchées dans le plus de pays, puis par le plus de mois de pénurie. Cliquez une barre pour ouvrir sa fiche."),
        case("Où manque-t-elle ?", [
            html.Div(dcc.Dropdown(OPTIONS_SUBS, CAND[0], id="subst", clearable=False), className="menu-variable"),
            html.P(id="histoire-pays", className="histoire"), graphe("subst-pays")],
             classe="c-pays", filtres="pp",
             aide="Choisissez une substance. Barres : mois avec une nouvelle pénurie, par pays."),
        case("Que deviennent ses ventes ?", [html.P(id="histoire-ventes", className="histoire"),
                                             graphe("subst-conso")],
             classe="c-ventes", filtres="pp",
             aide="Boîtes remboursées en France par mois (lissé sur 6 mois). Signalements : source ANSM."),
        case("Deux profils de substances, et les plus atypiques", [
            html.Div([
                html.Div([html.P(JEU.lecture_axes, className="histoire"), graphe_fixe("acp", fig_acp_points(JEU))],
                         className="acp-graphe"),
                html.Div([html.Div([html.Span("Les variables deux à deux", className="titre-petit"),
                                    info("Corrélation de Spearman entre les six variables (−1 à 1). Bleu : elles "
                                         "montent ensemble ; rouge : l'une monte quand l'autre baisse. Les cases sont "
                                         "rangées par clustering hiérarchique (comme une clustermap) : les variables "
                                         "liées sont voisines. Le nuage d'une paire : onglet Relations.")],
                                   className="titre-matrice"),
                          graphe_fixe("matrice-corr", fig_matrice_corr()),
                          html.P([html.B(f"{int(JEU.profils.base['atypique'].sum())} substances"),
                                  " ne ressemblent à aucune autre"], className="histoire titre-atypiques"),
                          liste_atypiques(JEU)], className="acp-liste"),
            ], className="acp-fusion")],
             classe="c-acp", filtres="fixe", clic="Cliquez une substance",
             aide=f"Un point = une substance vendue en France ({fmt(len(JEU.profils.base))}). Couleur : {JEU.profils.k} groupes (k-means, nombre choisi par le score de silhouette : {dec(JEU.profils.silhouette, 2)}). Flèches : poids des variables sur les axes. Cercle rouge et liste : les plus atypiques (Isolation Forest). Cliquez un point pour ouvrir la fiche."),
    ], className="ecran substance")


LISSAGE_MOIS = 6   # les ventes mensuelles sont lissées sur 6 mois


def fig_ventes_mensuelles(atc, d0, d1):
    """Tendance des ventes en France : moyenne centrée sur 6 mois, courbe douce."""
    v = CONSO_M[(CONSO_M["atc5"] == atc) & CONSO_M["mois"].between(d0, d1)].sort_values("mois")
    v = v.set_index("mois")["boites"].rolling(LISSAGE_MOIS, center=True, min_periods=3).mean().dropna()
    fig = go.Figure(go.Scatter(x=v.index, y=v, mode="lines", line=dict(color=ACCENT, width=3, shape="spline",
                                                                       smoothing=1.1),
                               fill="tozeroy", fillcolor="rgba(91,139,236,.12)",
                               hovertemplate="%{x|%m/%Y} : %{y:,.0f} boîtes par mois<extra></extra>"))
    return mise_en_page(fig, None, margin=dict(l=10, r=10, t=4, b=10), hovermode="x", showlegend=False,
                        yaxis=dict(title="boîtes / mois", rangemode="tozero", tickformat="~s"))


def histoire_ventes(atc, nb_signalements):
    c = CONSO[CONSO["atc5"] == atc].set_index("annee")["boites"]
    if not c.get(2021) or 2025 not in c.index:
        return "Ventes : pas assez de recul"
    evol = 100 * (c[2025] / c[2021] - 1)
    return [html.B(f"{dec(evol, 0, signe=True)} %"), f" de boîtes entre 2021 et 2025 · {nb_signalements} signalements ANSM"]


@app.callback(Output("subst-pays", "figure"), Output("subst-conso", "figure"),
              Output("histoire-pays", "children"), Output("histoire-ventes", "children"),
              Input("subst", "value"), Input("debut", "value"),
              Input("fin", "value"), Input("pays", "value"))
def fiche_substance(atc, debut, fin, pays):
    d0, d1 = bornes(debut, fin)
    pays = [p for p in PAYS if p in (pays or [])]
    d = DEB[(DEB["atc5"] == atc) & DEB["pays"].isin(pays) & DEB["mois"].between(d0, d1)]
    sg = SGF[(SGF["atc5"] == atc) & SGF["date_signalement"].between(d0, d1 + pd.offsets.MonthEnd(0))]
    par_pays = d.groupby("pays")["mois"].nunique().reindex(pays, fill_value=0)
    fig_p = go.Figure(go.Bar(x=par_pays.values, y=[NOMS[p] for p in par_pays.index], orientation="h",
                             marker_color=BARRE_NEUTRE, text=[f"{n} mois" if n else "aucune" for n in par_pays.values],
                             textposition="outside", cliponaxis=False, textfont=dict(size=12, color=ENCRE),
                             hovertemplate="%{y} : %{x} mois avec une nouvelle pénurie<extra></extra>"))
    fig_p.update_yaxes(autorange="reversed", showgrid=False)
    fig_p.update_xaxes(visible=False, range=[0, max(par_pays.max(), 1) * 1.3])
    mise_en_page(fig_p, None, margin=dict(l=10, r=10, t=4, b=4), bargap=0.4)
    if par_pays.sum():
        pays_top = par_pays.idxmax()
        phrase_pays = [html.B(f"{(par_pays > 0).sum()} pays sur {len(pays)}"),
                       f" touchés · le plus : {NOMS[pays_top]} ({par_pays.max()} mois)"]
    else:
        phrase_pays = "Aucune nouvelle pénurie sur la période"
    return fig_p, fig_ventes_mensuelles(atc, d0, d1), phrase_pays, histoire_ventes(atc, len(sg))


# ================================================================== gravité (France, data.ansm)
NOMS_CAUSES_DECL = {"production": "Production", "qualite": "Qualité", "approvisionnement": "Approvisionnement",
                    "demande": "Demande en hausse", "logistique": "Logistique", "reglementaire": "Réglementaire",
                    "arret": "Arrêt de commercialisation", "autre": "Autre", "nan": "Non renseignée"}
RUPTURE_C, RISQUE_C = "#d9776a", "#cfa15a"


GRAV = pd.read_parquet(DONNEES / "gravite_fr.parquet")
SUITE_J = 183  # une alerte et une rupture du même médicament sont liées si moins de 6 mois les séparent
TENSION_C = "#cfa15a"


def declarations(debut, fin):
    d0, d1 = bornes(debut, fin)
    return DECL[DECL["date_declaration"].between(d0, d1 + pd.offsets.MonthEnd(0))]


def lien_alerte_rupture(d):
    """(part des risques suivis d'une rupture du même médicament en 6 mois, part des ruptures précédées d'un risque
    dans les 6 mois, nombre de risques, nombre de ruptures). Les déclarations trop récentes pour avoir 6 mois de suite
    (ou de passé) observés sont écartées."""
    premiere, derniere = DECL["date_declaration"].min(), DECL["date_declaration"].max()
    fenetre = pd.Timedelta(days=SUITE_J)
    risques = d[(d["classification"] == "risque") & (d["date_declaration"] <= derniere - fenetre)]
    ruptures = d[(d["classification"] == "rupture") & (d["date_declaration"] >= premiere + fenetre)]
    paires = risques[["cis", "date_declaration"]].merge(
        DECL.loc[DECL["classification"] == "rupture", ["cis", "date_declaration"]], on="cis", how="left",
        suffixes=("_risque", "_rupture"))
    ecart = paires["date_declaration_rupture"] - paires["date_declaration_risque"]
    paires["lie"] = (ecart > pd.Timedelta(0)) & (ecart <= fenetre)
    suivis = paires.groupby(["cis", "date_declaration_risque"])["lie"].any()
    avant = ruptures[["cis", "date_declaration"]].merge(
        DECL.loc[DECL["classification"] == "risque", ["cis", "date_declaration"]], on="cis", how="left",
        suffixes=("_rupture", "_risque"))
    ecart = avant["date_declaration_rupture"] - avant["date_declaration_risque"]
    avant["lie"] = (ecart > pd.Timedelta(0)) & (ecart <= fenetre)
    precedees = avant.groupby(["cis", "date_declaration_rupture"])["lie"].any()
    return suivis.mean(), precedees.mean(), len(suivis), len(precedees)


def fig_jauges(lignes):
    """Barres de part (0-100 %), le reste en gris, libellé au-dessus de chaque barre (lisible même en carte étroite) :
    une ligne = (libellé, part, couleur, survol)."""
    fig = go.Figure()
    y = list(range(len(lignes)))[::-1]
    fig.add_bar(y=y, x=[100] * len(lignes), orientation="h", marker_color="#3a3f4a", hoverinfo="skip",
                showlegend=False, width=0.42)
    fig.add_bar(y=y, x=[100 * l[1] for l in lignes], orientation="h", marker_color=[l[2] for l in lignes],
                showlegend=False, width=0.42, customdata=[l[3] for l in lignes],
                hovertemplate="%{x:.0f} % · %{customdata}<extra></extra>")
    for rang, (libelle, part, couleur, _) in zip(y, lignes):
        fig.add_annotation(x=0, y=rang + 0.32, xanchor="left", yanchor="bottom", showarrow=False,
                           text=f"<b style='color:{couleur};font-size:20px'>{100 * part:.0f} %</b>  {libelle}",
                           font=dict(color=ENCRE, size=13))
    return mise_en_page(fig, None, barmode="overlay",
                        xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False, visible=False),
                        yaxis=dict(range=[-0.5, len(lignes) - 0.1], visible=False), margin=dict(l=4, r=4, t=4, b=4))


def fig_deux_survies(groupes):
    """Courbes de Kaplan-Meier (part encore en cours) : groupes = [(nom, couleur, durées, terminé)]."""
    fig, medianes = go.Figure(), {}
    for nom, couleur, duree, termine in groupes:
        ut, s = kaplan_meier(duree, termine)
        medianes[nom] = mediane_km(ut, s)
        fig.add_scatter(x=ut / 30.44, y=100 * s, mode="lines", line=dict(color=couleur, width=2.5, shape="hv"),
                        name=f"{nom} ({fmt(len(duree))})",
                        hovertemplate=nom + " : %{y:.0f} % encore en cours après %{x:.0f} mois<extra></extra>")
    fig.add_hline(y=50, line=dict(color=GRIS, width=1, dash="dot"))
    mise_en_page(fig, None, hovermode="closest", xaxis=dict(title="mois depuis le début", range=[0, 24], dtick=3),
                 yaxis=dict(title="encore en cours", ticksuffix=" %", range=[0, 102]),
                 legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"), margin=dict(l=10, r=10, t=6, b=10))
    return fig, medianes


def mois_txt(jours):
    return "—" if np.isnan(jours) else f"{jours / 30.44:.0f} mois"


def vue_gravite():
    """France : qu'est-ce qui accompagne une pénurie grave ? Cinq constats, une question par carte."""
    def carte(cle, titre, aide, classe, filtres="fr"):
        return case(titre, [html.Div(id=f"chiffre-g-{cle}", className="chiffre-cle"),
                            html.P(id=f"lecture-g-{cle}", className="lecture"), graphe(f"graphe-g-{cle}")],
                    classe=classe, filtres=filtres, aide=aide)
    return html.Div([
        carte("alerte", "Une alerte « risque de rupture » annonce-t-elle une rupture ?",
              "Déclarations des laboratoires à l'ANSM, 05/2021 à 12/2024. Risque et rupture sont liés s'ils concernent le même médicament à moins de 6 mois d'écart.", "c-alerte", "fr-decl"),
        carte("annees", "Moins de ruptures, plus de tensions",
              "Fiches publiques de l'ANSM, par année de début. Rupture = plus aucune boîte ; tension = approvisionnement réduit.",
              "c-annees"),
        carte("duree", "Une rupture dure-t-elle plus qu'une tension ?",
              "Durée médiane : la moitié des pénuries dure moins, l'autre moitié plus. Entre parenthèses : le nombre de pénuries.", "c-duree"),
        carte("ration", "Rationnement et pénuries longues vont ensemble",
              "Pénuries avec rationnement (boîtes distribuées au compte-gouttes) comparées aux autres. Un lien, pas une cause.", "c-ration"),
        carte("causes", "Ce que les laboratoires déclarent comme cause",
              "Première cause citée par les laboratoires, 05/2021 à 12/2024. Ruptures avérées : part des déclarations qui sont de vraies ruptures.", "c-causes",
              "fr-decl"),
    ], className="ecran gravite")


@app.callback(*[Output(f"{t}-g-{c}", p) for c in ("alerte", "annees", "duree", "ration", "causes")
                for t, p in (("chiffre", "children"), ("lecture", "children"), ("graphe", "figure"))],
              Input("debut", "value"), Input("fin", "value"))
def figs_gravite(debut, fin):
    return [*carte_alerte(debut, fin), *carte_annees(debut, fin), *carte_duree(debut, fin),
            *carte_ration(debut, fin), *carte_causes(debut, fin)]


def vide(texte):
    return "—", texte, go.Figure(layout=dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                              xaxis=dict(visible=False), yaxis=dict(visible=False)))


def episodes_fr(debut, fin):
    d0, d1 = bornes(debut, fin)
    return GRAV[GRAV["debut"].between(d0, d1 + pd.offsets.MonthEnd(0))]


def carte_alerte(debut, fin):
    d = declarations(debut, fin)
    if d.empty:
        return vide("Aucune déclaration sur la période (elles couvrent 05/2021 à 12/2024).")
    suivis, precedees, n_risques, n_ruptures = lien_alerte_rupture(d)
    if not n_risques or not n_ruptures:
        return vide("Période trop courte : il faut 6 mois de suite pour juger une alerte.")
    fig = fig_jauges([
        ("risques suivis d'une rupture", suivis, TENSION_C, f"{fmt(n_risques)} alertes « risque »"),
        ("ruptures annoncées par un risque", precedees, RUPTURE_C, f"{fmt(n_ruptures)} ruptures déclarées")])
    lecture = [html.B(f"{100 * suivis:.0f} %"), f" des {fmt(n_risques)} alertes → rupture · ",
               html.B(f"{100 * (1 - precedees):.0f} %"), " des ruptures sans alerte"]
    return "Rarement", lecture, fig


def carte_annees(debut, fin):
    e = episodes_fr(debut, fin)
    e = e[e["debut"].dt.year <= 2025]
    if e.empty:
        return vide("Aucune pénurie publiée sur la période.")
    an = pd.crosstab(e["debut"].dt.year, e["gravite"]).reindex(columns=["rupture", "tension"], fill_value=0)
    part = an["rupture"] / an.sum(axis=1)
    fig = go.Figure()
    for c, couleur, nom in (("rupture", RUPTURE_C, "Rupture"), ("tension", TENSION_C, "Tension")):
        fig.add_bar(x=an.index, y=an[c], name=nom, marker_color=couleur,
                    hovertemplate="%{x} : %{y} " + nom.lower() + "s<extra></extra>")
    fig.add_scatter(x=an.index, y=an.sum(axis=1), mode="text", text=[f"{100 * v:.0f}\u00a0%" for v in part],
                    textposition="top center", textfont=dict(color=RUPTURE_C, size=12), showlegend=False,
                    hoverinfo="skip")
    mise_en_page(fig, None, barmode="stack", xaxis=dict(dtick=1),
                 yaxis=dict(title="fiches ANSM", range=[0, an.sum(axis=1).max() * 1.15]),
                 legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"), margin=dict(l=10, r=10, t=6, b=10))
    premiere, derniere = part.index[0], part.index[-1]
    lecture = [f"Part de ruptures : {100 * part.iloc[0]:.0f} % ({premiere}) → ",
               html.B(f"{100 * part.iloc[-1]:.0f} % ({derniere})")]
    return f"{100 * part.iloc[0]:.0f}\u00a0% → {100 * part.iloc[-1]:.0f}\u00a0%", lecture, fig


def carte_duree(debut, fin):
    e = episodes_fr(debut, fin)
    groupes = [(nom, c, g["duree_j"], g["termine"]) for nom, c, cle in
               (("Rupture", RUPTURE_C, "rupture"), ("Tension", TENSION_C, "tension"))
               if len(g := e[e["gravite"] == cle]) >= 30]
    if len(groupes) < 2:
        return vide("Trop peu de pénuries sur la période pour comparer.")
    # Deux courbes de survie quasi identiques se superposent : on montre directement la durée médiane de chacune
    med = {nom: mediane_km(*kaplan_meier(duree, termine)) for nom, _, duree, termine in groupes}
    nb = {nom: len(duree) for nom, _, duree, _ in groupes}
    mois = {nom: m / 30.44 for nom, m in med.items()}
    fig = go.Figure(go.Bar(
        y=[f"{nom} ({fmt(nb[nom])})" for nom in mois][::-1], x=list(mois.values())[::-1], orientation="h",
        marker_color=[c for _, c, _, _ in groupes][::-1], width=0.5, textposition="outside", cliponaxis=False,
        text=[f"<b>{mois_txt(med[nom])}</b>" for nom in mois][::-1], textfont=dict(color=ENCRE, size=16),
        hovertemplate="%{y} : durée médiane %{x:.1f} mois<extra></extra>"))
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1.0, yanchor="bottom", xanchor="left", showarrow=False,
                       text="durée médiane d'une pénurie",
                       font=dict(color=ENCRE, size=12.5))
    mise_en_page(fig, None, hovermode="closest", xaxis=dict(visible=False, range=[0, max(mois.values()) * 1.5]),
                 yaxis=dict(showgrid=False, automargin=True, tickfont=dict(size=13)), margin=dict(l=10, r=10, t=26, b=6))
    lecture = ["Médiane : rupture ", html.B(mois_txt(med["Rupture"])), " · tension ", html.B(mois_txt(med["Tension"]))]
    ecart = abs(med["Rupture"] - med["Tension"]) / 30.44
    return ("Non, pas vraiment" if ecart < 1.5 else "Oui"), lecture, fig


def carte_ration(debut, fin):
    e = episodes_fr(debut, fin)
    e = e[e["page_connue"]]
    groupes = [(nom, c, g["duree_j"], g["termine"]) for nom, c, cle in
               (("Rationnée", RUPTURE_C, True), ("Sans rationnement", GRIS, False))
               if len(g := e[e["rationnee"] == cle]) >= 30]
    if len(groupes) < 2:
        return vide("Trop peu de pénuries avec une page de fiche sur la période.")
    fig, med = fig_deux_survies(groupes)
    rapport = med["Rationnée"] / med["Sans rationnement"]
    lecture = [f"{100 * e['rationnee'].mean():.0f} % rationnées · médiane ",
               html.B(mois_txt(med["Rationnée"])), f" vs {mois_txt(med['Sans rationnement'])} · un lien, pas une cause"]
    return f"×{rapport:.1f}".replace(".", ","), lecture, fig


MIN_DECL_CAUSE = 50  # déclarations minimum pour donner la part de ruptures d'une cause


def carte_causes(debut, fin):
    d = declarations(debut, fin)
    if d.empty:
        return vide("Aucune déclaration sur la période (elles couvrent 05/2021 à 12/2024).")
    causes = d["famille_cause"].map(NOMS_CAUSES_DECL).fillna("Autre")
    part = causes[causes != "Non renseignée"].value_counts(normalize=True).sort_values() * 100
    fig = go.Figure(go.Bar(y=part.index, x=part, orientation="h",
                           marker_color=[ACCENT if i == len(part) - 1 else "#4a5a78" for i in range(len(part))],
                           text=[f"{v:.0f}\u00a0%" for v in part], textposition="outside",
                           hovertemplate="%{y} : %{x:.0f}\u00a0% des déclarations<extra></extra>"))
    mise_en_page(fig, None, xaxis=dict(range=[0, part.max() * 1.4], showticklabels=False, showgrid=False),
                 yaxis=dict(showgrid=False, automargin=True), margin=dict(l=6, r=6, t=4, b=6))
    rupt = d.assign(c=causes)[causes != "Non renseignée"].groupby("c")["classification"].agg(
        lambda x: (x == "rupture").mean() if len(x) >= MIN_DECL_CAUSE else np.nan).dropna()
    lecture = [html.B(f"{part.iloc[-1]:.0f} %"), " des causes données"]
    if len(rupt) >= 2:
        lecture.append(f" · ruptures avérées : {100 * rupt.min():.0f}–{100 * rupt.max():.0f} % selon la cause")
    return part.index[-1], lecture, fig

# ================================================================== constats (conclusion)
# Six résultats qui tiennent statistiquement, calculés une fois sur toutes les données (les filtres ne s'appliquent
# pas) : chaque carte donne le constat, sa preuve en petit, la méthode du cours, la limite et un niveau de confiance.
PERIODE_TOUT = ("2019-01", "2025-12")
_CHIFFRES = {}


def paires_liees(pays):
    """Paires de pays (A, B) rangées par lift moyen des deux sens, le plus fort d'abord."""
    L = copenurie(pays)
    paires = {(A, B): (L.loc[A, B] + L.loc[B, A]) / 2 for A in pays for B in pays
              if A < B and not (np.isnan(L.loc[A, B]) or np.isnan(L.loc[B, A]))}
    return sorted(paires.items(), key=lambda t: -t[1])


def chiffres_constats():
    """Tous les chiffres de l'onglet, calculés une fois."""
    if _CHIFFRES:
        return _CHIFFRES
    from scipy.stats import CensoredData, logrank, mannwhitneyu
    D, F = PERIODE_TOUT
    an = indices_annuels(PAYS)
    indice = an.groupby("annee")["i"].median()
    d = durees_censurees(D, F, PAYS)
    av, ap = d[d["debut"] < "2022-01-01"], d[d["debut"] >= "2022-01-01"]
    med_km = lambda g: mediane_km(*kaplan_meier(g["duree_j"].clip(lower=1), g["e"]))
    cens = lambda g: CensoredData(uncensored=g.loc[g["e"] == 1, "duree_j"].clip(lower=1).values,
                                  right=g.loc[g["e"] == 0, "duree_j"].clip(lower=1).values)
    flux = dans(DEB.merge(OK_FLUX, on=["pays", "mois"]), D, F, PAYS)
    mois_sub = flux.groupby("atc5")["mois"].nunique()
    _, _, y10, gini = lorenz(flux)
    t = valeurs_uni("nb_mois_penurie", D, F, PAYS)
    gr = groupes_de("nb_mois_penurie", t)
    crit, autres = t.loc[gr[0][2], "valeur"], t.loc[gr[1][2], "valeur"]
    v = valeurs_uni("duree", D, F, PAYS)["valeur"].astype(float)
    lv, decal = en_log(v)   # même passage au log que la règle de Tukey de l'onglet Distributions
    q1, q3 = np.percentile(lv, [25, 75])
    seuil_l = q3 + 1.5 * (q3 - q1)
    arr = sorted((VAGUE[p][1], p) for p in VAGUE if VAGUE[p][1] is not None and p not in PRECOCES)
    suivis, precedees, n_risques, n_ruptures = lien_alerte_rupture(declarations(D, F))
    _CHIFFRES.update(
        indice=indice, hausse=float(indice.iloc[-1] - 100), annee=int(indice.index[-1]),
        duree_av=med_km(av), duree_ap=med_km(ap), p_duree=logrank(cens(av), cens(ap)).pvalue, med_tout=med_km(d),
        revient=100 * (mois_sub >= 2).mean(), y10=y10, gini=gini,
        ratio_crit=crit.median() / max(autres.median(), 1), p_crit=mannwhitneyu(crit, autres).pvalue,
        med=float(v.median()), moy=float(v.mean()), n_hors=int((lv > seuil_l).sum()),
        seuil_j=10 ** seuil_l - decal,
        multi=100 * (flux.groupby("atc5")["pays"].nunique() >= 2).mean(), vague=arr,
        mois_vague=(arr[-1][0].year - arr[0][0].year) * 12 + arr[-1][0].month - arr[0][0].month,
        paires=paires_liees(PAYS)[:4],
        suivis=100 * suivis, sans_alerte=100 * (1 - precedees), n_risques=n_risques, n_ruptures=n_ruptures,
        tranches=tranches_durees(v), nb_pays=pays_par_substance(flux), familles=parts_familles())
    return _CHIFFRES


TRANCHES_J = [0, 30, 91, 182, 365, 730, np.inf]
NOMS_TRANCHES = ["< 1<br>mois", "1-3<br>mois", "3-6<br>mois", "6-12<br>mois", "1-2<br>ans", "> 2<br>ans"]
MAX_PAYS_BARRE = 5   # au-delà, une seule barre « 5+ »


def tranches_durees(v):
    """Part des pénuries terminées par tranche de durée (%)."""
    return (pd.cut(v, TRANCHES_J, labels=NOMS_TRANCHES, right=False).value_counts(normalize=True)
            .reindex(NOMS_TRANCHES) * 100)


def pays_par_substance(flux):
    """Part des substances selon le nombre de pays où elles ont manqué (%)."""
    n = flux.groupby("atc5")["pays"].nunique().clip(upper=MAX_PAYS_BARRE)
    parts = n.value_counts(normalize=True).sort_index() * 100
    return parts.rename(index=lambda k: f"{k}{'+' if k == MAX_PAYS_BARRE else ''}<br>pays")


def parts_familles():
    """Les trois familles ATC qui manquent le plus, puis le reste (% des nouvelles pénuries)."""
    d_, _, _ = totaux_pays(*PERIODE_CARTE, PAYS)
    part = d_["atc5"].str[0].value_counts(normalize=True).loc[lambda s: s.index.isin(GROUPES_ATC)]
    part = part / part.sum() * 100
    tete = part.iloc[:3]
    return pd.concat([tete.rename(index=GROUPES_ATC), pd.Series({"Autres": 100 - tete.sum()})])


def figure_simple(fig, **kw):
    """Graphique de tête des conclusions : pas d'axe superflu, pas de légende."""
    return mise_en_page(fig, None, showlegend=False, hovermode="closest",
                        margin=kw.pop("margin", dict(l=6, r=6, t=6, b=6)), **kw)


def donut(part, couleur, centre, sous):
    """Un anneau : la part qui compte en couleur, le reste en gris ; le chiffre au centre."""
    fig = go.Figure(go.Pie(values=[part, 100 - part], hole=0.72, sort=False, direction="clockwise",
                           marker=dict(colors=[couleur, GRILLE_C], line=dict(width=0)), textinfo="none",
                           hoverinfo="skip"))
    fig.add_annotation(text=f"<b>{centre}</b>", x=0.5, y=0.56, showarrow=False, font=dict(size=30, color=ENCRE))
    fig.add_annotation(text=sous, x=0.5, y=0.36, showarrow=False, font=dict(size=12, color=GRIS))
    return figure_simple(fig)


def courbe_hausse(c):
    s = c["indice"]
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=ACCENT, width=3, shape="spline"),
                               fill="tozeroy", fillcolor=transparence(ACCENT, 0.12),
                               hovertemplate="%{x} : %{y:.0f}<extra></extra>"))
    for an, pos in [(2021, "bottom center"), (int(s.idxmax()), "top center"), (int(s.index[-1]), "top center")]:
        fig.add_scatter(x=[an], y=[s[an]], mode="markers+text", text=[f"<b>{s[an]:.0f}</b>"], textposition=pos,
                        marker=dict(size=9, color=ACCENT, line=dict(color=CARTE, width=2)),
                        textfont=dict(size=13, color=ENCRE), hoverinfo="skip")
    return figure_simple(fig, xaxis=dict(dtick=1, showgrid=False, tickfont=dict(size=12)),
                         yaxis=dict(visible=False, range=[0, s.max() * 1.22]))


def barres_parts(parts, couleurs):
    """Barres verticales, la part écrite au-dessus de chaque barre (pas d'axe des y)."""
    fig = go.Figure(go.Bar(x=list(parts.index), y=parts.values, marker_color=couleurs, width=0.6,
                           text=[f"<b>{v:.0f} %</b>" for v in parts.values], textposition="outside",
                           textfont=dict(size=13, color=ENCRE), cliponaxis=False,
                           hovertemplate="%{x} : %{y:.1f} %<extra></extra>"))
    return figure_simple(fig, margin=dict(l=4, r=4, t=24, b=4),
                         xaxis=dict(showgrid=False, tickfont=dict(size=12), tickangle=0, fixedrange=True),
                         yaxis=dict(visible=False, range=[0, parts.max() * 1.18], fixedrange=True))


def anneau_parts(parts, couleurs, centre, sous):
    """Anneau en segments, chaque segment nommé à l'extérieur ; le chiffre clé au centre."""
    fig = go.Figure(go.Pie(labels=list(parts.index), values=parts.values, hole=0.62, sort=False,
                           direction="clockwise", marker=dict(colors=couleurs, line=dict(color=CARTE, width=2)),
                           texttemplate="%{label}<br><b>%{value:.0f} %</b>", textposition="outside",
                           textfont=dict(size=12, color=GRIS), hovertemplate="%{label} : %{value:.1f} %<extra></extra>"))
    fig.add_annotation(text=f"<b>{centre}</b>", x=0.5, y=0.55, showarrow=False, font=dict(size=24, color=ENCRE))
    fig.add_annotation(text=sous, x=0.5, y=0.40, showarrow=False, font=dict(size=12, color=GRIS))
    return figure_simple(fig, margin=dict(l=40, r=40, t=26, b=26))


def barres_pays():
    """Épisodes par pays, aux couleurs des pays, le nombre au bout de la barre."""
    n = EPI["pays"].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=n.values, y=[NOMS[p] for p in n.index], orientation="h", width=0.62,
                           marker_color=[COULEURS[p] for p in n.index], text=[fmt(v) for v in n.values],
                           textposition="outside", textfont=dict(size=12, color=ENCRE), cliponaxis=False,
                           hovertemplate="%{y} : %{x:,} épisodes<extra></extra>"))
    return figure_simple(fig, margin=dict(l=4, r=44, t=4, b=4),
                         xaxis=dict(visible=False, range=[0, n.max() * 1.05], fixedrange=True),
                         yaxis=dict(showgrid=False, tickfont=dict(size=12, color=ENCRE), fixedrange=True))


# Largeur de chaque tuile sur 20 colonnes, deux lignes décalées : courbes et barres larges, anneaux étroits
LARGEURS_TUILES = [6, 5, 4, 5,
                   5, 4, 6, 5]


def tuile(titre, fig, aide, coin, onglet):
    """Une tuile : le constat en titre, le chiffre de contexte en coin, un graphique ; le titre ouvre l'onglet."""
    lien = html.Button(titre, id={"type": "aller", "v": onglet, "i": f"t-{titre}"}, className="lien-tuile",
                       title=f"Ouvrir l'onglet {dict(VUES)[onglet]}")
    return case(lien, [html.P(coin, className="lecture"), dcc.Graph(figure=fig, config=SOUPLE, className="graphe-souple")],
                classe="tuile-conclusion", aide=aide)


def vue_constats():
    """Conclusions : huit constats en un visuel chacun (six sur les pénuries, deux sur le dataset), puis la phrase."""
    c = chiffres_constats()
    (A, B), lift = c["paires"][0]
    pe = next(x for x in PROFILS if x["table"] == "shortage_events")
    anom = pe.get("anomalies_dates", {})
    vrais = pe.get("part_vrais_manques_total", 0.0)
    trs = c["tranches"]
    np_ = c["nb_pays"]
    fam = c["familles"]
    qualite = pd.Series({"remplies": 100 - pe["part_manquants"],
                         "non publiées": pe["part_manquants"] - vrais, "manquantes": vrais})
    tuiles = [
        tuile(f"+{c['hausse']:.0f} % de pénuries depuis 2021", courbe_hausse(c),
              "Nouvelles pénuries par an, indice 2021 = 100 (pays médian). Pas de retour au niveau d'avant.", [f"2021 → {c['annee']} : ", html.B(f"+{c['hausse']:.0f} %"), " (pays médian)"], "evolution"),
        tuile("Une pénurie dure 2 mois", barres_parts(trs, [ACCENT if k == trs.idxmax() else NEUTRE for k in trs.index]),
              f"Pénuries terminées, par durée. Médiane : {c['med_tout']:.0f} jours ; la moyenne ({c['moy']:.0f} j) est tirée par les très longues.",
              ["Médiane ", html.B(f"{c['med_tout']:.0f} jours"), ", pénuries en cours comprises"],
              "distributions"),
        tuile("Toujours les mêmes", donut(c["y10"], ACCENT, f"{c['y10']:.0f} %", "des mois"),
              f"10 % des substances concentrent {c['y10']:.0f} % des mois de pénurie ; {c['revient']:.0f} % retombent en pénurie.",
              [html.B("10 %"), " des substances font ", html.B(f"{c['y10']:.0f} %"), " des mois de pénurie"],
              "distributions"),
        tuile("Trois familles = la moitié", anneau_parts(fam, [ACCENT, "#33a795", "#9073ca", NEUTRE],
                                                         f"{fam.iloc[:3].sum():.0f} %", "3 familles"),
              "Part des nouvelles pénuries par grande famille de médicaments.",
              [html.B(f"{fam.iloc[:3].sum():.0f} %"), " des pénuries dans 3 familles sur ", str(len(GROUPES_ATC))], "substance"),
        tuile("Elles passent les frontières",
              barres_parts(np_, [NEUTRE if k.startswith("1<") else ACCENT for k in np_.index]),
              f"Substances selon le nombre de pays (sur 7) où elles ont manqué. {c['multi']:.0f} % dans 2 pays ou plus.",
              [html.B(f"{c['multi']:.0f} %"), " des substances manquent dans 2 pays ou plus"],
              "relations"),
        tuile("Ruptures sans alerte", donut(c["sans_alerte"], CRIT, f"{c['sans_alerte']:.0f} %", "sans alerte"),
              f"France, 05/2021 – 12/2024 : ruptures sans alerte « risque » dans les 6 mois précédents. Seules {c['suivis']:.0f} % des alertes mènent à une rupture.",
              ["France : ", html.B(f"{c['sans_alerte']:.0f} %"), " des ruptures arrivent sans alerte"], "gravite"),
        tuile(f"{fmt(len(EPI))} pénuries, 7 registres", barres_pays(),
              "Une ligne = une pénurie. Chaque agence compte à sa façon : on compare des évolutions, pas des niveaux. Allemagne : depuis 07/2024.", ["7 agences · ", html.B(f"{fmt(N_SUBST_PENURIE)} substances"), " · 2019-2025"], "apercu"),
        tuile("Peu de vrais manques", anneau_parts(qualite, [NEUTRE, "#4a5160", CRIT],
                                                   f"{qualite['remplies']:.0f} %", "remplies"),
              "Cases du tableau des pénuries. La plupart des vides sont des champs que le pays ne publie pas, ou sans objet.",
              [html.B(f"{dec(pe['part_manquants_reels'])} %"), " de vrais manques là où le champ existe"],
              "apercu"),
    ]
    conclusion = [
        "Depuis 2022, les pénuries de médicaments ont nettement augmenté en Europe : ",
        html.B(f"+{c['hausse']:.0f} % en {c['annee']} par rapport à 2021"),
        ", sans retour au niveau d'avant. Ce sont ", html.B("presque toujours les mêmes médicaments"),
        ", souvent essentiels, qui manquent dans plusieurs pays à la fois. En France, ",
        html.B(f"{round(c['sans_alerte'] / 10):.0f} ruptures sur 10 arrivent sans alerte"), "."]
    return html.Div([
        *[html.Div(t, className=f"t-{n}") for t, n in zip(tuiles, LARGEURS_TUILES)],
        html.Div([html.Span("Conclusion", className="etiq-conclusion"), html.Span(conclusion)],
                 className="conclusion-constats"),
    ], className="ecran conclusions-vue")


# ================================================================== Sources
PAGES_SANS_FILTRES = ("accueil", "constats", "sources")


def symbole(signe, texte):
    """Une ligne de la légende de l'accueil : le symbole tel qu'il apparaît dans le dashboard, puis à quoi il sert."""
    return html.Div([html.Div(signe, className="signe"), html.Div(texte, className="sens")], className="ligne-symbole")


def vue_accueil():
    """Accueil : le sujet, les thèmes explorés, et la légende des symboles du dashboard."""
    filtre = html.Span([html.Span(className="point-filtre"), "7 pays · 2019-2025"], className="puce")
    fixe = html.Span("non filtrée", className="puce puce-fixe")
    lexique = html.Span([html.Span(className="symbole symbole-lexique"), "Lexique"], className="puce puce-lexique")
    onglets = html.Span([html.Span(className="symbole symbole-onglets"), "Onglets"], className="puce puce-lexique")
    en_avant = html.Span("En avant", className="puce puce-en-avant")
    return html.Div([
        html.Section([
            html.H1("Les pénuries de médicaments en Europe", className="titre-accueil"),
            html.Div("Analyse exploratoire de sept registres nationaux · focus sur la France", className="sous-titre-accueil"),
        ], className="c-hero"),
        html.Section([html.Div([
            html.Div([html.H3("Enjeux de santé publique", className="titre-texte"),
                      html.P("Une pénurie de médicament interrompt la continuité des soins : le patient doit différer "
                             "son traitement, le modifier ou recourir à une alternative thérapeutique parfois moins "
                             "adaptée, et certaines molécules n'en ont aucune. Médecins et pharmaciens doivent en "
                             "outre organiser les substitutions. En France, les déclarations de rupture ou de risque "
                             "de rupture adressées à l'ANSM sont passées d'environ 1 500 en 2019 à près de 3 900 en "
                             "2025.")]),
            html.Div([html.H3("Problématique et démarche", className="titre-texte"),
                      html.P("À partir des registres officiels de sept agences nationales du médicament, nous étudions "
                             "la dynamique temporelle des pénuries, leur concentration sur certaines substances, leur "
                             "durée et leur propagation entre pays. La France constitue le cas central : c'est le seul "
                             "pays pour lequel nous disposons de l'ensemble des médicaments commercialisés et de leurs "
                             "volumes de vente. L'analyse y est prolongée à la gravité des épisodes (une alerte "
                             "précède-t-elle une rupture avérée ?) et aux causes déclarées par les laboratoires.")]),
        ], className="textes-accueil")], className="case c-themes"),
        case("Guide de lecture", [html.Div([
            symbole(onglets, ["Barre latérale : les ", html.B("onglets"), ", ordonnés du général (Vue d'ensemble) "
                              "au particulier (Substance), puis les conclusions et les sources."]),
            symbole(lexique, "En bas de la barre latérale : définitions des notions statistiques et du vocabulaire "
                             "du domaine."),
            symbole(info("Comme ceci : chaque carte a son « i »."), "Au survol, le « i » précise ce que représente la carte et comment l'interpréter."),
            symbole(action("Cliquez un pays"), "Le graphique est interactif : un clic met un élément en avant ou en ouvre le détail."),
            symbole(filtre, "La carte dépend des filtres globaux (période, pays) ; l'étiquette rappelle leur valeur."),
            symbole(fixe, "La carte porte sur l'ensemble des données et ne dépend pas des filtres."),
            symbole(terme("mot souligné", "Comme ceci : la définition s'affiche au survol."),
                    "Terme technique : sa définition s'affiche au survol."),
            symbole(en_avant, "« En avant » : met un pays en évidence dans tous les graphiques ; ↺ rétablit les "
                              "filtres d'origine."),
        ], className="legende-symboles")], classe="c-symboles"),
    ], className="ecran accueil")


def ligne_source(champs, classe):
    return html.Div([html.Div(c, className=f"col-{i}") for i, c in enumerate(champs)], className=f"ligne-source {classe}")


def adresse(url):
    """Adresse affichée sans « https:// », cliquable (nouvel onglet, sans transmettre la page d'origine)."""
    return html.A(url, href="https://" + url, target="_blank", rel="noopener noreferrer", className="adresse")


def vue_sources():
    """Sources : chaque registre, chaque table complémentaire, avec organisme, contenu, période et adresse."""
    registres = [ligne_source([html.B(pays), [html.Div(ag, className="agence"), html.Div(contenu, className="contenu-source")],
                               periode, [adresse(url), html.Div(comment, className="comment-source")]], "r")
                 for pays, ag, contenu, periode, url, comment in REGISTRES]
    complements = [ligne_source([html.B(nom), [html.Div(org, className="agence"), html.Div(contenu, className="contenu-source")],
                                 periode, [adresse(url), html.Div("Sert à : " + usage, className="comment-source")]], "r")
                   for nom, org, contenu, periode, url, usage in COMPLEMENTS]
    entete = ligne_source(["", "Organisme et contenu", "Depuis", "Adresse et mode de collecte"], "t")
    return html.Div([
        case("Les sept registres de pénuries", [entete, *registres], classe="c-registres", large=True,
             aide="Une agence par pays. Chacune publie ce qu'elle veut : on compare les évolutions, pas les niveaux."),
        case("Données françaises et références", [ligne_source(["", "Organisme et contenu", "Période", "Adresse et usage"], "t"),
                                                  *complements], classe="c-complements", large=True,
             aide="Ce qui sert à relier chaque pénurie à une substance, à des ventes et à une cause."),
        case("Comment elles ont été obtenues", [html.Div([html.Div([html.B(t), html.Span(x)], className="point-source")
                                                          for t, x in COMMENT], className="points-source"),
                                                html.P(ECARTEES, className="note-ecartees")],
             classe="c-comment", large=True),
    ], className="ecran sources")


# ================================================================== routage
@app.callback(Output("barre-filtres", "className"), Input("onglet", "value"))
def barre_selon_onglet(onglet):
    """Profils et Conclusions portent sur toutes les données : les filtres y sont remplacés par une note."""
    return "barre-filtres" + (" masquee" if onglet in PAGES_SANS_FILTRES else "")


@app.callback(Output("vue", "children"), Input("onglet", "value"))
def afficher(onglet):
    return {"apercu": vue_apercu, "distributions": vue_distributions, "evolution": vue_evolution,
            "relations": vue_relations, "substance": vue_substance, "gravite": vue_gravite,
            "constats": vue_constats, "accueil": vue_accueil, "sources": vue_sources}[onglet]()


if __name__ == "__main__":
    import os
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
