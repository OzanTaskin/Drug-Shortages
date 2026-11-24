"""Régénère les figures du deck à partir de dashboard/donnees/ (lancer depuis la racine du projet)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.cluster.hierarchy import linkage, leaves_list
D = "dashboard/donnees/"; O = "livrables/livrable2/presentation/assets/"
NAVY, GRID = "#1e3a8a", "#d9dee9"
CPAL = {"FR":"#1e3a8a","IT":"#059669","DE":"#d97706","NO":"#7c3aed","SE":"#0891b2","CZ":"#dc2626","SK":"#64748b"}
plt.rcParams.update({"font.family":"Helvetica","font.size":15,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#94a3b8","axes.grid":True,"grid.color":GRID,"grid.linewidth":.7,"axes.axisbelow":True})
def save(fig, n): fig.savefig(O+n, dpi=150, bbox_inches="tight", transparent=False, facecolor="white"); plt.close(fig)

s = pd.read_parquet(D+"serie_pays.parquet"); s["mois"] = pd.to_datetime(s["mois"])
# 1 couverture
fig, ax = plt.subplots(figsize=(10,4.2))
g = s.groupby("pays").mois.agg(["min","max"]).loc[["FR","IT","DE","NO","SE","CZ","SK"]][::-1]
for i,(p,r) in enumerate(g.iterrows()): ax.barh(i, (r["max"]-r["min"]).days, left=r["min"], color=CPAL[p], height=.55)
ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index); ax.grid(axis="y", visible=False)
ax.set_title("Période observée par pays", loc="left", fontweight="bold"); save(fig,"couverture.png")
# 2 indice 2022=100
fig, ax = plt.subplots(figsize=(10,4.6))
for p,d in s.groupby("pays"):
    b = d[d.mois.dt.year==2022].en_cours.mean()
    if np.isnan(b) or b==0: continue
    d = d.sort_values("mois"); ax.plot(d.mois, d.en_cours.rolling(3,min_periods=1).mean()/b*100, color=CPAL[p], lw=2.4, label=p)
ax.axhline(100, color="#94a3b8", lw=1, ls="--"); ax.set_ylabel("Indice (2022 = 100)")
ax.legend(ncol=6, frameon=False, loc="upper left"); ax.set_title("Pénuries en cours, indice 2022 = 100", loc="left", fontweight="bold")
save(fig,"indice.png")
# 3 carte de chaleur ATC2 x trimestre (signalements)
c = pd.read_parquet(D+"classes_mois.parquet"); c = c[(c.source=="signalements")&(c.taille>=5)].copy()
c["mois"] = pd.to_datetime(c["mois"]); c["t"] = c.mois.dt.to_period("Q").dt.start_time
pv = c.pivot_table(index="atc2", columns="t", values="n", aggfunc="sum", fill_value=0)
pv = pv.loc[pv.sum(axis=1).sort_values(ascending=False).index[:30]]
pv = pv.iloc[leaves_list(linkage(np.log1p(pv.values), "average"))]
fig, ax = plt.subplots(figsize=(10,6.4))
im = ax.imshow(np.where(pv.values>0, pv.values, np.nan), aspect="auto", cmap="Blues", norm=LogNorm(vmin=1, vmax=pv.values.max()))
ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index, fontsize=11); ax.grid(False)
yrs = [i for i,t in enumerate(pv.columns) if t.month==1]; ax.set_xticks(yrs); ax.set_xticklabels([pv.columns[i].year for i in yrs])
fig.colorbar(im, ax=ax, label="signalements (échelle log)", shrink=.8)
ax.set_title("Signalements ANSM : 30 classes ATC2 × trimestre", loc="left", fontweight="bold"); save(fig,"heatmap.png")
# 4 durées
e = pd.read_parquet(D+"episodes.parquet"); e = e[(~e.en_cours)&(e.duree_j>0)]
ordre = ["FR","IT","DE","NO","SE","CZ","SK"]
fig, ax = plt.subplots(figsize=(10,4.6))
bp = ax.boxplot([e[e.pays==p].duree_j for p in ordre], tick_labels=ordre, vert=False, patch_artist=True, showfliers=False, whis=(5,95), medianprops=dict(color="white",lw=2))
for patch,p in zip(bp["boxes"],ordre): patch.set_facecolor(CPAL[p])
ax.set_xscale("log"); ax.set_xlabel("durée d'une pénurie terminée (jours, échelle log)"); ax.invert_yaxis()
ax.set_title("Durées : de quelques jours à plusieurs années", loc="left", fontweight="bold"); save(fig,"durees.png")
print("ok", sorted(__import__("os").listdir(O)))

# ── Figures des vues « prédire » (mêmes calculs que dashboard/prediction.py) ──
import sys; sys.path.insert(0, "dashboard")
from prediction import VARIABLES, FAMILLES, wilson, auc
P = pd.read_parquet(D+"panel_pred.parquet"); P["mois"] = pd.to_datetime(P["mois"])
SUB = pd.read_parquet(D+"substances.parquet").set_index("atc5")["nom"].to_dict()
JC = {"entrainement":"#dbe6f7","validation":"#fde7d9","test":"#d9f2e8"}
def bandes(ax):
    q = P.drop_duplicates("mois").sort_values("mois"); b = (q.jeu != q.jeu.shift()).cumsum()
    for _, g in q.groupby(b):
        j = g.jeu.iat[0]
        if j in JC: ax.axvspan(g.mois.min()-pd.Timedelta(days=15), g.mois.max()+pd.Timedelta(days=15), color=JC[j], lw=0, zorder=0)
# 5 persistance
g = P.assign(grp=np.where(P.sig_cumul_pub>0,"Déjà signalée","Jamais signalée")).groupby(["mois","grp"]).cible.mean().unstack()*100
fig, ax = plt.subplots(figsize=(10,4.4)); bandes(ax)
ax.plot(g.index, g["Déjà signalée"], color=CPAL["FR"], lw=2.6, label="Déjà signalée"); ax.plot(g.index, g["Jamais signalée"], color=CPAL["IT"], lw=2.6, label="Jamais signalée")
ax.set_ylabel("part de positifs (%)"); ax.set_ylim(0); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("Signalement dans les 3 mois selon l'historique", loc="left", fontweight="bold"); save(fig,"pred_persistance.png")
# 6 nouvelles vs actives
pos = P[P.cible==1].groupby(["mois","calme_12m"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(10,4.4)); bandes(ax)
ax.bar(pos.index, pos[0], width=25, color=CPAL["FR"], label="Substance déjà active"); ax.bar(pos.index, pos[1], bottom=pos[0], width=25, color=CPAL["IT"], label="Calme depuis 12 mois (nouvelle)")
ax.set_ylabel("substances positives"); ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set_title("Positifs par mois : actifs ou nouveaux", loc="left", fontweight="bold"); save(fig,"pred_nouvelles.png")
# 7 classement AUC (cible sans fuite)
d = P[(P.jeu!="ecart")&(P.calme_pub_12m==1)]; y="cible_nouvelle_pub_12m"
a_, t_ = d[d.jeu.isin(["entrainement","validation"])], d[d.jeu=="test"]
r = pd.DataFrame([{"c":c,"app":auc(a_[c],a_[y]),"test":auc(t_[c],t_[y])} for c in VARIABLES]).dropna(subset=["app"])
r["f"] = (r.app-.5).abs(); r = r.sort_values("f").tail(18)
fig, ax = plt.subplots(figsize=(10,6.2)); cols = [FAMILLES[VARIABLES[c][1]] for c in r.c]
ax.scatter(r.app, range(len(r)), c=cols, s=90, zorder=3); ax.scatter(r.test, range(len(r)), facecolors="none", edgecolors=cols, marker="D", s=80, linewidths=2, zorder=3)
ax.set_yticks(range(len(r))); ax.set_yticklabels([VARIABLES[c][0] for c in r.c], fontsize=12); ax.axvline(.5, color="#94a3b8", ls=":"); ax.grid(axis="y", visible=False)
ax.set_xlabel("AUC univariée (points : entraînement + validation, losanges : test)")
ax.set_title("18 variables les plus liées aux nouvelles pénuries", loc="left", fontweight="bold"); save(fig,"pred_classement.png")
# 8 taux par classe : nb de laboratoires titulaires
x = d[d.jeu!="test"].copy(); x["c"] = pd.qcut(x.mkt_nb_titulaires, 8, duplicates="drop")
gg = x.groupby("c", observed=True)[y].agg(["sum","size"]); lo, hi = wilson(gg["sum"], gg["size"]); tx = gg["sum"]/gg["size"]*100
lab = x.groupby("c", observed=True).mkt_nb_titulaires.agg(["min","max"]).apply(lambda q: f"{q['min']:.0f}" if q["min"]==q["max"] else f"{q['min']:.0f}–{q['max']:.0f}", axis=1)
fig, ax = plt.subplots(figsize=(10,4.4)); ax.errorbar(range(len(gg)), tx, yerr=[tx-lo*100, hi*100-tx], fmt="o-", color=CPAL["IT"], lw=2.6, ms=8, capsize=4)
ax.axhline(x[y].mean()*100, color="#94a3b8", ls=":"); ax.set_xticks(range(len(gg))); ax.set_xticklabels(lab); ax.set_ylim(0)
ax.set_xlabel("nombre de laboratoires titulaires"); ax.set_ylabel("taux de nouvelles pénuries (%)")
ax.set_title("Plus il y a de laboratoires, plus le taux monte", loc="left", fontweight="bold"); save(fig,"pred_facteur.png")
# 9 signaux européens
d2 = P[(P.jeu!="ecart")&(P.calme_pub_12m==1)]
SIG = [("it_affichee_3m","Italie","it_couvert"),("no_nouvelle_3m","Norvège","no_couvert"),("se_nouvelle_3m","Suède",None),("cz_nouvelle_3m","Tchéquie",None),("sk_nouvelle_3m","Slovaquie",None),("fr_part_classe_3m","Voisine (Q1)",None)]
fig, ax = plt.subplots(figsize=(10,4.6)); w = .38
for i,(c,l,cv) in enumerate(SIG):
    q = d2[d2[cv]==1] if cv else d2; s = (q[c]>0)
    for v,col,off in ((0,"#cbd5e1",-w/2),(1,CPAL["IT"],w/2)):
        k, n = q.loc[s==v, y].sum(), (s==v).sum(); p = k/n*100; lo_, hi_ = wilson(np.array([k]), np.array([n]))
        ax.bar(i+off, p, w, color=col, yerr=[[p-lo_[0]*100],[hi_[0]*100-p]], capsize=3, ecolor="#475569")
ax.set_xticks(range(len(SIG))); ax.set_xticklabels([s[1] for s in SIG]); ax.set_ylabel("taux de nouvelles pénuries (%)")
ax.bar([0],[0],color="#cbd5e1",label="signal éteint"); ax.bar([0],[0],color=CPAL["IT"],label="signal allumé"); ax.set_ylim(0,34); ax.legend(frameon=False, loc="upper center", ncol=2)
ax.set_title("Signal allumé ou éteint : taux de nouvelles pénuries en France", loc="left", fontweight="bold"); save(fig,"pred_signaux.png")
# 10 décalage
sp = pd.read_parquet(D+"serie_pays.parquet").assign(mois=lambda z: pd.to_datetime(z.mois)).pivot(index="mois", columns="pays", values="nouvelles").sort_index()
det = np.log1p(sp) - np.log1p(sp).rolling(12, min_periods=6, center=True).mean()
fig, ax = plt.subplots(figsize=(10,4.6)); tail = []
for p in ["IT","DE","NO","SE","CZ","SK"]:
    ks, cs = [], []
    for k in range(-6,13):
        ok = pd.concat([det["FR"], det[p].shift(k)], axis=1).dropna()
        if len(ok)>=24: ks.append(k); cs.append(ok.iloc[:,0].corr(ok.iloc[:,1])); tail.append(len(ok))
    ax.plot(ks, cs, "o-", color=CPAL[p], lw=2, ms=4, label=p)
th = 2/np.sqrt(np.median(tail)); ax.axhspan(-th, th, color="#e2e8f0", zorder=0); ax.axvline(0, color="#94a3b8", ls=":")
ax.set_xlabel("décalage k (mois) : positif = le pays précède la France"); ax.set_ylabel("corrélation"); ax.legend(frameon=False, ncol=6, loc="upper left")
ax.set_title("Aucun pays ne précède nettement la France", loc="left", fontweight="bold"); save(fig,"pred_decalage.png")
# 11 trajectoire (substance avec le plus de mois positifs parmi 5 suivies)
a = "J01CA04" if "J01CA04" in P.atc5.values else P.groupby("atc5").cible.sum().idxmax(); q = P[P.atc5==a].sort_values("mois")
rows = [("Cible (3 mois)",q.cible),("Affichée ANSM",(q.fr_affichee_3m>0)*1.0),("Voisine en pénurie",(q.fr_autres_classe_3m>0)*1.0),
        ("Italie",q.it_affichee_3m.where(q.it_couvert==1)),("Norvège",q.no_nouvelle_3m.where(q.no_couvert==1)),("Suède",q.se_nouvelle_3m*1.0),
        ("Tchéquie",q.cz_nouvelle_3m*1.0),("Slovaquie",q.sk_nouvelle_3m*1.0)]
Z = np.array([v.astype(float).values for _,v in rows]); fig, ax = plt.subplots(figsize=(10,4.4))
cm = plt.get_cmap("Blues").copy(); cm.set_bad("#d6d9de"); ax.imshow(np.ma.masked_invalid(Z), aspect="auto", cmap=cm, vmin=0, vmax=1.25)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.grid(False)
ti = [i for i,m in enumerate(q.mois) if m.month==1]; ax.set_xticks(ti); ax.set_xticklabels([q.mois.iat[i].year for i in ti])
ax.set_title(f"{SUB.get(a,a)} : cible et signaux, mois par mois (gris = pays non couvert)", loc="left", fontweight="bold", fontsize=14); save(fig,"pred_trajectoire.png")
print("ok2", a)
