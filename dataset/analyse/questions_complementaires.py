import pandas as pd, numpy as np
pd.set_option('display.width',200)
e=pd.read_parquet('data/clean/shortage_events.parquet')
e=e[(e.type_episode=='penurie')&(~e.doublon)&(e.anomalie_date=='aucune')&e.atc5.notna()&(~e.censure_gauche)].copy()
p=pd.read_parquet('data/final/panel_fr.parquet')
s=pd.read_parquet('data/clean/ansm_signalements.parquet')
print(s.columns.tolist()); print(e.pays.value_counts().to_dict())

print('\n=== A. DELAI : un pays publie-t-il AVANT la France ? (paires meme ATC5, +-180j)')
fr=e[e.pays=='FR'][['atc5','publication']].dropna()
for c in ['IT','SE','CZ','SK','NO','DE']:
    x=e[e.pays==c][['atc5','publication']].dropna()
    m=fr.merge(x,on='atc5',suffixes=('_fr','_x'))
    m['lag']=(m.publication_x-m.publication_fr).dt.days
    m=m[m.lag.abs()<=180]
    if len(m)<20: print(c,'trop peu',len(m)); continue
    # une paire par episode FR: l'episode etranger le plus proche
    m['a']=m.lag.abs(); m=m.sort_values('a').drop_duplicates(['atc5','publication_fr'])
    print(c,'paires',len(m),'| etranger AVANT la France:',round((m.lag<0).mean()*100),'% | lag median (j, <0 = etranger avant):',int(m.lag.median()))

print('\n=== B. SAISONNALITE (signalements ANSM par mois civil, 2019-2025)')
dc=[c for c in s.columns if 'date' in c.lower()][0]
s['mo']=pd.to_datetime(s[dc]).dt.month; s['an']=pd.to_datetime(s[dc]).dt.year
t=s.groupby(['an','mo']).size().unstack(); t=t.div(t.mean(axis=1),axis=0)
print((t.mean()*100).round(0).astype(int).to_dict())

print('\n=== C. DUREE (France, pages ANSM, episodes termines)')
f=e[(e.pays=='FR')&e.duree_j.notna()&(~e.en_cours)&(e.fin_connue_le.notna())].copy()
f['d']=f.duree_j.astype(float); f['atc1']=f.atc5.str[0]
print('n',len(f),'median j',f.d.median(),'| >90j:',round((f.d>90).mean()*100),'% | >365j:',round((f.d>365).mean()*100),'%')
print(f.groupby('atc1').d.agg(['size','median']).query('size>=15').sort_values('median').round(0).T.to_string())
print(f.groupby('gravite',observed=True).d.agg(['size','median']).round(0).T.to_string())

print('\n=== D. CAUSES par pays (% des episodes a cause connue)')
k=e[e.cause_connue]
print((pd.crosstab(k.pays,k.cause,normalize='index')*100).round(0).astype(int).to_string())
print('duree mediane (j) par cause, Suede+Tchequie+Slovaquie')
z=e[e.pays.isin(['SE','CZ','SK'])&e.cause_connue&e.duree_j.notna()&(e.duree_j>=0)&(~e.en_cours)]
print(z.groupby('cause',observed=True).duree_j.agg(['size','median']).round(0).T.to_string())

print('\n=== E. MARCHE : taux de NOUVELLE rupture (substances calmes 12m, cible_nouvelle_pub_12m)')
c=p[p.calme_pub_12m==1].copy() if p.calme_pub_12m.dtype!=bool else p[p.calme_pub_12m].copy()
print('lignes calmes',len(c),'taux base',round(c.cible_nouvelle_pub_12m.mean()*100,1),'%')
for v,b in [('mkt_nb_titulaires',[0,1,2,4,8,1000]),('mkt_nb_generiques',[-1,0,2,6,15,1000]),('prix_boite_pub',[0,2,5,10,30,1e6])]:
    c['b']=pd.cut(c[v],b)
    print(v); print(c.groupby('b',observed=True).cible_nouvelle_pub_12m.agg(['size','mean']).assign(mean=lambda d:(d['mean']*100).round(1)).T.to_string())

print('\n=== F. CLASSES (ATC niveau 1) : part de substance-mois avec une rupture dans 3 mois')
p['atc1']=p.atc5.str[0]
g=p.groupby('atc1').cible.agg(['size','mean']); g['mean']=(g['mean']*100).round(0)
print(g.query('size>=500').sort_values('mean',ascending=False).T.to_string())

print('\n=== G. PERSISTANCE : P(rupture dans 3 mois) selon passe recent')
p['dernier']=pd.cut(p.sig_mois_depuis_pub,[-1,3,6,12,24,1000])
print((p.groupby('dernier',observed=True).cible.mean()*100).round(0).to_dict())

print('\n=== H. SYNCHRONIE : % des substances en penurie a l\'etranger en 2024 aussi en penurie en France en 2024')
yr=e[e.publication.dt.year==2024]; frs=set(yr[yr.pays=='FR'].atc5)
for c in ['IT','SE','CZ','SK']:
    xs=set(yr[yr.pays==c].atc5); print(c,len(xs),'substances | dont aussi FR:',round(len(xs&frs)/len(xs)*100),'%')
print('FR 2024:',len(frs),'substances')
