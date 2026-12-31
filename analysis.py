import numpy as np, pandas as pd
rng=np.random.default_rng(41)
n_cp, days = 240, 90
rows=[]
for cp in range(n_cp):
    base=rng.lognormal(3.2,0.9); rating=rng.choice(['IG','HY','NR'],p=[.62,.28,.10])
    ce=base
    for d in range(days):
        shock=rng.normal(0,0.035); jump=rng.choice([0,0.28,-0.22],p=[.965,.02,.015])
        ce=max(0.05,ce*(1+shock+jump))
        pe=ce*rng.uniform(1.25,1.9); mpe=pe*rng.uniform(1.05,1.35); eepe=ce*rng.uniform(1.1,1.55)
        rows.append([cp,d,rating,ce,pe,mpe,eepe,ce*rng.uniform(.02,.09)])
df=pd.DataFrame(rows,columns=['cp','day','rating','CE','PE','MPE','EEPE','stress_loss'])
for c in ['CE','PE','MPE','EEPE','stress_loss']:
    df[c+'_chg']=df.groupby('cp')[c].pct_change()
    # dynamic threshold: max(10%, 3x rolling MAD proxy via rolling std)
    df[c+'_thr']=df.groupby('cp')[c+'_chg'].transform(lambda s: s.rolling(20,min_periods=10).std()*3).clip(lower=0.10)
    df[c+'_out']=df[c+'_chg'].abs()>df[c+'_thr']
out=df[df[['CE_out','PE_out','MPE_out','EEPE_out']].any(axis=1)]
explained=out[(out['CE_chg'].abs()>0.15)|(out['rating']=='HY')]
print(f"counterparties={n_cp} days={days} obs={len(df)}")
print(f"outlier_counterparty_days={len(out)} outlier_rate={len(out)/df.dropna().shape[0]*100:.1f}%")
print(f"top10_share_MPE={df[df.day==days-1].nlargest(10,'MPE')['MPE'].sum()/df[df.day==days-1]['MPE'].sum()*100:.1f}%")
print(f"HY_share_stress_loss={df[df.rating=='HY'].groupby('day')['stress_loss'].sum().mean()/df.groupby('day')['stress_loss'].sum().mean()*100:.1f}% HY_cp_share={(df[df.day==0].rating=='HY').mean()*100:.1f}%")
print(f"explained_by_jump_or_HY={len(explained)/len(out)*100:.1f}% median_abs_CE_chg_outliers={out['CE_chg'].abs().median()*100:.1f}%")
df.to_csv('exposure_panel.csv',index=False)
