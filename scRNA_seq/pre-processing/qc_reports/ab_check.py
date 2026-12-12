import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import preprocess_r2 as P
rows=[]
for ds in ["GSE138266","GSE194078"]:
    t=P.QC[ds]; raw=P.DATA/"RAW"/ds; meta=P.read_series_matrix(raw/f"{ds}_series_matrix.txt.gz"); pref=P.sample_prefixes(raw)
    for gsm,row in meta.iterrows():
        info=P.sample_annotation(ds,row)
        if info["diagnosis"] not in P.KEEP_DIAGNOSIS[ds]: continue
        a=P.read_10x_sample(raw,pref[gsm]); X=a.X
        ng=np.asarray((X>0).sum(1)).ravel(); tot=np.asarray(X.sum(1)).ravel()
        mtc=np.asarray(X[:,a.var_names.str.startswith("MT-")].sum(1)).ravel()
        pct=100*mtc/np.maximum(tot,1)
        base=(ng>=t["min_genes"])&(ng<=t["max_genes"])&(tot<=t["max_counts"])
        p=pct[ng>=100]; med=np.median(p); mad=1.4826*np.median(np.abs(p-med))
        r=dict(ds=ds,tissue=info["tissue"],cond=info["condition"],sample=row["title"])
        r["A_6_10"]=int((base&(pct<t["max_pct_mt"])).sum())
        for cap in (15,20):
            thr=min(med+3*mad,cap); r[f"B_cap{cap}"]=int((base&(pct<thr)).sum()); r[f"thr_cap{cap}"]=round(thr,1)
        rows.append(r)
df=pd.DataFrame(rows); pd.set_option("display.width",250)
g=df.groupby(["ds","tissue","cond"])[["A_6_10","B_cap15","B_cap20"]].sum(); g["B15_vs_A_%"]=(100*(g.B_cap15-g.A_6_10)/g.A_6_10).round(1); g["B20_vs_A_%"]=(100*(g.B_cap20-g.A_6_10)/g.A_6_10).round(1); print(g)
t=df.groupby(["tissue"])[["A_6_10","B_cap15","B_cap20"]].sum(); t["B15_vs_A_%"]=(100*(t.B_cap15-t.A_6_10)/t.A_6_10).round(1); print(t)
df["diff15_%"]=(100*(df.B_cap15-df.A_6_10)/df.A_6_10).round(1)
print(df.sort_values("diff15_%",key=abs,ascending=False).head(10)[["sample","cond","A_6_10","B_cap15","thr_cap15","diff15_%"]].to_string(index=False))
