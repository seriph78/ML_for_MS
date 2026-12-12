import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import preprocess_r2 as P
rows=[]
for ds in ["GSE138266","GSE194078"]:
    raw=P.DATA/"RAW"/ds; meta=P.read_series_matrix(raw/f"{ds}_series_matrix.txt.gz"); pref=P.sample_prefixes(raw)
    for gsm,row in meta.iterrows():
        info=P.sample_annotation(ds,row)
        if info["diagnosis"] not in P.KEEP_DIAGNOSIS[ds]: continue
        a=P.read_10x_sample(raw,pref[gsm])
        X=a.X; ng=np.asarray((X>0).sum(1)).ravel(); tot=np.asarray(X.sum(1)).ravel()
        mt=a.var_names.str.startswith("MT-"); mtc=np.asarray(X[:,mt].sum(1)).ravel()
        keep=ng>=100; pct=100*mtc[keep]/tot[keep]
        med=np.median(pct); mad=np.median(np.abs(pct-med))*1.4826
        r=dict(ds=ds,sample=row["title"],cond=info["condition"],cells=int(keep.sum()),
               med=med,q90=np.percentile(pct,90),q95=np.percentile(pct,95),q99=np.percentile(pct,99),
               mad3=med+3*mad,mad5=med+5*mad)
        for t in [6,10,15,20]: r[f"rm>{t}%"]=100*(pct>=t).mean()
        rows.append(r)
df=pd.DataFrame(rows).round(1)
pd.set_option("display.width",250); print(df.to_string(index=False))
print(df.groupby(["ds"])[["med","q95","mad3","mad5","rm>6%","rm>10%","rm>15%"]].median())
