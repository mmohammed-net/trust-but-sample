import os, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_corroboration import variant_hit, metrics_analytic
import run_ids2018_disjoint as ids, run_ciciomt_disjoint as cic
HERE=os.path.dirname(os.path.abspath(__file__))
TAUS=[0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.99]
out={}
# IDS light load: only needed cols
parts=[]
for di,day in enumerate(ids.DAYS):
    d=pd.read_csv(os.path.join(ids.DATA,f"{day}_TrafficForML_CICFlowMeter.csv"),low_memory=False,
        usecols=lambda c: c.strip() in ("Timestamp","Label","Protocol","Dst Port","Fwd Pkt Len Mean","Flow Duration","Tot Fwd Pkts"))
    d.columns=[c.strip() for c in d.columns]; d["day"]=di; parts.append(d)
df=pd.concat(parts,ignore_index=True); del parts
ts=pd.to_datetime(df["Timestamp"],format="mixed",errors="coerce")
ok=ts.notna().values; df=df[ok].reset_index(drop=True); ts=ts[ok].reset_index(drop=True)
y=(df["Label"]!="Benign").astype(np.int8).values; labels=df["Label"].astype(str).values; day=df["day"].values
fp_df=pd.DataFrame({"proto":pd.to_numeric(df["Protocol"],errors="coerce").fillna(-1).astype(int),
 "dport":pd.to_numeric(df["Dst Port"],errors="coerce").fillna(-1).astype(int),
 "a":np.digitize(pd.to_numeric(df["Fwd Pkt Len Mean"],errors="coerce").fillna(0).values,ids.FPLM_EDGES),
 "b":np.digitize(pd.to_numeric(df["Flow Duration"],errors="coerce").fillna(0).values,ids.DUR_EDGES),
 "c":np.digitize(pd.to_numeric(df["Tot Fwd Pkts"],errors="coerce").fillna(0).values,ids.TFP_EDGES)})
fp,_=pd.factorize(pd.MultiIndex.from_frame(fp_df)); fp=fp.astype(np.int64)
ts_sec=ts.values.astype("datetime64[s]").astype(float)
idx=np.arange(len(y)); te=idx[day>=2]; te=te[np.argsort(ts_sec[te],kind="stable")]
z=np.load(os.path.join(HERE,"corrob_ids_pred_cache.npz")); pred,bp=z["pred"],z["bp"]
assert len(pred)==len(te), (len(pred),len(te))
res={}
for tau in TAUS:
    for k,mode in [(1,"cum"),(3,"consec")]:
        hit,ins=variant_hit(fp[te],ts_sec[te],300.0,pred,bp,y[te],k,mode,tau)
        cell=metrics_analytic(hit,y[te],pred,labels[te],0.02); cell["insertions"]=ins
        res[f"tau{tau}_k{k}{mode}"]=cell
        m=cell["mean"]; print("IDS",tau,k,mode,round(m["benign_skip_rate"],4),round(100*m["recall_loss_vs_baseline"],3),ins,flush=True)
out["ids2018_day_disjoint_ttl300"]=res
del df,fp,ts
# CIC light
df=pd.read_csv(cic.DATA,low_memory=False)
y2=(df["label"]!="Benign").astype(np.int8).values; labels2=df["label"].astype(str).values; source=df["source_file"].astype(str).values
fp_tuple=pd.DataFrame({"a":cic.dominant_codes(df,cic.PROTOCOLS),"b":cic.dominant_codes(df,cic.SERVICES),
 "c":np.digitize(df["Duration"].fillna(0).values,cic.DUR_EDGES),
 "d":np.digitize(df["AVG"].fillna(0).values,cic.AVG_EDGES),
 "e":np.digitize(df["Number"].fillna(0).values,cic.NUM_EDGES)})
fp2,_=pd.factorize(pd.MultiIndex.from_frame(fp_tuple)); fp2=fp2.astype(np.int64)
test_sources=set()
for lab in sorted(set(labels2.tolist())):
    if lab=="Benign": continue
    files=sorted(set(source[labels2==lab].tolist()))
    if len(files)==1: test_sources.add(files[0])
    else:
        for i,f in enumerate(files):
            if i%3==2: test_sources.add(f)
benign_idx=np.where(labels2=="Benign")[0]; benign_test=set(benign_idx[len(benign_idx)//2:].tolist())
te2=np.array([i for i in range(len(df)) if source[i] in test_sources or i in benign_test]); te2=np.sort(te2)
z=np.load(os.path.join(HERE,"corrob_cic_pred_cache.npz")); pred2,bp2=z["pred"],z["bp"]
assert len(pred2)==len(te2)
res={}
for tau in TAUS:
    for k,mode in [(1,"cum"),(3,"consec")]:
        hit,ins=variant_hit(fp2[te2],np.arange(len(te2),dtype=float),1000.0,pred2,bp2,y2[te2],k,mode,tau)
        cell=metrics_analytic(hit,y2[te2],pred2,labels2[te2],0.02); cell["insertions"]=ins
        res[f"tau{tau}_k{k}{mode}"]=cell
        m=cell["mean"]; print("CIC",tau,k,mode,round(m["benign_skip_rate"],4),round(100*m["recall_loss_vs_baseline"],3),ins,flush=True)
out["ciciomt_attack_file_disjoint_ttl1000"]=res
with open(os.path.join(HERE,"conf_sweep_results.json"),"w") as f: json.dump(out,f,indent=2)
print("wrote conf_sweep_results.json")
