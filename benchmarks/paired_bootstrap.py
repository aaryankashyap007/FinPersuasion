"""Paired episode bootstrap on exported test predictions (silver labels)."""
import json
from pathlib import Path
import numpy as np
import argparse
p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); ROOT=p.parse_args().root
rows=[[json.loads(line) for line in (ROOT/f"{m}_seed42/test_predictions.jsonl").read_text().splitlines()] for m in ("xlmr","muril")]
a,b=rows
assert len(a)==len(b)==1133
assert all((x["episode_id"],x["turn_id"],x["reference"])==(y["episode_id"],y["turn_id"],y["reference"]) for x,y in zip(a,b))
labels=list(a[0]["reference"])
def arr(rows,key):
    return np.array([[(-1 if row[key][lab] is None else row[key][lab]) for lab in labels] for row in rows])
Y=arr(a,"reference")
episode=np.array([x["episode_id"] for x in a])
def metrics(c):
    t,fp,fn=np.moveaxis(c,-1,0)
    f=np.divide(2*t,2*t+fp+fn,out=np.zeros_like(t,dtype=float),where=(2*t+fp+fn)>0)
    return np.array([f.mean(),2*t.sum()/(2*t.sum()+fp.sum()+fn.sum())])
C=[]
for data in rows:
    P=arr(data,"prediction")
    c=np.stack([(Y==1)&(P==1),(Y==0)&(P==1),(Y==1)&(P==0)],axis=-1)
    C.append(np.array([c[episode==e].sum(axis=0) for e in np.unique(episode)]))
n=len(C[0])
rng=np.random.default_rng(42)
diff=np.array([metrics(C[0][ix].sum(axis=0))-metrics(C[1][ix].sum(axis=0)) for ix in rng.integers(0,n,size=(10000,n))])
result={"metrics":["macro_f1","micro_f1"],"difference":(metrics(C[0].sum(axis=0))-metrics(C[1].sum(axis=0))).tolist(),"ci_95":np.percentile(diff,[2.5,97.5],axis=0).tolist(),"resamples":10000,"seed":42,"episodes":n,"limitation":"Episode resampling quantifies test-set variation for these fixed model runs, not training-seed variation or accuracy against human gold."}
(ROOT/"paired_transformer_bootstrap.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
