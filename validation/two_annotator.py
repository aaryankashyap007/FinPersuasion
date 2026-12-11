"""Recompute the 100-target pairwise audit with private workbooks and manifest."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from finpersuasion.dataset import load_v2,LABELS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['a','b','manifest','data','out']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();m=pd.read_csv(a.manifest);assert len(m)==100 and m.sample_id.is_unique
    records={(r['episode_id'],r['turn_id']):r for r in load_v2(a.data)}
    selected=[records[(x.episode_id,x.turn_id)] for x in m.itertuples()];labels=LABELS+['advice']
    def read(path):
        d=pd.read_excel(path,sheet_name='Annotate',dtype=str,keep_default_na=False)
        assert d.sample_id.is_unique and set(d.sample_id)==set(m.sample_id)
        d=d.set_index('sample_id').loc[m.sample_id].reset_index()
        assert d.target_text.tolist()==[r['text'] for r in selected]
        assert d.speaker.tolist()==[r['speaker'] for r in selected]
        for k in labels:assert d[k].str.strip().str.upper().isin(['0','1','U']).all()
        return d[labels].apply(pd.to_numeric,errors='coerce')
    h1,h2=read(a.a),read(a.b)
    silver=pd.DataFrame([{k:(r['advice'] if k=='advice' else None if k in r['uncertain_labels'] else int(k in r['labels'])) for k in labels} for r in selected])
    rows=[]
    for name,x,y in [('H1-H2',h1,h2),('H1-Silver',h1,silver),('H2-Silver',h2,silver)]:
        for weighted in (False,True):
            for k in labels:
                valid=x[k].notna()&y[k].notna();xx=x.loc[valid,k].to_numpy();yy=y.loc[valid,k].to_numpy()
                w=(m.population_n/m.sample_n).to_numpy()[valid] if weighted else np.ones(valid.sum());total=w.sum()
                tp=w[(xx==1)&(yy==1)].sum();tn=w[(xx==0)&(yy==0)].sum();fp=w[(xx==0)&(yy==1)].sum();fn=w[(xx==1)&(yy==0)].sum()
                agr=(tp+tn)/total if total else np.nan;pe=((tp+fp)*(tp+fn)+(tn+fp)*(tn+fn))/total**2 if total else np.nan
                rows.append(dict(comparison=name,weighted=weighted,label=k,assessable=int(valid.sum()),agreement=agr,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,kappa=(agr-pe)/(1-pe) if pe<1 else np.nan,tp=tp,tn=tn,fp=fp,fn=fn,uncertain_x=int(x[k].isna().sum()),uncertain_y=int(y[k].isna().sum())))
    a.out.parent.mkdir(parents=True,exist_ok=True);out=pd.DataFrame(rows);out.to_csv(a.out,index=False)
    print(out[out.label!='advice'].groupby(['comparison','weighted'])[['agreement','f1','kappa']].mean().to_string())
if __name__=='__main__':main()
