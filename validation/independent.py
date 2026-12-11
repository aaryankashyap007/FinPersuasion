import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
F=['direct_address','technical_terminology','necessity_modality','numerical_reasoning','risk_framing','benefit_framing','contrast','empathy','hedging','high_certainty','knowledge_limitation','scenario_assumption']
AF=['benefit_framing','numerical_reasoning','contrast','risk_framing']
p=argparse.ArgumentParser()
p.add_argument('a');p.add_argument('b');p.add_argument('--manifest-dir',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--pred',action='append',default=[]);p.add_argument('--out',default='results')
a=p.parse_args(); root=a.manifest_dir; out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
m=pd.read_csv(root/'association_manifest.csv',keep_default_na=False)
t=pd.read_csv(root/'test_manifest.csv',keep_default_na=False)
def read(path,sheet,cols,manifest):
    d=pd.read_excel(path,sheet_name=sheet,dtype=str,keep_default_na=False)
    assert d.sample_id.is_unique and set(d.sample_id)==set(manifest.sample_id),'IDs changed or incomplete'
    assert d.set_index('sample_id').target_text.map(lambda v:hashlib.sha256(v.encode()).hexdigest()).reindex(manifest.sample_id).tolist()==manifest.text_sha256.tolist(),'Text changed'
    for c in cols:
        d[c]=d[c].str.strip().str.upper()
        assert d[c].isin(['1','0','U']).all(),f'Invalid or missing {c}'
    return d[['sample_id']+cols]
q=m.merge(read(a.a,'Association',['advice'],m),on='sample_id').merge(read(a.b,'Association',AF,m),on='sample_id')
res=[]
for f in AF:
    d=q.copy()
    for c in ['advice',f,'silver_advice','silver_'+f]:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d.dropna(subset=['advice',f,'silver_advice','silver_'+f]).copy()
    d['logwords']=np.log1p(d.words)
    for src,x,y in [('human','advice',f),('silver','silver_advice','silver_'+f)]:
        d['x']=d[x];d['y']=d[y]
        row=dict(source=src,feature=f,n=len(d),positives=int(d.x.sum()),episodes=d.episode_id.nunique())
        try:
            fit=smf.wls('y ~ x + C(stratum) + logwords + position',d,weights=d.overlap_weight).fit(cov_type='cluster',cov_kwds={'groups':d.episode_id},use_t=True)
            assert np.linalg.matrix_rank(fit.model.exog)==fit.model.exog.shape[1]
            lo,hi=fit.conf_int().loc['x']
            row.update(pp=100*fit.params.x,lo=100*lo,hi=100*hi,p=fit.pvalues.x,status='ok')
        except Exception as e:row.update(p=np.nan,status=str(e))
        res.append(row)
r=pd.DataFrame(res);r['holm']=np.nan
for _,g in r.groupby('source'):
    # Keep multiplicity family of four even if a fit fails.
    adj=multipletests(g.p.fillna(1),method='holm')[1]
    r.loc[g.index,'holm']=np.where(g.p.notna(),adj,np.nan)
r.to_csv(out/'association.csv',index=False)
# Validate alignment of the private manifests to the exact supplied snapshot.
from finpersuasion.dataset import load_v2, eligible, vector
records={(z['episode_id'],z['turn_id']):z for z in load_v2(a.data) if eligible(z)}
for manifest in (m,t):
    for z in manifest.itertuples():
        record=records[(str(z.episode_id),int(z.turn_id))]
        assert hashlib.sha256(record['text'].encode()).hexdigest()==z.text_sha256, 'Manifest/source mismatch'
second=t[t.second_review.astype(str).str.lower()=='true'].copy()
A=t.merge(read(a.a,'Heldout_Test',F,t),on='sample_id')
B=second.merge(read(a.b,'Heldout_Test',F,second),on='sample_id')
B['ipw']=B.cell_N/B.groupby('stratum').sample_id.transform('size')
def metrics(ref,pred,comparison,weights):
    rows=[]
    for f in F:
        y=pd.to_numeric(ref[f],errors='coerce')
        z=pd.to_numeric(pred[f],errors='coerce')
        use=y.isin([0,1])&z.isin([0,1])
        for scheme,w in [('unweighted',np.ones(len(y))),('weighted',np.array(weights))]:
            yy=y[use].to_numpy();zz=z[use].to_numpy();ww=w[use.to_numpy()]
            tp=ww[(yy==1)&(zz==1)].sum();fp=ww[(yy==0)&(zz==1)].sum();fn=ww[(yy==1)&(zz==0)].sum()
            # Do not silently score labels without positive reference support as zero.
            f1=2*tp/(2*tp+fp+fn) if tp+fn>0 else np.nan
            agr=ww[yy==zz].sum()/ww.sum() if ww.sum() else np.nan
            py=ww[yy==1].sum()/ww.sum() if ww.sum() else np.nan
            pz=ww[zz==1].sum()/ww.sum() if ww.sum() else np.nan
            pe=py*pz+(1-py)*(1-pz)
            k=(agr-pe)/(1-pe) if pe<1 else np.nan
            rows.append(dict(comparison=comparison,scheme=scheme,feature=f,n=int(use.sum()),human_positive=int((yy==1).sum()),f1=f1,agreement=agr,kappa=k))
    return rows
rows=[]
common=B.merge(A[['sample_id']+F],on='sample_id',suffixes=('','_a'))
rows+=metrics(common,common[[f+'_a' for f in F]].rename(columns={f+'_a':f for f in F}),'B_vs_A',common.ipw)
for arg in a.pred:
    name,path=arg.split('=',1);pred={}
    for line in open(path,encoding='utf-8'):
        x=json.loads(line);k=(str(x['episode_id']),int(x['turn_id']))
        assert k not in pred,'Duplicate prediction'
        record=records[k]; assert record['split']=='test'
        expected=dict(zip(F,[None if v<0 else v for v in vector(record,F)]))
        assert x.get('reference')==expected, 'Prediction reference does not match the dataset'
        pred[k]=x['prediction']
    assert set(pred)=={k for k,v in records.items() if v['split']=='test'}, 'Expected complete screened test predictions'
    assert all((str(x.episode_id),int(x.turn_id)) in pred for x in t.itertuples()),'Missing held-out predictions'
    for tag,d in [('A',A),('B',B)]:
        z=pd.DataFrame([pred[(str(x.episode_id),int(x.turn_id))] for x in d.itertuples()],index=d.index)
        assert set(F)<=set(z.columns) and z[F].isin([0,1]).all().all(),'Nonbinary predictions'
        rows+=metrics(d,z,name+'_vs_'+tag,d.ipw)
r=pd.DataFrame(rows);r.to_csv(out/'test_by_feature.csv',index=False)
r.groupby(['comparison','scheme']).agg(macro_f1=('f1','mean'),defined_features=('f1','count'),mean_agreement=('agreement','mean'),mean_kappa=('kappa','mean')).to_csv(out/'test_summary.csv')
print('Saved association and human-reference results. No model tuning performed.')
