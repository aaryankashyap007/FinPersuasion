
"""Score independently completed workbooks. No scores until both are returned."""
import argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
F = ['benefit_framing','numerical_reasoning','contrast','risk_framing']
p=argparse.ArgumentParser()
p.add_argument('advice_xlsx');p.add_argument('features_xlsx')
p.add_argument('--manifest',required=True)
p.add_argument('--out',default='targeted_results')
a=p.parse_args()
m=pd.read_csv(a.manifest,dtype={'sample_id':str,'episode_id':str})
def read(path,cols):
    x=pd.read_excel(path,sheet_name='Annotate',dtype=str,keep_default_na=False)
    assert len(x)==200 and x.sample_id.is_unique and set(x.sample_id)==set(m.sample_id), 'ID mismatch'
    hashes=x.set_index('sample_id').target_text.map(lambda t:hashlib.sha256(t.encode()).hexdigest())
    assert hashes.reindex(m.sample_id).tolist()==m.text_sha256.tolist(),'Target text modified'
    for c in cols:
        x[c]=x[c].str.strip().str.upper()
        assert x[c].isin(['0','1','U']).all(),f'Invalid or incomplete: {c}'
    return x[['sample_id']+cols]
d=m.merge(read(a.advice_xlsx,['advice']),on='sample_id',validate='one_to_one').merge(read(a.features_xlsx,F),on='sample_id',validate='one_to_one')
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
d.to_csv(out/'joined_judgments_private.csv',index=False)
rows=[]
for source,ac,fc in [('human','advice',''),('silver','silver_advice','silver_')]:
    for f in F:
        q=d.copy()
        q['x']=pd.to_numeric(q[ac],errors='coerce')
        q['y']=pd.to_numeric(q[fc+f],errors='coerce')
        q=q[q.x.isin([0,1]) & q.y.isin([0,1])].copy()
        q['logwords']=np.log1p(q.words)
        for scheme in ['overlap_weight','unweighted','ipw']:
            q['w']=1.0 if scheme=='unweighted' else q[scheme]
            row=dict(source=source,feature=f,scheme=scheme,n=len(q),excluded=200-len(q),
                     n_advice=int(q.x.sum()),episodes=q.episode_id.nunique(),
                     weight_ess=q.w.sum()**2/(q.w**2).sum())
            if q.x.nunique()<2 or q.episode_id.nunique()<3:
                row['status']='insufficient groups';rows.append(row);continue
            means=q.groupby('x').apply(lambda g:np.average(g.y,weights=g.w))
            row['raw_pp']=100*(means[1]-means[0])
            row['both_advice_classes_strata']=int((q.groupby('stratum').x.nunique()==2).sum())
            try:
                model=smf.wls('y ~ x + C(stratum) + logwords + position',q,weights=q.w).fit(cov_type='cluster',cov_kwds={'groups':q.episode_id},use_t=True)
                if np.linalg.matrix_rank(model.model.exog)<model.model.exog.shape[1]:
                    raise ValueError('rank deficient design')
                ci=model.conf_int().loc['x']
                row.update(adjusted_pp=100*model.params.x,ci_low_pp=100*ci.iloc[0],ci_high_pp=100*ci.iloc[1],p=model.pvalues.x,status='ok')
            except Exception as e:row['status']=str(e)
            rows.append(row)
res=pd.DataFrame(rows)
res['p_holm']=np.nan
for _,sub in res.groupby(['source','scheme']):
    ix=sub.index[sub.p.notna()] if 'p' in sub else []
    if len(ix):res.loc[ix,'p_holm']=multipletests(res.loc[ix,'p'],method='holm')[1]
res.to_csv(out/'associations.csv',index=False)
print(res.to_string(index=False))
