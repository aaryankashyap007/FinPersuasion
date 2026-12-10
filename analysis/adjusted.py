"""Reconstructed analysis, not the historical model. Run with the compact v2 ZIP."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

p=argparse.ArgumentParser(); p.add_argument('dataset_zip'); p.add_argument('--out',default='results'); args=p.parse_args()
out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(args.dataset_zip) as z:
    d=pd.DataFrame([json.loads(l) for n in z.namelist() if n.endswith('.jsonl') for l in z.read(n).splitlines()])
d=d[(d.section=='interview') & d.speaker.isin(['host','guest']) & ~d.text.str.contains('[unclear]',regex=False,case=False)].sort_values(['episode_id','turn_id']).copy()
d['pos']=d.groupby('episode_id').cumcount()/d.groupby('episode_id').turn_id.transform('size')
d=d[(d.speaker=='host') & d.advice.isin([0,1])].copy()
d['words']=d.text.str.split().str.len(); d['logwords']=np.log1p(d.words)
lo=max(d.groupby('advice').words.quantile(.05)); hi=min(d.groupby('advice').words.quantile(.95))
features=sorted(set(x for row in d.labels for x in row)); assert len(features)==12
for name, subset in [('full',d),('overlap',d[d.words.between(lo,hi)])]:
    rows=[]
    for f in features:
        q=subset[~subset.uncertain_labels.apply(lambda v:f in v)].copy(); q['y']=q.labels.apply(lambda v:int(f in v))
        m=smf.ols('y ~ advice + bs(logwords, df=4) + bs(pos, df=4) + C(episode_id)',q).fit(cov_type='cluster',cov_kwds={'groups':q.episode_id},use_t=True)
        ci=m.conf_int().loc['advice']; rates=q.groupby('advice').y.mean()
        rows.append(dict(feature=f,n=len(q),n_advice=int(q.advice.sum()),episodes=q.episode_id.nunique(),raw_advice_pct=100*rates[1],raw_nonadvice_pct=100*rates[0],adjusted_pp=100*m.params.advice,ci_low_pp=100*ci.iloc[0],ci_high_pp=100*ci.iloc[1],p=m.pvalues.advice))
    res=pd.DataFrame(rows); res['p_holm']=multipletests(res.p,method='holm')[1]; res.to_csv(out/f'{name}.csv',index=False)
    print(name,len(subset),subset.advice.value_counts().to_dict()); print(res.to_string(index=False))
print('Overlap bounds (words):',lo,hi)
