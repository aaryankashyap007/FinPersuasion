"""Post-hoc sensitivity analyses of the fixed silver dataset; no new labels."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.special import expit
from scipy.optimize import linear_sum_assignment
from scipy.stats import t
from patsy import build_design_matrices
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('dataset_zip'); p.add_argument('--out',default='results'); a=p.parse_args(); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.dataset_zip) as z:
 d=pd.DataFrame([json.loads(l) for n in z.namelist() if n.endswith('.jsonl') for l in z.read(n).splitlines()])
d=d[(d.section=='interview')&d.speaker.isin(['host','guest'])&~d.text.str.contains('[unclear]',regex=False,case=False)].sort_values(['episode_id','turn_id']).copy()
d['pos']=d.groupby('episode_id').cumcount()/d.groupby('episode_id').turn_id.transform('size')
d=d[(d.speaker=='host')&d.advice.isin([0,1])].copy();d['words']=d.text.str.split().str.len();d['logwords']=np.log1p(d.words)
assert len(d)==3860 and d.advice.sum()==677
features=sorted({x for row in d.labels for x in row}); assert len(features)==12
lo=max(d.groupby('advice').words.quantile(.05));hi=min(d.groupby('advice').words.quantile(.95)); restricted=d[d.words.between(lo,hi)]
assert (lo,hi)==(16,75)
form='y ~ advice + bs(logwords, df=4) + bs(pos, df=4) + C(episode_id)'
rows=[]
for name,subset in [('full',d),('restricted',restricted)]:
 for f in features:
  q=subset[~subset.uncertain_labels.apply(lambda v:f in v)].copy();q['y']=q.labels.apply(lambda v:int(f in v)); orig=len(q)
  # Remove episodes with invariant outcome (separated intercept) or invariant exposure (no within-episode contrast).
  good=q.groupby('episode_id').agg(ny=('y','nunique'),na=('advice','nunique')).query('ny>1 and na>1').index
  q=q[q.episode_id.isin(good)].copy()
  m=smf.glm(form,q,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':q.episode_id},maxiter=100)
  X1,X0=[np.asarray(build_design_matrices([m.model.data.design_info],q.assign(advice=k))[0]) for k in (1,0)]
  b=m.params.to_numpy();p1,p0=expit(X1@b),expit(X0@b);rd=(p1-p0).mean(); grad=(X1*p1[:,None]*(1-p1[:,None])-X0*p0[:,None]*(1-p0[:,None])).mean(axis=0)
  se=np.sqrt(grad@m.cov_params().to_numpy()@grad);df=len(good)-1;crit=t.ppf(.975,df);pv=2*t.sf(abs(rd/se),df)
  # LPM on exactly the same rows for direct model-form comparison.
  l=smf.ols(form,q).fit(cov_type='cluster',cov_kwds={'groups':q.episode_id},use_t=True)
  rows.append(dict(sample=name,feature=f,n=len(q),n_advice=int(q.advice.sum()),episodes=len(good),excluded=orig-len(q),converged=m.converged,logit_rd_pp=100*rd,ci_low_pp=100*(rd-crit*se),ci_high_pp=100*(rd+crit*se),p=pv if m.converged and np.isfinite(se) and se>0 else np.nan,max_abs_coefficient=float(np.abs(b).max()),lpm_same_rows_pp=100*l.params.advice))
  print(name,f,len(q),round(100*rd,2),round(pv,4),flush=True)
r=pd.DataFrame(rows);r['p_holm']=r.groupby('sample').p.transform(lambda x:multipletests(x.fillna(1),method='holm')[1]);r.loc[r.p.isna(),'p_holm']=np.nan;r.to_csv(out/'logistic_sensitivity.csv',index=False)
# Sequential specifications for focal features; no causal decomposition.
rows=[]
for f in features:
 q=d[~d.uncertain_labels.apply(lambda v:f in v)].copy();q['y']=q.labels.apply(lambda v:int(f in v))
 for name,formula in [('raw','y~advice'),('length','y~advice+bs(logwords,df=4)'),('position','y~advice+bs(pos,df=4)'),('length_position','y~advice+bs(logwords,df=4)+bs(pos,df=4)'),('full',form)]:
  m=smf.ols(formula,q).fit(cov_type='cluster',cov_kwds={'groups':q.episode_id},use_t=True);ci=m.conf_int().loc['advice'];rows.append(dict(feature=f,specification=name,n=len(q),rd_pp=100*m.params.advice,ci_low_pp=100*ci.iloc[0],ci_high_pp=100*ci.iloc[1]))
pd.DataFrame(rows).to_csv(out/'sequential_adjustment.csv',index=False)
# Outcome-blind one-to-one maximum-cardinality matching within episode, without replacement.
# Match only 16–75-word rows; two calipers, scaled L1 distance.
pairs=[]
for ep,q in restricted.groupby('episode_id'):
 x=q[q.advice==1];y=q[q.advice==0];n,m=len(x),len(y)
 if not n or not m:continue
 dl=np.abs(np.log(x.words.to_numpy()[:,None]/y.words.to_numpy()[None,:]));dp=np.abs(x.pos.to_numpy()[:,None]-y.pos.to_numpy()[None,:]);allowed=(dl<=np.log(1.25))&(dp<=.10)
 cost=np.where(allowed,dl/np.log(1.25)+dp/.10,1e6);cost=np.column_stack([cost,np.full((n,n),1000.)]);ii,jj=linear_sum_assignment(cost)
 for i,j in zip(ii,jj):
  if j<m and allowed[i,j]: pairs.append((x.index[i],y.index[j],ep))
print('pairs',len(pairs),'episodes',len(set(z[2] for z in pairs)),flush=True)
match=pd.DataFrame([dict(episode_id=e,advice_turn=d.loc[i,'turn_id'],other_turn=d.loc[j,'turn_id'],advice_words=d.loc[i,'words'],other_words=d.loc[j,'words'],advice_position=d.loc[i,'pos'],other_position=d.loc[j,'pos']) for i,j,e in pairs]);match.to_csv(out/'matched_pairs.csv',index=False)
rows=[]
for f in features:
 v=pd.DataFrame([(e,int(f in d.loc[i,'labels'])-int(f in d.loc[j,'labels'])) for i,j,e in pairs if f not in d.loc[i,'uncertain_labels'] and f not in d.loc[j,'uncertain_labels']],columns=['episode','diff']);m=smf.ols('diff~1',v).fit(cov_type='cluster',cov_kwds={'groups':v.episode},use_t=True);ci=m.conf_int().iloc[0];rows.append(dict(feature=f,pairs=len(v),episodes=v.episode.nunique(),rd_pp=100*m.params.iloc[0],ci_low_pp=100*ci.iloc[0],ci_high_pp=100*ci.iloc[1],p=m.pvalues.iloc[0]))
r=pd.DataFrame(rows);r['p_holm']=multipletests(r.p,method='holm')[1];r.to_csv(out/'matched_sensitivity.csv',index=False)
# Descriptive overlap display, all segments and matched pairs.
fig,ax=plt.subplots(1,2,figsize=(11,4.5));bins=np.geomspace(1,d.words.max()+1,36)
for k,label,c in [(0,'Other host speech','#607D9B'),(1,'Advice','#C46A38')]:
 q=d[d.advice==k];ax[0].hist(q.words,bins=bins,weights=np.ones(len(q))/len(q)*100,histtype='step',lw=2,label=f'{label} (n={len(q)})',color=c)
ax[0].axvspan(lo,hi,color='grey',alpha=.15,label='16–75 words');ax[0].set(xscale='log',xlabel='Segment length (words, log scale)',ylabel='Segments within group (%)',title='A. Length overlap before restriction');ax[0].legend(fontsize=8)
for k,label,c in [(0,'Other host speech','#607D9B'),(1,'Advice','#C46A38')]:
 q=restricted[restricted.advice==k];ax[1].scatter(q.pos*100,q.words,s=9,alpha=.25,color=c,label=f'{label} (n={len(q)})')
ax[1].set(xlabel='Relative position in episode (%)',ylabel='Segment length (words)',title='B. Joint overlap in restricted sample');ax[1].legend(fontsize=8);fig.suptitle('Common support in host advice and other speech',fontweight='bold');fig.tight_layout();fig.savefig(out/'length_position_overlap.png',dpi=200);fig.savefig(out/'length_position_overlap.svg');plt.close(fig)
print(match[['advice_words','other_words','advice_position','other_position']].describe().to_string());print(r.to_string(index=False))
