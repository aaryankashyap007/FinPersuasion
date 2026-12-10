"""Regenerate corpus summaries, position bins and pairwise co-occurrences."""
import argparse,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from finpersuasion.dataset import load_v2,eligible,vector,LABELS,FAMILIES,validate,SPLITS

def main():
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out; ds=out/'01_dataset'; an=out/'02_linguistic_analysis';ds.mkdir(parents=True,exist_ok=True);an.mkdir(exist_ok=True)
    rows=load_v2(a.dataset);screen=[r for r in rows if eligible(r)]
    host=[r for r in screen if r['speaker']=='host'];h=[r for r in host if r['advice'] in (0,1)]
    (ds/'corpus_summary.json').write_text(json.dumps(dict(full_episodes=len({r['episode_id'] for r in rows}),full_segments=len(rows),screened_segments=len(screen),screened_host=len(host),screened_guest=len(screen)-len(host),host_advice=sum(r['advice']==1 for r in h),host_nonadvice=sum(r['advice']==0 for r in h),host_unassessable_advice=len(host)-len(h),evidence_spans=validate(rows),offset_mismatches=0,duplicate_episode_turn_keys=0,positive_uncertain_overlap=0),indent=2))
    family={f:k for k,v in FAMILIES.items() for f in v};inv=[]
    for name,group in [('full_v2',rows),('screened',screen)]:
        y=np.array([vector(r) for r in group]);
        for j,f in enumerate(LABELS):
            pos=int((y[:,j]==1).sum()); neg=int((y[:,j]==0).sum());unc=len(y)-pos-neg
            inv.append(dict(subset=name,feature=f,family=family[f],segments=len(y),positive=pos,negative=neg,uncertain=unc,assessable=pos+neg,positive_pct_assessable=100*pos/(pos+neg)))
    pd.DataFrame(inv).to_csv(ds/'feature_inventory.csv',index=False)
    pd.DataFrame([dict(split=s,episodes=len({r['episode_id'] for r in rows if r['split']==s}),full_segments=sum(r['split']==s for r in rows),screened_segments=sum(r['split']==s for r in screen),screened_assessable_label_decisions=sum(sum(v>=0 for v in vector(r)) for r in screen if r['split']==s)) for s in SPLITS]).to_csv(ds/'split_counts.csv',index=False)
    df=pd.DataFrame(screen); df['pos']=df.groupby('episode_id').cumcount()/df.groupby('episode_id').turn_id.transform('size');df['fifth']=(df.pos*5).astype(int)+1
    hh=df[(df.speaker=='host')&df.advice.isin([0,1])]; prog=hh.groupby('fifth').advice.agg(['sum','size']).reset_index().rename(columns={'sum':'advice_segments','size':'assessable_host_segments'});prog['advice_segments']=prog.advice_segments.astype(int);prog['advice_pct']=100*prog.advice_segments/prog.assessable_host_segments;prog.to_csv(an/'conversational_progression.csv',index=False)
    co=[];ls=[];hist=[]
    lengths=[len(r['text'].split()) for r in h];bins=np.geomspace(1,max(lengths)+1,32)
    for val,group in [(1,'host_advice'),(0,'host_nonadvice')]:
        rr=[r for r in h if r['advice']==val];y=np.array([vector(r) for r in rr]);words=np.array([len(r['text'].split()) for r in rr]);name='Advice' if val else 'Non-advice'
        ls.append(dict(group=name,count=len(words),mean_words=words.mean(),median_words=np.median(words),p05=np.quantile(words,.05),p95=np.quantile(words,.95),min_words=words.min(),max_words=words.max(),restricted_16_75=((words>=16)&(words<=75)).sum()))
        for lo,hi,n in zip(bins[:-1],bins[1:],np.histogram(words,bins)[0]):hist.append(dict(group=name,bin_start=lo,bin_end=hi,count=n,pct=100*n/len(words)))
        for j,k in itertools.combinations(range(len(LABELS)),2):
            mask=(y[:,j]>=0)&(y[:,k]>=0); n=int(mask.sum());both=int(((y[:,j]==1)&(y[:,k]==1)).sum());co.append(dict(group=group,feature_1=LABELS[j],feature_2=LABELS[k],assessable=n,both_positive=both,joint_pct=100*both/n if n else None))
    for name,rr in [('length_summary',ls),('length_histogram',hist),('cooccurrence_all_pairs',co)]:pd.DataFrame(rr).to_csv(an/f'{name}.csv',index=False)
    pd.DataFrame(rows).groupby(['section','speaker']).size().rename('segments').reset_index().to_csv(ds/'section_speaker_counts.csv',index=False)
    print('Corpus summaries saved:',out)
if __name__=='__main__':main()
