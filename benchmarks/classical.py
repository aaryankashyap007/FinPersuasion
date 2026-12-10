"""Reconstructed classical baselines; original CPU training code is unavailable.
The fixed archived table remains the manuscript reference. New scores are separate.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from benchmarks.transformer import tune,score,LABELS
from finpersuasion.dataset import load_v2,eligible,vector

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=load_v2(a.data);g={s:[r for r in rows if eligible(r) and r['split']==s] for s in ['train','validation','test']};y={s:np.array([vector(r,LABELS) for r in v]) for s,v in g.items()};texts={s:[r['text'] for r in v] for s,v in g.items()}
    def tfidf(**kw):
        t=TfidfVectorizer(min_df=2,sublinear_tf=True,**kw);return {s:t.fit_transform(v) if s=='train' else t.transform(v) for s,v in texts.items()}
    word=tfidf(analyzer='word',ngram_range=(1,2),token_pattern=r'(?u)\S+');char=tfidf(analyzer='char',ngram_range=(3,5),max_features=100000)
    scaler=StandardScaler();role={s:np.array([[r['speaker']=='host',np.log1p(len(r['text'].split()))] for r in rr],dtype=float) for s,rr in g.items()};role={s:csr_matrix(scaler.fit_transform(v) if s=='train' else scaler.transform(v)) for s,v in role.items()}
    configs={'role_length':role,'word_svm':word,'word_char_svm':{s:hstack([word[s],char[s]]).tocsr() for s in g}}
    summaries=[];details=[];thresholds=[]; seen={' '.join(t.casefold().split()) for s in ['train','validation'] for t in texts[s]};novel=np.array([' '.join(t.casefold().split()) not in seen for t in texts['test']]);
    for name in ['majority',*configs]:
        probs={s:np.zeros_like(y[s],dtype=float) for s in ['validation','test']};
        for j,f in enumerate(LABELS):
            mask=y['train'][:,j]>=0; yy=y['train'][mask,j];prior=yy.mean()
            if name=='majority' or len(set(yy))<2:
                for s in probs:probs[s][:,j]=prior
            else:
                x=configs[name];model=LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42) if name=='role_length' else LinearSVC(C=1,class_weight='balanced',random_state=42,max_iter=10000);model.fit(x['train'][mask],yy)
                for s in probs:probs[s][:,j]=model.decision_function(x[s])
        t=np.full(len(LABELS),.5) if name=='majority' else tune(y['validation'],probs['validation']);t=np.where((y['validation']==1).sum(axis=0)==0,np.inf,t) if name!='majority' else t;thresholds.extend(dict(model=name,label=k,threshold=v) for k,v in zip(LABELS,t))
        for s,yy,pp in [('dev',y['validation'],probs['validation']),('test',y['test'],probs['test']),('test_no_exact_overlap',y['test'][novel],probs['test'][novel])]:
            m,d=score(yy,pp,t);summaries.append(dict(model=name,split=s,**m));details.extend(dict(model=name,split=s,**row) for row in d)
        print(name,flush=True)
    for name,rows in [('summary',summaries),('per_label',details),('thresholds',thresholds)]:pd.DataFrame(rows).to_csv(a.out/f'{name}.csv',index=False)
if __name__=='__main__':main()
