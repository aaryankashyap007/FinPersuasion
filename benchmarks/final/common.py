"""FinPersuasion: fixed episode splits, masked multilabel transformer classification."""
import argparse, csv, hashlib, json, math, random, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support, average_precision_score

MODELS = {'xlmr':'FacebookAI/xlm-roberta-base','muril':'google/muril-base-cased'}
REVISIONS = {'xlmr': 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089', 'muril': 'afd9f36c7923d54e97903922ff1b260d091d202f'}
FAMILIES = {'lexical':['direct_address','technical_terminology','necessity_modality'], 'rhetorical':['numerical_reasoning','risk_framing','benefit_framing','contrast','empathy'], 'epistemic':['hedging','high_certainty','knowledge_limitation','scenario_assumption']}
LABELS=sorted(k for v in FAMILIES.values() for k in v)
EXPECTED={'train':(65,5089,58840),'dev':(14,1052,12356),'test':(14,1133,13239)}

def load_data(data, splits=None):
    from finpersuasion.dataset import load_v2, eligible, vector
    result={s:[] for s in EXPECTED}
    for r in load_v2(data):
        if eligible(r):
            s='dev' if r['split']=='validation' else r['split']
            result[s].append({'episode_id':r['episode_id'],'turn_id':r['turn_id'],'text':r['text'],'y':vector(r,LABELS)})
    for s, rr in result.items():
        counts=(len({r['episode_id'] for r in rr}),len(rr),int((np.array([r['y'] for r in rr])>=0).sum()))
        assert counts==EXPECTED[s],(s,counts)
        print(s, 'episodes/turns/assessable labels:',counts,flush=True)
    return result

def tune(y, p):
    ts=[]
    for j in range(len(LABELS)):
        m=y[:,j]>=0; yy=y[m,j]; pp=p[m,j]
        if not yy.sum(): ts.append(1.01); continue
        pr,rc,t=precision_recall_curve(yy,pp); f=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12)
        ts.append(float(t[np.argmax(f)]))
    return np.array(ts)

def score(y,p,t):
    pred=p>=t; detail=[]
    for j,k in enumerate(LABELS):
        mask=y[:,j]>=0; yy=y[mask,j]; pp=pred[mask,j]
        pr,rc,f,_=precision_recall_fscore_support(yy,pp,average='binary',zero_division=0)
        detail.append(dict(label=k,precision=float(pr),recall=float(rc),f1=float(f),ap=float(average_precision_score(yy,p[mask,j])) if yy.sum() else None,positive=int(yy.sum()),assessable=int(mask.sum())))
    mask=y>=0; pr,rc,f,_=precision_recall_fscore_support(y[mask],pred[mask],average='binary',zero_division=0)
    return dict(macro_f1=float(np.mean([x['f1'] for x in detail])),micro_f1=float(f),micro_precision=float(pr),micro_recall=float(rc),macro_ap=float(np.mean([x['ap'] for x in detail if x['ap'] is not None])),assessments=int(mask.sum()),positive=int((y==1).sum())),detail

def masked_loss(logits, y, pos_weight):
    import torch
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),y.clamp_min(0).float(),pos_weight=pos_weight,reduction='none')
    return (loss*(y>=0)).sum()/(y>=0).sum().clamp_min(1)

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

