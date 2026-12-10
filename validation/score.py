"""Run only AFTER the human annotation sheet has been completed.
Usage: python score_validation.py completed.csv compact_v2.zip sample_manifest.csv output.csv
Export the Annotate sheet as UTF-8 CSV. Standard library only.
"""
import csv, json, zipfile, sys, pathlib, collections
if len(sys.argv)!=5: raise SystemExit(__doc__)
manifest_path=pathlib.Path(sys.argv[3]); output_path=pathlib.Path(sys.argv[4]); output_path.parent.mkdir(parents=True,exist_ok=True)
with manifest_path.open(newline='',encoding='utf-8') as f: manifest={r['sample_id']:r for r in csv.DictReader(f)}
with zipfile.ZipFile(sys.argv[2]) as z:
    vocab=json.loads(z.read('label_vocab.json')); features=sum(vocab.values(),[])
    records={(r['episode_id'],str(r['turn_id'])):r for n in z.namelist() if n.endswith('.jsonl') for r in map(json.loads,z.read(n).decode().splitlines())}
with open(sys.argv[1],encoding='utf-8-sig',newline='') as f:
    human=list(csv.DictReader(f))
if len(human)!=len(manifest) or set(r['sample_id'] for r in human)!=set(manifest): raise SystemExit('Missing, duplicate or unexpected sample IDs.')
labels=features+['advice']; pairs={k:[] for k in labels}; exclusions=collections.Counter()
for h in human:
    m=manifest[h['sample_id']]; r=records[(m['episode_id'],m['turn_id'])]; w=int(m['population_n'])/int(m['sample_n'])
    if h['target_text']!=r['text'] or h['speaker']!=r['speaker']: raise SystemExit('Source text or speaker changed: '+h['sample_id'])
    for k in labels:
        v=h[k].strip().upper()
        if v not in {'0','1','U'}: raise SystemExit(f'Complete {h["sample_id"]} / {k} first (0, 1, U).')
        silver=r['advice'] if k=='advice' else None if k in r['uncertain_labels'] else int(k in r['labels'])
        if v=='U': exclusions[k,'human_uncertain']+=1
        if silver is None: exclusions[k,'silver_uncertain']+=1
        if v=='U' or silver is None: continue
        pairs[k].append((int(v),silver,w,m['stratum']))
def div(a,b):return a/b if b else None
def metric(p,weighted):
    tp=fp=fn=tn=0
    for h,s,w,_ in p:
        w=w if weighted else 1
        if h==s==1:tp+=w
        elif h==0 and s==1:fp+=w
        elif h==1 and s==0:fn+=w
        else:tn+=w
    n=tp+fp+fn+tn; a=div(tp+tn,n); e=((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/n**2 if n else None
    return dict(n=len(p),human_positive=sum(h for h,s,w,k in p),silver_positive=sum(s for h,s,w,k in p),tp=tp,fp=fp,fn=fn,tn=tn,agreement=a,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),kappa=div(a-e,1-e) if e is not None else None)
output=[]
for k,p in pairs.items():
    for scope,group,weighted in [('pooled_unweighted',p,False),('population_weighted',p,True)]+[(s,[x for x in p if x[3]==s],False) for s in ['host_advice','host_other','guest']]:
        row=dict(label=k,scope=scope,**metric(group,weighted));row['human_uncertain_total']=exclusions[k,'human_uncertain'];row['silver_uncertain_total']=exclusions[k,'silver_uncertain'];output.append(row)
with open(output_path,'w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=output[0]);writer.writeheader();writer.writerows(output)
print('Saved validation_metrics.csv. Human judgments are the comparator; precision and recall describe silver labels. Undefined metrics are blank, not zero. Weighted results account for stratified sampling; no confidence intervals are estimated. Uncertainty counts are across all 100 samples.')
