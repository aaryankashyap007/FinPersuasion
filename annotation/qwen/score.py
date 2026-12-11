import argparse,json,csv,pathlib,statistics
from run import P, FEATURES, read, sha, parse

def metrics(rows,weighted):
 tp=tn=fp=fn=0.
 for x,y,w in rows:
  w=w if weighted else 1
  if x==y==1:tp+=w
  elif x==y==0:tn+=w
  elif x==1:fp+=w
  else:fn+=w
 t=tp+tn+fp+fn
 if not t:return None,None,None
 po=(tp+tn)/t;pe=((tp+fp)*(tp+fn)+(tn+fp)*(tn+fn))/t**2
 return po,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,(po-pe)/(1-pe) if pe<1 else None

def main():
 a=argparse.ArgumentParser();a.add_argument('--out',type=pathlib.Path,default=P/'results');args=a.parse_args();o=args.out
 refs=read(P/'private/references.jsonl'); expected={r['sample_id'] for r in refs}; pred={};coverage=[]
 for task,keys in [('advice',['advice']),('features',FEATURES)]:
  rows=read(o/f'{task}.jsonl'); ids=[r['sample_id'] for r in rows]
  if len(ids)!=len(set(ids)) or not set(ids)<=expected:raise ValueError('duplicate or unexpected IDs')
  for r in rows:
   labels,error=parse(r['raw'],keys)
   if labels!=r['labels']:raise ValueError('raw/parsed mismatch')
   pred.setdefault(r['sample_id'],{}).update(labels if labels is not None else {k:None for k in keys})
  coverage.append({'task':task,'expected':len(expected),'attempted':len(rows),'valid':sum(r['labels'] is not None for r in rows),'invalid':sum(r['labels'] is None for r in rows)})
 per=[];macro=[]
 for ref in ['human1','human2','silver']:
  for wt in [False,True]:
   group=[]
   for k in FEATURES+['advice']:
    valid=[(pred.get(r['sample_id'],{}).get(k),r[ref][k],r['weight']) for r in refs]; assess=[(x,y,w) for x,y,w in valid if x is not None and y is not None]
    ag,f1,kap=metrics(assess,wt); row=dict(reference=ref,weighted=wt,label=k,assessable=len(assess),model_missing_or_uncertain=sum(x is None for x,y,w in valid),reference_uncertain=sum(y is None for x,y,w in valid),agreement=ag,positive_f1=f1,kappa=kap);per.append(row)
    if k!='advice':group.append(row)
   macro.append(dict(reference=ref,weighted=wt,assessable=sum(r['assessable'] for r in group),**{k:statistics.mean(v) if (v:=[r[k] for r in group if r[k] is not None]) else None for k in ['agreement','positive_f1','kappa']},defined_f1_labels=sum(r['positive_f1'] is not None for r in group),defined_kappa_labels=sum(r['kappa'] is not None for r in group)))
 for name,rows in [('per_label.csv',per),('macro.csv',macro),('coverage.csv',coverage)]:
  with (o/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({'coverage':coverage,'macro':macro},indent=2))
if __name__=='__main__':main()
