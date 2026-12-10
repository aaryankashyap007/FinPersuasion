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

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--model',choices=MODELS,default='xlmr');p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--accum',type=int,default=4);p.add_argument('--max-length',type=int,default=512);p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--check-data',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--keep-checkpoint',action='store_true');a=p.parse_args()
    assert a.epochs>0 and a.batch_size>0 and a.accum>0 and 8<=a.max_length<=512
    rr=load_data(a.data)
    if a.check_data: return
    import torch, transformers, sklearn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    if not torch.cuda.is_available(): raise RuntimeError('Enable a CUDA GPU in your notebook.')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device('cuda:0');print('GPU',torch.cuda.get_device_name(device),flush=True)
    out=a.out/(f'{a.model}_seed{a.seed}'+('_smoke' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.csv').exists(): raise FileExistsError(f'Completed run exists: {out}. Choose another output directory.')
    tok=AutoTokenizer.from_pretrained(MODELS[a.model],revision=REVISIONS[a.model],use_fast=True)
    model=AutoModelForSequenceClassification.from_pretrained(MODELS[a.model],revision=REVISIONS[a.model],num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id={k:i for i,k in enumerate(LABELS)},problem_type='multi_label_classification').to(device)
    if hasattr(model,'gradient_checkpointing_enable'): model.gradient_checkpointing_enable()
    def collate(rows):
        inp=tok([r['text'] for r in rows],padding=True,truncation=True,max_length=a.max_length,pad_to_multiple_of=8,return_tensors='pt');y=torch.tensor([r['y'] for r in rows],dtype=torch.float32)
        return inp,y
    if a.smoke: rr={s:v[:32] for s,v in rr.items()}
    ys={s:np.array([r['y'] for r in v]) for s,v in rr.items()}
    trunc={}
    for s, v in rr.items():
        n=0; mx=0
        for i in range(0,len(v),64):
            ll=tok([r['text'] for r in v[i:i+64]],truncation=False,add_special_tokens=True,verbose=False,return_length=True)['length'];n+=sum(x>a.max_length for x in ll);mx=max(mx,max(ll))
        trunc[s]={'turns':len(v),'truncated':n,'max_tokens':mx}
    print('Truncation audit:',trunc,flush=True)
    tr=DataLoader(rr['train'],batch_size=a.batch_size,shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(a.seed),num_workers=0)
    loaders={s:DataLoader(rr[s],batch_size=a.batch_size,shuffle=False,collate_fn=collate,num_workers=0) for s in ['dev','test']}
    # Fixed weighting recipe; only training labels determine weights. Clip to avoid rare-label extremes.
    weight=np.clip(np.sqrt((ys['train']==0).sum(0)/np.maximum((ys['train']==1).sum(0),1)),1,10)
    pos_weight=torch.tensor(weight,device=device,dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    epochs=1 if a.smoke else a.epochs; steps=math.ceil(len(tr)/a.accum)*epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(.1*steps),num_training_steps=steps)
    scaler=torch.amp.GradScaler('cuda')
    @torch.no_grad()
    def predict(s):
        model.eval(); res=[]
        for x,_ in loaders[s]:
            with torch.autocast('cuda',dtype=torch.float16): logits=model(**{k:v.to(device) for k,v in x.items()}).logits
            res.append(logits.float().sigmoid().cpu().numpy())
        result=np.concatenate(res);assert np.isfinite(result).all();return result
    best=-1.;best_epoch=None; history=[]; ckpt=out/'best_state.pt'
    for epoch in range(1,epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);running=0.
        for i,(x,y) in enumerate(tr):
            denom=min(a.accum,len(tr)-(i//a.accum)*a.accum)
            with torch.autocast('cuda',dtype=torch.float16): logits=model(**{k:v.to(device) for k,v in x.items()}).logits
            loss=masked_loss(logits,y.to(device),pos_weight);assert torch.isfinite(loss),'Nonfinite loss';running+=float(loss.detach());scaler.scale(loss/denom).backward()
            if (i+1)%a.accum==0 or i+1==len(tr):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);prev=scaler.get_scale();scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale()>=prev:scheduler.step()
            if (i+1)%100==0:print(f'epoch {epoch}, batch {i+1}/{len(tr)}, loss {running/(i+1):.4f}',flush=True)
        dp=predict('dev');ts=tune(ys['dev'],dp);m,_=score(ys['dev'],dp,ts);history.append({'epoch':epoch,'train_loss':running/len(tr),**m});write_csv(out/'history.csv',history);print(history[-1],flush=True)
        if m['macro_f1']>best:
            best=m['macro_f1'];best_epoch=epoch;torch.save(model.state_dict(),ckpt)
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True));dp=predict('dev');threshold=tune(ys['dev'],dp)
    meta=dict(model=MODELS[a.model],seed=a.seed,best_epoch=best_epoch,epochs=epochs,batch_size=a.batch_size,gradient_accumulation=a.accum,effective_batch_size=a.batch_size*a.accum,max_length=a.max_length,lr=a.lr,weight_decay=.01,positive_weights=dict(zip(LABELS,weight.tolist())),truncation=trunc,labels=LABELS,data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),split_source="embedded_v2",torch=torch.__version__,transformers=transformers.__version__,sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(device),smoke=a.smoke,model_revision=getattr(model.config,'_commit_hash',None),reference='silver_unverified')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));write_csv(out/'thresholds.csv',[{'label':k,'threshold':float(t)} for k,t in zip(LABELS,threshold)])
    if a.smoke:
        ckpt.unlink();print('SMOKE TEST PASSED: no test evaluation performed.',flush=True);return
    tp=predict('test'); norm=lambda x:' '.join(x.casefold().split());seen={norm(r['text']) for s in ['train','dev'] for r in rr[s]};novel=np.array([norm(r['text']) not in seen for r in rr['test']]);assert novel.sum()==1065
    summaries=[]; details=[]; families=[]
    for s,y,pred in [('dev',ys['dev'],dp),('test',ys['test'],tp),('test_no_exact_overlap',ys['test'][novel],tp[novel])]:
        m,d=score(y,pred,threshold);summaries.append({'model':a.model,'seed':a.seed,'split':s,**m});details.extend({'split':s,**x} for x in d)
        for f,ls in FAMILIES.items():families.append({'split':s,'family':f,'macro_f1':float(np.mean([x['f1'] for x in d if x['label'] in ls]))})
    with (out/'test_predictions.jsonl').open('w') as f:
        for r,probs in zip(rr['test'],tp): f.write(json.dumps({'episode_id':r['episode_id'],'turn_id':r['turn_id'],'reference':dict(zip(LABELS,[None if y<0 else y for y in r['y']])),'prediction':dict(zip(LABELS,(probs>=threshold).astype(int).tolist())),'scores':dict(zip(LABELS,probs.tolist()))})+'\n')
    # Episode bootstrap, comparable to the CPU baseline.
    y=ys['test']; pr=tp>=threshold; ep=np.array([r['episode_id'] for r in rr['test']]);ct=[]
    for e in sorted(set(ep)):
        yy=y[ep==e];pp=pr[ep==e];ct.append(np.stack([((yy==1)&pp).sum(0),((yy==0)&pp).sum(0),((yy==1)&~pp).sum(0)]))
    ct=np.array(ct);b=ct[np.random.default_rng(43).integers(len(ct),size=(5000,len(ct)))].sum(1);den=2*b[:,0]+b[:,1]+b[:,2]
    meta['macro_f1_ci']=np.quantile((2*b[:,0]/np.maximum(den,1)).mean(1),[.025,.975]).tolist();meta['micro_f1_ci']=np.quantile(2*b[:,0].sum(1)/np.maximum(den.sum(1),1),[.025,.975]).tolist();(out/'metadata.json').write_text(json.dumps(meta,indent=2))
    write_csv(out/'per_label.csv',details);write_csv(out/'by_family.csv',families);write_csv(out/'summary.csv',summaries)
    if not a.keep_checkpoint: ckpt.unlink()
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__': main()
