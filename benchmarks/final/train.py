"""One validation-only training run, or evaluation of a previously frozen run."""
import argparse, json, hashlib, math, random, os, platform, time
from pathlib import Path
import numpy as np
from common import MODELS, REVISIONS, LABELS, FAMILIES, load_data, tune, score, masked_loss, write_csv


def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2)); os.replace(tmp,path)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_save(torch, obj, path):
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--accum',type=int,default=4)
    p.add_argument('--mode',choices=['train','eval','smoke'],default='train')
    p.add_argument('--epoch-resume',action='store_true',help='Save optimizer/RNG state at each epoch; uses several GB extra.')
    a=p.parse_args(); assert a.epochs>0 and a.batch_size*a.accum==16
    rr=load_data(a.data); data_sha=digest(a.data)
    import torch, transformers, sklearn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    if not torch.cuda.is_available(): raise RuntimeError('Enable a CUDA GPU in Colab.')
    device=torch.device('cuda:0'); print('GPU:',torch.cuda.get_device_name(device),flush=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    out=a.out; out.mkdir(parents=True,exist_ok=True)
    cfg=dict(model=a.model,model_id=MODELS[a.model],revision=REVISIONS[a.model],seed=a.seed,lr=a.lr,epochs=a.epochs,batch_size=a.batch_size,accum=a.accum,max_length=512,data_sha256=data_sha,smoke=a.mode=='smoke')
    config_path=out/'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text())==cfg, 'Configuration mismatch; use a new output folder.'
    else: atomic_json(config_path,cfg)
    done=out/'training_complete.json'; ckpt=out/'best_state.pt'; last=out/'last_state.pt'
    if a.mode=='eval' and (not done.exists() or not ckpt.exists()): raise RuntimeError('Training must complete before evaluation.')
    if a.mode!='eval' and done.exists(): print('Already trained:',out);return
    if a.mode=='eval' and (out/'evaluation_complete.json').exists(): print('Already evaluated:',out);return
    tok=AutoTokenizer.from_pretrained(MODELS[a.model],revision=REVISIONS[a.model],use_fast=True)
    model=AutoModelForSequenceClassification.from_pretrained(MODELS[a.model],revision=REVISIONS[a.model],num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id={k:i for i,k in enumerate(LABELS)},problem_type='multi_label_classification').to(device)
    if a.mode!='eval' and hasattr(model,'gradient_checkpointing_enable'): model.gradient_checkpointing_enable()
    if a.mode=='smoke': rr={s:v[:32] for s,v in rr.items()}
    ys={s:np.asarray([r['y'] for r in v]) for s,v in rr.items()}
    def collate(rows):
        return tok([r['text'] for r in rows],padding=True,truncation=True,max_length=512,pad_to_multiple_of=8,return_tensors='pt'),torch.tensor([r['y'] for r in rows],dtype=torch.float32)
    gen=torch.Generator().manual_seed(a.seed)
    tr=DataLoader(rr['train'],batch_size=a.batch_size,shuffle=True,collate_fn=collate,generator=gen,num_workers=0)
    def predict(split):
        if split=='test' and a.mode!='eval': raise RuntimeError('Test prediction prohibited during training.')
        loader=DataLoader(rr[split],batch_size=a.batch_size,shuffle=False,collate_fn=collate,num_workers=0)
        model.eval(); res=[]
        with torch.no_grad():
            for x,_ in loader:
                with torch.autocast('cuda',dtype=torch.float16): logits=model(**{k:v.to(device) for k,v in x.items()}).logits
                res.append(logits.float().sigmoid().cpu().numpy())
        result=np.concatenate(res); assert np.isfinite(result).all();return result
    def truncation(splits):
        ans={}
        for s in splits:
            ll=[]
            for i in range(0,len(rr[s]),64): ll.extend(tok([r['text'] for r in rr[s][i:i+64]],truncation=False,add_special_tokens=True,verbose=False,return_length=True)['length'])
            ans[s]={'turns':len(ll),'truncated':sum(x>512 for x in ll),'max_tokens':max(ll)}
        return ans
    if a.mode!='eval':
        weight=np.clip(np.sqrt((ys['train']==0).sum(0)/np.maximum((ys['train']==1).sum(0),1)),1,10)
        pos_weight=torch.tensor(weight,device=device,dtype=torch.float32)
        optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
        epochs=1 if a.mode=='smoke' else a.epochs
        steps=math.ceil(len(tr)/a.accum)*epochs
        scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(.1*steps),num_training_steps=steps)
        scaler=torch.amp.GradScaler('cuda'); history=[]; best=-1.; best_epoch=None; threshold=None; start=1
        if a.epoch_resume and last.exists():
            state=torch.load(last,map_location='cpu',weights_only=False) # only load checkpoints made by this script
            assert state['config']==cfg
            model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
            history=state['history']; best=state['best']; best_epoch=state['best_epoch'];threshold=state['threshold']; start=state['epoch']+1
            random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);gen.set_state(state['loader_rng'])
            # Restore the exact saved best state if the last epoch was the best (handles a crash during checkpoint writes).
            if best_epoch==state['epoch']: atomic_save(torch,state['model'],ckpt)
            assert ckpt.exists(), 'Missing best checkpoint; restart this run in a clean folder.'
            del state; print('Resuming at epoch',start,flush=True)
        else:
            # Without epoch recovery, restart any incomplete run from its seed.
            for f in [ckpt,last,out/'history.csv']:
                if f.exists():f.unlink()
        for epoch in range(start,epochs+1):
            model.train();optimizer.zero_grad(set_to_none=True);running=0.;stamp=time.monotonic()
            for i,(x,y) in enumerate(tr):
                denom=min(a.accum,len(tr)-(i//a.accum)*a.accum)
                with torch.autocast('cuda',dtype=torch.float16): logits=model(**{k:v.to(device) for k,v in x.items()}).logits
                loss=masked_loss(logits,y.to(device),pos_weight);assert torch.isfinite(loss),'Nonfinite loss';running+=float(loss.detach());scaler.scale(loss/denom).backward()
                if (i+1)%a.accum==0 or i+1==len(tr):
                    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);prev=scaler.get_scale();scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale()>=prev:scheduler.step()
                if (i+1)%100==0: print(f'epoch {epoch}/{epochs} batch {i+1}/{len(tr)} loss {running/(i+1):.4f}',flush=True)
            dp=predict('dev'); ts=tune(ys['dev'],dp); m,_=score(ys['dev'],dp,ts)
            history.append(dict(epoch=epoch,train_loss=running/len(tr),seconds=time.monotonic()-stamp,**m));write_csv(out/'history.csv',history);print(history[-1],flush=True)
            improved=m['macro_f1']>best
            if improved: best=m['macro_f1'];best_epoch=epoch;threshold=ts.tolist()
            if a.epoch_resume and a.mode!='smoke':
                # Write last state first; if interrupted before updating best, resume restores it from last.
                atomic_save(torch,dict(config=cfg,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),history=history,best=best,best_epoch=best_epoch,threshold=threshold,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),loader_rng=gen.get_state()),last)
            if improved: atomic_save(torch,model.state_dict(),ckpt)
        model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)); dp=predict('dev'); threshold=np.asarray(threshold); m,d=score(ys['dev'],dp,threshold)
        write_csv(out/'thresholds.csv',[dict(label=k,threshold=float(t)) for k,t in zip(LABELS,threshold)])
        write_csv(out/'dev_per_label.csv',d)
        meta=dict(**cfg,best_epoch=best_epoch,best_validation=m,positive_weights=dict(zip(LABELS,weight.tolist())),truncation=truncation(['train','dev']),torch=torch.__version__,transformers=transformers.__version__,sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(device),reference='silver',checkpoint_sha256=digest(ckpt),thresholds_sha256=digest(out/'thresholds.csv'))
        atomic_json(done,meta)
        if last.exists():last.unlink()
        if a.mode=='smoke': ckpt.unlink(); print('SMOKE TEST PASSED; no test prediction.',flush=True)
        return
    meta=json.loads(done.read_text()); assert digest(ckpt)==meta['checkpoint_sha256'],'Checkpoint hash mismatch'
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True));
    import csv
    assert digest(out/'thresholds.csv')==meta['thresholds_sha256'],'Threshold file hash mismatch'
    with (out/'thresholds.csv').open() as f: ts_rows=list(csv.DictReader(f))
    assert [r['label'] for r in ts_rows]==LABELS
    threshold=np.array([float(r['threshold']) for r in ts_rows])
    assert len(threshold)==len(LABELS)
    tp=predict('test'); norm=lambda x:' '.join(x.casefold().split());seen={norm(r['text']) for s in ['train','dev'] for r in rr[s]};novel=np.array([norm(r['text']) not in seen for r in rr['test']]);assert novel.sum()==1065
    summaries=[];details=[];families=[]
    for s,y,pred in [('test',ys['test'],tp),('test_no_exact_overlap',ys['test'][novel],tp[novel])]:
        m,d=score(y,pred,threshold);summaries.append(dict(model=a.model,seed=a.seed,lr=a.lr,best_epoch=meta['best_epoch'],split=s,**m));details.extend(dict(split=s,**x) for x in d)
        for f,ls in FAMILIES.items():families.append(dict(split=s,family=f,macro_f1=float(np.mean([x['f1'] for x in d if x['label'] in ls]))))
    with (out/'test_predictions.jsonl').open('w') as f:
        for r,probs in zip(rr['test'],tp):f.write(json.dumps(dict(episode_id=r['episode_id'],turn_id=r['turn_id'],reference=dict(zip(LABELS,[None if y<0 else y for y in r['y']])),prediction=dict(zip(LABELS,(probs>=threshold).astype(int).tolist())),scores=dict(zip(LABELS,probs.tolist()))))+'\n')
    y=ys['test'];pr=tp>=threshold;ep=np.array([r['episode_id'] for r in rr['test']]);ct=[]
    for e in sorted(set(ep)):
        yy=y[ep==e];pp=pr[ep==e];ct.append(np.stack([((yy==1)&pp).sum(0),((yy==0)&pp).sum(0),((yy==1)&~pp).sum(0)]))
    ct=np.array(ct);b=ct[np.random.default_rng(43).integers(len(ct),size=(5000,len(ct)))].sum(1);den=2*b[:,0]+b[:,1]+b[:,2]
    write_csv(out/'summary.csv',summaries);write_csv(out/'per_label.csv',details);write_csv(out/'by_family.csv',families)
    atomic_json(out/'evaluation_complete.json',dict(checkpoint_sha256=meta['checkpoint_sha256'],test_truncation=truncation(['test']),macro_f1_ci=np.quantile((2*b[:,0]/np.maximum(den,1)).mean(1),[.025,.975]).tolist(),micro_f1_ci=np.quantile(2*b[:,0].sum(1)/np.maximum(den.sum(1),1),[.025,.975]).tolist(),bootstrap_draws=5000,bootstrap_seed=43,bootstrap_unit='episode',evaluation_gpu=torch.cuda.get_device_name(device),torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
    print(json.dumps(summaries,indent=2),flush=True)
if __name__=='__main__':main()
