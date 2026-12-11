"""Fixed experiment plan: validation-only search, lock choices, seed replication, held-out evaluation."""
import argparse,csv,json,subprocess,sys,shutil,zipfile
from pathlib import Path
import numpy as np
from common import MODELS,load_data
from train import atomic_json,digest

LRS=(2e-5,5e-5); SEEDS=(42,43,44); EPOCHS=8
HERE=Path(__file__).resolve().parent

def run_dir(root,m,lr,seed):return root/'runs'/f'{m}_lr{lr:.0e}_seed{seed}'
def read(p):return json.loads(p.read_text())
def records(p):
    with p.open() as f:return list(csv.DictReader(f))
def csv_out(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def choose(root, data_hash):
    candidates=[]; selected={}
    for m in MODELS:
        group=[]
        for lr in LRS:
            path=run_dir(root,m,lr,42)/'training_complete.json'
            if not path.exists():raise RuntimeError(f'Missing validation trial: {path.parent.name}')
            d=read(path); assert d['data_sha256']==data_hash and d['model']==m and d['lr']==lr and d['seed']==42 and d['epochs']==EPOCHS and not d['smoke']
            group.append(dict(model=m,lr=lr,seed=42,best_epoch=d['best_epoch'],validation_macro_f1=d['best_validation']['macro_f1'],checkpoint_sha256=d['checkpoint_sha256']))
        # Deterministic tie-break: lower LR first (candidates already sorted).
        winner=max(group,key=lambda r:r['validation_macro_f1']);selected[m]=winner
        candidates.extend(dict(**r,selected=r==winner) for r in group)
    return selected,candidates

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['check','smoke','tune','lock','replicate','evaluate','report','all','pack'])
    p.add_argument('--data',type=Path,default=HERE/'compact_v2.zip');p.add_argument('--root',type=Path,required=True);p.add_argument('--model',choices=['all',*MODELS],default='all');p.add_argument('--epoch-resume',action='store_true');p.add_argument('--batch-size',type=int,choices=[1,2,4,8,16],default=4);p.add_argument('--keep-checkpoints',action='store_true');a=p.parse_args()
    a.data=a.data.resolve(); a.root=a.root.resolve(); a.root.mkdir(parents=True,exist_ok=True);root=a.root;data_hash=digest(a.data); lock_path=root/'selection.json'
    models=list(MODELS) if a.model=='all' else [a.model]
    plan=dict(data_sha256=data_hash,models=list(MODELS),lrs=list(LRS),seeds=list(SEEDS),epochs=EPOCHS,batch_size=a.batch_size,accum=16//a.batch_size,selection='best validation macro F1; ties lower LR then earliest epoch',thresholds='per-label validation F1',reference='silver')
    plan_path=root/'experiment_plan.json'
    if a.stage!='smoke':
        if plan_path.exists():assert read(plan_path)==plan,'Plan mismatch: use the same batch size and dataset, or new root.'
        else:atomic_json(plan_path,plan)
    def invoke(m,lr,seed,mode):
        out=(root/'smoke'/m) if mode=='smoke' else run_dir(root,m,lr,seed)
        marker=out/('evaluation_complete.json' if mode=='eval' else 'training_complete.json')
        if marker.exists(): print('SKIP completed:',out.name,flush=True);return
        cmd=[sys.executable,str(HERE/'train.py'),'--data',str(a.data),'--out',str(out),'--model',m,'--seed',str(seed),'--lr',str(lr),'--epochs',str(EPOCHS),'--batch-size',str(a.batch_size),'--accum',str(16//a.batch_size),'--mode',mode]
        if a.epoch_resume:cmd.append('--epoch-resume')
        print('\nRUN',m,lr,seed,mode,flush=True);subprocess.run(cmd,cwd=HERE,check=True)
    if a.stage=='check':
        load_data(a.data);print('Dataset SHA256:',data_hash);return
    if a.stage=='smoke':
        for m in models:invoke(m,LRS[0],42,'smoke')
        return
    if a.stage in ('tune','all'):
        if lock_path.exists():print('Selection already locked. No further tuning.');
        else:
            for m in models:
                for lr in LRS:invoke(m,lr,42,'train')
    if a.stage in ('lock','all'):
        selected,candidates=choose(root,data_hash)
        lock=dict(plan=plan,selected=selected)
        if lock_path.exists():assert read(lock_path)==lock,'Selection changed after locking.'
        else:atomic_json(lock_path,lock)
        csv_out(root/'validation_search.csv',candidates)
        print('LOCKED:',json.dumps(selected,indent=2),flush=True)
        if not a.keep_checkpoints:
            for r in candidates:
                if not r['selected']:
                    path=run_dir(root,r['model'],r['lr'],42)/'best_state.pt'
                    if path.exists():path.unlink()
    if a.stage in ('replicate','evaluate','report','all'):
        if not lock_path.exists():raise RuntimeError('Run lock after all four validation trials.')
        lock=read(lock_path);assert lock['plan']==plan
        selected=lock['selected']
    if a.stage in ('replicate','all'):
        for m in models:
            for seed in (43,44):invoke(m,selected[m]['lr'],seed,'train')
    if a.stage in ('evaluate','all'):
        # Before any held-out evaluation require all six training runs to be frozen.
        for m in MODELS:
            lr=selected[m]['lr']
            for seed in SEEDS:
                out=run_dir(root,m,lr,seed);path=out/'training_complete.json'
                if not path.exists():raise RuntimeError(f'Missing final training run: {out.name}')
                d=read(path);assert d['data_sha256']==data_hash and d['model']==m and d['lr']==lr and d['seed']==seed and d['epochs']==EPOCHS and not d['smoke']
                if seed==42: assert d['checkpoint_sha256']==selected[m]['checkpoint_sha256']
        for m in models:
            lr=selected[m]['lr']
            for seed in SEEDS:
                invoke(m,lr,seed,'eval')
                if not a.keep_checkpoints:
                    path=run_dir(root,m,lr,seed)/'best_state.pt'
                    if path.exists():path.unlink()
    if a.stage in ('report','all'):
        from report import generate
        generate(root,selected)
    if a.stage in ('pack','all'):
        # Excludes model weights, input dataset, and incomplete temporary files.
        target=root/'FinPersuasion_Colab_Results.zip'
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob('*')):
                if f.is_file() and f!=target and f.suffix in {'.csv','.json','.jsonl','.png','.svg','.md','.txt'} and 'smoke' not in f.relative_to(root).parts:
                    z.write(f,f.relative_to(root))
            for name in ['train.py','experiment.py','common.py','report.py','README.md','requirements.txt','archived_baselines.csv','finpersuasion/dataset.py','annotation/label_vocab.json']:
                z.write(HERE/name,'code/'+name)
        print('Results bundle:',target,flush=True)
if __name__=='__main__':main()
