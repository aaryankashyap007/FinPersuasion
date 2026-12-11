"""Aggregate three-seed results and create review-ready figures."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import MODELS

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def generate(root,selected):
    from experiment import run_dir,LRS,SEEDS,HERE
    out=root/'report';out.mkdir(exist_ok=True)
    rows=[]; details=[]; families=[]; boot=[]
    for m in MODELS:
        lr=selected[m]['lr']
        for seed in SEEDS:
            d=run_dir(root,m,lr,seed)
            if not (d/'evaluation_complete.json').exists():raise RuntimeError(f'Missing evaluation: {d.name}')
            rows.extend(read(d/'summary.csv'));details.extend(dict(model=m,seed=seed,**r) for r in read(d/'per_label.csv'));families.extend(dict(model=m,seed=seed,**r) for r in read(d/'by_family.csv'))
            ci=json.loads((d/'evaluation_complete.json').read_text());boot.append(dict(model=m,seed=seed,macro_f1_low=ci['macro_f1_ci'][0],macro_f1_high=ci['macro_f1_ci'][1],micro_f1_low=ci['micro_f1_ci'][0],micro_f1_high=ci['micro_f1_ci'][1]))
    write(out/'per_seed.csv',rows);write(out/'per_label.csv',details);write(out/'by_family.csv',families);write(out/'episode_bootstrap_ci.csv',boot)
    agg=[]
    for m in MODELS:
        for split in ['test','test_no_exact_overlap']:
            subset=[r for r in rows if r['model']==m and r['split']==split];assert len(subset)==3
            for metric in ['macro_f1','micro_f1','macro_ap']:
                values=np.array([float(r[metric]) for r in subset]);agg.append(dict(model=m,split=split,metric=metric,n_seeds=len(values),mean=values.mean(),sample_sd=values.std(ddof=1),minimum=values.min(),maximum=values.max()))
    write(out/'three_seed_summary.csv',agg)
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,m in zip(axes,MODELS):
        for lr in LRS:
            h=read(run_dir(root,m,lr,42)/'history.csv');x=[int(r['epoch']) for r in h];y=[100*float(r['macro_f1']) for r in h];ax.plot(x,y,'o-',label=f'LR {lr:.0e}'+(' (selected)' if lr==selected[m]['lr'] else ''))
        ax.set(title=m.upper(),xlabel='Epoch',ylabel='Validation macro F1 (%)',xticks=range(1,9));ax.grid(alpha=.25);ax.legend(fontsize=9)
    fig.suptitle('Validation-only hyperparameter comparison (seed 42)');save(fig,'01_validation_search')
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True)
    archived=read(HERE/'archived_baselines.csv');names={'majority':'Majority','role_length':'Role + length','word_svm':'Word SVM','word_char_svm':'Word + char SVM'}
    for ax,metric in zip(axes,['macro_f1','micro_f1','macro_ap']):
        for j,m in enumerate(MODELS):
            v=np.array([float(r[metric])*100 for r in rows if r['model']==m and r['split']=='test']);ax.errorbar(j,v.mean(),yerr=[[v.mean()-v.min()],[v.max()-v.mean()]],fmt='o',capsize=5,label='Mean + min–max' if j==0 else None);ax.scatter(np.full(len(v),j)+np.array([-.08,0,.08]),v,alpha=.8,s=20)
        for r in archived:
            if r['split']=='test' and r['model'] in ('role_length','word_char_svm'):
                ax.axhline(float(r[metric])*100,ls='--' if r['model']=='word_char_svm' else ':',alpha=.7,label=names[r['model']]+' (archived)')
        ax.set(xticks=[0,1],xticklabels=['XLM-R','MuRIL'],title=metric.replace('_',' ').title(),ylabel='Score (%)',ylim=(0,100));ax.grid(axis='y',alpha=.25);ax.legend(fontsize=7,loc='lower left')
    fig.suptitle('Held-out screened test set: three seeds per selected transformer');save(fig,'02_test_seed_comparison')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,m in zip(axes,MODELS):
        for seed in SEEDS:
            h=read(run_dir(root,m,selected[m]['lr'],seed)/'history.csv');ax.plot([int(r['epoch']) for r in h],[100*float(r['macro_f1']) for r in h],'o-',label=f'Seed {seed}')
        ax.set(title=f'{m.upper()} (LR {selected[m]["lr"]:.0e})',xlabel='Epoch',ylabel='Validation macro F1 (%)',xticks=range(1,9));ax.grid(alpha=.25);ax.legend()
    fig.suptitle('Selected configurations: validation learning curves across seeds');save(fig,'03_selected_learning_curves')
    (out/'README.md').write_text('''# New transformer results\n\nScores in CSVs are fractions (multiply by 100 for percentages). Three-seed sample SD and min–max summarize seed variability; episode bootstrap intervals describe test-episode sampling uncertainty within each seed, not across-seed uncertainty. All predictions agree/disagree with silver reference labels, not gold labels. The no-exact-overlap test subset excludes 68 normalized repeated texts; it is a sensitivity check, not a separate tuning set. The prior baseline table is archived and unchanged. Seed 42 participated in learning-rate selection; the 3-seed summary is not an independent estimate of hyperparameter-search variability.\n''')
    print('\nThree-seed summary (fractions):')
    for r in agg:print(r)
