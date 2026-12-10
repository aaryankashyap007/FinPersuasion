"""Regenerate labeled figures from any compatible aggregate results directory."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=a.results;o=a.out;o.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140});
    def read(f):return pd.read_csv(r/f)
    def save(fig,name,note=''):
        if note:fig.text(.02,.015,note,fontsize=8,wrap=True);fig.tight_layout(rect=(0,.05,1,1))
        else:fig.tight_layout()
        for ext in ['png','svg']:fig.savefig(o/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    def labels(s):return s.str.replace('_',' ',regex=False).str.title()
    def barh(df,cols,title,name,xlabel,note='',scale=1):
        fig,ax=plt.subplots(figsize=(9,max(4,len(df)*.38+1.4)));y=np.arange(len(df));w=.8/len(cols)
        for i,c in enumerate(cols):
            v=df[c]*scale;bars=ax.barh(y+(i-(len(cols)-1)/2)*w,v,height=w,label=c.replace('_',' ').title());ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
        ax.set_yticks(y,labels(df.iloc[:,0]));ax.invert_yaxis();ax.set_title(title);ax.set_xlabel(xlabel);ax.margins(x=.15);ax.legend(loc='best');save(fig,name,note)
    ds=read('01_dataset/split_counts.csv');barh(ds[['split','full_segments','screened_segments']],['full_segments','screened_segments'],'Full corpus and screened analysis partitions','01_dataset_splits','Segments')
    df=read('01_dataset/feature_inventory.csv');q=df[df.subset=='full_v2'];barh(q[['feature','positive_pct_assessable']],['positive_pct_assessable'],'Linguistic feature prevalence: full v2','02_feature_prevalence','Positive among assessable labels (%)','Uncertain labels excluded.')
    f=read('02_linguistic_analysis/full.csv');f['raw_difference_pp']=f.raw_advice_pct-f.raw_nonadvice_pct;barh(f[['feature','raw_advice_pct','raw_nonadvice_pct']],['raw_advice_pct','raw_nonadvice_pct'],'Raw feature prevalence by host advice status','03_raw_prevalence','Positive among assessable segments (%)')
    barh(f[['feature','raw_difference_pp','adjusted_pp']],['raw_difference_pp','adjusted_pp'],'Raw versus adjusted linguistic associations','04_raw_vs_adjusted','Advice minus non-advice (percentage points)','Adjustment: log length and position splines, episode fixed effects.')
    q=read('02_linguistic_analysis/overlap.csv').set_index('feature').loc[f.feature].reset_index();fig,ax=plt.subplots(figsize=(9,7));y=np.arange(len(f));
    for d,off,label in [(f,-.15,'Full sample'),(q,.15,'Comparable length (16–75 words)')]:
        x=d.adjusted_pp;ax.errorbar(x,y+off,xerr=[x-d.ci_low_pp,d.ci_high_pp-x],fmt='o',capsize=3,label=label)
        for i,(_,row) in enumerate(d.iterrows()):
            if row.p_holm<.05:ax.annotate('*',(row.adjusted_pp,y[i]+off),xytext=(5,2),textcoords='offset points')
    ax.axvline(0,color='gray',ls='--');ax.set_yticks(y,labels(f.feature));ax.invert_yaxis();ax.set_xlabel('Adjusted difference (pp), pointwise 95% CI');ax.set_title('Sensitivity of adjusted linguistic associations');ax.legend();save(fig,'05_sensitivity_forest','* Holm-adjusted p < 0.05; pointwise confidence intervals are not simultaneous.')
    h=read('02_linguistic_analysis/length_histogram.csv');fig,ax=plt.subplots(figsize=(8,4));
    for k,g in h.groupby('group'):ax.step(g.bin_start,g.pct,where='post',label=k)
    ax.set_xscale('log');ax.set_xlabel('Words per segment (log scale)');ax.set_ylabel('Segments in bin (%)');ax.set_title('Host segment length distribution');ax.legend();save(fig,'06_segment_lengths')
    g=read('02_linguistic_analysis/conversational_progression.csv');fig,ax=plt.subplots(figsize=(8,4));bars=ax.bar(g.fifth.astype(str),g.advice_pct);ax.bar_label(bars,labels=[f'{v:.1f}%\n({int(n)}/{int(d)})' for v,n,d in zip(g.advice_pct,g.advice_segments,g.assessable_host_segments)],padding=3,fontsize=9);ax.set_ylim(0,max(g.advice_pct)*1.25);ax.set_xlabel('Relative interview fifth');ax.set_ylabel('Host advice segments (%)');ax.set_title('Advice concentrates in later interview stages');save(fig,'07_conversational_progression','Denominator: host segments with assessable advice status.')
    co=read('02_linguistic_analysis/cooccurrence_all_pairs.csv');co=co[co.group=='host_advice'];names=list(dict.fromkeys([*co.feature_1,*co.feature_2]));m=np.full((len(names),len(names)),np.nan)
    for _,x in co.iterrows():i=names.index(x.feature_1);j=names.index(x.feature_2);m[i,j]=m[j,i]=x.joint_pct
    fig,ax=plt.subplots(figsize=(9,8));im=ax.imshow(m,vmin=0,vmax=100,cmap='Blues');ax.set_xticks(range(len(names)),[x.replace('_',' ') for x in names],rotation=55,ha='right');ax.set_yticks(range(len(names)),[x.replace('_',' ') for x in names]);fig.colorbar(im,ax=ax,label='Joint positive (%)');ax.set_title('Feature co-occurrence in host advice');save(fig,'08_advice_cooccurrence','Pairwise assessable denominators; diagonal intentionally blank.')
    path=r/'03_human_validation/validation_metrics.csv'
    if path.exists():
        v=pd.read_csv(path);v=v[v.label!='advice'];q=v.pivot(index='label',columns='scope',values='f1').reset_index();barh(q[['label','pooled_unweighted','population_weighted']],['pooled_unweighted','population_weighted'],'Human audit: feature-level F1','09_human_validation','F1 (%)','Single researcher; uncertain judgments masked.',100)
    path=r/'04_classification/test_summary.csv'
    if path.exists():
        c=pd.read_csv(path);barh(c[['model','macro_f1','micro_f1','macro_ap']],['macro_f1','micro_f1','macro_ap'],'Held-out classification performance','10_classification_comparison','Score (%)','Agreement against silver labels; archived or fresh scores depending on input directory.',100)
    base=r/'04_classification';models=['xlmr','muril']
    if all((base/f'{k}_seed42/per_label.csv').exists() for k in models):
        qq=[];fig,ax=plt.subplots(figsize=(8,4))
        for k in models:
            d=read(f'04_classification/{k}_seed42/per_label.csv');qq.append(d[d.split=='test'][['label','f1']].rename(columns={'f1':k}));hist=read(f'04_classification/{k}_seed42/history.csv');ax.plot(hist.epoch,hist.macro_f1*100,marker='o',label=k)
        ax.set_xlabel('Epoch');ax.set_ylabel('Validation macro F1 (%)');ax.set_title('Transformer validation history');ax.legend();save(fig,'12_transformer_training','One seed per model.')
        q=qq[0].merge(qq[1],on='label');barh(q,['xlmr','muril'],'Transformer held-out F1 by feature','11_transformer_per_feature','F1 (%)','Silver reference labels.',100)
    path=r/'05_guest_response/extraction_summary.json'
    if path.exists():
        j=json.loads(path.read_text());fig,ax=plt.subplots(figsize=(8,4));bars=ax.bar(['Host advice','Adjacent guest replies','Replies ≤5 words'],[j['advice'],j['pairs'],j['short']]);ax.bar_label(bars,padding=3);ax.set_ylabel('Segments / candidate pairs');ax.set_title('Guest-response candidate extraction');ax.set_ylim(0,j['advice']*1.15);save(fig,'13_guest_reply_coverage','Extraction only; no verified response outcome labels.')
    print('Figures:',o)
if __name__=='__main__':main()
