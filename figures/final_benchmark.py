"""Regenerate the final benchmark comparison from the canonical aggregate CSV."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--table',type=Path,default=Path('results/final_classifier_table.csv'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=pd.read_csv(a.table); names=['Majority','Role + length','Word SVM','Word + char SVM','XLM-R','MuRIL']; fig,axes=plt.subplots(1,3,figsize=(13,4.8),sharey=True)
    for ax,k,title in zip(axes,['macro_f1','micro_f1','macro_ap'],['Macro F1','Micro F1','Macro AP']):
        bars=ax.barh(np.arange(len(d)),100*d[k],xerr=100*d[k+'_sd'].fillna(0),capsize=3,color=['#A4AAB2']*4+['#247C83','#6486A0']);ax.set_yticks(range(len(d)),names);ax.set_xlim(0,100);ax.set_title(title);ax.set_xlabel('Score (%)');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    axes[0].invert_yaxis();fig.suptitle('Held-out feature detection — final benchmark');fig.text(.5,.02,'Classical: archived single-run scores. Transformers: mean ± sample SD over three seeds.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.06,1,.94));a.out.mkdir(parents=True,exist_ok=True)
    for ext in ['png','svg']:fig.savefig(a.out/f'final_classifier_comparison.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
