"""Reproduce CPU analyses in a fresh ignored run directory; never overwrite archived results."""
import argparse,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data/compact_v2.zip'));p.add_argument('--out',type=Path,default=Path('runs/reproduction'));p.add_argument('--classical',action='store_true');p.add_argument('--human-csv',type=Path);p.add_argument('--manifest',type=Path);a=p.parse_args()
    if not a.data.is_file():p.error('Place offline dataset ZIP in data/ or pass --data.')
    if a.out.exists():p.error('Use a new run directory.')
    if bool(a.human_csv)!=bool(a.manifest):p.error('Provide both human audit inputs or neither.')
    a.out.mkdir(parents=True);d=a.out/'02_linguistic_analysis';g=a.out/'05_guest_response';g.mkdir();v=a.out/'03_human_validation'
    def run(mod,*args,log=None):
        cmd=[sys.executable,'-m',mod,*map(str,args)];print('Running',mod,flush=True)
        if log:
            with log.open('w') as f:subprocess.run(cmd,stdout=f,check=True)
        else:subprocess.run(cmd,check=True)
    run('analysis.descriptive',a.data,'--out',a.out);run('analysis.adjusted',a.data,'--out',d,log=d/'run.txt');run('analysis.merge_effects',d)
    run('analysis.guest_replies',a.data,'--out',g/'pairs_for_review.csv',log=g/'extraction_summary.json')
    if a.human_csv:run('validation.score',a.human_csv,a.data,a.manifest,v/'validation_metrics.csv')
    if a.classical:
        run('benchmarks.classical','--data',a.data,'--out',a.out/'04_classification');import pandas as pd
        path=a.out/'04_classification';q=pd.read_csv(path/'summary.csv');q[q.split=='test'].to_csv(path/'test_summary.csv',index=False)
    run('figures.plot','--results',a.out,'--out',a.out/'figures');print('Done:',a.out)
if __name__=='__main__':main()
