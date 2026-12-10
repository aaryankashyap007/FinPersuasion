import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory;f=pd.read_csv(d/'full.csv');r=pd.read_csv(d/'overlap.csv');f['raw_difference_pp']=f.raw_advice_pct-f.raw_nonadvice_pct;cols=['adjusted_pp','ci_low_pp','ci_high_pp','p_holm'];f[['feature','raw_advice_pct','raw_nonadvice_pct','raw_difference_pp',*cols]].merge(r[['feature',*cols]].rename(columns={c:'restricted_'+c for c in cols}),on='feature').to_csv(d/'effects_comparison.csv',index=False)
if __name__=='__main__':main()
