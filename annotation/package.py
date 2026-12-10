"""Build a NEW compact-format snapshot from manually reviewed annotated JSONL.
No automatic replacement for human transcript cleaning, section coding or episode mapping.
"""
import argparse,csv,json,zipfile
from pathlib import Path
from collections import defaultdict
from finpersuasion.dataset import validate

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--splits',type=Path,required=True,help='reviewed episode_id,split CSV');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.splits.open() as f:sp=list(csv.DictReader(f));mapping={r['episode_id']:r['split'] for r in sp}
    assert len(mapping)==len(sp)
    fields=['episode_id','turn_id','speaker','section','text','labels','evidence','advice','uncertain_labels'];rows=[{**{k:r[k] for k in fields},'split':mapping[r['episode_id']]} for r in (json.loads(l) for l in a.input.read_text().splitlines() if l.strip())];validate(rows,strict=False)
    groups=defaultdict(list)
    for r in rows:groups[(r['split'],r['episode_id'])].append(r)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.out,'x',zipfile.ZIP_DEFLATED) as z:
        for (split,ep),rr in groups.items():z.writestr(f'data/{split}/{ep}.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(rr,key=lambda r:r['turn_id'])))
        for name in ['label_vocab.json','GUIDELINES.md']:z.write(Path(__file__).parent/name,'ANNOTATION_GUIDELINES.md' if name=='GUIDELINES.md' else name)
        z.write(a.splits,'episode_splits.csv')
    print('New snapshot:',a.out,len(rows),'records; not the historical v2 release.')
if __name__=='__main__':main()
