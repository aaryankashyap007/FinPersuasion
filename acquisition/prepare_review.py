"""Create a draft segmentation file for MANUAL role, text and section review."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--details',type=Path,default=Path('data/transcripts/_speaker_data'));p.add_argument('--out',type=Path,default=Path('data/segments_for_review.jsonl'));a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as out:
        for f in sorted(a.details.glob('*.json')):
            data=json.loads(f.read_text())
            for i,t in enumerate(data['turns'],1):
                speaker={'होस्ट':'host','गेस्ट':'guest'}.get(t['role'],'unknown');r=dict(episode_id=f.stem,turn_id=i,speaker=speaker,section='UNREVIEWED',text=t['text']);out.write(json.dumps(r,ensure_ascii=False)+'\n')
    print('Review every section and role; correct transcript text only against source. Assign stable episode IDs and exclude host-only recap explicitly.')
if __name__=='__main__':main()
