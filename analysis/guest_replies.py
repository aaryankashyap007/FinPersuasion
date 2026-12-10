import argparse, csv, json, zipfile, unicodedata
from collections import Counter
from pathlib import Path

ACK = {'okay','yes','जी सर','यस सर','ठीक है','yes sir','ओके','थैंक यू सो मच','ओके सर','थैंक यू सर','थैंक यू सो मच सर','राइट','ठीक','जी','okay sir','हाँ','यस','yes yes','right sir','thank you so much sir','yeah thank you','thank you sir','thank you','ठीक है सर ठीक है','अच्छा','अच्छा अच्छा','अच्छा ठीक है','जी sir','हाँ जी','okay okay','ओकी','बिल्कुल थैंक यू सर'}

def normalize(t):
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c for c in unicodedata.normalize('NFC',t).casefold()).split())

def eligible(r):
    return r['section']=='interview' and r['speaker'] in ('host','guest') and '[unclear]' not in r['text'].lower()

def extract(source):
    with zipfile.ZipFile(source) as z:
        rows=[json.loads(l) for n in z.namelist() if n.startswith('data/') and n.endswith('.jsonl') for l in z.read(n).decode('utf-8').splitlines() if l.strip()]
    rows.sort(key=lambda r:(r['episode_id'],r['turn_id']))
    keys=[(r['episode_id'],r['turn_id']) for r in rows]
    assert len(keys)==len(set(keys))
    result=[]
    for a,b in zip(rows,rows[1:]):
        if not (a['episode_id']==b['episode_id'] and eligible(a) and eligible(b) and a['speaker']=='host' and a['advice']==1 and b['speaker']=='guest'): continue
        result.append(dict(pair_id=f"{a['episode_id']}_{a['turn_id']}_{b['turn_id']}",episode_id=a['episode_id'],host_turn_id=a['turn_id'],guest_turn_id=b['turn_id'],split=a['split'],host_text=a['text'],guest_text=b['text'],guest_words=len(b['text'].split()),review_hint='exact_short_acknowledgment' if normalize(b['text']) in ACK else 'context_review',response_code='',response_evidence='',review_notes=''))
    return result, sum(eligible(r) and r['speaker']=='host' and r['advice']==1 for r in rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('source_zip');p.add_argument('--out',default='pairs_for_review.csv');args=p.parse_args()
    pairs,advice=extract(args.source_zip)
    with open(args.out,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    print(json.dumps(dict(advice=advice,pairs=len(pairs),episodes=len({p['episode_id'] for p in pairs}),short=sum(p['guest_words']<=5 for p in pairs),hints=dict(Counter(p['review_hint'] for p in pairs))),indent=2))
if __name__=='__main__': main()
