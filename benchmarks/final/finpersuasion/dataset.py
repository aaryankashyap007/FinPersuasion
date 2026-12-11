"""Compact v2 loading, validation, and feature masking shared across stages."""
import json, zipfile
from pathlib import Path
from collections import Counter
FAMILIES=json.loads((Path(__file__).resolve().parents[1]/'annotation/label_vocab.json').read_text())
LABELS=[k for labels in FAMILIES.values() for k in labels]
SPLITS=('train','validation','test')

def eligible(r):
    return r['section']=='interview' and r['speaker'] in ('host','guest') and '[unclear]' not in r['text'].lower()

def vector(r, labels=LABELS):
    return [-1 if f in r['uncertain_labels'] else int(f in r['labels']) for f in labels]

def validate(rows, strict=True):
    keys=set(); splits={}; vocab=set(LABELS); spans=0
    for r in rows:
        key=(r['episode_id'],r['turn_id']); assert key not in keys, key; keys.add(key)
        assert r['split'] in SPLITS and splits.setdefault(key[0],r['split'])==r['split'], key
        assert isinstance(r['text'],str) and r['text'].strip(),key
        assert r['speaker'] in ('host','guest','unknown'),key
        assert r['advice'] in (0,1,None),key
        pos=set(r['labels']); unc=set(r['uncertain_labels']); assert pos|unc <= vocab and not pos&unc,key
        assert len(pos)==len(r['labels']) and len(unc)==len(r['uncertain_labels']),key
        covered=set()
        for e in r['evidence']:
            assert e['label'] in pos and 0<=e['start']<e['end']<=len(r['text']),key
            assert r['text'][e['start']:e['end']]==e['text'],key
            covered.add(e['label']);spans+=1
        assert covered==pos,key
    if strict:
        assert len(rows)==8211 and len(splits)==93 and spans==11529
        assert Counter(r['split'] for r in rows)=={'train':5832,'validation':1198,'test':1181}
        assert Counter(r['split'] for r in rows if eligible(r))=={'train':5089,'validation':1052,'test':1133}
    return spans

def load_v2(path, strict=True):
    with zipfile.ZipFile(path) as z:
        if z.testzip(): raise ValueError('Corrupted archive')
        rows=[json.loads(line) for n in sorted(z.namelist()) if n.startswith('data/') and n.endswith('.jsonl') for line in z.read(n).decode('utf-8').splitlines() if line.strip()]
    validate(rows,strict)
    return sorted(rows,key=lambda r:(r['episode_id'],r['turn_id']))
