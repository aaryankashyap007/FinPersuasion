# Cell 6 — Format recognized words as speaker turns
import re

def join_fragments(fragments):
    text = ' '.join(str(x).strip() for x in fragments if str(x).strip())
    text = re.sub(r'\s+([।,.:;!?%])', r'\1', text)
    text = re.sub(r'([\(\[“\{])\s+', r'\1', text)
    return re.sub(r'\s+', ' ', text).strip()

def make_turns(segments, gap_seconds=3.5):
    """Split a WhisperX segment at word-level speaker switches when possible."""
    parts = []
    for seg in segments:
        words = seg.get('words') or []
        if words:
            for w in words:
                word_text = str(w.get('word', '')).strip()
                if not word_text:
                    continue
                parts.append({
                    'speaker_id': w.get('speaker') or seg.get('speaker') or 'UNKNOWN',
                    'start': float(w.get('start', seg['start'])),
                    'end': float(w.get('end', seg['end'])),
                    'text': word_text
                })
        else:
            content = str(seg.get('text','')).strip()
            if content:
                parts.append({
                    'speaker_id': seg.get('speaker') or 'UNKNOWN',
                    'start': float(seg['start']), 'end': float(seg['end']), 'text': content
                })

    turns = []
    for part in parts:
        if (turns and part['speaker_id'] == turns[-1]['speaker_id']
                and part['start'] - turns[-1]['end'] <= gap_seconds):
            turns[-1]['end'] = max(turns[-1]['end'], part['end'])
            turns[-1]['fragments'].append(part['text'])
        else:
            turns.append({
                'speaker_id':part['speaker_id'],
                'start':part['start'], 'end':part['end'],
                'fragments':[part['text']]
            })
    for turn in turns:
        turn['text'] = join_fragments(turn.pop('fragments'))
    return turns

def assign_roles(turns, episode_id, override=None):
    """Default mapping: first identified speaker = host; second = guest."""
    ids = list(dict.fromkeys(t['speaker_id'] for t in turns if t['speaker_id'] != 'UNKNOWN'))
    host = override or (ids[0] if ids else None)
    if override and override not in ids:
        raise ValueError(f'Host override {override!r} not found in speakers {ids}')
    guest = next((sid for sid in ids if sid != host), None)
    mapping = {host:'होस्ट', guest:'गेस्ट'}
    mapping.pop(None, None)
    others = [sid for sid in ids if sid not in {host, guest}]
    mapping.update({speaker:f'वक्ता {i+3}' for i, speaker in enumerate(others)})
    for t in turns:
        t['role'] = mapping.get(t['speaker_id'], 'वक्ता (अस्पष्ट)')
    return host, guest, ids

def write_transcript(turns, out_path):
    text = '\n\n'.join(f"{t['role']}: {t['text']}" for t in turns if t['text'].strip()) + '\n'
    out_path.write_text(text, encoding='utf-8')
