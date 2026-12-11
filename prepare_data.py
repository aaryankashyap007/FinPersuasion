"""Validate an authorized local archive or repackage an exact pinned HF snapshot."""
import argparse, hashlib, json, zipfile
from pathlib import Path
from finpersuasion.dataset import load_v2
ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'docs/dataset_snapshot.json').read_text())
def check(name,data):
    if hashlib.sha256(data).hexdigest()!=SPEC['members'][name]:
        raise ValueError(f'Snapshot content mismatch: {name}')
def verify(path):
    with zipfile.ZipFile(path) as z:
        for name in SPEC['members']: check(name,z.read(name))
        actual={n for n in z.namelist() if n.startswith('data/') and n.endswith('.jsonl')}
        if actual!={n for n in SPEC['members'] if n.endswith('.jsonl')}:raise ValueError('Unexpected episode files')
    rows=load_v2(path);print(f'Verified {len(rows)} records; all expected member hashes match.')
    print('Archive SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--archive',type=Path);g.add_argument('--source-dir',type=Path);g.add_argument('--download',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'data/compact_v2.zip');p.add_argument('--acknowledge-data-rights',action='store_true');a=p.parse_args()
    if a.archive:verify(a.archive);return
    if a.download:
        if not a.acknowledge_data_rights:p.error('Confirm authorization for this dataset first.')
        from huggingface_hub import snapshot_download
        a.source_dir=Path(snapshot_download(repo_id=SPEC['repo'],repo_type='dataset',revision=SPEC['revision'],allow_patterns=list(SPEC['members'])))
    if a.out.exists():p.error('Output exists; use a fresh path.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(a.out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for name in SPEC['members']:
                data=(a.source_dir/name).read_bytes();check(name,data)
                z.writestr(name,data)
        verify(a.out)
    except Exception:
        a.out.unlink(missing_ok=True);raise
if __name__=='__main__':main()
