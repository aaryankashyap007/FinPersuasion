"""Optional audio acquisition for recordings you have permission to download."""
import os,argparse,subprocess
from pathlib import Path
from dotenv import load_dotenv

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('data/audio'));p.add_argument('--authorized',action='store_true');a=p.parse_args()
    if not a.authorized:p.error('Confirm acquisition is authorized with --authorized.')
    load_dotenv();url=os.environ.get('YT_PLAYLIST_URL');
    if not url:p.error('Set YT_PLAYLIST_URL locally in .env (never commit).')
    a.out.mkdir(parents=True,exist_ok=True)
    subprocess.run(['yt-dlp','--yes-playlist','--no-overwrites','--extract-audio','--audio-format','mp3','--download-archive',str(a.out/'downloaded.txt'),'-o',str(a.out/'%(playlist_index)03d.%(ext)s'),'--',url],check=True)
if __name__=='__main__':main()
