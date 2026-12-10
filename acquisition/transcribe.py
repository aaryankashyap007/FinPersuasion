"""CLI adaptation of the original two-phase WhisperX notebook. Outputs stay local."""
import argparse,json,os,gc
from pathlib import Path
from dotenv import load_dotenv
from acquisition.turns import make_turns,assign_roles,write_transcript
PROMPT='यह हिंदी वित्तीय इंटरव्यू है। बातचीत में हिंदी, English, Money Matters, SIP, EMI, loan, investment, savings, salary, credit card, और रुपये के शब्द आ सकते हैं।'

def main():
    p=argparse.ArgumentParser();p.add_argument('--audio',type=Path,default=Path('data/audio'));p.add_argument('--out',type=Path,default=Path('data/transcripts'));p.add_argument('--model',default='large-v3');p.add_argument('--batch-size',type=int,default=4);p.add_argument('--compute-type',default='float16');p.add_argument('--host-overrides',type=Path);p.add_argument('--unrestricted-speakers',action='store_true');a=p.parse_args()
    load_dotenv();token=os.environ.get('HF_TOKEN');
    if not token:p.error('Set HF_TOKEN locally; accept diarization model access terms first.')
    import torch,whisperx
    from whisperx.diarize import DiarizationPipeline
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for historical configuration')
    files=sorted(p for p in a.audio.iterdir() if p.suffix.lower() in {'.mp3','.wav','.m4a','.flac','.ogg'})
    if not files:raise ValueError('No audio found')
    assert len({p.stem for p in files})==len(files),'Duplicate audio stems'
    a.out.mkdir(parents=True,exist_ok=True);cache=a.out/'_asr_cache';cache.mkdir(exist_ok=True);details=a.out/'_speaker_data';details.mkdir(exist_ok=True)
    overrides=json.loads(a.host_overrides.read_text()) if a.host_overrides else {};failures=[]
    model=whisperx.load_model(a.model,'cuda',compute_type=a.compute_type,language='hi',task='transcribe',asr_options={'initial_prompt':PROMPT})
    for f in files:
        try:
            cp=cache/(f.stem+'.json');
            if not cp.exists():
                audio=whisperx.load_audio(str(f));r=model.transcribe(audio,batch_size=a.batch_size,language='hi',task='transcribe');assert r.get('segments');tmp=cp.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False));tmp.replace(cp);del audio
        except Exception as e:failures.append({'episode':f.stem,'stage':'asr','error':type(e).__name__})
    del model;gc.collect();torch.cuda.empty_cache()
    try:am,meta=whisperx.load_align_model(language_code='hi',device='cuda')
    except Exception:am,meta=None,None
    diarizer=DiarizationPipeline(model_name='pyannote/speaker-diarization-community-1',token=token,device='cuda')
    for f in files:
        try:
            cp=cache/(f.stem+'.json');dp=details/(f.stem+'.json');tp=a.out/(f.stem+'.txt')
            if dp.exists() and tp.exists():continue
            raw=json.loads(cp.read_text());audio=whisperx.load_audio(str(f));aligned={'segments':raw['segments']};used_alignment=False
            if am is not None:
                try:aligned=whisperx.align(raw['segments'],am,meta,audio,'cuda',return_char_alignments=False);used_alignment=True
                except Exception:pass
            diar=diarizer(audio,**({} if a.unrestricted_speakers else {'num_speakers':2}));assigned=whisperx.assign_word_speakers(diar,aligned,fill_nearest=True);turns=make_turns(assigned['segments']);assert turns
            host,guest,ids=assign_roles(turns,f.stem,overrides.get(f.stem));write_transcript(turns,tp);dp.write_text(json.dumps(dict(episode=f.stem,host_speaker_id=host,guest_speaker_id=guest,detected_speakers=ids,alignment_used=used_alignment,turns=turns),ensure_ascii=False,indent=2));del audio
        except Exception as e:failures.append({'episode':f.stem,'stage':'diarization','error':type(e).__name__})
        finally:gc.collect();torch.cuda.empty_cache()
    (a.out/'failures.json').write_text(json.dumps(failures,indent=2));print('Failures:',len(failures));
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
