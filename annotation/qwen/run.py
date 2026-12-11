import argparse, hashlib, json, pathlib, platform, sys, os, importlib.metadata as md
P=pathlib.Path(__file__).resolve().parent
MODEL='Qwen/Qwen3-4B-Instruct-2507'
REV='cdbee75f17c01a7cc42f958dc650907174af0554'
FEATURES=json.loads((P/'features.json').read_text())
def read(p): return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def parse(raw,keys):
 try:
  raw=raw.strip(); obj=json.loads(raw)
  if not isinstance(obj,dict) or set(obj)!=set(keys): raise ValueError('unexpected keys')
  if any(v is not None and (type(v)!=int or v not in (0,1)) for v in obj.values()): raise ValueError('unexpected values')
  return obj,None
 except (ValueError,TypeError) as e:return None,str(e)
def main():
 a=argparse.ArgumentParser();a.add_argument('--out',type=pathlib.Path,default=P/'results');a.add_argument('--limit',type=int,default=100);a.add_argument('--acknowledge-private-data',action='store_true');args=a.parse_args()
 if not args.acknowledge_private_data:a.error('Use an authorized compute environment only; acknowledge private-data handling.')
 if not 1<=args.limit<=100:a.error('limit must be 1..100')
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 set_seed(42); torch.backends.cuda.matmul.allow_tf32=False
 out=args.out;out.mkdir(parents=True,exist_ok=True)
 inputs=read(P/'private/inputs.jsonl'); prompts={k:(P/f'prompts/{k}.txt').read_text() for k in ['advice','features']}
 meta={'model':MODEL,'revision':REV,'seed':42,'dtype':'float16','do_sample':False,'max_new_tokens':512,'batch_size':1,'python':sys.version,'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'versions':{x:md.version(x) for x in ['torch','transformers','accelerate','huggingface-hub']},'input_sha256':sha(P/'private/inputs.jsonl'),'feature_sha256':sha(P/'features.json'),'script_sha256':sha(P/'run.py'),'prompt_sha256':{k:sha(P/f'prompts/{k}.txt') for k in prompts}}
 mf=out/'metadata.json'
 if mf.exists() and json.loads(mf.read_text())!=meta:raise RuntimeError('Run configuration changed; use a new output directory')
 mf.write_text(json.dumps(meta,indent=2))
 tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=False)
 model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float16,device_map={'':0},trust_remote_code=False,use_safetensors=True,attn_implementation='eager').eval()
 for task,keys in [('advice',['advice']),('features',FEATURES)]:
  path=out/f'{task}.jsonl';done={r['sample_id'] for r in read(path)} if path.exists() else set()
  with path.open('a',encoding='utf8') as f:
   for r in inputs[:args.limit]:
    if r['sample_id'] in done:continue
    payload={k:r[k] for k in ['speaker','previous','target','next']}; prompt=prompts[task]+'\nTRANSCRIPT JSON:\n'+json.dumps(payload,ensure_ascii=False)
    text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    enc=tok(text,return_tensors='pt',add_special_tokens=False).to(model.device)
    with torch.inference_mode():ids=model.generate(**enc,do_sample=False,max_new_tokens=512,pad_token_id=tok.eos_token_id)
    raw=tok.decode(ids[0,enc['input_ids'].shape[1]:],skip_special_tokens=True);parsed,error=parse(raw,keys)
    f.write(json.dumps({'sample_id':r['sample_id'],'raw':raw,'labels':parsed,'error':error,'input_tokens':enc['input_ids'].shape[1],'output_tokens':ids.shape[1]-enc['input_ids'].shape[1]},ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno());print(task,r['sample_id'],'OK' if error is None else 'INVALID',flush=True)
if __name__=='__main__':main()
