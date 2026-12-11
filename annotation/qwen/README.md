# Qwen label-level rerun

The frozen prompts and original inference/scoring scripts are provided. Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, greedy FP16, seed 42, maximum 512 new tokens; separate advice and feature passes. This is a documented prospective rerun on the 100 audit targets, not exact reproduction of historical ChatGPT labels.

Authorized researchers must locally supply `private/inputs.jsonl` (sample_id, speaker, previous, target, next) and `private/references.jsonl` (sample_id, human1, human2, silver, weight), using the original audit manifest and judgments. Neither file is distributed. From this directory, install `requirements.txt` in a CUDA-enabled environment and run `python run.py --acknowledge-private-data --out /absolute/private/output`, then `python score.py --out /absolute/private/output`. Never publish raw model responses. Aggregate results are in `results/10_qwen/`; 200/200 requests valid, not evidence of perfect label accuracy.
