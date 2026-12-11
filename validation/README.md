# Validation

All workbooks, row-level labels, context and manifests stay outside the public code repository. Scores in `results/` are aggregate outputs from the supplied archives, not a claim that independent human work was witnessed. The 100-target audit uses pairwise assessable labels; the two additional association studies use different sampling frames and are not pooled. The 150 test targets and 50-target overlapping subset are not adjudicated gold. No tuning on these human references.

From the repository root (install `openpyxl` in addition to the CPU dependencies):

```bash
python -m validation.two_annotator --a data/audit/A.xlsx --b data/audit/B.xlsx --manifest data/audit/sample_manifest.csv --data data/compact_v2.zip --out runs/audit.csv
python -m validation.targeted data/targeted/advice.xlsx data/targeted/features.xlsx --manifest data/targeted/sample_manifest.csv --out runs/targeted
python -m validation.independent data/independent/A.xlsx data/independent/B.xlsx --manifest-dir data/independent --data data/compact_v2.zip --out runs/independent --pred xlmr42=runs/final_gpu/runs/xlmr_lr2e-05_seed42/test_predictions.jsonl
```

Repeat `--pred name=path` for the remaining five final runs. The independent scorer checks text hashes and all prediction reference labels against the supplied snapshot; predictions must be complete test files with the original reference and prediction dictionaries. A manifest directory contains `association_manifest.csv` and `test_manifest.csv`. The first targeted scorer also writes a private joined table. `--out` paths are local and should remain ignored by Git.

For 200-target sampling, use the original 200-row manifest (length/position cells and overlap/IPW weights); for 148 targets, use the 148-row original manifest, with equal overlap weights and log(1+words), and the held-out manifest. Do not recreate a different audit sample and present it as the original. Human-association tables retain nonsignificant results. The second audit's estimates use common assessable rows, unlike the first study's source-specific exclusions. Identical judgments on all 600 overlapping items are reported explicitly and require documented provenance.
