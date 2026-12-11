> Historical archive: not the final protocol or complete validation results. See the root README and current provenance.

# FinPersuasion researcher annotation audit (private working package)

The submitted workbook was converted to completed.csv and scored against compact v2 using the pre-existing sample_manifest.csv and score_validation.py. All 100 IDs, text and speaker fields matched the source. All 1,300 judgments were valid (843 negative, 372 positive, 85 uncertain). The 12 linguistic features had 1,103 jointly assessable label decisions out of 1,200; advice had 89 out of 100. Uncertain labels on either side were excluded feature-wise.

Sampling: 40 host advice segments, 30 other host segments (including uncertain advice), 30 guest segments, from 56 episodes. Frame sizes: 677, 3277, 3320. Population-weighted results use inverse sampling probabilities within these silver-defined strata; they are conditional on assessable judgments. Macro summaries average per-feature metrics, excluding advice. No confidence intervals are estimated.

| Metric | Unweighted macro | Weighted macro |
|---|---:|---:|
| Agreement | 92.56% | 94.87% |
| Precision | 93.71% | 90.42% |
| Recall | 72.77% | 66.89% |
| F1 | 79.92% | 72.84% |
| Cohen's kappa | 0.745 | 0.697 |

Advice: 97.75% agreement, 97.44% F1, kappa 0.954 unweighted; 98.0% agreement, 91.1% F1, kappa 0.899 weighted (rounded). Human judgments are the comparator. High certainty and empathy have low recall; rare labels have small denominators. This is a single-researcher audit, not independent multi-annotator gold validation, evidence-span validation or audio verification. The workbook was supplied as completed human annotations; the process of filling it was not observed. The researcher confirmed blinding; the process was not independently observed.

Re-run with private original inputs using `python -m validation.score completed.csv compact_v2.zip sample_manifest.csv runs/human/validation_metrics.csv`.

PRIVATE: completed.csv contains transcript excerpts and annotations; do not redistribute without appropriate permissions. Public release can use aggregate metrics and code after review of data rights and anonymization.
