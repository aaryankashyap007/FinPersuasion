PRIVATE SCORING PACKAGE — open only after the blinded workbook is completed.
Sampling frame: v2 screened interview records, known host/guest, no [unclear].
Random sample without replacement within strata; Python random.Random(20261209), quotas 40 host advice (advice=1), 30 other host (including uncertain advice), 30 guest. Selected records shuffled. Frame counts are in manifest. Sampling unit is segment; episodes can repeat. No feature balancing. Some labels may have too few positives for useful estimates.
Use the original FinPersuasion_HF_Compact_v2 ZIP. Save Annotate sheet as UTF-8 CSV; run:
python score_validation.py completed.csv /path/to/FinPersuasion_HF_Compact_v2.zip
This evaluates binary labels only, not evidence-span accuracy, ASR accuracy, or independent inter-annotator agreement. Missing answers rejected; uncertainty masked separately on either side. Reports per-label pooled, stratified and population-weighted metrics. Advice reported separately. Do not interpret an undefined score as zero. Do not claim a gold dataset based on a single researcher audit.

Repository note: private sample manifest and completed judgments are not included. See root README for adapted CLI.
