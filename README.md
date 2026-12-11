# FinPersuasion

**How a Finfluencer Advises: A Computational Linguistic Study of Hindi and English Financial Dialogue**

Research code and aggregate results for a within-speaker study of financial advice in 93 episodes of a Hindi–English advisory series. We compare advisory and other host speech, controlling for segment length, relative episode position and episode-level variation, and evaluate automatic detection of 12 lexical, rhetorical and epistemic features. The study describes language, not actual persuasion, financial performance or guest behavior.

**Dataset:** [FinPersuation on Hugging Face](https://huggingface.co/datasets/aksupes1/FinPersuation) (historical spelling), compact v2, [observed revision `a4c3f6f`](https://huggingface.co/datasets/aksupes1/FinPersuation/tree/a4c3f6f0273ea8b944cb565e3c1684a471a31600). Code and dataset access are separate; review source rights and institutional requirements before use or redistribution. See [provenance](docs/PROVENANCE.md). Manuscript status: research submission draft; not an accepted publication.

## Main results

| Corpus / analysis | Value |
|---|---:|
| Episodes / full segments | 93 / 8,211 |
| Screened segments | 7,274 |
| Assessable host advice / non-advice | 677 / 3,183 |
| Structurally matching evidence spans | 11,529 |
| Benefit framing, adjusted difference | +19.91 pp |
| Numerical reasoning, adjusted difference | −8.34 pp |
| Advice segments in final two episode fifths | 621 / 677 (91.7%) |
| Two-annotator audit, macro F1 / mean κ | 81.9% / 0.77 |
| Additional 148-segment human association: benefit framing | +22.78 pp (95% CI 8.14–37.42; Holm p=.0115) |

The earlier 200-segment experiment did not yield a Holm-significant human association. Numerical reasoning retains its negative direction in the additional experiment, but is not independently significant under human labels. See the full tables and [validation documentation](validation/README.md). Human evidence is conditional on the reported annotation provenance; the human-reference subsets are not adjudicated gold.

### Held-out feature detection

Scores are percentages; transformers show mean ± sample SD across seeds 42, 43 and 44. Classical baselines are archived single-run results, not rerun in this follow-up.

| Model | Macro F1 | Micro F1 | Macro AP |
|---|---:|---:|---:|
| Majority | 0.00 | 0.00 | 12.05 |
| Role + length | 48.56 | 58.98 | 52.32 |
| Word SVM | 64.75 | 77.23 | 69.23 |
| Word + character SVM | 66.51 | 79.22 | 72.39 |
| XLM-R base | 67.57 ± 1.50 | 81.10 ± 0.43 | 73.35 ± 0.40 |
| MuRIL base | 46.41 ± 9.65 | 57.39 ± 12.86 | 43.05 ± 17.84 |

XLM-R has the highest mean score, without an established significant advantage over SVM. The test contains 1,133 screened turns from 14 episodes. Human-reference macro F1 for XLM-R is 68.63 ± 0.82 (150 targets) and 70.23 ± 1.35 (overlapping 50-target subset); sampling-weighted scores are 59.90 ± 0.92 and 62.76 ± 0.99. See `results/08_human_reference/` for both models and all weighting schemes.

## Repository map

```text
acquisition/           Optional authorized audio / ASR / diarization helpers
annotation/            Codebook, prospective annotation, Qwen frozen prompts
analysis/              Descriptives, regressions, robustness and reply extraction
finpersuasion/         Dataset validation, screening and label encoding
validation/            100-, 200-, 148-target and held-out scoring scripts
benchmarks/            Reconstructed classical and archived transformer runner
benchmarks/final/      Completed study's staged multi-seed training protocol
figures/               Plot generation
results/               Aggregate tables, metadata, figures and earlier archives
docs/                  Provenance and snapshot fingerprints
tests/                 Synthetic-data checks
prepare_data.py        Validate or repack the pinned dataset
run_cpu.py             CPU reproduction entry point
```

## Reproduce the study

Use Python 3.11 or 3.12, a separate CUDA environment for model training and an authorized local storage directory for data. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 1. Reference dataset

Prefer the original offline compact v2 ZIP from the study archive. Its SHA-256 is `bb0945da98c87216ef2b56c385921100bb4c3128d77614fda76da7fdc42240f4`. Place it at `data/compact_v2.zip` and verify:

```bash
python prepare_data.py --archive data/compact_v2.zip
```

With authorization, alternatively obtain the pinned Hugging Face revision and construct a local compatible ZIP:

```bash
pip install huggingface_hub
python prepare_data.py --download --acknowledge-data-rights
```

The helper checks every episode file and vocabulary against local reference SHA-256 fingerprints and validates all counts and evidence spans. A repacked ZIP may have different archive-level bytes while containing identical episode files. Remote byte equivalence was not tested during packaging: a mismatch stops the helper instead of silently substituting data. For an existing HF checkout, use `--source-dir PATH`. The dataset is not embedded in this repository.

| Split | Episodes | Full | Screened |
|---|---:|---:|---:|
| Train | 65 | 5,832 | 5,089 |
| Validation | 14 | 1,198 | 1,052 |
| Test | 14 | 1,181 | 1,133 |

Each segment has `episode_id`, `turn_id`, `speaker`, `section`, `text`, `labels`, `uncertain_labels`, `evidence`, `advice`, and `split`. Present = listed in `labels`; uncertain = listed in `uncertain_labels`; absent = neither. Uncertain labels are masked, not treated as negatives. Evidence offsets are Unicode character positions, start inclusive and end exclusive. Advice is a separate 0/1/null label, not a classification target. See [annotation guidelines](annotation/GUIDELINES.md). Do not mix episode splits or silently regenerate original labels.

### 2. CPU analyses

```bash
python run_cpu.py --data data/compact_v2.zip --out runs/cpu_v2
python -m analysis.robustness data/compact_v2.zip --out runs/robustness
python run_cpu.py --data data/compact_v2.zip --out runs/cpu_models --classical
```

These regenerate corpus statistics, raw and adjusted associations, length-restricted estimates, sequential adjustment, logistic and matched sensitivity checks, position bins and co-occurrences. Guest-reply extraction creates private review data. The classical implementation is a reconstruction: the archived word+char SVM is 66.51 macro F1, while the reconstructed run achieved 66.13. Do not treat them as identical. Use a fresh output directory for every run.

### 3. Final transformer benchmark (CUDA)

Use GPU-enabled PyTorch appropriate for your environment. Install the final runner's dependencies in a separate environment. The final protocol compares two learning rates (2e-5, 5e-5) on validation data, then locks the selected LR and evaluates three seeds. Maximum eight epochs, effective batch 16, max length 512, masked weighted BCE, validation-selected thresholds. See [training instructions](benchmarks/final/README.md).

```bash
pip install -r benchmarks/final/requirements.txt
python benchmarks/final/experiment.py check --data data/compact_v2.zip --root runs/final_gpu
python benchmarks/final/experiment.py all --data data/compact_v2.zip --root runs/final_gpu --epoch-resume
```

This includes four tuning trials and four additional seed runs. Reference model revisions, actual version metadata, thresholds, validation histories and aggregate results are preserved under `results/06_final_transformers/`. The old three-epoch runner and its historical outputs are retained only for provenance. GPU training was completed in the supplied Colab archive; this release packaging does not rerun GPU training. Seed 42 participated in hyperparameter selection, and the test split was previously used in earlier experiments.

### 4. Annotation validation and Qwen rerun

See [validation instructions](validation/README.md) for the original 100-target audit and both targeted association studies plus the held-out transformer evaluation. These require original restricted manifests and completed workbooks, which are not publicly bundled. A separate [Qwen rerun](annotation/qwen/README.md) includes fixed prompts, pinned model, inference and scoring code, and aggregate results. The unknown historical ChatGPT version cannot be reproduced exactly; the Qwen run tests the reconstructed protocol, not exact historical labels. Annotation provenance must be documented independently of agreement metrics.

### 5. Reference tables and figures

Start with [results/final_classifier_table.csv](results/final_classifier_table.csv) and [results/README.md](results/README.md). CSV scores are fractions unless a column explicitly denotes percentage points or percentages. All newer results are included as aggregate files. The earlier `results/figures/` charts show archived scores, including legacy one-seed transformer plots, and are not the final classifier comparison. Final learning curves and seed plots are in `results/06_final_transformers/report/`.

## Privacy, release and citation

This repository excludes raw recordings, guest-linked source IDs, transcript copies, human workbooks, private manifests, raw model predictions and credentials. Review the separate Hugging Face dataset for redistribution rights and residual identifiability: public videos and masked names do not imply consent. Do not use the corpus to profile people or deliver automated financial advice. See [provenance and limits](docs/PROVENANCE.md). The code is not assigned a new license by this package; the authors must select an appropriate code license before release. Do not represent source data as covered by a code license.

For citation, use the manuscript title above and the eventual paper citation or versioned Git commit. Before anonymous review, follow the venue's anonymity policy: keep identifying links out of the review copy or use an anonymous artifact as permitted. Do not claim publication or acceptance until confirmed.
