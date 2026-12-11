> Historical archive: not the final protocol or complete validation results. See the root README and current provenance.

# FinPersuasion

A research project on lexical, rhetorical and epistemic strategies in Hindi–English financial advisory conversations. This repository contains modular research code, aggregate reference results, and publication-style figures. It supports corpus analysis, uncertainty-aware classification and a single-researcher annotation audit.

**Status:** research / internal manuscript under review. The repository is designed to exclude private transcript text, audio, identifiers linking guests to source videos, raw predictions and judgments, and secrets. Review ethics, rights, and venue anonymity requirements before public release. Dataset access and redistribution are separate from code access.

## 1. Main results

| Result | Reference value |
|---|---:|
| Retained episodes / full dataset segments | 93 / 8,211 |
| Screened analysis segments | 7,274 |
| Host advice / non-advice segments | 677 / 3,183 |
| Evidence spans passing structural checks | 11,529 |
| Benefit framing adjusted difference | +19.91 pp |
| Numerical reasoning adjusted difference | −8.34 pp |
| Human audit macro F1, unweighted / population-weighted | 79.92% / 72.84% |
| Archived word + character SVM macro F1 | 66.51% |
| Fresh reconstructed word + character SVM macro F1 | 66.13% |
| Adjacent guest-reply candidates | 409 |

Read `results/README.md`, `results/figures/figure_index.csv`, and `docs/PROVENANCE.md`. Reference outputs are archived rather than silently replaced by new runs. Guest-reply counts are extraction coverage only; no causal persuasion claim. Silver annotations remain silver after the audit.

## 2. Repository layout

```text
FinPersuasion/
├── README.md
├── .gitignore
├── requirements*.txt
├── run_cpu.py
├── acquisition/          # download, WhisperX, alignment, diarization, review preparation
├── annotation/           # codebook, vocabulary, new annotation helper, snapshot packaging
├── finpersuasion/        # common compact dataset loader, validation, masking
├── analysis/             # descriptive, adjusted, sensitivity, co-occurrence, reply extraction
├── validation/           # human audit scoring
├── benchmarks/           # CPU baselines, XLM-R/MuRIL, paired bootstrap
├── figures/              # regenerate plots from numerical tables
├── results/              # reference aggregate results and 13 PNG/SVG plots
├── docs/                 # provenance and verification instructions
├── data/                 # local inputs (ignored except README)
└── runs/                 # local fresh outputs (ignored except README)
```

## 3. Setup (recommended Python 3.11 or 3.12)

Run commands from the repository root. CPU environment is separate from the audio/GPU environments to avoid dependency conflicts. Install FFmpeg and yt-dlp only if doing authorized audio processing.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use the team's authorized offline HF Compact v2 ZIP. Copy it (do not unzip) to `data/compact_v2.zip`, or use its existing path via `--data`. The dataset repository is `https://huggingface.co/datasets/aksupes1/FinPersuation` (historical spelling). Access may require permission; this code does not make the dataset public. Remove identifying links for anonymous review.

### Reproduce the CPU analysis

```bash
python run_cpu.py --data data/compact_v2.zip --out runs/cpu_v2
```

This regenerates corpus statistics, feature inventories, position bins, co-occurrences, segment lengths, adjusted regressions, comparable-length sensitivity checks, guest-reply candidates and plots. To also run the reconstructed CPU classification experiments:

```bash
python run_cpu.py --data data/compact_v2.zip --out runs/cpu_models --classical
```

Each run directory must be new. Use `results/` to inspect the existing paper reference outputs; `runs/` is for new results. Compare full/overlap CSVs rather than rounded figure annotations. `--classical` generates a reconstructed baseline table, not an exact historical CPU replication.

### Human annotation audit (optional, with the existing private files)

Extract `completed.csv` and `sample_manifest.csv` from the original Human Validation Results ZIP into `data/validation/`. These files are not included in this repository. The completed CSV needs `sample_id`, `speaker`, `target_text`, each of the 12 features, and `advice`; the manifest must preserve the original sampling strata and sizes. Do not use a different sample with the old manifest.

```bash
python -m validation.score data/validation/completed.csv data/compact_v2.zip data/validation/sample_manifest.csv runs/human/validation_metrics.csv
```

Or include both `--human-csv data/validation/completed.csv --manifest data/validation/sample_manifest.csv` when invoking `run_cpu.py`. Precision/recall treat human judgments as comparator, masking uncertain human or silver labels. Population weighting uses inverse stratum sampling probabilities. No independent multi-annotator or audio/evidence-span validation is claimed.

### Transformer experiments (CUDA)

Create a separate virtual environment with Python compatible with your GPU PyTorch installation. Install `requirements-gpu.txt`; use the appropriate CUDA PyTorch build for your machine. The original runs used T4, FP16, seed 42, 3 epochs, batch 4 × accumulation 4, max 512 tokens, LR 2e-5, class-weighted masked BCE, validation-selected per-label thresholds. The adapted runner uses the saved model revisions and v2 split IDs.

```bash
python -m benchmarks.transformer --data data/compact_v2.zip --out runs/gpu --check-data
python -m benchmarks.transformer --data data/compact_v2.zip --out runs/gpu --model xlmr --smoke
python -m benchmarks.transformer --data data/compact_v2.zip --out runs/gpu --model xlmr
python -m benchmarks.transformer --data data/compact_v2.zip --out runs/gpu --model muril
python -m benchmarks.paired_bootstrap --root runs/gpu
```

Smoke mode uses a small subset, one epoch and does not perform test evaluation. Full runs save histories, metadata, thresholds, summary/per-feature/per-family metrics, test predictions, duplicate-exclusion metrics and episode-bootstrap intervals. Use `--keep-checkpoint` only if needed; checkpoints may be large. GPU retraining and external model downloads were not performed during this packaging run. Environment/version differences can affect new scores. The paired bootstrap requires both predictions from the same data version; it measures variation over episodes for fixed trained runs, not training seed variation. `results/04_classification/` preserves reference summaries and training logs, not row-level predictions.

## 4. Dataset semantics

Full compact v2 records have `episode_id`, `turn_id`, `speaker`, `section`, `text`, `labels`, `uncertain_labels`, `evidence`, `advice`, `split`. The three feature families and 12 feature definitions are in `annotation/GUIDELINES.md` and `label_vocab.json`. For each feature, 1 = present (in `labels`), 0 = absent (in neither list), U = unassessable (in `uncertain_labels`, decoded as null or masked as −1 for training). Evidence offsets are Unicode character indices, start inclusive and end exclusive. Advice is a separate 0/1/null judgment. Episodes are partitioned before classification, with 5,832 / 1,198 / 1,181 full records and 5,089 / 1,052 / 1,133 screened records in train/validation/test respectively. Do not train on uncertain labels or move episodes between splits to improve results.

## 5. Optional raw-video-to-data workflow (new data collection)

The original study used video/audio acquisition, Whisper Large-v3 via WhisperX, Hindi alignment, Pyannote Community-1 diarization, host/guest mapping, transcript review, and contextual ChatGPT annotation. The following is a modular adaptation, not a claim of exact regeneration of the historical annotations. Prefer the frozen v2 dataset for experiments. No `.env` or `.env.example` is distributed. Create your own `.env` locally if needed; the code reads these names:

| Variable | Purpose |
|---|---|
| `YT_PLAYLIST_URL` | Authorized source playlist for optional acquisition |
| `HF_TOKEN` | Hugging Face read access to gated diarization model |
| `OPENAI_API_KEY` | Optional prospective API annotation only |
| `ANNOTATION_MODEL` | Exact API model ID chosen for that new annotation pass |

Never commit `.env`, credentials, transcript/audio files or local review outputs. Configure source URLs only for recordings you are authorized to download. Public visibility is not a redistribution license.

With FFmpeg installed, use a **separate audio environment**, `pip install -r requirements-acquisition.txt`, and a supported CUDA configuration. Accept any required gated-model terms in your own account.

```bash
python -m acquisition.download --authorized --out data/audio
python -m acquisition.transcribe --audio data/audio --out data/transcripts
python -m acquisition.prepare_review --out data/segments_for_review.jsonl
```

The acquisition helper is optional; existing authorized local audio can be used directly. ASR caches and diarization outputs stay in `data/`. Do not reuse caches after changing ASR settings/audio. The first identified speaker is only a heuristic; manually inspect speakers, apply `--host-overrides` with a local JSON mapping audio stems to speaker IDs, and correct text against recordings. Set section categories, remove recap episodes, assign stable IDs and explicitly document changes. `prepare_review` leaves section `UNREVIEWED` intentionally. Save reviewed records as `data/reviewed_segments.jsonl`. Alignment failure falls back to segment-level labels and is recorded in speaker metadata; failed episodes are reported. These adaptations are not GPU-tested here.

Annotation prompts can be generated locally with no API key:

```bash
python -m annotation.annotate data/reviewed_segments.jsonl --out data/prompts.jsonl
```

Use human review and the guidelines to fill the compact fields. The helper can optionally call a chosen API model in a separate environment with `pip install -r requirements-annotation.txt`. Only do this with explicit clearance for sending the text externally:

```bash
python -m annotation.annotate data/reviewed_segments.jsonl --out data/new_annotations.jsonl --api --allow-external-processing
```

This is a **new annotation method**, not the recovered original ChatGPT conversation/model. Invalid outputs stop the run rather than become forced negatives. Review and correct them; preserve the model ID and prompting provenance. For a new snapshot, supply manually reviewed labels, section codes and a disjoint episode split CSV (`episode_id,split`):

```bash
python -m annotation.package data/reviewed_annotations.jsonl --splits data/new_splits.csv --out data/new_snapshot.zip
```

The research runners expect exact v2 counts; do not substitute new snapshots for v2 silently. The new packaging helper checks the compact format but does not automatically assign episode splits or reproduce historical preprocessing decisions.

## 6. Figures and results

```bash
python -m figures.plot --results results --out runs/reference_figures
```

Produces labeled PNG and SVG plots from aggregate CSV/JSON files (13 plots when all reference tables are available). Fresh plot styling may differ from the supplied archived figures. `results/figures/` contains the original figure suite, with titles, axes, units, legends, sample denominators and caveats. The archive retains six model summaries; the fresh classical reconstruction lives separately in `results/reconstructed_classical/`.

## 7. Verification and interpretation

See `docs/PROVENANCE.md` and `docs/TEST_REPORT.md`. The original CPU training script and historical guest-response judgments are missing; evidence-extraction benchmark scores are not reproduced. The strongest results concern advice framing and numerical reasoning, not whether advice changed beliefs or behavior. Single-host edited recordings, silver labels, annotation circularity and uncertainty limit generalization. Do not claim independent gold-standard annotation, unrestricted transcript rights or institutional ethics approval.

## 8. Public Git repository

Before pushing, review `git status --short` and `git ls-files` for secrets and private files. `.gitignore` does not remove files already tracked. Keep the offline data, row-level audit files and original model predictions outside the public Git tree or in ignored `data/` / `runs/`. Do not upload the private internal manuscript or source video crosswalk. Review the aggregate materials and choose a license with your team before publishing; a public repository by itself is not a license. During anonymous review, check the venue's policy on identifiable artifacts. No account credentials are needed by this repository.
