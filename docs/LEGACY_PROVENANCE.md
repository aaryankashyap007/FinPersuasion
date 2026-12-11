> Historical archive: not the final protocol or complete validation results. See the root README and current provenance.

# Evidence provenance and reproducibility

| Stage | Status |
|---|---|
| Audio acquisition | New optional yt-dlp helper; original download code unavailable. Authorized recordings only. |
| ASR / alignment / diarization | CLI adaptation of supplied WhisperX notebook, including original turn reconstruction. Notebook logs establish 75 of 94 source transcriptions; full provenance not established. GPU/audio run not tested in this environment. |
| Transcript corrections / section assignment | Human review step, not an automated reproduction of historical decisions. |
| Annotation | Reconstructed codebook from compact v2 and new prospective prompt/API helper. Historical ChatGPT model, full prompt history and decisions are not recovered. Do not use newly generated annotations to overwrite v2. |
| Dataset | Original compact v2 remains the reference. Strict loader checks structural integrity, expected counts and spans. No transcript data included. |
| Statistical audit | Exact recovered reconstructed regression code; full and restricted tables reproduced numerically in this environment. Historical initial regression code missing. |
| Descriptive analysis | Fresh implementation reproduces corpus summary and position bins; equivalent definitions, not necessarily identical plotting style or histogram bin choices. |
| Human audit | Original scoring code adapted for CLI paths; 65 metric rows reproduced from supplied private inputs. Blinding based on researcher confirmation. One researcher, not gold. |
| Classical benchmarks | New implementation, original CPU runner missing. Fresh outputs separately saved. Word+character SVM 66.13% vs archived 66.51%. |
| Transformers | Historical training script adapted to compact v2 loader, pinned recorded model revisions, same loss and training recipe. Dataset counts checked; GPU retraining not performed. Archives differ from historical training hash. Saved test references were previously reconciled. |
| Guest replies | Original reconstructed extraction script recovered; 409 candidates reproduced. No verified response outcome labels. |
| Evidence extraction | Structural span checks only. Historical extraction-model metrics unavailable and omitted. |
| Figures | Original 13 aggregate plots included; new generator tested for all 13 from reference tables. |

Current data includes 93 retained episodes and 8,211 records. Screening retains interview, host/guest and no literal `[unclear]` marker; 7,274 records. The removed recap and private source-ID crosswalk are not included. Classification labels are 12 feature targets; advice is separate. Uncertain labels are masked per feature. Association is not causation. No claim of redistribution permissions or institutional ethics approval is made.

Private validation/benchmark records can be obtained from the team's offline archives. Do not publish those records without appropriate review. The saved prediction file uses historical IDs and the new loader uses v2 IDs; don't mix these in paired bootstrap. The user should keep a private snapshot of the original offline dataset and results archives. No license is assigned here on the team's behalf.
