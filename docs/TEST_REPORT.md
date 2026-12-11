# Packaging verification

Executed on the supplied offline compact v2 archive and original private human audit inputs, using Python 3 and NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, statsmodels 0.14.6, matplotlib 3.10.8.

- All Python modules compiled successfully.
- Strict compact v2 loading passed: 93 episodes, 8,211 rows, 11,529 evidence spans; screened train/dev/test counts and assessable decisions match the benchmark records.
- Corpus summary and conversational progression matched the archived summaries.
- Full and restricted adjusted regression CSVs matched all archived numerical fields exactly in this environment.
- Original human validation scoring reproduced all 65 rows and all numeric metrics exactly.
- Guest-reply extraction matched the archive (409 candidates, 87 episodes, 194 replies ≤5 words).
- Reconstructed CPU classifiers ran successfully; see `results/reconstructed_classical/` for fresh, non-identical baseline metrics.
- Figure generation from both archived and fresh CPU results succeeded.
- Transformer loader `--check-data` succeeded. No CUDA training, audio processing, downloading, or external annotation API requests performed.

The tested runs were written to ignored local directories; private run inputs and outputs are not bundled. Results can change across dependency versions. The new acquisition, packaging and annotation helper modules are prospective adaptations, not historical proof.

## Final release update checks

The earlier checks above describe the previous packaging run. During the final update:

- Python modules compiled and the two synthetic unit tests passed.
- Exact local archive SHA-256 and all 94 member fingerprints (93 episode files and label vocabulary) matched; the 8,211 records, split totals, and structural evidence checks passed.
- Final GPU runner `check` passed using the original compact v2 archive: train/dev/test assessable feature decisions 58,840 / 12,356 / 13,239.
- Recomputed the 100-target two-annotator audit from the supplied private workbooks: agreement, positive-class F1, kappa and assessable counts matched the archived pairwise metrics.
- Recomputed the 200-target and 148-target association results; all numeric columns matched the corresponding archived tables at tolerance 1e-8.
- Recomputed the held-out human-reference summary from all six original prediction files, validating complete test-set IDs, references and target hashes. All numeric columns matched the archived summary.
- Generated the new final six-model comparison figure from the canonical aggregate table.
- No GPU retraining, audio acquisition, API annotation, or download of the remote HF snapshot was performed in this update. Public-repo byte equivalence is checked when the data preparation helper runs; we verified the locally supplied reference snapshot only. Human annotation independence is not established by code execution.

All private scoring inputs and temporary outputs were kept outside the release directory. The final package contains no workbooks, row-level prediction JSONL, raw dataset ZIP, private manifests, audio or credentials. The archived results retain their historical provenance; a fresh run may differ with hardware/software versions.
