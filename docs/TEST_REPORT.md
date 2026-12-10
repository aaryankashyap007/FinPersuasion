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
