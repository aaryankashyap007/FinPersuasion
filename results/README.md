# Reference outputs for the manuscript

Start with `final_classifier_table.csv` (fractions, not percentages). `06_final_transformers/` contains the completed eight-run follow-up: four validation trials, six final trained models (two reused selection seeds), and all aggregate outputs. `07_human_associations/` preserves both targeted experiments, including the inconclusive first study. `08_human_reference/` contains the supplementary held-out evaluation. `09_robustness/` and `10_qwen/` contain the statistical sensitivity and cross-model checks. `03_human_validation/two_annotator_metrics.csv` is the newer two-annotator audit.

`04_classification/`, `reconstructed_classical/`, `results_summary.json`, and `figures/` are earlier archived material; old transformer scores/plots are not the final benchmark, and older single-annotator results are not the complete audit. `06_final_transformers/report/` contains the updated training figures. Archived files remain unmodified for provenance. Raw predictions, text, private sample manifests and workbooks are not distributed here. Human provenance is based on researcher reports; agreement alone does not establish independent annotation. See `docs/PROVENANCE.md`.

The canonical six-model figure can be regenerated using `python -m figures.final_benchmark --out runs/final_figures`.
