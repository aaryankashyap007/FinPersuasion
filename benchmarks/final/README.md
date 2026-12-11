# Final multi-seed transformer protocol

This is the staged runner used for the December follow-up, copied from the experimental input archive. Packaging changes resolve CLI paths before launching subprocesses. Model weights and input data are not bundled. Use an authorized CUDA environment with GPU PyTorch already installed. From this directory install `requirements.txt`; run the following from the repository root.

```bash
python -m pip install -r benchmarks/final/requirements.txt
python benchmarks/final/experiment.py check --data data/compact_v2.zip --root runs/final_gpu
python benchmarks/final/experiment.py smoke --data data/compact_v2.zip --root runs/final_gpu
python benchmarks/final/experiment.py all --data data/compact_v2.zip --root runs/final_gpu --epoch-resume
```

The `all` stage performs tuning, locking, replication, evaluation and reporting. Individual stages are `tune`, `lock`, `replicate`, `evaluate`, `report`, `pack`. Use the same input archive and batch size throughout; do not change parameters after locking. The runner deletes checkpoints after successful evaluation unless `--keep-checkpoints` is set. Raw outputs, including JSONL predictions and the result ZIP, must stay private. The test set had been used in the previous three-epoch experiments; the new training protocol selected settings on validation only, but this is not a new external test set. Seed 42 contributes to selection. See `results/06_final_transformers/` for the actual completed outputs and versions.
