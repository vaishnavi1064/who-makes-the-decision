# Supplementary Experiments

Scripts in this folder were used to explore alternative configurations. None of them produced a better result than the headline pipeline (F1 = 0.5644). They are kept for reproducibility and write-up purposes.

## Run from project root

```bash
python -m pipeline.src.models.balanced_biegcn.experiments.<script_name>
```

## Scripts

| File | Purpose | Best F1 | Status |
|---|---|---|---|
| `eval_multi_seed.py` | Multi-seed evaluation on original protocol (1-34) | 0.4263 ± 0.023 | Supplementary baseline |
| `eval_multi_seed_long.py` | Multi-seed evaluation on extended protocol (1-39) | 0.4364 ± 0.025 | Supplementary baseline |
| `ensemble.py` | 5-seed ensemble on original-protocol checkpoints | 0.4603 | Subsumed by headline |
| `ensemble_recalibrated.py` | Ensemble + recalibration on original protocol | 0.5122 | Subsumed by headline |
| `tune_threshold.py` | Threshold sweep on validation set | 0.4308 | Null result |
| `tta.py` | Test-time adaptation (TENT + head-only) | 0.4306 | Null result |
| `train_regularized.py` | Training with weight decay + dropout (original) | 0.4357 → 0.4984 with stack | Did not improve over headline |
| `train_regularized_long.py` | Training with weight decay + dropout (extended) | 0.4178 → 0.5198 with stack | Did not improve over headline |
| `eval_regularized.py` | Eval of regularized checkpoints (original) | — | Diagnostic only |
| `eval_regularized_long.py` | Eval of regularized checkpoints (extended) | — | Diagnostic only |
| `diagnose_fit.py` | Train/Val/Test F1 + fit diagnosis | — | Diagnostic only |
| `random_forest_baseline.py` | Random Forest on raw features (no graph) | **0.6070 ± 0.004** | Beats GNN; confirms Maganti 2026 |

## Key findings from supplementary experiments

1. Post-hoc methods (threshold tuning, TTA) did not improve test F1 meaningfully on top of the recalibration approach in the headline.
2. Regularization (weight decay + dropout) reduced the train-val gap but did not improve test F1 — slightly hurt it on both protocols.
3. Random Forest on raw 182-dim features beats the GNN headline (0.6070 vs 0.5644), independently confirming Maganti (2026)'s finding that graph structure does not add value on Elliptic-family data under standard evaluation.
4. All configurations show identical per-timestep collapse on timesteps 43-49, consistent with the documented real-world fraud-regime change in 2016-2017 (Bitfinex hack, AlphaBay takedown).
