# Reproducibility

The repository now contains a genuinely executable pipeline.

## Quick QA
```bash
python run_pipeline.py --quick
```
Uses the latest 365 days, 12 stores, 300 product-master records and a lighter XGBoost fit.

## Full local run
```bash
python run_pipeline.py
```
Uses the complete packaged AU dimensions and rebuilds synthetic demand, demand matrix, baseline/XGBoost/routed forecast, inventory simulation, recommendation queue and realised-demand evaluation.

Runtime outputs are written to `data/runtime` and `outputs/runtime` so preserved portfolio results are not overwritten.

Fixed random seeds make the synthetic workflow deterministic. Minor ML differences can still occur across library/platform versions.
