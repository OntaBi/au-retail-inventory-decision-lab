# Forecasting

## Baseline
Transparent temporal baselines are evaluated first.

## ML
A global XGBoost model is tested using the same temporal holdout.

## Routing
Evaluation showed that XGBoost adds value primarily for medium/high-velocity series, while simple baselines are more robust for sparse intermittent demand.

This led to a routed forecasting approach rather than forcing one model across the full assortment.

## Principle
ML only earns its place when it improves the decision process versus a simpler benchmark.
